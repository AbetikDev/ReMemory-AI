"""REST API routes under `/api/v1` implementing TZ Section 13 and Appendix A."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from threading import Lock
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import JSONResponse, Response

from api.config import Settings
from api.schemas import (
    DecisionCreate,
    FragmentPlaneUpdate,
    JobCreate,
    LayersUpdate,
    NeighbourDecision,
    PlaneCreate,
    ProjectCreate,
    QuarantineReviewRequest,
    ScaleUpdate,
    WorkAreaUpdate,
)
from api.security import validate_image_upload
from api.translations import load_server_messages
from api.worker import JobTask, JobWorker
from storage.file_store import FileStore
from storage.repository import ConflictError, NotFoundError, Repository, RevisionConflictError
from vision.hypothesis import (
    Hypothesis,
    complete_from_archive,
    complete_from_symmetry,
    complete_with_ai,
    mark_invented,
    stamp_hypothesis,
)
from vision.exporter import (
    align_snapshot_to_reference,
    build_export_manifest,
    compute_chronological_loss_mask,
    render_reconstruction_png,
)
from vision.geometry import (
    compute_coverage_and_overlaps,
    validate_homography_matrix,
    validate_plane_polygon,
)
from vision.matcher import is_disk_lightglue_available
from vision.pdf_report import render_pdf_report
from vision.preprocess import (
    decode_and_normalize_image,
    extract_fragment_mask,
    split_multiple_fragments,
)
from vision.neighbours import find_neighbours
from vision.weights import lama_ready


@lru_cache(maxsize=256)
def _loss_inside(
    mask_path: str, polygon: tuple[tuple[float, float], ...], ref_w: int, ref_h: int
) -> float | None:
    """Percentage of the outline covered by the loss mask. Mask files never change once written."""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    h, w = mask.shape
    pts = np.array(polygon, dtype=np.float64) * [w / ref_w, h / ref_h]
    inside = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(inside, [np.round(pts).astype(np.int32)], 255)
    total = int(np.count_nonzero(inside))
    if not total:
        return None
    return round(100.0 * int(np.count_nonzero((mask > 127) & (inside > 0))) / total, 2)


def _scope_losses_to_work_area(
    project: dict[str, Any], repo: Repository, file_store: FileStore
) -> None:
    """Restate stored whole-photo loss percentages as shares of the outlined building."""
    area, ref = project.get("work_area"), project.get("reference")
    if not area or not ref:
        return
    polygon = tuple((float(x), float(y)) for x, y in area["polygon_xy"])

    def restate(row: dict[str, Any], asset_field: str, ratio_field: str) -> None:
        if not row[asset_field]:
            return
        path = file_store.resolve_key(repo.get_asset(row[asset_field])["storage_key"])
        ratio = _loss_inside(str(path), polygon, int(ref["width"]), int(ref["height"]))
        if ratio is not None:
            row[ratio_field] = ratio

    for snap in project.get("snapshots", []):
        snap["loss_ratio_whole_photo_percent"] = snap["loss_ratio_percent"]
        restate(snap, "loss_mask_asset_id", "loss_ratio_percent")
        restate(snap, "auto_loss_mask_asset_id", "auto_loss_ratio_percent")
        for edit in snap["loss_mask_edits"]:
            restate(edit, "mask_asset_id", "ratio_percent")
            restate(edit, "previous_mask_asset_id", "previous_ratio_percent")


def _compute_project_coverage(
    project: dict[str, Any], repo: Repository, file_store: FileStore
) -> dict[str, Any]:
    """Compute exact pixel coverage for the whole work and per-plane for buildings (TZ 10.3)."""
    ref = project.get("reference")
    if not ref:
        return {
            "confirmed_area_px": 0,
            "work_area_px": 0,
            "confirmed_area_ratio_percent": 0.0,
            "overlap_warnings": [],
            "per_plane": {},
        }

    ref_w = int(ref["width"])
    ref_h = int(ref["height"])
    warped_all: list[tuple[str, np.ndarray]] = []
    warped_by_plane: dict[str, list[tuple[str, np.ndarray]]] = {}

    for f in project.get("fragments", []):
        if f["state"] != "confirmed" or not f.get("confirmed_H"):
            continue
        mask_asset = repo.get_asset(f["mask_id"])
        mask_path = file_store.resolve_key(mask_asset["storage_key"])
        mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            continue
        H = np.asarray(f["confirmed_H"], dtype=np.float64)
        warped = cv2.warpPerspective(
            mask_img, H, (ref_w, ref_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
        )
        warped_all.append((f["code"], warped))
        pid = f.get("plane_id") or "default"
        warped_by_plane.setdefault(pid, []).append((f["code"], warped))

    work_area = project.get("work_area")
    overall = compute_coverage_and_overlaps(
        ref_w, ref_h, warped_all, plane_polygon=work_area["polygon_xy"] if work_area else None
    )
    per_plane: dict[str, Any] = {}
    for plane in project.get("planes", []):
        pid = plane["id"]
        p_cov = compute_coverage_and_overlaps(
            ref_w, ref_h, warped_by_plane.get(pid, []), plane_polygon=plane["polygon_xy"]
        )
        per_plane[pid] = {
            "label": plane["label"],
            "confirmed_area_ratio_percent": round(
                float(p_cov["confirmed_area_ratio_percent"]), 2
            ),
            "confirmed_area_px": p_cov["confirmed_area_px"],
            "work_area_px": p_cov["work_area_px"],
        }

    overall["per_plane"] = per_plane
    return overall


def build_router(
    settings: Settings, repo: Repository, file_store: FileStore, worker: JobWorker
) -> APIRouter:
    router = APIRouter(prefix="/api/v1")

    def _handle_domain_error(exc: Exception) -> None:
        if isinstance(exc, NotFoundError):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        if isinstance(exc, (RevisionConflictError, ConflictError)):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        if isinstance(exc, ValueError):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        raise exc

    aligned_cache: dict[tuple[str, str], bytes] = {}

    def _overlaps_if_confirmed(fragment_id: str, payload: DecisionCreate) -> list[dict[str, Any]]:
        """Overlaps above 5% that confirming this fragment would create (TZ 10.3)."""
        if payload.action != "confirm" or payload.final_H is None:
            return []
        proj = repo.get_project_full(repo.get_fragment(fragment_id)["project_id"])
        frag = next(f for f in proj["fragments"] if f["id"] == fragment_id)
        # A stale revision or quarantine is refused later, with its own message
        if int(proj["revision"]) != payload.revision or frag["state"] == "quarantine":
            return []
        frag.update(state="confirmed", confirmed_H=payload.final_H)
        found = []
        for w in _compute_project_coverage(proj, repo, file_store)["overlap_warnings"]:
            pair = {w["fragment_a"], w["fragment_b"]}
            if frag["code"] in pair:
                other = (pair - {frag["code"]}).pop()
                found.append({"code": other, "overlap_ratio_percent": w["overlap_ratio_percent"]})
        return found

    @router.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "methods": {
                "sift": True,
                "disk_lightglue": is_disk_lightglue_available(),
            },
        }

    # --- Projects (F01, F09, DELETE) ---

    @router.post("/projects", status_code=status.HTTP_201_CREATED)
    def create_project(payload: ProjectCreate) -> dict[str, Any]:
        return repo.create_project(payload.title, payload.domain, payload.source_note)

    @router.get("/projects")
    def list_projects() -> dict[str, Any]:
        return {"projects": repo.list_projects()}

    @router.get("/projects/{project_id}")
    def get_project(project_id: str) -> dict[str, Any]:
        try:
            proj = repo.get_project_full(project_id)
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        _scope_losses_to_work_area(proj, repo, file_store)
        coverage = _compute_project_coverage(proj, repo, file_store)
        proj["coverage"] = coverage
        # Attach safe API asset URLs (never exposing filesystem paths)
        if proj.get("reference"):
            ref_id = proj["reference"]["id"]
            proj["reference"]["url"] = f"/api/v1/assets/{ref_id}?variant=work"
            proj["reference"]["original_url"] = f"/api/v1/assets/{ref_id}?variant=original"
        for f in proj.get("fragments", []):
            f["image_url"] = f"/api/v1/assets/{f['asset_id']}?variant=work"
            f["cutout_url"] = f"/api/v1/assets/{f['asset_id']}?variant=cutout&mask_id={f['mask_id']}"
            f["mask_url"] = f"/api/v1/assets/{f['mask_id']}?variant=original"
        for s in proj.get("snapshots", []):
            s["image_url"] = f"/api/v1/assets/{s['asset_id']}?variant=work"
            s["aligned_url"] = f"/api/v1/projects/{project_id}/snapshots/{s['id']}/aligned"
            if s.get("loss_mask_asset_id"):
                s["loss_mask_url"] = f"/api/v1/assets/{s['loss_mask_asset_id']}?variant=original"
                s["auto_loss_mask_url"] = (
                    f"/api/v1/assets/{s['auto_loss_mask_asset_id']}?variant=original"
                )
        return proj

    @router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_project(project_id: str) -> Response:
        try:
            repo.delete_project(project_id)
        except Exception as exc:
            _handle_domain_error(exc)
        file_store.delete_project_files(project_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # --- Assets (F02, F03, F04) ---

    @router.post("/projects/{project_id}/assets")
    async def upload_assets(
        project_id: str,
        role: str = Form(...),
        files: list[UploadFile] = File(...),
        frag_type: str = Form(default="fragment", alias="type"),
        plane_id: str | None = Form(default=None),
        split_multi: bool = Form(default=False),
    ) -> dict[str, Any]:
        if role not in ("reference", "fragment"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Роль повинна бути 'reference' або 'fragment'",
            )
        try:
            repo.get_project_row(project_id)
        except Exception as exc:
            _handle_domain_error(exc)

        if role == "reference":
            if len(files) != 1:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Для еталона потрібно завантажити рівно один файл.",
                )
            raw = await files[0].read()
            validated = validate_image_upload(files[0].filename, raw, settings)
            pre = decode_and_normalize_image(validated.raw_bytes, settings.work_max_side)
            orig_key = file_store.save_raw_bytes(project_id, "originals", validated.ext, validated.raw_bytes)
            work_key = file_store.save_image_png(project_id, "work", pre.work_bgr)
            try:
                asset, default_plane, new_rev = repo.set_project_reference(
                    project_id,
                    {
                        "role": "reference",
                        "storage_key": orig_key,
                        "work_storage_key": work_key,
                        "width": pre.width,
                        "height": pre.height,
                        "work_width": pre.work_width,
                        "work_height": pre.work_height,
                        "scale_x": pre.scale_x,
                        "scale_y": pre.scale_y,
                        "original_name": validated.original_name,
                        "mime_type": validated.mime_type,
                        "sha256": validated.sha256,
                    },
                )
            except Exception as exc:
                _handle_domain_error(exc)
                raise
            return {
                "revision": new_rev,
                "reference": {
                    **asset,
                    "url": f"/api/v1/assets/{asset['id']}?variant=work",
                },
                "default_plane": default_plane,
            }

        # Multiple fragment uploads: process each independently and report accepted + rejected (TZ F03 & T02)
        total_bytes = 0
        accepted = []
        rejected = []
        latest_rev = repo.get_project_row(project_id)["revision"]

        for up in files:
            raw = await up.read()
            total_bytes += len(raw)
            if total_bytes > settings.max_request_bytes:
                rejected.append(
                    {
                        "filename": up.filename,
                        "status_code": status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        "reason": "Перевищено загальний ліміт запиту 50 МБ.",
                    }
                )
                continue
            try:
                validated = validate_image_upload(up.filename, raw, settings)
            except HTTPException as http_err:
                rejected.append(
                    {
                        "filename": up.filename,
                        "status_code": http_err.status_code,
                        "reason": http_err.detail,
                    }
                )
                continue

            pre = decode_and_normalize_image(validated.raw_bytes, settings.work_max_side)
            mask_res = extract_fragment_mask(pre.full_bgr, pre.full_alpha)

            # P1: Optional automatic splitting of multiple shards photographed in one frame
            shards_to_save: list[tuple[Any, Any, bytes, str, str, bool, str | None]] = []
            if split_multi and not mask_res.valid and mask_res.component_count >= 2:
                crops = split_multiple_fragments(pre.full_bgr, pre.full_alpha)
                for idx_c, (crop_bgr, crop_mask) in enumerate(crops, start=1):
                    ok_c, buf_c = cv2.imencode(".png", crop_bgr)
                    if not ok_c:
                        continue
                    c_bytes = buf_c.tobytes()
                    c_pre = decode_and_normalize_image(c_bytes, settings.work_max_side)
                    shards_to_save.append(
                        (
                            c_pre,
                            crop_mask,
                            c_bytes,
                            ".png",
                            f"{validated.original_name}_part{idx_c}.png",
                            True,
                            None,
                        )
                    )

            if not shards_to_save:
                shards_to_save.append(
                    (
                        pre,
                        mask_res.mask,
                        validated.raw_bytes,
                        validated.ext,
                        validated.original_name,
                        mask_res.valid,
                        mask_res.reason,
                    )
                )

            for s_pre, s_mask, s_bytes, s_ext, s_name, s_valid, s_reason in shards_to_save:
                orig_key = file_store.save_raw_bytes(project_id, "originals", s_ext, s_bytes)
                work_key = file_store.save_image_png(project_id, "work", s_pre.work_bgr)
                mask_key = file_store.save_image_png(project_id, "masks", s_mask)

                try:
                    frag, latest_rev = repo.create_fragment_with_assets(
                        project_id=project_id,
                        fragment_asset_kwargs={
                            "role": "fragment",
                            "storage_key": orig_key,
                            "work_storage_key": work_key,
                            "width": s_pre.width,
                            "height": s_pre.height,
                            "work_width": s_pre.work_width,
                            "work_height": s_pre.work_height,
                            "scale_x": s_pre.scale_x,
                            "scale_y": s_pre.scale_y,
                            "original_name": s_name,
                            "mime_type": "image/png" if s_ext == ".png" else validated.mime_type,
                            "sha256": validated.sha256,
                        },
                        mask_asset_kwargs={
                            "role": "mask",
                            "storage_key": mask_key,
                            "work_storage_key": mask_key,
                            "width": s_pre.width,
                            "height": s_pre.height,
                            "work_width": s_pre.width,
                            "work_height": s_pre.height,
                            "scale_x": 1.0,
                            "scale_y": 1.0,
                            "original_name": f"{s_name}_mask.png",
                            "mime_type": "image/png",
                            "sha256": validated.sha256,
                        },
                        frag_type=frag_type,
                        plane_id=plane_id,
                        mask_valid=s_valid,
                        mask_reason=s_reason,
                    )
                except Exception as exc:
                    _handle_domain_error(exc)
                    raise

                accepted.append(
                    {
                        **frag,
                        "mask_valid": bool(frag["mask_valid"]),
                        "image_url": f"/api/v1/assets/{frag['asset_id']}?variant=work",
                        "cutout_url": f"/api/v1/assets/{frag['asset_id']}?variant=cutout&mask_id={frag['mask_id']}",
                        "mask_url": f"/api/v1/assets/{frag['mask_id']}?variant=original",
                    }
                )

        if not accepted and rejected:
            first = rejected[0]
            return JSONResponse(
                status_code=first["status_code"],
                content={
                    "detail": first["reason"],
                    "accepted": [],
                    "rejected": rejected,
                    "revision": latest_rev,
                },
            )

        return {"revision": latest_rev, "accepted": accepted, "rejected": rejected}

    @router.get("/assets/{asset_id}")
    def get_asset(
        asset_id: str,
        variant: str = Query(default="work", pattern="^(work|original|cutout)$"),
        mask_id: str | None = Query(default=None),
    ) -> Response:
        try:
            asset = repo.get_asset(asset_id)
        except Exception as exc:
            _handle_domain_error(exc)
            raise

        if variant == "cutout" and mask_id:
            try:
                mask_asset = repo.get_asset(mask_id)
            except Exception as exc:
                _handle_domain_error(exc)
                raise
            if mask_asset["project_id"] != asset["project_id"]:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Mask mismatch")
            img_path = file_store.resolve_key(asset["work_storage_key"] or asset["storage_key"])
            mask_path = file_store.resolve_key(mask_asset["storage_key"])
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if bgr is None or mask is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset file missing")
            if mask.shape[:2] != bgr.shape[:2]:
                mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            rgba = np.dstack([bgr, mask])
            ok, buf = cv2.imencode(".png", rgba)
            if not ok:
                raise HTTPException(status_code=500, detail="Cutout encoding failed")
            return Response(content=buf.tobytes(), media_type="image/png")

        key = (
            asset["work_storage_key"]
            if (variant == "work" and asset["work_storage_key"])
            else asset["storage_key"]
        )
        path = file_store.resolve_key(key)
        if not path.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset file missing")

        media = "image/png" if path.suffix.lower() == ".png" else asset["mime_type"]
        return Response(content=path.read_bytes(), media_type=media)

    # --- Planes (B01, Appendix A) ---

    @router.post("/projects/{project_id}/planes", status_code=status.HTTP_201_CREATED)
    def create_plane(project_id: str, payload: PlaneCreate) -> dict[str, Any]:
        try:
            proj = repo.get_project_row(project_id)
            if not proj["reference_id"]:
                raise ConflictError("Спочатку завантажте архівне фото фасаду")
            ref = repo.get_asset(proj["reference_id"])
            clean_poly = validate_plane_polygon(payload.polygon_xy, ref["width"], ref["height"])
            plane, new_rev = repo.create_plane(
                project_id, payload.label, clean_poly, payload.revision
            )
            return {"plane": plane, "revision": new_rev}
        except Exception as exc:
            _handle_domain_error(exc)
            raise

    @router.patch("/fragments/{fragment_id}/plane")
    def assign_fragment_plane(fragment_id: str, payload: FragmentPlaneUpdate) -> dict[str, Any]:
        try:
            frag, new_rev = repo.update_fragment_plane(
                fragment_id, payload.plane_id, payload.revision
            )
            return {"fragment": frag, "revision": new_rev}
        except Exception as exc:
            _handle_domain_error(exc)
            raise

    @router.put("/fragments/{fragment_id}/mask")
    async def update_fragment_mask(
        fragment_id: str,
        revision: int = Form(...),
        reason: str = Form(default=""),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        """Replace a fragment's binary mask after manual brush editing (P1)."""
        try:
            frag = repo.get_fragment(fragment_id)
            frag_asset = repo.get_asset(frag["asset_id"])
        except Exception as exc:
            _handle_domain_error(exc)
            raise

        raw = await file.read()
        validated = validate_image_upload(file.filename or "mask.png", raw, settings)
        arr = cv2.imdecode(np.frombuffer(validated.raw_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Не вдалося декодувати файл маски.",
            )
        if arr.ndim == 3:
            gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
            if arr.shape[2] == 4:  # a browser canvas is opaque everywhere: black still means "not the fragment"
                gray = np.where(arr[:, :, 3] >= 128, gray, 0)
        else:
            gray = arr
        fw, fh = int(frag_asset["width"]), int(frag_asset["height"])
        if gray.shape[:2] != (fh, fw):
            gray = cv2.resize(gray, (fw, fh), interpolation=cv2.INTER_NEAREST)
        bin_mask = np.where(gray >= 128, 255, 0).astype(np.uint8)

        if float(np.count_nonzero(bin_mask)) / float(fw * fh) < 0.002:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Маска фрагмента занадто мала або порожня.",
            )

        mask_key = file_store.save_image_png(frag["project_id"], "masks", bin_mask)
        try:
            updated_frag, new_rev = repo.update_fragment_mask(
                fragment_id=fragment_id,
                mask_asset_kwargs={
                    "role": "mask",
                    "storage_key": mask_key,
                    "work_storage_key": mask_key,
                    "width": fw,
                    "height": fh,
                    "work_width": fw,
                    "work_height": fh,
                    "scale_x": 1.0,
                    "scale_y": 1.0,
                    "original_name": f"{frag['code']}_edited_mask.png",
                    "mime_type": "image/png",
                    "sha256": validated.sha256,
                },
                expected_revision=revision,
                reason=reason,
            )
        except Exception as exc:
            _handle_domain_error(exc)
            raise

        return {
            "fragment": {
                **updated_frag,
                "mask_valid": bool(updated_frag["mask_valid"]),
                "image_url": f"/api/v1/assets/{updated_frag['asset_id']}?variant=work",
                "cutout_url": f"/api/v1/assets/{updated_frag['asset_id']}?variant=cutout&mask_id={updated_frag['mask_id']}",
                "mask_url": f"/api/v1/assets/{updated_frag['mask_id']}?variant=original",
            },
            "revision": new_rev,
        }

    # --- Jobs & RANSAC Evidence (F05, E01, E02) ---

    @router.post("/fragments/{fragment_id}/jobs", status_code=status.HTTP_202_ACCEPTED)
    def start_job(fragment_id: str, payload: JobCreate) -> dict[str, Any]:
        try:
            frag = repo.get_fragment(fragment_id)
            job = repo.create_job(
                fragment_id=fragment_id,
                method=payload.method,
                config_id=f"{payload.method}_p0",
                expected_revision=payload.revision,
            )
        except Exception as exc:
            _handle_domain_error(exc)
            raise

        worker.enqueue(
            JobTask(
                job_id=job["id"],
                fragment_id=fragment_id,
                project_id=frag["project_id"],
                method=payload.method,
            )
        )
        return {"job_id": job["id"], "state": job["state"]}

    @router.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        try:
            return repo.get_job(job_id)
        except Exception as exc:
            _handle_domain_error(exc)
            raise

    @router.get("/matches/{match_id}/evidence")
    def get_match_evidence(match_id: str) -> dict[str, Any]:
        try:
            m = repo.get_match(match_id)
            frag = repo.get_fragment(m["fragment_id"])
            proj = repo.get_project_row(frag["project_id"])
            ref = repo.get_asset(proj["reference_id"]) if proj["reference_id"] else None
            frag_asset = repo.get_asset(frag["asset_id"])
        except Exception as exc:
            _handle_domain_error(exc)
            raise

        return {
            "match_id": m["id"],
            "fragment_id": m["fragment_id"],
            "fragment_code": frag["code"],
            "plane_id": m["plane_id"],
            "plane_revision": m["plane_revision"],
            "status": m["status"],
            "reason": m["reason"],
            "method": m["method"],
            "config_id": m["config_id"],
            "pairs": m["pairs"],
            "inliers": m["inliers"],
            "inlier_ratio_percent": (
                round(100.0 * m["inliers"] / m["pairs"], 1) if m["pairs"] > 0 else None
            ),
            "median_error_px": m["median_error_px"],
            "elapsed_ms": m["elapsed_ms"],
            "H": m["H"],
            "fragment_dimensions": {"width": frag_asset["width"], "height": frag_asset["height"]},
            "reference_dimensions": (
                {"width": ref["width"], "height": ref["height"]} if ref else None
            ),
            "fragment_image_url": f"/api/v1/assets/{frag['asset_id']}?variant=cutout&mask_id={frag['mask_id']}",
            "reference_image_url": f"/api/v1/assets/{ref['id']}?variant=work" if ref else None,
            "evidence": m["evidence"],
        }

    # --- Decisions & Quarantine Review (F07, F08, E03, Appendix A) ---

    @router.post("/fragments/{fragment_id}/decisions")
    def submit_decision(fragment_id: str, payload: DecisionCreate) -> Any:
        if payload.final_H is not None:
            try:
                validate_homography_matrix(payload.final_H)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
                ) from exc
        overlap_note = ""
        try:
            overlaps = _overlaps_if_confirmed(fragment_id, payload)
            if overlaps:
                if len(payload.overlap_note.strip()) < 3:
                    return JSONResponse(
                        status_code=status.HTTP_409_CONFLICT,
                        content={
                            "detail": "Накладання понад 5% площі потребує пояснення.",
                            "code": "overlap_note_required",
                            "overlaps": overlaps,
                        },
                    )
                listed = ", ".join(f"{o['code']} ({o['overlap_ratio_percent']:.1f}%)" for o in overlaps)
                overlap_note = f"Накладання з {listed}: {payload.overlap_note.strip()}"
            updated_frag, decision, new_rev = repo.apply_decision(
                fragment_id=fragment_id,
                action=payload.action,
                expected_revision=payload.revision,
                match_id=payload.match_id,
                final_H=payload.final_H,
                origin=payload.origin,
                reason=payload.reason,
                source_note=overlap_note,
            )
            proj = repo.get_project_full(updated_frag["project_id"])
            _scope_losses_to_work_area(proj, repo, file_store)
            coverage = _compute_project_coverage(proj, repo, file_store)
        except Exception as exc:
            _handle_domain_error(exc)
            raise

        return {
            "fragment": updated_frag,
            "decision": decision,
            "revision": new_rev,
            "coverage": coverage,
        }

    @router.post("/fragments/{fragment_id}/review")
    def review_quarantine(fragment_id: str, payload: QuarantineReviewRequest) -> dict[str, Any]:
        try:
            updated_frag, decision, new_rev = repo.apply_decision(
                fragment_id=fragment_id,
                action="review",
                expected_revision=payload.revision,
                match_id=None,
                final_H=None,
                origin="system",
                reason=payload.reason,
                source_note=payload.source_note,
            )
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        return {"fragment": updated_frag, "decision": decision, "revision": new_rev}

    # --- Chronological Snapshots & 3-Layer Audit (Section 6.3, 13, L01-L03, T13) ---

    @router.post("/projects/{project_id}/snapshots", status_code=status.HTTP_201_CREATED)
    async def create_snapshot(
        project_id: str,
        label: str = Form(...),
        captured_at: str = Form(...),
        source_note: str = Form(default=""),
        revision: int = Form(...),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        try:
            proj = repo.get_project_row(project_id)
            if not proj["reference_id"]:
                raise ConflictError("Спочатку завантажте архівний еталон проєкту")
            if int(proj["revision"]) != revision:
                raise RevisionConflictError(
                    f"Revision mismatch: expected {revision}, current {proj['revision']}"
                )
        except Exception as exc:
            _handle_domain_error(exc)
            raise

        raw = await file.read()
        validated = validate_image_upload(file.filename, raw, settings)
        pre = decode_and_normalize_image(validated.raw_bytes, settings.work_max_side)
        orig_key = file_store.save_raw_bytes(
            project_id, "snapshots", validated.ext, validated.raw_bytes
        )
        work_key = file_store.save_image_png(project_id, "snapshots_work", pre.work_bgr)

        snap_asset = repo.create_asset(
            project_id=project_id,
            role="snapshot",
            storage_key=orig_key,
            work_storage_key=work_key,
            width=pre.width,
            height=pre.height,
            work_width=pre.work_width,
            work_height=pre.work_height,
            scale_x=pre.scale_x,
            scale_y=pre.scale_y,
            original_name=validated.original_name,
            mime_type=validated.mime_type,
            sha256=validated.sha256,
        )

        # Compute chronological loss mask against reference working copy
        ref_asset = repo.get_asset(proj["reference_id"])
        ref_work_path = file_store.resolve_key(
            ref_asset["work_storage_key"] or ref_asset["storage_key"]
        )
        ref_work_bgr = cv2.imread(str(ref_work_path), cv2.IMREAD_COLOR)
        loss_mask, loss_ratio, align_err, inliers = compute_chronological_loss_mask(
            ref_work_bgr, pre.work_bgr
        )
        loss_key = file_store.save_image_png(project_id, "loss_masks", loss_mask)
        loss_asset = repo.create_asset(
            project_id=project_id,
            role="loss_mask",
            storage_key=loss_key,
            work_storage_key=loss_key,
            width=ref_asset["work_width"],
            height=ref_asset["work_height"],
            work_width=ref_asset["work_width"],
            work_height=ref_asset["work_height"],
            scale_x=1.0,
            scale_y=1.0,
            original_name=f"loss_mask_{label}.png",
            mime_type="image/png",
            sha256=validated.sha256,
        )

        try:
            snap, new_rev = repo.create_snapshot(
                project_id=project_id,
                label=label,
                captured_at=captured_at,
                source_note=source_note,
                asset_id=snap_asset["id"],
                loss_mask_asset_id=loss_asset["id"],
                loss_ratio_percent=loss_ratio,
                alignment_error_px=align_err,
                inliers=inliers,
                expected_revision=revision,
            )
        except Exception as exc:
            _handle_domain_error(exc)
            raise

        snap["image_url"] = f"/api/v1/assets/{snap_asset['id']}?variant=work"
        snap["loss_mask_url"] = f"/api/v1/assets/{loss_asset['id']}?variant=original"
        return {"snapshot": snap, "revision": new_rev}

    @router.put("/projects/{project_id}/snapshots/{snapshot_id}/loss-mask")
    async def update_loss_mask(
        project_id: str,
        snapshot_id: str,
        reason: str = Form(..., max_length=300),
        revision: int = Form(..., ge=1),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        """Replace the loss mask with an operator-corrected one (white = lost)."""
        try:
            reason = reason.strip()
            if len(reason) < 3:
                raise ValueError("Вкажіть причину виправлення, щонайменше 3 символи")
            proj = repo.get_project_row(project_id)
            snap = next((s for s in repo.list_snapshots(project_id) if s["id"] == snapshot_id), None)
            if snap is None or not snap["loss_mask_asset_id"]:
                raise NotFoundError(f"Snapshot {snapshot_id} not found")
            if int(proj["revision"]) != revision:
                raise RevisionConflictError(
                    f"Revision mismatch: expected {revision}, current {proj['revision']}"
                )
            auto_asset = repo.get_asset(snap["auto_loss_mask_asset_id"])
        except Exception as exc:
            _handle_domain_error(exc)
            raise

        validated = validate_image_upload(file.filename, await file.read(), settings)
        gray = cv2.imdecode(np.frombuffer(validated.raw_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
        auto_mask = cv2.imread(
            str(file_store.resolve_key(auto_asset["storage_key"])), cv2.IMREAD_GRAYSCALE
        )
        if gray is None or auto_mask is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset file missing")
        if gray.shape != auto_mask.shape:
            h, w = auto_mask.shape
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Маска має збігатися з еталоном за розміром: {w}x{h}.",
            )
        mask = np.where(gray > 127, 255, 0).astype(np.uint8)

        if np.array_equal(mask, np.where(auto_mask > 127, 255, 0)):
            mask_id = auto_asset["id"]
            ratio = float(snap["auto_loss_ratio_percent"])
        else:
            ratio = round(100.0 * float(np.count_nonzero(mask)) / mask.size, 2)
            key = file_store.save_image_png(project_id, "loss_masks", mask)
            mask_id = repo.create_asset(
                project_id=project_id,
                role="loss_mask",
                storage_key=key,
                work_storage_key=key,
                width=mask.shape[1],
                height=mask.shape[0],
                work_width=mask.shape[1],
                work_height=mask.shape[0],
                scale_x=1.0,
                scale_y=1.0,
                original_name="loss_mask_manual.png",
                mime_type="image/png",
                sha256=validated.sha256,
            )["id"]

        try:
            new_rev = repo.update_loss_mask(
                project_id, snapshot_id, mask_id, ratio, reason, revision
            )
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        updated = repo.get_project_full(project_id)
        _scope_losses_to_work_area(updated, repo, file_store)
        ratio = next(s for s in updated["snapshots"] if s["id"] == snapshot_id)["loss_ratio_percent"]
        return {"loss_mask_asset_id": mask_id, "loss_ratio_percent": ratio, "revision": new_rev}

    @router.get("/projects/{project_id}/snapshots/{snapshot_id}/aligned")
    def get_aligned_snapshot(project_id: str, snapshot_id: str) -> Response:
        """Snapshot warped into the reference frame, so the audit view overlays the loss mask."""
        try:
            proj = repo.get_project_row(project_id)
            snap = next((s for s in repo.list_snapshots(project_id) if s["id"] == snapshot_id), None)
            if snap is None or not proj["reference_id"]:
                raise NotFoundError(f"Snapshot {snapshot_id} not found")
            ref_asset = repo.get_asset(proj["reference_id"])
            snap_asset = repo.get_asset(snap["asset_id"])
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        cache_key = (ref_asset["id"], snap_asset["id"])
        headers = {"Cache-Control": "private, max-age=86400"}
        if cache_key in aligned_cache:
            return Response(aligned_cache[cache_key], media_type="image/png", headers=headers)
        ref_bgr, snap_bgr = (
            cv2.imread(
                str(file_store.resolve_key(a["work_storage_key"] or a["storage_key"])),
                cv2.IMREAD_COLOR,
            )
            for a in (ref_asset, snap_asset)
        )
        if ref_bgr is None or snap_bgr is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset file missing")
        aligned, _, _ = align_snapshot_to_reference(ref_bgr, snap_bgr)
        ok, buf = cv2.imencode(".png", aligned)
        if not ok:
            raise HTTPException(status_code=500, detail="Помилка кодування PNG")
        if len(aligned_cache) >= 8:
            aligned_cache.pop(next(iter(aligned_cache)), None)
        aligned_cache[cache_key] = buf.tobytes()
        return Response(aligned_cache[cache_key], media_type="image/png", headers=headers)

    hypothesis_lock = Lock()  # the page asks for figures and picture at once; compute them once
    hypothesis_cache: dict[tuple[str, ...], tuple[Hypothesis, np.ndarray]] = {}

    def _complete_losses(proj: dict[str, Any], snap: dict[str, Any], method: str) -> tuple[Hypothesis, np.ndarray]:
        """The completion and today's photo in the frame of the reference."""
        area, ref = proj["work_area"], proj["reference"]
        ref_bgr, snap_bgr = (
            cv2.imread(str(file_store.resolve_key(a["work_storage_key"] or a["storage_key"])))
            for a in (ref, repo.get_asset(snap["asset_id"]))
        )
        lost = cv2.imread(
            str(file_store.resolve_key(repo.get_asset(snap["loss_mask_asset_id"])["storage_key"])),
            cv2.IMREAD_GRAYSCALE,
        )
        if ref_bgr is None or snap_bgr is None or lost is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset file missing")
        now, _, _ = align_snapshot_to_reference(ref_bgr, snap_bgr)
        counted = None
        if area:
            counted = np.zeros(lost.shape, np.uint8)
            scale = np.array([lost.shape[1] / ref["width"], lost.shape[0] / ref["height"]])
            outline = np.round(np.array(area["polygon_xy"]) * scale).astype(np.int32)
            cv2.fillPoly(counted, [outline], 255)
        if method == "archive":
            return complete_from_archive(ref_bgr, now, lost, counted), now
        complete = complete_with_ai if method == "ai" else complete_from_symmetry
        return complete(now, lost, counted), now

    @router.get("/projects/{project_id}/snapshots/{snapshot_id}/hypothesis")
    def get_hypothesis(
        project_id: str,
        snapshot_id: str,
        method: str = Query(..., pattern="^(archive|symmetry|ai)$"),
        view: str = Query(default="info", pattern="^(info|layer|picture)$"),
        lang: str = Query(default="uk", pattern="^(uk|en)$"),
    ) -> Any:
        """Completion of the lost area (L03): figures, the transparent layer, or a stamped picture."""
        try:
            proj = repo.get_project_full(project_id)
            snap = next((s for s in proj["snapshots"] if s["id"] == snapshot_id), None)
            if snap is None or not proj["reference"] or not snap["loss_mask_asset_id"]:
                raise NotFoundError(f"Snapshot {snapshot_id} not found")
            if method == "ai" and not lama_ready():
                raise ConflictError("Модель ШІ не встановлено. Виконайте: python -m scripts.weights")
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        area, ref = proj["work_area"], proj["reference"]
        key = (ref["id"], snap["asset_id"], snap["loss_mask_asset_id"], area["id"] if area else "", method)
        with hypothesis_lock:
            if key not in hypothesis_cache:
                if len(hypothesis_cache) >= 4:
                    hypothesis_cache.pop(next(iter(hypothesis_cache)))
                hypothesis_cache[key] = _complete_losses(proj, snap, method)
            made, now = hypothesis_cache[key]
        if view == "info":
            return {
                "method": method,
                "filled_percent": made.filled_percent,
                "similarity": made.similarity,
                "sources": made.sources,
                "included_in_coverage": False,
            }
        image = mark_invented(made) if view == "layer" else stamp_hypothesis(now, made, method, lang)
        ok, buf = cv2.imencode(".png", image)
        if not ok:
            raise HTTPException(status_code=500, detail="Помилка кодування PNG")
        headers = {"Cache-Control": "private, max-age=86400"}
        if view == "picture":
            headers["Content-Disposition"] = (
                f'attachment; filename="hypothesis_{method}_rev{proj["revision"]}.png"'
            )
        return Response(buf.tobytes(), media_type="image/png", headers=headers)

    # --- Neighbouring fragments: assembly without an archive photo ---

    neighbour_cache: dict[tuple[tuple[str, str], ...], list[dict[str, Any]]] = {}
    neighbour_limit = 30

    def _suggest_neighbours(proj: dict[str, Any]) -> list[dict[str, Any]]:
        frags = [f for f in proj["fragments"] if f["mask_valid"]]
        if len(frags) > neighbour_limit:
            raise ConflictError(
                f"Пошук сусідів працює для {neighbour_limit} уламків одночасно, у проєкті {len(frags)}."
            )
        key = tuple((f["asset_id"], f["mask_id"]) for f in frags)
        if key in neighbour_cache:
            return neighbour_cache[key]
        photos = []
        for f in frags:
            raw = file_store.resolve_key(repo.get_asset(f["asset_id"])["storage_key"]).read_bytes()
            mask = cv2.imread(
                str(file_store.resolve_key(repo.get_asset(f["mask_id"])["storage_key"])),
                cv2.IMREAD_GRAYSCALE,
            )
            photos.append((f["id"], decode_and_normalize_image(raw, settings.work_max_side).full_bgr, mask))
        # One factor for all photos keeps their relative size
        k = min(1.0, 1200 / max((max(m.shape) for _, _, m in photos), default=1200))
        if k < 1:
            photos = [
                (
                    fid,
                    cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA),
                    cv2.resize(mask, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST),
                )
                for fid, bgr, mask in photos
            ]
        pairs = find_neighbours(photos)
        for p in pairs:
            for name in ("shared_px", "gap_px"):
                p[name] = round(p[name] / k, 2)
            for row in p["H"][:2]:
                row[2] /= k
        if len(neighbour_cache) >= 4:
            neighbour_cache.pop(next(iter(neighbour_cache)), None)
        neighbour_cache[key] = pairs
        return pairs

    @router.get("/projects/{project_id}/neighbours")
    def list_neighbours(project_id: str) -> dict[str, Any]:
        """Pairs of fragments whose broken edges fit, best first. Suggestions only."""
        try:
            proj = repo.get_project_full(project_id)
            pairs = _suggest_neighbours(proj)
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        current = {
            (d["fragment_a"], d["fragment_b"]): d for d in proj["neighbour_decisions"] if d["current"]
        }
        listed = [
            {**p, "decision": current.pop((p["fragment_a"], p["fragment_b"]), {}).get("action")}
            for p in pairs
        ]
        # A decision outlives a later mask edit that hides the suggestion
        for (a, b), d in current.items():
            listed.append(
                {"fragment_a": a, "fragment_b": b, "H": d["H"], **d["metrics"], "decision": d["action"]}
            )
        return {"pairs": listed, "revision": proj["revision"]}

    @router.post("/projects/{project_id}/neighbours")
    def decide_neighbours(project_id: str, payload: NeighbourDecision) -> dict[str, Any]:
        try:
            wanted = (payload.fragment_a, payload.fragment_b)
            pair = next(
                (
                    p
                    for p in list_neighbours(project_id)["pairs"]
                    if (p["fragment_a"], p["fragment_b"]) == wanted
                ),
                None,
            )
            if pair is None:
                raise NotFoundError("Такої пари немає серед знайдених")
            new_rev = repo.decide_neighbours(project_id, pair, payload.action, payload.revision)
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        return {"revision": new_rev}

    @router.get("/projects/{project_id}/layers")
    def get_layers(project_id: str) -> dict[str, Any]:
        try:
            proj = repo.get_project_full(project_id)
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        _scope_losses_to_work_area(proj, repo, file_store)
        coverage = _compute_project_coverage(proj, repo, file_store)
        snapshots = proj.get("snapshots", [])
        latest_loss = float(snapshots[-1]["loss_ratio_percent"]) if snapshots else 0.0
        return {
            "revision": proj["revision"],
            "layers": proj["layers"],
            "areas": {
                "fact_confirmed_percent": round(
                    float(coverage["confirmed_area_ratio_percent"]), 2
                ),
                "loss_audit_percent": round(latest_loss, 2),
                "hypothesis_included_in_fact": False,
            },
        }

    @router.put("/projects/{project_id}/work-area")
    def set_work_area(project_id: str, payload: WorkAreaUpdate) -> dict[str, Any]:
        """Limit loss and coverage percentages to the outlined building or artwork."""
        try:
            proj = repo.get_project_row(project_id)
            if not proj["reference_id"]:
                raise ConflictError("Спочатку завантажте архівний еталон проєкту")
            ref = repo.get_asset(proj["reference_id"])
            try:
                polygon = validate_plane_polygon(payload.polygon_xy, ref["width"], ref["height"])
            except ValueError as exc:
                raise ValueError(
                    "Контур має лежати в межах фото й не перетинати сам себе"
                ) from exc
            area, new_rev = repo.set_work_area(project_id, polygon, payload.revision)
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        return {"work_area": area, "revision": new_rev}

    @router.delete("/projects/{project_id}/work-area")
    def remove_work_area(project_id: str, revision: int = Query(..., ge=1)) -> dict[str, Any]:
        try:
            repo.get_project_row(project_id)
            _, new_rev = repo.set_work_area(project_id, None, revision)
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        return {"work_area": None, "revision": new_rev}

    @router.put("/projects/{project_id}/scale")
    def set_scale(project_id: str, payload: ScaleUpdate) -> dict[str, Any]:
        """Set metres per pixel from a known distance marked on the reference."""
        try:
            proj = repo.get_project_row(project_id)
            if not proj["reference_id"]:
                raise ConflictError("Спочатку завантажте архівний еталон проєкту")
            ref = repo.get_asset(proj["reference_id"])
            points = [list(p) for p in payload.points_xy]
            if not all(0 <= x <= ref["width"] and 0 <= y <= ref["height"] for x, y in points):
                raise ValueError("Лінія масштабу має лежати в межах еталона")
            if math.dist(*points) < 20:
                raise ValueError("Лінія масштабу закоротка: потрібно щонайменше 20 px")
            scale, new_rev = repo.set_scale(
                project_id, points, payload.length_m, payload.source_note.strip(), payload.revision
            )
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        return {"scale": scale, "revision": new_rev}

    @router.delete("/projects/{project_id}/scale")
    def remove_scale(project_id: str, revision: int = Query(..., ge=1)) -> dict[str, Any]:
        try:
            repo.get_project_row(project_id)
            _, new_rev = repo.set_scale(project_id, None, None, "", revision)
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        return {"scale": None, "revision": new_rev}

    @router.put("/projects/{project_id}/layers")
    def update_layers(project_id: str, payload: LayersUpdate) -> dict[str, Any]:
        layer_dict = {
            "fact_enabled": payload.fact_enabled,
            "fact_opacity": payload.fact_opacity,
            "loss_audit_enabled": payload.loss_audit_enabled,
            "loss_audit_opacity": payload.loss_audit_opacity,
            "hypothesis_enabled": payload.hypothesis_enabled,
            "hypothesis_opacity": payload.hypothesis_opacity,
            "hypothesis_method": payload.hypothesis_method,
        }
        try:
            updated, new_rev = repo.update_layers(project_id, layer_dict, payload.revision)
        except Exception as exc:
            _handle_domain_error(exc)
            raise
        return {"layers": updated, "revision": new_rev}

    # --- Export (F10, Section 14.1, T10, T13) ---

    @router.get("/projects/{project_id}/export")
    def export_project(
        project_id: str,
        fmt: str = Query(alias="format", pattern="^(png|json|pdf)$"),
        revision: int = Query(..., ge=1),
        lang: str = Query(default="uk", pattern="^(uk|en)$"),
    ) -> Response:
        try:
            proj = repo.get_project_full(project_id)
        except Exception as exc:
            _handle_domain_error(exc)
            raise

        if int(proj["revision"]) != revision:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Дані проєкту змінилися (очікувана ревізія {revision}, поточна {proj['revision']}). Оновіть сторінку перед експортом.",
            )

        ref = proj.get("reference")
        if not ref:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Експорт неможливий без еталонного зображення.",
            )

        _scope_losses_to_work_area(proj, repo, file_store)
        coverage = _compute_project_coverage(proj, repo, file_store)

        if fmt == "json":
            manifest = build_export_manifest(proj, coverage)
            payload_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
            exp_key = file_store.save_raw_bytes(project_id, "exports", ".json", payload_bytes)
            repo.record_export(project_id, revision, "json", exp_key)
            return Response(
                content=payload_bytes,
                media_type="application/json; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="manifest_rev{revision}.json"'
                },
            )

        # PNG export (full reference resolution, transparent gaps, confirmed fragments only)
        confirmed_items = []
        for f in proj.get("fragments", []):
            if f["state"] != "confirmed" or not f.get("confirmed_H"):
                continue
            frag_asset = repo.get_asset(f["asset_id"])
            mask_asset = repo.get_asset(f["mask_id"])
            orig_path = file_store.resolve_key(frag_asset["storage_key"])
            mask_path = file_store.resolve_key(mask_asset["storage_key"])
            pre = decode_and_normalize_image(orig_path.read_bytes(), settings.work_max_side)
            mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                continue
            confirmed_items.append(
                {
                    "full_bgr": pre.full_bgr,
                    "mask": mask_img,
                    "H": f["confirmed_H"],
                    "confirmed_at": f.get("confirmed_at") or "",
                }
            )

        rgba = render_reconstruction_png(int(ref["width"]), int(ref["height"]), confirmed_items)

        if fmt == "pdf":
            ref_path = file_store.resolve_key(ref["work_storage_key"] or ref["storage_key"])
            ref_bgr = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
            loss_mask_img = None
            snaps = proj.get("snapshots", [])
            if snaps and snaps[-1].get("loss_mask_asset_id"):
                lm_asset = repo.get_asset(snaps[-1]["loss_mask_asset_id"])
                lm_path = file_store.resolve_key(lm_asset["storage_key"])
                loss_mask_img = cv2.imread(str(lm_path), cv2.IMREAD_GRAYSCALE)
            pdf_bytes = render_pdf_report(
                proj,
                coverage,
                ref_bgr,
                rgba,
                loss_mask_img,
                lang=lang,
                server_text=load_server_messages(settings.web_dir) if lang == "en" else None,
            )
            exp_key = file_store.save_raw_bytes(project_id, "exports", ".pdf", pdf_bytes)
            repo.record_export(project_id, revision, "pdf", exp_key)
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={
                    "Content-Disposition": f'attachment; filename="report_rev{revision}.pdf"'
                },
            )

        ok, buf = cv2.imencode(".png", rgba)
        if not ok:
            raise HTTPException(status_code=500, detail="Помилка кодування PNG")
        png_bytes = buf.tobytes()
        exp_key = file_store.save_raw_bytes(project_id, "exports", ".png", png_bytes)
        repo.record_export(project_id, revision, "png", exp_key)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "Content-Disposition": f'attachment; filename="reconstruction_rev{revision}.png"'
            },
        )

    return router
