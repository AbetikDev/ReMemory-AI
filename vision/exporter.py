"""Export rendering (reconstruction.png, manifest.json) and chronological loss audit diff.

Implements TZ Sections 6.3, 10.3, 14.1, and Appendix В.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from storage.database import utc_now_iso


def render_reconstruction_png(
    ref_width: int,
    ref_height: int,
    confirmed_items: list[dict[str, Any]],
) -> np.ndarray:
    """Render full-resolution RGBA reconstruction containing ONLY confirmed fragments.

    Unfilled pixels have alpha=0 (fully transparent). Earlier confirmed fragments
    are painted first so later confirmations overlay deterministically (TZ 14.1).
    No labels, contours, or hypothesis layers are ever drawn.
    """
    canvas = np.zeros((ref_height, ref_width, 4), dtype=np.uint8)

    # Sort chronologically by confirmation time so earlier confirmed items draw first
    ordered = sorted(confirmed_items, key=lambda x: x.get("confirmed_at") or "")
    for item in ordered:
        bgr: np.ndarray = item["full_bgr"]
        mask: np.ndarray = item["mask"]
        H = np.asarray(item["H"], dtype=np.float64)

        warped_bgr = cv2.warpPerspective(
            bgr, H, (ref_width, ref_height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        warped_mask = cv2.warpPerspective(
            mask, H, (ref_width, ref_height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
        )
        fg = warped_mask > 0
        canvas[fg, :3] = warped_bgr[fg]
        canvas[fg, 3] = 255

    return canvas


def build_export_manifest(
    project: dict[str, Any],
    coverage: dict[str, Any],
) -> dict[str, Any]:
    """Build manifest.json compliant with Appendix В (schema 2.0.0) without local paths."""
    ref = project.get("reference")
    layers = project.get("layers", {})
    snapshots = project.get("snapshots", [])

    latest_snap = snapshots[-1] if snapshots else None

    # Errors are measured on the working copy; the scale refers to the original photo
    scale = project.get("scale")
    mm_per_work_px = 1000 * scale["m_per_px"] / float(ref["scale_x"]) if scale and ref else None

    def error_mm(px: float | None) -> float | None:
        return None if px is None or mm_per_work_px is None else round(px * mm_per_work_px, 2)

    chronological_audit = {
        "snapshots_count": len(snapshots),
        "latest_snapshot_label": latest_snap["label"] if latest_snap else None,
        "loss_mask_area_ratio_percent": (
            round(float(latest_snap["loss_ratio_percent"]), 2) if latest_snap else 0.0
        ),
        "zero_fragments_fallback_supported": True,
        "snapshots": [
            {
                "id": s["id"],
                "label": s["label"],
                "captured_at": s["captured_at"],
                "source_note": s["source_note"],
                "asset_id": s["asset_id"],
                "loss_mask_asset_id": s["loss_mask_asset_id"],
                "loss_ratio_percent": round(float(s["loss_ratio_percent"]), 2),
                "loss_mask_origin": s["loss_mask_origin"],
                "auto_loss_mask_asset_id": s["auto_loss_mask_asset_id"],
                "auto_loss_ratio_percent": round(float(s["auto_loss_ratio_percent"]), 2),
                "loss_mask_edits": [
                    {
                        "mask_asset_id": e["mask_asset_id"],
                        "ratio_percent": e["ratio_percent"],
                        "previous_mask_asset_id": e["previous_mask_asset_id"],
                        "previous_ratio_percent": e["previous_ratio_percent"],
                        "reason": e["reason"],
                        "revision": e["revision"],
                        "created_at": e["created_at"],
                    }
                    for e in s["loss_mask_edits"]
                ],
                "alignment_error_px": s["alignment_error_px"],
                "alignment_error_mm": error_mm(s["alignment_error_px"]),
                "inliers": s["inliers"],
                "revision": s["revision"],
            }
            for s in snapshots
        ],
    }

    # Physical areas exist only once the operator has marked a known distance
    physical_scale = None
    if scale and ref:
        ref_m2 = ref["width"] * ref["height"] * scale["m_per_px"] ** 2
        work_m2 = float(coverage["work_area_px"]) * scale["m_per_px"] ** 2
        physical_scale = {
            **scale,
            "reference_area_m2": round(ref_m2, 4),
            "work_area_m2": round(work_m2, 4),
            "loss_area_m2": (
                round(work_m2 * float(latest_snap["loss_ratio_percent"]) / 100, 4)
                if latest_snap
                else None
            ),
            "confirmed_area_m2": round(
                work_m2 * float(coverage["confirmed_area_ratio_percent"]) / 100, 4
            ),
            "assumption": "single plane parallel to the image; perspective is not corrected",
        }

    fragments_out = []
    for f in project.get("fragments", []):
        lm = f.get("latest_match")
        ld = f.get("latest_decision")
        fragments_out.append(
            {
                "id": f["id"],
                "code": f["code"],
                "type": f["type"],
                "state": f["state"],
                "revision": f["revision"],
                "plane_id": f["plane_id"],
                "mask_id": f["mask_id"],
                "match_id": lm["id"] if lm else None,
                "method": lm["method"] if lm else None,
                "pairs": lm["pairs"] if lm else 0,
                "inliers": lm["inliers"] if lm else 0,
                "median_error_px": lm["median_error_px"] if lm else None,
                "median_error_mm": error_mm(lm["median_error_px"]) if lm else None,
                "origin": (
                    f.get("confirmed_origin")
                    or (ld["origin"] if ld else None)
                ),
                "reason": (ld["reason"] if ld else (lm["reason"] if lm else None)),
                "decision_note": (ld["source_note"] or None) if ld else None,
                "H": f.get("confirmed_H") if f["state"] == "confirmed" else (lm["H"] if lm else None),
            }
        )

    return {
        "schema_version": "2.0.0",
        "project_id": project["id"],
        "title": project["title"],
        "domain": project["domain"],
        "revision": project["revision"],
        "exported_at_utc": utc_now_iso(),
        "source_note": project["source_note"],
        "layers_state": {
            "fact_enabled": bool(layers.get("fact_enabled", True)),
            "loss_audit_enabled": bool(layers.get("loss_audit_enabled", True)),
            "hypothesis_enabled": bool(layers.get("hypothesis_enabled", False)),
            "hypothesis_method": layers.get("hypothesis_method", "lines"),
        },
        "chronological_audit": chronological_audit,
        "reference": (
            {
                "asset_id": ref["id"],
                "width": ref["width"],
                "height": ref["height"],
            }
            if ref
            else None
        ),
        # Percentages below and in chronological_audit are shares of this outline, if there is one
        "work_area": project.get("work_area"),
        "physical_scale": physical_scale,
        "coverage": {
            "confirmed_area_px": coverage["confirmed_area_px"],
            "work_area_px": coverage["work_area_px"],
            "confirmed_area_ratio_percent": round(
                float(coverage["confirmed_area_ratio_percent"]), 2
            ),
            "overlap_warning_threshold_percent": 5.0,
            "overlap_warnings": coverage["overlap_warnings"],
            "hypothesis_included_in_coverage": False,
        },
        "fragments": fragments_out,
        # Pairs joined without the archive; H moves fragment_b into the photo of fragment_a
        "neighbours": [
            {
                "fragment_a": d["fragment_a"],
                "fragment_b": d["fragment_b"],
                "action": d["action"],
                "current": d["current"],
                "H": d["H"],
                **d["metrics"],
                "revision": d["revision"],
                "created_at": d["created_at"],
            }
            for d in project.get("neighbour_decisions", [])
        ],
        "decisions": [
            {
                "id": d["id"],
                "fragment_id": d["fragment_id"],
                "match_id": d["match_id"],
                "action": d["action"],
                "origin": d["origin"],
                "reason": d["reason"],
                "actor_role": d["actor_role"],
                "created_at": d["created_at"],
                "revision": d["revision"],
            }
            for d in project.get("decisions", [])
        ],
    }


def align_snapshot_to_reference(
    ref_bgr: np.ndarray, snapshot_bgr: np.ndarray
) -> tuple[np.ndarray, float | None, int]:
    """Warp a chronological snapshot into the reference frame (L01).

    Returns (aligned_bgr, alignment_error_px, inliers).
    """
    ref_h, ref_w = ref_bgr.shape[:2]
    snap_h, snap_w = snapshot_bgr.shape[:2]

    # Align via SIFT+RANSAC if possible, else resize directly
    sift = cv2.SIFT_create(nfeatures=3000)
    kp1, des1 = sift.detectAndCompute(cv2.cvtColor(snapshot_bgr, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)

    aligned = None
    inliers = 0
    align_err: float | None = None

    if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
        knn = flann.knnMatch(des1, des2, k=2)
        p1, p2 = [], []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                p1.append(kp1[pair[0].queryIdx].pt)
                p2.append(kp2[pair[0].trainIdx].pt)
        if len(p1) >= 8:
            pts1 = np.asarray(p1, dtype=np.float32)
            pts2 = np.asarray(p2, dtype=np.float32)
            H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 4.0)
            if H is not None and mask is not None and int(mask.sum()) >= 8:
                inliers = int(mask.sum())
                in_b = mask.ravel().astype(bool)
                ones = np.ones((len(pts1), 1), dtype=np.float64)
                proj = (H @ np.hstack([pts1, ones]).T).T
                pred = proj[:, :2] / np.where(np.abs(proj[:, 2:3]) < 1e-9, 1e-9, proj[:, 2:3])
                errs = np.linalg.norm(pred - pts2, axis=1)
                align_err = round(float(np.median(errs[in_b])), 3)
                aligned = cv2.warpPerspective(snapshot_bgr, H, (ref_w, ref_h))

    if aligned is None:
        aligned = (
            snapshot_bgr
            if (snap_h == ref_h and snap_w == ref_w)
            else cv2.resize(snapshot_bgr, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
        )

    return aligned, align_err, inliers


def compute_chronological_loss_mask(
    ref_bgr: np.ndarray, snapshot_bgr: np.ndarray
) -> tuple[np.ndarray, float, float | None, int]:
    """Align a chronological snapshot to the archive reference and compute the loss mask (L01/L02).

    Returns (loss_mask_uint8, loss_ratio_percent, alignment_error_px, inliers).
    """
    ref_h, ref_w = ref_bgr.shape[:2]
    aligned, align_err, inliers = align_snapshot_to_reference(ref_bgr, snapshot_bgr)

    # Perceptual LAB difference smoothed to highlight structural damage zones
    lab_ref = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_cur = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.linalg.norm(lab_ref - lab_cur, axis=2)
    diff_blur = cv2.GaussianBlur(diff, (11, 11), 0)
    loss_mask = np.where(diff_blur >= 24.0, 255, 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    loss_mask = cv2.morphologyEx(loss_mask, cv2.MORPH_OPEN, k)
    loss_mask = cv2.morphologyEx(loss_mask, cv2.MORPH_CLOSE, k)

    loss_ratio = (100.0 * float(np.count_nonzero(loss_mask))) / float(ref_w * ref_h)
    return loss_mask, round(loss_ratio, 2), align_err, inliers
