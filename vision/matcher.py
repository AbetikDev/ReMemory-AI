"""Feature matching engine: DISK+LightGlue (when available) and SIFT+RANSAC baseline.

Implements TZ Sections 9.2, 9.3, 10.2, E01-E03, and Appendix A (including repeat ambiguity quarantine).
Never substitutes real model inference with fake/hardcoded positions (TZ 9.3).
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from vision.geometry import (
    GeometryThresholds,
    compose_full_homography,
    compute_mask_iou,
    verify_candidate_geometry,
)
from vision.weights import weights_present


@dataclass(frozen=True)
class MatchResult:
    """Structured output returned by the CV matching module (TZ Section 9.3)."""

    status: str  # 'proposed' | 'quarantine' | 'unmatched'
    reason: str | None
    H: list[list[float]] | None
    pairs: int
    inliers: int
    median_error_px: float | None
    method: str
    config_id: str
    elapsed_ms: int
    evidence: dict[str, Any]


def is_disk_lightglue_available() -> bool:
    """Check whether PyTorch, Kornia and the pinned weights are all installed locally."""
    try:
        import kornia.feature  # noqa: F401
        import torch  # noqa: F401

        return weights_present()
    except Exception:
        return False


def _erode_mask_margin(mask_work: np.ndarray, margin_px: int = 4) -> np.ndarray:
    """Exclude keypoints near the artificial cutout boundary (TZ Section 9.2)."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (margin_px * 2 + 1, margin_px * 2 + 1)
    )
    eroded = cv2.erode(mask_work, kernel)
    # Fallback to original mask if fragment is very thin
    if np.count_nonzero(eroded) < 100:
        return mask_work
    return eroded


def _crop_reference_to_plane(
    ref_work_bgr: np.ndarray,
    ref_scale_x: float,
    ref_scale_y: float,
    plane_polygon_full: Sequence[Sequence[float]] | None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], float, float]:
    """Crop reference working copy to plane bounding box and return plane mask + crop offsets."""
    h, w = ref_work_bgr.shape[:2]
    if not plane_polygon_full or len(plane_polygon_full) < 3:
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        return ref_work_bgr, full_mask, (0, 0, w, h), 0.0, 0.0

    poly_work = np.array(
        [[p[0] * ref_scale_x, p[1] * ref_scale_y] for p in plane_polygon_full],
        dtype=np.float32,
    )
    x0 = max(0, int(np.floor(poly_work[:, 0].min())))
    y0 = max(0, int(np.floor(poly_work[:, 1].min())))
    x1 = min(w, int(np.ceil(poly_work[:, 0].max())))
    y1 = min(h, int(np.ceil(poly_work[:, 1].max())))
    if x1 - x0 < 16 or y1 - y0 < 16:
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        return ref_work_bgr, full_mask, (0, 0, w, h), 0.0, 0.0

    crop_bgr = ref_work_bgr[y0:y1, x0:x1]
    crop_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    shifted = np.round(poly_work - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(crop_mask, [shifted], 255)
    crop_x_full = x0 / ref_scale_x
    crop_y_full = y0 / ref_scale_y
    return crop_bgr, crop_mask, (x0, y0, x1 - x0, y1 - y0), crop_x_full, crop_y_full


def _extract_and_match_sift(
    frag_gray: np.ndarray,
    frag_mask: np.ndarray,
    ref_gray: np.ndarray,
    ref_mask: np.ndarray,
    max_features: int = 4000,
    ratio_thresh: float = 0.78,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract SIFT keypoints/descriptors and match with Lowe ratio test."""
    sift = cv2.SIFT_create(nfeatures=max_features)
    kp_f, des_f = sift.detectAndCompute(frag_gray, frag_mask)
    kp_r, des_r = sift.detectAndCompute(ref_gray, ref_mask)

    if des_f is None or des_r is None or len(kp_f) < 4 or len(kp_r) < 4:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE
    search_params = dict(checks=64)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    knn = flann.knnMatch(des_f, des_r, k=2)

    pts_f = []
    pts_r = []
    for pair in knn:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                pts_f.append(kp_f[m.queryIdx].pt)
                pts_r.append(kp_r[m.trainIdx].pt)

    # Fallback for repeating identical architectural elements (e.g., identical facade windows):
    # When two identical copies exist, 2-NN ratio test rejects both (d1 ≈ d2).
    # Keep tight 1-NN matches (distance < 110) so RANSAC + repeat-ambiguity quarantine catches them.
    if len(pts_f) < 12:
        pts_f_rep = []
        pts_r_rep = []
        for pair in knn:
            if len(pair) >= 1 and pair[0].distance < 110.0:
                pts_f_rep.append(kp_f[pair[0].queryIdx].pt)
                pts_r_rep.append(kp_r[pair[0].trainIdx].pt)
        if len(pts_f_rep) > len(pts_f):
            pts_f, pts_r = pts_f_rep, pts_r_rep

    if not pts_f:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    return np.asarray(pts_f, dtype=np.float32), np.asarray(pts_r, dtype=np.float32)


def _convolve_in_strips(layer: Any, rows: int = 64) -> Callable[[Any], Any]:
    """Same convolution, computed strip by strip.

    On the CPU PyTorch unfolds the whole input at once: about 13 GB for a 1600 px reference.
    """
    import torch
    import torch.nn.functional as F

    margin = layer.kernel_size[0] // 2

    def forward(x: Any) -> Any:
        height = x.shape[2]
        padded = F.pad(x, (margin,) * 4)
        strips = [
            F.conv2d(padded[:, :, top : min(top + rows, height) + 2 * margin], layer.weight, layer.bias)
            for top in range(0, height, rows)
        ]
        return torch.cat(strips, dim=2)

    return forward


@lru_cache(maxsize=1)
def _disk_lightglue_models() -> tuple[Any, Any, Any]:
    """Load both networks once per process."""
    import kornia.feature as KF
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    disk = KF.DISK.from_pretrained("depth").to(device).eval()
    if device.type == "cpu":
        for layer in disk.modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.forward = _convolve_in_strips(layer)
    matcher = KF.LightGlue("disk").to(device).eval()
    return device, disk, matcher


# The reference and the fragment being analysed; masks are applied after extraction, so the same
# features serve every pass of the search for alternatives and every next fragment (TZ 9.1)
_FEATURE_CACHE_SIZE = 6  # the reference and four positions of the fragment, with one to spare
_feature_cache: OrderedDict[tuple[Any, ...], tuple[Any, Any]] = OrderedDict()


def _disk_features(bgr: np.ndarray, max_points: int) -> tuple[Any, Any]:
    """Keypoints and descriptors of an image, computed once while it stays in use."""
    import torch

    key = (hashlib.sha1(np.ascontiguousarray(bgr)).digest(), bgr.shape, max_points)
    if key in _feature_cache:
        _feature_cache.move_to_end(key)
        return _feature_cache[key]
    device, disk, _ = _disk_lightglue_models()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.inference_mode():
        found = disk(tensor, max_points, pad_if_not_divisible=True)[0]
    _feature_cache[key] = (found.keypoints, found.descriptors)
    if len(_feature_cache) > _FEATURE_CACHE_SIZE:
        _feature_cache.popitem(last=False)
    return _feature_cache[key]


def _extract_and_match_disk_lightglue(
    frag_bgr: np.ndarray,
    frag_mask: np.ndarray,
    ref_bgr: np.ndarray,
    ref_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run pretrained Kornia DISK + LightGlue matcher on CPU/GPU."""
    import torch

    device, _, matcher = _disk_lightglue_models()
    kpts_f, desc_f = _disk_features(frag_bgr, 2048)
    kpts_r, desc_r = _disk_features(ref_bgr, 4096)

    with torch.inference_mode():
        kp_f = kpts_f.cpu().numpy()
        kp_r = kpts_r.cpu().numpy()

        # Filter keypoints strictly inside masks
        keep_f = [
            0 <= int(round(x)) < frag_mask.shape[1]
            and 0 <= int(round(y)) < frag_mask.shape[0]
            and frag_mask[int(round(y)), int(round(x))] > 0
            for x, y in kp_f
        ]
        keep_r = [
            0 <= int(round(x)) < ref_mask.shape[1]
            and 0 <= int(round(y)) < ref_mask.shape[0]
            and ref_mask[int(round(y)), int(round(x))] > 0
            for x, y in kp_r
        ]
        idx_f = torch.tensor([i for i, k in enumerate(keep_f) if k], device=device, dtype=torch.long)
        idx_r = torch.tensor([i for i, k in enumerate(keep_r) if k], device=device, dtype=torch.long)
        if len(idx_f) < 4 or len(idx_r) < 4:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

        out = matcher(
            {
                "image0": {
                    "keypoints": kpts_f[idx_f].unsqueeze(0),
                    "descriptors": desc_f[idx_f].unsqueeze(0),
                    "image_size": torch.tensor([[frag_bgr.shape[1], frag_bgr.shape[0]]], device=device),
                },
                "image1": {
                    "keypoints": kpts_r[idx_r].unsqueeze(0),
                    "descriptors": desc_r[idx_r].unsqueeze(0),
                    "image_size": torch.tensor([[ref_bgr.shape[1], ref_bgr.shape[0]]], device=device),
                },
            }
        )
        matches = out["matches"][0].cpu().numpy()
        if matches.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

        kf_sel = kpts_f[idx_f].cpu().numpy()
        kr_sel = kpts_r[idx_r].cpu().numpy()
        return kf_sel[matches[:, 0]].astype(np.float32), kr_sel[matches[:, 1]].astype(np.float32)


def _unrotate_points(pts: np.ndarray, quarter_turns: int, width: int, height: int) -> np.ndarray:
    """Map pixels of np.rot90(image, quarter_turns) back to the image of the given size."""
    x, y = pts[:, 0], pts[:, 1]
    if quarter_turns == 1:
        x, y = width - 1 - y, x
    elif quarter_turns == 2:
        x, y = width - 1 - x, height - 1 - y
    elif quarter_turns == 3:
        x, y = y, height - 1 - x
    return np.column_stack([x, y]).astype(np.float32)


def _match_disk_in_four_positions(
    frag_bgr: np.ndarray,
    frag_mask: np.ndarray,
    ref_bgr: np.ndarray,
    ref_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """DISK does not recognise strongly rotated details, so the fragment is tried at 0/90/180/270 degrees.

    The position with the most matches wins. Its points are returned in the original fragment.
    """
    height, width = frag_mask.shape
    best = np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    for turns in range(4):
        pts_f, pts_r = _extract_and_match_disk_lightglue(
            np.rot90(frag_bgr, turns).copy(), np.rot90(frag_mask, turns).copy(), ref_bgr, ref_mask
        )
        if len(pts_f) > len(best[0]):
            best = _unrotate_points(pts_f, turns, width, height), pts_r
    return best


def _run_ransac(
    pts_f: np.ndarray, pts_r: np.ndarray, ransac_thresh_px: float
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, float | None]:
    """Estimate homography with OpenCV USAC/RANSAC and compute per-pair reprojection errors."""
    n = pts_f.shape[0]
    if n < 4:
        return None, np.zeros(n, dtype=bool), np.full(n, np.nan, dtype=np.float64), None

    H_work, inlier_mask = cv2.findHomography(
        pts_f, pts_r, cv2.RANSAC, ransacReprojThreshold=ransac_thresh_px, maxIters=4000, confidence=0.995
    )
    if H_work is None or inlier_mask is None:
        return None, np.zeros(n, dtype=bool), np.full(n, np.nan, dtype=np.float64), None

    inliers_bool = inlier_mask.ravel().astype(bool)
    ones = np.ones((n, 1), dtype=np.float64)
    homog = np.hstack([pts_f.astype(np.float64), ones])
    proj = (H_work @ homog.T).T
    w = np.where(np.abs(proj[:, 2]) < 1e-9, 1e-9, proj[:, 2])
    pred = proj[:, :2] / w[:, None]
    errors = np.linalg.norm(pred - pts_r.astype(np.float64), axis=1)

    if np.any(inliers_bool):
        median_err = float(np.median(errors[inliers_bool]))
    else:
        median_err = None
    return H_work, inliers_bool, errors, median_err


def match_fragment_to_reference(
    frag_work_bgr: np.ndarray,
    frag_mask_full: np.ndarray,
    frag_scale_x: float,
    frag_scale_y: float,
    ref_work_bgr: np.ndarray,
    ref_full_width: int,
    ref_full_height: int,
    ref_scale_x: float,
    ref_scale_y: float,
    method: str = "sift",
    plane_polygon_full: Sequence[Sequence[float]] | None = None,
    thresholds: GeometryThresholds = GeometryThresholds(),
) -> MatchResult:
    """Execute full matching, RANSAC verification, and repeat-ambiguity quarantine check."""
    t0 = time.perf_counter()

    active_method = method
    if method == "disk_lightglue" and not is_disk_lightglue_available():
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return MatchResult(
            status="unmatched",
            reason="Ваги або бібліотеки DISK + LightGlue не встановлені локально. Запустіть аналіз методом SIFT.",
            H=None,
            pairs=0,
            inliers=0,
            median_error_px=None,
            method="disk_lightglue",
            config_id="disk_lightglue_unavailable",
            elapsed_ms=elapsed_ms,
            evidence={"points": [], "crop_rect": None, "ref_scale": [ref_scale_x, ref_scale_y]},
        )
    if method == "auto":
        active_method = "sift"  # the neural method is slower and is chosen explicitly

    config_id = (
        f"{active_method}_ransac{thresholds.ransac_reproj_threshold_px:.0f}px_min{thresholds.min_inliers}"
    )

    if active_method == "disk_lightglue":
        config_id += "_rot4"

    # Prepare working fragment mask (eroded to exclude artificial border)
    fh_w, fw_w = frag_work_bgr.shape[:2]
    frag_mask_work = cv2.resize(frag_mask_full, (fw_w, fh_w), interpolation=cv2.INTER_NEAREST)
    frag_mask_work = _erode_mask_margin(frag_mask_work, margin_px=4)

    # Prepare reference crop & plane mask
    ref_crop_bgr, ref_crop_mask, crop_rect, crop_x_full, crop_y_full = _crop_reference_to_plane(
        ref_work_bgr, ref_scale_x, ref_scale_y, plane_polygon_full
    )

    def _run_matcher(r_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if active_method == "disk_lightglue":
            return _match_disk_in_four_positions(
                frag_work_bgr, frag_mask_work, ref_crop_bgr, r_mask
            )
        frag_gray = cv2.cvtColor(frag_work_bgr, cv2.COLOR_BGR2GRAY)
        ref_gray = cv2.cvtColor(ref_crop_bgr, cv2.COLOR_BGR2GRAY)
        return _extract_and_match_sift(frag_gray, frag_mask_work, ref_gray, r_mask)

    pts_f, pts_r = _run_matcher(ref_crop_mask)
    pairs_count = int(pts_f.shape[0])

    def _build_evidence(
        pf: np.ndarray,
        pr: np.ndarray,
        inliers_b: np.ndarray,
        errs: np.ndarray,
    ) -> dict[str, Any]:
        # Cap serialized points at 300 (all inliers prioritized) for fast JSON rendering
        points_list = []
        indices = list(range(len(pf)))
        indices.sort(key=lambda idx: (not bool(inliers_b[idx]), float(errs[idx]) if np.isfinite(errs[idx]) else 9999.0))
        for idx in indices[:300]:
            err_val = float(errs[idx]) if np.isfinite(errs[idx]) else None
            points_list.append(
                {
                    "frag_x": round(float(pf[idx, 0] / frag_scale_x), 2),
                    "frag_y": round(float(pf[idx, 1] / frag_scale_y), 2),
                    "ref_x": round(float(pr[idx, 0] / ref_scale_x + crop_x_full), 2),
                    "ref_y": round(float(pr[idx, 1] / ref_scale_y + crop_y_full), 2),
                    "error_px": round(err_val, 3) if err_val is not None else None,
                    "inlier": bool(inliers_b[idx]),
                }
            )
        return {
            "threshold_px": thresholds.ransac_reproj_threshold_px,
            "ref_scale": [ref_scale_x, ref_scale_y],
            "frag_scale": [frag_scale_x, frag_scale_y],
            "crop_rect": {
                "x": crop_rect[0],
                "y": crop_rect[1],
                "w": crop_rect[2],
                "h": crop_rect[3],
            },
            "points": points_list,
        }

    if pairs_count == 0:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return MatchResult(
            status="unmatched",
            reason="Не знайдено жодної пари характерних точок між фрагментом та еталоном.",
            H=None,
            pairs=0,
            inliers=0,
            median_error_px=None,
            method=active_method,
            config_id=config_id,
            elapsed_ms=elapsed_ms,
            evidence=_build_evidence(pts_f, pts_r, np.zeros(0, dtype=bool), np.zeros(0)),
        )

    H_work, inliers_bool, errors, median_err = _run_ransac(
        pts_f, pts_r, thresholds.ransac_reproj_threshold_px
    )
    inliers_count = int(np.count_nonzero(inliers_bool))
    evidence = _build_evidence(pts_f, pts_r, inliers_bool, errors)

    if H_work is None or median_err is None:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return MatchResult(
            status="unmatched",
            reason="Не вдалося оцінити гомографію за знайденими парами точок.",
            H=None,
            pairs=pairs_count,
            inliers=inliers_count,
            median_error_px=None,
            method=active_method,
            config_id=config_id,
            elapsed_ms=elapsed_ms,
            evidence=evidence,
        )

    H_full = compose_full_homography(
        H_work, frag_scale_x, frag_scale_y, ref_scale_x, ref_scale_y, crop_x_full, crop_y_full
    )
    inlier_pts_full = np.column_stack(
        [pts_f[inliers_bool, 0] / frag_scale_x, pts_f[inliers_bool, 1] / frag_scale_y]
    )

    geo = verify_candidate_geometry(
        H_full=H_full,
        frag_mask_full=frag_mask_full,
        inlier_frag_pts_full=inlier_pts_full,
        pairs_count=pairs_count,
        inliers_count=inliers_count,
        median_error_px=median_err,
        ref_width=ref_full_width,
        ref_height=ref_full_height,
        plane_polygon=plane_polygon_full,
        thresholds=thresholds,
    )

    if not geo.passed:
        # Appendix A: pairs exist, but fail Section 10 thresholds -> quarantine (or unmatched if < 4 inliers)
        status = "quarantine" if inliers_count >= 4 else "unmatched"
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return MatchResult(
            status=status,
            reason=geo.reason,
            H=H_full.tolist() if status == "quarantine" else None,
            pairs=pairs_count,
            inliers=inliers_count,
            median_error_px=round(median_err, 3),
            method=active_method,
            config_id=config_id,
            elapsed_ms=elapsed_ms,
            evidence=evidence,
        )

    candidates: list[dict[str, Any]] = [
        {
            "rank": 1,
            "H": H_full.tolist(),
            "pairs": pairs_count,
            "inliers": inliers_count,
            "inlier_ratio_percent": round(100.0 * inliers_count / max(pairs_count, 1), 1),
            "median_error_px": round(median_err, 3),
            "passed": True,
            "reason": None,
        }
    ]

    # Top-K alternative candidates (up to 3) + Appendix A repeat-ambiguity detection
    first_warped_work = cv2.warpPerspective(
        frag_mask_work, H_work, (ref_crop_bgr.shape[1], ref_crop_bgr.shape[0])
    )
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    remaining_ref_mask = np.where(
        cv2.dilate(first_warped_work, dilate_kernel) > 0, 0, ref_crop_mask
    ).astype(np.uint8)

    ambiguous_repeat = False
    max_candidates = 3
    for rank in range(2, max_candidates + 1):
        if np.count_nonzero(remaining_ref_mask) <= 200:
            break
        pts_fk, pts_rk = _run_matcher(remaining_ref_mask)
        if pts_fk.shape[0] < 8:
            break
        H_work_k, inliers_bk, _, median_err_k = _run_ransac(
            pts_fk, pts_rk, thresholds.ransac_reproj_threshold_px
        )
        inliers_k = int(np.count_nonzero(inliers_bk))
        if H_work_k is None or median_err_k is None or inliers_k < 8:
            break

        H_full_k = compose_full_homography(
            H_work_k,
            frag_scale_x,
            frag_scale_y,
            ref_scale_x,
            ref_scale_y,
            crop_x_full,
            crop_y_full,
        )
        inlier_pts_full_k = np.column_stack(
            [pts_fk[inliers_bk, 0] / frag_scale_x, pts_fk[inliers_bk, 1] / frag_scale_y]
        )
        geo_k = verify_candidate_geometry(
            H_full=H_full_k,
            frag_mask_full=frag_mask_full,
            inlier_frag_pts_full=inlier_pts_full_k,
            pairs_count=int(pts_fk.shape[0]),
            inliers_count=inliers_k,
            median_error_px=median_err_k,
            ref_width=ref_full_width,
            ref_height=ref_full_height,
            plane_polygon=plane_polygon_full,
            thresholds=thresholds,
        )

        warped_k = cv2.warpPerspective(
            frag_mask_work, H_work_k, (ref_crop_bgr.shape[1], ref_crop_bgr.shape[0])
        )
        iou_with_first = compute_mask_iou(first_warped_work, warped_k)

        if geo_k.passed or (inliers_k >= thresholds.min_inliers and median_err_k <= thresholds.max_median_error_px * 1.5):
            candidates.append(
                {
                    "rank": rank,
                    "H": H_full_k.tolist(),
                    "pairs": int(pts_fk.shape[0]),
                    "inliers": inliers_k,
                    "inlier_ratio_percent": round(
                        100.0 * inliers_k / max(int(pts_fk.shape[0]), 1), 1
                    ),
                    "median_error_px": round(median_err_k, 3),
                    "passed": bool(geo_k.passed),
                    "reason": geo_k.reason,
                }
            )

        if (
            geo_k.passed
            and inliers_k >= int(np.floor(0.90 * inliers_count))
            and iou_with_first < 0.20
        ):
            ambiguous_repeat = True
            evidence["ambiguous_second_inliers"] = inliers_k
            evidence["ambiguous_iou"] = round(iou_with_first, 4)

        remaining_ref_mask = np.where(
            cv2.dilate(warped_k, dilate_kernel) > 0, 0, remaining_ref_mask
        ).astype(np.uint8)

    evidence["candidates"] = candidates
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    if ambiguous_repeat:
        return MatchResult(
            status="quarantine",
            reason="ambiguous_repeat: виявлено подібний збіг на повторюваній ділянці. Потрібен ширший кадр або ручна верифікація.",
            H=H_full.tolist(),
            pairs=pairs_count,
            inliers=inliers_count,
            median_error_px=round(median_err, 3),
            method=active_method,
            config_id=config_id,
            elapsed_ms=elapsed_ms,
            evidence=evidence,
        )

    return MatchResult(
        status="proposed",
        reason=None,
        H=H_full.tolist(),
        pairs=pairs_count,
        inliers=inliers_count,
        median_error_px=round(median_err, 3),
        method=active_method,
        config_id=config_id,
        elapsed_ms=elapsed_ms,
        evidence=evidence,
    )
