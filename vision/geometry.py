"""Homography geometry verification, polygon validation, and coverage metrics.

Implements TZ Section 10.1, 10.2, 10.3, B01, and Appendix A rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class GeometryThresholds:
    """P0 verification thresholds (TZ Section 10.2 & Appendix A)."""

    min_inliers: int = 12
    min_inlier_ratio: float = 0.40
    min_hull_coverage_ratio: float = 0.15
    ransac_reproj_threshold_px: float = 4.0
    max_median_error_px: float = 3.0
    min_in_bounds_ratio: float = 0.95
    max_outside_plane_ratio: float = 0.05
    overlap_warning_ratio: float = 0.05


@dataclass(frozen=True)
class GeometryCheckResult:
    """Verdict from geometric validation of a candidate homography."""

    passed: bool
    reason: str | None
    in_bounds_ratio: float
    outside_plane_ratio: float
    hull_coverage_ratio: float


def compose_full_homography(
    H_work: np.ndarray,
    frag_scale_x: float,
    frag_scale_y: float,
    ref_scale_x: float,
    ref_scale_y: float,
    ref_crop_x: float = 0.0,
    ref_crop_y: float = 0.0,
) -> np.ndarray:
    """Convert working-copy homography to full-resolution reference coordinates.

    TZ Section 10.1: H = S_e^-1 * H_work * S_f
    where S_f maps full fragment -> working fragment,
    and S_e maps full reference -> cropped working reference.
    """
    S_f = np.array(
        [
            [frag_scale_x, 0.0, 0.0],
            [0.0, frag_scale_y, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    S_e_inv = np.array(
        [
            [1.0 / ref_scale_x, 0.0, ref_crop_x],
            [0.0, 1.0 / ref_scale_y, ref_crop_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H_full = S_e_inv @ H_work.astype(np.float64) @ S_f
    if abs(H_full[2, 2]) > 1e-12:
        H_full = H_full / H_full[2, 2]
    return H_full


def validate_homography_matrix(H_raw: Sequence[Sequence[float]]) -> np.ndarray:
    """Validate that a 3x3 matrix is finite and non-singular (HTTP 422 on failure)."""
    try:
        H = np.asarray(H_raw, dtype=np.float64)
    except Exception as exc:
        raise ValueError("Матриця H повинна бути числовою 3x3") from exc
    if H.shape != (3, 3):
        raise ValueError("Матриця H повинна мати розмір 3x3")
    if not np.all(np.isfinite(H)):
        raise ValueError("Матриця H містить нескінченні або NaN значення")
    det = float(np.linalg.det(H))
    if abs(det) < 1e-12:
        raise ValueError("Матриця H є виродженою (визначник близький до 0)")
    return H


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> bool:
    def ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    d1 = ccw(p3, p4, p1)
    d2 = ccw(p3, p4, p2)
    d3 = ccw(p1, p2, p3)
    d4 = ccw(p1, p2, p4)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    )


def validate_plane_polygon(
    polygon_xy: Sequence[Sequence[float]], ref_width: int, ref_height: int
) -> list[list[float]]:
    """Validate simple polygon for building wall plane (TZ B01 & Appendix A)."""
    if len(polygon_xy) < 4:
        raise ValueError("Площина повинна містити щонайменше 4 вершини")

    pts: list[tuple[float, float]] = []
    for pt in polygon_xy:
        if len(pt) != 2:
            raise ValueError("Кожна вершина повинна мати координати [x, y]")
        x, y = float(pt[0]), float(pt[1])
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError("Координати вершин повинні бути скінченними")
        if x < 0.0 or y < 0.0 or x > float(ref_width) or y > float(ref_height):
            raise ValueError("Усі вершини площини повинні знаходитися в межах архівного фото")
        pts.append((x, y))

    # Self-intersection check first (symmetric bowties can have zero signed area)
    n = len(pts)
    for i in range(n):
        a1, a2 = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            b1, b2 = pts[j], pts[(j + 1) % n]
            if _segments_intersect(a1, a2, b1, b2):
                raise ValueError("Полігон площини не повинен мати самоперетинів")

    # Signed area via shoelace formula
    area2 = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    if abs(area2) * 0.5 < 10.0:
        raise ValueError("Площа полігона площини не може бути нульовою")

    return [[p[0], p[1]] for p in pts]


def project_points(H: np.ndarray, pts_xy: np.ndarray) -> tuple[np.ndarray | None, bool]:
    """Project Nx2 points via 3x3 homography, rejecting zero/negative projective denominators."""
    ones = np.ones((pts_xy.shape[0], 1), dtype=np.float64)
    homog = np.hstack([pts_xy.astype(np.float64), ones])
    proj = (H @ homog.T).T
    w = proj[:, 2]
    if np.any(np.abs(w) < 1e-9) or np.any(w <= 0.0):
        return None, False
    return proj[:, :2] / w[:, None], True


def verify_candidate_geometry(
    H_full: np.ndarray,
    frag_mask_full: np.ndarray,
    inlier_frag_pts_full: np.ndarray,
    pairs_count: int,
    inliers_count: int,
    median_error_px: float,
    ref_width: int,
    ref_height: int,
    plane_polygon: Sequence[Sequence[float]] | None = None,
    thresholds: GeometryThresholds = GeometryThresholds(),
) -> GeometryCheckResult:
    """Apply all TZ Section 10.2 & Appendix A geometric filters."""
    if pairs_count <= 0 or inliers_count < thresholds.min_inliers:
        return GeometryCheckResult(
            False,
            f"Недостатньо геометрично узгоджених пар ({inliers_count} < {thresholds.min_inliers})",
            0.0,
            1.0,
            0.0,
        )

    inlier_ratio = inliers_count / float(pairs_count)
    if inlier_ratio < thresholds.min_inlier_ratio:
        return GeometryCheckResult(
            False,
            f"Частка інлаєрів нижча за поріг ({inlier_ratio * 100:.1f}% < {thresholds.min_inlier_ratio * 100:.0f}%)",
            0.0,
            1.0,
            0.0,
        )

    if median_error_px > thresholds.max_median_error_px:
        return GeometryCheckResult(
            False,
            f"Медіанна похибка перевищує поріг ({median_error_px:.2f} px > {thresholds.max_median_error_px:.1f} px)",
            0.0,
            1.0,
            0.0,
        )

    # Check mirror / degenerate / self-intersecting projection using fragment mask bounding box
    ys, xs = np.nonzero(frag_mask_full)
    if xs.size == 0:
        return GeometryCheckResult(False, "Порожня маска фрагмента", 0.0, 1.0, 0.0)
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    bbox_pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    proj_quad, valid_w = project_points(H_full, bbox_pts)
    if not valid_w or proj_quad is None:
        return GeometryCheckResult(
            False, "Вироджена проєкція (нульовий або від'ємний знаменник)", 0.0, 1.0, 0.0
        )

    # Signed area of projected quad (must be positive in image coords x-right, y-down -> no mirroring)
    q = [(float(p[0]), float(p[1])) for p in proj_quad]
    signed_area = 0.5 * sum(
        q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4)
    )
    if signed_area <= 10.0:
        return GeometryCheckResult(
            False, "Дзеркальна або вироджена проєкція фрагмента", 0.0, 1.0, 0.0
        )

    if _segments_intersect(q[0], q[1], q[2], q[3]) or _segments_intersect(q[1], q[2], q[3], q[0]):
        return GeometryCheckResult(False, "Самоперетинна проєкція фрагмента", 0.0, 1.0, 0.0)

    # Convex hull coverage of inliers over fragment mask area (TZ 10.2: >= 15%)
    mask_area = float(np.count_nonzero(frag_mask_full))
    if inlier_frag_pts_full.shape[0] < 3:
        return GeometryCheckResult(False, "Точки інлаєрів колінеарні", 0.0, 1.0, 0.0)
    hull = cv2.convexHull(inlier_frag_pts_full.astype(np.float32))
    hull_area = float(cv2.contourArea(hull))
    hull_ratio = hull_area / max(mask_area, 1.0)
    if hull_ratio < thresholds.min_hull_coverage_ratio:
        return GeometryCheckResult(
            False,
            f"Точки інлаєрів занадто скупчені або колінеарні ({hull_ratio * 100:.1f}% < 15%)",
            0.0,
            1.0,
            hull_ratio,
        )

    # Sample foreground mask points to measure exact in-bounds & plane-bounds ratio quickly
    step = max(1, int(np.sqrt(xs.size / 4000.0)))
    sample_pts = np.column_stack([xs[::step], ys[::step]]).astype(np.float64)
    proj_sample, ok_sample = project_points(H_full, sample_pts)
    if not ok_sample or proj_sample is None:
        return GeometryCheckResult(
            False, "Частина проєкції маски має недійсний знаменник", 0.0, 1.0, hull_ratio
        )

    in_ref = (
        (proj_sample[:, 0] >= 0.0)
        & (proj_sample[:, 0] < float(ref_width))
        & (proj_sample[:, 1] >= 0.0)
        & (proj_sample[:, 1] < float(ref_height))
    )
    in_bounds_ratio = float(np.mean(in_ref))
    if in_bounds_ratio < thresholds.min_in_bounds_ratio:
        return GeometryCheckResult(
            False,
            f"Лише {in_bounds_ratio * 100:.1f}% проєкції в межах еталона (потрібно >= 95%)",
            in_bounds_ratio,
            1.0 - in_bounds_ratio,
            hull_ratio,
        )

    outside_plane_ratio = 0.0
    if plane_polygon is not None and len(plane_polygon) >= 3:
        poly_np = np.array(plane_polygon, dtype=np.float32)
        inside_count = 0
        for px, py in proj_sample:
            if cv2.pointPolygonTest(poly_np, (float(px), float(py)), False) >= 0:
                inside_count += 1
        outside_plane_ratio = 1.0 - (inside_count / float(len(proj_sample)))
        if outside_plane_ratio > thresholds.max_outside_plane_ratio:
            return GeometryCheckResult(
                False,
                f"Понад 5% маски ({outside_plane_ratio * 100:.1f}%) виходить за межі обраної площини",
                in_bounds_ratio,
                outside_plane_ratio,
                hull_ratio,
            )

    return GeometryCheckResult(True, None, in_bounds_ratio, outside_plane_ratio, hull_ratio)


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Intersection over Union (IoU) between two binary masks."""
    a = mask_a > 0
    b = mask_b > 0
    inter = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return float(inter) / float(union) if union > 0 else 0.0


def compute_coverage_and_overlaps(
    ref_width: int,
    ref_height: int,
    confirmed_warped_masks: list[tuple[str, np.ndarray]],
    plane_polygon: Sequence[Sequence[float]] | None = None,
    overlap_threshold: float = 0.05,
) -> dict[str, object]:
    """Compute exact confirmed coverage % and detect overlaps > 5% (TZ Section 10.3)."""
    if plane_polygon is not None and len(plane_polygon) >= 3:
        work_mask = np.zeros((ref_height, ref_width), dtype=np.uint8)
        poly = np.round(np.array(plane_polygon, dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(work_mask, [poly], 255)
        work_bool = work_mask > 0
        work_area = int(np.count_nonzero(work_bool))
    else:
        work_bool = None
        work_area = ref_width * ref_height

    if work_area <= 0:
        return {
            "confirmed_area_px": 0,
            "work_area_px": 0,
            "confirmed_area_ratio_percent": 0.0,
            "overlap_warnings": [],
        }

    union_mask = np.zeros((ref_height, ref_width), dtype=bool)
    clipped_masks: list[tuple[str, np.ndarray, int]] = []

    for code, m in confirmed_warped_masks:
        mb = m > 0
        if work_bool is not None:
            mb = mb & work_bool
        area = int(np.count_nonzero(mb))
        union_mask |= mb
        clipped_masks.append((code, mb, area))

    overlap_warnings: list[dict[str, object]] = []
    for i in range(len(clipped_masks)):
        code_a, ma, area_a = clipped_masks[i]
        if area_a == 0:
            continue
        for j in range(i + 1, len(clipped_masks)):
            code_b, mb, area_b = clipped_masks[j]
            if area_b == 0:
                continue
            inter = int(np.count_nonzero(ma & mb))
            if inter == 0:
                continue
            smaller = min(area_a, area_b)
            ratio = inter / float(smaller)
            if ratio > overlap_threshold:
                overlap_warnings.append(
                    {
                        "fragment_a": code_a,
                        "fragment_b": code_b,
                        "overlap_px": inter,
                        "overlap_ratio_percent": round(ratio * 100.0, 2),
                    }
                )

    confirmed_area = int(np.count_nonzero(union_mask))
    ratio_pct = (100.0 * confirmed_area) / float(work_area)
    return {
        "confirmed_area_px": confirmed_area,
        "work_area_px": work_area,
        "confirmed_area_ratio_percent": ratio_pct,
        "overlap_warnings": overlap_warnings,
    }
