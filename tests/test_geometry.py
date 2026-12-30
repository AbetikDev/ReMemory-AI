"""Unit tests for homography math, polygon validation, and TZ Section 10.3 coverage rules."""

from __future__ import annotations

import numpy as np
import pytest

from vision.geometry import (
    compose_full_homography,
    compute_coverage_and_overlaps,
    validate_homography_matrix,
    validate_plane_polygon,
)


def test_section_10_3_exact_coverage_example():
    """TZ 10.3: 100x100 (10,000 px²), two 800 px² masks overlapping by 100 px² -> 15.0%, then 8.0%."""
    mask_a = np.zeros((100, 100), dtype=np.uint8)
    mask_a[10:30, 10:50] = 255  # 20 * 40 = 800 px²

    mask_b = np.zeros((100, 100), dtype=np.uint8)
    mask_b[10:30, 45:85] = 255  # 20 * 40 = 800 px², overlap = 20 * 5 = 100 px²

    res_both = compute_coverage_and_overlaps(100, 100, [("F-001", mask_a), ("F-002", mask_b)])
    assert res_both["confirmed_area_px"] == 1500
    assert res_both["work_area_px"] == 10000
    assert pytest.approx(res_both["confirmed_area_ratio_percent"], abs=1e-6) == 15.0
    # Overlap is 100 / 800 = 12.5% > 5% threshold -> warning emitted
    assert len(res_both["overlap_warnings"]) == 1
    assert res_both["overlap_warnings"][0]["overlap_px"] == 100

    res_one = compute_coverage_and_overlaps(100, 100, [("F-001", mask_a)])
    assert pytest.approx(res_one["confirmed_area_ratio_percent"], abs=1e-6) == 8.0


def test_compose_full_homography_scaling_and_crop():
    """Verify H = S_e^-1 * H_work * S_f maps full-res fragment coords to full-res ref coords."""
    H_work = np.array([[1.0, 0.0, 50.0], [0.0, 1.0, 25.0], [0.0, 0.0, 1.0]])
    H_full = compose_full_homography(
        H_work,
        frag_scale_x=0.5,
        frag_scale_y=0.5,
        ref_scale_x=0.5,
        ref_scale_y=0.5,
        ref_crop_x=200.0,
        ref_crop_y=100.0,
    )
    pt = H_full @ np.array([20.0, 40.0, 1.0])
    # frag(20,40) -> work(10,20) -> ref_work(60,45) -> full(120+200=320, 90+100=190)
    assert pytest.approx(pt[0] / pt[2], abs=1e-6) == 320.0
    assert pytest.approx(pt[1] / pt[2], abs=1e-6) == 190.0


def test_plane_polygon_validation():
    valid = validate_plane_polygon([[10, 10], [200, 10], [200, 200], [10, 200]], 400, 400)
    assert len(valid) == 4

    # Self-intersecting bowtie polygon -> ValueError
    with pytest.raises(ValueError, match="самоперетинів"):
        validate_plane_polygon([[10, 10], [200, 200], [200, 10], [10, 200]], 400, 400)

    # Out of bounds -> ValueError
    with pytest.raises(ValueError, match="межах"):
        validate_plane_polygon([[10, 10], [500, 10], [500, 200], [10, 200]], 400, 400)


def test_validate_homography_rejects_singular():
    with pytest.raises(ValueError):
        validate_homography_matrix([[0, 0, 0], [0, 0, 0], [0, 0, 1]])
