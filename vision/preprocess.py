"""Image preprocessing: EXIF orientation normalization, working copy scaling, and mask extraction.

Implements TZ Section 9.1 and T01/T03 mask validation rules.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class PreprocessedImage:
    """Normalized full-resolution and working-copy image representations."""

    full_bgr: np.ndarray
    full_alpha: np.ndarray | None
    work_bgr: np.ndarray
    width: int
    height: int
    work_width: int
    work_height: int
    scale_x: float
    scale_y: float


@dataclass(frozen=True)
class MaskExtractionResult:
    """Binary fragment mask (full resolution, 0/255 uint8) and quality verdict."""

    mask: np.ndarray
    valid: bool
    reason: str | None
    foreground_ratio: float
    component_count: int


def decode_and_normalize_image(raw_bytes: bytes, work_max_side: int = 1600) -> PreprocessedImage:
    """Decode image bytes, apply EXIF transpose, convert to BGR (+ optional alpha), and build working copy."""
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        has_alpha = pil_img.mode in ("RGBA", "LA") or (
            pil_img.mode == "P" and "transparency" in pil_img.info
        )
        if has_alpha:
            rgba = np.array(pil_img.convert("RGBA"))
            full_bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
            full_alpha = rgba[:, :, 3]
        else:
            rgb = np.array(pil_img.convert("RGB"))
            full_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            full_alpha = None

    height, width = full_bgr.shape[:2]
    long_side = max(width, height)
    if long_side > work_max_side:
        scale = work_max_side / float(long_side)
        work_w = max(1, int(round(width * scale)))
        work_h = max(1, int(round(height * scale)))
        work_bgr = cv2.resize(full_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_w, work_h = width, height
        work_bgr = full_bgr.copy()

    scale_x = work_w / float(width)
    scale_y = work_h / float(height)
    return PreprocessedImage(
        full_bgr=full_bgr,
        full_alpha=full_alpha,
        work_bgr=work_bgr,
        width=width,
        height=height,
        work_width=work_w,
        work_height=work_h,
        scale_x=scale_x,
        scale_y=scale_y,
    )


def _remove_cast_shadow(mask: np.ndarray, lab: np.ndarray, bg_median: np.ndarray) -> np.ndarray:
    """Drop the soft shadow a real fragment casts on the table.

    A shadow is darker than the table, keeps its hue and has no texture. Only areas
    connected to the table are removed, so dark smooth spots inside the fragment stay.
    """
    light = lab[:, :, 0]
    chroma = np.hypot(lab[:, :, 1] - bg_median[1], lab[:, :, 2] - bg_median[2])
    k = max(5, (min(mask.shape) // 150) | 1)
    mean = cv2.blur(light, (k, k))
    texture = np.sqrt(np.maximum(cv2.blur(light * light, (k, k)) - mean * mean, 0))
    shadow = (light < bg_median[0]) & (chroma < 7.0) & (texture < 4.0)
    table = ((mask == 0) | shadow).astype(np.uint8)
    _, labels = cv2.connectedComponents(table, connectivity=4)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    outside = np.isin(labels, np.setdiff1d(edge, [0]))
    return np.where(outside, 0, mask).astype(np.uint8)


def extract_fragment_mask(
    bgr: np.ndarray, alpha: np.ndarray | None = None
) -> MaskExtractionResult:
    """Segment a single fragment from a uniform matte background (TZ Section 9.1).

    Preserves internal holes via hierarchy contours and rejects frames with:
    - no discernible foreground object,
    - object clipped by the image frame edge, or
    - multiple large separate fragments in a single photo (TZ T03).
    """
    h, w = bgr.shape[:2]
    total_area = float(h * w)

    if alpha is not None and np.any(alpha < 250):
        raw_mask = np.where(alpha >= 128, 255, 0).astype(np.uint8)
    else:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        border = max(4, min(h, w) // 25)
        top = lab[:border, :, :].reshape(-1, 3)
        bottom = lab[h - border :, :, :].reshape(-1, 3)
        left = lab[:, :border, :].reshape(-1, 3)
        right = lab[:, w - border :, :].reshape(-1, 3)
        border_pixels = np.vstack([top, bottom, left, right])

        bg_median = np.median(border_pixels, axis=0)
        border_dist = np.linalg.norm(border_pixels - bg_median, axis=1)
        bg_spread = float(np.percentile(border_dist, 95))

        dist_map = np.linalg.norm(lab - bg_median, axis=2)
        adaptive_dist_thresh = max(10.0, bg_spread + 6.0)
        if bg_spread < 12.0:
            # Uniform matte studio background: trust border statistics directly
            final_thresh = adaptive_dist_thresh
        else:
            dist_u8 = np.clip(dist_map * (255.0 / max(float(dist_map.max()), 1.0)), 0, 255).astype(
                np.uint8
            )
            otsu_thresh, _ = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            otsu_in_lab = (otsu_thresh / 255.0) * max(float(dist_map.max()), 1.0)
            final_thresh = max(adaptive_dist_thresh, min(otsu_in_lab, 26.0))
        raw_mask = np.where(dist_map >= final_thresh, 255, 0).astype(np.uint8)
        raw_mask = _remove_cast_shadow(raw_mask, lab, bg_median)

    # Clean small noise while preserving sharp fragment boundaries
    k_size = max(3, (min(h, w) // 180) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    # Analyze external contours and preserve internal holes (RETR_CCOMP)
    contours, hierarchy = cv2.findContours(cleaned, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return MaskExtractionResult(
            mask=np.zeros((h, w), dtype=np.uint8),
            valid=False,
            reason="Не вдалося відокремити фрагмент від фону. Повторіть зйомку на контрастному матовому тлі.",
            foreground_ratio=0.0,
            component_count=0,
        )

    hier = hierarchy[0]
    external_indices = [i for i in range(len(contours)) if hier[i][3] == -1]
    external_areas = [(i, cv2.contourArea(contours[i])) for i in external_indices]
    external_areas.sort(key=lambda pair: pair[1], reverse=True)

    # Filter out tiny specks (< 0.5% of image area)
    significant = [(i, area) for i, area in external_areas if area >= total_area * 0.005]
    if not significant:
        return MaskExtractionResult(
            mask=np.zeros((h, w), dtype=np.uint8),
            valid=False,
            reason="Об'єкт занадто малий або зливається з фоном. Повторіть зйомку ближче.",
            foreground_ratio=0.0,
            component_count=0,
        )

    largest_idx, largest_area = significant[0]

    # Reconstruct mask with largest external contour + its internal holes
    final_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(final_mask, contours, largest_idx, 255, thickness=cv2.FILLED)
    child_idx = hier[largest_idx][2]
    while child_idx != -1:
        if cv2.contourArea(contours[child_idx]) >= total_area * 0.0005:
            cv2.drawContours(final_mask, contours, child_idx, 0, thickness=cv2.FILLED)
        child_idx = hier[child_idx][0]

    fg_ratio = float(np.count_nonzero(final_mask)) / total_area

    # Check for multiple large separate objects in one frame (TZ 9.1 & T03)
    if len(significant) >= 2 and significant[1][1] >= max(largest_area * 0.22, total_area * 0.015):
        return MaskExtractionResult(
            mask=cleaned,
            valid=False,
            reason="У кадрі виявлено кілька окремих великих уламків. Для P0 зніміть кожен фрагмент окремо.",
            foreground_ratio=fg_ratio,
            component_count=len(significant),
        )

    # Check for clipped edges (foreground touching frame boundary) (TZ 9.1 & T03)
    edge_band = np.concatenate(
        [
            final_mask[0, :],
            final_mask[h - 1, :],
            final_mask[:, 0],
            final_mask[:, w - 1],
        ]
    )
    edge_touch_ratio = float(np.count_nonzero(edge_band)) / float(edge_band.size)
    if edge_touch_ratio > 0.025:
        return MaskExtractionResult(
            mask=final_mask,
            valid=False,
            reason="Край уламка обрізаний межею кадру. Перезніміть фрагмент із відступом від країв.",
            foreground_ratio=fg_ratio,
            component_count=len(significant),
        )

    return MaskExtractionResult(
        mask=final_mask,
        valid=True,
        reason=None,
        foreground_ratio=fg_ratio,
        component_count=len(significant),
    )


def split_multiple_fragments(
    bgr: np.ndarray,
    alpha: np.ndarray | None = None,
    margin_px: int = 24,
    max_shards: int = 16,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a multi-fragment photo on a matte table into individual padded (bgr, mask) crops.

    Preserves internal holes for each contour and pads every crop with the estimated
    matte background color so each shard passes single-fragment quality checks cleanly.
    """
    h, w = bgr.shape[:2]
    total_area = float(h * w)

    # Estimate uniform background color in BGR from border strip
    border = max(4, min(h, w) // 25)
    b_pixels = np.vstack(
        [
            bgr[:border, :, :].reshape(-1, 3),
            bgr[h - border :, :, :].reshape(-1, 3),
            bgr[:, :border, :].reshape(-1, 3),
            bgr[:, w - border :, :].reshape(-1, 3),
        ]
    )
    bg_bgr = np.median(b_pixels, axis=0).astype(np.uint8)

    mask_res = extract_fragment_mask(bgr, alpha)
    cleaned = mask_res.mask
    contours, hierarchy = cv2.findContours(cleaned, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return []

    hier = hierarchy[0]
    external = [
        (i, cv2.contourArea(contours[i]), cv2.boundingRect(contours[i]))
        for i in range(len(contours))
        if hier[i][3] == -1 and cv2.contourArea(contours[i]) >= total_area * 0.005
    ]
    if len(external) <= 1:
        return []

    # Sort top-to-bottom, left-to-right for deterministic F-001..F-00N ordering
    external.sort(key=lambda item: (item[2][1] // max(1, h // 4), item[2][0]))
    results: list[tuple[np.ndarray, np.ndarray]] = []

    for idx, _area, (x, y, bw, bh) in external[:max_shards]:
        single_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(single_mask, contours, idx, 255, thickness=cv2.FILLED)
        child = hier[idx][2]
        while child != -1:
            if cv2.contourArea(contours[child]) >= total_area * 0.0005:
                cv2.drawContours(single_mask, contours, child, 0, thickness=cv2.FILLED)
            child = hier[child][0]

        out_w = bw + margin_px * 2
        out_h = bh + margin_px * 2
        crop_bgr = np.empty((out_h, out_w, 3), dtype=np.uint8)
        crop_bgr[:, :] = bg_bgr
        crop_mask = np.zeros((out_h, out_w), dtype=np.uint8)

        sub_bgr = bgr[y : y + bh, x : x + bw]
        sub_mask = single_mask[y : y + bh, x : x + bw]
        fg = sub_mask > 0
        dest_roi = crop_bgr[margin_px : margin_px + bh, margin_px : margin_px + bw]
        dest_roi[fg] = sub_bgr[fg]
        crop_mask[margin_px : margin_px + bh, margin_px : margin_px + bw] = sub_mask
        results.append((crop_bgr, crop_mask))

    return results
