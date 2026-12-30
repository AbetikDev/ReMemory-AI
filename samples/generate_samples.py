"""Reproducible sample dataset generator for ReMemory AI.

Generates high-texture synthetic cultural heritage references and physical-style
rotated/cutout fragments on matte backgrounds so real SIFT / DISK+LightGlue CV
matching can be verified offline without private archives (TZ Section 11.1 & 15).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def generate_mosaic_reference(width: int = 1200, height: int = 800, seed: int = 42) -> np.ndarray:
    """Create a richly textured Byzantine/Ukrainian modernist mosaic panel ('Птах сонця')."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Deep cobalt ceramic tile mosaic background
    tile = 14
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            # Radial golden sun rays from (860, 260)
            dx = x - 860
            dy = y - 260
            dist = np.hypot(dx, dy)
            angle = np.arctan2(dy, dx)
            ray = int(np.floor((angle + np.pi) / (np.pi / 12))) % 2 == 0

            if dist < 170:
                base = np.array([35, 190, 245])  # golden sun (BGR)
            elif ray and dist < 520:
                base = np.array([30, 175, 230]) if (x + y) % 3 != 0 else np.array([150, 75, 25])
            else:
                base = np.array([145, 65, 20])  # deep cobalt blue

            jitter = rng.integers(-22, 23, size=3)
            color = np.clip(base + jitter, 0, 255).astype(np.uint8)
            cv2.rectangle(img, (x + 1, y + 1), (x + tile - 2, y + tile - 2), color.tolist(), -1)

    # Stylized stylized Sunbird wing & body with distinct unique motifs
    pts_wing = np.array(
        [[210, 180], [490, 260], [640, 390], [450, 560], [230, 460]], dtype=np.int32
    )
    cv2.fillPoly(img, [pts_wing], (215, 232, 242))
    for i in range(18):
        p1 = (240 + i * 22, 210 + (i % 5) * 45)
        p2 = (p1[0] + 55, p1[1] + 28)
        col = (40, 180, 240) if i % 3 == 0 else (35, 55, 195) if i % 3 == 1 else (160, 110, 40)
        cv2.line(img, p1, p2, col, 6)
        cv2.circle(img, p1, 10, (25, 35, 45), 2)

    # Floral red motifs on left and bottom-right for distinct regional keypoints
    for cx, cy in [(170, 320), (220, 540), (960, 620), (740, 650)]:
        for k in range(7):
            ang = k * (2 * np.pi / 7) + cx * 0.01
            px = int(cx + np.cos(ang) * 48)
            py = int(cy + np.sin(ang) * 48)
            cv2.ellipse(img, (px, py), (22, 12), int(np.degrees(ang)), 0, 360, (35, 45, 210), -1)
            cv2.ellipse(img, (px, py), (22, 12), int(np.degrees(ang)), 0, 360, (20, 25, 35), 2)
        cv2.circle(img, (cx, cy), 14, (45, 210, 245), -1)

    # Grout grid texture & unique geometric markings for strong local descriptors
    for y in range(0, height, tile):
        cv2.line(img, (0, y), (width, y), (35, 38, 40), 1)
    for x in range(0, width, tile):
        cv2.line(img, (x, 0), (x, height), (35, 38, 40), 1)

    # Add fine ceramic surface grain
    noise = rng.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def generate_facade_reference(width: int = 1200, height: int = 800, seed: int = 99) -> np.ndarray:
    """Create an architectural facade reference with two angled walls (Plane A & Plane B)."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), (42, 48, 52), dtype=np.uint8)

    # Plane A (left wall: x in 60..580, y in 120..740)
    cv2.rectangle(img, (60, 120), (580, 740), (165, 185, 200), -1)
    # Plane B (right wall: x in 620..1140, y in 140..740)
    cv2.rectangle(img, (620, 140), (1140, 740), (140, 162, 178), -1)

    # Masonry courses & distinct carved stone reliefs
    for y in range(130, 740, 26):
        cv2.line(img, (60, y), (580, y), (95, 110, 122), 2)
        cv2.line(img, (620, y), (1140, y), (80, 95, 108), 2)

    # Unique architectural medallions & cornices on Plane A
    for idx, (wx, wy) in enumerate([(140, 220), (340, 220), (140, 470), (340, 470)]):
        cv2.rectangle(img, (wx, wy), (wx + 150, wy + 180), (65, 72, 80), -1)
        cv2.rectangle(img, (wx - 12, wy - 18), (wx + 162, wy + 190), (205, 220, 232), 4)
        # Distinct carved stone relief per window bay
        for k in range(5 + idx * 2):
            ang = k * 0.7 + idx * 1.1
            cx = int(wx + 25 + (k * 29) % 110)
            cy = int(wy + 20 + (k * 37) % 145)
            cv2.circle(img, (cx, cy), 6 + (k % 5), (175, 195, 210), 2)
            cv2.line(
                img,
                (cx - 12, cy),
                (int(cx + np.cos(ang) * 18), int(cy + np.sin(ang) * 18)),
                (215, 225, 235),
                2,
            )

    # Distinct pilasters & balustrade carvings on Plane B
    for idx, bx in enumerate([660, 820, 980]):
        cv2.rectangle(img, (bx, 180), (bx + 110, 680), (125, 145, 160), -1)
        cv2.rectangle(img, (bx, 180), (bx + 110, 680), (60, 72, 82), 3)
        for r in range(6):
            cy = 220 + r * 72
            cv2.drawMarker(
                img,
                (bx + 55 + (idx - 1) * 10, cy),
                (215, 225, 235),
                markerType=(idx + r) % 4,
                markerSize=24,
                thickness=2,
            )

    noise = rng.normal(0, 11, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def cut_fragment_on_matte_bg(
    ref_bgr: np.ndarray,
    center_xy: tuple[int, int],
    radius_xy: tuple[int, int],
    angle_deg: float = 0.0,
    bg_color: tuple[int, int, int] = (238, 240, 242),
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut an irregular polygonal fragment from ref_bgr, rotate it, and place it on a clean matte table."""
    rng = np.random.default_rng(seed)
    cx, cy = center_xy
    rx, ry = radius_xy

    # Create irregular polygon mask in reference coordinates
    angles = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    radii_jitter = rng.uniform(0.78, 1.05, size=len(angles))
    poly_ref = np.stack(
        [
            cx + np.cos(angles) * rx * radii_jitter,
            cy + np.sin(angles) * ry * radii_jitter,
        ],
        axis=1,
    ).astype(np.float32)

    pad = 45
    canvas_w = int(rx * 2.6 + pad * 2)
    canvas_h = int(ry * 2.6 + pad * 2)
    frag_cx, frag_cy = canvas_w / 2.0, canvas_h / 2.0

    # Build exact affine matrix mapping reference -> fragment image
    M_to_center = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    rad = np.radians(angle_deg)
    M_rot = np.array(
        [[np.cos(rad), -np.sin(rad), 0], [np.sin(rad), np.cos(rad), 0], [0, 0, 1]],
        dtype=np.float64,
    )
    M_to_frag = np.array([[1, 0, frag_cx], [0, 1, frag_cy], [0, 0, 1]], dtype=np.float64)
    H_ref_to_frag = M_to_frag @ M_rot @ M_to_center
    H_frag_to_ref = np.linalg.inv(H_ref_to_frag)

    ref_mask = np.zeros(ref_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(ref_mask, [np.round(poly_ref).astype(np.int32)], 255)

    warped_img = cv2.warpPerspective(ref_bgr, H_ref_to_frag, (canvas_w, canvas_h))
    warped_mask = cv2.warpPerspective(
        ref_mask, H_ref_to_frag, (canvas_w, canvas_h), flags=cv2.INTER_NEAREST
    )

    out = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)
    fg = warped_mask > 0
    out[fg] = warped_img[fg]
    return out, H_frag_to_ref


def generate_damaged_snapshot(ref_bgr: np.ndarray) -> np.ndarray:
    """Create a synthetic post-damage chronological snapshot for Loss Audit (L01/L02, T13)."""
    damaged = ref_bgr.copy()
    h, w = damaged.shape[:2]
    # Simulate collapsed/damaged right-middle structural zone (~30% area)
    damage_poly = np.array(
        [
            [int(w * 0.52), int(h * 0.14)],
            [int(w * 0.90), int(h * 0.18)],
            [int(w * 0.88), int(h * 0.84)],
            [int(w * 0.55), int(h * 0.82)],
            [int(w * 0.48), int(h * 0.50)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(damaged, [damage_poly], (42, 48, 58))
    rng = np.random.default_rng(77)
    rubble = rng.integers(30, 95, size=damaged.shape, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [damage_poly], 255)
    damaged[mask > 0] = rubble[mask > 0]
    return damaged


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "generated"
    mosaic_dir = out_dir / "sunbird_mosaic"
    facade_dir = out_dir / "palace_facade"
    mosaic_dir.mkdir(parents=True, exist_ok=True)
    facade_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sunbird Mosaic reference + 4 rotated fragments
    mosaic_ref = generate_mosaic_reference()
    cv2.imwrite(str(mosaic_dir / "reference.png"), mosaic_ref)
    specs = [
        ("F-001_wing.png", (420, 350), (130, 110), 28.0, 11),
        ("F-002_sun.png", (850, 260), (135, 120), -18.0, 12),
        ("F-003_flower.png", (200, 360), (125, 115), 90.0, 13),
        ("F-004_tail.png", (760, 620), (140, 110), 145.0, 14),
    ]
    for fname, center, rad, ang, seed in specs:
        frag_img, _ = cut_fragment_on_matte_bg(mosaic_ref, center, rad, ang, seed=seed)
        cv2.imwrite(str(mosaic_dir / fname), frag_img)

    # 2. Palace Facade reference + 2 fragments + damaged chronological snapshot
    facade_ref = generate_facade_reference()
    cv2.imwrite(str(facade_dir / "reference.png"), facade_ref)
    cv2.imwrite(str(facade_dir / "snapshot_2026_damage.png"), generate_damaged_snapshot(facade_ref))
    f_specs = [
        ("B-001_planeA_window.png", (220, 310), (120, 120), 12.0, 21),
        ("B-002_planeB_pilaster.png", (880, 420), (125, 125), -15.0, 22),
    ]
    for fname, center, rad, ang, seed in f_specs:
        frag_img, _ = cut_fragment_on_matte_bg(facade_ref, center, rad, ang, seed=seed)
        cv2.imwrite(str(facade_dir / fname), frag_img)

    print(f"Generated sample datasets in {out_dir}")


if __name__ == "__main__":
    main()
