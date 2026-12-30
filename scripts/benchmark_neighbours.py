"""Neighbour search on simulated breaks of the sample photos.

Usage: python -m scripts.benchmark_neighbours   (about a minute)

Pieces are cut along random jagged lines, turned, and "photographed" at one scale.
Real breaks lose material and are lit differently, so expect fewer pairs on them.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vision.neighbours import MIN_SCORE, find_neighbours
from vision.preprocess import extract_fragment_mask

PHOTOS = Path(__file__).resolve().parents[1] / "samples" / "photos"
SOURCES = ("reference_sunbird.png", "reference_dove.jpg", "reference_facade.jpg")
# Pieces are numbered row by row in a grid of 2 rows and 3 columns
TRUE_PAIRS = {(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)}


def _jagged(rng: np.random.Generator, length: int) -> np.ndarray:
    line = np.zeros(length, np.float32)
    for amplitude, smooth in ((22, 14), (7, 4)):
        wave = cv2.GaussianBlur(rng.normal(0, 1, (1, length)).astype(np.float32), (0, 0), smooth)[0]
        line += wave / np.abs(wave).max() * amplitude
    return line


def break_photo(photo: np.ndarray, seed: int, worn_px: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Six turned pieces: (picture on a pale table, 3x3 matrix photo -> piece)."""
    rng = np.random.default_rng(seed)
    h, w = photo.shape[:2]
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    label = np.zeros((h, w), int)
    for cut in (w / 3, 2 * w / 3):
        label += x > (cut + _jagged(rng, h))[:, None]
    label += 3 * (y > (h / 2 + _jagged(rng, w))[None, :])
    pieces = []
    for k in range(6):
        mask = np.where(label == k, 255, 0).astype(np.uint8)
        mask[:3] = mask[-3:] = 0
        mask[:, :3] = mask[:, -3:] = 0
        if worn_px:
            mask = cv2.erode(mask, np.ones((worn_px, worn_px), np.uint8))
        ys, xs = np.nonzero(mask)
        centre = (float(xs.mean()), float(ys.mean()))
        side = int(np.hypot(np.ptp(xs), np.ptp(ys)) * 1.25) + 40
        turn = cv2.getRotationMatrix2D(centre, float(rng.uniform(-180, 180)), 1)
        turn[:, 2] += side / 2 - np.array(centre)
        picture = np.full((side, side, 3), (241, 239, 238), np.uint8)
        inside = cv2.warpAffine(mask, turn, (side, side)) > 127
        picture[inside] = cv2.warpAffine(photo, turn, (side, side), flags=cv2.INTER_CUBIC)[inside]
        pieces.append((picture, np.vstack([turn, [0, 0, 1]])))
    return pieces


def _prepared(pieces: list[tuple[str, np.ndarray]]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    return [(name, picture, extract_fragment_mask(picture).mask) for name, picture in pieces]


def main() -> None:
    photos = {}
    for name in SOURCES:
        photo = cv2.imread(str(PHOTOS / name))
        k = 1000 / photo.shape[1]
        photos[name] = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)

    for name, photo in photos.items():
        found = false = 0
        for seed in range(100, 106):
            pieces = break_photo(photo, seed, (0, 3, 5)[seed % 3])
            for pair in find_neighbours(_prepared([(str(i), p) for i, (p, _) in enumerate(pieces)])):
                a, b = int(pair["fragment_a"]), int(pair["fragment_b"])
                truth = pieces[a][1] @ np.linalg.inv(pieces[b][1])
                side = pieces[b][0].shape[0]
                probe = np.array([[side * 0.3, side * 0.3, 1], [side * 0.7, side * 0.7, 1]]).T
                shift = np.abs((truth - np.array(pair["H"])) @ probe).max()
                if (min(a, b), max(a, b)) in TRUE_PAIRS and shift < 15:
                    found += 1
                else:
                    false += 1
        print(f"{name}: found {found} of {6 * len(TRUE_PAIRS)} true pairs, {false} false")

    false = 0
    for r in range(4):
        mixed = [
            (f"{q}-{k}", break_photo(photo, 900 + 10 * r + q + 3 * k)[k][0])
            for q, photo in enumerate(photos.values())
            for k in (r % 6, (r + 4) % 6)
        ]
        false += len(find_neighbours(_prepared(mixed)))
    print(f"pieces of different breaks: {false} false pairs of 60 (threshold {MIN_SCORE})")


if __name__ == "__main__":
    main()
