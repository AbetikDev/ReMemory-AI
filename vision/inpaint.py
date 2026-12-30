"""LaMa inpainting: paint a hole so that it continues what surrounds it (L04, method "AI").

The network runs locally. It has no idea what was really there, so its output is only ever a hypothesis.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from threading import Lock
from typing import Any

import cv2
import numpy as np

from vision.weights import LAMA, weights_dir

_MAX_SIDE = 768  # of one crop; more costs memory (10 GB at 1600) and gains little
_MIN_CONTEXT = 96
_GROW_PX = 9  # the rim of a hole is half ruin, half matter, and would stain the painting
_one_at_a_time = Lock()


@lru_cache(maxsize=1)
def _model() -> Any:
    import torch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # the weights exist only as TorchScript
        return torch.jit.load(str(weights_dir() / LAMA.file_name), map_location="cpu").eval()


def _windows(hole: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Crops (x0, y0, x1, y1) with surroundings; crops that overlap are painted together."""
    height, width = hole.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
    boxes = []
    for x, y, w, h, _ in stats[1:count]:
        pad = max(_MIN_CONTEXT, int(0.5 * max(w, h)))
        boxes.append((max(0, x - pad), max(0, y - pad), min(width, x + w + pad), min(height, y + h + pad)))
    merged = True
    while merged:
        merged = False
        kept: list[tuple[int, int, int, int]] = []
        for box in boxes:
            for i, other in enumerate(kept):
                joint = (*np.minimum(box[:2], other[:2]), *np.maximum(box[2:], other[2:]))
                meet = box[0] < other[2] and other[0] < box[2] and box[1] < other[3] and other[1] < box[3]
                # Joined only while the crop still fits at full detail
                if meet and max(joint[2] - joint[0], joint[3] - joint[1]) <= _MAX_SIDE:
                    kept[i] = joint
                    merged = True
                    break
            else:
                kept.append(box)
        boxes = kept
    return [tuple(int(v) for v in box) for box in boxes]


def _paint_window(bgr: np.ndarray, hole: np.ndarray) -> np.ndarray:
    import torch

    height, width = hole.shape
    k = min(1.0, _MAX_SIDE / max(height, width))
    size = (max(8, round(width * k)), max(8, round(height * k)))
    image = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    mask = (cv2.resize(hole.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.01).astype(np.float32)
    pad = ((0, -size[1] % 8), (0, -size[0] % 8))
    image = np.pad(image, (*pad, (0, 0)), "symmetric")
    mask = np.pad(mask, pad, "symmetric")
    rgb = torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    with torch.inference_mode():
        out = _model()(rgb, torch.from_numpy(mask)[None, None])[0].permute(1, 2, 0).numpy()
    out = (out[: size[1], : size[0], ::-1].clip(0, 1) * 255).round().astype(np.uint8)
    return out if k == 1.0 else cv2.resize(out, (width, height), interpolation=cv2.INTER_CUBIC)


def paint_hole(bgr: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Copy of the image with the pixels of `hole` painted; every other pixel is unchanged."""
    hole = hole > 0
    out = bgr.copy()
    if not hole.any():
        return out
    grown = cv2.dilate(hole.astype(np.uint8), np.ones((_GROW_PX, _GROW_PX), np.uint8)) > 0
    left = grown.copy()
    # Small holes first: they then serve as surroundings for the large ones
    windows = sorted(_windows(grown), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    with _one_at_a_time:
        for x0, y0, x1, y1 in windows:
            area = np.s_[y0:y1, x0:x1]
            if not left[area].any():
                continue
            painted = _paint_window(out[area], left[area])
            take = left[area]
            out[area][take] = painted[take]
            left[area] = False
    out[~hole] = bgr[~hole]
    return out
