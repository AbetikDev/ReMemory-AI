"""Hypothetical completion of lost areas (L03, L04): from the archive, surviving symmetry, or AI.

Archive and symmetry only copy real pixels, and what has no source stays empty. AI is applied after
symmetry, to the remainder; those pixels are invented and are therefore marked separately.
The result belongs to the "Hypothesis" layer only and never counts as confirmed coverage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

# Similarity of the surviving surroundings (-1..1) below which a copied area is not proposed
MIN_SIMILARITY = 0.45
_COARSE_SIDE = 320
_RING_PX = 45


@dataclass(frozen=True)
class Hypothesis:
    """Filled pixels (BGRA, transparent elsewhere) and where they came from."""

    image: np.ndarray
    filled_percent: float  # share of the lost area
    similarity: float | None
    sources: list[dict[str, Any]] = field(default_factory=list)
    invented: np.ndarray | None = None  # pixels painted by AI


def _relief(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Local structure without the slow change of light across the photo."""
    gray = gray.astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), sigma)
    spread = np.sqrt(cv2.GaussianBlur(detail * detail, (0, 0), sigma)) + 4.0
    return detail / spread


def _similarity(a: np.ndarray, b: np.ndarray, where: np.ndarray) -> float:
    """Normalised correlation of two images on the given pixels."""
    if np.count_nonzero(where) < 60:
        return -1.0
    x, y = a[where], b[where]
    x, y = x - x.mean(), y - y.mean()
    norm = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum()) / norm if norm > 1e-6 else -1.0


def _place(image: np.ndarray, mirror: bool, dx: int, dy: int) -> np.ndarray:
    """Image mirrored about its own centre line, then shifted; empty where nothing lands."""
    height, width = image.shape[:2]
    source = image[:, ::-1] if mirror else image
    out = np.zeros_like(image)
    if abs(dx) >= width or abs(dy) >= height:
        return out
    x0, x1, y0, y1 = max(0, dx), min(width, width + dx), max(0, dy), min(height, height + dy)
    out[y0:y1, x0:x1] = source[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
    return out


def _candidates(relief: np.ndarray, alive: np.ndarray) -> list[tuple[bool, int, int]]:
    """Mirror axes and horizontal repeats that explain the surviving part best, coarse scale."""
    height, width = relief.shape
    total = np.count_nonzero(alive)
    found: list[tuple[float, bool, int, int]] = []
    for mirror in (True, False):
        scores: list[tuple[float, int]] = []
        for dx in range(-int(width * 0.7), int(width * 0.7) + 1):
            if not mirror and abs(dx) < width * 0.04:
                continue  # an image always resembles itself
            both = alive & _place(alive, mirror, dx, 0)
            if np.count_nonzero(both) < 0.12 * total:
                continue
            scores.append((_similarity(relief, _place(relief, mirror, dx, 0), both), dx))
        scores.sort(reverse=True)
        kept: list[int] = []
        for score, dx in scores:
            if all(abs(dx - other) > 4 for other in kept):
                kept.append(dx)
                found.append((score, mirror, dx, 0))
            if len(kept) == 5:
                break
    found.sort(reverse=True)
    return [(mirror, dx, dy) for _, mirror, dx, dy in found]


def _refine(
    relief: np.ndarray, alive: np.ndarray, near: np.ndarray, start: tuple[bool, int, int], reach: int
) -> tuple[float, int, int]:
    mirror, dx0, dy0 = start
    best = (-1.0, dx0, dy0)
    for dy in range(dy0 - reach, dy0 + reach + 1):
        for dx in range(dx0 - reach, dx0 + reach + 1):
            both = near & _place(alive, mirror, dx, dy)
            best = max(best, (_similarity(relief, _place(relief, mirror, dx, dy), both), dx, dy))
    return best


def _match_tone(source: np.ndarray, target: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Shift the colours of `source` to those of `target`, compared on the given pixels."""
    if np.count_nonzero(where) < 60:
        return source
    lab_s = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_t = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_s += np.median(lab_t[where], axis=0) - np.median(lab_s[where], axis=0)
    return cv2.cvtColor(np.clip(lab_s, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def complete_from_archive(
    archive_bgr: np.ndarray, now_bgr: np.ndarray, lost: np.ndarray, counted: np.ndarray | None = None
) -> Hypothesis:
    """Fill the lost area with the archive photo, toned to the surviving part of today's photo."""
    lost = lost > 0
    if counted is not None:
        lost = lost & (counted > 0)
    alive = ~lost if counted is None else ~lost & (counted > 0)
    toned = _match_tone(archive_bgr, now_bgr, alive)
    image = np.dstack([toned, np.where(lost, 255, 0).astype(np.uint8)])
    return Hypothesis(image, 100.0 if lost.any() else 0.0, None, [{"kind": "archive"}])


def complete_from_symmetry(
    now_bgr: np.ndarray, lost: np.ndarray, counted: np.ndarray | None = None
) -> Hypothesis:
    """Fill the lost area with surviving matter that mirrors or repeats it.

    A source is accepted only if the surviving surroundings of the lost place look like the
    surroundings of the source, so an object without symmetry stays unfilled.
    """
    height, width = lost.shape
    lost = lost > 0
    inside = np.ones_like(lost) if counted is None else counted > 0
    lost &= inside
    alive = inside & ~cv2.dilate(lost.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    image = np.zeros((height, width, 4), np.uint8)
    if not lost.any() or not alive.any():
        return Hypothesis(image, 0.0, None)

    gray = cv2.cvtColor(now_bgr, cv2.COLOR_BGR2GRAY)
    k = min(1.0, _COARSE_SIDE / max(height, width))
    size = (max(8, round(width * k)), max(8, round(height * k)))
    small = _relief(cv2.resize(gray, size, interpolation=cv2.INTER_AREA), 6)
    small_alive = cv2.resize(alive.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

    # Half size is enough to place a source to about a pixel
    k2 = min(1.0, 800 / max(height, width))
    size2 = (max(8, round(width * k2)), max(8, round(height * k2)))
    middle = _relief(cv2.resize(gray, size2, interpolation=cv2.INTER_AREA), 10)
    middle_alive = cv2.resize(alive.astype(np.uint8), size2, interpolation=cv2.INTER_NEAREST) > 0
    middle_lost = cv2.resize(lost.astype(np.uint8), size2, interpolation=cv2.INTER_NEAREST)
    ring = max(9, round(_RING_PX * k2 * max(height, width) / 1000)) * 2 + 1
    near = cv2.dilate(middle_lost, np.ones((ring, ring), np.uint8)).astype(bool) & middle_alive

    placed: list[tuple[float, bool, int, int]] = []
    for mirror, dx, dy in _candidates(small, small_alive):
        start = (mirror, round(dx * size2[0] / size[0]), round(dy * size2[1] / size[1]))
        score, mx, my = _refine(middle, middle_alive, near, start, 4)
        if score >= MIN_SIMILARITY:
            placed.append((score, mirror, round(mx / k2), round(my / k2)))
    placed.sort(reverse=True)

    todo = lost.copy()
    sources: list[dict[str, Any]] = []
    weighted = 0.0
    band = cv2.dilate(lost.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool) & alive
    for score, mirror, dx, dy in placed:
        take = todo & _place(alive, mirror, dx, dy)
        count = int(np.count_nonzero(take))
        if count < 0.02 * np.count_nonzero(lost):
            continue
        moved = _place(now_bgr, mirror, dx, dy)
        moved = _match_tone(moved, now_bgr, band & _place(alive, mirror, dx, dy))
        image[take, :3] = moved[take]
        image[take, 3] = 255
        todo &= ~take
        weighted += score * count
        source: dict[str, Any] = {
            "kind": "mirror" if mirror else "repeat",
            "share_percent": round(100.0 * count / np.count_nonzero(lost), 1),
            "similarity": round(score, 2),
        }
        # Mirror: x -> width - 1 - x + dx, so the axis is halfway
        source["axis_x" if mirror else "shift_x"] = round((width - 1 + dx) / 2) if mirror else dx
        sources.append(source)

    filled = int(np.count_nonzero(lost)) - int(np.count_nonzero(todo))
    return Hypothesis(
        image,
        round(100.0 * filled / np.count_nonzero(lost), 1),
        round(weighted / filled, 2) if filled else None,
        sources,
    )


def complete_with_ai(now_bgr: np.ndarray, lost: np.ndarray, counted: np.ndarray | None = None) -> Hypothesis:
    """Surviving symmetry first, then AI paints only what symmetry could not explain."""
    from vision.inpaint import paint_hole

    copied = complete_from_symmetry(now_bgr, lost, counted)
    lost = lost > 0
    if counted is not None:
        lost = lost & (counted > 0)
    known = copied.image[..., 3] > 0
    rest = lost & ~known
    if not rest.any():
        return copied
    base = now_bgr.copy()
    base[known] = copied.image[known, :3]
    image = copied.image.copy()
    image[rest, :3] = paint_hole(base, rest)[rest]
    image[rest, 3] = 255
    share = round(100.0 * np.count_nonzero(rest) / np.count_nonzero(lost), 1)
    return Hypothesis(image, 100.0, copied.similarity, [*copied.sources, {"kind": "ai", "share_percent": share}], rest)


def mark_invented(made: Hypothesis) -> np.ndarray:
    """The layer with a pink line around what AI painted."""
    if made.invented is None:
        return made.image
    image = made.image.copy()
    outline, _ = cv2.findContours(made.invented.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    line = np.zeros(made.invented.shape, np.uint8)
    cv2.drawContours(line, outline, -1, 255, max(2, image.shape[1] // 500))
    image[(line > 0) & (made.image[..., 3] > 0)] = (*_AI_COLOUR, 255)
    return image


_AI_COLOUR = (190, 90, 255)  # BGR
_STAMP = {
    "uk": {
        "archive": "ГІПОТЕЗА: втрачене показано за архівним фото. Не є підтвердженим станом.",
        "symmetry": "ГІПОТЕЗА: втрачене показано за симетрією вцілілого. Не є підтвердженим станом.",
        "ai": "ГІПОТЕЗА: у рожевому контурі домальовано ШІ, решта за симетрією. Не є підтвердженим станом.",
        "ai_only": "ГІПОТЕЗА: втрачене домальовано ШІ. Не є підтвердженим станом.",
        "mark": "ГІПОТЕЗА",
    },
    "en": {
        "archive": "HYPOTHESIS: the lost part is shown from the archive photo. Not a confirmed state.",
        "symmetry": "HYPOTHESIS: the lost part is shown from surviving symmetry. Not a confirmed state.",
        "ai": "HYPOTHESIS: painted by AI inside the pink line, the rest from symmetry. Not a confirmed state.",
        "ai_only": "HYPOTHESIS: the lost part is painted by AI. Not a confirmed state.",
        "mark": "HYPOTHESIS",
    },
}


def stamp_hypothesis(now_bgr: np.ndarray, made: Hypothesis, method: str, lang: str = "uk") -> np.ndarray:
    """Today's photo with the completion, its border, a watermark and a caption (TZ 6.3)."""
    from PIL import Image, ImageDraw

    from vision.pdf_report import _load_font

    height, width = now_bgr.shape[:2]
    filled = made.image[..., 3] > 0
    out = now_bgr.copy()
    out[filled] = mark_invented(made)[filled, :3]
    outline, _ = cv2.findContours(filled.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, outline, -1, (255, 116, 168), max(2, width // 600), cv2.LINE_AA)

    text = _STAMP[lang]
    if made.invented is not None and len(made.sources) == 1:
        method = "ai_only"
    size = max(14, width // 62)
    foot = round(size * 2.4)
    page = Image.new("RGB", (width, height + foot), (28, 24, 34))
    page.paste(Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)), (0, 0))
    marks = Image.new("L", page.size, 0)
    draw = ImageDraw.Draw(marks)
    font = _load_font(size, bold=True)
    for row, y in enumerate(range(size * 2, height, size * 7)):
        for x in range((row % 2) * size * 8 - size * 4, width, size * 16):
            draw.text((x, y), text["mark"], fill=150, font=font)
    # The watermark lies on completed areas only
    inside = Image.fromarray(np.vstack([filled, np.zeros((foot, width), bool)]))
    marks.paste(0, mask=Image.fromarray(~np.array(inside)))
    page.paste((255, 255, 255), mask=marks)
    ImageDraw.Draw(page).text((size, height + round(size * 0.6)), text[method], fill=(222, 200, 255), font=font)
    return cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)
