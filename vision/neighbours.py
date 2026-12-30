"""Search for fragments that touch each other, without any archive photo.

Two broken edges fit when one is the other's outline walked backwards and the picture goes on
across the break. Photos must show the pieces at the same scale. Every pair is only a suggestion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import cv2
import numpy as np

_POINTS = 240  # contour samples on the largest fragment; smaller for pairs with a small piece
_FINEST = 160  # at least this many steps around the smaller piece of a pair
_STARTS = 30  # places tried for every pair
_MIN_ARC = 0.10  # shortest shared edge, as a share of the smaller contour


@dataclass(frozen=True)
class Edge:
    """Closed contour sampled at a constant step, with the shape and colour along it."""

    points: np.ndarray  # N x 2, pixels of the original photo
    turning: np.ndarray  # direction change around each point, at several distances
    colour: np.ndarray  # LAB just inside the edge
    outline: np.ndarray  # every pixel of the contour
    lookup: tuple[np.ndarray, np.ndarray]  # nearest contour pixel for the area around, its corner


def _resample(contour: np.ndarray, step: float) -> np.ndarray:
    closed = np.vstack([contour, contour[:1]]).astype(np.float64)
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    count = max(24, int(round(along[-1] / step)))
    at = np.linspace(0, along[-1], count, endpoint=False)
    return np.column_stack([np.interp(at, along, closed[:, k]) for k in (0, 1)])


def outer_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(
        np.where(mask > 127, 255, 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    # One walking direction for every fragment
    x, y = contour[:, 0], contour[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        contour = contour[::-1]
    return contour


def _nearest_map(contour: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    margin = int(4 * step) + 2
    corner = contour.min(axis=0) - margin
    size = (np.ptp(contour, axis=0) + 2 * margin + 1).astype(int)
    field = np.ones((size[1], size[0]), np.uint8)
    at = (contour - corner).astype(int)
    field[at[:, 1], at[:, 0]] = 0
    _, labels = cv2.distanceTransformWithLabels(
        field, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    position = np.zeros(int(labels.max()) + 1, dtype=np.int64)
    position[labels[at[:, 1], at[:, 0]]] = np.arange(len(contour))
    return position[labels], corner


def describe_edge(bgr: np.ndarray, mask: np.ndarray, step: float) -> Edge | None:
    contour = outer_contour(mask)
    if contour is None or len(contour) < 40:
        return None
    pts = _resample(contour, step)
    turning = []
    for reach in (2, 4, 7):
        before = pts - np.roll(pts, reach, axis=0)
        after = np.roll(pts, -reach, axis=0) - pts
        cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
        turning.append(np.arctan2(cross, (before * after).sum(axis=1)))
    tangent = np.roll(pts, -2, axis=0) - np.roll(pts, 2, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
    inward = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), max(1.0, step / 3)), cv2.COLOR_BGR2LAB)
    samples = []
    for depth in (1.0, 1.8):
        spot = np.round(pts + inward * step * depth).astype(int)
        spot[:, 0] = np.clip(spot[:, 0], 0, mask.shape[1] - 1)
        spot[:, 1] = np.clip(spot[:, 1], 0, mask.shape[0] - 1)
        samples.append(lab[spot[:, 1], spot[:, 0]].astype(np.float64))
    return Edge(pts, np.array(turning), np.mean(samples, axis=0), contour, _nearest_map(contour, step))


def _rigid(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Rotation and shift (2 x 3) that bring src onto dst, without scale or mirror."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    turn = np.diag([1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ turn @ u.T
    return np.column_stack([r, cd - r @ cs])


def _apply(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:, :2].T + m[:, 2]


def _longest_run(close: np.ndarray, bridge: int = 3) -> np.ndarray:
    """Indices of the longest stretch of a closed contour, short breaks allowed."""
    n = len(close)
    if close.all():
        return np.arange(n)
    if not close.any():
        return np.array([], dtype=int)
    hits = np.flatnonzero(close)
    jumps = np.diff(np.append(hits, hits[0] + n))
    cuts = np.flatnonzero(jumps > bridge)
    if len(cuts) == 0:
        return hits
    order = np.roll(hits, -(cuts[0] + 1))
    runs = np.split(order, np.cumsum(np.diff(np.append(cuts, cuts[0] + len(hits))))[:-1])
    return max(runs, key=len)


def _overlap(a: Edge, b: Edge, m: np.ndarray) -> float:
    """Share of the smaller fragment covered twice."""
    corners = np.vstack([a.points, _apply(m, b.points)])
    low = corners.min(axis=0)
    k = min(1.0, 400 / max(np.ptp(corners, axis=0)))
    size = tuple(int(v) for v in np.ceil(np.ptp(corners, axis=0) * k) + 3)
    canvas = [np.zeros((size[1], size[0]), np.uint8) for _ in range(2)]
    for layer, pts in zip(canvas, (a.points, _apply(m, b.points))):
        cv2.fillPoly(layer, [np.round((pts - low) * k + 1).astype(np.int32)], 1)
    return float((canvas[0] & canvas[1]).sum()) / max(1.0, float(min(c.sum() for c in canvas)))


def match_edges(a: Edge, b: Edge, step: float) -> dict[str, Any] | None:
    """Best way to put b next to a, or None when nothing fits."""
    na, nb = len(a.points), len(b.points)
    arc = max(12, int(round(_MIN_ARC * min(na, nb))))
    if min(na, nb) < 2 * arc:
        return None
    back = np.arange(nb)[::-1]
    # Walking b backwards flips the sign of every turn
    shape = sum(
        np.abs(a.turning[k][:, None] + b.turning[k][back][None, :]) for k in range(len(a.turning))
    ) / len(a.turning)
    colour = np.linalg.norm(a.colour[:, None, :] - b.colour[back][None, :, :], axis=2)
    cost = np.minimum(shape / 0.35, 2.0) + np.minimum(colour / 30.0, 2.0)
    # Mean cost of every run of `arc` steps along both edges
    total = np.zeros_like(cost)
    for t in range(arc):
        total += np.roll(cost, (-t, -t), axis=(0, 1))
    total /= arc
    # A straight or round edge fits anywhere, so its shape proves nothing
    bend = np.abs(a.turning[1])
    lively = np.array([np.take(bend, range(i, i + arc), mode="wrap").std() for i in range(na)])
    total += np.clip(0.16 - lively, 0, None)[:, None] * 6

    look, corner = b.lookup
    limit = np.array(look.shape[1::-1]) - 1

    def touch(m: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points of a within reach of b, the nearest places on b, and their contour positions."""
        in_b = (a.points - m[:, 2]) @ m[:, :2]  # inverse of a rotation and shift
        cell = np.round(in_b - corner).astype(int)
        valid = ((cell >= 0) & (cell <= limit)).all(axis=1)
        cell = np.clip(cell, 0, limit)
        position = look[cell[:, 1], cell[:, 0]]
        spot = b.outline[position]
        on_a = _longest_run(valid & (np.linalg.norm(in_b - spot, axis=1) < reach))
        return on_a, spot[on_a], position[on_a]

    # A much longer outline offers many more places to fit by accident
    chance = min(1.0, math.sqrt(2 * min(na, nb) / max(na, nb)))
    best: dict[str, Any] | None = None
    taken = total.copy()
    for _ in range(_STARTS):
        i, j = np.unravel_index(int(np.argmin(taken)), taken.shape)
        for di in range(-4, 5):
            taken[(i + di) % na, [(j + dj) % nb for dj in range(-4, 5)]] = np.inf
        ia = (i + np.arange(arc)) % na
        ib = back[(j + np.arange(arc)) % nb]
        m = _rigid(b.points[ib], a.points[ia])
        for reach in (1.6, 1.4, 1.2, 1.0, 1.0, 1.0):  # let the shared edge grow as far as it fits
            on_a, spot, _ = touch(m, reach * step)
            if len(on_a) < arc * 0.7:
                break
            m = _rigid(spot, a.points[on_a])
        on_a, spot, position = touch(m, step)
        if len(on_a) < arc:
            continue
        overlap = _overlap(a, b, m)
        if overlap > 0.06:
            continue
        edge = a.points[on_a]
        # How far the break departs from a straight line, against how loosely the pieces meet
        wander = float(np.linalg.svd(edge - edge.mean(axis=0), compute_uv=False)[-1]) / math.sqrt(len(edge))
        gap = float(np.sqrt(np.mean((edge - _apply(m, spot)) ** 2)))
        relief = wander / (gap + 0.12 * step)
        ca, cb = a.colour[on_a], b.colour[np.minimum((position * nb / len(b.outline)).round().astype(int), nb - 1)]
        da, db = ca - ca.mean(axis=0), cb - cb.mean(axis=0)
        picture = float((da * db).sum() / (math.sqrt((da**2).sum() * (db**2).sum()) + 40.0 * len(on_a)))
        tone = float(np.linalg.norm(ca.mean(axis=0) - cb.mean(axis=0)))
        shared = len(on_a) / min(na, nb)
        # Length and character of the shared break decide; colour only supports, paint may be lost
        score = (
            (1 - math.exp(-((relief * shared / 0.85) ** 2)))
            * (0.8 + 0.2 * max(0.0, picture))
            * math.exp(-tone / 90)
            * math.exp(-overlap * 8)
            * chance
        )
        if best is None or score > best["score"]:
            best = {
                "score": round(score, 3),
                "shared_px": round(len(on_a) * step, 1),
                "shared_percent": round(100 * shared, 1),
                "gap_px": round(gap, 2),
                "edge_relief": round(relief, 1),
                "picture_match": round(picture, 2),
                "overlap_percent": round(100 * overlap, 1),
                "H": [[float(v) for v in row] for row in m] + [[0.0, 0.0, 1.0]],
            }
    return best


# Below this, pairs of unrelated pieces begin to appear (scripts/benchmark_neighbours.py)
MIN_SCORE = 0.40


def find_neighbours(
    fragments: list[tuple[str, np.ndarray, np.ndarray]], min_score: float = MIN_SCORE
) -> list[dict[str, Any]]:
    """Rank pairs of (id, photo, mask); H moves the second fragment into the frame of the first."""
    lengths = []
    for _, _, mask in fragments:
        contour = outer_contour(mask)
        lengths.append(0.0 if contour is None else cv2.arcLength(contour.astype(np.float32), True))
    if not lengths or max(lengths) == 0:
        return []
    coarse = max(lengths) / _POINTS
    edges: dict[tuple[int, float], Edge | None] = {}

    def edge(k: int, step: float) -> Edge | None:
        if (k, step) not in edges:
            edges[k, step] = describe_edge(*fragments[k][1:], step)
        return edges[k, step]

    found = []
    for i, j in combinations(range(len(fragments)), 2):
        # Tolerance follows the smaller piece, or it would "fit" into any hollow of a big one
        step = min(coarse, min(lengths[i], lengths[j]) / _FINEST)
        id_a, id_b = fragments[i][0], fragments[j][0]
        a, b = (edge(i, step), edge(j, step)) if step > 0 else (None, None)
        if a is None or b is None:
            continue
        fit = match_edges(a, b, step)
        if fit and fit["score"] >= min_score:
            found.append({"fragment_a": id_a, "fragment_b": id_b, **fit})
    return sorted(found, key=lambda p: -p["score"])
