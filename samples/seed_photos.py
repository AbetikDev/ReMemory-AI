"""Seed a running studio with projects built from the photos in samples/photos.

Matching needs fragments that really belong to the reference, so most fragments and the
"current state" photos here are simulated: cut out of the reference and given a broken
plaster edge. The two photographed fragments are uploaded unchanged.

    .venv/bin/python samples/seed_photos.py [--url http://127.0.0.1:8000]
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PHOTOS = Path(__file__).resolve().parent / "photos"
OUT = Path(__file__).resolve().parent / "generated" / "photos"

# (type, centre, radii, rotation in degrees), in reference pixels
SUNBIRD = [
    ("крило", (560, 250), (125, 82), 32),
    ("сонце", (1240, 170), (105, 88), -18),
    ("мак", (1215, 690), (118, 96), 74),
    ("мак", (138, 385), (104, 92), -41),
    ("хвиля", (520, 868), (128, 74), 12),
    ("колосся", (905, 735), (108, 88), 146),
    ("хвіст", (430, 632), (112, 78), -66),
    ("голова птаха", (1035, 372), (100, 78), 8),
]
DOVE = [
    ("крило", (800, 480), (170, 130), 24),
    ("голова голуба", (1330, 580), (150, 120), -35),
    ("мак", (540, 1300), (175, 150), 61),
    ("колосся", (180, 860), (130, 160), -12),
    ("промені", (1560, 420), (160, 130), 100),
]
FACADE_PLANES = [
    ("Стіна A", [[75, 270], [1110, 270], [1110, 1390], [75, 1390]]),
    ("Ризаліт", [[1125, 70], [1560, 70], [1560, 1390], [1125, 1390]]),
    ("Стіна B", [[1575, 270], [2610, 270], [2610, 1390], [1575, 1390]]),
]
FACADE = [
    ("фриз", (1344, 388), (150, 66), 9, 1),
    ("карниз", (290, 735), (130, 78), -14, 0),
    ("облицювання", (1344, 1130), (120, 80), 22, 1),
    ("капітель", (285, 500), (110, 92), 6, 0),
    ("фриз", (290, 392), (150, 62), -7, 0),
    ("облицювання", (1230, 640), (90, 90), 38, 1),
]


def blob_mask(shape: tuple[int, int], center, radii, rng: np.random.Generator) -> np.ndarray:
    """Irregular broken outline: an angular polygon with small-scale chipping."""
    h, w = shape
    n = 13
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(-0.16, 0.16, n)
    k = rng.uniform(0.76, 1.08, n)
    pts = np.stack([center[0] + np.cos(ang) * radii[0] * k, center[1] + np.sin(ang) * radii[1] * k], 1)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    return chip(mask, rng, 5)


def chip(mask: np.ndarray, rng: np.random.Generator, amount: float) -> np.ndarray:
    h, w = mask.shape
    noise = cv2.resize(rng.normal(0, 1, (h // 9 + 1, w // 9 + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5) - cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5)
    return np.where(dist + noise * amount > 0, 255, 0).astype(np.uint8)


def largest(mask: np.ndarray) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    return np.where(labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]), 255, 0).astype(np.uint8)


def plaster(shape: tuple[int, int], tone, rng: np.random.Generator, contrast: float = 1.0) -> np.ndarray:
    h, w = shape
    relief = np.zeros((h, w), np.float32)
    for cell, amp in ((3, 7), (14, 8), (70, 9)):
        n = rng.normal(0, 1, (h // cell + 2, w // cell + 2)).astype(np.float32)
        relief += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp * contrast
    return np.clip(np.array(tone, np.float32) + relief[..., None], 0, 255).astype(np.uint8)


def cut_fragment(ref, mask, center, angle, tone, bg, rng) -> np.ndarray:
    """Lay the cut piece on a matte table, rotated, with a plaster rim showing at its edge."""
    ys, xs = np.nonzero(mask)
    side = int(np.hypot(np.ptp(xs), np.ptp(ys)) * 1.32) + 60
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    M[:, 2] += side / 2 - np.array(center)
    face = cv2.warpAffine(ref, M, (side, side), flags=cv2.INTER_CUBIC)
    m = cv2.warpAffine(mask, M, (side, side), flags=cv2.INTER_NEAREST)
    rim = chip(cv2.dilate(m, np.ones((9, 9), np.uint8)), rng, 2)
    rim = cv2.bitwise_or(rim, m)
    out = np.full((side, side, 3), bg, np.uint8)
    out[rim > 0] = plaster((side, side), tone, rng)[rim > 0]
    out[m > 0] = face[m > 0]
    return out


def reveal_wall(img, mask, tone, rng) -> None:
    """Expose bare wall where matter is missing, with a soft inner shadow at the break."""
    wall = plaster(mask.shape, tone, rng, 0.8).astype(np.float32)
    shade = cv2.GaussianBlur(np.roll(255 - mask, (7, 5), (0, 1)), (0, 0), 6).astype(np.float32) / 255
    wall *= 1 - 0.55 * shade[..., None]
    img[mask > 0] = wall.astype(np.uint8)[mask > 0]


def collapse_facade(ref: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulated collapse of the upper right wing: open sky, dark interior, rubble below."""
    h, w = ref.shape[:2]
    img = ref.copy()
    poly = np.array([[1700, 0], [1730, 330], [1840, 420], [1800, 640], [1905, 780], [1870, 960], [1990, 1130],
                     [2260, 1190], [2430, 1040], [2380, 800], [2470, 610], [2400, 400], [2500, 270], [2490, 0]], np.int32)
    hole = np.zeros((h, w), np.uint8)
    cv2.fillPoly(hole, [poly], 255)
    hole = largest(chip(hole, rng, 6))
    sky = cv2.GaussianBlur(cv2.resize(ref[5:60, 400:1100], (w, h)), (0, 0), 25)
    inner = cv2.flip(ref, 1).astype(np.float32) * np.array([0.3, 0.34, 0.4], np.float32)
    inner = cv2.GaussianBlur(inner, (0, 0), 2.2) + plaster((h, w), (14, 18, 24), rng, 0.7) * 0.6
    back_top = np.interp(np.arange(w), [1650, 1850, 1950, 2120, 2250, 2400, 2550], [380, 560, 520, 700, 610, 480, 330])
    back_top += np.interp(np.arange(w), np.arange(0, w, 14), rng.normal(0, 13, len(np.arange(0, w, 14))))
    behind = np.where((np.arange(h)[:, None] < back_top[None, :])[..., None], sky, np.clip(inner, 0, 255).astype(np.uint8))
    img[hole > 0] = behind[hole > 0]
    # Raw masonry along the break
    rim = (chip(cv2.dilate(hole, np.ones((21, 21), np.uint8)), rng, 3) > 0) & (hole == 0) & (np.arange(h)[:, None] > 190)
    img[rim] = plaster((h, w), (92, 122, 158), rng, 1.7)[rim]
    # Rubble: rotated chips of the facade itself piled up on the pavement
    for t in np.sort(rng.uniform(0, 1, 620)):
        x = rng.normal(2110, 175)
        top = 1420 - 300 * np.exp(-(((x - 2110) / 215) ** 2))
        y = top + t * (1425 - top)
        s = rng.uniform(12, 46) * (0.65 + 0.6 * t)
        box = cv2.boxPoints(((x, y), (s * rng.uniform(1, 2.1), s * rng.uniform(0.5, 0.9)), rng.uniform(-40, 40))).astype(np.int32)
        sx, sy = int(rng.uniform(100, 1000)), int(rng.uniform(300, 1300))
        tone = ref[sy : sy + 12, sx : sx + 12].reshape(-1, 3).mean(0) * rng.uniform(0.45, 0.95)
        cv2.fillPoly(img, [box + [3, 5]], (28, 32, 38), cv2.LINE_AA)
        cv2.fillPoly(img, [box], tone.tolist(), cv2.LINE_AA)
        cv2.line(img, box[1].tolist(), box[2].tolist(), np.clip(tone * 1.25, 0, 255).tolist(), 2, cv2.LINE_AA)
    pile = np.zeros((h, w), np.uint8)
    pile[1080:1440, 1650:2560] = 1
    grain = plaster((h, w), (128, 128, 128), rng, 1.0).astype(np.int16) - 128
    changed = (np.abs(img.astype(np.int16) - ref).sum(2) > 0) & (pile > 0)
    img[changed] = np.clip(img.astype(np.int16) + grain, 0, 255).astype(np.uint8)[changed]
    return img


class Studio:
    def __init__(self, url: str) -> None:
        self.base = f"{url}/api/v1"

    def call(self, method: str, path: str, payload: Any = None, form: dict | None = None, files=()) -> Any:
        headers, body = {}, None
        if form is not None:
            mark = uuid.uuid4().hex
            headers["Content-Type"] = f"multipart/form-data; boundary={mark}"
            parts = [
                f'--{mark}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in form.items()
            ]
            for field, path_ in files:
                mime = "image/png" if path_.suffix == ".png" else "image/jpeg"
                parts.append(
                    f'--{mark}\r\nContent-Disposition: form-data; name="{field}"; filename="{path_.name}"\r\n'
                    f"Content-Type: {mime}\r\n\r\n".encode() + path_.read_bytes() + b"\r\n"
                )
            body = b"".join(parts) + f"--{mark}--\r\n".encode()
        elif payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode()
        req = urllib.request.Request(self.base + path, data=body, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=120) as res:
            return json.loads(res.read() or b"null")

    def create(self, title: str, domain: str, note: str, reference: Path) -> str:
        pid = self.call("POST", "/projects", {"title": title, "domain": domain, "source_note": note})["id"]
        self.call("POST", f"/projects/{pid}/assets", form={"role": "reference"}, files=[("files", reference)])
        return pid

    def revision(self, pid: str) -> int:
        return self.call("GET", f"/projects/{pid}")["revision"]

    def add_fragment(self, pid: str, path: Path, kind: str, plane: str | None = None) -> str:
        form = {"role": "fragment", "type": kind} | ({"plane_id": plane} if plane else {})
        res = self.call("POST", f"/projects/{pid}/assets", form=form, files=[("files", path)])
        if not res["accepted"]:
            raise SystemExit(f"{path.name}: {res['rejected']}")
        fid = res["accepted"][0]["id"]
        frag = next(f for f in self.call("GET", f"/projects/{pid}")["fragments"] if f["id"] == fid)
        if not frag["mask_valid"]:
            print(f"  {frag['code']} {kind}: {frag['mask_reason']}")
            return fid
        job = self.call("POST", f"/fragments/{fid}/jobs", {"method": "auto", "revision": self.revision(pid)})["job_id"]
        while (state := self.call("GET", f"/jobs/{job}"))["state"] in ("queued", "running"):
            time.sleep(0.2)
        m = state.get("match") or {}
        print(f"  {frag['code']} {kind}: {m.get('status')} {m.get('inliers')}/{m.get('pairs')} {m.get('reason') or ''}")
        return fid

    def confirm(self, pid: str, fragment_ids: list[str]) -> None:
        for f in self.call("GET", f"/projects/{pid}")["fragments"]:
            if f["id"] in fragment_ids and f["state"] == "proposed":
                self.call("POST", f"/fragments/{f['id']}/decisions", {
                    "action": "confirm", "revision": self.revision(pid), "match_id": f["latest_match"]["id"],
                    "final_H": f["latest_match"]["H"], "origin": "ai_confirmed", "reason": "Демонстраційний набір",
                })

    def snapshot(self, pid: str, label: str, date: str, note: str, path: Path) -> None:
        form = {"label": label, "captured_at": date, "source_note": note, "revision": self.revision(pid)}
        res = self.call("POST", f"/projects/{pid}/snapshots", form=form, files=[("file", path)])
        print(f"  {label}: втрати {res['snapshot']['loss_ratio_percent']}%")


def save(name: str, img: np.ndarray) -> Path:
    path = OUT / name
    params = [cv2.IMWRITE_JPEG_QUALITY, 94] if path.suffix == ".jpg" else []
    cv2.imwrite(str(path), img, params)
    return path


def seed_mosaic(api: Studio, title: str, photo: str, specs, keep: int, extra: Path | None, seed: int) -> None:
    print(title)
    rng = np.random.default_rng(seed)
    ref = cv2.imread(str(PHOTOS / photo))
    state = ref.copy()
    pid = api.create(title, "mosaic", "Фото замовника. Уламки та поточний стан змодельовано з еталона", PHOTOS / photo)
    ids = []
    stem = Path(photo).stem.removeprefix("reference_")
    for i, (kind, center, radii, angle) in enumerate(specs, 1):
        mask = blob_mask(ref.shape[:2], center, radii, rng)
        piece = cut_fragment(ref, mask, center, angle, (168, 188, 204), (222, 220, 216), rng)
        reveal_wall(state, mask, (186, 194, 200), rng)
        ids.append(api.add_fragment(pid, save(f"{stem}_{i:02d}.png", piece), kind))
    if extra:
        api.add_fragment(pid, extra, "уламок смальти")
    api.snapshot(pid, "Поточний стан", "2026-12-30", "Моделювання втрат", save(f"{stem}_state.jpg", state))
    api.confirm(pid, ids[:keep])


def seed_facade(api: Studio) -> None:
    print("Історичний корпус")
    rng = np.random.default_rng(5)
    photo = PHOTOS / "reference_facade.jpg"
    ref = cv2.imread(str(photo))
    state = collapse_facade(ref, rng)
    pid = api.create("Історичний корпус", "building", "Фото замовника. Блоки та руйнування змодельовано з еталона", photo)
    for label, poly in FACADE_PLANES:
        api.call("POST", f"/projects/{pid}/planes", {"label": label, "polygon_xy": poly, "revision": api.revision(pid)})
    planes = {p["label"]: p["id"] for p in api.call("GET", f"/projects/{pid}")["planes"]}
    ids = []
    for i, (kind, center, radii, angle, plane) in enumerate(FACADE, 1):
        mask = blob_mask(ref.shape[:2], center, radii, rng)
        piece = cut_fragment(ref, mask, center, angle, (150, 172, 190), (62, 60, 58), rng)
        reveal_wall(state, mask, (104, 130, 160), rng)
        ids.append(api.add_fragment(pid, save(f"facade_{i:02d}.png", piece), kind, planes[FACADE_PLANES[plane][0]]))
    api.add_fragment(pid, PHOTOS / "fragment_frieze.jpg", "фриз", planes["Ризаліт"])
    api.snapshot(pid, "Поточний аудит", "2026-12-30", "Моделювання руйнувань", save("facade_state.jpg", state))
    api.confirm(pid, ids[1:3])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    api = Studio(parser.parse_args().url.rstrip("/"))
    OUT.mkdir(parents=True, exist_ok=True)
    seed_mosaic(api, "Голуб миру", "reference_dove.jpg", DOVE, 3, None, 3)
    seed_facade(api)
    seed_mosaic(api, "Птах сонця (фото)", "reference_sunbird.png", SUNBIRD, 4, PHOTOS / "fragment_mosaic.jpg", 8)


if __name__ == "__main__":
    main()
