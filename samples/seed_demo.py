"""Seed local ReMemory AI database with real high-res demo projects ('Птах сонця' and 'Фасад Палацу').

Uses the real FastAPI endpoints and real SIFT + RANSAC CV pipeline (no mocked positions).
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
from fastapi.testclient import TestClient

from api.main import create_app
from samples.generate_samples import (
    cut_fragment_on_matte_bg,
    generate_damaged_snapshot,
    main as generate_samples_main,
)


def _encode_png(bgr) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 20.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = client.get(f"/api/v1/jobs/{job_id}")
        r.raise_for_status()
        data = r.json()
        if data["state"] in ("done", "failed", "interrupted"):
            return data
        time.sleep(0.1)
    raise TimeoutError(f"Job {job_id} timed out")


def seed(reset_existing: bool = True) -> None:
    real_dir = Path(__file__).resolve().parent / "real_assets"
    gen_dir = Path(__file__).resolve().parent / "generated"
    use_real = (real_dir / "mosaic_sunbird_ref.jpg").exists() and (
        real_dir / "facade_reference.jpg"
    ).exists()

    if not use_real and not (gen_dir / "sunbird_mosaic" / "reference.png").exists():
        generate_samples_main()

    app = create_app()
    with TestClient(app) as client:
        existing = client.get("/api/v1/projects").json()["projects"]
        if reset_existing:
            for proj in existing:
                if proj["title"] in ("Птах сонця", "Фасад Палацу"):
                    client.delete(f"/api/v1/projects/{proj['id']}")

        # --- 1. «Фасад Палацу» (building + 3 planes + chronological loss audit) ---
        p = client.post(
            "/api/v1/projects",
            json={
                "title": "Фасад Палацу",
                "domain": "building",
                "source_note": "Архівна фотофіксація історичного фасаду (1988) та аудит (2026)",
            },
        ).json()
        pid_f = p["id"]

        facade_path = (
            real_dir / "facade_reference.jpg"
            if use_real
            else gen_dir / "palace_facade" / "reference.png"
        )
        facade_bytes = facade_path.read_bytes()
        facade_bgr = cv2.imread(str(facade_path), cv2.IMREAD_COLOR)
        fh, fw = facade_bgr.shape[:2]

        up_ref = client.post(
            f"/api/v1/projects/{pid_f}/assets",
            data={"role": "reference"},
            files=[("files", (facade_path.name, facade_bytes, "image/jpeg" if use_real else "image/png"))],
        ).json()
        rev = up_ref["revision"]

        p1 = client.post(
            f"/api/v1/projects/{pid_f}/planes",
            json={
                "label": "Площина A (Ліве крило)",
                "polygon_xy": [
                    [int(fw * 0.02), int(fh * 0.15)],
                    [int(fw * 0.41), int(fh * 0.15)],
                    [int(fw * 0.41), int(fh * 0.92)],
                    [int(fw * 0.02), int(fh * 0.92)],
                ],
                "revision": rev,
            },
        ).json()
        plane_a, rev = p1["plane"]["id"], p1["revision"]

        p2 = client.post(
            f"/api/v1/projects/{pid_f}/planes",
            json={
                "label": "Площина B (Центральний портал)",
                "polygon_xy": [
                    [int(fw * 0.42), int(fh * 0.08)],
                    [int(fw * 0.58), int(fh * 0.08)],
                    [int(fw * 0.58), int(fh * 0.94)],
                    [int(fw * 0.42), int(fh * 0.94)],
                ],
                "revision": rev,
            },
        ).json()
        plane_b, rev = p2["plane"]["id"], p2["revision"]

        p3 = client.post(
            f"/api/v1/projects/{pid_f}/planes",
            json={
                "label": "Площина C (Праве крило)",
                "polygon_xy": [
                    [int(fw * 0.59), int(fh * 0.15)],
                    [int(fw * 0.98), int(fh * 0.15)],
                    [int(fw * 0.98), int(fh * 0.92)],
                    [int(fw * 0.59), int(fh * 0.92)],
                ],
                "revision": rev,
            },
        ).json()
        plane_c, rev = p3["plane"]["id"], p3["revision"]

        b1_img, _ = cut_fragment_on_matte_bg(
            facade_bgr, (int(fw * 0.50), int(fh * 0.58)), (150, 150), angle_deg=12.0, seed=201
        )
        b2_img, _ = cut_fragment_on_matte_bg(
            facade_bgr, (int(fw * 0.23), int(fh * 0.58)), (120, 130), angle_deg=-8.0, seed=202
        )
        b3_img, _ = cut_fragment_on_matte_bg(
            facade_bgr, (int(fw * 0.78), int(fh * 0.38)), (125, 125), angle_deg=15.0, seed=203
        )

        for fname, btype, plane_id, img_arr, should_confirm in [
            ("B-001_portal.png", "карниз", plane_b, b1_img, True),
            ("B-002_window_left.png", "облицювання", plane_a, b2_img, False),
            ("B-003_frieze_right.png", "фриз", plane_c, b3_img, False),
        ]:
            up = client.post(
                f"/api/v1/projects/{pid_f}/assets",
                data={"role": "fragment", "type": btype, "plane_id": plane_id},
                files=[("files", (fname, _encode_png(img_arr), "image/png"))],
            ).json()
            frag = up["accepted"][0]
            rev = up["revision"]
            jr = client.post(
                f"/api/v1/fragments/{frag['id']}/jobs",
                json={"method": "sift", "revision": rev},
            ).json()
            job = _wait_for_job(client, jr["job_id"])
            m = job["match"]
            if should_confirm and m and m["status"] == "proposed" and m["H"]:
                dec = client.post(
                    f"/api/v1/fragments/{frag['id']}/decisions",
                    json={
                        "action": "confirm",
                        "revision": rev,
                        "match_id": m["id"],
                        "final_H": m["H"],
                        "origin": "ai_confirmed",
                        "reason": "Підтверджено за геометрією RANSAC",
                    },
                ).json()
                rev = dec["revision"]

        # Chronological loss audit snapshot
        damaged_bgr = generate_damaged_snapshot(facade_bgr)
        client.post(
            f"/api/v1/projects/{pid_f}/snapshots",
            data={
                "label": "Поточний аудит (грудень 2026)",
                "captured_at": "2026-12-30",
                "source_note": "Комісійна фотофіксація руйнувань",
                "revision": str(rev),
            },
            files={"file": ("snapshot_2026_damage.png", _encode_png(damaged_bgr), "image/png")},
        )
        print(f"Seeded building project: Фасад Палацу ({pid_f})")

        # --- 2. «Птах сонця» (mosaic with rotated real fragments + real extraneous shard in quarantine) ---
        pm = client.post(
            "/api/v1/projects",
            json={
                "title": "Птах сонця",
                "domain": "mosaic",
                "source_note": "Архівний еталон мозаїчного панно та контрольні уламки",
            },
        ).json()
        pid_m = pm["id"]

        mosaic_path = (
            real_dir / "mosaic_sunbird_ref.jpg"
            if use_real
            else gen_dir / "sunbird_mosaic" / "reference.png"
        )
        mosaic_bytes = mosaic_path.read_bytes()
        mosaic_bgr = cv2.imread(str(mosaic_path), cv2.IMREAD_COLOR)
        mh, mw = mosaic_bgr.shape[:2]

        client.post(
            f"/api/v1/projects/{pid_m}/assets",
            data={"role": "reference"},
            files=[("files", (mosaic_path.name, mosaic_bytes, "image/jpeg" if use_real else "image/png"))],
        )

        rot_specs = [
            ("F-001_wing_0deg.png", (int(mw * 0.38), int(mh * 0.42)), (180, 150), 0.0, 100, True),
            ("F-002_sun_45deg.png", (int(mw * 0.72), int(mh * 0.32)), (180, 150), 45.0, 101, True),
            ("F-003_poppy_90deg.png", (int(mw * 0.18), int(mh * 0.62)), (180, 150), 90.0, 102, False),
            ("F-004_wave_180deg.png", (int(mw * 0.78), int(mh * 0.72)), (180, 150), 180.0, 103, False),
        ]
        for fname, center, rad, ang, seed_v, should_confirm in rot_specs:
            f_img, _ = cut_fragment_on_matte_bg(mosaic_bgr, center, rad, angle_deg=ang, seed=seed_v)
            up = client.post(
                f"/api/v1/projects/{pid_m}/assets",
                data={"role": "fragment", "type": f"смальта ({int(ang)}°)"},
                files=[("files", (fname, _encode_png(f_img), "image/png"))],
            ).json()
            frag = up["accepted"][0]
            rev = up["revision"]
            jr = client.post(
                f"/api/v1/fragments/{frag['id']}/jobs",
                json={"method": "sift", "revision": rev},
            ).json()
            job = _wait_for_job(client, jr["job_id"])
            m = job["match"]
            if should_confirm and m and m["status"] == "proposed" and m["H"]:
                client.post(
                    f"/api/v1/fragments/{frag['id']}/decisions",
                    json={
                        "action": "confirm",
                        "revision": rev,
                        "match_id": m["id"],
                        "final_H": m["H"],
                        "origin": "ai_confirmed",
                        "reason": f"Підтверджено (поворот {int(ang)}°)",
                    },
                )

        # Also add the real extraneous shard on matte bg -> demonstrates real Quarantine!
        if use_real and (real_dir / "mosaic_shard_matte.jpg").exists():
            shard_bytes = (real_dir / "mosaic_shard_matte.jpg").read_bytes()
            up_ext = client.post(
                f"/api/v1/projects/{pid_m}/assets",
                data={"role": "fragment", "type": "сторонній уламок"},
                files=[("files", ("mosaic_shard_matte.jpg", shard_bytes, "image/jpeg"))],
            ).json()
            ext_frag = up_ext["accepted"][0]
            rev = up_ext["revision"]
            jr_ext = client.post(
                f"/api/v1/fragments/{ext_frag['id']}/jobs",
                json={"method": "sift", "revision": rev},
            ).json()
            _wait_for_job(client, jr_ext["job_id"])

        print(f"Seeded mosaic project: Птах сонця ({pid_m})")


if __name__ == "__main__":
    seed(reset_existing=True)
