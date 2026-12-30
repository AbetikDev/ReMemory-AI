"""Acceptance Test Suite T01-T13 (TZ Section 17 & ISO/IEC/IEEE 29119)."""

from __future__ import annotations

import io
import time

import cv2
import numpy as np
import pytest
from PIL import Image

from samples.generate_samples import (
    cut_fragment_on_matte_bg,
    generate_damaged_snapshot,
    generate_facade_reference,
    generate_mosaic_reference,
)
from vision.geometry import compute_mask_iou


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def _encode_jpeg_with_exif_rotation(bgr: np.ndarray) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    exif = pil_img.getexif()
    exif[274] = 6  # EXIF Orientation = Rotate 90 CW
    out = io.BytesIO()
    pil_img.save(out, format="JPEG", exif=exif, quality=92)
    return out.getvalue()


def _wait_for_job(client, job_id: str, timeout_s: float = 15.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = client.get(f"/api/v1/jobs/{job_id}")
        assert r.status_code == 200
        data = r.json()
        if data["state"] in ("done", "failed", "interrupted"):
            return data
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s")


def test_t01_exif_orientation_and_stable_codes(client):
    """T01 (F01-F03): JPEG with EXIF rotation & PNG -> proper dimensions and stable unique codes."""
    r = client.post("/api/v1/projects", json={"title": "Птах сонця", "domain": "mosaic", "source_note": "Тест"})
    assert r.status_code == 201
    pid = r.json()["id"]

    # Create a 300x200 image tagged with EXIF rotate 90 -> normalized width=200, height=300
    rect_img = np.full((200, 300, 3), (240, 240, 240), dtype=np.uint8)
    cv2.rectangle(rect_img, (60, 50), (240, 150), (40, 90, 200), -1)
    jpg_bytes = _encode_jpeg_with_exif_rotation(rect_img)

    up_ref = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.jpg", jpg_bytes, "image/jpeg"))],
    )
    assert up_ref.status_code == 200
    ref_meta = up_ref.json()["reference"]
    assert ref_meta["width"] == 200
    assert ref_meta["height"] == 300

    up_frags = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment"},
        files=[
            ("files", ("f1.jpg", jpg_bytes, "image/jpeg")),
            ("files", ("f2.png", _encode_png(rect_img), "image/png")),
        ],
    )
    assert up_frags.status_code == 200
    codes = [f["code"] for f in up_frags.json()["accepted"]]
    assert codes == ["F-001", "F-002"]

    # Reload project to verify persistence
    proj = client.get(f"/api/v1/projects/{pid}").json()
    assert [f["code"] for f in proj["fragments"]] == ["F-001", "F-002"]


def test_t02_corrupted_and_invalid_files_rejected_cleanly(client):
    """T02 (F03): Corrupted file rejected with reason; valid sibling accepted; no orphan DB records."""
    pid = client.post("/api/v1/projects", json={"title": "Test T02", "domain": "mosaic"}).json()["id"]
    good_img = np.full((240, 240, 3), 240, dtype=np.uint8)
    cv2.circle(good_img, (120, 120), 60, (30, 80, 180), -1)

    res = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment"},
        files=[
            ("files", ("broken.png", b"\x89PNG\r\n\x1a\nCORRUPTED_DATA", "image/png")),
            ("files", ("evil.svg", b"<svg></svg>", "image/svg+xml")),
            ("files", ("good.png", _encode_png(good_img), "image/png")),
        ],
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["accepted"]) == 1
    assert len(body["rejected"]) == 2
    assert all(r["reason"] for r in body["rejected"])

    proj = client.get(f"/api/v1/projects/{pid}").json()
    assert len(proj["fragments"]) == 1


def test_t03_two_fragments_or_clipped_edge_blocks_matching(client):
    """T03 (F04): Frame with two large separate fragments or clipped edge blocks CV launch."""
    pid = client.post("/api/v1/projects", json={"title": "Test T03", "domain": "mosaic"}).json()["id"]
    ref = generate_mosaic_reference(600, 400)
    client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(ref), "image/png"))],
    )

    # Image with two large separate objects
    two_obj = np.full((300, 400, 3), 242, dtype=np.uint8)
    cv2.rectangle(two_obj, (30, 80), (150, 220), (30, 70, 190), -1)
    cv2.rectangle(two_obj, (240, 80), (360, 220), (180, 60, 40), -1)

    # Image with clipped object touching the border
    clipped = np.full((300, 300, 3), 242, dtype=np.uint8)
    cv2.rectangle(clipped, (0, 60), (200, 240), (30, 150, 90), -1)

    up = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment"},
        files=[
            ("files", ("two.png", _encode_png(two_obj), "image/png")),
            ("files", ("clipped.png", _encode_png(clipped), "image/png")),
        ],
    )
    assert up.status_code == 200
    rev = up.json()["revision"]
    for frag in up.json()["accepted"]:
        assert frag["mask_valid"] is False
        assert frag["mask_reason"]
        job_r = client.post(
            f"/api/v1/fragments/{frag['id']}/jobs",
            json={"method": "sift", "revision": rev},
        )
        assert job_r.status_code == 409


def test_t04_t07_t08_t10_full_mosaic_pipeline_iou_and_export(client):
    """T04, T07, T08, T10: Real CV match (IoU >= 0.70), RANSAC evidence, manual adjust + undo, PNG/JSON export."""
    pid = client.post("/api/v1/projects", json={"title": "Птах сонця", "domain": "mosaic"}).json()["id"]
    ref = generate_mosaic_reference(1000, 700, seed=42)
    client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(ref), "image/png"))],
    )

    frag_img, H_gt = cut_fragment_on_matte_bg(ref, (420, 330), (130, 110), angle_deg=32.0, seed=11)
    up = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment"},
        files=[("files", ("F001.png", _encode_png(frag_img), "image/png"))],
    )
    assert up.status_code == 200
    frag = up.json()["accepted"][0]
    rev = up.json()["revision"]
    assert frag["mask_valid"] is True

    # Start real SIFT + RANSAC job (T04)
    jr = client.post(f"/api/v1/fragments/{frag['id']}/jobs", json={"method": "sift", "revision": rev})
    assert jr.status_code == 202
    job = _wait_for_job(client, jr.json()["job_id"])
    assert job["state"] == "done"
    m = job["match"]
    assert m["status"] == "proposed"
    assert m["inliers"] >= 12
    assert m["H"] is not None

    # Verify geometric IoU >= 0.70 against ground truth H_gt
    fh, fw = frag_img.shape[:2]
    # Foreground mask of fragment
    bg = np.array([238, 240, 242], dtype=np.int16)
    fg_mask = (np.linalg.norm(frag_img.astype(np.int16) - bg, axis=2) > 15).astype(np.uint8) * 255
    warped_pred = cv2.warpPerspective(fg_mask, np.asarray(m["H"]), (1000, 700), flags=cv2.INTER_NEAREST)
    warped_gt = cv2.warpPerspective(fg_mask, H_gt, (1000, 700), flags=cv2.INTER_NEAREST)
    iou = compute_mask_iou(warped_pred, warped_gt)
    assert iou >= 0.70, f"Expected IoU >= 0.70, got {iou:.3f}"

    # T07: RANSAC Evidence endpoint returns coordinates and residuals
    ev = client.get(f"/api/v1/matches/{m['id']}/evidence")
    assert ev.status_code == 200
    ev_data = ev.json()
    assert len(ev_data["evidence"]["points"]) > 0
    sample_pt = ev_data["evidence"]["points"][0]
    assert {"frag_x", "frag_y", "ref_x", "ref_y", "error_px", "inlier"} <= set(sample_pt.keys())

    # T08: Manual adjustment confirm -> origin='manual_adjusted', then undo restores previous state
    proj_before = client.get(f"/api/v1/projects/{pid}").json()
    H_shifted = [list(row) for row in m["H"]]
    H_shifted[0][2] += 2.0
    dec_r = client.post(
        f"/api/v1/fragments/{frag['id']}/decisions",
        json={
            "action": "confirm",
            "revision": proj_before["revision"],
            "match_id": m["id"],
            "final_H": H_shifted,
            "origin": "manual_adjusted",
            "reason": "Точне вирівнювання шва",
        },
    )
    assert dec_r.status_code == 200
    dec_body = dec_r.json()
    assert dec_body["fragment"]["state"] == "confirmed"
    assert dec_body["decision"]["origin"] == "manual_adjusted"
    assert dec_body["coverage"]["confirmed_area_ratio_percent"] > 0.0
    rev_confirmed = dec_body["revision"]

    # T10: Export PNG (full res, alpha=0 in gaps) & JSON of same revision
    png_r = client.get(f"/api/v1/projects/{pid}/export?format=png&revision={rev_confirmed}")
    assert png_r.status_code == 200
    arr = cv2.imdecode(np.frombuffer(png_r.content, np.uint8), cv2.IMREAD_UNCHANGED)
    assert arr.shape == (700, 1000, 4)
    assert arr[0, 0, 3] == 0  # transparent gap at corner
    assert np.any(arr[:, :, 3] == 255)  # opaque confirmed fragment

    json_r = client.get(f"/api/v1/projects/{pid}/export?format=json&revision={rev_confirmed}")
    assert json_r.status_code == 200
    manifest = json_r.json()
    assert manifest["schema_version"] == "2.0.0"
    assert manifest["revision"] == rev_confirmed
    assert manifest["coverage"]["hypothesis_included_in_coverage"] is False

    # Undo restores non-confirmed state and 0.0% coverage (T08)
    undo_r = client.post(
        f"/api/v1/fragments/{frag['id']}/decisions",
        json={"action": "undo", "revision": rev_confirmed, "reason": "Ctrl+Z"},
    )
    assert undo_r.status_code == 200
    assert undo_r.json()["fragment"]["state"] == "proposed"
    assert undo_r.json()["coverage"]["confirmed_area_ratio_percent"] == 0.0


def test_t05_building_planes_and_no_fake_3d(client):
    """T05 (B01-B04): Two facade planes; block matches inside its assigned plane."""
    pid = client.post("/api/v1/projects", json={"title": "Фасад Палацу", "domain": "building"}).json()["id"]
    ref = generate_facade_reference(1200, 800, seed=99)
    up_ref = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("facade.png", _encode_png(ref), "image/png"))],
    )
    rev = up_ref.json()["revision"]

    p1 = client.post(
        f"/api/v1/projects/{pid}/planes",
        json={"label": "Стіна A", "polygon_xy": [[60, 120], [580, 120], [580, 740], [60, 740]], "revision": rev},
    )
    assert p1.status_code == 201
    plane_a_id = p1.json()["plane"]["id"]
    rev = p1.json()["revision"]

    p2 = client.post(
        f"/api/v1/projects/{pid}/planes",
        json={"label": "Стіна B", "polygon_xy": [[620, 140], [1140, 140], [1140, 740], [620, 740]], "revision": rev},
    )
    assert p2.status_code == 201

    block_img, _ = cut_fragment_on_matte_bg(ref, (220, 310), (120, 120), angle_deg=10.0, seed=21)
    up_b = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment", "type": "карниз", "plane_id": plane_a_id},
        files=[("files", ("B01.png", _encode_png(block_img), "image/png"))],
    )
    frag = up_b.json()["accepted"][0]
    rev = up_b.json()["revision"]

    jr = client.post(f"/api/v1/fragments/{frag['id']}/jobs", json={"method": "sift", "revision": rev})
    job = _wait_for_job(client, jr.json()["job_id"])
    assert job["state"] == "done"
    assert job["match"]["plane_id"] == plane_a_id
    assert job["match"]["status"] == "proposed"


def test_t06_ambiguous_repeat_quarantine_blocks_confirm(client):
    """T06 (B05, E03): Identical repeating windows trigger quarantine; direct confirm returns 409."""
    pid = client.post("/api/v1/projects", json={"title": "Повтор вікон", "domain": "building"}).json()["id"]

    # Build a facade with two pixel-identical richly textured windows side by side
    rng = np.random.default_rng(123)
    ref = np.full((600, 1000, 3), (60, 65, 70), dtype=np.uint8)
    window = np.full((260, 260, 3), (170, 180, 190), dtype=np.uint8)
    for _ in range(90):
        x1, y1 = int(rng.integers(10, 240)), int(rng.integers(10, 240))
        x2, y2 = int(rng.integers(10, 240)), int(rng.integers(10, 240))
        col = [int(c) for c in rng.integers(20, 240, size=3)]
        cv2.line(window, (x1, y1), (x2, y2), col, 2)
        cv2.circle(window, (x1, y1), 6, col, -1)

    ref[170:430, 120:380] = window
    ref[170:430, 580:840] = window  # Exact repeating identical window!

    up_ref = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("repeat.png", _encode_png(ref), "image/png"))],
    )
    rev = up_ref.json()["revision"]
    p1 = client.post(
        f"/api/v1/projects/{pid}/planes",
        json={"label": "Стіна A", "polygon_xy": [[40, 80], [960, 80], [960, 520], [40, 520]], "revision": rev},
    )
    plane_id = p1.json()["plane"]["id"]

    frag_img, _ = cut_fragment_on_matte_bg(ref, (250, 300), (110, 110), angle_deg=5.0, seed=55)
    up_f = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment", "plane_id": plane_id},
        files=[("files", ("win.png", _encode_png(frag_img), "image/png"))],
    )
    frag = up_f.json()["accepted"][0]
    rev = up_f.json()["revision"]

    jr = client.post(f"/api/v1/fragments/{frag['id']}/jobs", json={"method": "sift", "revision": rev})
    job = _wait_for_job(client, jr.json()["job_id"])
    assert job["match"]["status"] == "quarantine"
    assert "ambiguous_repeat" in (job["match"]["reason"] or "")

    # Direct confirmation from quarantine MUST return 409 (TZ E03, T06, Appendix A)
    proj = client.get(f"/api/v1/projects/{pid}").json()
    bad_confirm = client.post(
        f"/api/v1/fragments/{frag['id']}/decisions",
        json={
            "action": "confirm",
            "revision": proj["revision"],
            "match_id": job["match"]["id"],
            "final_H": job["match"]["H"],
        },
    )
    assert bad_confirm.status_code == 409
    assert proj["coverage"]["confirmed_area_ratio_percent"] == 0.0

    # Documented review transitions quarantine -> unmatched cleanly
    rev_r = client.post(
        f"/api/v1/fragments/{frag['id']}/review",
        json={"revision": proj["revision"], "reason": "Перевірено за архівним планом", "source_note": "Архів"},
    )
    assert rev_r.status_code == 200
    assert rev_r.json()["fragment"]["state"] == "unmatched"


def test_t09_interrupted_job_recovery_preserves_confirmed(client):
    """T09 (F09): Unfinished jobs marked interrupted on restart; confirmed decisions untouched."""
    pid = client.post("/api/v1/projects", json={"title": "Recovery", "domain": "mosaic"}).json()["id"]
    ref = generate_mosaic_reference(500, 400)
    client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(ref), "image/png"))],
    )
    f_img, H_gt = cut_fragment_on_matte_bg(ref, (220, 200), (70, 70), angle_deg=0.0, seed=3)
    up = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment"},
        files=[
            ("files", ("a.png", _encode_png(f_img), "image/png")),
            ("files", ("b.png", _encode_png(f_img), "image/png")),
        ],
    )
    f1, f2 = up.json()["accepted"]
    rev = up.json()["revision"]

    # Confirm f1
    client.post(
        f"/api/v1/fragments/{f1['id']}/decisions",
        json={"action": "confirm", "revision": rev, "final_H": H_gt.tolist(), "origin": "manual_placed"},
    )

    # Simulate an unfinished running job on f2 before crash/restart
    db = client.app.state.db
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO jobs (id, fragment_id, project_id, method, state, config_id, started_at) VALUES ('job_crash', ?, ?, 'sift', 'running', 'sift_p0', '2026-12-30T10:00:00Z')",
            (f2["id"], pid),
        )
        conn.execute("UPDATE fragments SET state = 'processing' WHERE id = ?", (f2["id"],))

    recovered = db.recover_interrupted_jobs()
    assert recovered == 1

    job_after = client.get("/api/v1/jobs/job_crash").json()
    assert job_after["state"] == "interrupted"

    proj = client.get(f"/api/v1/projects/{pid}").json()
    states = {f["id"]: f["state"] for f in proj["fragments"]}
    assert states[f1["id"]] == "confirmed"
    assert states[f2["id"]] == "uploaded"


def test_t11_offline_and_accessibility_shell(client):
    """T11: Offline local health & accessible UI markup (reduced motion, skip-link, ARIA)."""
    h = client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.json()["methods"]["sift"] is True

    html = client.get("/").text
    assert 'class="skip-link"' in html
    assert 'aria-live="polite"' in html
    assert 'id="btn-toggle-motion"' in html


def test_studio_files_are_revalidated(client):
    """A page refresh must not mix cached scripts with new ones."""
    for path in ("/", "/static/js/app.js", "/static/styles/components.css"):
        res = client.get(path)
        assert res.status_code == 200
        assert res.headers["cache-control"] == "no-cache"


def test_t12_stale_revision_409_and_complete_deletion(client):
    """T12: Stale revision returns 409 without losing data; DELETE removes records & files."""
    pid = client.post("/api/v1/projects", json={"title": "To Delete", "domain": "mosaic"}).json()["id"]
    ref = generate_mosaic_reference(400, 300)
    up_ref = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(ref), "image/png"))],
    )
    rev = up_ref.json()["revision"]

    # Stale revision -> 409
    stale = client.put(
        f"/api/v1/projects/{pid}/layers",
        json={"revision": rev - 1, "fact_enabled": True},
    )
    assert stale.status_code == 409

    # Delete project -> 204, subsequent GET -> 404, project folder removed
    del_r = client.delete(f"/api/v1/projects/{pid}")
    assert del_r.status_code == 204
    assert client.get(f"/api/v1/projects/{pid}").status_code == 404
    assert not (client.app.state.file_store.projects_dir / pid).exists()


def test_t13_zero_fragments_facade_loss_audit(client):
    """T13: Facade loss audit with 0 confirmed fragments keeps coverage=0.0% and excludes hypothesis."""
    pid = client.post(
        "/api/v1/projects", json={"title": "Історичний корпус • Аудит", "domain": "building"}
    ).json()["id"]
    ref = generate_facade_reference(800, 560, seed=99)
    up_ref = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("archive_1988.png", _encode_png(ref), "image/png"))],
    )
    rev = up_ref.json()["revision"]

    damaged = generate_damaged_snapshot(ref)
    snap_r = client.post(
        f"/api/v1/projects/{pid}/snapshots",
        data={
            "label": "Поточний аудит (грудень 2026)",
            "captured_at": "2026-12-30",
            "source_note": "Комісія",
            "revision": str(rev),
        },
        files={"file": ("current_2026.png", _encode_png(damaged), "image/png")},
    )
    assert snap_r.status_code == 201
    snap = snap_r.json()["snapshot"]
    rev = snap_r.json()["revision"]
    assert snap["loss_ratio_percent"] > 10.0

    # Enable hypothesis layer — MUST NOT affect confirmed_area_ratio_percent
    lay_r = client.put(
        f"/api/v1/projects/{pid}/layers",
        json={
            "revision": rev,
            "fact_enabled": True,
            "loss_audit_enabled": True,
            "hypothesis_enabled": True,
        },
    )
    assert lay_r.status_code == 200
    rev = lay_r.json()["revision"]

    exp_json = client.get(f"/api/v1/projects/{pid}/export?format=json&revision={rev}")
    assert exp_json.status_code == 200
    manifest = exp_json.json()
    assert manifest["coverage"]["confirmed_area_ratio_percent"] == 0.0
    assert manifest["coverage"]["hypothesis_included_in_coverage"] is False
    assert manifest["chronological_audit"]["loss_mask_area_ratio_percent"] > 10.0
    assert manifest["chronological_audit"]["zero_fragments_fallback_supported"] is True

    # Empty confirmed PNG export is allowed and completely transparent
    exp_png = client.get(f"/api/v1/projects/{pid}/export?format=png&revision={rev}")
    assert exp_png.status_code == 200
    arr = cv2.imdecode(np.frombuffer(exp_png.content, np.uint8), cv2.IMREAD_UNCHANGED)
    assert arr.shape == (560, 800, 4)
    assert int(arr[:, :, 3].max()) == 0


def test_manual_loss_mask_correction(client):
    """L02: an operator edit replaces the mask, keeps the automatic one, and can be reverted."""
    pid = client.post("/api/v1/projects", json={"title": "Маска", "domain": "building"}).json()["id"]
    ref = generate_facade_reference(800, 560, seed=99)
    rev = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(ref), "image/png"))],
    ).json()["revision"]
    created = client.post(
        f"/api/v1/projects/{pid}/snapshots",
        data={"label": "Стан", "captured_at": "2026-12-30", "revision": str(rev)},
        files={"file": ("now.png", _encode_png(generate_damaged_snapshot(ref)), "image/png")},
    ).json()
    rev, sid = created["revision"], created["snapshot"]["id"]
    auto_id = created["snapshot"]["loss_mask_asset_id"]
    auto_ratio = created["snapshot"]["loss_ratio_percent"]
    url = f"/api/v1/projects/{pid}/snapshots/{sid}/loss-mask"

    def put(mask, revision, reason="Тінь, не втрата"):
        return client.put(
            url,
            data={"reason": reason, "revision": str(revision)},
            files={"file": ("mask.png", _encode_png(mask), "image/png")},
        )

    quarter = np.zeros((560, 800), np.uint8)
    quarter[:280, :400] = 255
    assert put(quarter, rev, reason=" ").status_code == 422
    assert put(quarter[:100], rev).status_code == 422
    assert put(quarter, rev - 1).status_code == 409
    snap = client.get(f"/api/v1/projects/{pid}").json()["snapshots"][0]
    assert snap["loss_mask_origin"] == "auto" and snap["loss_ratio_percent"] == auto_ratio

    ok = put(quarter, rev)
    assert ok.status_code == 200 and ok.json()["loss_ratio_percent"] == 25.0
    rev = ok.json()["revision"]
    snap = client.get(f"/api/v1/projects/{pid}").json()["snapshots"][0]
    assert snap["loss_mask_origin"] == "manual"
    assert snap["auto_loss_mask_asset_id"] == auto_id
    stored = client.get(snap["loss_mask_url"]).content
    stored = cv2.imdecode(np.frombuffer(stored, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(stored, quarter)

    audit = client.get(f"/api/v1/projects/{pid}/export?format=json&revision={rev}").json()[
        "chronological_audit"
    ]
    assert audit["loss_mask_area_ratio_percent"] == 25.0
    assert audit["snapshots"][0]["auto_loss_ratio_percent"] == auto_ratio
    assert audit["snapshots"][0]["loss_mask_edits"][0]["reason"] == "Тінь, не втрата"

    auto_png = client.get(snap["auto_loss_mask_url"]).content
    auto_mask = cv2.imdecode(np.frombuffer(auto_png, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert put(auto_mask, rev, reason="Повернено").status_code == 200
    snap = client.get(f"/api/v1/projects/{pid}").json()["snapshots"][0]
    assert snap["loss_mask_origin"] == "auto"
    assert snap["loss_ratio_percent"] == auto_ratio
    assert len(snap["loss_mask_edits"]) == 2


def test_scale_calibration_gives_square_metres(client):
    """A known distance on the reference turns loss percentages into square metres."""
    pid = client.post("/api/v1/projects", json={"title": "Метри", "domain": "building"}).json()["id"]
    url = f"/api/v1/projects/{pid}/scale"
    line = [[100, 100], [500, 100]]
    assert client.put(url, json={"revision": 1, "points_xy": line, "length_m": 4}).status_code == 409

    ref = generate_facade_reference(800, 560, seed=99)
    rev = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(ref), "image/png"))],
    ).json()["revision"]
    created = client.post(
        f"/api/v1/projects/{pid}/snapshots",
        data={"label": "Стан", "captured_at": "2026-12-30", "revision": str(rev)},
        files={"file": ("now.png", _encode_png(generate_damaged_snapshot(ref)), "image/png")},
    ).json()
    rev, loss = created["revision"], created["snapshot"]["loss_ratio_percent"]

    def put(points, length, revision=rev):
        return client.put(
            url, json={"revision": revision, "points_xy": points, "length_m": length}
        )

    assert put(line, 0).status_code == 422
    assert put([[100, 100], [105, 100]], 1).status_code == 422
    assert put([[100, 100], [900, 100]], 1).status_code == 422
    assert put(line, 4, rev - 1).status_code == 409
    assert client.get(f"/api/v1/projects/{pid}").json()["scale"] is None

    ok = put(line, 4)  # 400 px = 4 m, so the 800 x 560 px reference is 8 x 5.6 m
    assert ok.status_code == 200 and ok.json()["scale"]["m_per_px"] == pytest.approx(0.01)
    rev = ok.json()["revision"]
    export = f"/api/v1/projects/{pid}/export?format=json&revision="
    physical = client.get(f"{export}{rev}").json()["physical_scale"]
    assert physical["reference_area_m2"] == pytest.approx(44.8)
    assert physical["loss_area_m2"] == pytest.approx(44.8 * loss / 100, abs=1e-3)
    assert physical["confirmed_area_m2"] == 0

    rev = client.delete(f"{url}?revision={rev}").json()["revision"]
    assert client.get(f"/api/v1/projects/{pid}").json()["scale"] is None
    assert client.get(f"{export}{rev}").json()["physical_scale"] is None


def test_work_area_limits_loss_and_metres(client):
    """Percentages and square metres refer to the outlined building, not to the whole photo."""
    pid = client.post("/api/v1/projects", json={"title": "Контур", "domain": "building"}).json()["id"]
    ref = generate_facade_reference(800, 560, seed=99)
    rev = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(ref), "image/png"))],
    ).json()["revision"]
    created = client.post(
        f"/api/v1/projects/{pid}/snapshots",
        data={"label": "Стан", "captured_at": "2026-12-30", "revision": str(rev)},
        files={"file": ("now.png", _encode_png(generate_damaged_snapshot(ref)), "image/png")},
    ).json()
    rev, sid = created["revision"], created["snapshot"]["id"]

    def edit(mask, revision):
        return client.put(
            f"/api/v1/projects/{pid}/snapshots/{sid}/loss-mask",
            data={"reason": "Перевірка", "revision": str(revision)},
            files={"file": ("m.png", _encode_png(mask), "image/png")},
        ).json()

    mask = np.zeros((560, 800), np.uint8)
    mask[:280, :] = 255  # upper half of the photo is lost
    rev = edit(mask, rev)["revision"]

    url = f"/api/v1/projects/{pid}/work-area"

    def outline(points, revision):
        return client.put(url, json={"revision": revision, "polygon_xy": points})

    bowtie = [[0, 0], [400, 400], [400, 0], [0, 400]]
    assert outline(bowtie, rev).status_code == 422
    assert outline([[0, 0], [900, 0], [900, 500], [0, 500]], rev).status_code == 422
    box = [[200, 210], [600, 210], [600, 490], [200, 490]]  # a quarter of it is above y = 280
    assert outline(box, rev - 1).status_code == 409
    rev = outline(box, rev).json()["revision"]

    proj = client.get(f"/api/v1/projects/{pid}").json()
    assert proj["snapshots"][0]["loss_ratio_percent"] == pytest.approx(25, abs=0.5)
    assert proj["snapshots"][0]["loss_ratio_whole_photo_percent"] == 50
    assert proj["coverage"]["work_area_px"] == pytest.approx(400 * 280, rel=0.01)
    layers = client.get(f"/api/v1/projects/{pid}/layers").json()
    assert layers["areas"]["loss_audit_percent"] == pytest.approx(25, abs=0.5)

    rev = client.put(
        f"/api/v1/projects/{pid}/scale",
        json={"revision": rev, "points_xy": [[0, 0], [400, 0]], "length_m": 4},
    ).json()["revision"]
    manifest = client.get(f"/api/v1/projects/{pid}/export?format=json&revision={rev}").json()
    assert manifest["work_area"]["polygon_xy"] == box
    assert manifest["physical_scale"]["work_area_m2"] == pytest.approx(11.2, rel=0.01)
    assert manifest["physical_scale"]["loss_area_m2"] == pytest.approx(2.8, rel=0.03)

    mask[:] = 0
    mask[:, :100] = 255  # outside the outline
    res = edit(mask, rev)
    assert res["loss_ratio_percent"] == 0

    rev = client.delete(f"{url}?revision={res['revision']}").json()["revision"]
    proj = client.get(f"/api/v1/projects/{pid}").json()
    assert proj["work_area"] is None and proj["snapshots"][0]["loss_ratio_percent"] == 12.5


def test_errors_in_mm_account_for_working_copy():
    """Errors come from the reduced working copy, so millimetres need its scale factor."""
    from vision.exporter import build_export_manifest

    match = dict(id="m", method="sift", pairs=20, inliers=15, median_error_px=0.5, reason="", H=None)
    fragment = dict(
        id="f", code="B-001", type="", state="proposed", revision=1, plane_id=None, mask_id="k",
        latest_match=match, latest_decision=None,
    )
    project = dict(
        id="p", title="t", domain="building", revision=1, source_note="",
        reference=dict(id="r", width=3200, height=1800, scale_x=0.5), fragments=[fragment],
        scale=dict(m_per_px=0.01, length_m=1, points_xy=[[0, 0], [100, 0]], source_note="",
                   revision=1, created_at=""),
    )
    coverage = dict(
        confirmed_area_px=0, work_area_px=1, confirmed_area_ratio_percent=0, overlap_warnings=[]
    )
    # 0.5 px on the half-size copy is 1 px of the photo, which is 10 mm
    assert build_export_manifest(project, coverage)["fragments"][0]["median_error_mm"] == 10
    project["scale"] = None
    assert build_export_manifest(project, coverage)["fragments"][0]["median_error_mm"] is None
