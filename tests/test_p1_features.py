"""Tests for P1 features 1-7: Top-K candidates, mask editor, multi-shard split, server PDF, audit UI."""

from __future__ import annotations

import sqlite3
import time

import cv2
import numpy as np
import pytest

from samples.generate_samples import cut_fragment_on_matte_bg, generate_mosaic_reference
from vision.neighbours import find_neighbours


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def _wait_for_job(client, job_id: str, timeout_s: float = 15.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = client.get(f"/api/v1/jobs/{job_id}")
        assert r.status_code == 200
        data = r.json()
        if data["state"] in ("done", "failed", "interrupted"):
            return data
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} timed out")


def test_p1_top_k_candidates_returned_on_repeating_facade(client):
    """Feature 1: Top-K alternative candidates are persisted in evidence.candidates."""
    pid = client.post("/api/v1/projects", json={"title": "Top-K Repeat", "domain": "building"}).json()["id"]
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
    ref[170:430, 580:840] = window

    rev = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(ref), "image/png"))],
    ).json()["revision"]
    plane_r = client.post(
        f"/api/v1/projects/{pid}/planes",
        json={"label": "A", "polygon_xy": [[40, 80], [960, 80], [960, 520], [40, 520]], "revision": rev},
    ).json()
    plane_id, rev = plane_r["plane"]["id"], plane_r["revision"]

    frag_img, _ = cut_fragment_on_matte_bg(ref, (250, 300), (110, 110), angle_deg=5.0, seed=55)
    up = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment", "plane_id": plane_id},
        files=[("files", ("w.png", _encode_png(frag_img), "image/png"))],
    ).json()
    frag, rev = up["accepted"][0], up["revision"]
    jr = client.post(f"/api/v1/fragments/{frag['id']}/jobs", json={"method": "sift", "revision": rev})
    job = _wait_for_job(client, jr.json()["job_id"])
    assert job["match"]["status"] == "quarantine"
    cands = job["match"]["evidence"].get("candidates", [])
    assert len(cands) >= 2
    assert cands[0]["rank"] == 1
    assert cands[1]["rank"] == 2
    assert cands[1]["H"] is not None


def test_p1_fragment_mask_manual_edit_and_audit_log(client):
    """Feature 2 & 4: Manual mask edit fixes invalid mask, enforces 409/422, and logs decision."""
    pid = client.post("/api/v1/projects", json={"title": "Mask Edit", "domain": "mosaic"}).json()["id"]
    ref = generate_mosaic_reference(500, 400)
    client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(ref), "image/png"))],
    )

    # Clipped fragment -> mask_valid=False initially
    clipped = np.full((300, 300, 3), 242, dtype=np.uint8)
    cv2.rectangle(clipped, (0, 60), (200, 240), (30, 150, 90), -1)
    up = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment"},
        files=[("files", ("clipped.png", _encode_png(clipped), "image/png"))],
    ).json()
    frag, rev = up["accepted"][0], up["revision"]
    assert frag["mask_valid"] is False

    # Empty mask -> 422
    empty_mask = np.zeros((300, 300), dtype=np.uint8)
    bad = client.put(
        f"/api/v1/fragments/{frag['id']}/mask",
        data={"revision": str(rev), "reason": "empty"},
        files={"file": ("mask.png", _encode_png(empty_mask), "image/png")},
    )
    assert bad.status_code == 422

    # Valid edited mask -> 200, mask_valid=True, audit log recorded
    clean_mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(clean_mask, (40, 70), (190, 230), 255, -1)
    ok = client.put(
        f"/api/v1/fragments/{frag['id']}/mask",
        data={"revision": str(rev), "reason": "Прибрано тінь"},
        files={"file": ("mask.png", _encode_png(clean_mask), "image/png")},
    )
    assert ok.status_code == 200
    assert ok.json()["fragment"]["mask_valid"] is True

    # Stale revision -> 409
    stale = client.put(
        f"/api/v1/fragments/{frag['id']}/mask",
        data={"revision": str(rev), "reason": "stale"},
        files={"file": ("mask.png", _encode_png(clean_mask), "image/png")},
    )
    assert stale.status_code == 409

    proj = client.get(f"/api/v1/projects/{pid}").json()
    assert any("Прибрано тінь" in (d.get("reason") or "") for d in proj["decisions"])


def test_p1_multi_shard_auto_split(client):
    """Feature 3: Uploading 2 shards in one frame with split_multi=true creates 2 valid fragments."""
    pid = client.post("/api/v1/projects", json={"title": "Multi Split", "domain": "mosaic"}).json()["id"]
    two_obj = np.full((320, 460, 3), 242, dtype=np.uint8)
    cv2.rectangle(two_obj, (30, 80), (160, 230), (30, 70, 190), -1)
    cv2.rectangle(two_obj, (270, 90), (410, 240), (180, 60, 40), -1)

    up = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment", "split_multi": "true"},
        files=[("files", ("tray.png", _encode_png(two_obj), "image/png"))],
    )
    assert up.status_code == 200
    accepted = up.json()["accepted"]
    assert len(accepted) == 2
    assert all(f["mask_valid"] is True for f in accepted)
    assert [f["code"] for f in accepted] == ["F-001", "F-002"]


def test_p1_server_pdf_report_export_and_ui_modals(client):
    """Feature 5 & 7: Server-side PDF export returns valid multi-page PDF and UI exposes new modals."""
    pid = client.post("/api/v1/projects", json={"title": "PDF Звіт", "domain": "mosaic"}).json()["id"]
    ref = generate_mosaic_reference(800, 560, seed=42)
    up_ref = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(ref), "image/png"))],
    ).json()
    rev = up_ref["revision"]

    pdf_r = client.get(f"/api/v1/projects/{pid}/export?format=pdf&revision={rev}")
    assert pdf_r.status_code == 200
    assert pdf_r.headers["content-type"] == "application/pdf"
    assert pdf_r.content.startswith(b"%PDF-")
    assert len(pdf_r.content) > 5_000

    # Stale revision -> 409
    assert client.get(f"/api/v1/projects/{pid}/export?format=pdf&revision={rev - 1}").status_code == 409

    # Verify UI exposes new P1 controls & modals
    html = client.get("/").text
    for marker in ("modal-mask-editor", "modal-audit-log", "modal-export-summary", "candidates-bar", "toggle-split-multi"):
        assert marker in html


def test_p1_mask_of_confirmed_fragment_is_locked(client):
    """A confirmed area changes only after the fragment is returned to review (TZ 8)."""
    pid = client.post("/api/v1/projects", json={"title": "Lock", "domain": "mosaic"}).json()["id"]
    client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(generate_mosaic_reference(500, 400)), "image/png"))],
    )
    photo = np.full((300, 300, 3), 242, dtype=np.uint8)
    cv2.rectangle(photo, (60, 60), (220, 220), (30, 150, 90), -1)
    up = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment"},
        files=[("files", ("f.png", _encode_png(photo), "image/png"))],
    ).json()
    fid = up["accepted"][0]["id"]
    rev = client.post(
        f"/api/v1/fragments/{fid}/decisions",
        json={
            "action": "confirm",
            "revision": up["revision"],
            "final_H": [[1, 0, 10], [0, 1, 10], [0, 0, 1]],
            "origin": "manual_placed",
        },
    ).json()["revision"]

    mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(mask, (60, 60), (200, 200), 255, -1)

    def put(revision):
        return client.put(
            f"/api/v1/fragments/{fid}/mask",
            data={"revision": str(revision)},
            files={"file": ("mask.png", _encode_png(mask), "image/png")},
        )

    assert put(rev).status_code == 409
    rev = client.post(
        f"/api/v1/fragments/{fid}/decisions", json={"action": "reopen", "revision": rev}
    ).json()["revision"]
    assert put(rev).status_code == 200
    log = client.get(f"/api/v1/projects/{pid}").json()["decisions"]
    assert log[0]["previous_decision_id"] == log[1]["id"]


def test_p1_old_database_accepts_pdf_exports(tmp_path):
    """Databases created before the PDF format keep their export records and accept new ones."""
    from storage.database import SCHEMA_SQL, Database

    path = tmp_path / "old.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA_SQL.replace("('png', 'json', 'pdf')", "('png', 'json')"))
    conn.execute(
        "INSERT INTO projects (id, title, domain, created_at, revision, layers_json) VALUES ('p', 'P', 'mosaic', 't', 1, '{}')"
    )
    conn.execute("INSERT INTO exports VALUES ('e1', 'p', 1, 't', 'png', 'k')")
    conn.commit()
    conn.close()

    for _ in range(2):  # the second start must leave the table alone
        db = Database(path)
    with db.transaction() as conn:
        conn.execute("INSERT INTO exports VALUES ('e2', 'p', 1, 't', 'pdf', 'k')")
        assert conn.execute("SELECT COUNT(*) FROM exports").fetchone()[0] == 2


def test_p1_pdf_states_scale_and_every_fragment(monkeypatch):
    """The report shows real sizes once a scale is set and does not cut long fragment lists."""
    from vision import pdf_report

    drawn: list[str] = []
    original = pdf_report.ImageDraw.ImageDraw.text
    monkeypatch.setattr(
        pdf_report.ImageDraw.ImageDraw,
        "text",
        lambda self, xy, text, *a, **k: (drawn.append(text), original(self, xy, text, *a, **k))[1],
    )
    match = {"inliers": 20, "pairs": 25, "median_error_px": 1.0, "method": "sift", "reason": None}
    project = {
        "id": "p",
        "title": "Фасад",
        "domain": "building",
        "revision": 3,
        "source_note": "",
        "reference": {"width": 1000, "height": 500, "scale_x": 0.5},
        "scale": {"m_per_px": 0.01, "length_m": 10},
        "fragments": [
            {"id": f"f{i}", "code": f"B-{i:03}", "state": "proposed", "latest_match": match}
            for i in range(1, 81)
        ],
        "decisions": [],
    }
    coverage = {"confirmed_area_ratio_percent": 10.0, "work_area_px": 500_000, "overlap_warnings": []}
    pdf = pdf_report.render_pdf_report(project, coverage, np.zeros((250, 500, 3), dtype=np.uint8))
    assert pdf.startswith(b"%PDF-")
    assert "10 × 5 м" in drawn
    assert "10,0% (5 м²)" in drawn
    assert "1,00 px ≈ 20,0 мм" in drawn
    assert "B-080" in drawn
    assert "proposed" not in drawn


def test_p1_mask_from_browser_canvas_keeps_the_background_out(client):
    """A canvas PNG has an opaque alpha channel, so the mask is read from its black and white."""
    pid = client.post("/api/v1/projects", json={"title": "Canvas", "domain": "mosaic"}).json()["id"]
    client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(generate_mosaic_reference(500, 400)), "image/png"))],
    )
    photo = np.full((300, 300, 3), 242, dtype=np.uint8)
    cv2.rectangle(photo, (60, 60), (220, 220), (30, 150, 90), -1)
    up = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment"},
        files=[("files", ("f.png", _encode_png(photo), "image/png"))],
    ).json()
    rgba = np.zeros((300, 300, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    rgba[60:200, 60:200, :3] = 255
    res = client.put(
        f"/api/v1/fragments/{up['accepted'][0]['id']}/mask",
        data={"revision": str(up["revision"])},
        files={"file": ("mask.png", _encode_png(rgba), "image/png")},
    ).json()
    saved = client.get(res["fragment"]["mask_url"]).content
    mask = cv2.imdecode(np.frombuffer(saved, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert np.count_nonzero(mask) == 140 * 140


def test_p1_third_equal_position_also_means_ambiguous(monkeypatch):
    """A repeat found only on the third pass must lead to quarantine as well (Appendix A)."""
    from vision import matcher

    # Pass 1 finds the piece at x=20 with 40 pairs, pass 2 a weaker place, pass 3 an equal one
    grid = np.array([[x, y] for x in range(10, 90, 10) for y in range(10, 90, 16)], dtype=np.float32)
    passes = iter([(grid, 20), (grid[::3], 160), (grid, 300)])

    def fake_sift(*_args, **_kwargs):
        pts, dx = next(passes)
        return pts, pts + np.array([dx, 50], dtype=np.float32)

    monkeypatch.setattr(matcher, "_extract_and_match_sift", fake_sift)
    result = matcher.match_fragment_to_reference(
        frag_work_bgr=np.zeros((100, 100, 3), dtype=np.uint8),
        frag_mask_full=np.full((100, 100), 255, dtype=np.uint8),
        frag_scale_x=1.0,
        frag_scale_y=1.0,
        ref_work_bgr=np.zeros((200, 420, 3), dtype=np.uint8),
        ref_full_width=420,
        ref_full_height=200,
        ref_scale_x=1.0,
        ref_scale_y=1.0,
    )
    assert len(result.evidence["candidates"]) == 3
    assert result.status == "quarantine"
    assert result.reason.startswith("ambiguous_repeat")


def test_overlap_above_five_percent_needs_an_explanation(client):
    """TZ 10.3: such a confirmation is refused until the operator explains it."""
    pid = client.post("/api/v1/projects", json={"title": "Overlap", "domain": "mosaic"}).json()["id"]
    client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("ref.png", _encode_png(generate_mosaic_reference(500, 400)), "image/png"))],
    )
    photo = np.full((200, 200, 3), 242, dtype=np.uint8)
    cv2.rectangle(photo, (50, 50), (149, 149), (30, 150, 90), -1)
    up = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment"},
        files=[("files", (f"f{k}.png", _encode_png(photo), "image/png")) for k in range(3)],
    ).json()
    ids = [f["id"] for f in up["accepted"]]

    def confirm(fid, revision, dx, **extra):
        body = {"action": "confirm", "revision": revision, "origin": "manual_placed", **extra}
        body["final_H"] = [[1, 0, dx], [0, 1, 0], [0, 0, 1]]
        return client.post(f"/api/v1/fragments/{fid}/decisions", json=body)

    rev = confirm(ids[0], up["revision"], 0).json()["revision"]
    refused = confirm(ids[1], rev, 50)
    assert refused.status_code == 409
    assert refused.json()["code"] == "overlap_note_required"
    assert refused.json()["overlaps"][0]["code"] == "F-001"
    assert 45 < refused.json()["overlaps"][0]["overlap_ratio_percent"] < 55
    assert client.get(f"/api/v1/projects/{pid}").json()["revision"] == rev  # nothing was stored
    assert confirm(ids[1], rev, 50, overlap_note="  ").status_code == 409

    done = confirm(ids[1], rev, 50, overlap_note="Скол закриває шов")
    assert done.status_code == 200
    note = done.json()["decision"]["source_note"]
    assert note.startswith("Накладання з F-001 (") and note.endswith("Скол закриває шов")
    rev = done.json()["revision"]
    assert confirm(ids[2], rev, 250).status_code == 200  # no overlap, no question
    manifest = client.get(f"/api/v1/projects/{pid}/export?format=json&revision={rev + 1}").json()
    assert manifest["fragments"][1]["decision_note"] == note


def test_pdf_report_in_english_and_with_loss_edits(monkeypatch):
    """The English report has no Ukrainian except the operator's own words; loss edits are logged."""
    import re

    from api.config import load_settings
    from api.translations import load_server_messages
    from vision import pdf_report

    drawn: list[str] = []
    original = pdf_report.ImageDraw.ImageDraw.text
    monkeypatch.setattr(
        pdf_report.ImageDraw.ImageDraw,
        "text",
        lambda self, xy, text, *a, **k: (drawn.append(text), original(self, xy, text, *a, **k))[1],
    )
    decision = {
        "fragment_id": "f1",
        "action": "confirm",
        "origin": "ai_confirmed",
        "created_at": "2026-12-30T10:00:00Z",
        "revision": 4,
        "reason": "Підтверджено оператором, альтернативна позиція №2",
        "source_note": "Накладання з F-002 (12.0%): seam",
    }
    project = {
        "id": "p",
        "title": "Facade",
        "domain": "building",
        "revision": 5,
        "source_note": "",
        "reference": {"width": 1000, "height": 500, "scale_x": 1.0},
        "scale": {"m_per_px": 0.01, "length_m": 10},
        "fragments": [
            {
                "id": "f1",
                "code": "B-001",
                "state": "confirmed",
                "confirmed_origin": "ai_confirmed",
                "latest_match": {"inliers": 20, "pairs": 25, "median_error_px": 1.0, "method": "sift"},
                "latest_decision": decision,
            }
        ],
        "decisions": [decision],
        "snapshots": [
            {
                "label": "Audit",
                "loss_ratio_percent": 5.0,
                "loss_mask_edits": [
                    {"created_at": "2026-12-30T11:00:00Z", "revision": 5, "reason": "shadow removed"}
                ],
            }
        ],
    }
    coverage = {
        "confirmed_area_ratio_percent": 10.0,
        "work_area_px": 500_000,
        "overlap_warnings": [
            {"fragment_a": "B-001", "fragment_b": "B-002", "overlap_px": 9, "overlap_ratio_percent": 12.0}
        ],
    }
    translate = load_server_messages(load_settings().web_dir)
    ref = np.zeros((250, 500, 3), dtype=np.uint8)
    pdf_report.render_pdf_report(project, coverage, ref, lang="en", server_text=translate)
    assert not [text for text in drawn if re.search("[а-яіїєґ]", text, re.IGNORECASE)]
    log = " ".join(drawn[drawn.index("3. Operator decision log") :])
    assert "Audit • Loss mask changed: shadow removed" in log
    assert "alternative position №2. Overlap with F-002 (12.0%): seam" in log
    assert log.index("rev. 5") < log.index("rev. 4")


def test_disk_method_needs_the_weights_on_disk(monkeypatch, tmp_path):
    """An analysis never downloads anything: without the weights the method is unavailable."""
    from vision import matcher, weights

    monkeypatch.setattr(weights, "weights_dir", lambda: tmp_path)
    assert not weights.weights_present()
    assert not matcher.is_disk_lightglue_available()
    assert not any(weights.is_intact(w) for w in weights.WEIGHTS)
    for w in weights.WEIGHTS:
        (tmp_path / w.file_name).write_bytes(b"broken")
    assert weights.weights_present()
    assert not any(weights.is_intact(w) for w in weights.WEIGHTS)


def test_auto_uses_sift_and_disk_features_are_computed_once(monkeypatch):
    """Auto never waits for the neural method; an image is described once however often it is searched."""
    from vision import matcher

    used = []
    empty = np.empty((0, 2), dtype=np.float32)
    monkeypatch.setattr(matcher, "is_disk_lightglue_available", lambda: True)
    monkeypatch.setattr(
        matcher, "_extract_and_match_sift", lambda *a, **k: used.append("sift") or (empty, empty)
    )
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    full = np.full((64, 64), 255, dtype=np.uint8)
    result = matcher.match_fragment_to_reference(
        image, full, 1.0, 1.0, image, 64, 64, 1.0, 1.0, method="auto"
    )
    assert used == ["sift"] and result.method == "sift"

    torch = pytest.importorskip("torch")
    calls = []

    class Found:
        keypoints = torch.zeros((1, 2))
        descriptors = torch.zeros((1, 128))

    def disk(tensor, *_args, **_kwargs):
        calls.append(tensor.shape)
        return [Found]

    monkeypatch.setattr(matcher, "_disk_lightglue_models", lambda: (torch.device("cpu"), disk, None))
    monkeypatch.setattr(matcher, "_feature_cache", type(matcher._feature_cache)())
    matcher._disk_features(image, 10)
    matcher._disk_features(image.copy(), 10)
    assert len(calls) == 1
    matcher._disk_features(image + 1, 10)
    assert len(calls) == 2
    for value in range(2, 9):
        matcher._disk_features(image + value, 10)
    assert len(matcher._feature_cache) == matcher._FEATURE_CACHE_SIZE


def test_strip_convolution_equals_the_whole_one():
    """Splitting saves memory only; the numbers must not change, borders and seams included."""
    torch = pytest.importorskip("torch")
    from vision.matcher import _convolve_in_strips

    torch.manual_seed(1)
    layer = torch.nn.Conv2d(3, 5, 5, padding="same")
    for height in (16, 64, 65, 150):
        x = torch.rand(1, 3, height, 40)
        with torch.inference_mode():
            assert torch.allclose(layer(x), _convolve_in_strips(layer)(x), atol=1e-5)


def test_disk_tries_four_positions_and_returns_original_coordinates(monkeypatch):
    """The best of four quarter turns is used and its points refer to the fragment as photographed."""
    from vision import matcher

    height, width = 30, 50
    code = np.arange(height * width, dtype=np.int32).reshape(height, width)
    frag = np.dstack([code % 256, code // 256, np.zeros_like(code)]).astype(np.uint8)
    mask = np.full((height, width), 255, dtype=np.uint8)
    rng = np.random.default_rng(5)
    for wanted in range(4):
        turn = iter(range(4))

        def fake(rotated, rotated_mask, *_args, wanted=wanted, turn=turn):
            assert rotated.shape[:2] == rotated_mask.shape
            count = 20 if next(turn) == wanted else 3
            h, w = rotated.shape[:2]
            pts = np.column_stack([rng.integers(0, w, count), rng.integers(0, h, count)])
            colours = rotated[pts[:, 1], pts[:, 0]].astype(np.int32)
            ids = colours[:, 0] + 256 * colours[:, 1]
            # "Reference" point: where this very pixel lies in the original fragment
            return pts.astype(np.float32), np.column_stack([ids % width, ids // width]).astype(np.float32)

        monkeypatch.setattr(matcher, "_extract_and_match_disk_lightglue", fake)
        pts_f, pts_r = matcher._match_disk_in_four_positions(frag, mask, frag, mask)
        assert len(pts_f) == 20
        assert np.array_equal(pts_f, pts_r)


def _jagged_shards(image: np.ndarray, seed: int) -> list[np.ndarray]:
    """Break an image in 2 x 2 along rough lines and photograph every piece turned."""
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]

    def rough(n: int) -> np.ndarray:
        line = np.zeros(n)
        for amp, sigma in ((24, 14), (8, 4)):
            v = cv2.GaussianBlur(rng.normal(0, 1, (1, n)).astype(np.float32), (0, 0), sigma)[0]
            line += v / np.abs(v).max() * amp
        return line

    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    label = (xs > w / 2 + rough(h)[:, None]) + 2 * (ys > h / 2 + rough(w)[None, :])
    photos = []
    for k in range(4):
        mask = np.where(label == k, 255, 0).astype(np.uint8)
        mask[:3] = mask[-3:] = 0
        mask[:, :3] = mask[:, -3:] = 0
        py, px = np.nonzero(mask)
        centre = (float(px.mean()), float(py.mean()))
        side = int(np.hypot(np.ptp(px), np.ptp(py)) * 1.25) + 40
        turn = cv2.getRotationMatrix2D(centre, float(rng.uniform(-170, 170)), 1.0)
        turn[:, 2] += side / 2 - np.array(centre)
        photo = np.full((side, side, 3), (241, 239, 238), np.uint8)
        there = cv2.warpAffine(mask, turn, (side, side)) > 127
        photo[there] = cv2.warpAffine(image, turn, (side, side), flags=cv2.INTER_CUBIC)[there]
        photos.append(photo)
    return photos


def test_neighbours_are_found_without_any_archive_photo(client):
    """Pieces of one broken panel are paired by their edges; the decision is stored and reversible."""
    image = generate_mosaic_reference(800, 600)
    pid = client.post("/api/v1/projects", json={"title": "No archive", "domain": "mosaic"}).json()["id"]
    up = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "fragment"},
        files=[
            ("files", (f"s{k}.png", _encode_png(p), "image/png"))
            for k, p in enumerate(_jagged_shards(image, 11))
        ],
    ).json()
    order = {f["id"]: k for k, f in enumerate(up["accepted"])}
    assert len(order) == 4

    found = client.get(f"/api/v1/projects/{pid}/neighbours").json()
    pairs = {(order[p["fragment_a"]], order[p["fragment_b"]]) for p in found["pairs"]}
    assert len(pairs) >= 3
    assert pairs <= {(0, 1), (0, 2), (1, 3), (2, 3)}  # never the pieces lying across the corner

    first = found["pairs"][0]
    body = {k: first[k] for k in ("fragment_a", "fragment_b")}
    url = f"/api/v1/projects/{pid}/neighbours"
    rev = client.post(url, json={**body, "action": "confirm", "revision": found["revision"]}).json()["revision"]
    assert client.get(url).json()["pairs"][0]["decision"] == "confirm"
    assert client.post(url, json={**body, "action": "reject", "revision": rev - 1}).status_code == 409
    client.post(url, json={**body, "action": "clear", "revision": rev})
    assert client.get(url).json()["pairs"][0]["decision"] is None
    log = client.get(f"/api/v1/projects/{pid}").json()["neighbour_decisions"]
    assert [d["action"] for d in log] == ["confirm", "clear"]
    strange = {"fragment_a": first["fragment_a"], "fragment_b": "x", "action": "confirm", "revision": rev + 1}
    assert client.post(url, json=strange).status_code == 404


def _facade(mirrored: bool) -> np.ndarray:
    rng = np.random.default_rng(4)
    noise = lambda w: cv2.resize(  # noqa: E731
        rng.integers(40, 220, (20, w // 20, 3), dtype=np.uint8), (w, 400), interpolation=cv2.INTER_CUBIC
    )
    if not mirrored:
        return noise(800)
    half = noise(400)
    return np.hstack([half, half[:, ::-1]])


def test_symmetry_fills_from_surviving_matter_or_refuses():
    from vision.hypothesis import complete_from_archive, complete_from_symmetry

    lost = np.zeros((400, 800), np.uint8)
    cv2.rectangle(lost, (520, 90), (680, 300), 255, -1)
    whole = _facade(mirrored=True)
    ruin = whole.copy()
    ruin[lost > 0] = (90, 110, 130)
    made = complete_from_symmetry(ruin, lost)
    filled = made.image[..., 3] > 0
    assert made.filled_percent > 95 and made.similarity > 0.8
    assert made.sources[0]["kind"] == "mirror" and abs(made.sources[0]["axis_x"] - 400) <= 2
    assert not filled[lost == 0].any()  # surviving matter is never repainted
    assert np.abs(made.image[filled, :3].astype(int) - whole[filled]).mean() < 8

    # Nothing to copy: the place stays empty instead of being invented
    plain = _facade(mirrored=False)
    plain[lost > 0] = (90, 110, 130)
    assert complete_from_symmetry(plain, lost).filled_percent == 0

    archive = complete_from_archive(whole, ruin, lost)
    assert np.array_equal(archive.image[..., 3] > 0, lost > 0)


def test_hypothesis_never_enters_facts(client, monkeypatch):
    """The completion is served as its own layer; coverage and the final PNG do not change (T13)."""
    whole = _facade(mirrored=True)
    ruin = whole.copy()
    ruin[90:300, 520:680] = (90, 110, 130)
    pid = client.post("/api/v1/projects", json={"title": "Hyp", "domain": "building"}).json()["id"]
    rev = client.post(
        f"/api/v1/projects/{pid}/assets",
        data={"role": "reference"},
        files=[("files", ("r.png", _encode_png(whole), "image/png"))],
    ).json()["revision"]
    snap = client.post(
        f"/api/v1/projects/{pid}/snapshots",
        data={"label": "Now", "captured_at": "2026-12-01", "revision": str(rev)},
        files={"file": ("n.png", _encode_png(ruin), "image/png")},
    ).json()
    url = f"/api/v1/projects/{pid}/snapshots/{snap['snapshot']['id']}/hypothesis"
    info = client.get(f"{url}?method=symmetry").json()
    assert info["filled_percent"] > 80 and info["included_in_coverage"] is False
    layer = client.get(f"{url}?method=symmetry&view=layer").content
    assert cv2.imdecode(np.frombuffer(layer, np.uint8), cv2.IMREAD_UNCHANGED).shape == (400, 800, 4)
    picture = client.get(f"{url}?method=archive&view=picture&lang=en")
    assert "hypothesis_archive" in picture.headers["content-disposition"]
    assert cv2.imdecode(np.frombuffer(picture.content, np.uint8), cv2.IMREAD_COLOR).shape[0] > 400
    assert client.get(f"{url}?method=magic").status_code == 422
    monkeypatch.setattr("api.routes.lama_ready", lambda: False)
    refused = client.get(f"{url}?method=ai")
    assert refused.status_code == 409 and "scripts.weights" in refused.text

    rev = client.put(
        f"/api/v1/projects/{pid}/layers",
        json={"revision": snap["revision"], "hypothesis_enabled": True, "hypothesis_method": "symmetry"},
    ).json()["revision"]
    manifest = client.get(f"/api/v1/projects/{pid}/export?format=json&revision={rev}").json()
    assert manifest["layers_state"]["hypothesis_method"] == "symmetry"
    assert manifest["coverage"]["confirmed_area_ratio_percent"] == 0.0
    png = client.get(f"/api/v1/projects/{pid}/export?format=png&revision={rev}").content
    assert not cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)[..., 3].any()


def test_small_shard_does_not_fit_into_hollow_of_a_big_one():
    """Tolerance must follow the smaller piece, otherwise it "touches" with its whole outline."""
    rng = np.random.default_rng(4)
    big = np.zeros((2000, 2000), np.uint8)
    cv2.circle(big, (1000, 1000), 900, 255, -1)
    cv2.ellipse(big, (1000, 1000), (190, 120), 20, 0, 360, 0, -1)
    cv2.rectangle(big, (1000, 960), (1999, 1040), 0, -1)  # opens the hollow to the outside
    small = np.zeros((420, 420), np.uint8)
    angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    radius = 1 + rng.uniform(-0.12, 0.12, 40)
    outline = np.column_stack([210 + 165 * radius * np.cos(angles), 210 + 100 * radius * np.sin(angles)])
    cv2.fillPoly(small, [outline.astype(np.int32)], 255)
    photos = [
        (name, np.full((*mask.shape, 3), 150, np.uint8), mask) for name, mask in (("big", big), ("small", small))
    ]
    assert find_neighbours(photos) == []


def test_ai_paints_only_what_symmetry_left(monkeypatch):
    """Copied pixels stay as they are; the invented ones are reported and outlined."""
    from vision.hypothesis import complete_from_symmetry, complete_with_ai, mark_invented

    now = _facade(mirrored=True)
    lost = np.zeros(now.shape[:2], np.uint8)
    lost[90:300, 520:680] = 255
    lost[150:220, 150:260] = 255  # the mirror twin is lost as well, so symmetry cannot help here
    now[lost > 0] = (90, 110, 130)
    asked = []

    def paint(image, hole):
        asked.append(hole.copy())
        return np.full_like(image, 7)

    monkeypatch.setattr("vision.inpaint.paint_hole", paint)
    copied, made = complete_from_symmetry(now, lost), complete_with_ai(now, lost)
    known = copied.image[..., 3] > 0
    assert known.any() and (made.image[known] == copied.image[known]).all()
    assert (asked[0] == ((lost > 0) & ~known)).all()
    assert (made.image[made.invented, :3] == 7).all()
    assert made.filled_percent == 100.0 and not made.image[lost == 0].any()
    assert made.sources[-1]["kind"] == "ai" and 0 < made.sources[-1]["share_percent"] < 100
    marked = mark_invented(made)
    away = known & (cv2.dilate(made.invented.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
    assert (marked[away] == made.image[away]).all() and (marked != made.image).any()


def test_lama_continues_a_plain_surface():
    from vision.weights import lama_ready

    if not lama_ready():
        pytest.skip("LaMa weights are not installed")
    from vision.inpaint import paint_hole

    wall = np.full((256, 320, 3), (120, 170, 200), np.uint8)
    wall[120:136] = (60, 80, 90)  # a cornice that runs through the hole
    hole = np.zeros((256, 320), bool)
    hole[90:170, 130:190] = True
    ruin = wall.copy()
    ruin[hole] = (30, 30, 30)
    painted = paint_hole(ruin, hole)
    assert (painted[~hole] == ruin[~hole]).all()
    assert np.abs(painted[hole].astype(int) - wall[hole]).mean() < 20
