"""Repository layer implementing ACID domain operations over SQLite."""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from typing import Any

from storage.database import Database, utc_now_iso


class NotFoundError(Exception):
    """Raised when a requested domain entity does not exist."""


class RevisionConflictError(Exception):
    """Raised when client revision does not match current project revision (HTTP 409)."""


class ConflictError(Exception):
    """Raised on domain state conflicts such as duplicate active jobs or quarantine confirm."""


DEFAULT_LAYERS = {
    "fact_enabled": True,
    "fact_opacity": 1.0,
    "loss_audit_enabled": True,
    "loss_audit_opacity": 0.85,
    "hypothesis_enabled": False,
    "hypothesis_opacity": 0.45,
    "hypothesis_method": "lines",
}


def _gen_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Repository:
    """Strongly structured persistence repository with optimistic concurrency control."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # --- Projects ---

    def create_project(self, title: str, domain: str, source_note: str) -> dict[str, Any]:
        project_id = _gen_id("proj")
        now = utc_now_iso()
        layers_json = json.dumps(DEFAULT_LAYERS)
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO projects (id, title, domain, source_note, created_at, revision, reference_id, layers_json)
                VALUES (?, ?, ?, ?, ?, 1, NULL, ?)
                """,
                (project_id, title.strip(), domain, source_note.strip(), now, layers_json),
            )
        return self.get_project_row(project_id)

    def list_projects(self) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM projects ORDER BY created_at DESC"
            ).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                item["layers"] = json.loads(item.pop("layers_json"))
                frag_counts = conn.execute(
                    "SELECT COUNT(*) AS total, SUM(CASE WHEN state='confirmed' THEN 1 ELSE 0 END) AS confirmed FROM fragments WHERE project_id = ?",
                    (item["id"],),
                ).fetchone()
                item["fragment_count"] = frag_counts["total"] or 0
                item["confirmed_count"] = frag_counts["confirmed"] or 0
                result.append(item)
            return result

    def get_project_row(self, project_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if not row:
                raise NotFoundError(f"Project {project_id} not found")
            item = dict(row)
            item["layers"] = json.loads(item.pop("layers_json"))
            return item

    def delete_project(self, project_id: str) -> None:
        with self.db.transaction() as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            if cur.rowcount == 0:
                raise NotFoundError(f"Project {project_id} not found")

    def _assert_and_bump_revision(
        self, conn: sqlite3.Connection, project_id: str, expected_revision: int
    ) -> int:
        row = conn.execute(
            "SELECT revision FROM projects WHERE id = ?", (project_id,)
        ).fetchone()
        if not row:
            raise NotFoundError(f"Project {project_id} not found")
        current_rev = int(row["revision"])
        if current_rev != expected_revision:
            raise RevisionConflictError(
                f"Revision mismatch: expected {expected_revision}, current {current_rev}"
            )
        new_rev = current_rev + 1
        conn.execute(
            "UPDATE projects SET revision = ? WHERE id = ?", (new_rev, project_id)
        )
        return new_rev

    # --- Assets ---

    def create_asset(
        self,
        project_id: str,
        role: str,
        storage_key: str,
        work_storage_key: str | None,
        width: int,
        height: int,
        work_width: int,
        work_height: int,
        scale_x: float,
        scale_y: float,
        original_name: str,
        mime_type: str,
        sha256: str,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        asset_id = _gen_id("asset")
        now = utc_now_iso()

        def _insert(c: sqlite3.Connection) -> None:
            c.execute(
                """
                INSERT INTO assets (
                    id, project_id, role, storage_key, work_storage_key,
                    width, height, work_width, work_height, scale_x, scale_y,
                    original_name, mime_type, sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id,
                    project_id,
                    role,
                    storage_key,
                    work_storage_key,
                    width,
                    height,
                    work_width,
                    work_height,
                    scale_x,
                    scale_y,
                    original_name,
                    mime_type,
                    sha256,
                    now,
                ),
            )

        if conn is not None:
            _insert(conn)
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
            return dict(row)

        with self.db.transaction() as c:
            _insert(c)
            row = c.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
            return dict(row)

    def get_asset(self, asset_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
            if not row:
                raise NotFoundError(f"Asset {asset_id} not found")
            return dict(row)

    def set_project_reference(
        self,
        project_id: str,
        asset_kwargs: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any] | None, int]:
        """Attach reference image. Reject replacement if analysis jobs already exist (TZ F02)."""
        with self.db.transaction() as conn:
            proj = conn.execute(
                "SELECT id, domain, reference_id, revision FROM projects WHERE id = ?",
                (project_id,),
            ).fetchone()
            if not proj:
                raise NotFoundError(f"Project {project_id} not found")

            job_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM jobs WHERE project_id = ?", (project_id,)
            ).fetchone()["cnt"]
            if proj["reference_id"] is not None and job_count > 0:
                raise ConflictError(
                    "Заміна еталона після першого аналізу потребує створення нового проєкту"
                )

            asset = self.create_asset(project_id=project_id, conn=conn, **asset_kwargs)
            new_rev = int(proj["revision"]) + 1
            conn.execute(
                "UPDATE projects SET reference_id = ?, revision = ? WHERE id = ?",
                (asset["id"], new_rev, project_id),
            )

            default_plane = None
            if proj["domain"] == "mosaic":
                # Default plane equals full reference rectangle (Appendix A)
                w, h = asset["width"], asset["height"]
                poly = [[0, 0], [w, 0], [w, h], [0, h]]
                plane_id = _gen_id("plane")
                conn.execute(
                    """
                    INSERT INTO planes (id, project_id, label, polygon_json, revision, created_at)
                    VALUES (?, ?, 'Полотно', ?, 1, ?)
                    """,
                    (plane_id, project_id, json.dumps(poly), utc_now_iso()),
                )
                row = conn.execute("SELECT * FROM planes WHERE id = ?", (plane_id,)).fetchone()
                default_plane = self._decode_plane(row)

            return asset, default_plane, new_rev

    # --- Planes ---

    @staticmethod
    def _decode_plane(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["polygon_xy"] = json.loads(item.pop("polygon_json"))
        return item

    def create_plane(
        self,
        project_id: str,
        label: str,
        polygon_xy: list[list[float]],
        expected_revision: int,
    ) -> tuple[dict[str, Any], int]:
        plane_id = _gen_id("plane")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            new_rev = self._assert_and_bump_revision(conn, project_id, expected_revision)
            conn.execute(
                """
                INSERT INTO planes (id, project_id, label, polygon_json, revision, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (plane_id, project_id, label.strip(), json.dumps(polygon_xy), now),
            )
            row = conn.execute("SELECT * FROM planes WHERE id = ?", (plane_id,)).fetchone()
            return self._decode_plane(row), new_rev

    def list_planes(self, project_id: str) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM planes WHERE project_id = ? ORDER BY created_at ASC",
                (project_id,),
            ).fetchall()
            return [self._decode_plane(r) for r in rows]

    def get_plane(self, plane_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM planes WHERE id = ?", (plane_id,)).fetchone()
            if not row:
                raise NotFoundError(f"Plane {plane_id} not found")
            return self._decode_plane(row)

    # --- Fragments ---

    def _next_fragment_code(self, conn: sqlite3.Connection, project_id: str, domain: str) -> str:
        prefix = "B" if domain == "building" else "F"
        rows = conn.execute(
            "SELECT code FROM fragments WHERE project_id = ?", (project_id,)
        ).fetchall()
        max_num = 0
        for r in rows:
            parts = r["code"].split("-")
            if len(parts) == 2 and parts[1].isdigit():
                max_num = max(max_num, int(parts[1]))
        return f"{prefix}-{max_num + 1:03d}"

    def create_fragment_with_assets(
        self,
        project_id: str,
        fragment_asset_kwargs: dict[str, Any],
        mask_asset_kwargs: dict[str, Any],
        frag_type: str,
        plane_id: str | None,
        mask_valid: bool,
        mask_reason: str | None,
    ) -> tuple[dict[str, Any], int]:
        with self.db.transaction() as conn:
            proj = conn.execute(
                "SELECT id, domain, revision FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if not proj:
                raise NotFoundError(f"Project {project_id} not found")

            if plane_id is not None:
                plane = conn.execute(
                    "SELECT id FROM planes WHERE id = ? AND project_id = ?",
                    (plane_id, project_id),
                ).fetchone()
                if not plane:
                    raise NotFoundError(f"Plane {plane_id} not found in project")
            elif proj["domain"] == "mosaic":
                default_plane = conn.execute(
                    "SELECT id FROM planes WHERE project_id = ? ORDER BY created_at ASC LIMIT 1",
                    (project_id,),
                ).fetchone()
                if default_plane:
                    plane_id = default_plane["id"]

            frag_asset = self.create_asset(
                project_id=project_id, conn=conn, **fragment_asset_kwargs
            )
            mask_asset = self.create_asset(
                project_id=project_id, conn=conn, **mask_asset_kwargs
            )

            frag_id = _gen_id("frag")
            code = self._next_fragment_code(conn, project_id, proj["domain"])
            new_rev = int(proj["revision"]) + 1
            conn.execute(
                "UPDATE projects SET revision = ? WHERE id = ?", (new_rev, project_id)
            )
            conn.execute(
                """
                INSERT INTO fragments (
                    id, project_id, code, type, plane_id, asset_id, mask_id,
                    state, revision, mask_valid, mask_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'uploaded', ?, ?, ?, ?)
                """,
                (
                    frag_id,
                    project_id,
                    code,
                    frag_type or "fragment",
                    plane_id,
                    frag_asset["id"],
                    mask_asset["id"],
                    new_rev,
                    1 if mask_valid else 0,
                    mask_reason,
                    utc_now_iso(),
                ),
            )
            row = conn.execute("SELECT * FROM fragments WHERE id = ?", (frag_id,)).fetchone()
            return dict(row), new_rev

    def get_fragment(self, fragment_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM fragments WHERE id = ?", (fragment_id,)
            ).fetchone()
            if not row:
                raise NotFoundError(f"Fragment {fragment_id} not found")
            return dict(row)

    def update_fragment_plane(
        self, fragment_id: str, plane_id: str, expected_revision: int
    ) -> tuple[dict[str, Any], int]:
        with self.db.transaction() as conn:
            frag = conn.execute(
                "SELECT * FROM fragments WHERE id = ?", (fragment_id,)
            ).fetchone()
            if not frag:
                raise NotFoundError(f"Fragment {fragment_id} not found")
            plane = conn.execute(
                "SELECT id FROM planes WHERE id = ? AND project_id = ?",
                (plane_id, frag["project_id"]),
            ).fetchone()
            if not plane:
                raise NotFoundError(f"Plane {plane_id} not found")
            new_rev = self._assert_and_bump_revision(
                conn, frag["project_id"], expected_revision
            )
            conn.execute(
                "UPDATE fragments SET plane_id = ?, revision = ? WHERE id = ?",
                (plane_id, new_rev, fragment_id),
            )
            row = conn.execute("SELECT * FROM fragments WHERE id = ?", (fragment_id,)).fetchone()
            return dict(row), new_rev

    def update_fragment_mask(
        self,
        fragment_id: str,
        mask_asset_kwargs: dict[str, Any],
        expected_revision: int,
        reason: str = "",
    ) -> tuple[dict[str, Any], int]:
        """Replace a fragment's binary mask after manual brush editing (P1)."""
        with self.db.transaction() as conn:
            frag = conn.execute(
                "SELECT * FROM fragments WHERE id = ?", (fragment_id,)
            ).fetchone()
            if not frag:
                raise NotFoundError(f"Fragment {fragment_id} not found")
            # A confirmed area may change only through review (TZ 8)
            if frag["state"] in ("confirmed", "processing"):
                raise ConflictError(
                    "Маску не можна змінити під час аналізу або після підтвердження. Спершу поверніть фрагмент на перевірку."
                )
            previous = conn.execute(
                "SELECT id FROM decisions WHERE fragment_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (fragment_id,),
            ).fetchone()
            new_rev = self._assert_and_bump_revision(
                conn, frag["project_id"], expected_revision
            )
            new_mask = self.create_asset(
                project_id=frag["project_id"], conn=conn, **mask_asset_kwargs
            )
            conn.execute(
                """
                UPDATE fragments
                SET mask_id = ?, mask_valid = 1, mask_reason = NULL, revision = ?
                WHERE id = ?
                """,
                (new_mask["id"], new_rev, fragment_id),
            )
            # Audit log entry for manual mask edit
            conn.execute(
                """
                INSERT INTO decisions (
                    id, fragment_id, project_id, match_id, action, final_H_json,
                    origin, reason, actor_role, source_note, previous_decision_id,
                    created_at, revision
                ) VALUES (?, ?, ?, NULL, 'review', NULL, 'manual_adjusted', ?, 'restorer_local', '', ?, ?, ?)
                """,
                (
                    _gen_id("dec"),
                    fragment_id,
                    frag["project_id"],
                    reason.strip() or "Ручне коригування маски фрагмента",
                    previous["id"] if previous else None,
                    utc_now_iso(),
                    new_rev,
                ),
            )
            row = conn.execute("SELECT * FROM fragments WHERE id = ?", (fragment_id,)).fetchone()
            return dict(row), new_rev

    # --- Jobs & Matches ---

    def create_job(
        self,
        fragment_id: str,
        method: str,
        config_id: str,
        expected_revision: int,
    ) -> dict[str, Any]:
        with self.db.transaction() as conn:
            frag = conn.execute(
                "SELECT * FROM fragments WHERE id = ?", (fragment_id,)
            ).fetchone()
            if not frag:
                raise NotFoundError(f"Fragment {fragment_id} not found")

            proj = conn.execute(
                "SELECT id, domain, reference_id, revision FROM projects WHERE id = ?",
                (frag["project_id"],),
            ).fetchone()
            if not proj["reference_id"]:
                raise ConflictError("Спочатку завантажте еталонне зображення")
            if int(proj["revision"]) != expected_revision:
                raise RevisionConflictError(
                    f"Revision mismatch: expected {expected_revision}, current {proj['revision']}"
                )
            if not frag["mask_valid"]:
                raise ConflictError(
                    frag["mask_reason"] or "Некоректна маска фрагмента; завантажте інший кадр"
                )
            if frag["state"] == "confirmed":
                raise ConflictError(
                    "Повторний аналіз підтвердженого фрагмента можливий лише після повернення на перевірку"
                )

            active = conn.execute(
                "SELECT id FROM jobs WHERE fragment_id = ? AND state IN ('queued', 'running')",
                (fragment_id,),
            ).fetchone()
            if active:
                raise ConflictError("Аналіз для цього фрагмента вже виконується")

            job_id = _gen_id("job")
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO jobs (id, fragment_id, project_id, method, state, config_id, started_at)
                VALUES (?, ?, ?, ?, 'queued', ?, ?)
                """,
                (job_id, fragment_id, frag["project_id"], method, config_id, now),
            )
            conn.execute(
                "UPDATE fragments SET state = 'processing' WHERE id = ?",
                (fragment_id,),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return dict(row)

    def mark_job_running(self, job_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE jobs SET state = 'running' WHERE id = ?", (job_id,)
            )

    def complete_job_with_match(
        self,
        job_id: str,
        fragment_id: str,
        plane_id: str | None,
        plane_revision: int | None,
        status: str,
        reason: str | None,
        H: list[list[float]] | None,
        mask_id: str,
        pairs: int,
        inliers: int,
        median_error_px: float | None,
        method: str,
        config_id: str,
        elapsed_ms: int,
        evidence: dict[str, Any],
    ) -> dict[str, Any]:
        match_id = _gen_id("m")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO matches (
                    id, job_id, fragment_id, plane_id, plane_revision, status, reason,
                    H_json, mask_id, pairs, inliers, median_error_px, method, config_id,
                    elapsed_ms, evidence_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    match_id,
                    job_id,
                    fragment_id,
                    plane_id,
                    plane_revision,
                    status,
                    reason,
                    json.dumps(H) if H is not None else None,
                    mask_id,
                    pairs,
                    inliers,
                    median_error_px,
                    method,
                    config_id,
                    elapsed_ms,
                    json.dumps(evidence),
                    now,
                ),
            )
            conn.execute(
                "UPDATE jobs SET state = 'done', ended_at = ? WHERE id = ?",
                (now, job_id),
            )
            conn.execute(
                "UPDATE fragments SET state = ? WHERE id = ?",
                (status, fragment_id),
            )
            row = conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)).fetchone()
            return self._decode_match(row)

    def fail_job(self, job_id: str, fragment_id: str, error_code: str, error_message: str) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE jobs SET state = 'failed', ended_at = ?, error_code = ?, error_message = ?
                WHERE id = ?
                """,
                (now, error_code, error_message, job_id),
            )
            conn.execute(
                "UPDATE fragments SET state = 'error' WHERE id = ?",
                (fragment_id,),
            )

    @staticmethod
    def _decode_match(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        h_raw = item.pop("H_json")
        item["H"] = json.loads(h_raw) if h_raw else None
        ev_raw = item.pop("evidence_json")
        item["evidence"] = json.loads(ev_raw) if ev_raw else {}
        return item

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                raise NotFoundError(f"Job {job_id} not found")
            job = dict(row)
            match_row = conn.execute(
                "SELECT * FROM matches WHERE job_id = ? ORDER BY created_at DESC LIMIT 1",
                (job_id,),
            ).fetchone()
            job["match"] = self._decode_match(match_row) if match_row else None
            return job

    def get_match(self, match_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)).fetchone()
            if not row:
                raise NotFoundError(f"Match {match_id} not found")
            return self._decode_match(row)

    def get_latest_match(self, fragment_id: str) -> dict[str, Any] | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM matches WHERE fragment_id = ? ORDER BY created_at DESC LIMIT 1",
                (fragment_id,),
            ).fetchone()
            return self._decode_match(row) if row else None

    # --- Decisions & Review ---

    @staticmethod
    def _decode_decision(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        h_raw = item.pop("final_H_json")
        item["final_H"] = json.loads(h_raw) if h_raw else None
        return item

    def apply_decision(
        self,
        fragment_id: str,
        action: str,
        expected_revision: int,
        match_id: str | None,
        final_H: list[list[float]] | None,
        origin: str | None,
        reason: str,
        source_note: str = "",
    ) -> tuple[dict[str, Any], dict[str, Any], int]:
        """Atomically record operator decision, update fragment state, and bump revision."""
        with self.db.transaction() as conn:
            frag = conn.execute(
                "SELECT * FROM fragments WHERE id = ?", (fragment_id,)
            ).fetchone()
            if not frag:
                raise NotFoundError(f"Fragment {fragment_id} not found")

            project_id = frag["project_id"]
            current_state = frag["state"]

            # Quarantine cannot be confirmed directly (TZ E03, T06, Appendix A)
            if current_state == "quarantine" and action == "confirm":
                raise ConflictError(
                    "Фрагмент у карантині не можна підтвердити напряму. Виконайте повторний аналіз або процедуру review."
                )

            if action == "confirm" and final_H is None:
                raise ValueError("Для підтвердження обов'язкова матриця final_H")

            new_rev = self._assert_and_bump_revision(conn, project_id, expected_revision)

            prev_dec = conn.execute(
                "SELECT * FROM decisions WHERE fragment_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (fragment_id,),
            ).fetchone()
            prev_dec_id = prev_dec["id"] if prev_dec else None

            resolved_origin = origin or (
                "ai_confirmed" if match_id else "manual_placed"
            )

            if action == "confirm":
                new_state = "confirmed"
            elif action == "reject":
                new_state = "rejected"
                resolved_origin = origin or "system"
            elif action == "reopen":
                # Return to proposed if a valid proposed match exists, else unmatched
                last_m = conn.execute(
                    "SELECT status FROM matches WHERE fragment_id = ? ORDER BY created_at DESC LIMIT 1",
                    (fragment_id,),
                ).fetchone()
                new_state = last_m["status"] if last_m else "unmatched"
                resolved_origin = "system"
            elif action == "review":
                if current_state != "quarantine":
                    raise ConflictError("Процедура review застосовується лише до карантину")
                new_state = "unmatched"
                resolved_origin = "system"
            elif action == "undo":
                # Restore state before previous decision
                if not prev_dec:
                    raise ConflictError("Немає попереднього рішення для скасування")
                older_dec = conn.execute(
                    """
                    SELECT * FROM decisions
                    WHERE fragment_id = ? AND id != ?
                    ORDER BY created_at DESC, rowid DESC LIMIT 1
                    """,
                    (fragment_id, prev_dec_id),
                ).fetchone()
                if older_dec and older_dec["action"] == "confirm":
                    new_state = "confirmed"
                    final_H = json.loads(older_dec["final_H_json"]) if older_dec["final_H_json"] else None
                elif older_dec and older_dec["action"] == "reject":
                    new_state = "rejected"
                else:
                    last_m = conn.execute(
                        "SELECT status FROM matches WHERE fragment_id = ? ORDER BY created_at DESC LIMIT 1",
                        (fragment_id,),
                    ).fetchone()
                    new_state = last_m["status"] if last_m else "uploaded"
                resolved_origin = "system"
            else:
                raise ValueError(f"Unsupported action: {action}")

            dec_id = _gen_id("dec")
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO decisions (
                    id, fragment_id, project_id, match_id, action, final_H_json,
                    origin, reason, actor_role, source_note, previous_decision_id,
                    created_at, revision
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'restorer_local', ?, ?, ?, ?)
                """,
                (
                    dec_id,
                    fragment_id,
                    project_id,
                    match_id,
                    action,
                    json.dumps(final_H) if final_H is not None else None,
                    resolved_origin,
                    reason.strip(),
                    source_note.strip(),
                    prev_dec_id,
                    now,
                    new_rev,
                ),
            )
            conn.execute(
                "UPDATE fragments SET state = ?, revision = ? WHERE id = ?",
                (new_state, new_rev, fragment_id),
            )

            updated_frag = dict(
                conn.execute("SELECT * FROM fragments WHERE id = ?", (fragment_id,)).fetchone()
            )
            decision = self._decode_decision(
                conn.execute("SELECT * FROM decisions WHERE id = ?", (dec_id,)).fetchone()
            )
            return updated_frag, decision, new_rev

    # --- Snapshots & Layers (Section 6.3, 13) ---

    def create_snapshot(
        self,
        project_id: str,
        label: str,
        captured_at: str,
        source_note: str,
        asset_id: str,
        loss_mask_asset_id: str | None,
        loss_ratio_percent: float,
        alignment_error_px: float | None,
        inliers: int,
        expected_revision: int,
    ) -> tuple[dict[str, Any], int]:
        snap_id = _gen_id("snap")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            new_rev = self._assert_and_bump_revision(conn, project_id, expected_revision)
            conn.execute(
                """
                INSERT INTO snapshots (
                    id, project_id, label, captured_at, source_note, asset_id,
                    loss_mask_asset_id, loss_ratio_percent, alignment_error_px,
                    inliers, revision, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap_id,
                    project_id,
                    label.strip(),
                    captured_at.strip(),
                    source_note.strip(),
                    asset_id,
                    loss_mask_asset_id,
                    loss_ratio_percent,
                    alignment_error_px,
                    inliers,
                    new_rev,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM snapshots WHERE id = ?", (snap_id,)).fetchone()
            return dict(row), new_rev

    def set_scale(
        self,
        project_id: str,
        points_xy: list[list[float]] | None,
        length_m: float | None,
        source_note: str,
        expected_revision: int,
    ) -> tuple[dict[str, Any] | None, int]:
        """Record a known distance on the reference; None removes the scale."""
        (x1, y1), (x2, y2) = points_xy or ((None, None), (None, None))
        with self.db.transaction() as conn:
            new_rev = self._assert_and_bump_revision(conn, project_id, expected_revision)
            reference_id = conn.execute(
                "SELECT reference_id FROM projects WHERE id = ?", (project_id,)
            ).fetchone()["reference_id"]
            conn.execute(
                """
                INSERT INTO scale_calibrations (
                    id, project_id, reference_id, x1, y1, x2, y2, length_m,
                    source_note, revision, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _gen_id("scale"),
                    project_id,
                    reference_id,
                    x1,
                    y1,
                    x2,
                    y2,
                    length_m,
                    source_note,
                    new_rev,
                    utc_now_iso(),
                ),
            )
            return self._current_scale(conn, project_id, reference_id), new_rev

    def set_work_area(
        self, project_id: str, polygon_xy: list[list[float]] | None, expected_revision: int
    ) -> tuple[dict[str, Any] | None, int]:
        """Limit audit areas to an outline on the reference; None restores the whole photo."""
        with self.db.transaction() as conn:
            new_rev = self._assert_and_bump_revision(conn, project_id, expected_revision)
            reference_id = conn.execute(
                "SELECT reference_id FROM projects WHERE id = ?", (project_id,)
            ).fetchone()["reference_id"]
            conn.execute(
                """
                INSERT INTO work_areas (id, project_id, reference_id, polygon_json, revision, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    _gen_id("area"),
                    project_id,
                    reference_id,
                    json.dumps(polygon_xy) if polygon_xy else None,
                    new_rev,
                    utc_now_iso(),
                ),
            )
            return self._current_work_area(conn, project_id, reference_id), new_rev

    @staticmethod
    def _current_work_area(
        conn: sqlite3.Connection, project_id: str, reference_id: str | None
    ) -> dict[str, Any] | None:
        """Outline in force. One drawn on another reference photo does not apply."""
        r = conn.execute(
            "SELECT * FROM work_areas WHERE project_id = ? ORDER BY rowid DESC LIMIT 1",
            (project_id,),
        ).fetchone()
        if not r or r["polygon_json"] is None or r["reference_id"] != reference_id:
            return None
        return {
            "id": r["id"],
            "polygon_xy": json.loads(r["polygon_json"]),
            "revision": r["revision"],
            "created_at": r["created_at"],
        }

    @staticmethod
    def _current_scale(
        conn: sqlite3.Connection, project_id: str, reference_id: str | None
    ) -> dict[str, Any] | None:
        """Scale in force. A calibration made on another reference photo does not apply."""
        r = conn.execute(
            "SELECT * FROM scale_calibrations WHERE project_id = ? ORDER BY rowid DESC LIMIT 1",
            (project_id,),
        ).fetchone()
        if not r or r["length_m"] is None or r["reference_id"] != reference_id:
            return None
        return {
            "points_xy": [[r["x1"], r["y1"]], [r["x2"], r["y2"]]],
            "length_m": r["length_m"],
            "m_per_px": r["length_m"] / math.hypot(r["x2"] - r["x1"], r["y2"] - r["y1"]),
            "source_note": r["source_note"],
            "revision": r["revision"],
            "created_at": r["created_at"],
        }

    def update_loss_mask(
        self,
        project_id: str,
        snapshot_id: str,
        mask_asset_id: str,
        ratio_percent: float,
        reason: str,
        expected_revision: int,
    ) -> int:
        """Point the snapshot at a corrected loss mask and log the edit; older masks are kept."""
        with self.db.transaction() as conn:
            new_rev = self._assert_and_bump_revision(conn, project_id, expected_revision)
            snap = conn.execute(
                "SELECT * FROM snapshots WHERE id = ? AND project_id = ?",
                (snapshot_id, project_id),
            ).fetchone()
            if not snap:
                raise NotFoundError(f"Snapshot {snapshot_id} not found")
            conn.execute(
                """
                INSERT INTO loss_mask_edits (
                    id, project_id, snapshot_id, previous_mask_asset_id, previous_ratio_percent,
                    mask_asset_id, ratio_percent, reason, revision, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _gen_id("lme"),
                    project_id,
                    snapshot_id,
                    snap["loss_mask_asset_id"],
                    snap["loss_ratio_percent"],
                    mask_asset_id,
                    ratio_percent,
                    reason,
                    new_rev,
                    utc_now_iso(),
                ),
            )
            conn.execute(
                "UPDATE snapshots SET loss_mask_asset_id = ?, loss_ratio_percent = ? WHERE id = ?",
                (mask_asset_id, ratio_percent, snapshot_id),
            )
            return new_rev

    @staticmethod
    def _with_mask_history(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        """Snapshot plus its mask edits and the untouched automatic mask."""
        snap = dict(row)
        edits = [
            dict(e)
            for e in conn.execute(
                "SELECT * FROM loss_mask_edits WHERE snapshot_id = ? ORDER BY rowid ASC",
                (snap["id"],),
            ).fetchall()
        ]
        snap["loss_mask_edits"] = edits
        snap["auto_loss_mask_asset_id"] = (
            edits[0]["previous_mask_asset_id"] if edits else snap["loss_mask_asset_id"]
        )
        snap["auto_loss_ratio_percent"] = (
            edits[0]["previous_ratio_percent"] if edits else snap["loss_ratio_percent"]
        )
        snap["loss_mask_origin"] = (
            "auto" if snap["loss_mask_asset_id"] == snap["auto_loss_mask_asset_id"] else "manual"
        )
        return snap

    def list_snapshots(self, project_id: str) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM snapshots WHERE project_id = ? ORDER BY captured_at ASC, created_at ASC",
                (project_id,),
            ).fetchall()
            return [self._with_mask_history(conn, r) for r in rows]

    def update_layers(
        self, project_id: str, layers: dict[str, Any], expected_revision: int
    ) -> tuple[dict[str, Any], int]:
        with self.db.transaction() as conn:
            new_rev = self._assert_and_bump_revision(conn, project_id, expected_revision)
            conn.execute(
                "UPDATE projects SET layers_json = ? WHERE id = ?",
                (json.dumps(layers), project_id),
            )
            return layers, new_rev

    # --- Neighbouring fragments (assembly without an archive photo) ---

    def decide_neighbours(
        self,
        project_id: str,
        pair: dict[str, Any],
        action: str,
        expected_revision: int,
    ) -> int:
        """Record what the operator thinks of a suggested pair of touching fragments."""
        with self.db.transaction() as conn:
            new_rev = self._assert_and_bump_revision(conn, project_id, expected_revision)
            metrics = {
                k: v for k, v in pair.items() if k not in ("fragment_a", "fragment_b", "H", "decision")
            }
            conn.execute(
                """
                INSERT INTO neighbour_decisions (
                    id, project_id, fragment_a, fragment_b, action, H_json, metrics_json,
                    revision, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _gen_id("nbr"),
                    project_id,
                    pair["fragment_a"],
                    pair["fragment_b"],
                    action,
                    json.dumps(pair["H"]),
                    json.dumps(metrics),
                    new_rev,
                    utc_now_iso(),
                ),
            )
            return new_rev

    @staticmethod
    def _neighbour_decisions(conn: sqlite3.Connection, project_id: str) -> list[dict[str, Any]]:
        """Every decision about pairs, oldest first; `current` marks those in force."""
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM neighbour_decisions WHERE project_id = ? ORDER BY rowid ASC",
                (project_id,),
            ).fetchall()
        ]
        last = {(r["fragment_a"], r["fragment_b"]): r["id"] for r in rows}
        for r in rows:
            r["H"] = json.loads(r.pop("H_json"))
            r["metrics"] = json.loads(r.pop("metrics_json"))
            r["current"] = (
                r["action"] != "clear" and last[(r["fragment_a"], r["fragment_b"])] == r["id"]
            )
        return rows

    # --- Full Project Hydration ---

    def get_project_full(self, project_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            proj_row = conn.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if not proj_row:
                raise NotFoundError(f"Project {project_id} not found")
            proj = dict(proj_row)
            proj["layers"] = json.loads(proj.pop("layers_json"))

            ref_asset = None
            if proj["reference_id"]:
                ref_row = conn.execute(
                    "SELECT * FROM assets WHERE id = ?", (proj["reference_id"],)
                ).fetchone()
                if ref_row:
                    ref_asset = dict(ref_row)

            planes = [
                self._decode_plane(r)
                for r in conn.execute(
                    "SELECT * FROM planes WHERE project_id = ? ORDER BY created_at ASC",
                    (project_id,),
                ).fetchall()
            ]

            frag_rows = conn.execute(
                "SELECT * FROM fragments WHERE project_id = ? ORDER BY created_at ASC",
                (project_id,),
            ).fetchall()
            fragments: list[dict[str, Any]] = []
            for fr in frag_rows:
                f = dict(fr)
                f["mask_valid"] = bool(f["mask_valid"])
                asset_r = conn.execute(
                    "SELECT width, height, work_width, work_height, scale_x, scale_y, original_name FROM assets WHERE id = ?",
                    (f["asset_id"],),
                ).fetchone()
                f["asset_meta"] = dict(asset_r) if asset_r else None

                match_r = conn.execute(
                    "SELECT * FROM matches WHERE fragment_id = ? ORDER BY created_at DESC LIMIT 1",
                    (f["id"],),
                ).fetchone()
                f["latest_match"] = self._decode_match(match_r) if match_r else None

                dec_r = conn.execute(
                    "SELECT * FROM decisions WHERE fragment_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                    (f["id"],),
                ).fetchone()
                f["latest_decision"] = self._decode_decision(dec_r) if dec_r else None

                # Active confirmed H if confirmed
                if f["state"] == "confirmed":
                    conf_r = conn.execute(
                        """
                        SELECT final_H_json, origin, created_at FROM decisions
                        WHERE fragment_id = ? AND action = 'confirm'
                        ORDER BY created_at DESC, rowid DESC LIMIT 1
                        """,
                        (f["id"],),
                    ).fetchone()
                    if conf_r and conf_r["final_H_json"]:
                        f["confirmed_H"] = json.loads(conf_r["final_H_json"])
                        f["confirmed_origin"] = conf_r["origin"]
                        f["confirmed_at"] = conf_r["created_at"]
                    else:
                        f["confirmed_H"] = None
                else:
                    f["confirmed_H"] = None

                job_r = conn.execute(
                    "SELECT id, state, method, started_at, ended_at, error_code, error_message FROM jobs WHERE fragment_id = ? ORDER BY started_at DESC LIMIT 1",
                    (f["id"],),
                ).fetchone()
                f["latest_job"] = dict(job_r) if job_r else None

                fragments.append(f)

            decisions = [
                self._decode_decision(r)
                for r in conn.execute(
                    "SELECT * FROM decisions WHERE project_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 100",
                    (project_id,),
                ).fetchall()
            ]

            snapshots = [
                self._with_mask_history(conn, r)
                for r in conn.execute(
                    "SELECT * FROM snapshots WHERE project_id = ? ORDER BY captured_at ASC, created_at ASC",
                    (project_id,),
                ).fetchall()
            ]

            proj["reference"] = ref_asset
            proj["planes"] = planes
            proj["fragments"] = fragments
            proj["decisions"] = decisions
            proj["snapshots"] = snapshots
            proj["neighbour_decisions"] = self._neighbour_decisions(conn, project_id)
            proj["scale"] = self._current_scale(conn, project_id, proj["reference_id"])
            proj["work_area"] = self._current_work_area(conn, project_id, proj["reference_id"])
            return proj

    def record_export(
        self, project_id: str, revision: int, fmt: str, storage_key: str
    ) -> dict[str, Any]:
        exp_id = _gen_id("exp")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO exports (id, project_id, revision, created_at, format, storage_key)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (exp_id, project_id, revision, now, fmt, storage_key),
            )
            row = conn.execute("SELECT * FROM exports WHERE id = ?", (exp_id,)).fetchone()
            return dict(row)
