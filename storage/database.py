"""SQLite database initialization, connection management, and crash recovery."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    domain TEXT NOT NULL CHECK (domain IN ('mosaic', 'building')),
    source_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    reference_id TEXT NULL,
    layers_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (
        role IN ('reference', 'fragment', 'mask', 'snapshot', 'loss_mask', 'hypothesis')
    ),
    storage_key TEXT NOT NULL,
    work_storage_key TEXT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    work_width INTEGER NOT NULL,
    work_height INTEGER NOT NULL,
    scale_x REAL NOT NULL DEFAULT 1.0,
    scale_y REAL NOT NULL DEFAULT 1.0,
    original_name TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS planes (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    label TEXT NOT NULL,
    polygon_json TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS fragments (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    code TEXT NOT NULL,
    type TEXT NOT NULL DEFAULT 'fragment',
    plane_id TEXT NULL,
    asset_id TEXT NOT NULL,
    mask_id TEXT NOT NULL,
    state TEXT NOT NULL CHECK (
        state IN (
            'uploaded', 'processing', 'proposed', 'quarantine',
            'unmatched', 'confirmed', 'rejected', 'error'
        )
    ),
    revision INTEGER NOT NULL DEFAULT 1,
    mask_valid INTEGER NOT NULL DEFAULT 1,
    mask_reason TEXT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (project_id, code),
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (plane_id) REFERENCES planes(id) ON DELETE SET NULL,
    FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE,
    FOREIGN KEY (mask_id) REFERENCES assets(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    fragment_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    method TEXT NOT NULL,
    state TEXT NOT NULL CHECK (
        state IN ('queued', 'running', 'done', 'failed', 'interrupted')
    ),
    config_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT NULL,
    error_code TEXT NULL,
    error_message TEXT NULL,
    FOREIGN KEY (fragment_id) REFERENCES fragments(id) ON DELETE CASCADE,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS matches (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    fragment_id TEXT NOT NULL,
    plane_id TEXT NULL,
    plane_revision INTEGER NULL,
    status TEXT NOT NULL CHECK (status IN ('proposed', 'quarantine', 'unmatched')),
    reason TEXT NULL,
    H_json TEXT NULL,
    mask_id TEXT NOT NULL,
    pairs INTEGER NOT NULL DEFAULT 0,
    inliers INTEGER NOT NULL DEFAULT 0,
    median_error_px REAL NULL,
    method TEXT NOT NULL,
    config_id TEXT NOT NULL,
    elapsed_ms INTEGER NOT NULL DEFAULT 0,
    evidence_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE,
    FOREIGN KEY (fragment_id) REFERENCES fragments(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS decisions (
    id TEXT PRIMARY KEY,
    fragment_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    match_id TEXT NULL,
    action TEXT NOT NULL CHECK (
        action IN ('confirm', 'reject', 'reopen', 'undo', 'review')
    ),
    final_H_json TEXT NULL,
    origin TEXT NOT NULL CHECK (
        origin IN ('ai_confirmed', 'manual_adjusted', 'manual_placed', 'system')
    ),
    reason TEXT NOT NULL DEFAULT '',
    actor_role TEXT NOT NULL DEFAULT 'restorer_local',
    source_note TEXT NOT NULL DEFAULT '',
    previous_decision_id TEXT NULL,
    created_at TEXT NOT NULL,
    revision INTEGER NOT NULL,
    FOREIGN KEY (fragment_id) REFERENCES fragments(id) ON DELETE CASCADE,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (match_id) REFERENCES matches(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS snapshots (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    label TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    source_note TEXT NOT NULL DEFAULT '',
    asset_id TEXT NOT NULL,
    loss_mask_asset_id TEXT NULL,
    loss_ratio_percent REAL NOT NULL DEFAULT 0.0,
    alignment_error_px REAL NULL,
    inliers INTEGER NOT NULL DEFAULT 0,
    revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (asset_id) REFERENCES assets(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS loss_mask_edits (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    snapshot_id TEXT NOT NULL,
    previous_mask_asset_id TEXT NOT NULL,
    previous_ratio_percent REAL NOT NULL,
    mask_asset_id TEXT NOT NULL,
    ratio_percent REAL NOT NULL,
    reason TEXT NOT NULL,
    revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (snapshot_id) REFERENCES snapshots(id) ON DELETE CASCADE
);

-- Append-only: the latest row is in force; NULL length_m means the scale was removed
CREATE TABLE IF NOT EXISTS scale_calibrations (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    reference_id TEXT NOT NULL,
    x1 REAL NULL,
    y1 REAL NULL,
    x2 REAL NULL,
    y2 REAL NULL,
    length_m REAL NULL,
    source_note TEXT NOT NULL DEFAULT '',
    revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

-- Append-only: the latest row is in force; NULL polygon_json means the whole photo counts
CREATE TABLE IF NOT EXISTS work_areas (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    reference_id TEXT NOT NULL,
    polygon_json TEXT NULL,
    revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS exports (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    format TEXT NOT NULL CHECK (format IN ('png', 'json', 'pdf')),
    storage_key TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

-- Append-only: the latest row of a pair is in force; 'clear' takes the decision back
CREATE TABLE IF NOT EXISTS neighbour_decisions (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    fragment_a TEXT NOT NULL,
    fragment_b TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('confirm', 'reject', 'clear')),
    H_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (fragment_a) REFERENCES fragments(id) ON DELETE CASCADE,
    FOREIGN KEY (fragment_b) REFERENCES fragments(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_neighbour_decisions_project ON neighbour_decisions(project_id);
CREATE INDEX IF NOT EXISTS idx_assets_project ON assets(project_id);
CREATE INDEX IF NOT EXISTS idx_fragments_project ON fragments(project_id);
CREATE INDEX IF NOT EXISTS idx_jobs_fragment ON jobs(fragment_id);
CREATE INDEX IF NOT EXISTS idx_matches_fragment ON matches(fragment_id);
CREATE INDEX IF NOT EXISTS idx_decisions_fragment ON decisions(fragment_id);
CREATE INDEX IF NOT EXISTS idx_snapshots_project ON snapshots(project_id);
CREATE INDEX IF NOT EXISTS idx_work_areas_project ON work_areas(project_id);
CREATE INDEX IF NOT EXISTS idx_scale_project ON scale_calibrations(project_id);
CREATE INDEX IF NOT EXISTS idx_loss_mask_edits_snapshot ON loss_mask_edits(snapshot_id);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Database:
    """SQLite database wrapper enforcing PRAGMA foreign_keys=ON and ACID transactions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.executescript(SCHEMA_SQL)
            self._allow_pdf_exports(conn)

    @staticmethod
    def _allow_pdf_exports(conn: sqlite3.Connection) -> None:
        """Rebuild `exports` in databases created before the PDF format was added."""
        table_sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'exports'"
        ).fetchone()[0]
        if "'pdf'" in table_sql:
            return
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ALTER TABLE exports RENAME TO exports_old")
        start = SCHEMA_SQL.index("CREATE TABLE IF NOT EXISTS exports")
        conn.execute(SCHEMA_SQL[start : SCHEMA_SQL.index(";", start)])
        conn.execute(
            """
            INSERT INTO exports (id, project_id, revision, created_at, format, storage_key)
            SELECT id, project_id, revision, created_at, format, storage_key FROM exports_old
            """
        )
        conn.execute("DROP TABLE exports_old")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def recover_interrupted_jobs(self) -> int:
        """Mark unfinished jobs as interrupted on startup (TZ Section 11.3).

        Confirmed decisions are never modified; fragments that were `processing`
        revert to `uploaded` so they can be retried cleanly without duplicates.
        """
        now = utc_now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                """
                SELECT id, fragment_id FROM jobs
                WHERE state IN ('queued', 'running')
                """
            )
            rows = cur.fetchall()
            if not rows:
                return 0
            for row in rows:
                conn.execute(
                    """
                    UPDATE jobs
                    SET state = 'interrupted', ended_at = ?, error_code = 'INTERRUPTED_ON_RESTART',
                        error_message = 'Обробку перервано під час перезапуску сервера'
                    WHERE id = ?
                    """,
                    (now, row["id"]),
                )
                conn.execute(
                    """
                    UPDATE fragments
                    SET state = 'uploaded'
                    WHERE id = ? AND state = 'processing'
                    """,
                    (row["fragment_id"],),
                )
            return len(rows)
