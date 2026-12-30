"""Application configuration for ReMemory AI.

Keeps all user data and SQLite storage strictly outside the static `web/` directory
in accordance with TZ Section 14.2 and OWASP file upload guidelines.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration."""

    base_dir: Path
    web_dir: Path
    data_dir: Path
    db_path: Path
    samples_dir: Path
    host: str = "127.0.0.1"
    port: int = 8000
    max_file_bytes: int = 15 * 1024 * 1024  # 15 MB per file (TZ 14.2)
    max_request_bytes: int = 50 * 1024 * 1024  # 50 MB per request (TZ 14.2)
    max_megapixels: int = 24_000_000  # 24 MP (TZ 14.2)
    work_max_side: int = 1600  # Working copy long side <= 1600 px (TZ 9.1)
    allowed_hosts: tuple[str, ...] = (
        "127.0.0.1:8000",
        "localhost:8000",
        "127.0.0.1",
        "localhost",
        "testserver",
    )


def load_settings(data_dir_override: Path | None = None) -> Settings:
    """Load settings from environment variables or optional override (for tests)."""
    raw_data = os.environ.get("REMEMORY_DATA_DIR")
    data_dir = data_dir_override or (Path(raw_data) if raw_data else BASE_DIR / "data")
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        base_dir=BASE_DIR,
        web_dir=BASE_DIR / "web",
        data_dir=data_dir,
        db_path=data_dir / "rememory.sqlite3",
        samples_dir=BASE_DIR / "samples",
    )
