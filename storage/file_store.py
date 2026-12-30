"""Isolated local file storage for originals, working copies, masks, and exports.

Security properties (OWASP / TZ 14.2):
- Stored outside `web/` static assets.
- Filenames are generated UUID keys; client-supplied names are never used as paths.
- Path traversal is prevented by strict path resolution checks.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np


class FileStore:
    """Manages project-scoped files on disk safely."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.projects_dir = self.root_dir / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    def _project_dir(self, project_id: str) -> Path:
        safe_id = Path(project_id).name
        if safe_id != project_id or not safe_id:
            raise ValueError("Invalid project_id")
        target = (self.projects_dir / safe_id).resolve()
        if self.projects_dir not in target.parents:
            raise ValueError("Path traversal detected")
        return target

    def resolve_key(self, storage_key: str) -> Path:
        """Resolve a relative storage_key safely inside root_dir."""
        target = (self.root_dir / storage_key).resolve()
        if self.root_dir not in target.parents:
            raise ValueError("Invalid storage key")
        return target

    def save_raw_bytes(self, project_id: str, subdir: str, ext: str, data: bytes) -> str:
        """Persist raw immutable bytes (original upload or export)."""
        pdir = self._project_dir(project_id) / subdir
        pdir.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex}{ext}"
        dest = pdir / filename
        tmp = pdir / f".{filename}.tmp"
        tmp.write_bytes(data)
        tmp.replace(dest)
        return str(dest.relative_to(self.root_dir))

    def save_image_png(self, project_id: str, subdir: str, image_bgr_or_gray: np.ndarray) -> str:
        """Persist a lossless PNG derivative (working copy, mask, or export)."""
        pdir = self._project_dir(project_id) / subdir
        pdir.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex}.png"
        dest = pdir / filename
        ok, buf = cv2.imencode(".png", image_bgr_or_gray)
        if not ok:
            raise RuntimeError("Failed to encode PNG image")
        tmp = pdir / f".{filename}.tmp"
        tmp.write_bytes(buf.tobytes())
        tmp.replace(dest)
        return str(dest.relative_to(self.root_dir))

    def delete_project_files(self, project_id: str) -> None:
        """Remove all local files belonging to a project."""
        pdir = self._project_dir(project_id)
        if pdir.exists():
            shutil.rmtree(pdir)
