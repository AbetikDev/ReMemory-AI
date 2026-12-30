"""Sequential background worker for CV matching jobs (TZ Section 11.1 & 11.3)."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass

import cv2

from storage.file_store import FileStore
from storage.repository import Repository
from vision.matcher import match_fragment_to_reference

logger = logging.getLogger("rememory.worker")


@dataclass(frozen=True)
class JobTask:
    job_id: str
    fragment_id: str
    project_id: str
    method: str


class JobWorker:
    """Runs CV analysis sequentially on a dedicated worker thread so API reads stay fast."""

    def __init__(self, repo: Repository, file_store: FileStore) -> None:
        self.repo = repo
        self.file_store = file_store
        self._queue: queue.Queue[JobTask | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="rememory-cv-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._queue.put(None)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def enqueue(self, task: JobTask) -> None:
        self._queue.put(task)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                task = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if task is None:
                break
            try:
                self._execute(task)
            except Exception as exc:
                logger.exception("CV job %s failed", task.job_id)
                self.repo.fail_job(
                    task.job_id,
                    task.fragment_id,
                    "CV_PROCESSING_ERROR",
                    f"Помилка обробки зображення: {exc}",
                )
            finally:
                self._queue.task_done()

    def _execute(self, task: JobTask) -> None:
        self.repo.mark_job_running(task.job_id)
        project = self.repo.get_project_row(task.project_id)
        frag = self.repo.get_fragment(task.fragment_id)
        if not project["reference_id"]:
            self.repo.fail_job(
                task.job_id, task.fragment_id, "NO_REFERENCE", "У проєкті відсутній еталон"
            )
            return

        ref_asset = self.repo.get_asset(project["reference_id"])
        frag_asset = self.repo.get_asset(frag["asset_id"])
        mask_asset = self.repo.get_asset(frag["mask_id"])

        plane_poly = None
        plane_id = frag["plane_id"]
        plane_rev = None
        if plane_id:
            plane = self.repo.get_plane(plane_id)
            plane_poly = plane["polygon_xy"]
            plane_rev = plane["revision"]
        elif project["domain"] == "building":
            planes = self.repo.list_planes(task.project_id)
            if not planes:
                self.repo.fail_job(
                    task.job_id,
                    task.fragment_id,
                    "NO_PLANE",
                    "Для режиму «Будівлі» потрібно спершу визначити хоча б одну площину фасаду",
                )
                return
            plane = planes[0]
            plane_id = plane["id"]
            plane_poly = plane["polygon_xy"]
            plane_rev = plane["revision"]

        ref_work_path = self.file_store.resolve_key(
            ref_asset["work_storage_key"] or ref_asset["storage_key"]
        )
        frag_work_path = self.file_store.resolve_key(
            frag_asset["work_storage_key"] or frag_asset["storage_key"]
        )
        mask_path = self.file_store.resolve_key(mask_asset["storage_key"])

        ref_work_bgr = cv2.imread(str(ref_work_path), cv2.IMREAD_COLOR)
        frag_work_bgr = cv2.imread(str(frag_work_path), cv2.IMREAD_COLOR)
        frag_mask_full = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if ref_work_bgr is None or frag_work_bgr is None or frag_mask_full is None:
            self.repo.fail_job(
                task.job_id,
                task.fragment_id,
                "ASSET_READ_ERROR",
                "Не вдалося прочитати робочі зображення або маску з локального сховища",
            )
            return

        result = match_fragment_to_reference(
            frag_work_bgr=frag_work_bgr,
            frag_mask_full=frag_mask_full,
            frag_scale_x=float(frag_asset["scale_x"]),
            frag_scale_y=float(frag_asset["scale_y"]),
            ref_work_bgr=ref_work_bgr,
            ref_full_width=int(ref_asset["width"]),
            ref_full_height=int(ref_asset["height"]),
            ref_scale_x=float(ref_asset["scale_x"]),
            ref_scale_y=float(ref_asset["scale_y"]),
            method=task.method,
            plane_polygon_full=plane_poly,
        )

        self.repo.complete_job_with_match(
            job_id=task.job_id,
            fragment_id=task.fragment_id,
            plane_id=plane_id,
            plane_revision=plane_rev,
            status=result.status,
            reason=result.reason,
            H=result.H,
            mask_id=frag["mask_id"],
            pairs=result.pairs,
            inliers=result.inliers,
            median_error_px=result.median_error_px,
            method=result.method,
            config_id=result.config_id,
            elapsed_ms=result.elapsed_ms,
            evidence=result.evidence,
        )
