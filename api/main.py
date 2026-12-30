"""FastAPI application factory and uvicorn entry point.

Run locally (TZ Section 11.2):
    python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.config import Settings, load_settings
from api.routes import build_router
from api.security import LocalOriginGuardMiddleware
from api.worker import JobWorker
from storage.database import Database
from storage.file_store import FileStore
from storage.repository import Repository


# The browser asks before reusing a file, so a refresh never mixes old and new scripts
NO_CACHE = {"Cache-Control": "no-cache"}


class StudioFiles(StaticFiles):
    """Static files that the browser revalidates by ETag."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.update(NO_CACHE)
        return response


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    db = Database(cfg.db_path)
    repo = Repository(db)
    file_store = FileStore(cfg.data_dir)
    worker = JobWorker(repo, file_store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        db.recover_interrupted_jobs()
        worker.start()
        try:
            yield
        finally:
            worker.stop()

    app = FastAPI(
        title="ReMemory AI",
        version="0.1.0",
        description="Evidence-based digital reconstruction and loss audit of cultural heritage",
        lifespan=lifespan,
    )
    app.add_middleware(LocalOriginGuardMiddleware, settings=cfg)

    # Expose internals on app.state for integration tests
    app.state.settings = cfg
    app.state.db = db
    app.state.repo = repo
    app.state.file_store = file_store
    app.state.worker = worker

    app.include_router(build_router(cfg, repo, file_store, worker))

    # Serve static studio UI from `web/` (strictly isolated from `data/`)
    if cfg.web_dir.exists():
        app.mount("/static", StudioFiles(directory=str(cfg.web_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(cfg.web_dir / "index.html", headers=NO_CACHE)

    return app


app = create_app()
