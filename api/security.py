"""OWASP-aligned file upload validation and local Host/Origin guards (TZ Section 14.2)."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from fastapi import HTTPException, Request, status
from PIL import Image, ImageOps
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

from api.config import Settings

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class ValidatedUpload:
    """Result of strict file validation."""

    raw_bytes: bytes
    ext: str
    mime_type: str
    sha256: str
    width: int
    height: int
    original_name: str


def validate_image_upload(
    filename: str | None,
    raw_bytes: bytes,
    settings: Settings,
) -> ValidatedUpload:
    """Validate uploaded static JPEG/PNG according to TZ 14.2 & OWASP guidelines."""
    safe_name = Path(filename or "upload.png").name
    ext = Path(safe_name).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Непідтримуваний формат файлу '{ext}'. Дозволено лише статичні JPEG та PNG.",
        )

    if len(raw_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Файл порожній або пошкоджений.",
        )

    if len(raw_bytes) > settings.max_file_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Розмір файлу перевищує ліміт {settings.max_file_bytes // (1024 * 1024)} МБ.",
        )

    # Signature check (magic bytes)
    if ext in (".jpg", ".jpeg"):
        if not raw_bytes.startswith(JPEG_MAGIC):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Сигнатура файлу не відповідає формату JPEG.",
            )
        mime_type = "image/jpeg"
        norm_ext = ".jpg"
    else:
        if not raw_bytes.startswith(PNG_MAGIC):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Сигнатура файлу не відповідає формату PNG.",
            )
        if b"acTL" in raw_bytes[:1024]:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Анімовані PNG (APNG) не підтримуються. Завантажте статичне зображення.",
            )
        mime_type = "image/png"
        norm_ext = ".png"

    # Actual decoding & pixel-count bomb protection (<= 24 MP)
    try:
        Image.MAX_IMAGE_PIXELS = settings.max_megapixels * 2
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img2:
            img2 = ImageOps.exif_transpose(img2)
            width, height = img2.size
            img2.load()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Не вдалося декодувати зображення: файл пошкоджений або некоректний.",
        ) from exc

    if width * height > settings.max_megapixels:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Роздільність {width}x{height} перевищує ліміт 24 мегапікселів.",
        )

    digest = hashlib.sha256(raw_bytes).hexdigest()
    return ValidatedUpload(
        raw_bytes=raw_bytes,
        ext=norm_ext,
        mime_type=mime_type,
        sha256=digest,
        width=width,
        height=height,
        original_name=safe_name[:180],
    )


class LocalOriginGuardMiddleware(BaseHTTPMiddleware):
    """Restrict mutating requests to localhost Host/Origin and enforce 50 MB request cap."""

    def __init__(self, app, settings: Settings) -> None:
        super().__init__(app)
        self.settings = settings

    async def dispatch(self, request: Request, call_next) -> Response:
        # Enforce 50 MB total request size limit (TZ 14.2)
        content_len = request.headers.get("content-length")
        if content_len and content_len.isdigit():
            if int(content_len) > self.settings.max_request_bytes:
                return JSONResponse(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    content={"detail": "Загальний розмір запиту перевищує ліміт 50 МБ."},
                )

        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            host = (request.headers.get("host") or "").lower()
            host_only = host.split(":")[0]
            if host and host_only not in ("127.0.0.1", "localhost", "testserver"):
                return JSONResponse(
                    status_code=status.HTTP_403_FORBIDDEN,
                    content={"detail": "Заборонений заголовок Host."},
                )

            origin = request.headers.get("origin")
            if origin:
                parsed = urlparse(origin)
                if (parsed.hostname or "").lower() not in ("127.0.0.1", "localhost", "testserver"):
                    return JSONResponse(
                        status_code=status.HTTP_403_FORBIDDEN,
                        content={"detail": "Заборонений Origin для локального сервера."},
                    )

        return await call_next(request)
