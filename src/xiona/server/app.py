"""XIONA FastAPI application factory: REST + SSE API, local artifacts, and built React SPA."""
from __future__ import annotations

import logging
import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from xiona import __version__
from xiona.core.config import XionaSettings
from xiona.core.orchestrator import NoModelAvailableError, XionaCore
from xiona.security import Authenticator, PathViolationError, require_auth
from .deps import CancellationRegistry
from .routes import chat, learning, memory, models, multimodal, system

logger = logging.getLogger("xiona.server")


def create_app(settings: XionaSettings | None = None, auto_load_model: bool | None = None) -> FastAPI:
    settings = settings or XionaSettings.from_env()
    if auto_load_model is None:
        auto_load_model = os.environ.get("XIONA_AUTOLOAD_MODEL", "true").lower() in ("1", "true", "yes")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(
            level=os.environ.get("XIONA_LOG_LEVEL", "INFO").upper(),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        core = XionaCore(settings)
        app.state.core = core
        app.state.authenticator = Authenticator(settings.api_token)
        app.state.cancellations = CancellationRegistry()
        await core.start(auto_load_model=auto_load_model)
        logger.info(
            "XIONA started | profile=%s | active_model=%s | data_dir=%s",
            core.hardware.active_profile.spec.name.value,
            core.models.active_model_id,
            settings.data_dir,
        )
        try:
            yield
        finally:
            await core.stop()

    app = FastAPI(
        title="XIONA AI — Independent Adaptive Multimodal Ecosystem",
        version=__version__,
        description=(
            "Offline-first, hardware-adaptive, multilingual AI with persistent encrypted memory, "
            "verifiable continuous learning, and XIONA-native from-scratch model training. "
            "Docs are local; if XIONA_API_TOKEN is set, pass Authorization: Bearer <token>."
        ),
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )

    # Vite dev server proxy + same-origin preview support. No wildcard credentials.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_origin_regex=r"https://.*\.e2b\.app",
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "geolocation=(), camera=(), payment=()"
        # Intentionally no X-Frame-Options / frame-ancestors restriction so workspace previews work.
        return response

    # ------------------------------------------------------------------ Honest error mapping
    @app.exception_handler(NoModelAvailableError)
    async def no_model_handler(_req: Request, exc: NoModelAvailableError):
        return JSONResponse(status_code=503, content={"detail": str(exc), "code": "no_model_available"})

    @app.exception_handler(MemoryError)
    async def memory_error_handler(_req: Request, exc: MemoryError):
        return JSONResponse(status_code=507, content={"detail": str(exc), "code": "insufficient_memory_budget"})

    @app.exception_handler(PathViolationError)
    async def path_violation_handler(_req: Request, exc: PathViolationError):
        return JSONResponse(status_code=403, content={"detail": str(exc), "code": "path_violation"})

    @app.exception_handler(PermissionError)
    async def permission_handler(_req: Request, exc: PermissionError):
        return JSONResponse(status_code=403, content={"detail": str(exc), "code": "permission_denied"})

    @app.exception_handler(KeyError)
    async def not_found_handler(_req: Request, exc: KeyError):
        msg = exc.args[0] if exc.args else "Resource not found"
        return JSONResponse(status_code=404, content={"detail": str(msg), "code": "not_found"})

    @app.exception_handler(ValueError)
    async def value_error_handler(_req: Request, exc: ValueError):
        return JSONResponse(status_code=422, content={"detail": str(exc), "code": "invalid_request"})

    @app.exception_handler(RuntimeError)
    async def runtime_error_handler(_req: Request, exc: RuntimeError):
        return JSONResponse(status_code=503, content={"detail": str(exc), "code": "capability_unavailable"})

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_req: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": exc.errors(), "code": "validation_error"})

    # ------------------------------------------------------------------ API routes
    api_deps = [Depends(require_auth)]
    for r in (system.router, chat.router, memory.router, models.router, learning.router, multimodal.router):
        app.include_router(r, prefix="/api/v1", dependencies=api_deps)

    # Local generated artifacts (images, synthesized WAVs)
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/artifacts",
        StaticFiles(directory=str(settings.artifacts_dir)),
        name="artifacts",
    )

    # ------------------------------------------------------------------ Built React SPA
    web_dist = settings.project_root / "apps" / "web" / "dist"
    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("text/css", ".css")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> Any:
        if full_path.startswith("api/"):
            return JSONResponse(status_code=404, content={"detail": "Unknown API route"})
        if web_dist.is_dir():
            candidate = (web_dist / full_path).resolve()
            if full_path and candidate.is_file() and web_dist.resolve() in candidate.parents:
                headers = (
                    {"Cache-Control": "public, max-age=31536000, immutable"}
                    if full_path.startswith("assets/")
                    else {"Cache-Control": "no-cache"}
                )
                return FileResponse(candidate, headers=headers)
            index = web_dist / "index.html"
            if index.is_file():
                return FileResponse(index, headers={"Cache-Control": "no-cache"})
        return JSONResponse(
            status_code=200,
            content={
                "name": "XIONA AI",
                "version": __version__,
                "detail": "Backend running. Build the frontend (cd apps/web && npm run build) "
                "for the web UI, or explore /api/docs.",
                "api": "/api/v1/system/status",
            },
        )

    return app
