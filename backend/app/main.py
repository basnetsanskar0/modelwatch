"""FastAPI application entrypoint for ModelWatch."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import alerts, ingestion, models, monitoring, simulator
from app.core.config import get_settings
from app.core.database import SessionLocal, init_db
from app.core.logging import configure_logging
from app.services.demo_service import bootstrap_demo_environment

logger = configure_logging()
settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Initializing ModelWatch database and demo environment...")
    init_db()
    if settings.app_env != "test":
        db = SessionLocal()
        try:
            res = bootstrap_demo_environment(db, force_reset=False)
            logger.info("Demo environment status: %s", res.get("status"))
        except Exception as exc:
            logger.exception("Demo bootstrap warning: %s", exc)
        finally:
            db.close()
    yield


app = FastAPI(
    title="ModelWatch API",
    description=(
        "Production-oriented Machine Learning Observability Platform for statistical drift detection, "
        "verified performance monitoring, data quality diagnostics, SHAP explainability, and incident alerting."
    ),
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled server exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "code": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected internal error occurred. Inspect server logs for details.",
        },
    )


@app.get("/health", tags=["system"])
def health_check():
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "tagline": "Models Change. Stay Ahead.",
    }


API_PREFIX = "/api/v1"
app.include_router(models.router, prefix=API_PREFIX)
app.include_router(ingestion.router, prefix=API_PREFIX)
app.include_router(monitoring.router, prefix=API_PREFIX)
app.include_router(alerts.router, prefix=API_PREFIX)
app.include_router(simulator.router, prefix=API_PREFIX)

# Optional single-container SPA static serving (used by Dockerfile.render)
_FRONTEND_DIST = os.environ.get("FRONTEND_DIST_DIR")
if _FRONTEND_DIST and Path(_FRONTEND_DIST).is_dir():
    _dist_path = Path(_FRONTEND_DIST)
    _assets_dir = _dist_path / "assets"
    if _assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        candidate = _dist_path / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_dist_path / "index.html"))
