"""Application configuration backed by environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "ModelWatch"
    app_env: str = "development"
    app_version: str = "1.0.0"
    log_level: str = "INFO"

    secret_key: str = "mw-local-dev-secret-change-in-production"
    api_keys: str = "mw-dev-key-local,mw-demo-key"
    require_api_key: bool = True

    # PostgreSQL in Docker/prod, SQLite fallback for local quickstart
    database_url: str = "sqlite:///./storage/modelwatch.db"

    # Redis & Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_eager: bool = True

    # Storage & MLflow
    storage_dir: str = "./storage"
    mlflow_tracking_uri: str = "file:./storage/mlruns"
    max_upload_mb: int = 50

    # Security & Limits
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    rate_limit_per_minute: int = 1200
    event_retention_days: int = 90

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def storage_path(self) -> Path:
        p = Path(self.storage_dir).resolve()
        p.mkdir(parents=True, exist_ok=True)
        (p / "baselines").mkdir(parents=True, exist_ok=True)
        (p / "artifacts").mkdir(parents=True, exist_ok=True)
        (p / "mlruns").mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()
