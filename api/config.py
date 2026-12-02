"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_origins(raw: str) -> tuple[str, ...]:
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return tuple(origins) if origins else ("*",)


@dataclass(frozen=True)
class Settings:
    """Application settings with PostgreSQL as the default production target."""

    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5432/pos_recommender",
    )
    redis_url: str | None = os.getenv("REDIS_URL") or None
    artifact_dir: Path = Path(os.getenv("ARTIFACT_DIR", str(PROJECT_ROOT / "artifacts")))
    admin_secret: str = os.getenv("ADMIN_SECRET", "change-this-admin-secret")
    allowed_origins: tuple[str, ...] = _parse_origins(os.getenv("ALLOWED_ORIGINS", "*"))
    cache_ttl_seconds: int = int(os.getenv("CACHE_TTL_SECONDS", "60"))
    default_rate_limit_per_min: int = int(os.getenv("DEFAULT_RATE_LIMIT_PER_MIN", "120"))
    auto_retrain_interval_minutes: int = int(os.getenv("AUTO_RETRAIN_INTERVAL_MINUTES", "0"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


def get_settings() -> Settings:
    """Read fresh settings from the current environment."""
    return Settings(
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg://postgres:postgres@localhost:5432/pos_recommender",
        ),
        redis_url=os.getenv("REDIS_URL") or None,
        artifact_dir=Path(os.getenv("ARTIFACT_DIR", str(PROJECT_ROOT / "artifacts"))),
        admin_secret=os.getenv("ADMIN_SECRET", "change-this-admin-secret"),
        allowed_origins=_parse_origins(os.getenv("ALLOWED_ORIGINS", "*")),
        cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "60")),
        default_rate_limit_per_min=int(os.getenv("DEFAULT_RATE_LIMIT_PER_MIN", "120")),
        auto_retrain_interval_minutes=int(os.getenv("AUTO_RETRAIN_INTERVAL_MINUTES", "0")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )
