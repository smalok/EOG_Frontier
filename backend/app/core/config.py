"""Application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for EOG Frontier backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "EOG Frontier Rural Telehealth API"
    app_version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"

    # Primary local SQLite storage (override with postgresql+asyncpg://... for server deployment).
    database_url: str = "sqlite+aiosqlite:///./data/eog_frontier.db"
    sqlite_wal_mode: bool = True
    allow_sqlite_fallback: bool = True
    sqlite_fallback_url: str = "sqlite+aiosqlite:///./data/eog_frontier.db"

    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    model_device: str = "auto"
    # Optional path to local ignored artifact directory containing manifest.json + *.pt weights.
    model_weights_dir: str | None = None

    # Production sampling rate is strictly locked to 250 SPS (CONFIG1 = 0x96).
    default_sample_rate_sps: int = 250
    allow_bench_500sps: bool = False

    # Causal runtime EOG pre-filter matching offline training (0.5-40 Hz + 50/60 Hz notch).
    eog_prefilter_enabled: bool = True
    eog_notch_hz: int = 50

    # LAN UDP auto-discovery responder port for Mode 2 / Unified ESP32-S3 firmware.
    discovery_port: int = 4210
    ws_server_port: int = 8000

    @field_validator("default_sample_rate_sps")
    @classmethod
    def validate_default_sps(cls, value: int) -> int:
        if value != 250:
            raise ValueError(f"default_sample_rate_sps must remain 250, got {value}")
        return value

    @field_validator("eog_notch_hz")
    @classmethod
    def validate_notch_hz(cls, value: int) -> int:
        if value not in (50, 60):
            raise ValueError(f"eog_notch_hz must be 50 or 60, got {value}")
        return value

    privacy_pseudonym_salt: str = "dev-only-change-in-production"
    safety_notice: str = (
        "Evaluation kit prototype (ADS1299EEGFE-PDK + MMB0) — "
        "not IEC 60601-1 certified for direct clinical diagnosis. "
        "See docs/IEC_60601_SAFETY_BOUNDARIES.md."
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Return parsed list of allowed CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def allowed_sample_rates(self) -> frozenset[int]:
        """Return permitted EOG acquisition sample rates."""
        return frozenset({250, 500}) if self.allow_bench_500sps else frozenset({250})


def enforce_sample_rate(sample_rate_sps: int, settings: Settings | None = None) -> int:
    """Enforce strict 250 SPS production lock (500 SPS allowed only in bench mode)."""
    cfg = settings or get_settings()
    if sample_rate_sps not in cfg.allowed_sample_rates:
        allowed = sorted(cfg.allowed_sample_rates)
        raise ValueError(
            f"Unsupported EOG sample_rate_sps={sample_rate_sps}. "
            f"Production screening is locked to {allowed} SPS (CONFIG1=0x96)."
        )
    return sample_rate_sps


@lru_cache
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
