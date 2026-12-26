"""Health and runtime disclosure endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.config import get_settings
from app.core.privacy import get_storage_info
from app.db.session import db_manager
from app.schemas.clinical import HealthResponse
from app.services.ml_service import ml_service

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    """Return service status, active DB dialect, ML device, encryption, and safety notice."""
    settings = get_settings()
    ml_status = ml_service.status_snapshot()
    storage_info = get_storage_info()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        db_dialect=db_manager.active_dialect,
        db_using_fallback=db_manager.using_fallback,
        ml_device=str(ml_status["ml_device"]),
        default_sample_rate_sps=settings.default_sample_rate_sps,
        allow_bench_500sps=settings.allow_bench_500sps,
        encryption_algorithm=str(storage_info["algorithm"]),
        encryption_key_source=str(storage_info["key_source"]),
        kms_backed=bool(storage_info["kms_backed"]),
        encrypted_at_rest=bool(storage_info["encrypted_at_rest"]),
        is_untrained_scaffold=bool(ml_status["is_untrained_scaffold"]),
        has_non_clinical_baseline=bool(ml_status["has_non_clinical_baseline"]),
        branch_validation_statuses=dict(ml_status["branch_validation_statuses"]),
        branch_model_versions=dict(ml_status["branch_model_versions"]),
        prefilter_config=dict(ml_status["prefilter_config"]),
        safety_notice=settings.safety_notice,
    )
