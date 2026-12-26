"""Aggregated v1 API router."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import (
    acquisition,
    alerts,
    health,
    inference,
    patients,
    reports,
    sessions,
    telemetry,
)

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(acquisition.router)
api_router.include_router(patients.router)
api_router.include_router(sessions.router)
api_router.include_router(inference.router)
api_router.include_router(alerts.router)
api_router.include_router(reports.router)
api_router.include_router(telemetry.router)
