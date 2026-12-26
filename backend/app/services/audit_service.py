"""Audit log recording service for contextual-integrity governance."""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.privacy import validate_purpose
from app.db.models import AuditLog


async def record_audit(
    db: AsyncSession,
    *,
    action: str,
    resource_type: str,
    purpose: str = "primary_screening",
    resource_id: str | None = None,
    patient_id: str | None = None,
    actor_id: str = "system",
    actor_role: str = "clinician",
    metadata_json: dict[str, Any] | None = None,
) -> AuditLog:
    """Validate purpose and persist an immutable audit log entry."""
    validated_purpose = validate_purpose(purpose)
    entry = AuditLog(
        actor_id=actor_id,
        actor_role=actor_role,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        patient_id=patient_id,
        purpose=validated_purpose,
        metadata_json=metadata_json or {},
    )
    db.add(entry)
    await db.flush()
    return entry
