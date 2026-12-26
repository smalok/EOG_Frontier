"""Patient management, consent governance, hard deletion, and privacy audit logs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import get_settings
from app.core.privacy import (
    enforce_consent_flags,
    get_storage_info,
    pseudonymize_identifier,
    validate_purpose,
)
from app.db.base import utc_now
from app.db.models import (
    AcquisitionSession,
    AuditLog,
    BiopotentialEpoch,
    ClinicalAlert,
    ConsentRecord,
    InferenceResult,
    Patient,
    SessionReport,
    VerificationAudit,
)
from app.db.session import get_db
from app.schemas.clinical import (
    AuditLogResponse,
    ConsentCreateRequest,
    ConsentResponse,
    PatientCreateRequest,
    PatientDeleteResponse,
    PatientResponse,
    PrivacyStatusResponse,
)
from app.services.audit_service import record_audit

router = APIRouter(tags=["patients-privacy"])


@router.get("/patients", response_model=list[PatientResponse])
async def list_patients(
    purpose: str = Query(default="primary_screening"),
    db: AsyncSession = Depends(get_db),
) -> list[PatientResponse]:
    """List non-deleted pseudonymized patients and record an access audit log."""
    validated_purpose = validate_purpose(purpose)
    stmt = (
        select(Patient)
        .options(selectinload(Patient.consents))
        .where(Patient.deleted_at.is_(None))
        .order_by(Patient.created_at.desc())
    )
    patients = list((await db.execute(stmt)).scalars().all())
    await record_audit(
        db,
        action="list_patients",
        resource_type="patient",
        purpose=validated_purpose,
        metadata_json={"count": len(patients)},
    )
    await db.commit()
    return [PatientResponse.model_validate(p) for p in patients]


@router.post("/patients", response_model=PatientResponse, status_code=status.HTTP_201_CREATED)
async def create_patient(
    payload: PatientCreateRequest,
    db: AsyncSession = Depends(get_db),
) -> PatientResponse:
    """Register a pseudonymized patient with initial primary-screening-only consent."""
    validated_purpose = validate_purpose(payload.purpose)
    enforce_consent_flags(
        secondary_use_prohibited=payload.secondary_use_prohibited,
        auxiliary_use_prohibited=payload.auxiliary_use_prohibited,
    )
    existing = await db.execute(
        select(Patient).where(Patient.external_code == payload.external_code)
    )
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Patient external_code '{payload.external_code}' already exists.",
        )

    patient = Patient(
        external_code=payload.external_code,
        display_name=payload.display_name,
        birth_year=payload.birth_year,
        consent_active=True,
    )
    db.add(patient)
    await db.flush()

    consent = ConsentRecord(
        patient_id=patient.id,
        scope="primary_screening_only",
        secondary_use_prohibited=True,
        auxiliary_use_prohibited=True,
        operator_id=payload.operator_id,
    )
    db.add(consent)
    await db.flush()

    await record_audit(
        db,
        action="create_patient",
        resource_type="patient",
        resource_id=patient.id,
        patient_id=patient.id,
        actor_id=payload.operator_id,
        purpose=validated_purpose,
        metadata_json={"external_code": patient.external_code},
    )
    await db.commit()

    refreshed = (
        await db.execute(
            select(Patient)
            .options(selectinload(Patient.consents))
            .where(Patient.id == patient.id)
        )
    ).scalar_one()
    return PatientResponse.model_validate(refreshed)


@router.get("/patients/{patient_id}", response_model=PatientResponse)
async def get_patient(
    patient_id: str,
    purpose: str = Query(default="primary_screening"),
    db: AsyncSession = Depends(get_db),
) -> PatientResponse:
    """Retrieve a single patient and active consents (logs contextual audit)."""
    validated_purpose = validate_purpose(purpose)
    patient = (
        await db.execute(
            select(Patient)
            .options(selectinload(Patient.consents))
            .where(Patient.id == patient_id, Patient.deleted_at.is_(None))
        )
    ).scalar_one_or_none()
    if patient is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found.")

    await record_audit(
        db,
        action="read_patient",
        resource_type="patient",
        resource_id=patient.id,
        patient_id=patient.id,
        purpose=validated_purpose,
    )
    await db.commit()
    return PatientResponse.model_validate(patient)


@router.post("/patients/{patient_id}/consent", response_model=ConsentResponse)
async def grant_or_update_consent(
    patient_id: str,
    payload: ConsentCreateRequest,
    db: AsyncSession = Depends(get_db),
) -> ConsentResponse:
    """Record consent while prohibiting secondary and auxiliary biometric use."""
    validated_purpose = validate_purpose(payload.purpose)
    enforce_consent_flags(
        secondary_use_prohibited=payload.secondary_use_prohibited,
        auxiliary_use_prohibited=payload.auxiliary_use_prohibited,
    )
    patient = (
        await db.execute(
            select(Patient).where(Patient.id == patient_id, Patient.deleted_at.is_(None))
        )
    ).scalar_one_or_none()
    if patient is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found.")

    consent = ConsentRecord(
        patient_id=patient.id,
        scope=payload.scope,
        secondary_use_prohibited=True,
        auxiliary_use_prohibited=True,
        operator_id=payload.operator_id,
    )
    patient.consent_active = True
    db.add(consent)
    await db.flush()

    await record_audit(
        db,
        action="grant_consent",
        resource_type="consent_record",
        resource_id=consent.id,
        patient_id=patient.id,
        actor_id=payload.operator_id,
        purpose=validated_purpose,
        metadata_json={
            "scope": consent.scope,
            "secondary_use_prohibited": True,
            "auxiliary_use_prohibited": True,
        },
    )
    await db.commit()
    await db.refresh(consent)
    return ConsentResponse.model_validate(consent)


@router.post("/patients/{patient_id}/opt-out", response_model=PatientResponse)
async def opt_out_patient(
    patient_id: str,
    purpose: str = Query(default="privacy_admin"),
    db: AsyncSession = Depends(get_db),
) -> PatientResponse:
    """Immediately revoke active biometric consent for a patient."""
    validated_purpose = validate_purpose(purpose)
    patient = (
        await db.execute(
            select(Patient)
            .options(selectinload(Patient.consents))
            .where(Patient.id == patient_id, Patient.deleted_at.is_(None))
        )
    ).scalar_one_or_none()
    if patient is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found.")

    now = utc_now()
    patient.consent_active = False
    for consent in patient.consents:
        if consent.revoked_at is None:
            consent.revoked_at = now

    await record_audit(
        db,
        action="opt_out_consent",
        resource_type="patient",
        resource_id=patient.id,
        patient_id=patient.id,
        purpose=validated_purpose,
        metadata_json={"revoked_at": now.isoformat()},
    )
    await db.commit()

    refreshed = (
        await db.execute(
            select(Patient)
            .options(selectinload(Patient.consents))
            .where(Patient.id == patient.id)
        )
    ).scalar_one()
    return PatientResponse.model_validate(refreshed)


@router.delete("/patients/{patient_id}", response_model=PatientDeleteResponse)
async def delete_patient_hard(
    patient_id: str,
    purpose: str = Query(default="privacy_admin"),
    db: AsyncSession = Depends(get_db),
) -> PatientDeleteResponse:
    """Permanently delete a patient and all associated biometric records."""
    validated_purpose = validate_purpose(purpose)
    settings = get_settings()

    patient = (
        await db.execute(select(Patient).where(Patient.id == patient_id))
    ).scalar_one_or_none()
    if patient is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found.")

    session_ids = list(
        (
            await db.execute(
                select(AcquisitionSession.id).where(AcquisitionSession.patient_id == patient_id)
            )
        ).scalars()
    )
    inference_ids: list[str] = []
    if session_ids:
        inference_ids = list(
            (
                await db.execute(
                    select(InferenceResult.id).where(InferenceResult.session_id.in_(session_ids))
                )
            ).scalars()
        )

    counts = {
        "session_reports": int(
            (
                await db.execute(
                    select(func.count(SessionReport.id)).where(SessionReport.patient_id == patient_id)
                )
            ).scalar_one()
        ),
        "clinical_alerts": int(
            (
                await db.execute(
                    select(func.count(ClinicalAlert.id)).where(ClinicalAlert.patient_id == patient_id)
                )
            ).scalar_one()
        ),
        "verification_audits": int(
            (
                await db.execute(
                    select(func.count(VerificationAudit.id)).where(
                        VerificationAudit.inference_result_id.in_(inference_ids)
                    )
                )
            ).scalar_one()
        )
        if inference_ids
        else 0,
        "inference_results": len(inference_ids),
        "biopotential_epochs": int(
            (
                await db.execute(
                    select(func.count(BiopotentialEpoch.id)).where(
                        BiopotentialEpoch.session_id.in_(session_ids)
                    )
                )
            ).scalar_one()
        )
        if session_ids
        else 0,
        "acquisition_sessions": len(session_ids),
        "consent_records": int(
            (
                await db.execute(
                    select(func.count(ConsentRecord.id)).where(ConsentRecord.patient_id == patient_id)
                )
            ).scalar_one()
        ),
    }

    # Explicit ordered deletes guarantee zero orphans across PostgreSQL and SQLite.
    await db.execute(delete(SessionReport).where(SessionReport.patient_id == patient_id))
    await db.execute(delete(ClinicalAlert).where(ClinicalAlert.patient_id == patient_id))
    if inference_ids:
        await db.execute(
            delete(VerificationAudit).where(VerificationAudit.inference_result_id.in_(inference_ids))
        )
        await db.execute(delete(InferenceResult).where(InferenceResult.id.in_(inference_ids)))
    if session_ids:
        await db.execute(
            delete(BiopotentialEpoch).where(BiopotentialEpoch.session_id.in_(session_ids))
        )
        await db.execute(
            delete(AcquisitionSession).where(AcquisitionSession.patient_id == patient_id)
        )
    await db.execute(delete(ConsentRecord).where(ConsentRecord.patient_id == patient_id))

    pseudonym = pseudonymize_identifier(patient_id, settings.privacy_pseudonym_salt)
    # Scrub prior audit_log links/identifiers for this deleted subject while preserving audit trail.
    prior_logs = list(
        (await db.execute(select(AuditLog).where(AuditLog.patient_id == patient_id))).scalars()
    )
    for log_row in prior_logs:
        log_row.patient_id = None
        if log_row.resource_id == patient_id:
            log_row.resource_id = pseudonym
        scrubbed_meta = dict(log_row.metadata_json or {})
        scrubbed_meta.pop("external_code", None)
        scrubbed_meta["subject_redacted"] = True
        log_row.metadata_json = scrubbed_meta

    await db.execute(delete(Patient).where(Patient.id == patient_id))

    # Anonymized deletion receipt only (patient_id=None, no PII in metadata).
    await record_audit(
        db,
        action="hard_delete_patient",
        resource_type="patient",
        resource_id=pseudonym,
        patient_id=None,
        purpose=validated_purpose,
        metadata_json={"pseudonym_receipt": pseudonym, "deleted_counts": counts},
    )
    await db.commit()

    return PatientDeleteResponse(
        deleted=True,
        patient_id=patient_id,
        pseudonym_receipt=pseudonym,
        deleted_counts=counts,
        message="All biometric epochs, inferences, audits, alerts, consents, and profile deleted.",
    )


@router.get("/privacy/status", response_model=PrivacyStatusResponse)
async def get_privacy_status() -> PrivacyStatusResponse:
    """Return active signal storage and contextual-integrity policy status."""
    info = get_storage_info()
    return PrivacyStatusResponse(
        algorithm=str(info["algorithm"]),
        key_bits=int(info["key_bits"]),
        envelope_version=str(info["envelope_version"]),
        key_source=str(info["key_source"]),
        kms_backed=bool(info["kms_backed"]),
        encrypted_at_rest=bool(info["encrypted_at_rest"]),
    )


@router.get("/privacy/audit-logs", response_model=list[AuditLogResponse])
async def list_audit_logs(
    patient_id: str | None = Query(default=None),
    action: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> list[AuditLogResponse]:
    """Return paginated contextual-integrity access & deletion audit logs."""
    stmt = select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit).offset(offset)
    if patient_id is not None:
        stmt = stmt.where(AuditLog.patient_id == patient_id)
    if action is not None:
        stmt = stmt.where(AuditLog.action == action)
    rows = list((await db.execute(stmt)).scalars().all())
    return [AuditLogResponse.model_validate(row) for row in rows]
