"""Full-session clinical summary reports API + downloadable PDF export."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.privacy import validate_purpose
from app.db.base import utc_now
from app.db.models import BiopotentialEpoch, Patient, SessionReport
from app.db.session import get_db
from app.schemas.clinical import (
    EogFeaturesSchema,
    SessionReportBranchResult,
    SessionReportResponse,
    SessionReportReviewRequest,
)
from app.services.audit_service import record_audit
from app.services.pdf_report import generate_session_report_pdf

router = APIRouter(tags=["reports"])


def _decode_epoch_denoised(session_id: str, epoch: BiopotentialEpoch) -> tuple[list[float], list[float]]:
    _ = session_id
    try:
        parsed = json.loads(epoch.raw_payload_ref)
        if isinstance(parsed, dict):
            raw_h = parsed.get("h_eog_denoised")
            if not isinstance(raw_h, list):
                raw_h = parsed.get("h_eog_raw")
            raw_v = parsed.get("v_eog_denoised")
            if not isinstance(raw_v, list):
                raw_v = parsed.get("v_eog_raw")
            if isinstance(raw_h, list) and isinstance(raw_v, list):
                h_den = [float(x) for x in raw_h]
                v_den = [float(x) for x in raw_v]
                if h_den and len(h_den) == len(v_den):
                    return h_den, v_den
    except Exception:
        return [], []
    return [], []


async def report_to_response(db: AsyncSession, report: SessionReport) -> SessionReportResponse:
    patient = (
        await db.execute(select(Patient).where(Patient.id == report.patient_id))
    ).scalar_one_or_none()
    branches: dict[str, SessionReportBranchResult] = {}
    for code, raw in (report.branch_results_json or {}).items():
        if isinstance(raw, dict):
            branches[code] = SessionReportBranchResult.model_validate(raw)
    features = EogFeaturesSchema.model_validate(report.features_json or {})
    return SessionReportResponse(
        id=report.id,
        session_id=report.session_id,
        patient_id=report.patient_id,
        patient_external_code=patient.external_code if patient else None,
        patient_display_name=patient.display_name if patient else None,
        operating_mode=report.operating_mode,
        sample_rate_sps=report.sample_rate_sps,
        duration_seconds=report.duration_seconds,
        validity_status=report.validity_status,
        epoch_count=report.epoch_count,
        valid_epoch_count=report.valid_epoch_count,
        valid_epoch_pct=report.valid_epoch_pct,
        mean_snr_db=report.mean_snr_db,
        mean_baseline_drift_uv=report.mean_baseline_drift_uv,
        max_baseline_drift_uv=report.max_baseline_drift_uv,
        filter_config=dict(report.filter_config_json or {}),
        branch_results=branches,
        features=features,
        overall_outcome=report.overall_outcome,
        summary_text=report.summary_text,
        clinician_notes=report.clinician_notes,
        clinician_outcome=report.clinician_outcome,
        reviewed_by=report.reviewed_by,
        reviewed_at=report.reviewed_at,
        safety_notice=report.safety_notice,
        created_at=report.created_at,
        updated_at=report.updated_at,
    )


@router.get("/reports", response_model=list[SessionReportResponse])
async def list_reports(
    patient_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
) -> list[SessionReportResponse]:
    """List saved full-session clinical summary reports (1 clean row per analyzed session)."""
    stmt = select(SessionReport).order_by(SessionReport.updated_at.desc()).limit(limit)
    if patient_id is not None:
        stmt = stmt.where(SessionReport.patient_id == patient_id)
    rows = list((await db.execute(stmt)).scalars().all())
    return [await report_to_response(db, row) for row in rows]


@router.get("/reports/{report_id}", response_model=SessionReportResponse)
async def get_report(
    report_id: str,
    db: AsyncSession = Depends(get_db),
) -> SessionReportResponse:
    """Return a single saved full-session clinical summary report."""
    report = (
        await db.execute(select(SessionReport).where(SessionReport.id == report_id))
    ).scalar_one_or_none()
    if report is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
    return await report_to_response(db, report)


@router.post("/reports/{report_id}/review", response_model=SessionReportResponse)
async def review_report(
    report_id: str,
    payload: SessionReportReviewRequest,
    db: AsyncSession = Depends(get_db),
) -> SessionReportResponse:
    """Record clinician outcome and optional notes on a full-session report."""
    validated_purpose = validate_purpose(payload.purpose)
    report = (
        await db.execute(select(SessionReport).where(SessionReport.id == report_id))
    ).scalar_one_or_none()
    if report is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")

    report.clinician_outcome = payload.clinician_outcome
    report.reviewed_by = payload.reviewed_by
    report.clinician_notes = payload.clinician_notes
    report.reviewed_at = utc_now()
    report.updated_at = utc_now()

    await record_audit(
        db,
        action="review_session_report",
        resource_type="session_report",
        resource_id=report.id,
        patient_id=report.patient_id,
        actor_id=payload.reviewed_by,
        purpose=validated_purpose,
        metadata_json={"clinician_outcome": payload.clinician_outcome},
    )
    await db.commit()
    await db.refresh(report)
    return await report_to_response(db, report)


@router.delete("/reports/{report_id}")
async def delete_report(
    report_id: str,
    purpose: str = Query(default="privacy_admin"),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Delete a saved full-session report without removing underlying patient/session data."""
    validated_purpose = validate_purpose(purpose)
    report = (
        await db.execute(select(SessionReport).where(SessionReport.id == report_id))
    ).scalar_one_or_none()
    if report is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")

    session_id = report.session_id
    patient_id = report.patient_id
    await db.delete(report)
    await record_audit(
        db,
        action="delete_session_report",
        resource_type="session_report",
        resource_id=report_id,
        patient_id=patient_id,
        purpose=validated_purpose,
        metadata_json={"session_id": session_id},
    )
    await db.commit()
    return {"deleted": True, "report_id": report_id, "session_id": session_id}


@router.get("/reports/{report_id}/pdf")
async def download_report_pdf(
    report_id: str,
    purpose: str = Query(default="clinical_review"),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Generate and return a clean, printable A4 PDF summary for a saved session report."""
    validated_purpose = validate_purpose(purpose)
    report = (
        await db.execute(select(SessionReport).where(SessionReport.id == report_id))
    ).scalar_one_or_none()
    if report is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")

    patient = (
        await db.execute(select(Patient).where(Patient.id == report.patient_id))
    ).scalar_one_or_none()
    epochs = list(
        (
            await db.execute(
                select(BiopotentialEpoch)
                .where(BiopotentialEpoch.session_id == report.session_id)
                .order_by(BiopotentialEpoch.epoch_index.asc())
            )
        )
        .scalars()
        .all()
    )
    h_den_full: list[float] = []
    v_den_full: list[float] = []
    for ep in epochs:
        hd, vd = _decode_epoch_denoised(report.session_id, ep)
        if hd:
            h_den_full.extend(hd)
            v_den_full.extend(vd)

    resp_model = await report_to_response(db, report)
    pdf_bytes = await asyncio.to_thread(
        generate_session_report_pdf,
        report=resp_model.model_dump(mode="json"),
        patient_code=patient.external_code if patient else report.patient_id[:8],
        patient_name=patient.display_name if patient else "Unknown Subject",
        h_eog_denoised=h_den_full,
        v_eog_denoised=v_den_full,
    )

    await record_audit(
        db,
        action="export_session_report_pdf",
        resource_type="session_report",
        resource_id=report.id,
        patient_id=report.patient_id,
        purpose=validated_purpose,
        metadata_json={"session_id": report.session_id, "bytes": len(pdf_bytes)},
    )
    await db.commit()

    safe_sid = report.session_id.replace(" ", "_")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="eog_report_{safe_sid}.pdf"'},
    )
