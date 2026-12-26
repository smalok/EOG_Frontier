"""Clinical alert queue, clinician review, and grounded plain-language chatbot."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.privacy import validate_purpose
from app.db.base import utc_now
from app.db.models import (
    BiopotentialEpoch,
    ClinicalAlert,
    InferenceResult,
    Patient,
    VerificationAudit,
)
from app.db.session import get_db
from app.ml.verification_loop import VerificationDecision, _peak_saliency_range
from app.schemas.clinical import (
    AlertResponse,
    AlertReviewRequest,
    ChatbotExplainRequest,
    ChatbotExplainResponse,
)
from app.services.audit_service import record_audit
from app.services.ml_service import ml_service

router = APIRouter(tags=["alerts-chatbot"])


async def _build_alert_response(db: AsyncSession, alert: ClinicalAlert) -> AlertResponse:
    """Hydrate AlertResponse with persisted epoch SNR/drift and computed saliency window."""
    audit = (
        await db.execute(
            select(VerificationAudit).where(VerificationAudit.id == alert.verification_audit_id)
        )
    ).scalar_one_or_none()
    inf: InferenceResult | None = None
    epoch: BiopotentialEpoch | None = None
    if audit is not None:
        inf = (
            await db.execute(
                select(InferenceResult).where(InferenceResult.id == audit.inference_result_id)
            )
        ).scalar_one_or_none()
        target_epoch_id = audit.subsequent_epoch_id or (inf.epoch_id if inf is not None else None)
        if target_epoch_id is not None:
            epoch = (
                await db.execute(
                    select(BiopotentialEpoch).where(BiopotentialEpoch.id == target_epoch_id)
                )
            ).scalar_one_or_none()
        # Fall back to initial epoch if subsequent_epoch_id was set null on cleanup.
        if epoch is None and inf is not None:
            epoch = (
                await db.execute(
                    select(BiopotentialEpoch).where(BiopotentialEpoch.id == inf.epoch_id)
                )
            ).scalar_one_or_none()

    patient_code = (
        await db.execute(select(Patient.external_code).where(Patient.id == alert.patient_id))
    ).scalar_one_or_none()

    peak_range = (
        list(_peak_saliency_range([float(w) for w in inf.saliency_weights]))
        if inf is not None and inf.saliency_weights
        else [0, 0]
    )

    return AlertResponse(
        id=alert.id,
        patient_id=alert.patient_id,
        patient_external_code=patient_code,
        session_id=alert.session_id,
        verification_audit_id=alert.verification_audit_id,
        disease=alert.disease,
        severity=alert.severity,
        outcome=audit.outcome if audit is not None else "suppressed",
        probability_initial=alert.probability_initial,
        probability_confirmed=alert.probability_confirmed,
        snr_db=round(float(epoch.snr_db), 3) if epoch is not None else 0.0,
        baseline_drift_uv=round(float(epoch.baseline_drift_uv), 3) if epoch is not None else 0.0,
        saliency_focus_score=round(float(audit.saliency_focus_score), 6)
        if audit is not None
        else 0.0,
        saliency_peak_range=peak_range,
        reprep_recommended=bool(audit.reprep_recommended) if audit is not None else False,
        reasons=list(audit.reasons) if audit is not None else [],
        saliency_summary=alert.saliency_summary,
        chatbot_message=alert.chatbot_message,
        clinician_outcome=alert.clinician_outcome,
        reviewed_by=alert.reviewed_by,
        reviewed_at=alert.reviewed_at,
        created_at=alert.created_at,
    )


@router.get("/alerts", response_model=list[AlertResponse])
async def list_alerts(
    outcome: str | None = Query(default=None),
    disease: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
) -> list[AlertResponse]:
    """List Gate 1/2 clinical alerts enriched with real epoch SNR, drift, and saliency window."""
    stmt = select(ClinicalAlert).order_by(ClinicalAlert.created_at.desc()).limit(limit)
    if disease is not None:
        stmt = stmt.where(ClinicalAlert.disease == disease.upper())
    if outcome is not None:
        stmt = stmt.join(
            VerificationAudit, ClinicalAlert.verification_audit_id == VerificationAudit.id
        ).where(VerificationAudit.outcome == outcome.lower())
    rows = list((await db.execute(stmt)).scalars().all())
    return [await _build_alert_response(db, row) for row in rows]


@router.post("/alerts/{alert_id}/review", response_model=AlertResponse)
async def review_alert(
    alert_id: str,
    payload: AlertReviewRequest,
    db: AsyncSession = Depends(get_db),
) -> AlertResponse:
    """Record a clinician-verified outcome for a clinical alert."""
    validated_purpose = validate_purpose(payload.purpose)
    alert = (
        await db.execute(select(ClinicalAlert).where(ClinicalAlert.id == alert_id))
    ).scalar_one_or_none()
    if alert is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found.")

    alert.clinician_outcome = payload.clinician_outcome
    alert.reviewed_by = payload.reviewed_by
    alert.reviewed_at = utc_now()

    await record_audit(
        db,
        action="review_alert",
        resource_type="clinical_alert",
        resource_id=alert.id,
        patient_id=alert.patient_id,
        actor_id=payload.reviewed_by,
        purpose=validated_purpose,
        metadata_json={"clinician_outcome": payload.clinician_outcome},
    )
    await db.commit()
    await db.refresh(alert)
    return await _build_alert_response(db, alert)


@router.post("/chatbot/explain", response_model=ChatbotExplainResponse)
async def chatbot_explain(
    payload: ChatbotExplainRequest,
    db: AsyncSession = Depends(get_db),
) -> ChatbotExplainResponse:
    """Return plain-language, non-alarmist guidance grounded in a Gate 2 alert audit."""
    validate_purpose(payload.purpose)
    alert = (
        await db.execute(select(ClinicalAlert).where(ClinicalAlert.id == payload.alert_id))
    ).scalar_one_or_none()
    if alert is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found.")

    audit = (
        await db.execute(
            select(VerificationAudit).where(VerificationAudit.id == alert.verification_audit_id)
        )
    ).scalar_one_or_none()
    if audit is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Verification audit not found."
        )

    inf = (
        await db.execute(
            select(InferenceResult).where(InferenceResult.id == audit.inference_result_id)
        )
    ).scalar_one_or_none()
    peak_range = (
        _peak_saliency_range([float(w) for w in inf.saliency_weights])
        if inf is not None and inf.saliency_weights
        else (0, 0)
    )

    decision = VerificationDecision(
        disease=alert.disease,
        gate1_status="provisional_alert",
        outcome=audit.outcome,
        probability_initial=alert.probability_initial,
        probability_confirmed=alert.probability_confirmed,
        quality_audit_passed=audit.quality_audit_passed,
        temporal_consistency_passed=audit.temporal_consistency_passed,
        re_inference_passed=audit.re_inference_passed,
        saliency_focus_score=audit.saliency_focus_score,
        saliency_peak_range=peak_range,
        reprep_recommended=audit.reprep_recommended,
        reasons=list(audit.reasons),
    )
    guidance = ml_service.explain(decision, patient_context=payload.patient_question)

    headline = (
        f"Summary for {alert.disease} screening follow-up"
        if guidance.grounded_in_confirmed_alert
        else f"Status update for {alert.disease} screening check"
    )
    return ChatbotExplainResponse(
        alert_id=alert.id,
        disease=alert.disease,
        severity=alert.severity,
        headline=headline,
        plain_language_explanation=guidance.summary,
        next_steps=guidance.next_steps,
        reassurance_note=guidance.disclaimer,
        saliency_evidence=guidance.saliency_evidence,
        is_non_diagnostic=True,
    )
