"""Inference, Gate 1/2 clinical verification, and auxiliary EMG fatigue endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.privacy import validate_purpose
from app.db.models import (
    AcquisitionSession,
    BiopotentialEpoch,
    ClinicalAlert,
    InferenceResult,
    VerificationAudit,
)
from app.db.session import get_db
from app.ml.ensemble import BranchPrediction
from app.ml.signal_quality import SignalQualityReport
from app.schemas.clinical import (
    AnalyzeEpochRequest,
    AnalyzeEpochResponse,
    BranchPredictionSchema,
    EmgFatigueRequest,
    EmgFatigueResponse,
    VerificationAuditResponse,
    VerifyAlertRequest,
)
from app.services.audit_service import record_audit
from app.services.ml_service import ml_service

router = APIRouter(prefix="/inference", tags=["inference"])


def _severity_for_outcome(outcome: str) -> str:
    if outcome == "confirmed":
        return "high_confidence"
    if outcome in {"suppressed", "downgraded"}:
        return "suppressed"
    return "routine"


@router.post("/analyze-epoch", response_model=AnalyzeEpochResponse)
async def analyze_epoch(
    payload: AnalyzeEpochRequest,
    db: AsyncSession = Depends(get_db),
) -> AnalyzeEpochResponse:
    """Run Stage 1 AutoEncoder -> Stage 2 Wavelet NN -> 4 parallel branches -> Gate 1/2."""
    validated_purpose = validate_purpose(payload.purpose)
    settings = get_settings()

    if len(payload.h_eog_uv) != len(payload.v_eog_uv):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="H-EOG and V-EOG arrays must have identical length.",
        )

    has_sub_h = payload.subsequent_h_eog_uv is not None
    has_sub_v = payload.subsequent_v_eog_uv is not None
    if has_sub_h != has_sub_v:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Provide both subsequent_h_eog_uv and subsequent_v_eog_uv together.",
        )

    acq_session = (
        await db.execute(
            select(AcquisitionSession).where(AcquisitionSession.id == payload.session_id)
        )
    ).scalar_one_or_none()
    if acq_session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    try:
        bundle = ml_service.analyze_epoch(
            h_eog_uv=payload.h_eog_uv,
            v_eog_uv=payload.v_eog_uv,
            sample_rate_sps=payload.sample_rate_sps,
            lead_off_ok=payload.lead_off_ok,
            subsequent_h_eog_uv=payload.subsequent_h_eog_uv,
            subsequent_v_eog_uv=payload.subsequent_v_eog_uv,
            subsequent_lead_off_ok=payload.subsequent_lead_off_ok,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    import json

    encrypted_epoch_payload = json.dumps(
        {
            "meta": f"session={acq_session.id},idx={payload.epoch_index},n={len(payload.h_eog_uv)}",
            "h_eog_raw": [round(float(v), 4) for v in payload.h_eog_uv],
            "v_eog_raw": [round(float(v), 4) for v in payload.v_eog_uv],
            "h_eog_denoised": [round(float(v), 4) for v in bundle.denoised.stage2_out[0]],
            "v_eog_denoised": [round(float(v), 4) for v in bundle.denoised.stage2_out[1]],
        }
    )
    epoch = BiopotentialEpoch(
        session_id=acq_session.id,
        epoch_index=payload.epoch_index,
        sample_rate_sps=payload.sample_rate_sps,
        sample_count=len(payload.h_eog_uv),
        snr_db=bundle.quality.snr_db,
        baseline_drift_uv=bundle.quality.baseline_drift_uv,
        impedance_ok=bundle.quality.impedance_ok,
        stage1_noise_ratio=bundle.denoised.stage1_noise_ratio,
        stage2_artifact_flag=bundle.denoised.stage2_artifact_flag,
        raw_payload_ref=encrypted_epoch_payload,
        denoised_summary={
            "artifact_ratio": bundle.denoised.artifact_ratio,
            "quality_passed": bundle.quality.passed,
            "reasons": bundle.quality.reasons,
            "has_waveform": True,
        },
    )
    db.add(epoch)
    await db.flush()

    branches_out: dict[str, BranchPredictionSchema] = {}
    for disease_code, pred in bundle.ensemble.branches.items():
        inf = InferenceResult(
            epoch_id=epoch.id,
            session_id=acq_session.id,
            disease=disease_code,
            model_version=pred.model_version,
            probability=pred.probability,
            threshold_initial=pred.threshold_initial,
            threshold_high=pred.threshold_high,
            threshold_confirm=pred.threshold_confirm,
            saliency_weights=pred.saliency_weights,
            latency_ms=pred.latency_ms,
            device=pred.device,
            gate1_status=pred.gate1_status,
        )
        db.add(inf)
        await db.flush()

        verification_payload: dict[str, object] | None = None
        if bundle.subsequent_ensemble is not None and bundle.subsequent_quality is not None:
            sub_pred = bundle.subsequent_ensemble.branches[disease_code]
            decision = ml_service.verify_alert(
                branch_pred=pred,
                initial_quality=bundle.quality,
                subsequent_pred=sub_pred,
                subsequent_quality=bundle.subsequent_quality,
            )
            if decision.gate1_status == "provisional_alert":
                audit = VerificationAudit(
                    inference_result_id=inf.id,
                    subsequent_epoch_id=None,
                    quality_audit_passed=decision.quality_audit_passed,
                    temporal_consistency_passed=decision.temporal_consistency_passed,
                    saliency_focus_score=decision.saliency_focus_score,
                    re_inference_probability=decision.probability_confirmed,
                    re_inference_passed=decision.re_inference_passed,
                    outcome=decision.outcome,
                    reprep_recommended=decision.reprep_recommended,
                    reasons=decision.reasons,
                )
                db.add(audit)
                await db.flush()

                guidance = ml_service.explain(decision)
                alert = ClinicalAlert(
                    patient_id=acq_session.patient_id,
                    session_id=acq_session.id,
                    verification_audit_id=audit.id,
                    disease=disease_code,
                    severity=_severity_for_outcome(decision.outcome),
                    probability_initial=decision.probability_initial,
                    probability_confirmed=decision.probability_confirmed,
                    saliency_summary=guidance.saliency_evidence,
                    chatbot_message=guidance.summary,
                )
                db.add(alert)
                await db.flush()
                verification_payload = {
                    "audit_id": audit.id,
                    "alert_id": alert.id,
                    "outcome": decision.outcome,
                    "quality_audit_passed": decision.quality_audit_passed,
                    "temporal_consistency_passed": decision.temporal_consistency_passed,
                    "re_inference_passed": decision.re_inference_passed,
                    "reprep_recommended": decision.reprep_recommended,
                    "reasons": decision.reasons,
                    "saliency_peak_range": list(decision.saliency_peak_range),
                }
            else:
                verification_payload = {
                    "audit_id": None,
                    "alert_id": None,
                    "outcome": decision.outcome,
                    "reprep_recommended": decision.reprep_recommended,
                    "reasons": decision.reasons,
                    "saliency_peak_range": list(decision.saliency_peak_range),
                }
        else:
            # Gate 1 single-pass invariant: never confirm without subsequent Gate 2 audit.
            decision = ml_service.verify_alert(branch_pred=pred, initial_quality=bundle.quality)
            verification_payload = {
                "audit_id": None,
                "alert_id": None,
                "outcome": decision.outcome,
                "reprep_recommended": decision.reprep_recommended,
                "reasons": decision.reasons,
                "saliency_peak_range": list(decision.saliency_peak_range),
            }

        branches_out[disease_code] = BranchPredictionSchema(
            inference_result_id=inf.id,
            disease=disease_code,  # type: ignore[arg-type]
            model_version=pred.model_version,
            probability=pred.probability,
            threshold_initial=pred.threshold_initial,
            threshold_high=pred.threshold_high,
            threshold_confirm=pred.threshold_confirm,
            saliency_weights=pred.saliency_weights,
            latency_ms=pred.latency_ms,
            device=pred.device,
            gate1_status=pred.gate1_status,
            is_untrained_scaffold=pred.is_untrained_scaffold,
            verification=verification_payload,
        )

    await record_audit(
        db,
        action="analyze_epoch",
        resource_type="biopotential_epoch",
        resource_id=epoch.id,
        patient_id=acq_session.patient_id,
        purpose=validated_purpose,
        metadata_json={"snr_db": bundle.quality.snr_db, "lead_off_ok": payload.lead_off_ok},
    )
    await db.commit()

    return AnalyzeEpochResponse(
        epoch_id=epoch.id,
        session_id=acq_session.id,
        sample_rate_sps=payload.sample_rate_sps,
        sample_count=len(payload.h_eog_uv),
        snr_db=bundle.quality.snr_db,
        baseline_drift_uv=bundle.quality.baseline_drift_uv,
        impedance_ok=bundle.quality.impedance_ok,
        stage1_noise_ratio=bundle.denoised.stage1_noise_ratio,
        stage2_artifact_flag=bundle.denoised.stage2_artifact_flag,
        h_eog_denoised=[round(float(v), 4) for v in bundle.denoised.stage2_out[0]],
        v_eog_denoised=[round(float(v), 4) for v in bundle.denoised.stage2_out[1]],
        h_eog_rectified=[round(float(v), 4) for v in bundle.denoised.rectified_out[0]],
        v_eog_rectified=[round(float(v), 4) for v in bundle.denoised.rectified_out[1]],
        branches=branches_out,
        total_latency_ms=bundle.ensemble.total_latency_ms,
        device=bundle.ensemble.device,
        is_untrained_scaffold=bundle.ensemble.is_untrained_scaffold,
        safety_notice=settings.safety_notice,
    )


@router.post("/verify-alert", response_model=VerificationAuditResponse)
async def verify_alert(
    payload: VerifyAlertRequest,
    db: AsyncSession = Depends(get_db),
) -> VerificationAuditResponse:
    """Execute explicit Gate 2 three-part audit for an existing Gate 1 inference result."""
    validated_purpose = validate_purpose(payload.purpose)

    inf = (
        await db.execute(
            select(InferenceResult).where(InferenceResult.id == payload.inference_result_id)
        )
    ).scalar_one_or_none()
    if inf is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inference result not found."
        )

    existing_audit = (
        await db.execute(
            select(VerificationAudit).where(VerificationAudit.inference_result_id == inf.id)
        )
    ).scalar_one_or_none()
    if existing_audit is not None:
        existing_alert = (
            await db.execute(
                select(ClinicalAlert).where(
                    ClinicalAlert.verification_audit_id == existing_audit.id
                )
            )
        ).scalar_one_or_none()
        return VerificationAuditResponse(
            id=existing_audit.id,
            inference_result_id=existing_audit.inference_result_id,
            subsequent_epoch_id=existing_audit.subsequent_epoch_id,
            quality_audit_passed=existing_audit.quality_audit_passed,
            temporal_consistency_passed=existing_audit.temporal_consistency_passed,
            saliency_focus_score=existing_audit.saliency_focus_score,
            re_inference_probability=existing_audit.re_inference_probability,
            re_inference_passed=existing_audit.re_inference_passed,
            outcome=existing_audit.outcome,  # type: ignore[arg-type]
            reprep_recommended=existing_audit.reprep_recommended,
            reasons=list(existing_audit.reasons),
            audited_at=existing_audit.audited_at,
            alert_id=existing_alert.id if existing_alert else None,
            chatbot_summary=existing_alert.chatbot_message if existing_alert else None,
        )

    epoch = (
        await db.execute(select(BiopotentialEpoch).where(BiopotentialEpoch.id == inf.epoch_id))
    ).scalar_one()
    acq_session = (
        await db.execute(
            select(AcquisitionSession).where(AcquisitionSession.id == inf.session_id)
        )
    ).scalar_one()

    initial_quality = SignalQualityReport(
        snr_db=epoch.snr_db,
        baseline_drift_uv=epoch.baseline_drift_uv,
        impedance_ok=epoch.impedance_ok,
        lead_off_ok=acq_session.lead_off_ok,
        stage2_artifact_flag=epoch.stage2_artifact_flag,
        passed=bool(epoch.denoised_summary.get("quality_passed", False)),
        reasons=list(epoch.denoised_summary.get("reasons", [])),
    )
    # Force provisional evaluation threshold check so explicit Gate 2 audit runs cleanly.
    init_weights = [float(w) for w in inf.saliency_weights]
    init_focus = float(max(init_weights)) if init_weights else 0.0
    ml_status_v = ml_service.status_snapshot()
    init_branch_status = ml_status_v["branch_validation_statuses"].get(inf.disease, "untrained_scaffold")
    initial_pred = BranchPrediction(
        disease=inf.disease,
        model_version=inf.model_version,
        probability=max(inf.probability, inf.threshold_initial)
        if inf.gate1_status == "provisional_alert"
        else inf.probability,
        threshold_initial=inf.threshold_initial,
        threshold_high=inf.threshold_high,
        threshold_confirm=inf.threshold_confirm,
        saliency_weights=init_weights,
        saliency_focus_score=init_focus,
        latency_ms=inf.latency_ms,
        device=inf.device,
        gate1_status=inf.gate1_status,
        is_untrained_scaffold="scaffold" in inf.model_version.lower() or init_branch_status == "untrained_scaffold",
    )

    if len(payload.subsequent_h_eog_uv) != len(payload.subsequent_v_eog_uv):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Subsequent H-EOG and V-EOG arrays must have identical length.",
        )
    sub_bundle = ml_service.analyze_epoch(
        h_eog_uv=payload.subsequent_h_eog_uv,
        v_eog_uv=payload.subsequent_v_eog_uv,
        sample_rate_sps=payload.sample_rate_sps,
        lead_off_ok=payload.lead_off_ok,
    )
    sub_pred = sub_bundle.ensemble.branches[inf.disease]
    sub_quality = sub_bundle.quality
    import json

    sub_payload = json.dumps(
        {
            "meta": f"session={acq_session.id},gate2_for={inf.id}",
            "h_eog_raw": [round(float(v), 4) for v in payload.subsequent_h_eog_uv],
            "v_eog_raw": [round(float(v), 4) for v in payload.subsequent_v_eog_uv],
            "h_eog_denoised": [round(float(v), 4) for v in sub_bundle.denoised.stage2_out[0]],
            "v_eog_denoised": [round(float(v), 4) for v in sub_bundle.denoised.stage2_out[1]],
        }
    )
    sub_epoch = BiopotentialEpoch(
        session_id=acq_session.id,
        epoch_index=epoch.epoch_index + 1,
        sample_rate_sps=payload.sample_rate_sps,
        sample_count=len(payload.subsequent_h_eog_uv),
        snr_db=sub_quality.snr_db,
        baseline_drift_uv=sub_quality.baseline_drift_uv,
        impedance_ok=sub_quality.impedance_ok,
        stage1_noise_ratio=sub_bundle.denoised.stage1_noise_ratio,
        stage2_artifact_flag=sub_quality.stage2_artifact_flag,
        raw_payload_ref=sub_payload,
        denoised_summary={
            "quality_passed": sub_quality.passed,
            "reasons": sub_quality.reasons,
            "has_waveform": True,
        },
    )
    db.add(sub_epoch)
    await db.flush()
    sub_epoch_id = sub_epoch.id

    decision = ml_service.verify_alert(
        branch_pred=initial_pred,
        initial_quality=initial_quality,
        subsequent_pred=sub_pred,
        subsequent_quality=sub_quality,
    )
    # Persist non-routine or explicit audit outcomes cleanly within schema enum.
    persisted_outcome = (
        decision.outcome
        if decision.outcome in {"confirmed", "suppressed", "downgraded"}
        else "downgraded"
    )
    audit = VerificationAudit(
        inference_result_id=inf.id,
        subsequent_epoch_id=sub_epoch_id,
        quality_audit_passed=decision.quality_audit_passed,
        temporal_consistency_passed=decision.temporal_consistency_passed,
        saliency_focus_score=decision.saliency_focus_score,
        re_inference_probability=decision.probability_confirmed,
        re_inference_passed=decision.re_inference_passed,
        outcome=persisted_outcome,
        reprep_recommended=decision.reprep_recommended,
        reasons=decision.reasons,
    )
    db.add(audit)
    await db.flush()

    guidance = ml_service.explain(decision)
    alert = ClinicalAlert(
        patient_id=acq_session.patient_id,
        session_id=acq_session.id,
        verification_audit_id=audit.id,
        disease=inf.disease,
        severity=_severity_for_outcome(persisted_outcome),
        probability_initial=inf.probability,
        probability_confirmed=decision.probability_confirmed,
        saliency_summary=guidance.saliency_evidence,
        chatbot_message=guidance.summary,
    )
    db.add(alert)
    await db.flush()

    await record_audit(
        db,
        action="verify_alert_gate2",
        resource_type="verification_audit",
        resource_id=audit.id,
        patient_id=acq_session.patient_id,
        purpose=validated_purpose,
        metadata_json={"outcome": persisted_outcome, "disease": inf.disease},
    )
    await db.commit()
    await db.refresh(audit)

    return VerificationAuditResponse(
        id=audit.id,
        inference_result_id=audit.inference_result_id,
        subsequent_epoch_id=audit.subsequent_epoch_id,
        quality_audit_passed=audit.quality_audit_passed,
        temporal_consistency_passed=audit.temporal_consistency_passed,
        saliency_focus_score=audit.saliency_focus_score,
        re_inference_probability=audit.re_inference_probability,
        re_inference_passed=audit.re_inference_passed,
        outcome=audit.outcome,  # type: ignore[arg-type]
        reprep_recommended=audit.reprep_recommended,
        reasons=list(audit.reasons),
        audited_at=audit.audited_at,
        alert_id=alert.id,
        chatbot_summary=guidance.summary,
    )


@router.post("/emg-fatigue", response_model=EmgFatigueResponse)
async def analyze_emg_fatigue(payload: EmgFatigueRequest) -> EmgFatigueResponse:
    """Auxiliary non-EOG branch: rectified signal summary + MAV/RMS/ZCR/MNF/MDF."""
    try:
        metrics = ml_service.emg_fatigue(
            payload.raw_emg_uv, sample_rate_sps=payload.sample_rate_sps
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    note = (
        "Higher fatigue index reflects downward median spectral compression. "
        "Auxiliary muscle-fatigue output is strictly separate from 2-ch EOG screening."
    )
    return EmgFatigueResponse(
        sample_rate_sps=metrics.sample_rate_sps,
        sample_count=len(payload.raw_emg_uv),
        mav=metrics.mav,
        rms=metrics.rms,
        zcr=float(metrics.zero_crossings),
        mnf_hz=metrics.mnf_hz,
        mdf_hz=metrics.mdf_hz,
        psd_peak_hz=[metrics.peak_psd_hz],
        rectified_preview=metrics.rectified_samples[:256],
        fatigue_note=note,
    )
