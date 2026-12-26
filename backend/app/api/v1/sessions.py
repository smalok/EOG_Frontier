"""Acquisition session lifecycle, recording retrieval, model-ready export, and analysis."""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.reports import report_to_response
from app.core.config import get_settings
from app.core.privacy import validate_purpose
from app.db.base import utc_now
from app.db.models import (
    AcquisitionSession,
    BiopotentialEpoch,
    ClinicalAlert,
    InferenceResult,
    Patient,
    SessionReport,
    VerificationAudit,
)
from app.db.session import get_db
from app.ml.classifier import DISEASES
from app.ml.eog_features import extract_eog_features
from app.ml.scale_features import assess_epoch_physical_validity
from app.ml.signal_quality import SignalQualityReport
from app.ml.verification_loop import _peak_saliency_range
from app.realtime.usb_acquisition import acquisition_manager
from app.schemas.clinical import (
    BranchPredictionSchema,
    RecordingAnalysisResponse,
    RecordingEpochDetail,
    SessionBulkDeleteRequest,
    SessionCompleteRequest,
    SessionCreateRequest,
    SessionDeleteResponse,
    SessionReportResponse,
    SessionResponse,
)
from app.services.audit_service import record_audit
from app.services.eog_file_loader import MAX_UPLOAD_BYTES, parse_uploaded_eog_file
from app.services.ml_service import ml_service
from app.services.session_service import evaluate_session_validity

router = APIRouter(tags=["sessions"])


def _decode_epoch_waveform(session_id: str, epoch: BiopotentialEpoch) -> dict[str, Any] | None:
    """Parse stored plaintext UTF-8 JSON waveform payload for an epoch if present."""
    _ = session_id
    try:
        parsed = json.loads(epoch.raw_payload_ref)
        if (
            isinstance(parsed, dict)
            and isinstance(parsed.get("h_eog_raw"), list)
            and isinstance(parsed.get("v_eog_raw"), list)
        ):
            return parsed
    except Exception:
        return None
    return None


async def _to_response(db: AsyncSession, session: AcquisitionSession) -> SessionResponse:
    patient = (
        await db.execute(select(Patient).where(Patient.id == session.patient_id))
    ).scalar_one_or_none()
    epochs = list(
        (
            await db.execute(
                select(BiopotentialEpoch)
                .where(BiopotentialEpoch.session_id == session.id)
                .order_by(BiopotentialEpoch.epoch_index.asc())
            )
        )
        .scalars()
        .all()
    )
    total_samples = sum(e.sample_count for e in epochs)
    is_raw_only = bool(epochs) and all(bool(e.denoised_summary.get("raw_only", False)) for e in epochs)
    logical_epochs = sum(
        max(1, e.sample_count // max(1, e.sample_rate_sps))
        if (
            bool(e.denoised_summary.get("raw_only", False))
            or bool(e.denoised_summary.get("is_continuous_raw", False))
            or e.sample_count > max(1, e.sample_rate_sps)
        )
        else 1
        for e in epochs
    )
    effective_duration = (
        session.duration_seconds
        if (session.duration_seconds is not None and session.duration_seconds > 0)
        else (
            round(float(total_samples) / float(max(1, session.sample_rate_sps)), 3)
            if total_samples > 0
            else session.duration_seconds
        )
    )
    analyzed_epochs = [e for e in epochs if not bool(e.denoised_summary.get("raw_only", False))]
    mean_snr = (
        round(sum(e.snr_db for e in analyzed_epochs) / len(analyzed_epochs), 2)
        if analyzed_epochs
        else None
    )
    max_drift = (
        round(max(abs(e.baseline_drift_uv) for e in analyzed_epochs), 2)
        if analyzed_epochs
        else None
    )
    has_waveform = any(bool(e.denoised_summary.get("has_waveform", False)) for e in epochs)

    return SessionResponse(
        id=session.id,
        patient_id=session.patient_id,
        patient_external_code=patient.external_code if patient is not None else None,
        patient_display_name=patient.display_name if patient is not None else None,
        operating_mode=session.operating_mode,
        sample_rate_sps=session.sample_rate_sps,
        channels_locked=list(session.channels_locked),
        safety_checklist_passed=session.safety_checklist_passed,
        skin_prep_completed=session.skin_prep_completed,
        self_test_passed=session.self_test_passed,
        duration_seconds=effective_duration,
        validity_status=session.validity_status,
        lead_off_ok=session.lead_off_ok,
        started_at=session.started_at,
        ended_at=session.ended_at,
        epoch_count=logical_epochs,
        total_samples=total_samples,
        is_raw_only=is_raw_only,
        mean_snr_db=mean_snr,
        max_baseline_drift_uv=max_drift,
        has_exportable_waveform=has_waveform,
    )


async def _load_recording_analysis(
    db: AsyncSession, session: AcquisitionSession
) -> RecordingAnalysisResponse:
    settings = get_settings()
    patient_code = (
        await db.execute(select(Patient.external_code).where(Patient.id == session.patient_id))
    ).scalar_one_or_none()
    epochs = list(
        (
            await db.execute(
                select(BiopotentialEpoch)
                .where(BiopotentialEpoch.session_id == session.id)
                .order_by(BiopotentialEpoch.epoch_index.asc())
            )
        )
        .scalars()
        .all()
    )

    epoch_details: list[RecordingEpochDetail] = []
    for ep in epochs:
        ep_raw_only = bool(ep.denoised_summary.get("raw_only", False))
        decoded = _decode_epoch_waveform(session.id, ep)
        if decoded is not None:
            h_raw = [float(v) for v in decoded["h_eog_raw"]]
            v_raw = [float(v) for v in decoded["v_eog_raw"]]
            if ep_raw_only:
                h_den = []
                v_den = []
            else:
                h_den = [float(v) for v in decoded.get("h_eog_denoised", h_raw)]
                v_den = [float(v) for v in decoded.get("v_eog_denoised", v_raw)]
            has_wf = len(h_raw) > 0 and len(h_raw) == len(v_raw)
        else:
            h_raw, v_raw, h_den, v_den, has_wf = [], [], [], [], False
        epoch_details.append(
            RecordingEpochDetail(
                epoch_id=ep.id,
                epoch_index=ep.epoch_index,
                sample_rate_sps=ep.sample_rate_sps,
                sample_count=ep.sample_count,
                snr_db=round(float(ep.snr_db), 3),
                baseline_drift_uv=round(float(ep.baseline_drift_uv), 3),
                impedance_ok=ep.impedance_ok,
                stage1_noise_ratio=round(float(ep.stage1_noise_ratio), 4),
                stage2_artifact_flag=ep.stage2_artifact_flag,
                h_eog_raw=h_raw,
                v_eog_raw=v_raw,
                h_eog_denoised=h_den,
                v_eog_denoised=v_den,
                has_waveform=has_wf,
                is_raw_only=ep_raw_only,
            )
        )

    # Latest persisted inference per disease branch for this session.
    infs = list(
        (
            await db.execute(
                select(InferenceResult)
                .where(InferenceResult.session_id == session.id)
                .order_by(InferenceResult.created_at.desc())
            )
        )
        .scalars()
        .all()
    )
    branches: dict[str, BranchPredictionSchema] = {}
    peak_range = [0, 0]
    overall_outcome = "routine"
    rank = {"routine": 0, "provisional_alert": 1, "downgraded": 2, "suppressed": 3, "confirmed": 4}

    for inf in infs:
        if inf.disease in branches:
            continue
        audit = (
            await db.execute(
                select(VerificationAudit).where(VerificationAudit.inference_result_id == inf.id)
            )
        ).scalar_one_or_none()
        p_range = (
            list(_peak_saliency_range([float(w) for w in inf.saliency_weights]))
            if inf.saliency_weights
            else [0, 0]
        )
        if peak_range == [0, 0] and p_range != [0, 0]:
            peak_range = p_range
        outcome = audit.outcome if audit is not None else inf.gate1_status
        if rank.get(outcome, 0) > rank.get(overall_outcome, 0):
            overall_outcome = outcome

        verification: dict[str, Any] | None = (
            {
                "audit_id": audit.id,
                "outcome": audit.outcome,
                "quality_audit_passed": audit.quality_audit_passed,
                "temporal_consistency_passed": audit.temporal_consistency_passed,
                "re_inference_passed": audit.re_inference_passed,
                "saliency_focus_score": audit.saliency_focus_score,
                "reprep_recommended": audit.reprep_recommended,
                "reasons": list(audit.reasons),
                "saliency_peak_range": p_range,
            }
            if audit is not None
            else {
                "audit_id": None,
                "outcome": inf.gate1_status,
                "reprep_recommended": False,
                "reasons": [],
                "saliency_peak_range": p_range,
            }
        )
        ml_status = ml_service.status_snapshot()
        val_statuses = ml_status["branch_validation_statuses"]
        branch_status = val_statuses.get(inf.disease, "untrained_scaffold")
        branch_is_scaffold = "scaffold" in inf.model_version.lower() or branch_status == "untrained_scaffold"
        branches[inf.disease] = BranchPredictionSchema(
            inference_result_id=inf.id,
            disease=inf.disease,  # type: ignore[arg-type]
            model_version=inf.model_version,
            probability=inf.probability,
            threshold_initial=inf.threshold_initial,
            threshold_high=inf.threshold_high,
            threshold_confirm=inf.threshold_confirm,
            saliency_weights=[float(w) for w in inf.saliency_weights],
            latency_ms=inf.latency_ms,
            device=inf.device,
            gate1_status=inf.gate1_status,
            is_untrained_scaffold=branch_is_scaffold,
            validation_status=branch_status,
            verification=verification,
        )

    mean_snr = (
        round(sum(e.snr_db for e in epoch_details) / len(epoch_details), 3)
        if epoch_details
        else 0.0
    )
    max_drift = (
        round(max(abs(e.baseline_drift_uv) for e in epoch_details), 3)
        if epoch_details
        else 0.0
    )

    ml_status_top = ml_service.status_snapshot()
    overall_is_scaffold = (
        all(b.is_untrained_scaffold for b in branches.values())
        if branches
        else bool(ml_status_top["is_untrained_scaffold"])
    )
    return RecordingAnalysisResponse(
        session_id=session.id,
        patient_id=session.patient_id,
        patient_external_code=patient_code,
        sample_rate_sps=session.sample_rate_sps,
        duration_seconds=session.duration_seconds,
        validity_status=session.validity_status,
        lead_off_ok=session.lead_off_ok,
        mean_snr_db=mean_snr,
        max_baseline_drift_uv=max_drift,
        epochs=epoch_details,
        branches=branches,
        saliency_peak_range=peak_range,
        overall_verification_outcome=overall_outcome,
        is_untrained_scaffold=overall_is_scaffold,
        has_non_clinical_baseline=bool(ml_status_top["has_non_clinical_baseline"]),
        safety_notice=settings.safety_notice,
    )


@router.post("/sessions", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
async def create_session(
    payload: SessionCreateRequest,
    db: AsyncSession = Depends(get_db),
) -> SessionResponse:
    """Start a locked 2-channel EOG acquisition session."""
    validated_purpose = validate_purpose(payload.purpose)
    patient = (
        await db.execute(
            select(Patient).where(Patient.id == payload.patient_id, Patient.deleted_at.is_(None))
        )
    ).scalar_one_or_none()
    if patient is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found.")
    if not patient.consent_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Patient has opted out or lacks active consent for acquisition.",
        )

    acq_session = AcquisitionSession(
        patient_id=patient.id,
        operating_mode=payload.operating_mode,
        sample_rate_sps=payload.sample_rate_sps,
        channels_locked=["H-EOG", "V-EOG"],
        safety_checklist_passed=payload.safety_checklist_passed,
        skin_prep_completed=payload.skin_prep_completed,
        self_test_passed=payload.self_test_passed,
        lead_off_ok=payload.lead_off_ok,
        validity_status="pending",
    )
    db.add(acq_session)
    await db.flush()

    await record_audit(
        db,
        action="create_session",
        resource_type="acquisition_session",
        resource_id=acq_session.id,
        patient_id=patient.id,
        purpose=validated_purpose,
        metadata_json={"operating_mode": acq_session.operating_mode},
    )
    await db.commit()
    await db.refresh(acq_session)
    return await _to_response(db, acq_session)


@router.get("/sessions", response_model=list[SessionResponse])
async def list_sessions(
    patient_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
) -> list[SessionResponse]:
    """List recent acquisition sessions enriched with patient code and SNR metrics."""
    stmt = (
        select(AcquisitionSession).order_by(AcquisitionSession.started_at.desc()).limit(limit)
    )
    if patient_id is not None:
        stmt = stmt.where(AcquisitionSession.patient_id == patient_id)
    sessions = list((await db.execute(stmt)).scalars().all())
    return [await _to_response(db, s) for s in sessions]


async def _delete_sessions_cascade(
    db: AsyncSession,
    requested_ids: list[str],
    *,
    validated_purpose: str,
) -> SessionDeleteResponse:
    """Explicitly cascade-delete selected sessions while keeping patients & other sessions intact."""
    deduped = list(dict.fromkeys(sid.strip() for sid in requested_ids if sid.strip()))
    if not deduped:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least one session ID to delete.",
        )

    found_rows = list(
        (
            await db.execute(
                select(AcquisitionSession).where(AcquisitionSession.id.in_(deduped))
            )
        )
        .scalars()
        .all()
    )
    if not found_rows:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No matching sessions found.",
        )

    found_ids = [row.id for row in found_rows]
    found_set = set(found_ids)
    not_found = [sid for sid in deduped if sid not in found_set]

    active_rec_id = acquisition_manager.recording_session_id
    if acquisition_manager.is_recording and active_rec_id in found_set:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete a session while it is actively recording. Stop recording first.",
        )

    inference_ids = list(
        (
            await db.execute(
                select(InferenceResult.id).where(InferenceResult.session_id.in_(found_ids))
            )
        ).scalars()
    )
    audit_ids = (
        list(
            (
                await db.execute(
                    select(VerificationAudit.id).where(
                        VerificationAudit.inference_result_id.in_(inference_ids)
                    )
                )
            ).scalars()
        )
        if inference_ids
        else []
    )

    counts = {
        "session_reports": int(
            (
                await db.execute(
                    select(func.count(SessionReport.id)).where(
                        SessionReport.session_id.in_(found_ids)
                    )
                )
            ).scalar_one()
        ),
        "clinical_alerts": int(
            (
                await db.execute(
                    select(func.count(ClinicalAlert.id)).where(
                        ClinicalAlert.session_id.in_(found_ids)
                    )
                )
            ).scalar_one()
        ),
        "verification_audits": len(audit_ids),
        "inference_results": len(inference_ids),
        "biopotential_epochs": int(
            (
                await db.execute(
                    select(func.count(BiopotentialEpoch.id)).where(
                        BiopotentialEpoch.session_id.in_(found_ids)
                    )
                )
            ).scalar_one()
        ),
        "acquisition_sessions": len(found_ids),
    }

    # Explicit ordered deletes guarantee zero orphans across SQLite and PostgreSQL.
    await db.execute(delete(SessionReport).where(SessionReport.session_id.in_(found_ids)))
    await db.execute(delete(ClinicalAlert).where(ClinicalAlert.session_id.in_(found_ids)))
    if audit_ids:
        await db.execute(delete(VerificationAudit).where(VerificationAudit.id.in_(audit_ids)))
    if inference_ids:
        await db.execute(delete(InferenceResult).where(InferenceResult.id.in_(inference_ids)))
    await db.execute(
        delete(BiopotentialEpoch).where(BiopotentialEpoch.session_id.in_(found_ids))
    )
    await db.execute(delete(AcquisitionSession).where(AcquisitionSession.id.in_(found_ids)))

    patient_ids = {row.patient_id for row in found_rows}
    single_patient_id = next(iter(patient_ids)) if len(patient_ids) == 1 else None
    await record_audit(
        db,
        action="delete_sessions" if len(found_ids) > 1 else "delete_session",
        resource_type="acquisition_session",
        resource_id=found_ids[0] if len(found_ids) == 1 else f"batch:{len(found_ids)}",
        patient_id=single_patient_id,
        purpose=validated_purpose,
        metadata_json={
            "deleted_session_count": len(found_ids),
            "deleted_counts": counts,
        },
    )
    await db.commit()

    plural = "session" if len(found_ids) == 1 else "sessions"
    return SessionDeleteResponse(
        deleted=True,
        deleted_session_ids=found_ids,
        not_found_ids=not_found,
        deleted_counts=counts,
        message=f"Deleted {len(found_ids)} recorded {plural} and associated epochs/reports.",
    )


@router.post("/sessions/bulk-delete", response_model=SessionDeleteResponse)
async def bulk_delete_sessions(
    payload: SessionBulkDeleteRequest,
    db: AsyncSession = Depends(get_db),
) -> SessionDeleteResponse:
    """Permanently delete multiple selected recorded sessions without removing patients."""
    validated_purpose = validate_purpose(payload.purpose)
    return await _delete_sessions_cascade(
        db, payload.session_ids, validated_purpose=validated_purpose
    )


@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(
    session_id: str,
    purpose: str = Query(default="privacy_admin"),
    db: AsyncSession = Depends(get_db),
) -> SessionDeleteResponse:
    """Permanently delete one recorded session and its cascaded epochs/inferences/reports."""
    validated_purpose = validate_purpose(purpose)
    return await _delete_sessions_cascade(
        db, [session_id], validated_purpose=validated_purpose
    )


@router.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: str,
    db: AsyncSession = Depends(get_db),
) -> SessionResponse:
    """Retrieve a single acquisition session with epoch count and validity status."""
    acq_session = (
        await db.execute(select(AcquisitionSession).where(AcquisitionSession.id == session_id))
    ).scalar_one_or_none()
    if acq_session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
    return await _to_response(db, acq_session)


@router.get("/sessions/{session_id}/recording", response_model=RecordingAnalysisResponse)
async def get_session_recording(
    session_id: str,
    purpose: str = Query(default="clinical_review"),
    db: AsyncSession = Depends(get_db),
) -> RecordingAnalysisResponse:
    """Return decrypted raw vs denoised waveforms and persisted diagnostic analysis."""
    validated_purpose = validate_purpose(purpose)
    acq_session = (
        await db.execute(select(AcquisitionSession).where(AcquisitionSession.id == session_id))
    ).scalar_one_or_none()
    if acq_session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    result = await _load_recording_analysis(db, acq_session)
    await record_audit(
        db,
        action="read_recording",
        resource_type="acquisition_session",
        resource_id=acq_session.id,
        patient_id=acq_session.patient_id,
        purpose=validated_purpose,
        metadata_json={"epoch_count": len(result.epochs)},
    )
    await db.commit()
    return result


@router.post("/sessions/{session_id}/analyze", response_model=RecordingAnalysisResponse)
async def analyze_stored_recording(
    session_id: str,
    purpose: str = Query(default="clinical_review"),
    db: AsyncSession = Depends(get_db),
) -> RecordingAnalysisResponse:
    """Re-run Two-Stage Denoising + 4-branch inference across a persisted recording."""
    validated_purpose = validate_purpose(purpose)
    acq_session = (
        await db.execute(select(AcquisitionSession).where(AcquisitionSession.id == session_id))
    ).scalar_one_or_none()
    if acq_session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    existing = await _load_recording_analysis(db, acq_session)
    wf_epochs = [e for e in existing.epochs if e.has_waveform]
    if not wf_epochs:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No exportable biopotential waveform stored for this session.",
        )

    target = wf_epochs[0]
    sub = wf_epochs[1] if len(wf_epochs) > 1 else None
    bundle = ml_service.analyze_epoch(
        h_eog_uv=target.h_eog_raw,
        v_eog_uv=target.v_eog_raw,
        sample_rate_sps=target.sample_rate_sps,
        lead_off_ok=acq_session.lead_off_ok,
        subsequent_h_eog_uv=sub.h_eog_raw if sub else None,
        subsequent_v_eog_uv=sub.v_eog_raw if sub else None,
        subsequent_lead_off_ok=acq_session.lead_off_ok,
    )

    branches: dict[str, BranchPredictionSchema] = {}
    peak_range = [0, 0]
    overall = "routine"
    rank = {"routine": 0, "provisional_alert": 1, "downgraded": 2, "suppressed": 3, "confirmed": 4}
    ml_status_re = ml_service.status_snapshot()
    val_statuses_re = ml_status_re["branch_validation_statuses"]
    for code, pred in bundle.ensemble.branches.items():
        decision = ml_service.verify_alert(
            branch_pred=pred,
            initial_quality=bundle.quality,
            subsequent_pred=(
                bundle.subsequent_ensemble.branches[code] if bundle.subsequent_ensemble else None
            ),
            subsequent_quality=bundle.subsequent_quality,
        )
        p_range = list(decision.saliency_peak_range)
        if peak_range == [0, 0]:
            peak_range = p_range
        if rank.get(decision.outcome, 0) > rank.get(overall, 0):
            overall = decision.outcome
        branches[code] = BranchPredictionSchema(
            inference_result_id=f"reanalysis-{acq_session.id[:8]}-{code.lower()}",
            disease=code,  # type: ignore[arg-type]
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
            validation_status=val_statuses_re.get(code, "untrained_scaffold"),
            verification={
                "outcome": decision.outcome,
                "quality_audit_passed": decision.quality_audit_passed,
                "temporal_consistency_passed": decision.temporal_consistency_passed,
                "re_inference_passed": decision.re_inference_passed,
                "reprep_recommended": decision.reprep_recommended,
                "reasons": decision.reasons,
                "saliency_peak_range": p_range,
                "saliency_focus_score": decision.saliency_focus_score,
            },
        )

    await record_audit(
        db,
        action="reanalyze_recording",
        resource_type="acquisition_session",
        resource_id=acq_session.id,
        patient_id=acq_session.patient_id,
        purpose=validated_purpose,
        metadata_json={"device": bundle.ensemble.device, "overall_outcome": overall},
    )
    await db.commit()

    return existing.model_copy(
        update={
            "branches": branches,
            "saliency_peak_range": peak_range,
            "overall_verification_outcome": overall,
            "is_untrained_scaffold": bundle.ensemble.is_untrained_scaffold,
            "has_non_clinical_baseline": bool(ml_status_re["has_non_clinical_baseline"]),
            "epochs": [
                ep.model_copy(
                    update={
                        "h_eog_denoised": [round(float(v), 4) for v in bundle.denoised.stage2_out[0]],
                        "v_eog_denoised": [round(float(v), 4) for v in bundle.denoised.stage2_out[1]],
                    }
                )
                if ep.epoch_id == target.epoch_id
                else ep
                for ep in existing.epochs
            ],
        }
    )


def _segment_continuous_raw(
    h_raw: list[float],
    v_raw: list[float],
    sample_rate_sps: int,
) -> list[tuple[list[float], list[float], int]]:
    """Segment a continuous (2, N) raw signal into 1-second epochs (250 samples @ 250 SPS)."""
    seg_len = max(64, int(sample_rate_sps))
    n = min(len(h_raw), len(v_raw))
    if n < 64:
        return []
    segments: list[tuple[list[float], list[float], int]] = []
    for start in range(0, n, seg_len):
        end = min(n, start + seg_len)
        if end - start >= 64:
            segments.append((h_raw[start:end], v_raw[start:end], sample_rate_sps))
    return segments


def _compute_full_session_analysis(
    *,
    wf_epochs: list[tuple[list[float], list[float], int]],
    lead_off_ok: bool,
    sample_rate_sps: int,
    duration_seconds: float,
) -> dict[str, Any]:
    """Filter continuously once, run unbiased physical gating, abstain on poor captures, & classify."""
    h_all = np.concatenate([np.asarray(hr, dtype=np.float64) for hr, _, _ in wf_epochs])
    v_all = np.concatenate([np.asarray(vr, dtype=np.float64) for _, vr, _ in wf_epochs])
    raw_2ch = np.vstack((h_all, v_all))
    # Cold-start safe: public get_prefilter() calls _ensure_loaded() internally.
    prefilter = ml_service.get_prefilter(sample_rate_sps)
    filtered_2ch = prefilter.apply_offline(raw_2ch)

    seg_len = max(64, int(sample_rate_sps))
    raw_segments: list[np.ndarray] = []
    filt_segments: list[np.ndarray] = []
    for start in range(0, filtered_2ch.shape[1], seg_len):
        end = min(filtered_2ch.shape[1], start + seg_len)
        if end - start >= 64:
            raw_segments.append(raw_2ch[:, start:end])
            filt_segments.append(filtered_2ch[:, start:end])
    if not filt_segments:
        raise ValueError("Continuous raw signal must contain at least 64 samples.")

    bundles = [
        ml_service.analyze_epoch(
            h_eog_uv=f_seg[0].tolist(),
            v_eog_uv=f_seg[1].tolist(),
            sample_rate_sps=sample_rate_sps,
            lead_off_ok=lead_off_ok,
            pre_filtered=True,
        )
        for f_seg in filt_segments
    ]
    total_epochs = len(bundles)

    # Unbiased physical validity gate: reject rail saturation, flatlines, NaN, lead-off,
    # and extreme Stage 2 artifacts — do NOT drop physiological epochs just because
    # 0.5-15 Hz / >15 Hz SNR < 6.0 dB (which biased AD upward on slow-wave epochs).
    phys_checks = [
        assess_epoch_physical_validity(
            raw_segments[i],
            filt_segments[i],
            lead_off_ok=lead_off_ok,
            stage2_artifact_ratio=float(bundles[i].denoised.artifact_ratio),
        )
        for i in range(total_epochs)
    ]
    valid_indices = [i for i, chk in enumerate(phys_checks) if chk.passed]
    valid_count = len(valid_indices)
    valid_pct = (float(valid_count) / float(total_epochs)) * 100.0 if total_epochs else 0.0
    valid_ratio = (float(valid_count) / float(total_epochs)) if total_epochs else 0.0
    saturated_count = sum(1 for chk in phys_checks if chk.is_saturated)

    h_den_concat = np.concatenate(
        [np.asarray(b.denoised.stage2_out[0], dtype=np.float64) for b in bundles]
    )
    v_den_concat = np.concatenate(
        [np.asarray(b.denoised.stage2_out[1], dtype=np.float64) for b in bundles]
    )

    mean_snr = float(np.mean([b.quality.snr_db for b in bundles]))
    mean_drift = float(np.mean([abs(b.quality.baseline_drift_uv) for b in bundles]))
    max_drift = float(np.max([abs(b.quality.baseline_drift_uv) for b in bundles]))

    ml_status = ml_service.status_snapshot()
    prefilter_cfg = dict(ml_status.get("prefilter_config") or {})
    val_statuses = dict(ml_status.get("branch_validation_statuses") or {})

    bp_hz = list(prefilter_cfg.get("bandpass_hz", [0.5, 40.0]))
    notch_val = prefilter_cfg.get("notch_hz")
    notch_hz = int(notch_val) if notch_val is not None else None

    features = extract_eog_features(
        h_eog_uv=h_den_concat,
        v_eog_uv=v_den_concat,
        sample_rate_sps=sample_rate_sps,
        mean_snr_db=mean_snr,
        mean_baseline_drift_uv=mean_drift,
        valid_epoch_pct=valid_pct,
        filter_bandpass_hz=bp_hz,
        notch_hz=notch_hz,
    )

    # Session-level Quality & OOD Abstain Gate.
    abstain_reasons: list[str] = []
    if not lead_off_ok:
        abstain_reasons.append("Active electrode lead-off fault detected during capture.")
    if valid_ratio < 0.30:
        abstain_reasons.append(
            f"Only {valid_count}/{total_epochs} ({valid_pct:.1f}%) epochs cleared physical validity (< 30% minimum)."
        )
    if total_epochs >= 5 and valid_count < 5:
        abstain_reasons.append(
            f"Insufficient valid epochs ({valid_count} < 5 minimum required for screening)."
        )
    if total_epochs > 0 and (saturated_count / float(total_epochs)) > 0.50:
        abstain_reasons.append(
            f"Severe signal saturation detected in {saturated_count}/{total_epochs} epochs."
        )
    session_abstained = len(abstain_reasons) > 0

    branch_results: dict[str, dict[str, Any]] = {}
    rank = {"routine": 0, "provisional_alert": 1, "downgraded": 2, "suppressed": 3, "confirmed": 4}
    overall_outcome = "suppressed" if session_abstained else "routine"
    frac_valid = valid_ratio

    if session_abstained:
        for code in DISEASES:
            rep = bundles[0].ensemble.branches[code]
            v_status = val_statuses.get(code, "untrained_scaffold")
            branch_results[code] = {
                "disease": code,
                "probability": None,
                "confidence_score": 0.0,
                "epoch_std": 0.0,
                "epoch_min": None,
                "epoch_max": None,
                "epoch_agreement_pct": 0.0,
                "fold_prob_std": 0.0,
                "abstained": True,
                "threshold_initial": rep.threshold_initial,
                "threshold_confirm": rep.threshold_confirm,
                "threshold_high": rep.threshold_high,
                "decision": "inconclusive",
                "gate2_status": "suppressed",
                "reprep_recommended": True,
                "reasons": list(abstain_reasons),
                "saliency_peak_range": [0, 0],
                "saliency_focus_score": 0.0,
                "model_version": rep.model_version,
                "validation_status": v_status,
                "is_untrained_scaffold": rep.is_untrained_scaffold,
                "device": rep.device,
                "latency_ms": 0.0,
            }
        summary_text = (
            f"Inconclusive — screening suppressed across {total_epochs} epochs "
            f"({valid_count} valid, {valid_pct:.1f}%, mean SNR {mean_snr:.1f} dB). "
            f"Reason: {' '.join(abstain_reasons)} "
            "Check electrode contact, skin prep, and ground/BIAS reference before re-recording. "
            "Evaluation-kit screening output only — not a medical diagnosis."
        )
        return {
            "epoch_count": total_epochs,
            "valid_epoch_count": valid_count,
            "valid_epoch_pct": round(valid_pct, 2),
            "mean_snr_db": round(mean_snr, 3),
            "mean_baseline_drift_uv": round(mean_drift, 3),
            "max_baseline_drift_uv": round(max_drift, 3),
            "filter_config": prefilter_cfg,
            "branch_results": branch_results,
            "features": features.to_dict(),
            "overall_outcome": "suppressed",
            "summary_text": summary_text,
            "h_eog_denoised_full": [round(float(v), 4) for v in h_den_concat],
            "v_eog_denoised_full": [round(float(v), 4) for v in v_den_concat],
        }

    agg_indices = valid_indices
    half = len(agg_indices) // 2
    for code in DISEASES:
        preds = [bundles[i].ensemble.branches[code] for i in agg_indices]
        probs = np.asarray([p.probability for p in preds], dtype=np.float64)
        p_mean = float(np.mean(probs))
        p_std = float(np.std(probs))
        p_min = float(np.min(probs))
        p_max = float(np.max(probs))
        fold_std_mean = float(np.mean([p.fold_prob_std for p in preds]))
        rep = preds[0]
        is_elevated = p_mean >= rep.threshold_initial
        agree_pct = float(
            np.mean((probs >= rep.threshold_initial) if is_elevated else (probs < rep.threshold_initial))
            * 100.0
        )
        consistency = max(0.0, 1.0 - min(1.0, p_std * 2.5 + fold_std_mean * 1.5))
        confidence = round(consistency * (0.5 + 0.5 * frac_valid), 4)

        w_stack = np.asarray([p.saliency_weights for p in preds], dtype=np.float64)
        mean_weights = [round(float(v), 6) for v in np.mean(w_stack, axis=0)]
        mean_focus = float(np.mean([p.saliency_focus_score for p in preds]))
        total_lat = float(np.sum([p.latency_ms for p in preds]))

        mean_prob_1 = float(np.mean(probs[:half])) if half >= 1 else p_mean
        mean_prob_2 = float(np.mean(probs[half:])) if half >= 1 else None

        init_pred = dataclasses.replace(
            rep,
            probability=round(mean_prob_1, 6),
            saliency_weights=mean_weights,
            saliency_focus_score=round(mean_focus, 6),
            gate1_status="provisional_alert" if mean_prob_1 >= rep.threshold_initial else "routine",
        )
        init_qual = SignalQualityReport(
            snr_db=round(mean_snr, 3),
            baseline_drift_uv=round(mean_drift, 3),
            impedance_ok=lead_off_ok,
            lead_off_ok=lead_off_ok,
            stage2_artifact_flag=False,
            passed=True,
            reasons=[],
        )
        sub_pred = None
        sub_qual = None
        if mean_prob_2 is not None:
            sub_pred = dataclasses.replace(
                rep,
                probability=round(mean_prob_2, 6),
                saliency_weights=mean_weights,
                saliency_focus_score=round(mean_focus, 6),
                gate1_status="provisional_alert" if mean_prob_2 >= rep.threshold_initial else "routine",
            )
            sub_qual = SignalQualityReport(
                snr_db=round(mean_snr, 3),
                baseline_drift_uv=round(mean_drift, 3),
                impedance_ok=lead_off_ok,
                lead_off_ok=lead_off_ok,
                stage2_artifact_flag=False,
                passed=True,
                reasons=[],
            )
        decision = ml_service.verify_alert(
            branch_pred=init_pred,
            initial_quality=init_qual,
            subsequent_pred=sub_pred,
            subsequent_quality=sub_qual,
        )
        if rank.get(decision.outcome, 0) > rank.get(overall_outcome, 0):
            overall_outcome = decision.outcome

        v_status = val_statuses.get(code, "untrained_scaffold")
        branch_decision = "elevated_review" if is_elevated else "routine"
        reasons_list = list(decision.reasons)
        if v_status == "experimental_low_sample":
            reasons_list.append("Experimental low-sample model (n=6 ALS subjects); interpret cautiously.")
        elif v_status == "synthetic_biomarker_baseline":
            reasons_list.append("Synthetic biomarker baseline — not clinically validated.")
        if p_std > 0.22:
            reasons_list.append(f"High inter-epoch score variance (std {p_std:.2f}).")

        branch_results[code] = {
            "disease": code,
            "probability": round(p_mean, 6),
            "confidence_score": confidence,
            "epoch_std": round(p_std, 6),
            "epoch_min": round(p_min, 6),
            "epoch_max": round(p_max, 6),
            "epoch_agreement_pct": round(agree_pct, 1),
            "fold_prob_std": round(fold_std_mean, 6),
            "abstained": False,
            "threshold_initial": rep.threshold_initial,
            "threshold_confirm": rep.threshold_confirm,
            "threshold_high": rep.threshold_high,
            "decision": branch_decision,
            "gate2_status": decision.outcome,
            "reprep_recommended": decision.reprep_recommended,
            "reasons": reasons_list,
            "saliency_peak_range": list(decision.saliency_peak_range),
            "saliency_focus_score": round(decision.saliency_focus_score, 6),
            "model_version": rep.model_version,
            "validation_status": v_status,
            "is_untrained_scaffold": rep.is_untrained_scaffold,
            "device": rep.device,
            "latency_ms": round(total_lat, 3),
        }

    elevated = [
        f"{c} ({branch_results[c]['probability'] * 100:.1f}%)"
        for c in DISEASES
        if branch_results[c]["decision"] == "elevated_review"
    ]
    if elevated:
        summary_text = (
            f"Full-window analysis across {total_epochs} epochs ({valid_count} physically valid, {valid_pct:.1f}%) "
            f"at {sample_rate_sps} SPS (mean SNR {mean_snr:.1f} dB, duration {duration_seconds:.1f} s) "
            f"flagged elevated calibrated scores for {', '.join(elevated)} "
            f"(overall Gate 2 status: {overall_outcome.replace('_', ' ')}). "
            "Evaluation-kit screening output only — not a medical diagnosis; clinician review is required."
        )
    else:
        summary_text = (
            f"Full-window analysis across {total_epochs} epochs ({valid_count} physically valid, {valid_pct:.1f}%) "
            f"at {sample_rate_sps} SPS (mean SNR {mean_snr:.1f} dB, duration {duration_seconds:.1f} s) "
            "remained within routine screening thresholds across PD, AD, MS, and ALS. "
            "Evaluation-kit screening output only — not a medical diagnosis."
        )

    return {
        "epoch_count": total_epochs,
        "valid_epoch_count": valid_count,
        "valid_epoch_pct": round(valid_pct, 2),
        "mean_snr_db": round(mean_snr, 3),
        "mean_baseline_drift_uv": round(mean_drift, 3),
        "max_baseline_drift_uv": round(max_drift, 3),
        "filter_config": prefilter_cfg,
        "branch_results": branch_results,
        "features": features.to_dict(),
        "overall_outcome": overall_outcome,
        "summary_text": summary_text,
        "h_eog_denoised_full": [round(float(v), 4) for v in h_den_concat],
        "v_eog_denoised_full": [round(float(v), 4) for v in v_den_concat],
    }


async def _run_and_persist_full_session_analysis(
    db: AsyncSession,
    acq_session: AcquisitionSession,
    *,
    validated_purpose: str,
) -> SessionReportResponse:
    """Shared Stage 2 execution & SessionReport upsert for recorded and uploaded sessions."""
    settings = get_settings()
    epochs = list(
        (
            await db.execute(
                select(BiopotentialEpoch)
                .where(BiopotentialEpoch.session_id == acq_session.id)
                .order_by(BiopotentialEpoch.epoch_index.asc())
            )
        )
        .scalars()
        .all()
    )
    h_raw_all: list[float] = []
    v_raw_all: list[float] = []
    for ep in epochs:
        decoded = _decode_epoch_waveform(acq_session.id, ep)
        if decoded is None:
            continue
        hr = [float(v) for v in decoded.get("h_eog_raw", [])]
        vr = [float(v) for v in decoded.get("v_eog_raw", [])]
        if hr and len(hr) == len(vr):
            h_raw_all.extend(hr)
            v_raw_all.extend(vr)

    wf_epochs = _segment_continuous_raw(h_raw_all, v_raw_all, acq_session.sample_rate_sps)
    if not wf_epochs:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No decrypted biopotential samples available for full-session analysis.",
        )

    total_samples = len(h_raw_all)
    computed_dur = (
        float(acq_session.duration_seconds)
        if acq_session.duration_seconds is not None and acq_session.duration_seconds > 0
        else round(float(total_samples) / float(acq_session.sample_rate_sps), 3)
    )
    result = await asyncio.to_thread(
        _compute_full_session_analysis,
        wf_epochs=wf_epochs,
        lead_off_ok=acq_session.lead_off_ok,
        sample_rate_sps=acq_session.sample_rate_sps,
        duration_seconds=computed_dur,
    )

    if len(epochs) == 1:
        ep0 = epochs[0]
        h_den_full = result["h_eog_denoised_full"]
        v_den_full = result["v_eog_denoised_full"]
        if len(h_den_full) < len(h_raw_all):
            h_den_full = h_den_full + h_raw_all[len(h_den_full) :]
            v_den_full = v_den_full + v_raw_all[len(v_den_full) :]
        updated_payload = json.dumps(
            {
                "meta": f"session={acq_session.id},continuous=true,n={len(h_raw_all)}",
                "raw_only": False,
                "h_eog_raw": [round(float(v), 4) for v in h_raw_all],
                "v_eog_raw": [round(float(v), 4) for v in v_raw_all],
                "h_eog_denoised": h_den_full[: len(h_raw_all)],
                "v_eog_denoised": v_den_full[: len(v_raw_all)],
            }
        )
        ep0.raw_payload_ref = updated_payload
        ep0.snr_db = float(result["mean_snr_db"])
        ep0.baseline_drift_uv = float(result["max_baseline_drift_uv"])
        ep0.denoised_summary = {
            **dict(ep0.denoised_summary or {}),
            "has_waveform": True,
            "raw_only": False,
            "is_continuous_raw": True,
            "analyzed": True,
            "valid_epoch_count": result["valid_epoch_count"],
        }

    existing = (
        await db.execute(select(SessionReport).where(SessionReport.session_id == acq_session.id))
    ).scalar_one_or_none()
    now = utc_now()
    if existing is None:
        report = SessionReport(
            session_id=acq_session.id,
            patient_id=acq_session.patient_id,
            operating_mode=acq_session.operating_mode,
            sample_rate_sps=acq_session.sample_rate_sps,
            duration_seconds=computed_dur,
            validity_status=acq_session.validity_status,
            epoch_count=result["epoch_count"],
            valid_epoch_count=result["valid_epoch_count"],
            valid_epoch_pct=result["valid_epoch_pct"],
            mean_snr_db=result["mean_snr_db"],
            mean_baseline_drift_uv=result["mean_baseline_drift_uv"],
            max_baseline_drift_uv=result["max_baseline_drift_uv"],
            filter_config_json=result["filter_config"],
            branch_results_json=result["branch_results"],
            features_json=result["features"],
            overall_outcome=result["overall_outcome"],
            summary_text=result["summary_text"],
            safety_notice=settings.safety_notice,
            created_at=now,
            updated_at=now,
        )
        db.add(report)
    else:
        report = existing
        report.operating_mode = acq_session.operating_mode
        report.sample_rate_sps = acq_session.sample_rate_sps
        report.duration_seconds = computed_dur
        report.validity_status = acq_session.validity_status
        report.epoch_count = result["epoch_count"]
        report.valid_epoch_count = result["valid_epoch_count"]
        report.valid_epoch_pct = result["valid_epoch_pct"]
        report.mean_snr_db = result["mean_snr_db"]
        report.mean_baseline_drift_uv = result["mean_baseline_drift_uv"]
        report.max_baseline_drift_uv = result["max_baseline_drift_uv"]
        report.filter_config_json = result["filter_config"]
        report.branch_results_json = result["branch_results"]
        report.features_json = result["features"]
        report.overall_outcome = result["overall_outcome"]
        report.summary_text = result["summary_text"]
        report.safety_notice = settings.safety_notice
        report.updated_at = now

    await db.flush()
    await record_audit(
        db,
        action="analyze_full_session",
        resource_type="session_report",
        resource_id=report.id,
        patient_id=acq_session.patient_id,
        purpose=validated_purpose,
        metadata_json={
            "session_id": acq_session.id,
            "epoch_count": result["epoch_count"],
            "valid_epoch_count": result["valid_epoch_count"],
            "overall_outcome": result["overall_outcome"],
        },
    )
    await db.commit()
    await db.refresh(report)
    return await report_to_response(db, report)


@router.post("/sessions/upload-analyze", response_model=SessionReportResponse)
async def upload_and_analyze_session(
    file: Annotated[UploadFile, File()],
    patient_id: Annotated[str, Form()],
    sample_rate_sps: Annotated[float | None, Form()] = None,
    unit: Annotated[str, Form()] = "uv",
    purpose: Annotated[str, Form()] = "clinical_review",
    db: AsyncSession = Depends(get_db),
) -> SessionReportResponse:
    """Upload a 2-channel EOG file (.npz/.csv/.txt/.npy/.edf), store encrypted, and run Stage 2."""
    validated_purpose = validate_purpose(purpose)
    patient = (
        await db.execute(
            select(Patient).where(Patient.id == patient_id, Patient.deleted_at.is_(None))
        )
    ).scalar_one_or_none()
    if patient is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found.")
    if not patient.consent_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Patient has opted out or lacks active consent for analysis.",
        )

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Uploaded file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )

    try:
        parsed = await asyncio.to_thread(
            parse_uploaded_eog_file,
            raw_bytes,
            file.filename or "upload.csv",
            sample_rate_override=sample_rate_sps,
            unit=unit,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    sample_count = len(parsed.h_eog_uv)
    duration_sec = round(float(sample_count) / float(parsed.sample_rate_sps), 3)
    now = utc_now()
    acq_session = AcquisitionSession(
        patient_id=patient.id,
        operating_mode="mode_1_usb_isolated",
        sample_rate_sps=parsed.sample_rate_sps,
        channels_locked=["H-EOG", "V-EOG"],
        safety_checklist_passed=True,
        skin_prep_completed=True,
        self_test_passed=True,
        duration_seconds=duration_sec,
        validity_status=evaluate_session_validity(duration_sec),
        lead_off_ok=True,
        started_at=now,
        ended_at=now,
    )
    db.add(acq_session)
    await db.flush()

    def _serialize_upload() -> str:
        return json.dumps(
            {
                "meta": (
                    f"session={acq_session.id},continuous=true,uploaded=true,"
                    f"file={parsed.original_filename},n={sample_count}"
                ),
                "raw_only": True,
                "h_eog_raw": parsed.h_eog_uv,
                "v_eog_raw": parsed.v_eog_uv,
            }
        )

    raw_payload_ref = await asyncio.to_thread(_serialize_upload)
    db.add(
        BiopotentialEpoch(
            session_id=acq_session.id,
            epoch_index=0,
            sample_rate_sps=parsed.sample_rate_sps,
            sample_count=sample_count,
            snr_db=0.0,
            baseline_drift_uv=0.0,
            impedance_ok=True,
            stage1_noise_ratio=0.0,
            stage2_artifact_flag=False,
            raw_payload_ref=raw_payload_ref,
            denoised_summary={
                "has_waveform": True,
                "raw_only": True,
                "is_continuous_raw": True,
                "analyzed": False,
                "uploaded_file": parsed.original_filename,
                "source_format": parsed.source_format,
                "source_sample_rate_sps": parsed.source_sample_rate_sps,
                "unit_applied": parsed.unit_applied,
            },
        )
    )
    await record_audit(
        db,
        action="upload_eog_file",
        resource_type="acquisition_session",
        resource_id=acq_session.id,
        patient_id=patient.id,
        purpose=validated_purpose,
        metadata_json={
            "filename": parsed.original_filename,
            "format": parsed.source_format,
            "sample_count": sample_count,
            "source_sample_rate_sps": parsed.source_sample_rate_sps,
            "unit_applied": parsed.unit_applied,
        },
    )
    await db.commit()
    await db.refresh(acq_session)
    return await _run_and_persist_full_session_analysis(
        db, acq_session, validated_purpose=validated_purpose
    )


@router.post("/sessions/{session_id}/analyze-full", response_model=SessionReportResponse)
async def analyze_full_session(
    session_id: str,
    purpose: str = Query(default="clinical_review"),
    db: AsyncSession = Depends(get_db),
) -> SessionReportResponse:
    """Decrypt and analyze the entire recorded window, upserting ONE clean SessionReport."""
    validated_purpose = validate_purpose(purpose)
    acq_session = (
        await db.execute(select(AcquisitionSession).where(AcquisitionSession.id == session_id))
    ).scalar_one_or_none()
    if acq_session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
    return await _run_and_persist_full_session_analysis(
        db, acq_session, validated_purpose=validated_purpose
    )


@router.get("/sessions/{session_id}/export")
async def export_session_recording(
    session_id: str,
    format: str = Query(default="csv", pattern="^(csv|json|npz)$"),
    purpose: str = Query(default="clinical_review"),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Export a session's encrypted 2-channel EOG waveform in model-ready CSV, JSON, or NPZ."""
    validated_purpose = validate_purpose(purpose)
    acq_session = (
        await db.execute(select(AcquisitionSession).where(AcquisitionSession.id == session_id))
    ).scalar_one_or_none()
    if acq_session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    patient_code = (
        await db.execute(select(Patient.external_code).where(Patient.id == acq_session.patient_id))
    ).scalar_one_or_none()
    epochs = list(
        (
            await db.execute(
                select(BiopotentialEpoch)
                .where(BiopotentialEpoch.session_id == acq_session.id)
                .order_by(BiopotentialEpoch.epoch_index.asc())
            )
        )
        .scalars()
        .all()
    )

    h_raw: list[float] = []
    v_raw: list[float] = []
    h_den: list[float] = []
    v_den: list[float] = []
    has_denoised_any = False
    for ep in epochs:
        decoded = _decode_epoch_waveform(acq_session.id, ep)
        if decoded is None:
            continue
        hr = [float(x) for x in decoded.get("h_eog_raw", [])]
        vr = [float(x) for x in decoded.get("v_eog_raw", [])]
        ep_raw_only = bool(ep.denoised_summary.get("raw_only", False)) or bool(decoded.get("raw_only", False))
        if ep_raw_only:
            hd = hr
            vd = vr
        else:
            hd = [float(x) for x in decoded.get("h_eog_denoised", hr)]
            vd = [float(x) for x in decoded.get("v_eog_denoised", vr)]
            has_denoised_any = True
        if len(hr) == len(vr) and hr:
            h_raw.extend(hr)
            v_raw.extend(vr)
            h_den.extend(hd)
            v_den.extend(vd)

    if not h_raw:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No decrypted waveform samples available for export in this session.",
        )

    await record_audit(
        db,
        action=f"export_recording_{format}",
        resource_type="acquisition_session",
        resource_id=acq_session.id,
        patient_id=acq_session.patient_id,
        purpose=validated_purpose,
        metadata_json={"sample_count": len(h_raw), "format": format},
    )
    await db.commit()

    sps = acq_session.sample_rate_sps
    safe_code = (patient_code or acq_session.patient_id[:8]).replace(" ", "_")
    filename_base = f"eog_{safe_code}_{acq_session.id[:8]}_{sps}sps"
    metadata = {
        "patient_id": acq_session.patient_id,
        "patient_external_code": patient_code,
        "session_id": acq_session.id,
        "sample_rate_sps": sps,
        "channels": ["H-EOG", "V-EOG"],
        "shape": [2, len(h_raw)],
        "dtype": "float32",
        "operating_mode": acq_session.operating_mode,
        "validity_status": acq_session.validity_status,
        "safety_note": "TI ADS1299EEGFE-PDK + MMB0 evaluation kit output — non-diagnostic.",
    }

    if format == "csv":
        buf = io.StringIO()
        buf.write(f"# patient_id={acq_session.patient_id}, patient_code={patient_code}\n")
        buf.write(f"# session_id={acq_session.id}, sample_rate_sps={sps}, channels=H-EOG,V-EOG\n")
        buf.write("sample_index,timestamp_ms,h_eog_uv,v_eog_uv\n")
        step_ms = 1000.0 / float(sps)
        for idx, (hv, vv) in enumerate(zip(h_raw, v_raw, strict=True)):
            buf.write(f"{idx},{idx * step_ms:.3f},{hv:.4f},{vv:.4f}\n")
        return Response(
            content=buf.getvalue().encode("utf-8"),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename_base}.csv"'},
        )

    if format == "json":
        payload = {
            "metadata": {**metadata, "has_denoised": has_denoised_any},
            "shape": [2, len(h_raw)],
            "dtype": "float32",
            "data": [h_raw, v_raw],
            "denoised_data": [h_den, v_den] if has_denoised_any else [],
        }
        return Response(
            content=json.dumps(payload).encode("utf-8"),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename_base}.json"'},
        )

    # format == "npz": compressed (2, T) float32 tensor archive ready for TwoStageDenoiser/EEGNet.
    raw_tensor = np.asarray([h_raw, v_raw], dtype=np.float32)
    den_tensor = np.asarray([h_den, v_den], dtype=np.float32)
    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        signal=raw_tensor,
        denoised=den_tensor,
        has_denoised=np.bool_(has_denoised_any),
        sample_rate_sps=np.int32(sps),
        metadata_json=np.array(json.dumps({**metadata, "has_denoised": has_denoised_any})),
    )
    npz_buf.seek(0)
    return StreamingResponse(
        npz_buf,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename_base}.npz"'},
    )


@router.post("/sessions/{session_id}/complete", response_model=SessionResponse)
async def complete_session(
    session_id: str,
    payload: SessionCompleteRequest,
    db: AsyncSession = Depends(get_db),
) -> SessionResponse:
    """Finalize session and enforce the 1-4 minute clinical validity window."""
    validated_purpose = validate_purpose(payload.purpose)
    acq_session = (
        await db.execute(select(AcquisitionSession).where(AcquisitionSession.id == session_id))
    ).scalar_one_or_none()
    if acq_session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    ended_at = utc_now()
    if payload.duration_seconds is not None:
        duration_s = float(payload.duration_seconds)
    else:
        started = acq_session.started_at
        if started.tzinfo is None:
            duration_s = max(0.0, (ended_at.replace(tzinfo=None) - started).total_seconds())
        else:
            duration_s = max(0.0, (ended_at - started).total_seconds())

    validity = evaluate_session_validity(duration_s)
    acq_session.ended_at = ended_at
    acq_session.duration_seconds = round(duration_s, 3)
    acq_session.validity_status = validity
    acq_session.lead_off_ok = payload.lead_off_ok

    await record_audit(
        db,
        action="complete_session",
        resource_type="acquisition_session",
        resource_id=acq_session.id,
        patient_id=acq_session.patient_id,
        purpose=validated_purpose,
        metadata_json={"duration_seconds": acq_session.duration_seconds, "validity_status": validity},
    )
    await db.commit()
    await db.refresh(acq_session)
    return await _to_response(db, acq_session)
