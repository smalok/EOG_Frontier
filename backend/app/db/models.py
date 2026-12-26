"""ORM models for EOG Frontier longitudinal clinical records and privacy audit trail."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, new_uuid, utc_now


class Patient(Base):
    """Pseudonymized patient profile."""

    __tablename__ = "patients"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    external_code: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    birth_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    consent_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    consents: Mapped[list[ConsentRecord]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )
    sessions: Mapped[list[AcquisitionSession]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )
    alerts: Mapped[list[ClinicalAlert]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )
    reports: Mapped[list[SessionReport]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )


class ConsentRecord(Base):
    """Biometric consent record enforcing contextual integrity prohibitions."""

    __tablename__ = "consent_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    patient_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patients.id", ondelete="CASCADE"), index=True, nullable=False
    )
    scope: Mapped[str] = mapped_column(String(64), default="primary_screening_only", nullable=False)
    secondary_use_prohibited: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    auxiliary_use_prohibited: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    granted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    operator_id: Mapped[str] = mapped_column(String(64), default="system", nullable=False)

    patient: Mapped[Patient] = relationship(back_populates="consents")


class AcquisitionSession(Base):
    """Locked 2-channel EOG acquisition session metadata."""

    __tablename__ = "acquisition_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    patient_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patients.id", ondelete="CASCADE"), index=True, nullable=False
    )
    operating_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    sample_rate_sps: Mapped[int] = mapped_column(Integer, default=250, nullable=False)
    channels_locked: Mapped[list[str]] = mapped_column(
        JSON, default=lambda: ["H-EOG", "V-EOG"], nullable=False
    )
    safety_checklist_passed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    skin_prep_completed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    self_test_passed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    validity_status: Mapped[str] = mapped_column(String(24), default="pending", nullable=False)
    lead_off_ok: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    patient: Mapped[Patient] = relationship(back_populates="sessions")
    epochs: Mapped[list[BiopotentialEpoch]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    inferences: Mapped[list[InferenceResult]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    report: Mapped[SessionReport | None] = relationship(
        back_populates="session", uselist=False, cascade="all, delete-orphan"
    )


class BiopotentialEpoch(Base):
    """Captured EOG epoch quality metrics and encrypted payload reference."""

    __tablename__ = "biopotential_epochs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("acquisition_sessions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    epoch_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    sample_rate_sps: Mapped[int] = mapped_column(Integer, default=250, nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    snr_db: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_drift_uv: Mapped[float] = mapped_column(Float, nullable=False)
    impedance_ok: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    stage1_noise_ratio: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    stage2_artifact_flag: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    raw_payload_ref: Mapped[str] = mapped_column(Text, nullable=False)
    denoised_summary: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    session: Mapped[AcquisitionSession] = relationship(back_populates="epochs")
    inferences: Mapped[list[InferenceResult]] = relationship(
        back_populates="epoch", cascade="all, delete-orphan"
    )


class InferenceResult(Base):
    """Per-disease Gate 1 inference output from one of the 4 parallel branches."""

    __tablename__ = "inference_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    epoch_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("biopotential_epochs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("acquisition_sessions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    disease: Mapped[str] = mapped_column(String(8), index=True, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), default="scaffold-v0.1", nullable=False)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    threshold_initial: Mapped[float] = mapped_column(Float, nullable=False)
    threshold_high: Mapped[float] = mapped_column(Float, nullable=False)
    threshold_confirm: Mapped[float] = mapped_column(Float, nullable=False)
    saliency_weights: Mapped[list[float]] = mapped_column(JSON, default=list, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    device: Mapped[str] = mapped_column(String(16), default="cpu", nullable=False)
    gate1_status: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    epoch: Mapped[BiopotentialEpoch] = relationship(back_populates="inferences")
    session: Mapped[AcquisitionSession] = relationship(back_populates="inferences")
    verification_audit: Mapped[VerificationAudit | None] = relationship(
        back_populates="inference_result", uselist=False, cascade="all, delete-orphan"
    )


class VerificationAudit(Base):
    """Gate 2 three-part automated clinical verification audit."""

    __tablename__ = "verification_audits"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    inference_result_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("inference_results.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False,
    )
    subsequent_epoch_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("biopotential_epochs.id", ondelete="SET NULL"), nullable=True
    )
    quality_audit_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    temporal_consistency_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    saliency_focus_score: Mapped[float] = mapped_column(Float, nullable=False)
    re_inference_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    re_inference_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    outcome: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    reprep_recommended: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    reasons: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    audited_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    inference_result: Mapped[InferenceResult] = relationship(back_populates="verification_audit")
    alert: Mapped[ClinicalAlert | None] = relationship(
        back_populates="verification_audit", uselist=False, cascade="all, delete-orphan"
    )


class ClinicalAlert(Base):
    """Escalated or suppressed clinical alert linked to a Gate 2 audit."""

    __tablename__ = "clinical_alerts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    patient_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patients.id", ondelete="CASCADE"), index=True, nullable=False
    )
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("acquisition_sessions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    verification_audit_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("verification_audits.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False,
    )
    disease: Mapped[str] = mapped_column(String(8), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    probability_initial: Mapped[float] = mapped_column(Float, nullable=False)
    probability_confirmed: Mapped[float | None] = mapped_column(Float, nullable=True)
    saliency_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    chatbot_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    clinician_outcome: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    patient: Mapped[Patient] = relationship(back_populates="alerts")
    verification_audit: Mapped[VerificationAudit] = relationship(back_populates="alert")


class AuditLog(Base):
    """Immutable contextual-integrity access and deletion audit log."""

    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    actor_id: Mapped[str] = mapped_column(String(64), default="system", nullable=False)
    actor_role: Mapped[str] = mapped_column(String(32), default="clinician", nullable=False)
    action: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    patient_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    purpose: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class ModelDriftMetric(Base):
    """Post-deployment drift, SNR, and clinician-agreement monitoring snapshot."""

    __tablename__ = "model_drift_metrics"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    disease: Mapped[str] = mapped_column(String(8), index=True, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), default="scaffold-v0.1", nullable=False)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    mean_snr_db: Mapped[float] = mapped_column(Float, nullable=False)
    mean_probability: Mapped[float] = mapped_column(Float, nullable=False)
    drift_psi: Mapped[float] = mapped_column(Float, nullable=False)
    clinician_agreement_rate: Mapped[float] = mapped_column(Float, nullable=False)
    alert_triggered: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class SessionReport(Base):
    """Single clean full-session clinical summary report (upserted per analyzed session)."""

    __tablename__ = "session_reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("acquisition_sessions.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False,
    )
    patient_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patients.id", ondelete="CASCADE"), index=True, nullable=False
    )
    operating_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    sample_rate_sps: Mapped[int] = mapped_column(Integer, default=250, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    validity_status: Mapped[str] = mapped_column(String(24), default="pending", nullable=False)
    epoch_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    valid_epoch_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    valid_epoch_pct: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    mean_snr_db: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    mean_baseline_drift_uv: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    max_baseline_drift_uv: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    filter_config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    branch_results_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    features_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    overall_outcome: Mapped[str] = mapped_column(String(24), default="routine", nullable=False)
    summary_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    clinician_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    clinician_outcome: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    safety_notice: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    session: Mapped[AcquisitionSession] = relationship(back_populates="report")
    patient: Mapped[Patient] = relationship(back_populates="reports")
