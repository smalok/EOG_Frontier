"""Pydantic v2 domain contracts matching docs/API.md."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    field_validator,
)

from app.db.base import ensure_utc


def _serialize_utc_z(dt: datetime) -> str:
    return ensure_utc(dt).isoformat().replace("+00:00", "Z")


UtcDateTime = Annotated[
    datetime,
    AfterValidator(ensure_utc),
    PlainSerializer(_serialize_utc_z, return_type=str, when_used="json"),
]

DiseaseCode = Literal["PD", "AD", "MS", "ALS"]
OperatingMode = Literal["mode_1_usb_isolated", "mode_2_battery_wireless"]
ValidityStatus = Literal["pending", "valid", "too_short", "too_long"]
AlertOutcome = Literal["confirmed", "suppressed", "downgraded"]


class ErrorResponse(BaseModel):
    detail: str
    code: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    environment: str
    db_dialect: str
    db_using_fallback: bool
    ml_device: str
    default_sample_rate_sps: int
    allow_bench_500sps: bool
    encryption_algorithm: str
    encryption_key_source: str
    kms_backed: bool
    encrypted_at_rest: bool = False
    is_untrained_scaffold: bool
    has_non_clinical_baseline: bool = True
    branch_validation_statuses: dict[str, str] = Field(default_factory=dict)
    branch_model_versions: dict[str, str] = Field(default_factory=dict)
    prefilter_config: dict[str, Any] = Field(default_factory=dict)
    safety_notice: str


class PrivacyStatusResponse(BaseModel):
    algorithm: str
    key_bits: int
    envelope_version: str
    key_source: str
    kms_backed: bool
    encrypted_at_rest: bool = False
    secondary_use_prohibited: bool = True
    auxiliary_use_prohibited: bool = True
    audit_logging_enabled: bool = True


class ConsentCreateRequest(BaseModel):
    scope: str = "primary_screening_only"
    secondary_use_prohibited: bool = True
    auxiliary_use_prohibited: bool = True
    operator_id: str = Field(default="operator", min_length=1, max_length=64)
    purpose: str = "privacy_admin"


class ConsentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    patient_id: str
    scope: str
    secondary_use_prohibited: bool
    auxiliary_use_prohibited: bool
    granted_at: UtcDateTime
    revoked_at: UtcDateTime | None
    operator_id: str


class PatientCreateRequest(BaseModel):
    external_code: str = Field(min_length=2, max_length=64)
    display_name: str = Field(min_length=1, max_length=120)
    birth_year: int | None = Field(default=None, ge=1900, le=2026)
    operator_id: str = Field(default="operator", min_length=1, max_length=64)
    purpose: str = "primary_screening"
    secondary_use_prohibited: bool = True
    auxiliary_use_prohibited: bool = True


class PatientResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    external_code: str
    display_name: str
    birth_year: int | None
    consent_active: bool
    deleted_at: UtcDateTime | None
    created_at: UtcDateTime
    consents: list[ConsentResponse] = Field(default_factory=list)


class PatientDeleteResponse(BaseModel):
    deleted: bool
    patient_id: str
    pseudonym_receipt: str
    deleted_counts: dict[str, int]
    message: str


class AuditLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    actor_id: str
    actor_role: str
    action: str
    resource_type: str
    resource_id: str | None
    patient_id: str | None
    purpose: str
    metadata_json: dict[str, Any]
    created_at: UtcDateTime


class SessionCreateRequest(BaseModel):
    patient_id: str = Field(min_length=1, max_length=36)
    operating_mode: OperatingMode
    sample_rate_sps: int = Field(default=250, ge=125, le=2000)
    channels_locked: list[str] = Field(default_factory=lambda: ["H-EOG", "V-EOG"])
    safety_checklist_passed: bool = True
    skin_prep_completed: bool = True
    self_test_passed: bool = True
    lead_off_ok: bool = True
    purpose: str = "primary_screening"

    @field_validator("sample_rate_sps")
    @classmethod
    def check_sample_rate_lock(cls, value: int) -> int:
        from app.core.config import enforce_sample_rate

        return enforce_sample_rate(value)

    @field_validator("channels_locked")
    @classmethod
    def enforce_two_channel_eog_lock(cls, value: list[str]) -> list[str]:
        normalized = [ch.strip().upper() for ch in value]
        if normalized != ["H-EOG", "V-EOG"]:
            raise ValueError("Production EOG screening must lock strictly to ['H-EOG', 'V-EOG'].")
        return ["H-EOG", "V-EOG"]


class SessionCompleteRequest(BaseModel):
    duration_seconds: float | None = Field(default=None, ge=0.0, le=86400.0)
    lead_off_ok: bool = True
    purpose: str = "primary_screening"


class SessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    patient_id: str
    patient_external_code: str | None = None
    patient_display_name: str | None = None
    operating_mode: str
    sample_rate_sps: int
    channels_locked: list[str]
    safety_checklist_passed: bool
    skin_prep_completed: bool
    self_test_passed: bool
    duration_seconds: float | None
    validity_status: str
    lead_off_ok: bool
    started_at: UtcDateTime
    ended_at: UtcDateTime | None
    epoch_count: int = 0
    total_samples: int = 0
    is_raw_only: bool = False
    mean_snr_db: float | None = None
    max_baseline_drift_uv: float | None = None
    has_exportable_waveform: bool = False


class SessionBulkDeleteRequest(BaseModel):
    session_ids: list[str] = Field(min_length=1, max_length=200)
    purpose: str = "privacy_admin"


class SessionDeleteResponse(BaseModel):
    deleted: bool
    deleted_session_ids: list[str]
    not_found_ids: list[str] = Field(default_factory=list)
    deleted_counts: dict[str, int]
    message: str


class AnalyzeEpochRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=36)
    h_eog_uv: list[float] = Field(min_length=64, max_length=8000)
    v_eog_uv: list[float] = Field(min_length=64, max_length=8000)
    sample_rate_sps: int = Field(default=250, ge=125, le=2000)
    lead_off_ok: bool = True
    epoch_index: int = Field(default=0, ge=0)
    subsequent_h_eog_uv: list[float] | None = Field(default=None, min_length=64, max_length=8000)
    subsequent_v_eog_uv: list[float] | None = Field(default=None, min_length=64, max_length=8000)
    subsequent_lead_off_ok: bool = True
    purpose: str = "primary_screening"

    @field_validator("sample_rate_sps")
    @classmethod
    def check_sample_rate_lock(cls, value: int) -> int:
        from app.core.config import enforce_sample_rate

        return enforce_sample_rate(value)


class BranchPredictionSchema(BaseModel):
    inference_result_id: str
    disease: DiseaseCode
    model_version: str
    probability: float
    threshold_initial: float
    threshold_high: float
    threshold_confirm: float
    saliency_weights: list[float]
    latency_ms: float
    device: str
    gate1_status: str
    is_untrained_scaffold: bool
    validation_status: str | None = None
    verification: dict[str, Any] | None = None


class AnalyzeEpochResponse(BaseModel):
    epoch_id: str
    session_id: str
    sample_rate_sps: int
    sample_count: int
    snr_db: float
    baseline_drift_uv: float
    impedance_ok: bool
    stage1_noise_ratio: float
    stage2_artifact_flag: bool
    h_eog_denoised: list[float]
    v_eog_denoised: list[float]
    h_eog_rectified: list[float]
    v_eog_rectified: list[float]
    branches: dict[str, BranchPredictionSchema]
    total_latency_ms: float
    device: str
    is_untrained_scaffold: bool
    safety_notice: str


class VerifyAlertRequest(BaseModel):
    inference_result_id: str = Field(min_length=1, max_length=36)
    subsequent_h_eog_uv: list[float] = Field(min_length=64, max_length=8000)
    subsequent_v_eog_uv: list[float] = Field(min_length=64, max_length=8000)
    sample_rate_sps: int = Field(default=250, ge=125, le=2000)
    lead_off_ok: bool = True
    purpose: str = "clinical_review"

    @field_validator("sample_rate_sps")
    @classmethod
    def check_sample_rate_lock(cls, value: int) -> int:
        from app.core.config import enforce_sample_rate

        return enforce_sample_rate(value)


class VerificationAuditResponse(BaseModel):
    id: str
    inference_result_id: str
    subsequent_epoch_id: str | None
    quality_audit_passed: bool
    temporal_consistency_passed: bool
    saliency_focus_score: float
    re_inference_probability: float | None
    re_inference_passed: bool
    outcome: AlertOutcome
    reprep_recommended: bool
    reasons: list[str]
    audited_at: UtcDateTime
    alert_id: str | None = None
    chatbot_summary: str | None = None


class EmgFatigueRequest(BaseModel):
    raw_emg_uv: list[float] = Field(min_length=32, max_length=16000)
    sample_rate_sps: int = Field(default=250, ge=125, le=4000)


class EmgFatigueResponse(BaseModel):
    sample_rate_sps: int
    sample_count: int
    mav: float
    rms: float
    zcr: float
    mnf_hz: float
    mdf_hz: float
    psd_peak_hz: list[float]
    rectified_preview: list[float]
    fatigue_note: str


class AlertResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    patient_id: str
    patient_external_code: str | None = None
    session_id: str
    verification_audit_id: str
    disease: str
    severity: str
    outcome: str = "suppressed"
    probability_initial: float
    probability_confirmed: float | None
    snr_db: float = 0.0
    baseline_drift_uv: float = 0.0
    saliency_focus_score: float = 0.0
    saliency_peak_range: list[int] = Field(default_factory=lambda: [0, 0])
    reprep_recommended: bool = False
    reasons: list[str] = Field(default_factory=list)
    saliency_summary: str
    chatbot_message: str
    clinician_outcome: str | None
    reviewed_by: str | None
    reviewed_at: UtcDateTime | None
    created_at: UtcDateTime


class RecordingEpochDetail(BaseModel):
    epoch_id: str
    epoch_index: int
    sample_rate_sps: int
    sample_count: int
    snr_db: float
    baseline_drift_uv: float
    impedance_ok: bool
    stage1_noise_ratio: float
    stage2_artifact_flag: bool
    h_eog_raw: list[float]
    v_eog_raw: list[float]
    h_eog_denoised: list[float]
    v_eog_denoised: list[float]
    has_waveform: bool
    is_raw_only: bool = False


class RecordingAnalysisResponse(BaseModel):
    session_id: str
    patient_id: str
    patient_external_code: str | None
    sample_rate_sps: int
    duration_seconds: float | None
    validity_status: str
    lead_off_ok: bool
    mean_snr_db: float
    max_baseline_drift_uv: float
    epochs: list[RecordingEpochDetail]
    branches: dict[str, BranchPredictionSchema]
    saliency_peak_range: list[int]
    overall_verification_outcome: str
    is_untrained_scaffold: bool
    has_non_clinical_baseline: bool = True
    safety_notice: str


class AlertReviewRequest(BaseModel):
    clinician_outcome: str = Field(min_length=2, max_length=64)
    reviewed_by: str = Field(min_length=2, max_length=64)
    purpose: str = "clinical_review"


class ChatbotExplainRequest(BaseModel):
    alert_id: str = Field(min_length=1, max_length=36)
    patient_question: str | None = Field(default=None, max_length=400)
    purpose: str = "clinical_review"


class ChatbotExplainResponse(BaseModel):
    alert_id: str
    disease: str
    severity: str
    headline: str
    plain_language_explanation: str
    next_steps: list[str]
    reassurance_note: str
    saliency_evidence: str
    is_non_diagnostic: bool = True


class DriftMetricResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    disease: str
    model_version: str
    window_start: UtcDateTime
    window_end: UtcDateTime
    mean_snr_db: float
    mean_probability: float
    drift_psi: float
    clinician_agreement_rate: float
    alert_triggered: bool


class DecodeFrameRequest(BaseModel):
    hex_frame: str | None = Field(default=None, max_length=256)
    base64_frame: str | None = Field(default=None, max_length=256)
    sample_rate_sps: int = Field(default=250, ge=125, le=2000)
    gain: int = Field(default=12, ge=1, le=24)
    vref_volts: float = Field(default=4.5, gt=0.0, le=5.0)

    @field_validator("sample_rate_sps")
    @classmethod
    def check_sample_rate_lock(cls, value: int) -> int:
        from app.core.config import enforce_sample_rate

        return enforce_sample_rate(value)


class DecodeFrameResponse(BaseModel):
    status_word_hex: str
    lead_off_p_mask: int
    lead_off_n_mask: int
    lead_off_ok: bool
    raw_counts: list[int]
    channels_uv: list[float]
    h_eog_uv: float
    v_eog_uv: float
    sample_rate_sps: int
    byte_length: int


class SessionReportBranchResult(BaseModel):
    disease: DiseaseCode
    probability: float | None = None
    confidence_score: float
    epoch_std: float
    epoch_min: float | None = None
    epoch_max: float | None = None
    epoch_agreement_pct: float = 0.0
    fold_prob_std: float = 0.0
    abstained: bool = False
    threshold_initial: float
    threshold_confirm: float
    threshold_high: float
    decision: str
    gate2_status: str
    reprep_recommended: bool = False
    reasons: list[str] = Field(default_factory=list)
    saliency_peak_range: list[int] = Field(default_factory=lambda: [0, 0])
    saliency_focus_score: float = 0.0
    model_version: str
    validation_status: str
    is_untrained_scaffold: bool
    device: str = "onnx-rt"
    latency_ms: float = 0.0


class EogFeaturesSchema(BaseModel):
    h_eog_pp_uv: float
    v_eog_pp_uv: float
    h_eog_rms_uv: float
    v_eog_rms_uv: float
    blink_count: int
    blink_rate_per_min: float
    saccade_count: int
    saccade_mean_peak_velocity_uv_s: float
    saccade_mean_amplitude_uv: float
    mean_snr_db: float
    mean_baseline_drift_uv: float
    valid_epoch_pct: float
    sample_rate_sps: int
    filter_bandpass_hz: list[float]
    notch_hz: int | None
    total_samples: int
    duration_seconds: float


class SessionReportResponse(BaseModel):
    id: str
    session_id: str
    patient_id: str
    patient_external_code: str | None = None
    patient_display_name: str | None = None
    operating_mode: str
    sample_rate_sps: int
    duration_seconds: float
    validity_status: str
    epoch_count: int
    valid_epoch_count: int
    valid_epoch_pct: float
    mean_snr_db: float
    mean_baseline_drift_uv: float
    max_baseline_drift_uv: float
    filter_config: dict[str, Any] = Field(default_factory=dict)
    branch_results: dict[str, SessionReportBranchResult] = Field(default_factory=dict)
    features: EogFeaturesSchema
    overall_outcome: str
    summary_text: str
    clinician_notes: str | None = None
    clinician_outcome: str | None = None
    reviewed_by: str | None = None
    reviewed_at: UtcDateTime | None = None
    safety_notice: str
    created_at: UtcDateTime
    updated_at: UtcDateTime


class SessionReportReviewRequest(BaseModel):
    clinician_outcome: str = Field(min_length=2, max_length=64)
    reviewed_by: str = Field(default="clinician-web", min_length=2, max_length=64)
    clinician_notes: str | None = Field(default=None, max_length=2000)
    purpose: str = "clinical_review"
