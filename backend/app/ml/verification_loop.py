"""Mandatory Two-Stage Clinical Verification Loop (Gate 1 -> Gate 2 Audit).

Clinical safety invariant: a single inference pass may NEVER emit
``outcome="confirmed"``. Confirmation requires Gate 1 threshold exceedance AND
all three Gate 2 audits (quality/artifact re-audit, temporal consistency &
saliency concentration, and subsequent re-inference confirmation).
"""

from __future__ import annotations

from dataclasses import dataclass

from .ensemble import BranchPrediction
from .signal_quality import SignalQualityReport


def _peak_saliency_range(weights: list[float], window: int = 3) -> tuple[int, int]:
    """Locate the highest-weight contiguous attention window ``(start, end)``."""
    n = len(weights)
    if n == 0:
        return (0, 0)
    span = min(max(window, 1), n)
    best_start = 0
    best_sum = -1.0
    for idx in range(0, n - span + 1):
        curr_sum = sum(weights[idx : idx + span])
        if curr_sum > best_sum:
            best_sum = curr_sum
            best_start = idx
    return (best_start, best_start + span - 1)


@dataclass(frozen=True, slots=True)
class VerificationDecision:
    """Immutable audit decision emitted by the two-stage verification loop."""

    disease: str
    gate1_status: str
    outcome: str
    probability_initial: float
    probability_confirmed: float | None
    quality_audit_passed: bool
    temporal_consistency_passed: bool
    re_inference_passed: bool
    saliency_focus_score: float
    saliency_peak_range: tuple[int, int]
    reprep_recommended: bool
    reasons: list[str]


class TwoStageVerificationEngine:
    """Enforces Gate 1 provisional hold and Gate 2 three-part automated audit."""

    def __init__(self, min_saliency_focus: float = 0.05) -> None:
        self.min_saliency_focus = float(min_saliency_focus)

    def evaluate(
        self,
        branch_pred: BranchPrediction,
        initial_quality: SignalQualityReport,
        subsequent_pred: BranchPrediction | None = None,
        subsequent_quality: SignalQualityReport | None = None,
    ) -> VerificationDecision:
        """Evaluate Gate 1 and (when subsequent data exists) Gate 2 audits."""
        initial_peak = _peak_saliency_range(branch_pred.saliency_weights)

        if branch_pred.probability < branch_pred.threshold_initial:
            return VerificationDecision(
                disease=branch_pred.disease,
                gate1_status="routine",
                outcome="routine",
                probability_initial=branch_pred.probability,
                probability_confirmed=None,
                quality_audit_passed=initial_quality.passed,
                temporal_consistency_passed=False,
                re_inference_passed=False,
                saliency_focus_score=branch_pred.saliency_focus_score,
                saliency_peak_range=initial_peak,
                reprep_recommended=not initial_quality.passed,
                reasons=["Gate 1 probability below initial screening threshold."],
            )

        # Gate 1 exceeded: hold as provisional_alert until a subsequent epoch is audited.
        if subsequent_pred is None or subsequent_quality is None:
            return VerificationDecision(
                disease=branch_pred.disease,
                gate1_status="provisional_alert",
                outcome="provisional_alert",
                probability_initial=branch_pred.probability,
                probability_confirmed=None,
                quality_audit_passed=initial_quality.passed,
                temporal_consistency_passed=False,
                re_inference_passed=False,
                saliency_focus_score=branch_pred.saliency_focus_score,
                saliency_peak_range=initial_peak,
                reprep_recommended=not initial_quality.passed,
                reasons=[
                    "Gate 1 threshold exceeded; held as provisional_alert pending Gate 2 "
                    "re-audit on a subsequent epoch."
                ],
            )

        reasons: list[str] = []

        # Audit 1: Signal quality, lead-off, and artifact re-audit on BOTH epochs.
        initial_ok = (
            initial_quality.passed
            and initial_quality.lead_off_ok
            and initial_quality.impedance_ok
            and (not initial_quality.stage2_artifact_flag)
        )
        subsequent_ok = (
            subsequent_quality.passed
            and subsequent_quality.lead_off_ok
            and subsequent_quality.impedance_ok
            and (not subsequent_quality.stage2_artifact_flag)
        )
        quality_audit_passed = initial_ok and subsequent_ok
        if not initial_ok:
            reasons.extend(f"Initial epoch quality fault: {r}" for r in initial_quality.reasons)
            if not initial_quality.reasons:
                reasons.append("Initial epoch failed quality/impedance re-audit.")
        if not subsequent_ok:
            reasons.extend(
                f"Subsequent epoch quality fault: {r}" for r in subsequent_quality.reasons
            )
            if not subsequent_quality.reasons:
                reasons.append("Subsequent epoch failed quality/impedance re-audit.")

        # Audit 2: Temporal consistency & additive attention saliency focus.
        same_disease = subsequent_pred.disease == branch_pred.disease
        focus_ok = subsequent_pred.saliency_focus_score >= self.min_saliency_focus
        temporal_consistency_passed = same_disease and focus_ok
        if not same_disease:
            reasons.append(
                f"Disease mismatch between Gate 1 ({branch_pred.disease}) and "
                f"Gate 2 ({subsequent_pred.disease})."
            )
        if not focus_ok:
            reasons.append(
                f"Attention saliency focus ({subsequent_pred.saliency_focus_score:.4f}) below "
                f"minimum ({self.min_saliency_focus:.4f})."
            )

        # Audit 3: Confirmation re-inference probability check.
        re_inference_passed = subsequent_pred.probability >= branch_pred.threshold_confirm
        if not re_inference_passed:
            reasons.append(
                f"Subsequent probability ({subsequent_pred.probability:.4f}) below confirm "
                f"threshold ({branch_pred.threshold_confirm:.4f})."
            )

        confirmed_peak = _peak_saliency_range(subsequent_pred.saliency_weights)

        if quality_audit_passed and temporal_consistency_passed and re_inference_passed:
            outcome = "confirmed"
            reprep_recommended = False
            reasons.append("All Gate 2 audits passed; alert confirmed for clinician review.")
        elif not quality_audit_passed:
            outcome = "suppressed"
            reprep_recommended = True
            reasons.append("Alert suppressed due to signal quality/artifact failure; re-prep skin.")
        else:
            outcome = "downgraded"
            reprep_recommended = False
            reasons.append("Alert downgraded after Gate 2 temporal or re-inference audit.")

        return VerificationDecision(
            disease=branch_pred.disease,
            gate1_status="provisional_alert",
            outcome=outcome,
            probability_initial=branch_pred.probability,
            probability_confirmed=subsequent_pred.probability,
            quality_audit_passed=quality_audit_passed,
            temporal_consistency_passed=temporal_consistency_passed,
            re_inference_passed=re_inference_passed,
            saliency_focus_score=subsequent_pred.saliency_focus_score,
            saliency_peak_range=confirmed_peak,
            reprep_recommended=reprep_recommended,
            reasons=reasons,
        )
