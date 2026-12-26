"""Plain-language, non-alarmist patient guidance generator grounded in Gate 2 audits."""

from __future__ import annotations

from dataclasses import dataclass

from .verification_loop import VerificationDecision

_STANDARD_DISCLAIMER: str = (
    "This output comes from a non-clinical prototype screening model and is not a "
    "medical diagnosis. The ADS1299EEGFE-PDK + MMB0 evaluation hardware is not "
    "IEC 60601-1 certified. Please consult a qualified clinician for evaluation."
)

_DISEASE_LABELS: dict[str, str] = {
    "PD": "Parkinson's-related oculomotor pattern",
    "AD": "Alzheimer's-related oculomotor pattern",
    "MS": "Multiple sclerosis-related oculomotor pattern",
    "ALS": "ALS-related oculomotor pattern",
}


@dataclass(frozen=True, slots=True)
class ChatbotGuidance:
    """Structured plain-language explanation paired with safety disclaimer."""

    summary: str
    disclaimer: str
    next_steps: list[str]
    saliency_evidence: str
    grounded_in_confirmed_alert: bool


class PlainLanguageChatbot:
    """Generates calm, non-diagnostic explanations strictly from verification state."""

    def explain(
        self,
        decision: VerificationDecision,
        patient_context: str | None = None,
    ) -> ChatbotGuidance:
        """Translate a ``VerificationDecision`` into plain-language next steps."""
        label = _DISEASE_LABELS.get(decision.disease, f"{decision.disease} screening pattern")
        start_idx, end_idx = decision.saliency_peak_range
        saliency_evidence = (
            f"Attention weights concentrated most strongly across window steps "
            f"{start_idx}-{end_idx} (focus score {decision.saliency_focus_score:.3f})."
        )
        context_suffix = (
            f" Context noted: {patient_context.strip()}."
            if patient_context and patient_context.strip()
            else ""
        )

        if decision.outcome == "confirmed":
            return ChatbotGuidance(
                summary=(
                    f"Two consecutive signal checks showed a repeatable {label} worth "
                    f"reviewing with a healthcare professional. This screening result does "
                    f"not confirm any condition.{context_suffix}"
                ),
                disclaimer=_STANDARD_DISCLAIMER,
                next_steps=[
                    "Share this screening summary and waveform record with a clinician.",
                    "Avoid drawing diagnostic conclusions from this screening result alone.",
                    "Plan a formal clinical neurological and eye-movement assessment.",
                ],
                saliency_evidence=saliency_evidence,
                grounded_in_confirmed_alert=True,
            )

        if decision.outcome == "suppressed":
            return ChatbotGuidance(
                summary=(
                    "A preliminary signal flag could not be confirmed because signal quality "
                    "or movement/blink artifacts affected the recording. No alert was escalated."
                    f"{context_suffix}"
                ),
                disclaimer=_STANDARD_DISCLAIMER,
                next_steps=[
                    "Check electrode contact and gently clean/re-prepare the skin before retrying.",
                    "Ask the participant to minimize jaw clenching and head motion during capture.",
                    "Run a fresh ADS1299 internal 1 Hz square-wave self-test if noise persists.",
                ],
                saliency_evidence=saliency_evidence,
                grounded_in_confirmed_alert=False,
            )

        if decision.outcome == "provisional_alert":
            return ChatbotGuidance(
                summary=(
                    f"An initial check noticed a signal variation for the {label}, so it is "
                    "being held until a second clean epoch can be audited. No clinician alert "
                    f"has been raised.{context_suffix}"
                ),
                disclaimer=_STANDARD_DISCLAIMER,
                next_steps=[
                    "Keep recording steady to complete the second-stage verification check.",
                    "Do not interpret a single-pass reading as a clinical finding.",
                ],
                saliency_evidence=saliency_evidence,
                grounded_in_confirmed_alert=False,
            )

        if decision.outcome == "downgraded":
            return ChatbotGuidance(
                summary=(
                    f"A follow-up check did not repeat the initial {label} reading consistently "
                    f"enough to raise an alert.{context_suffix}"
                ),
                disclaimer=_STANDARD_DISCLAIMER,
                next_steps=[
                    "Continue routine monitoring per the local screening schedule.",
                    "Repeat the recording only if symptoms or clinician guidance indicate.",
                ],
                saliency_evidence=saliency_evidence,
                grounded_in_confirmed_alert=False,
            )

        return ChatbotGuidance(
            summary=(
                f"This screening segment for the {label} remained within the routine range "
                f"and did not trigger any follow-up alert.{context_suffix}"
            ),
            disclaimer=_STANDARD_DISCLAIMER,
            next_steps=[
                "Continue routine telehealth check-ins as scheduled.",
                "Contact a clinician if new symptoms or concerns arise.",
            ],
            saliency_evidence=saliency_evidence,
            grounded_in_confirmed_alert=False,
        )
