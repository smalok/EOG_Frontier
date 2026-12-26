"""Session validity and pre-acquisition checklist enforcement."""

from __future__ import annotations

from typing import Literal

MIN_CLINICAL_WINDOW_S = 60.0
MAX_CLINICAL_WINDOW_S = 240.0

ValidityLiteral = Literal["pending", "valid", "too_short", "too_long"]


def evaluate_session_validity(duration_seconds: float | None) -> ValidityLiteral:
    """Evaluate the 1-4 minute clinical EOG acquisition window rule.

    - `< 60 s`   -> `too_short`
    - `60..240 s` -> `valid`
    - `> 240 s`  -> `too_long`
    """
    if duration_seconds is None:
        return "pending"
    if duration_seconds < MIN_CLINICAL_WINDOW_S:
        return "too_short"
    if duration_seconds > MAX_CLINICAL_WINDOW_S:
        return "too_long"
    return "valid"


def validate_session_readiness(
    *,
    channels_locked: list[str],
    safety_checklist_passed: bool,
    skin_prep_completed: bool,
    self_test_passed: bool,
) -> list[str]:
    """Return a list of readiness warning/violation messages."""
    issues: list[str] = []
    if [c.strip().upper() for c in channels_locked] != ["H-EOG", "V-EOG"]:
        issues.append("Production EOG screening must lock channels strictly to ['H-EOG', 'V-EOG'].")
    if not safety_checklist_passed:
        issues.append("Hardware isolation and safety checklist must pass before acquisition.")
    if not skin_prep_completed:
        issues.append("Skin preparation must be completed before clinical acquisition.")
    if not self_test_passed:
        issues.append("ADS1299 internal 1 Hz self-test should pass before recording.")
    return issues
