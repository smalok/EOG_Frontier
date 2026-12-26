"""Contextual integrity, pseudonymization, and portable plaintext storage metadata."""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

from fastapi import HTTPException, status

ALLOWED_PURPOSES: frozenset[str] = frozenset(
    {"primary_screening", "clinical_review", "privacy_admin", "audit"}
)
FORBIDDEN_PURPOSES: frozenset[str] = frozenset(
    {"secondary_use", "auxiliary_use", "insurance", "marketing", "social_correlation"}
)
STORAGE_FORMAT = "plaintext:json"


class PrivacyPolicyError(HTTPException):
    """Raised when a request violates biometric contextual integrity rules."""

    def __init__(self, detail: str, code: str = "PRIVACY_POLICY_VIOLATION") -> None:
        super().__init__(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=detail,
            headers={"X-Error-Code": code},
        )
        self.error_code = code


def validate_purpose(purpose: str | None) -> str:
    """Enforce allowed contextual-integrity access purposes.

    Rejects secondary (e.g., insurance) and auxiliary (e.g., behavioral/social)
    access attempts with HTTP 403.
    """
    normalized = (purpose or "primary_screening").strip().lower()
    if normalized in FORBIDDEN_PURPOSES:
        raise PrivacyPolicyError(
            detail=(
                f"Access purpose '{normalized}' is prohibited. "
                "Biometric EOG data is restricted to primary clinical screening and review."
            ),
            code="PRIVACY_POLICY_VIOLATION",
        )
    if normalized not in ALLOWED_PURPOSES:
        raise PrivacyPolicyError(
            detail=(
                f"Unrecognized access purpose '{normalized}'. "
                f"Allowed values: {sorted(ALLOWED_PURPOSES)}."
            ),
            code="INVALID_ACCESS_PURPOSE",
        )
    return normalized


def enforce_consent_flags(
    *,
    secondary_use_prohibited: bool,
    auxiliary_use_prohibited: bool,
) -> None:
    """Ensure consent never permits secondary or auxiliary biometric use."""
    if not secondary_use_prohibited:
        raise PrivacyPolicyError(
            detail="Secondary use (e.g., insurance underwriting) must remain prohibited.",
            code="SECONDARY_USE_PROHIBITED",
        )
    if not auxiliary_use_prohibited:
        raise PrivacyPolicyError(
            detail="Auxiliary use (e.g., behavioral/social correlation) must remain prohibited.",
            code="AUXILIARY_USE_PROHIBITED",
        )


def pseudonymize_identifier(raw_id: str, salt: str) -> str:
    """Return a deterministic keyed SHA-256 pseudonym token (not reversible)."""
    digest = hmac.new(salt.encode("utf-8"), raw_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"anon_{digest[:16]}"


def get_storage_info() -> dict[str, Any]:
    """Return storage metadata for portable plaintext UTF-8 JSON signal payloads."""
    return {
        "algorithm": "none",
        "key_bits": 0,
        "envelope_version": STORAGE_FORMAT,
        "key_source": "disabled",
        "kms_backed": False,
        "encrypted_at_rest": False,
    }
