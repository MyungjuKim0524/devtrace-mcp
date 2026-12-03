"""LLM outbound 3-stage privacy guard (consent + masking + redaction + excerpt, ADR-014)."""

from __future__ import annotations

import re
from pathlib import Path

from app.security.masking import detect_sensitive_types, mask_sensitive_text


class SensitiveDataBlockedError(ValueError):
    """Raised when outbound data fails consent, redaction, masking, or excerpt checks."""


def load_redaction_words(redaction_file: Path | None) -> list[str]:
    """Load user-specified redaction words from outside workspace; never log or store them."""
    if redaction_file is None:
        return []
    if not redaction_file.is_file():
        raise SensitiveDataBlockedError("Configured DEVTRACE_REDACTION_FILE does not exist.")
    lines = redaction_file.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def apply_redaction_words(text: str, words: list[str]) -> str:
    """Replace redaction words sorted by length descending; ASCII words case-insensitively."""
    result = text
    ordered = sorted((w.strip() for w in words if w.strip()), key=len, reverse=True)
    for idx, word in enumerate(ordered, start=1):
        placeholder = f"[REDACTED_{idx}]"
        if word.isascii():
            result = re.sub(re.escape(word), placeholder, result, flags=re.IGNORECASE)
        else:
            result = result.replace(word, placeholder)
    return result


def prepare_outbound_excerpt(
    raw_text: str,
    *,
    is_real_project_data: bool = False,
    external_transfer_consent: bool = False,
    redaction_file: Path | None = None,
    max_chars: int = 4000,
) -> str:
    """Enforce consent + (a) masking + (b) redaction words + (c) minimal excerpt + (d) re-check."""
    if is_real_project_data and not external_transfer_consent:
        raise SensitiveDataBlockedError(
            "External transfer consent (G-05) is required for real data."
        )

    masked = mask_sensitive_text(raw_text)
    words = load_redaction_words(redaction_file)
    masked = apply_redaction_words(masked, words)
    # Re-apply masking after custom redaction words in case replacement joined patterns.
    masked = mask_sensitive_text(masked)

    if max_chars <= 0:
        raise SensitiveDataBlockedError("Invalid minimal excerpt limit.")
    truncated = mask_sensitive_text(masked[:max_chars])

    if detect_sensitive_types(truncated):
        raise SensitiveDataBlockedError("Unmasked sensitive patterns remain after masking.")
    return truncated
