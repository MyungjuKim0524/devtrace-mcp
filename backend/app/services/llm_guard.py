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


def estimate_tokens(text: str) -> int:
    """Deterministic zero-dependency token estimate (roughly 4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def prepare_outbound_excerpt(
    raw_text: str,
    *,
    is_real_project_data: bool = False,
    external_transfer_consent: bool = False,
    redaction_file: Path | None = None,
    max_chars: int = 4000,
    max_tokens: int | None = None,
) -> str:
    """Enforce consent -> redaction words -> masking -> char/token budget -> re-mask -> detect."""
    if is_real_project_data and not external_transfer_consent:
        raise SensitiveDataBlockedError(
            "External transfer consent (G-05) is required for real data."
        )

    if max_chars <= 0 or (max_tokens is not None and max_tokens <= 0):
        raise SensitiveDataBlockedError("Invalid minimal excerpt limit.")

    words = load_redaction_words(redaction_file)
    redacted = apply_redaction_words(raw_text, words)
    masked = mask_sensitive_text(redacted)

    budgeted = masked[:max_chars]
    if max_tokens is not None and estimate_tokens(budgeted) > max_tokens:
        budgeted = budgeted[: max_tokens * 4]
        while budgeted and estimate_tokens(budgeted) > max_tokens:
            budgeted = budgeted[:-1]

    re_masked = mask_sensitive_text(budgeted)
    if detect_sensitive_types(re_masked):
        raise SensitiveDataBlockedError("Unmasked sensitive patterns remain after masking.")
    return re_masked
