"""Verification status labels (EVIDENCE_POLICY) and accepted aliases (TC-52, ADR-024).

The standard user-statement label is `USER_STATEMENT` (EVIDENCE_POLICY, frontend enum,
`semantic_verifier`). `USER_STATED` was accepted by the contest `verify_claim` tool before
TC-52 and stays accepted as a backward-compatible alias that normalizes to the standard label.
"""

from __future__ import annotations

USER_STATEMENT = "USER_STATEMENT"

VERIFICATION_STATUSES: frozenset[str] = frozenset(
    {"DIRECT_OBSERVED", "CORROBORATED", "INFERRED", USER_STATEMENT, "UNDETERMINED"}
)
STATUS_ALIASES: dict[str, str] = {"USER_STATED": USER_STATEMENT}


def normalize_verification_status(label: str | None) -> tuple[str | None, str | None]:
    """Return (standard label or None if unsupported, alias used or None)."""
    raw = (label or "").strip()
    if raw in VERIFICATION_STATUSES:
        return raw, None
    if raw in STATUS_ALIASES:
        return STATUS_ALIASES[raw], raw
    return None, None
