"""Deterministic quote grounding against stored masked Evidence excerpts (TC-29, TC-34 S3)."""

from __future__ import annotations

import re
from typing import Any

from app.security.injection_guard import neutralize_text_only

_MASK_TOKEN_RE = re.compile(r"\[(?:MASKED|REDACTED)(?:[:_][A-Za-z0-9_]+)?\]|\[제거됨\]")


def normalize_quote_text(text: str) -> str:
    """Collapse whitespace runs without changing the quoted wording."""
    return " ".join((text or "").split())


def effective_quote_length(norm_quote: str) -> int:
    """Return character count excluding masking placeholders such as [MASKED:email]."""
    stripped = normalize_quote_text(_MASK_TOKEN_RE.sub("", norm_quote))
    return len(stripped)


def check_quote_in_excerpt(
    *,
    evidence_id: str,
    quote: str,
    stored_excerpt: str,
    min_chars: int = 8,
    max_chars: int = 400,
) -> dict[str, Any]:
    """Verify that `quote` appears verbatim (whitespace-normalized) in `stored_excerpt`.

    Quotes must match the stored masked excerpt (including masking placeholders such as
    [MASKED_EMAIL] or [REDACTED_TERM]); unmasked raw secrets do not match stored text.
    """
    norm_quote = normalize_quote_text(quote)
    if effective_quote_length(norm_quote) < min_chars:
        return {
            "evidence_id": evidence_id,
            "matched": False,
            "reason": "QUOTE_TOO_SHORT",
        }
    if len(norm_quote) > max_chars:
        return {
            "evidence_id": evidence_id,
            "matched": False,
            "reason": "QUOTE_TOO_LONG",
        }
    norm_excerpt = normalize_quote_text(stored_excerpt)
    shown_excerpt = normalize_quote_text(neutralize_text_only(stored_excerpt))
    if norm_quote in norm_excerpt or norm_quote in shown_excerpt:
        return {
            "evidence_id": evidence_id,
            "matched": True,
            "reason": None,
        }
    return {
        "evidence_id": evidence_id,
        "matched": False,
        "reason": "QUOTE_MISMATCH",
    }


def verify_support_quotes(
    *,
    support_quotes: list[dict[str, Any]],
    excerpts_by_id: dict[str, str],
    min_chars: int = 8,
    max_chars: int = 400,
    max_count: int = 10,
) -> tuple[bool, list[dict[str, Any]], str | None]:
    """Validate a list of {evidence_id, quote} items against allowed `excerpts_by_id`."""
    if len(support_quotes) > max_count:
        return False, [], "TOO_MANY_QUOTES"
    if not support_quotes:
        return False, [], "NO_QUOTES_PROVIDED"

    results: list[dict[str, Any]] = []
    all_matched = True
    for item in support_quotes:
        if not isinstance(item, dict):
            results.append(
                {"evidence_id": "", "matched": False, "reason": "INVALID_QUOTE_ITEM"}
            )
            all_matched = False
            continue
        ev_id = str(item.get("evidence_id") or "").strip()
        quote = str(item.get("quote") or "")
        if not ev_id or ev_id not in excerpts_by_id:
            results.append(
                {
                    "evidence_id": ev_id,
                    "matched": False,
                    "reason": "EVIDENCE_NOT_IN_VERIFIED_SET",
                }
            )
            all_matched = False
            continue
        res = check_quote_in_excerpt(
            evidence_id=ev_id,
            quote=quote,
            stored_excerpt=excerpts_by_id[ev_id],
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if not res["matched"]:
            all_matched = False
        results.append(res)

    return all_matched, results, None if all_matched else "QUOTE_GROUNDING_FAILED"


def matched_quote_evidence_ids(quote_results: list[dict[str, Any]]) -> list[str]:
    """Return deduplicated evidence IDs whose quotes matched, preserving order."""
    seen: set[str] = set()
    matched: list[str] = []
    for item in quote_results:
        if not isinstance(item, dict) or not item.get("matched"):
            continue
        ev_id = str(item.get("evidence_id") or "").strip()
        if ev_id and ev_id not in seen:
            seen.add(ev_id)
            matched.append(ev_id)
    return matched
