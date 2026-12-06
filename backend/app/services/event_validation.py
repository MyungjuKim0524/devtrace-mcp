"""Shared event validation for every extraction path (TC-55, TC-34 (6), ADR-024 decision 5).

The builder path (`submit_extracted_events`), the local `POST p/runs` path, the contest server
LLM path and `build_demo_seed` all run extracted events through the same rules:

- actor must equal the actor mapped from the cited message speaker (user -> HUMAN_INTERFACE,
  assistant -> AI, tool -> AI (TC-47), unknown -> UNKNOWN);
- action must be one of the rubric actions;
- tool-output messages (speaker_role=tool) may only carry VERIFY (ADR-024 decision 1);
- summary must be non-empty and within `builder_event_summary_max_chars`.

Quote grounding (`check_quote_in_excerpt`) and window membership stay in the builder path only:
the local/server LLM output has no quote (prompt `extract_events.v1` is unchanged, ADR-024
decision 5). Rejection reason codes are the builder contract codes and must not change.
"""

from __future__ import annotations

VALID_ACTORS: frozenset[str] = frozenset({"HUMAN_INTERFACE", "AI", "OTHER", "UNKNOWN"})
VALID_ACTIONS: frozenset[str] = frozenset(
    {
        "REQUEST",
        "CONSTRAIN",
        "PROPOSE",
        "COMPARE",
        "CHALLENGE",
        "DECIDE",
        "APPROVE",
        "REJECT",
        "IMPLEMENT",
        "VERIFY",
        "REVISE",
    }
)
SPEAKER_TO_ACTOR: dict[str, str] = {
    "user": "HUMAN_INTERFACE",
    "assistant": "AI",
    "tool": "AI",
    "unknown": "UNKNOWN",
}
# TC-47 (ADR-024 decision 1): tool output records (speaker_role=tool) may only carry VERIFY.
TOOL_SPEAKER_ALLOWED_ACTIONS: frozenset[str] = frozenset({"VERIFY"})

REASON_ACTOR_SPEAKER_MISMATCH = "ACTOR_SPEAKER_MISMATCH"
REASON_INVALID_ACTION = "INVALID_ACTION"
REASON_ACTION_NOT_ALLOWED_FOR_TOOL_SPEAKER = "ACTION_NOT_ALLOWED_FOR_TOOL_SPEAKER"
REASON_INVALID_SUMMARY = "INVALID_SUMMARY"


def expected_actor_for_speaker(speaker_role: str | None) -> str:
    """Actor implied by a stored message speaker (missing/unknown -> UNKNOWN)."""
    return SPEAKER_TO_ACTOR.get(speaker_role or "unknown", "UNKNOWN")


def reason_code_base(reason: str) -> str:
    """Strip the detail suffix, e.g. 'ACTOR_SPEAKER_MISMATCH(expected=AI)' -> base code."""
    return reason.split("(", 1)[0]


def validate_event_against_evidence(
    *,
    actor: str,
    action: str,
    summary: str,
    speaker_role: str | None,
    summary_max_chars: int,
) -> tuple[bool, str | None]:
    """Validate one event against its cited message speaker.

    Returns (passed, reason). Check order equals the builder path order so the first failing
    rule (and therefore the reported code) is identical on every path. `tool_names` of the
    cited message are not a rejection rule; they only lift the IMPLEMENT/VERIFY cap (TC-49).
    """
    actor = (actor or "").strip()
    action = (action or "").strip()
    expected = expected_actor_for_speaker(speaker_role)
    if actor not in VALID_ACTORS or actor != expected:
        return False, f"{REASON_ACTOR_SPEAKER_MISMATCH}(expected={expected})"
    if action not in VALID_ACTIONS:
        return False, REASON_INVALID_ACTION
    if speaker_role == "tool" and action not in TOOL_SPEAKER_ALLOWED_ACTIONS:
        return False, REASON_ACTION_NOT_ALLOWED_FOR_TOOL_SPEAKER
    clean = (summary or "").strip()
    if not clean or len(clean) > summary_max_chars:
        return False, REASON_INVALID_SUMMARY
    return True, None
