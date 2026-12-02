"""Structured event extraction using versioned prompts and GuardedLLMClient (T01-12)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from app.interfaces.llm import LLMClient, LLMRequest
from app.services.llm_factory import LLMProjectContext, OutboundPolicyLLMClient

ActorEnum = Literal["HUMAN_INTERFACE", "AI", "OTHER", "UNKNOWN"]
ActionEnum = Literal[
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
]

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_EVENT_EXTRACTION_MAX_TOKENS = 4096


class EventExtractionError(ValueError):
    """Raised when LLM output cannot be parsed or fails Pydantic schema validation."""


class ExtractedEvent(BaseModel):
    actor: ActorEnum
    action: ActionEnum
    summary: str = Field(min_length=1, max_length=500)
    evidence_locators: list[str] = Field(min_length=1)


class EventExtractionOutput(BaseModel):
    prompt_version: str
    events: list[ExtractedEvent] = Field(default_factory=list)


def load_prompt_text(prompt_version: str = "extract_events.v1") -> str:
    path = _PROMPTS_DIR / f"{prompt_version}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_version}")
    return path.read_text(encoding="utf-8")


def extract_events_structured(
    llm_client: LLMClient,
    *,
    masked_excerpt: str,
    prompt_version: str = "extract_events.v1",
) -> EventExtractionOutput:
    """Extract structured events through OutboundPolicyLLMClient and validate schema."""
    system_prompt = load_prompt_text(prompt_version)
    guarded = (
        llm_client
        if isinstance(llm_client, OutboundPolicyLLMClient)
        else OutboundPolicyLLMClient(llm_client, LLMProjectContext())
    )
    req = LLMRequest(
        prompt_version=prompt_version,
        system_prompt=system_prompt,
        user_prompt=masked_excerpt,
        response_schema=EventExtractionOutput.model_json_schema(),
        max_tokens=_EVENT_EXTRACTION_MAX_TOKENS,
    )
    resp = guarded.generate(req)
    raw_payload = resp.parsed
    if raw_payload is None:
        try:
            raw_payload = json.loads(resp.content)
        except json.JSONDecodeError as exc:
            raise EventExtractionError("LLM response is not valid JSON.") from exc

    try:
        return EventExtractionOutput.model_validate(raw_payload)
    except ValidationError as exc:
        raise EventExtractionError(f"Event schema validation failed: {exc}") from exc
