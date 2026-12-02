"""Evaluation runner interface boundary (EVALUATION.md)."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    case_id: str
    split: str
    goal: str
    input_snapshot: dict[str, Any]


class EvalResult(BaseModel):
    case_id: str
    arm: str
    model_version: str
    prompt_version: str
    scores: dict[str, float | None] = Field(default_factory=dict)
    latency_ms: int = Field(default=0, ge=0)
    tokens_used: int = Field(default=0, ge=0)


class EvaluationRunner(Protocol):
    def run_case(self, case: EvalCase, arm: str) -> EvalResult:
        """Run a single evaluation case under a controlled arm (A/B/C)."""
        ...
