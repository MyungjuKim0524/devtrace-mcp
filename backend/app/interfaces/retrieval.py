"""Retriever interface boundary (V1.0 keyword/metadata -> V1.1 pgvector/hybrid)."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field


class RetrievalQuery(BaseModel):
    project_id: str
    baseline_commit: str
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=10, ge=1, le=50)


class RetrievalResult(BaseModel):
    evidence_id: str
    locator: str
    safe_excerpt: str
    score: float = 0.0


class Retriever(Protocol):
    def search(self, request: RetrievalQuery) -> list[RetrievalResult]:
        """Search project evidence scoped to project_id and baseline_commit."""
        ...
