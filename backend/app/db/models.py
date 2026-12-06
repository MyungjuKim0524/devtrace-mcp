"""SQLAlchemy ORM models (SQLite & PostgreSQL portable types only — ADR-006)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid_str() -> str:
    return str(uuid.uuid4())


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="local_path")
    repository_ref: Mapped[str] = mapped_column(String(500), nullable=False)
    baseline_commit: Mapped[str] = mapped_column(String(64), nullable=False)
    allowed_scope: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    external_transfer_consent_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    consent_scope: Mapped[str | None] = mapped_column(String(200), nullable=True)
    consent_to_store_masked_excerpts: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    consent_to_store_masked_excerpts_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    consent_to_builder_processing: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    consent_to_builder_processing_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    consent_to_third_party_llm: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    consent_to_third_party_llm_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    visibility: Mapped[str] = mapped_column(
        String(16), nullable=False, default="private", server_default="private"
    )
    access_token_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    sources: Mapped[list[Source]] = relationship(
        back_populates="project", cascade="all, delete-orphan", passive_deletes=True
    )


class Source(Base):
    __tablename__ = "sources"
    __table_args__ = (
        UniqueConstraint("project_id", "external_id", "version", name="uq_sources_proj_ext_ver"),
        Index("ix_sources_project_kind", "project_id", "kind"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(64), nullable=False)
    external_id: Mapped[str] = mapped_column(String(255), nullable=False)
    version: Mapped[str] = mapped_column(String(64), nullable=False, default="1.0")
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    content_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    validation_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    scan_findings_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )

    project: Mapped[Project] = relationship(back_populates="sources")
    evidences: Mapped[list[Evidence]] = relationship(
        back_populates="source", cascade="all, delete-orphan", passive_deletes=True
    )


class Evidence(Base):
    __tablename__ = "evidence"
    __table_args__ = (
        UniqueConstraint("project_id", "id", name="uq_evidence_project_id"),
        Index("ix_evidence_project_source", "project_id", "source_id"),
        Index("ix_evidence_project_analyzed", "project_id", "analyzed_run_id"),
        Index("ix_evidence_project_seq", "project_id", "seq"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    source_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    locator: Mapped[str] = mapped_column(String(500), nullable=False)
    safe_excerpt: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    analyzed_run_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    speaker_role: Mapped[str] = mapped_column(
        String(16), nullable=False, default="unknown", server_default="unknown"
    )
    tool_names_json: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list, server_default="[]"
    )

    source: Mapped[Source] = relationship(back_populates="evidences")


class DevelopmentEvent(Base):
    __tablename__ = "development_events"
    __table_args__ = (
        UniqueConstraint("project_id", "id", name="uq_dev_events_project_id"),
        Index("ix_dev_events_project_occurred", "project_id", "occurred_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    actor: Mapped[str] = mapped_column(String(32), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    occurred_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    source_origin: Mapped[str] = mapped_column(
        String(32), nullable=False, default="server_llm", server_default="server_llm"
    )
    window_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("extraction_windows.id", ondelete="SET NULL"), nullable=True
    )
    quote_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempt_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default="1"
    )
    target_decision_event_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    batch_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    target_link_quote: Mapped[str | None] = mapped_column(Text, nullable=True)
    target_link_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    unlinked_reason: Mapped[str | None] = mapped_column(Text, nullable=True)


class EventEvidence(Base):
    __tablename__ = "event_evidence"
    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "event_id"],
            ["development_events.project_id", "development_events.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["project_id", "evidence_id"],
            ["evidence.project_id", "evidence.id"],
            ondelete="CASCADE",
        ),
    )

    project_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    evidence_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    relation_status: Mapped[str] = mapped_column(String(32), nullable=False, default="supports")


class DecisionRecord(Base):
    __tablename__ = "decision_records"
    __table_args__ = (UniqueConstraint("project_id", "id", name="uq_decisions_project_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    problem: Mapped[str] = mapped_column(Text, nullable=False)
    alternatives: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    constraints: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    decision: Mapped[str] = mapped_column(Text, nullable=False)
    state: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("decision_records.id", ondelete="SET NULL"), nullable=True
    )


class DecisionEvent(Base):
    __tablename__ = "decision_events"
    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "decision_id"],
            ["decision_records.project_id", "decision_records.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["project_id", "event_id"],
            ["development_events.project_id", "development_events.id"],
            ondelete="CASCADE",
        ),
    )

    project_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    decision_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    relation_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)


class Claim(Base):
    __tablename__ = "claims"
    __table_args__ = (
        UniqueConstraint("project_id", "id", name="uq_claims_project_id"),
        Index("ix_claims_project_status", "project_id", "verification_status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    statement: Mapped[str] = mapped_column(Text, nullable=False)
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False)
    uncertainty_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    decision_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("decision_records.id", ondelete="SET NULL"), nullable=True
    )
    # TC-51 (ADR-024 decision 3): "summary" | "decision". Survives decision_id being detached
    # when a reviewed decision claim is preserved across re-derivation.
    claim_kind: Mapped[str] = mapped_column(
        String(16), nullable=False, default="summary", server_default="summary"
    )
    created_run_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True
    )


class ClaimEvidence(Base):
    __tablename__ = "claim_evidence"
    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "claim_id"],
            ["claims.project_id", "claims.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["project_id", "evidence_id"],
            ["evidence.project_id", "evidence.id"],
            ondelete="CASCADE",
        ),
    )

    project_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    claim_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    evidence_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    relation_status: Mapped[str] = mapped_column(String(32), nullable=False, default="supports")


class Review(Base):
    __tablename__ = "reviews"
    __table_args__ = (
        CheckConstraint(
            "(claim_id IS NOT NULL AND event_id IS NULL) OR "
            "(claim_id IS NULL AND event_id IS NOT NULL)",
            name="ck_reviews_single_target",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    claim_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("claims.id", ondelete="CASCADE"), nullable=True
    )
    event_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("development_events.id", ondelete="CASCADE"), nullable=True
    )
    review_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    user_statement: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class AgentRun(Base):
    __tablename__ = "agent_runs"
    __table_args__ = (
        UniqueConstraint("project_id", "id", name="uq_agent_runs_project_id"),
        Index("ix_agent_runs_project_created", "project_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    mode: Mapped[str] = mapped_column(String(32), nullable=False, default="investigation")
    goal: Mapped[str] = mapped_column(Text, nullable=False)
    baseline_commit: Mapped[str] = mapped_column(String(64), nullable=False)
    state: Mapped[str] = mapped_column(String(32), nullable=False)
    budget: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    counters: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False, default=dict)
    termination_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, default="mock-1")
    prompt_version: Mapped[str] = mapped_column(
        String(64), nullable=False, default="extract_events.v1"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    traces: Mapped[list[ToolTrace]] = relationship(
        back_populates="run", cascade="all, delete-orphan", passive_deletes=True
    )


class ToolTrace(Base):
    __tablename__ = "tool_traces"
    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "run_id"],
            ["agent_runs.project_id", "agent_runs.id"],
            ondelete="CASCADE",
        ),
        Index("ix_tool_traces_run_attempt", "run_id", "attempt"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(String(36), nullable=False)
    run_id: Mapped[str] = mapped_column(String(36), nullable=False)
    step: Mapped[str] = mapped_column(String(32), nullable=False)
    tool_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    safe_args: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    result_status: Mapped[str] = mapped_column(String(32), nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    usage: Mapped[dict[str, int] | None] = mapped_column(JSON, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_detail: Mapped[str | None] = mapped_column(String(300), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    run: Mapped[AgentRun] = relationship(back_populates="traces")


class RegistrationJob(Base):
    __tablename__ = "registration_jobs"
    __table_args__ = (Index("ix_registration_jobs_status_created", "status", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    repository_url: Mapped[str] = mapped_column(String(500), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")
    project_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="SET NULL"), nullable=True
    )
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class PreviewTokenUse(Base):
    """Used preview_token ids (P2): survives restarts so a confirm token can never be replayed.

    Holds only the random token id, owning project, and timestamps (no log content or hashes).
    The primary key makes two concurrent confirms of the same token fail at commit.
    """

    __tablename__ = "preview_token_uses"
    __table_args__ = (Index("ix_preview_token_uses_expires_at", "expires_at"),)

    jti: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class LlmUsageDaily(Base):
    __tablename__ = "llm_usage_daily"

    usage_date: Mapped[str] = mapped_column(String(10), primary_key=True)
    scope_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    call_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class InvestigationJob(Base):
    __tablename__ = "investigation_jobs"
    __table_args__ = (
        Index("ix_investigation_jobs_project_status", "project_id", "status", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    run_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")
    goal: Mapped[str] = mapped_column(Text, nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class ExtractionWindow(Base):
    __tablename__ = "extraction_windows"
    __table_args__ = (
        UniqueConstraint("project_id", "id", name="uq_ext_windows_project_id"),
        Index("ix_ext_windows_project_status", "project_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ISSUED")
    locator_list: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    evidence_ids_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    rubric_version: Mapped[str] = mapped_column(
        String(32), nullable=False, default="extract_events.v1"
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    rejected_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    issued_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    submitted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    submission_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)


class LearningSession(Base):
    """P3 Socratic learning session bound to a project and baseline_commit."""

    __tablename__ = "learning_sessions"
    __table_args__ = (
        UniqueConstraint("project_id", "id", name="uq_learning_sessions_project_id"),
        Index("ix_learning_sessions_project_created", "project_id", "created_at"),
        Index("ix_learning_sessions_retention", "retention_expires_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    baseline_commit: Mapped[str] = mapped_column(String(64), nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False, default="learning")
    goal: Mapped[str] = mapped_column(Text, nullable=False, default="")
    current_level: Mapped[str] = mapped_column(String(8), nullable=False, default="L1")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ACTIVE")
    states_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    budgets_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    retention_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    questions: Mapped[list[LearningQuestion]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )


class LearningQuestion(Base):
    """P3 deterministic learning question with minimal grounding snapshot."""

    __tablename__ = "learning_questions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "session_id"],
            ["learning_sessions.project_id", "learning_sessions.id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint("project_id", "session_id", "id", name="uq_lq_proj_sess_id"),
        UniqueConstraint("session_id", "question_key", name="uq_lq_session_question_key"),
        Index("ix_lq_session_order", "session_id", "order_index"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(String(36), nullable=False)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    question_key: Mapped[str] = mapped_column(String(32), nullable=False)
    order_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    level: Mapped[str] = mapped_column(String(8), nullable=False)
    scope: Mapped[str] = mapped_column(String(32), nullable=False)
    prompt_version: Mapped[str] = mapped_column(
        String(64), nullable=False, default="socratic_eval.v1"
    )
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    baseline_commit: Mapped[str] = mapped_column(String(64), nullable=False)
    grounding_snapshot_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="UNASSESSED")
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    session: Mapped[LearningSession] = relationship(back_populates="questions")
    attempts: Mapped[list[LearningAttempt]] = relationship(
        back_populates="question", cascade="all, delete-orphan", passive_deletes=True
    )


class LearningAttempt(Base):
    """P3 bounded learning attempt storing only masked excerpt and digest (no raw answer)."""

    __tablename__ = "learning_attempts"
    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "session_id", "question_id"],
            [
                "learning_questions.project_id",
                "learning_questions.session_id",
                "learning_questions.id",
            ],
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "session_id", "question_id", "attempt_no", name="uq_la_session_question_attempt"
        ),
        UniqueConstraint("session_id", "idempotency_key", name="uq_la_session_idempotency"),
        Index("ix_la_session_question", "session_id", "question_id", "attempt_no"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    project_id: Mapped[str] = mapped_column(String(36), nullable=False)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    question_id: Mapped[str] = mapped_column(String(36), nullable=False)
    attempt_no: Mapped[int] = mapped_column(Integer, nullable=False)
    action: Mapped[str] = mapped_column(String(32), nullable=False, default="answer")
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    answer_excerpt_masked: Mapped[str] = mapped_column(String(500), nullable=False, default="")
    answer_digest: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    assessment: Mapped[str] = mapped_column(String(32), nullable=False)
    confirmed_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    missing_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    next_action: Mapped[str] = mapped_column(String(32), nullable=False)
    feedback_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    evidence_refs_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    llm_used: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    question: Mapped[LearningQuestion] = relationship(back_populates="attempts")
