"""Create P3 Socratic learning tables (sessions, questions, attempts).

Revision ID: 0012_p3_socratic_learning
Revises: 0011_p2_preview_token_uses
Create Date: 2026-12-06
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# Kept <= 32 chars: alembic_version.version_num is VARCHAR(32) on strict databases.
revision = "0012_p3_socratic_learning"
down_revision = "0011_p2_preview_token_uses"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "learning_sessions",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "project_id",
            sa.String(length=36),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("baseline_commit", sa.String(length=64), nullable=False),
        sa.Column("mode", sa.String(length=32), nullable=False),
        sa.Column("goal", sa.Text(), nullable=False),
        sa.Column("current_level", sa.String(length=8), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("states_json", sa.JSON(), nullable=False),
        sa.Column("budgets_json", sa.JSON(), nullable=False),
        sa.Column("retention_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("project_id", "id", name="uq_learning_sessions_project_id"),
    )
    op.create_index(
        "ix_learning_sessions_project_created",
        "learning_sessions",
        ["project_id", "created_at"],
    )
    op.create_index(
        "ix_learning_sessions_retention",
        "learning_sessions",
        ["retention_expires_at"],
    )

    op.create_table(
        "learning_questions",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("question_key", sa.String(length=32), nullable=False),
        sa.Column("order_index", sa.Integer(), nullable=False),
        sa.Column("level", sa.String(length=8), nullable=False),
        sa.Column("scope", sa.String(length=32), nullable=False),
        sa.Column("prompt_version", sa.String(length=64), nullable=False),
        sa.Column("question_text", sa.Text(), nullable=False),
        sa.Column("baseline_commit", sa.String(length=64), nullable=False),
        sa.Column("grounding_snapshot_json", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["project_id", "session_id"],
            ["learning_sessions.project_id", "learning_sessions.id"],
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("project_id", "session_id", "id", name="uq_lq_proj_sess_id"),
        sa.UniqueConstraint("session_id", "question_key", name="uq_lq_session_question_key"),
    )
    op.create_index(
        "ix_lq_session_order",
        "learning_questions",
        ["session_id", "order_index"],
    )

    op.create_table(
        "learning_attempts",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("question_id", sa.String(length=36), nullable=False),
        sa.Column("attempt_no", sa.Integer(), nullable=False),
        sa.Column("action", sa.String(length=32), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        sa.Column("answer_excerpt_masked", sa.String(length=500), nullable=False),
        sa.Column("answer_digest", sa.String(length=64), nullable=False),
        sa.Column("assessment", sa.String(length=32), nullable=False),
        sa.Column("confirmed_json", sa.JSON(), nullable=False),
        sa.Column("missing_json", sa.JSON(), nullable=False),
        sa.Column("next_action", sa.String(length=32), nullable=False),
        sa.Column("feedback_text", sa.Text(), nullable=False),
        sa.Column("evidence_refs_json", sa.JSON(), nullable=False),
        sa.Column(
            "llm_used",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["project_id", "session_id", "question_id"],
            [
                "learning_questions.project_id",
                "learning_questions.session_id",
                "learning_questions.id",
            ],
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "session_id",
            "question_id",
            "attempt_no",
            name="uq_la_session_question_attempt",
        ),
        sa.UniqueConstraint("session_id", "idempotency_key", name="uq_la_session_idempotency"),
    )
    op.create_index(
        "ix_la_session_question",
        "learning_attempts",
        ["session_id", "question_id", "attempt_no"],
    )


def downgrade() -> None:
    op.drop_index("ix_la_session_question", table_name="learning_attempts")
    op.drop_table("learning_attempts")
    op.drop_index("ix_lq_session_order", table_name="learning_questions")
    op.drop_table("learning_questions")
    op.drop_index("ix_learning_sessions_retention", table_name="learning_sessions")
    op.drop_index("ix_learning_sessions_project_created", table_name="learning_sessions")
    op.drop_table("learning_sessions")
