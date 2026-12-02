"""Create development_events, decision_records, claims, reviews, and join tables.

Revision ID: 0002_events_decisions_claims
Revises: 0001_projects_sources
Create Date: 2026-12-01
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0002_events_decisions_claims"
down_revision = "0001_projects_sources"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "development_events",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("actor", sa.String(length=32), nullable=False),
        sa.Column("action", sa.String(length=64), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id", "id", name="uq_dev_events_project_id"),
    )
    op.create_index(
        "ix_dev_events_project_occurred", "development_events", ["project_id", "occurred_at"]
    )

    op.create_table(
        "event_evidence",
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("event_id", sa.String(length=36), nullable=False),
        sa.Column("evidence_id", sa.String(length=36), nullable=False),
        sa.Column("relation_status", sa.String(length=32), nullable=False),
        sa.ForeignKeyConstraint(
            ["project_id", "event_id"],
            ["development_events.project_id", "development_events.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["project_id", "evidence_id"],
            ["evidence.project_id", "evidence.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("project_id", "event_id", "evidence_id"),
    )

    op.create_table(
        "decision_records",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("problem", sa.Text(), nullable=False),
        sa.Column("alternatives", sa.JSON(), nullable=False),
        sa.Column("constraints", sa.JSON(), nullable=False),
        sa.Column("decision", sa.Text(), nullable=False),
        sa.Column("state", sa.String(length=32), nullable=False),
        sa.Column("previous_id", sa.String(length=36), nullable=True),
        sa.ForeignKeyConstraint(["previous_id"], ["decision_records.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id", "id", name="uq_decisions_project_id"),
    )

    op.create_table(
        "decision_events",
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("decision_id", sa.String(length=36), nullable=False),
        sa.Column("event_id", sa.String(length=36), nullable=False),
        sa.Column("relation_type", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.ForeignKeyConstraint(
            ["project_id", "decision_id"],
            ["decision_records.project_id", "decision_records.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["project_id", "event_id"],
            ["development_events.project_id", "development_events.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("project_id", "decision_id", "event_id"),
    )

    op.create_table(
        "claims",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("statement", sa.Text(), nullable=False),
        sa.Column("verification_status", sa.String(length=32), nullable=False),
        sa.Column("uncertainty_reason", sa.Text(), nullable=True),
        sa.Column("decision_id", sa.String(length=36), nullable=True),
        sa.ForeignKeyConstraint(["decision_id"], ["decision_records.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id", "id", name="uq_claims_project_id"),
    )
    op.create_index("ix_claims_project_status", "claims", ["project_id", "verification_status"])

    op.create_table(
        "claim_evidence",
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("claim_id", sa.String(length=36), nullable=False),
        sa.Column("evidence_id", sa.String(length=36), nullable=False),
        sa.Column("relation_status", sa.String(length=32), nullable=False),
        sa.ForeignKeyConstraint(
            ["project_id", "claim_id"],
            ["claims.project_id", "claims.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["project_id", "evidence_id"],
            ["evidence.project_id", "evidence.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("project_id", "claim_id", "evidence_id"),
    )

    op.create_table(
        "reviews",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("claim_id", sa.String(length=36), nullable=True),
        sa.Column("event_id", sa.String(length=36), nullable=True),
        sa.Column("review_status", sa.String(length=32), nullable=False),
        sa.Column("user_statement", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "(claim_id IS NOT NULL AND event_id IS NULL) OR "
            "(claim_id IS NULL AND event_id IS NOT NULL)",
            name="ck_reviews_single_target",
        ),
        sa.ForeignKeyConstraint(["claim_id"], ["claims.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["event_id"], ["development_events.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("reviews")
    op.drop_table("claim_evidence")
    op.drop_index("ix_claims_project_status", table_name="claims")
    op.drop_table("claims")
    op.drop_table("decision_events")
    op.drop_table("decision_records")
    op.drop_table("event_evidence")
    op.drop_index("ix_dev_events_project_occurred", table_name="development_events")
    op.drop_table("development_events")
