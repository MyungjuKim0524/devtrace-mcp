"""Add llm_usage_daily and investigation_jobs tables (TC-24 / ADR-020).

Revision ID: 0006_llm_usage_and_inv_jobs
Revises: 0005_project_visibility
Create Date: 2026-12-03
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# Kept <= 32 chars: alembic_version.version_num is VARCHAR(32) on strict databases.
revision = "0006_llm_usage_and_inv_jobs"
down_revision = "0005_project_visibility"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "llm_usage_daily",
        sa.Column("usage_date", sa.String(length=10), nullable=False),
        sa.Column("scope_key", sa.String(length=64), nullable=False),
        sa.Column("call_count", sa.Integer(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("usage_date", "scope_key"),
    )
    op.create_table(
        "investigation_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("goal", sa.Text(), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("summary", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_investigation_jobs_project_status",
        "investigation_jobs",
        ["project_id", "status", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_investigation_jobs_project_status", table_name="investigation_jobs")
    op.drop_table("investigation_jobs")
    op.drop_table("llm_usage_daily")
