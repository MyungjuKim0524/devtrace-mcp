"""Create registration_jobs table for Path B async public GitHub registration (TC-04).

Revision ID: 0004_registration_jobs
Revises: 0003_agent_runs_and_tool_traces
Create Date: 2026-12-01
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0004_registration_jobs"
down_revision = "0003_agent_runs_and_tool_traces"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "registration_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("repository_url", sa.String(length=500), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("summary", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_registration_jobs_status_created",
        "registration_jobs",
        ["status", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_registration_jobs_status_created", table_name="registration_jobs")
    op.drop_table("registration_jobs")
