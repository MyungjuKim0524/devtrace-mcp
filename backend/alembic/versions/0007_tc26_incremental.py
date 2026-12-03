"""Add analyzed_run_id/seq to evidence and created_run_id to claims (TC-26 / ADR-020).

Revision ID: 0007_tc26_incremental
Revises: 0006_llm_usage_and_inv_jobs
Create Date: 2026-12-03
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# Kept <= 32 chars: alembic_version.version_num is VARCHAR(32) on strict databases.
revision = "0007_tc26_incremental"
down_revision = "0006_llm_usage_and_inv_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("evidence") as batch_op:
        batch_op.add_column(sa.Column("analyzed_run_id", sa.String(length=36), nullable=True))
        batch_op.add_column(
            sa.Column("seq", sa.Integer(), nullable=False, server_default="0")
        )
        batch_op.create_foreign_key(
            "fk_evidence_analyzed_run_id",
            "agent_runs",
            ["analyzed_run_id"],
            ["id"],
            ondelete="SET NULL",
        )

    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        op.execute("UPDATE evidence SET seq = rowid WHERE seq = 0")

    op.create_index(
        "ix_evidence_project_analyzed",
        "evidence",
        ["project_id", "analyzed_run_id"],
    )
    op.create_index("ix_evidence_project_seq", "evidence", ["project_id", "seq"])

    with op.batch_alter_table("claims") as batch_op:
        batch_op.add_column(sa.Column("created_run_id", sa.String(length=36), nullable=True))
        batch_op.create_foreign_key(
            "fk_claims_created_run_id",
            "agent_runs",
            ["created_run_id"],
            ["id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    with op.batch_alter_table("claims") as batch_op:
        batch_op.drop_constraint("fk_claims_created_run_id", type_="foreignkey")
        batch_op.drop_column("created_run_id")

    op.drop_index("ix_evidence_project_seq", table_name="evidence")
    op.drop_index("ix_evidence_project_analyzed", table_name="evidence")

    with op.batch_alter_table("evidence") as batch_op:
        batch_op.drop_constraint("fk_evidence_analyzed_run_id", type_="foreignkey")
        batch_op.drop_column("seq")
        batch_op.drop_column("analyzed_run_id")
