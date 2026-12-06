"""Add PR2 decision target grounding columns to development_events.

Revision ID: 0013_pr2_decision_git_grounding
Revises: 0012_p3_socratic_learning
Create Date: 2026-12-07
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# Kept <= 32 chars: alembic_version.version_num is VARCHAR(32) on strict databases.
revision = "0013_pr2_decision_git_grounding"
down_revision = "0012_p3_socratic_learning"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("development_events") as batch_op:
        batch_op.add_column(
            sa.Column("target_decision_event_id", sa.String(length=36), nullable=True)
        )
        batch_op.add_column(sa.Column("target_link_quote", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("target_link_status", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("unlinked_reason", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("development_events") as batch_op:
        batch_op.drop_column("unlinked_reason")
        batch_op.drop_column("target_link_status")
        batch_op.drop_column("target_link_quote")
        batch_op.drop_column("target_decision_event_id")
