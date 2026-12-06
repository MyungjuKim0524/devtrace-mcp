"""Persist the fingerprint of an accepted extraction batch.

Revision ID: 0014_window_submission_hash
Revises: 0013_pr2_decision_git_grounding
"""

import sqlalchemy as sa

from alembic import op

revision = "0014_window_submission_hash"
down_revision = "0013_pr2_decision_git_grounding"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "extraction_windows", sa.Column("submission_fingerprint", sa.String(64), nullable=True)
    )
    op.add_column("development_events", sa.Column("batch_index", sa.Integer(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("development_events") as batch_op:
        batch_op.drop_column("batch_index")
    with op.batch_alter_table("extraction_windows") as batch_op:
        batch_op.drop_column("submission_fingerprint")
