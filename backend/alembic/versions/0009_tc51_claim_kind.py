"""Add claims.claim_kind to keep decision/summary classification (TC-51 / ADR-024 decision 3).

Revision ID: 0009_tc51_claim_kind
Revises: 0008_tc34_builder_extraction
Create Date: 2026-12-05
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# Kept <= 32 chars: alembic_version.version_num is VARCHAR(32) on strict databases.
revision = "0009_tc51_claim_kind"
down_revision = "0008_tc34_builder_extraction"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("claims") as batch_op:
        batch_op.add_column(
            sa.Column(
                "claim_kind",
                sa.String(length=16),
                nullable=False,
                server_default="summary",
            )
        )
    # Backfill: decision claims are those still pointing at a decision, or whose statement
    # carries the server-generated "[결정]" prefix (reviewed claims detached by re-derivation).
    op.execute(
        "UPDATE claims SET claim_kind = 'decision' "
        "WHERE decision_id IS NOT NULL OR statement LIKE '[결정]%'"
    )


def downgrade() -> None:
    with op.batch_alter_table("claims") as batch_op:
        batch_op.drop_column("claim_kind")
