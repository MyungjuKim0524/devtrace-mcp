"""Persist used preview_token ids so confirm replay is blocked across restarts (P2).

Revision ID: 0011_p2_preview_token_uses
Revises: 0010_p1_consent_split
Create Date: 2026-12-06
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# Kept <= 32 chars: alembic_version.version_num is VARCHAR(32) on strict databases.
revision = "0011_p2_preview_token_uses"
down_revision = "0010_p1_consent_split"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "preview_token_uses",
        sa.Column("jti", sa.String(length=64), primary_key=True),
        sa.Column(
            "project_id",
            sa.String(length=36),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_preview_token_uses_expires_at", "preview_token_uses", ["expires_at"])


def downgrade() -> None:
    op.drop_index("ix_preview_token_uses_expires_at", table_name="preview_token_uses")
    op.drop_table("preview_token_uses")
