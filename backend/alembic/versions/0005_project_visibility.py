"""Add visibility and access_token_hash columns to projects table (TC-22 / ADR-020).

Revision ID: 0005_project_visibility
Revises: 0004_registration_jobs
Create Date: 2026-12-02
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# Kept <= 32 chars: alembic_version.version_num is VARCHAR(32) on strict databases.
revision = "0005_project_visibility"
down_revision = "0004_registration_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "projects",
        sa.Column(
            "visibility",
            sa.String(length=16),
            nullable=False,
            server_default="private",
        ),
    )
    op.add_column(
        "projects",
        sa.Column("access_token_hash", sa.String(length=64), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("projects", "access_token_hash")
    op.drop_column("projects", "visibility")
