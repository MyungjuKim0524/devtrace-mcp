"""Create projects, sources, and evidence tables.

Revision ID: 0001_projects_sources
Revises:
Create Date: 2026-12-01
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0001_projects_sources"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "projects",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("repository_ref", sa.String(length=500), nullable=False),
        sa.Column("baseline_commit", sa.String(length=64), nullable=False),
        sa.Column("allowed_scope", sa.JSON(), nullable=False),
        sa.Column("external_transfer_consent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("consent_scope", sa.String(length=200), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "sources",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column("external_id", sa.String(length=255), nullable=False),
        sa.Column("version", sa.String(length=64), nullable=False),
        sa.Column("collected_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("content_hash", sa.String(length=128), nullable=True),
        sa.Column("validation_status", sa.String(length=32), nullable=False),
        sa.Column("scan_findings_json", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id", "external_id", "version", name="uq_sources_proj_ext_ver"),
    )
    op.create_index("ix_sources_project_kind", "sources", ["project_id", "kind"])

    op.create_table(
        "evidence",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("locator", sa.String(length=500), nullable=False),
        sa.Column("safe_excerpt", sa.Text(), nullable=True),
        sa.Column("content_hash", sa.String(length=128), nullable=True),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id", "id", name="uq_evidence_project_id"),
    )
    op.create_index("ix_evidence_project_source", "evidence", ["project_id", "source_id"])


def downgrade() -> None:
    op.drop_index("ix_evidence_project_source", table_name="evidence")
    op.drop_table("evidence")
    op.drop_index("ix_sources_project_kind", table_name="sources")
    op.drop_table("sources")
    op.drop_table("projects")
