"""Add speaker/tool metadata, extraction_windows, and event provenance (TC-34 / ADR-022).

Revision ID: 0008_tc34_builder_extraction
Revises: 0007_tc26_incremental
Create Date: 2026-12-05
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# Kept <= 32 chars: alembic_version.version_num is VARCHAR(32) on strict databases.
revision = "0008_tc34_builder_extraction"
down_revision = "0007_tc26_incremental"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "extraction_windows",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="ISSUED"),
        sa.Column("locator_list", sa.JSON(), nullable=False),
        sa.Column("evidence_ids_json", sa.JSON(), nullable=False),
        sa.Column(
            "rubric_version",
            sa.String(length=32),
            nullable=False,
            server_default="extract_events.v1",
        ),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("rejected_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("issued_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("submitted_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id", "id", name="uq_ext_windows_project_id"),
    )
    op.create_index(
        "ix_ext_windows_project_status",
        "extraction_windows",
        ["project_id", "status"],
    )

    with op.batch_alter_table("evidence") as batch_op:
        batch_op.add_column(
            sa.Column(
                "speaker_role",
                sa.String(length=16),
                nullable=False,
                server_default="unknown",
            )
        )
        batch_op.add_column(
            sa.Column("tool_names_json", sa.JSON(), nullable=False, server_default="[]")
        )

    with op.batch_alter_table("development_events") as batch_op:
        batch_op.add_column(
            sa.Column(
                "source_origin",
                sa.String(length=32),
                nullable=False,
                server_default="server_llm",
            )
        )
        batch_op.add_column(sa.Column("window_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("quote_text", sa.Text(), nullable=True))
        batch_op.add_column(
            sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="1")
        )
        batch_op.create_foreign_key(
            "fk_dev_events_window_id",
            "extraction_windows",
            ["window_id"],
            ["id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    with op.batch_alter_table("development_events") as batch_op:
        batch_op.drop_constraint("fk_dev_events_window_id", type_="foreignkey")
        batch_op.drop_column("attempt_count")
        batch_op.drop_column("quote_text")
        batch_op.drop_column("window_id")
        batch_op.drop_column("source_origin")

    with op.batch_alter_table("evidence") as batch_op:
        batch_op.drop_column("tool_names_json")
        batch_op.drop_column("speaker_role")

    op.drop_index("ix_ext_windows_project_status", table_name="extraction_windows")
    op.drop_table("extraction_windows")
