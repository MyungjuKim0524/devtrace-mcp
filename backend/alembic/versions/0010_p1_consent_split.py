"""Split Project consent into 3 granular scopes with conservative legacy backfill (P1).

Revision ID: 0010_p1_consent_split
Revises: 0009_tc51_claim_kind
Create Date: 2026-12-05
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# Kept <= 32 chars: alembic_version.version_num is VARCHAR(32) on strict databases.
revision = "0010_p1_consent_split"
down_revision = "0009_tc51_claim_kind"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("projects") as batch_op:
        batch_op.add_column(
            sa.Column(
                "consent_to_store_masked_excerpts",
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            )
        )
        batch_op.add_column(
            sa.Column(
                "consent_to_store_masked_excerpts_at",
                sa.DateTime(timezone=True),
                nullable=True,
            )
        )
        batch_op.add_column(
            sa.Column(
                "consent_to_builder_processing",
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            )
        )
        batch_op.add_column(
            sa.Column(
                "consent_to_builder_processing_at",
                sa.DateTime(timezone=True),
                nullable=True,
            )
        )
        batch_op.add_column(
            sa.Column(
                "consent_to_third_party_llm",
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            )
        )
        batch_op.add_column(
            sa.Column(
                "consent_to_third_party_llm_at",
                sa.DateTime(timezone=True),
                nullable=True,
            )
        )

    # Conservative scope-only backfill: never promote legacy true to all three consents
    # unless the legacy consent_scope semantically covered them. sa.true() keeps the
    # boolean literal portable (a bare integer 1 is rejected by PostgreSQL booleans).
    projects = sa.table(
        "projects",
        sa.column("external_transfer_consent_at", sa.DateTime(timezone=True)),
        sa.column("consent_scope", sa.String()),
        sa.column("consent_to_store_masked_excerpts", sa.Boolean()),
        sa.column("consent_to_store_masked_excerpts_at", sa.DateTime(timezone=True)),
        sa.column("consent_to_builder_processing", sa.Boolean()),
        sa.column("consent_to_builder_processing_at", sa.DateTime(timezone=True)),
        sa.column("consent_to_third_party_llm", sa.Boolean()),
        sa.column("consent_to_third_party_llm_at", sa.DateTime(timezone=True)),
    )
    legacy_at = projects.c.external_transfer_consent_at
    op.execute(
        sa.update(projects)
        .where(legacy_at.is_not(None), projects.c.consent_scope == "masked_minimal_excerpt")
        .values(
            consent_to_store_masked_excerpts=sa.true(),
            consent_to_store_masked_excerpts_at=legacy_at,
            consent_to_third_party_llm=sa.true(),
            consent_to_third_party_llm_at=legacy_at,
        )
    )
    op.execute(
        sa.update(projects)
        .where(legacy_at.is_not(None), projects.c.consent_scope == "contest_private_log")
        .values(
            consent_to_store_masked_excerpts=sa.true(),
            consent_to_store_masked_excerpts_at=legacy_at,
            consent_to_builder_processing=sa.true(),
            consent_to_builder_processing_at=legacy_at,
            consent_to_third_party_llm=sa.true(),
            consent_to_third_party_llm_at=legacy_at,
        )
    )


def downgrade() -> None:
    # Note: Dropping granular consent columns does not synthesize legacy
    # external_transfer_consent_at / consent_scope; granular consent state is lost.
    with op.batch_alter_table("projects") as batch_op:
        batch_op.drop_column("consent_to_third_party_llm_at")
        batch_op.drop_column("consent_to_third_party_llm")
        batch_op.drop_column("consent_to_builder_processing_at")
        batch_op.drop_column("consent_to_builder_processing")
        batch_op.drop_column("consent_to_store_masked_excerpts_at")
        batch_op.drop_column("consent_to_store_masked_excerpts")
