"""Alembic environment supporting SQLite and PostgreSQL with REPO_ROOT path resolution."""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from app.core.config import Settings
from app.db.models import Base
from app.db.session import create_db_engine

config = context.config
if config.config_file_name is not None:
    # Keep app loggers alive: run_migrations() runs in-process (contest_entrypoint, tests),
    # and the default disable_existing_loggers=True silenced e.g. "devtrace.contest".
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _resolved_url() -> str:
    raw = config.get_main_option("sqlalchemy.url") or "sqlite:///./local_data/devtrace.db"
    return Settings.resolve_relative_sqlite_from_repo_root(raw)


def run_migrations_offline() -> None:
    context.configure(
        url=_resolved_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = create_db_engine(_resolved_url())
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
