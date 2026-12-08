"""Database engine and session helpers with mandatory SQLite PRAGMAs (ADR-006)."""

from __future__ import annotations

import sys
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker


def create_db_engine(db_url: str, *, secure_delete: bool = False) -> Engine:
    """Create SQLAlchemy engine and enforce SQLite PRAGMAs (ADR-006; secure_delete in contest)."""
    connect_args: dict[str, Any] = {}
    if db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    engine = create_engine(db_url, connect_args=connect_args, future=True)

    if db_url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            if sys.platform == "win32":
                # Cascading deletes can fail when SQLite cannot open its system temp path.
                cursor.execute("PRAGMA temp_store=MEMORY;")
            if secure_delete:
                cursor.execute("PRAGMA secure_delete=ON;")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create SQLAlchemy session factory."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
