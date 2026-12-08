"""Programmatic Alembic migration runner (single source of schema truth)."""

from __future__ import annotations

from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from alembic import command
from app.core.config import REPO_ROOT


def run_migrations(db_url: str) -> None:
    """Apply Alembic upgrade head to the configured database URL."""
    if db_url.startswith("sqlite:///") and ":memory:" not in db_url:
        db_file = Path(db_url.removeprefix("sqlite:///"))
        if not db_file.parent.exists():
            db_file.parent.mkdir(parents=True, exist_ok=True)
    cfg = Config(str(REPO_ROOT / "backend" / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "backend" / "alembic"))
    # Alembic's ConfigParser interpolates percent signs, including URL-encoded credentials.
    cfg.set_main_option("sqlalchemy.url", db_url.replace("%", "%%"))
    command.upgrade(cfg, "head")


def head_revision() -> str:
    """Return the single Alembic head revision shipped with this code."""
    cfg = Config(str(REPO_ROOT / "backend" / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "backend" / "alembic"))
    return str(ScriptDirectory.from_config(cfg).get_current_head())


def ensure_schema_at_head(engine: Engine) -> None:
    """Refuse to serve an Alembic-managed DB that is behind the code (TC-68).

    A DB without `alembic_version` (built by `create_all` in tests, or brand new) is left
    alone; only a DB that Alembic manages and that sits at an older revision is rejected,
    because writes would fail later with an unhandled "no such column" error.
    """
    if not inspect(engine).has_table("alembic_version"):
        return
    with engine.connect() as conn:
        current = {row[0] for row in conn.execute(text("SELECT version_num FROM alembic_version"))}
    head = head_revision()
    if current != {head}:
        found = ", ".join(sorted(current)) or "(empty)"
        raise RuntimeError(
            f"Local DB schema is at Alembic revision {found}, but this code needs {head}. "
            "Back up the DB file, then run `alembic upgrade head` from the backend folder "
            "(README section 2) and start the server again."
        )
