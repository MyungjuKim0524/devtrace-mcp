"""Programmatic Alembic migration runner (single source of schema truth)."""

from __future__ import annotations

from pathlib import Path

from alembic.config import Config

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
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")
