"""Contest server entrypoint: validates settings, runs Alembic migrations, starts uvicorn."""

from __future__ import annotations

import uvicorn

from app.core.config import get_settings
from app.db.migrations import run_migrations


def main() -> None:
    """Validate contest configuration, apply Alembic migrations, and run uvicorn."""
    cfg = get_settings()
    if cfg.profile != "contest":
        raise RuntimeError("contest_entrypoint requires DEVTRACE_PROFILE=contest.")
    run_migrations(cfg.db_url)
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=cfg.effective_bind_host,
        port=cfg.effective_bind_port,
    )


if __name__ == "__main__":
    main()
