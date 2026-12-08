"""Contest server entrypoint: validates settings, runs Alembic migrations, starts uvicorn."""

from __future__ import annotations

import os

import uvicorn

from app.core.config import get_settings
from app.db.migrations import run_migrations


def main() -> None:
    """Validate contest configuration, apply Alembic migrations, and run uvicorn."""
    cfg = get_settings()
    if cfg.profile != "contest":
        raise RuntimeError("contest_entrypoint requires DEVTRACE_PROFILE=contest.")
    port = cfg.effective_bind_port
    platform_port = os.environ.get("PORT", "").strip()
    if platform_port:
        try:
            port = int(platform_port)
        except ValueError:
            raise RuntimeError("PORT must be an integer between 1024 and 65535.") from None
        if not 1024 <= port <= 65535:
            raise RuntimeError("PORT must be an integer between 1024 and 65535.")
    run_migrations(cfg.db_url)
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=cfg.effective_bind_host,
        port=port,
        # Preview tokens, rate limits, and tool serialization are process-local.
        workers=1,
    )


if __name__ == "__main__":
    main()
