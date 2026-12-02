"""FastAPI application factory (no import-time side effects, Alembic-only schema)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1 import router as v1_router
from app.core.config import Settings, get_settings
from app.db.session import create_db_engine, create_session_factory
from app.services.demo_seed import load_demo_seed_into_db
from app.tools.contest_mcp_common import SlidingWindowRateLimiter, verify_api_key_header
from app.tools.contest_mcp_server import create_contest_mcp_server

_logger = logging.getLogger("devtrace.contest")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build FastAPI app for local (V1.0 API) or contest (Streamable HTTP MCP) profile."""
    resolved_settings = settings or get_settings()

    if resolved_settings.profile == "contest" and not resolved_settings.mcp_api_key.strip():
        raise ValueError("contest profile requires a non-empty DEVTRACE_MCP_API_KEY.")

    engine = create_db_engine(resolved_settings.db_url)
    session_factory = create_session_factory(engine)

    mcp_server = (
        create_contest_mcp_server(resolved_settings, session_factory)
        if resolved_settings.profile == "contest"
        else None
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if mcp_server is not None:
            async with mcp_server.session_manager.run():
                yield
        else:
            yield

    app = FastAPI(title="DevTrace API", version="0.1.0", lifespan=lifespan)

    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: resolved_settings

    app.state.engine = engine
    app.state.session_factory = session_factory

    @app.get("/api/v1/health")
    def health(cfg: Annotated[Settings, Depends(get_settings)]) -> dict[str, str]:
        return {"status": "ok", "bind_host": cfg.effective_bind_host}

    if resolved_settings.profile == "contest":
        assert mcp_server is not None
        if (
            resolved_settings.demo_seed_file is not None
            and resolved_settings.demo_seed_file.is_file()
        ):
            with session_factory() as db:
                load_demo_seed_into_db(db, resolved_settings.demo_seed_file)
        else:
            # Path A (pre-analyzed demo) is the must-succeed flow (ADR-016). Make a missing
            # seed visible in hosting logs instead of silently serving zero demo projects.
            # The path itself is not logged.
            _logger.warning(
                "Demo seed not loaded (DEVTRACE_DEMO_SEED_FILE %s); "
                "list_demo_projects will be empty.",
                "unset" if resolved_settings.demo_seed_file is None else "file not found",
            )
        rate_limiter = SlidingWindowRateLimiter(resolved_settings.mcp_rate_limit_per_minute)
        max_bytes = resolved_settings.mcp_max_request_bytes
        header_name = resolved_settings.mcp_api_key_header
        expected_key = resolved_settings.mcp_api_key

        @app.middleware("http")
        async def contest_mcp_guard(
            request: Request,
            call_next: Callable[[Request], Awaitable[Response]],
        ) -> Response:
            if request.url.path == "/api/v1/health" and request.method == "GET":
                return await call_next(request)

            provided_key = request.headers.get(header_name)
            if not verify_api_key_header(provided_key, expected_key):
                return JSONResponse(
                    status_code=401,
                    content={"error": "UNAUTHORIZED", "message": "Missing or invalid API key."},
                )

            assert provided_key is not None
            allowed, retry_after = rate_limiter.check_and_record(provided_key)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "RATE_LIMIT_EXCEEDED",
                        "message": "Rate limit exceeded.",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )

            content_length = request.headers.get("content-length")
            if content_length is not None:
                try:
                    if int(content_length) > max_bytes:
                        return JSONResponse(
                            status_code=413,
                            content={
                                "error": "PAYLOAD_TOO_LARGE",
                                "message": "Request body exceeds max_request_bytes.",
                            },
                        )
                except ValueError:
                    return JSONResponse(
                        status_code=400,
                        content={"error": "INVALID_CONTENT_LENGTH", "message": "Invalid header."},
                    )

            body = await request.body()
            if len(body) > max_bytes:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": "PAYLOAD_TOO_LARGE",
                        "message": "Request body exceeds max_request_bytes.",
                    },
                )

            return await call_next(request)

        app.mount("/", mcp_server.streamable_http_app())
        return app

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    app.include_router(v1_router)
    return app
