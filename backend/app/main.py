"""FastAPI application factory (no import-time side effects, Alembic-only schema)."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1 import router as v1_router
from app.core.config import Settings, get_settings, is_placeholder_secret
from app.db.migrations import ensure_schema_at_head
from app.db.session import create_db_engine, create_session_factory
from app.services.contest_private_logs import cleanup_expired_private_projects
from app.services.demo_seed import load_demo_seed_into_db
from app.services.learning_service import cleanup_expired_learning_sessions
from app.tools.contest_mcp_common import (
    SlidingWindowRateLimiter,
    is_public_mcp_request,
    verify_api_key_header,
)
from app.tools.contest_mcp_server import create_contest_mcp_server

_logger = logging.getLogger("devtrace.contest")


def _is_allowed_local_host(host_header: str | None, *, env: str, api_port: int) -> bool:
    if not host_header:
        return False
    raw = host_header.strip().lower()
    if not raw or "/" in raw or "@" in raw:
        return False
    if ":" in raw:
        host_part, port_part = raw.rsplit(":", 1)
        allowed_ports = {str(api_port), "5173", "4173", "8000"}
        if port_part not in allowed_ports:
            return False
    else:
        host_part = raw
    allowed_hosts = {"127.0.0.1", "localhost"}
    if env == "test":
        allowed_hosts.add("testserver")
    return host_part in allowed_hosts


def _is_allowed_local_origin(
    origin_or_referer: str, *, api_port: int
) -> bool:
    try:
        parsed = urlsplit(origin_or_referer.strip())
    except ValueError:
        return False
    if parsed.scheme != "http" or not parsed.netloc:
        return False
    origin = f"{parsed.scheme}://{parsed.netloc}".lower()
    allowed = {
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
        f"http://127.0.0.1:{api_port}",
        f"http://localhost:{api_port}",
    }
    return origin in allowed


_ANON_RATE_LIMIT_PER_MINUTE = 60


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build FastAPI app for local (V1.0 API) or contest (Streamable HTTP MCP) profile."""
    resolved_settings = settings or get_settings()

    if resolved_settings.profile == "local":
        local_key_val = resolved_settings.local_api_key.strip()
        if (
            not local_key_val
            or len(local_key_val) < resolved_settings.local_api_key_min_length
            or is_placeholder_secret(local_key_val)
        ):
            raise ValueError(
                "local profile requires a valid non-placeholder DEVTRACE_LOCAL_API_KEY."
            )
        if (
            resolved_settings.mcp_api_key.strip()
            and hmac.compare_digest(local_key_val, resolved_settings.mcp_api_key.strip())
        ):
            raise ValueError("DEVTRACE_LOCAL_API_KEY must not match DEVTRACE_MCP_API_KEY.")

    engine = create_db_engine(
        resolved_settings.db_url,
        secure_delete=(resolved_settings.profile == "contest"),
    )
    if resolved_settings.profile == "local":
        # TC-68: an outdated local DB made the first import fail with an unhandled 500.
        ensure_schema_at_head(engine)
    session_factory = create_session_factory(engine)

    mcp_server = (
        create_contest_mcp_server(resolved_settings, session_factory)
        if resolved_settings.profile == "contest"
        else None
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if mcp_server is not None:
            interval = resolved_settings.private_cleanup_interval_seconds

            def _run_cleanup_once() -> None:
                try:
                    with session_factory() as db:
                        cleanup_expired_private_projects(db, resolved_settings)
                except Exception:  # noqa: BLE001
                    _logger.warning("Periodic expired private project cleanup failed.")
                try:
                    with session_factory() as db:
                        cleanup_expired_learning_sessions(db)
                except Exception:  # noqa: BLE001
                    _logger.warning("Periodic expired learning session cleanup failed.")

            async def _periodic_cleanup() -> None:
                while True:
                    await asyncio.sleep(interval)
                    await asyncio.to_thread(_run_cleanup_once)

            async with mcp_server.session_manager.run():
                cleanup_task = asyncio.create_task(_periodic_cleanup())
                app_instance.state.private_cleanup_task = cleanup_task
                try:
                    yield
                finally:
                    cleanup_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await cleanup_task
        else:
            yield

    app = FastAPI(title="DevTrace API", version="0.1.0", lifespan=lifespan)

    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: resolved_settings

    app.state.engine = engine
    app.state.session_factory = session_factory

    @app.get("/api/v1/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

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
        try:
            with session_factory() as db:
                cleanup_expired_private_projects(db, resolved_settings)
        except Exception:
            _logger.warning("Startup expired private project cleanup skipped.")
        try:
            with session_factory() as db:
                cleanup_expired_learning_sessions(db)
        except Exception:
            _logger.warning("Startup expired learning session cleanup skipped.")
        rate_limiter = SlidingWindowRateLimiter(resolved_settings.mcp_rate_limit_per_minute)
        # ADR-033: key-less public methods share one small global budget.
        anon_limiter = SlidingWindowRateLimiter(
            min(resolved_settings.mcp_rate_limit_per_minute, _ANON_RATE_LIMIT_PER_MINUTE)
        )
        auth_ready = resolved_settings.mcp_auth_configured
        max_bytes = resolved_settings.mcp_max_request_bytes
        header_name = resolved_settings.mcp_api_key_header
        expected_key = resolved_settings.mcp_api_key.strip()

        @app.middleware("http")
        async def contest_mcp_guard(
            request: Request,
            call_next: Callable[[Request], Awaitable[Response]],
        ) -> Response:
            raw_headers = request.scope.get("headers", [])
            if len(raw_headers) > 100 or any(
                len(k) > 256 or len(v) > 8192 for k, v in raw_headers
            ):
                return JSONResponse(
                    status_code=431,
                    content={
                        "error": "HEADER_TOO_LARGE",
                        "message": "Request headers exceed allowed limits.",
                    },
                )

            cl_int: int | None = None
            cl_values = request.headers.getlist("content-length")
            if len(cl_values) > 1:
                return JSONResponse(
                    status_code=400,
                    content={"error": "INVALID_CONTENT_LENGTH", "message": "Invalid header."},
                )
            if len(cl_values) == 1:
                cl_raw = cl_values[0].strip()
                if not cl_raw.isascii() or not cl_raw.isdigit():
                    return JSONResponse(
                        status_code=400,
                        content={"error": "INVALID_CONTENT_LENGTH", "message": "Invalid header."},
                    )
                # Clamp before parsing to handle arbitrarily long decimal headers safely.
                digits = cl_raw.lstrip("0") or "0"
                cl_int = int(digits) if len(digits) <= len(str(max_bytes)) else max_bytes + 1

            if request.url.path == "/api/v1/health" and request.method == "GET":
                if cl_int is not None and cl_int > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "error": "PAYLOAD_TOO_LARGE",
                            "message": "Request body exceeds max_request_bytes.",
                        },
                    )
                return await call_next(request)

            provided_key = request.headers.get(header_name)
            key_ok = (
                auth_ready
                and provided_key is not None
                and len(provided_key) <= 512
                and verify_api_key_header(provided_key, expected_key)
            )
            if not key_ok:
                # ADR-033: initialize / tools/list answer without the key; everything else
                # (including tools/call) needs it. Without a configured key: fail closed (503).
                if cl_int is not None and cl_int > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "error": "PAYLOAD_TOO_LARGE",
                            "message": "Request body exceeds max_request_bytes.",
                        },
                    )
                public_ok = False
                if request.method == "POST" and request.url.path == "/mcp":
                    anon_chunks: list[bytes] = []
                    anon_total = 0
                    async for chunk in request.stream():
                        anon_total += len(chunk)
                        if anon_total > max_bytes:
                            return JSONResponse(
                                status_code=413,
                                content={
                                    "error": "PAYLOAD_TOO_LARGE",
                                    "message": "Request body exceeds max_request_bytes.",
                                },
                            )
                        anon_chunks.append(chunk)
                    anon_body = b"".join(anon_chunks)
                    public_ok = is_public_mcp_request(anon_body)
                    if public_ok:
                        anon_allowed, anon_retry = anon_limiter.check_and_record("anonymous")
                        if not anon_allowed:
                            return JSONResponse(
                                status_code=429,
                                content={
                                    "error": "RATE_LIMIT_EXCEEDED",
                                    "message": "Rate limit exceeded.",
                                    "retry_after_seconds": anon_retry,
                                },
                                headers={"Retry-After": str(anon_retry)},
                            )
                        request._body = anon_body  # noqa: SLF001
                        return await call_next(request)
                if not auth_ready:
                    return JSONResponse(
                        status_code=503,
                        content={
                            "error": "AUTH_NOT_CONFIGURED",
                            "message": "Server API key is not configured; tool calls are disabled.",
                        },
                    )
                return JSONResponse(
                    status_code=401,
                    content={"error": "UNAUTHORIZED", "message": "Missing or invalid API key."},
                )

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

            if cl_int is not None and cl_int > max_bytes:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": "PAYLOAD_TOO_LARGE",
                        "message": "Request body exceeds max_request_bytes.",
                    },
                )

            chunks: list[bytes] = []
            total_bytes = 0
            async for chunk in request.stream():
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "error": "PAYLOAD_TOO_LARGE",
                            "message": "Request body exceeds max_request_bytes.",
                        },
                    )
                chunks.append(chunk)
            request._body = b"".join(chunks)  # noqa: SLF001

            return await call_next(request)

        app.mount("/", mcp_server.streamable_http_app())
        return app

    try:
        with session_factory() as db:
            cleanup_expired_learning_sessions(db)
    except Exception:
        _logger.warning("Startup expired learning session cleanup skipped.")

    local_header_name = resolved_settings.local_api_key_header
    expected_local_key = resolved_settings.local_api_key.strip()
    contest_key_val = resolved_settings.mcp_api_key.strip()
    local_max_body_bytes = resolved_settings.max_log_file_mb * 2 * 1024 * 1024 + 1024 * 1024

    @app.middleware("http")
    async def local_api_guard(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if not _is_allowed_local_host(
            request.headers.get("host"),
            env=resolved_settings.env,
            api_port=resolved_settings.port,
        ):
            return JSONResponse(
                status_code=403,
                content={
                    "code": "FORBIDDEN_HOST",
                    "message": "Host header is not allowed.",
                    "request_id": uuid.uuid4().hex[:12],
                },
            )

        if request.url.path == "/api/v1/health" and request.method == "GET":
            return await call_next(request)

        if request.method == "OPTIONS":
            return await call_next(request)

        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            referer = request.headers.get("referer")
            if origin is not None and not _is_allowed_local_origin(
                origin, api_port=resolved_settings.port
            ):
                return JSONResponse(
                    status_code=403,
                    content={
                        "code": "FORBIDDEN_ORIGIN",
                        "message": "Origin header is not allowed.",
                        "request_id": uuid.uuid4().hex[:12],
                    },
                )
            if origin is None and referer is not None and not _is_allowed_local_origin(
                referer, api_port=resolved_settings.port
            ):
                return JSONResponse(
                    status_code=403,
                    content={
                        "code": "FORBIDDEN_ORIGIN",
                        "message": "Referer origin is not allowed.",
                        "request_id": uuid.uuid4().hex[:12],
                    },
                )

        provided_key = request.headers.get(local_header_name)
        if (
            provided_key is None
            or len(provided_key) > 512
            or not verify_api_key_header(provided_key, expected_local_key)
        ):
            return JSONResponse(
                status_code=401,
                content={
                    "code": "UNAUTHORIZED",
                    "message": "Missing or invalid local API key.",
                    "request_id": uuid.uuid4().hex[:12],
                },
            )
        if contest_key_val and provided_key is not None and hmac.compare_digest(
            provided_key.strip(), contest_key_val
        ):
            return JSONResponse(
                status_code=401,
                content={
                    "code": "UNAUTHORIZED",
                    "message": "Missing or invalid local API key.",
                    "request_id": uuid.uuid4().hex[:12],
                },
            )

        # P1-7: bound request bodies before the JSON layer buffers them. Logs are
        # capped at max_log_file_mb after decoding; JSON escaping can roughly double
        # the wire size, so the transport cap is 2x plus 1MB of envelope.
        if request.method in {"POST", "PUT", "PATCH"}:
            too_large = JSONResponse(
                status_code=413,
                content={
                    "code": "PAYLOAD_TOO_LARGE",
                    "message": "Request body exceeds the allowed size.",
                    "request_id": uuid.uuid4().hex[:12],
                },
            )
            cl_values = request.headers.getlist("content-length")
            if len(cl_values) > 1 or (
                cl_values
                and not (cl_values[0].strip().isascii() and cl_values[0].strip().isdigit())
            ):
                return JSONResponse(
                    status_code=400,
                    content={
                        "code": "INVALID_CONTENT_LENGTH",
                        "message": "Invalid Content-Length header.",
                        "request_id": uuid.uuid4().hex[:12],
                    },
                )
            if cl_values and int(cl_values[0].strip()) > local_max_body_bytes:
                return too_large
            chunks: list[bytes] = []
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > local_max_body_bytes:
                    return too_large
                chunks.append(chunk)
            request._body = b"".join(chunks)  # noqa: SLF001

        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:4173",
            "http://localhost:4173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            local_header_name,
            "X-Confirm-Project-Id",
            "Idempotency-Key",
            # TC-61 remote bridge endpoints (review follow-up, same class as CR-02).
            "X-Project-Token",
        ],
    )
    app.include_router(v1_router)
    return app
