"""Local-web to remote contest MCP bridge service (Phase C6 TC-61, WP1).

Stateless relay from the local V1.0 backend to the contest Streamable HTTP MCP server:
- Never persists `project_token` or `remote_mcp_api_key` in the DB, logs, or responses.
- Splits oversized logs strictly on line boundaries (`LOG_LINE_TOO_LARGE` if one line exceeds
  limits; `MAX_CHUNKS_EXCEEDED` before starting if chunk count exceeds the upload limit).
- Reuses `local_import.fetch_export` and `local_import.import_exported_project` for imports.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings, is_placeholder_secret
from app.security.masking import mask_sensitive_text
from app.services.local_import import (
    IMPORTED_VISIBILITY,
    ImportIntegrityError,
    fetch_export,
    import_exported_project,
)

_logger = logging.getLogger("devtrace.remote_bridge")

_JSONRPC_ENVELOPE_MARGIN_BYTES = 2048

RETENTION_NOTICE = (
    "원격 비공개 프로젝트는 생성 후 72시간 뒤 자동 삭제됩니다. "
    "만료 전에 로컬로 결과를 가져오세요."
)


@dataclass
class RemoteBridgeError(Exception):
    """Structured error raised by remote MCP bridge operations."""

    code: str
    message: str
    status_code: int = 400
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


def _json_escaped_utf8_bytes(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8"))


def split_log_into_chunks(
    content: str,
    *,
    max_chunk_chars: int,
    max_request_bytes: int,
    max_chunks: int,
) -> list[str]:
    """Split log content strictly on line boundaries within char and request-byte limits."""
    if not content or not content.strip():
        raise RemoteBridgeError("EMPTY_LOG", "로그 내용이 비어 있습니다.", status_code=400)

    max_payload_bytes = max(1024, max_request_bytes - _JSONRPC_ENVELOPE_MARGIN_BYTES)
    lines = content.splitlines()
    chunks: list[str] = []
    current_lines: list[str] = []

    for line in lines:
        if len(line) > max_chunk_chars or _json_escaped_utf8_bytes(line) > max_payload_bytes:
            raise RemoteBridgeError(
                "LOG_LINE_TOO_LARGE",
                "로그의 한 줄이 최대 전송 크기 한도를 초과해 분할할 수 없습니다.",
                status_code=400,
            )

        if not current_lines:
            current_lines.append(line)
            continue

        candidate = "\n".join([*current_lines, line])
        if (
            len(candidate) <= max_chunk_chars
            and _json_escaped_utf8_bytes(candidate) <= max_payload_bytes
        ):
            current_lines.append(line)
        else:
            chunks.append("\n".join(current_lines))
            current_lines = [line]

    if current_lines:
        chunks.append("\n".join(current_lines))

    if len(chunks) > max_chunks:
        raise RemoteBridgeError(
            "MAX_CHUNKS_EXCEEDED",
            (
                f"분할된 로그 조각 수({len(chunks)}개)가 프로젝트당 최대 업로드 한도"
                f"({max_chunks}개)를 초과합니다."
            ),
            status_code=400,
        )
    return chunks


def _normalize_mcp_endpoint(raw_url: str) -> str:
    stripped = raw_url.strip().rstrip("/")
    if stripped.endswith("/mcp"):
        return stripped
    return f"{stripped}/mcp"


def _require_remote_config(cfg: Settings) -> tuple[str, str, str]:
    url = cfg.remote_mcp_url.strip()
    key = cfg.remote_mcp_api_key.strip()
    if not url or not key or is_placeholder_secret(key):
        raise RemoteBridgeError(
            "REMOTE_NOT_CONFIGURED",
            (
                "원격 MCP 서버가 설정되지 않았습니다. .env에 "
                "DEVTRACE_REMOTE_MCP_URL과 DEVTRACE_REMOTE_MCP_API_KEY를 설정하세요."
            ),
            status_code=503,
        )
    return _normalize_mcp_endpoint(url), cfg.remote_mcp_api_key_header, key


def _find_remote_bridge_error(exc: BaseException) -> RemoteBridgeError | None:
    if isinstance(exc, RemoteBridgeError):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        for sub in exc.exceptions:
            found = _find_remote_bridge_error(sub)
            if found is not None:
                return found
    return None


def _find_http_status_error(exc: BaseException) -> httpx.HTTPStatusError | None:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        for sub in exc.exceptions:
            found = _find_http_status_error(sub)
            if found is not None:
                return found
    return None


@asynccontextmanager
async def _open_remote_mcp_session(
    cfg: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[Callable[[str, dict[str, Any]], Any]]:
    endpoint_url, header_name, api_key = _require_remote_config(cfg)
    try:
        async with (
            httpx.AsyncClient(
                headers={header_name: api_key},
                transport=transport,
                timeout=60.0,
            ) as http,
            streamable_http_client(endpoint_url, http_client=http) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()

            async def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
                res = await session.call_tool(name, args)
                raw_text = getattr(res.content[0], "text", "{}") if res.content else "{}"
                try:
                    parsed = dict(json.loads(raw_text))
                except json.JSONDecodeError:
                    parsed = {"error": "REMOTE_INVALID_RESPONSE", "message": "원격 응답 형식 오류"}
                err = parsed.get("error")
                _logger.info(
                    "remote_mcp_call tool=%s status=%s",
                    name,
                    f"error:{err}" if err else "ok",
                )
                return parsed

            yield call
    except BaseException as exc:  # noqa: BLE001 - never leak headers, URLs, or secrets
        bridge_err = _find_remote_bridge_error(exc)
        if bridge_err is not None:
            raise bridge_err from (None if bridge_err is exc else exc)
        http_err = _find_http_status_error(exc)
        if http_err is not None:
            status = http_err.response.status_code if http_err.response is not None else 502
            _logger.warning("remote_mcp_http_error status=%s", status)
            if status in {401, 403}:
                raise RemoteBridgeError(
                    "REMOTE_AUTH_FAILED",
                    "원격 MCP 서버 인증에 실패했습니다.",
                    status_code=502,
                ) from http_err
            if status == 429:
                raise RemoteBridgeError(
                    "RATE_LIMIT_EXCEEDED",
                    "원격 MCP 서버 요청 한도를 초과했습니다. 잠시 후 다시 시도하세요.",
                    status_code=429,
                ) from http_err
            raise RemoteBridgeError(
                "REMOTE_UNAVAILABLE",
                "원격 MCP 서버 요청 처리에 실패했습니다.",
                status_code=502,
            ) from http_err
        if isinstance(exc, Exception):
            _logger.warning("remote_mcp_transport_error type=%s", type(exc).__name__)
            raise RemoteBridgeError(
                "REMOTE_UNAVAILABLE",
                "원격 MCP 서버에 연결할 수 없습니다.",
                status_code=502,
            ) from exc
        raise


def _raise_if_remote_error(
    payload: dict[str, Any], *, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    err_code = payload.get("error")
    if err_code:
        msg = mask_sensitive_text(str(payload.get("message") or err_code))
        status = 404 if err_code == "PROJECT_NOT_FOUND" else 400
        raise RemoteBridgeError(
            code=str(err_code),
            message=msg,
            status_code=status,
            details=details or {},
        )
    return payload


async def create_remote_private_project(
    cfg: Settings,
    *,
    name: str,
    consent_to_store_masked_excerpts: bool,
    consent_to_builder_processing: bool,
    consent_to_third_party_llm: bool,
    repository_url: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Create a private project on the remote contest MCP server."""
    args: dict[str, Any] = {
        "name": name,
        "consent_to_store_masked_excerpts": consent_to_store_masked_excerpts,
        "consent_to_builder_processing": consent_to_builder_processing,
        "consent_to_third_party_llm": consent_to_third_party_llm,
    }
    if repository_url and repository_url.strip():
        args["repository_url"] = repository_url.strip()

    async with _open_remote_mcp_session(cfg, transport=transport) as call:
        res = _raise_if_remote_error(await call("create_private_project", args))

    res.setdefault("retention_notice", RETENTION_NOTICE)
    return res


async def preview_remote_session_logs(
    cfg: Settings,
    *,
    project_id: str,
    project_token: str,
    content: str,
    log_format: str = "claude_code_jsonl",
    redact_terms: list[str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Split log on line boundaries and preview each chunk via remote MCP."""
    chunks = split_log_into_chunks(
        content,
        max_chunk_chars=cfg.private_log_max_chunk_chars,
        max_request_bytes=cfg.mcp_max_request_bytes,
        max_chunks=cfg.private_log_max_chunks,
    )
    chunk_results: list[dict[str, Any]] = []
    async with _open_remote_mcp_session(cfg, transport=transport) as call:
        for idx, chunk_text in enumerate(chunks, start=1):
            args: dict[str, Any] = {
                "project_id": project_id,
                "project_token": project_token,
                "content": chunk_text,
                "log_format": log_format,
            }
            if redact_terms:
                args["redact_terms"] = redact_terms
            res = _raise_if_remote_error(await call("preview_session_log", args))
            chunk_results.append(
                {
                    "chunk_index": idx,
                    "char_count": len(chunk_text),
                    "masked_preview": res.get("masked_preview", []),
                    "findings": res.get("findings", {"total": 0, "by_type": {}}),
                    "truncation": res.get("truncation", {}),
                    "preview_token": res.get("preview_token", ""),
                    "expires_in_seconds": res.get("expires_in_seconds", 600),
                    "processing_disclosure": res.get("processing_disclosure"),
                }
            )
    return {
        "project_id": project_id,
        "log_format": log_format,
        "total_chunks": len(chunk_results),
        "chunks": chunk_results,
        "retention_notice": RETENTION_NOTICE,
    }


async def confirm_remote_session_logs(
    cfg: Settings,
    *,
    project_id: str,
    project_token: str,
    content: str,
    preview_tokens: list[str],
    log_format: str = "claude_code_jsonl",
    redact_terms: list[str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Confirm and store previewed log chunks sequentially on the remote server."""
    chunks = split_log_into_chunks(
        content,
        max_chunk_chars=cfg.private_log_max_chunk_chars,
        max_request_bytes=cfg.mcp_max_request_bytes,
        max_chunks=cfg.private_log_max_chunks,
    )
    if len(preview_tokens) != len(chunks):
        raise RemoteBridgeError(
            "PREVIEW_TOKEN_COUNT_MISMATCH",
            (
                f"미리보기 토큰 개수({len(preview_tokens)}개)와 로그 조각 수({len(chunks)}개)가 "
                "일치하지 않습니다. 미리보기를 다시 실행하세요."
            ),
            status_code=400,
        )

    confirmed_chunks = 0
    stored_messages = 0
    remaining_chunks = 0
    total_messages = 0
    truncated = False

    async with _open_remote_mcp_session(cfg, transport=transport) as call:
        pairs = zip(chunks, preview_tokens, strict=True)
        for idx, (chunk_text, p_token) in enumerate(pairs, start=1):
            args: dict[str, Any] = {
                "project_id": project_id,
                "project_token": project_token,
                "content": chunk_text,
                "log_format": log_format,
                "mode": "confirm",
                "preview_token": p_token,
            }
            if redact_terms:
                args["redact_terms"] = redact_terms
            try:
                res = _raise_if_remote_error(
                    await call("submit_session_log", args),
                    details={
                        "confirmed_chunks": confirmed_chunks,
                        "total_chunks": len(chunks),
                        "failed_chunk_index": idx,
                        "stored_messages": stored_messages,
                    },
                )
            except RemoteBridgeError as exc:
                if not exc.details:
                    exc.details = {
                        "confirmed_chunks": confirmed_chunks,
                        "total_chunks": len(chunks),
                        "failed_chunk_index": idx,
                        "stored_messages": stored_messages,
                    }
                raise
            confirmed_chunks += 1
            stored_messages += int(res.get("stored_messages") or 0)
            remaining_chunks = int(res.get("remaining_chunks") or 0)
            # The confirm response has no remaining_messages (only the preview's truncation
            # block does); report the server's stored total instead of a fabricated 0.
            total_messages = int(res.get("total_messages") or 0)
            truncated = truncated or bool(res.get("truncated"))

    return {
        "project_id": project_id,
        "confirmed_chunks": confirmed_chunks,
        "total_chunks": len(chunks),
        "stored_messages": stored_messages,
        "remaining_chunks": remaining_chunks,
        "total_messages": total_messages,
        "truncated": truncated,
        "retention_notice": RETENTION_NOTICE,
    }


async def get_remote_project_status(
    cfg: Settings,
    *,
    project_id: str,
    project_token: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Fetch remote analysis progress using read-only MCP tools."""
    auth_args = {"project_id": project_id, "project_token": project_token}
    async with _open_remote_mcp_session(cfg, transport=transport) as call:
        report = _raise_if_remote_error(await call("get_contribution_report", auth_args))
        manifest = _raise_if_remote_error(await call("export_private_project", auth_args))

    counts = manifest.get("tables") or {}
    total_messages = int(report.get("total_messages") or counts.get("evidence") or 0)
    analyzed_messages = int(report.get("analyzed_messages") or 0)
    unanalyzed_messages = int(
        report.get("unanalyzed_messages")
        if report.get("unanalyzed_messages") is not None
        else max(0, total_messages - analyzed_messages)
    )
    events_count = int(report.get("event_count") or counts.get("development_events") or 0)
    decisions_count = int(report.get("decision_count") or counts.get("decision_records") or 0)
    status_counts = report.get("status_counts") or {}
    claims_count = int(sum(status_counts.values()) or counts.get("claims") or 0)
    runs_count = int(counts.get("agent_runs") or 0)
    analysis_completed = (runs_count > 0 or events_count > 0 or decisions_count > 0) and (
        unanalyzed_messages == 0
    )
    proj_meta = manifest.get("project") or {}

    return {
        "project_id": project_id,
        "name": mask_sensitive_text(str(proj_meta.get("name") or "")),
        "analysis_completed": analysis_completed,
        "total_messages": total_messages,
        "analyzed_messages": analyzed_messages,
        "unanalyzed_messages": unanalyzed_messages,
        "events_count": events_count,
        "decisions_count": decisions_count,
        "claims_count": claims_count,
        "runs_count": runs_count,
        "retention_notice": RETENTION_NOTICE,
    }


async def import_remote_private_project(
    cfg: Settings,
    db: Session,
    *,
    project_id: str,
    project_token: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Export a remote private project over MCP and import it as a new local project."""
    try:
        async with _open_remote_mcp_session(cfg, transport=transport) as call:
            manifest, tables = await fetch_export(
                call, project_id=project_id, project_token=project_token
            )
        local_project_id = import_exported_project(db, manifest=manifest, tables=tables)
    except ImportIntegrityError as exc:
        raise RemoteBridgeError(
            "IMPORT_INTEGRITY_ERROR",
            mask_sensitive_text(str(exc)),
            status_code=400,
        ) from exc
    except SQLAlchemyError as exc:
        # TC-68: never surface SQL text or row values; the import already rolled back.
        _logger.warning("Local import DB write failed: %s", type(exc).__name__)
        raise RemoteBridgeError(
            "LOCAL_DB_ERROR",
            "로컬 DB에 가져온 결과를 쓰지 못했습니다(변경 없음). DB 파일을 백업한 뒤 "
            "backend 폴더에서 `alembic upgrade head`로 스키마를 최신으로 맞추고 다시 시도하세요.",
            status_code=500,
        ) from exc

    return {
        "local_project_id": local_project_id,
        "remote_project_id": project_id,
        "visibility": IMPORTED_VISIBILITY,
        "tables": manifest.get("tables") or {},
        "retention_notice": RETENTION_NOTICE,
    }
