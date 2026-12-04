"""Claude Code session JSONL parser skeleton (T01-05, ADR-015)."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from app.domain.source_kinds import (
    SOURCE_KIND_CLAUDE_CODE_JSONL,
    SOURCE_KIND_PLAIN_TEXT_LOG,
)


class LogParseError(ValueError):
    """Raised when a JSONL log line cannot be parsed or lacks required structure."""


def normalize_speaker_role(role: str | None) -> str:
    """Normalize parsed log speaker role to user | assistant | unknown (TC-34)."""
    normalized = (role or "").strip().lower()
    if normalized in {"user", "assistant"}:
        return normalized
    return "unknown"


class ParsedLogMessage(BaseModel):
    message_id: str
    role: str
    timestamp: str | None = None
    locator: str
    text: str
    tool_names: list[str] = Field(default_factory=list)


class ParsedSessionLog(BaseModel):
    source_tool: str = SOURCE_KIND_CLAUDE_CODE_JSONL
    format_version: str
    session_id: str
    messages: list[ParsedLogMessage] = Field(default_factory=list)
    skipped_metadata_count: int = 0
    skipped_by_type: dict[str, int] = Field(default_factory=dict)
    deferred_attachment_count: int = 0


def _extract_content_and_tools(content: Any) -> tuple[str, list[str]]:
    if isinstance(content, str):
        return content, []
    if isinstance(content, list):
        texts: list[str] = []
        tools: list[str] = []
        for block in content:
            if isinstance(block, str):
                texts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    texts.append(block["text"])
                elif btype == "tool_use":
                    name = block.get("name")
                    if isinstance(name, str):
                        tools.append(name)
                elif btype == "tool_result":
                    nested_text, nested_tools = _extract_content_and_tools(block.get("content", ""))
                    if nested_text:
                        texts.append(nested_text)
                    tools.extend(nested_tools)
        return "\n".join(texts), tools
    return "", []


def parse_claude_code_jsonl(
    raw_text: str,
    format_version: str = "claude-code-jsonl-v1",
) -> ParsedSessionLog:
    """Parse Claude Code JSONL lines, ignoring unknown fields and recording format_version."""
    messages: list[ParsedLogMessage] = []
    session_id = "unknown-session"
    skipped_metadata_count = 0
    skipped_by_type: dict[str, int] = {}
    deferred_attachment_count = 0

    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise LogParseError(f"Invalid JSON at line {line_no}") from exc

        if not isinstance(rec, dict):
            raise LogParseError(f"Expected JSON object at line {line_no}")

        sid = rec.get("sessionId") or rec.get("session_id")
        if isinstance(sid, str) and sid.strip():
            session_id = sid.strip()

        if not isinstance(rec.get("message"), dict):
            rec_type = rec.get("type")
            if isinstance(rec_type, str) and rec_type not in {"user", "assistant"}:
                skipped_metadata_count += 1
                if rec_type == "attachment":
                    deferred_attachment_count += 1
                    skipped_by_type["attachment(deferred)"] = (
                        skipped_by_type.get("attachment(deferred)", 0) + 1
                    )
                else:
                    skipped_by_type[rec_type] = skipped_by_type.get(rec_type, 0) + 1
                continue
            raise LogParseError(f"Missing 'message' object at line {line_no}")

        msg_obj = rec["message"]
        role = str(msg_obj.get("role") or rec.get("type") or "unknown")
        msg_id = str(rec.get("uuid") or f"line-{line_no}")
        ts = rec.get("timestamp") if isinstance(rec.get("timestamp"), str) else None
        text, tool_names = _extract_content_and_tools(msg_obj.get("content", ""))

        messages.append(
            ParsedLogMessage(
                message_id=msg_id,
                role=role,
                timestamp=ts,
                locator=f"log:{session_id}#{msg_id}",
                text=text,
                tool_names=tool_names,
            )
        )

    if not messages:
        raise LogParseError("No log records found in JSONL input.")

    return ParsedSessionLog(
        format_version=format_version,
        session_id=session_id,
        messages=messages,
        skipped_metadata_count=skipped_metadata_count,
        skipped_by_type=skipped_by_type,
        deferred_attachment_count=deferred_attachment_count,
    )


def parse_plain_text_log(
    raw_text: str,
    *,
    source_external_id: str,
    format_version: str = "plain-text-v1",
) -> ParsedSessionLog:
    """Parse plain text lines into ParsedSessionLog (1 non-empty line = 1 unknown-role message)."""
    messages: list[ParsedLogMessage] = []
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        msg_id = f"line-{line_no}"
        messages.append(
            ParsedLogMessage(
                message_id=msg_id,
                role="unknown",
                timestamp=None,
                locator=f"log:{source_external_id}#{msg_id}",
                text=stripped,
                tool_names=[],
            )
        )

    if not messages:
        raise LogParseError("No non-empty lines found in plain_text input.")

    return ParsedSessionLog(
        source_tool=SOURCE_KIND_PLAIN_TEXT_LOG,
        format_version=format_version,
        session_id=source_external_id,
        messages=messages,
    )
