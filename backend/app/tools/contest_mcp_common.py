"""Shared security, rate-limiting, pagination, and response-cap helpers for contest MCP."""

from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import json
import threading
import time
from collections import defaultdict, deque
from collections.abc import Sequence
from typing import Any

import pydantic_core


def verify_api_key_header(provided: str | None, expected: str) -> bool:
    """Compare API key header in constant time to prevent timing side-channels."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


# ADR-033: JSON-RPC methods answered without the API key so the hosting platform's automatic
# review (and any MCP client) can connect and read the tool list. Tool execution (`tools/call`)
# and everything else still require the key.
PUBLIC_MCP_METHODS = frozenset({"initialize", "notifications/initialized", "ping", "tools/list"})


def is_public_mcp_request(body: bytes) -> bool:
    """True only for a single JSON-RPC message whose method is in PUBLIC_MCP_METHODS."""
    try:
        message = json.loads(body)
    except (ValueError, RecursionError):
        return False
    if not isinstance(message, dict):
        return False  # batches and scalars are never public
    method = message.get("method")
    return isinstance(method, str) and method in PUBLIC_MCP_METHODS


class SlidingWindowRateLimiter:
    """In-memory per-key sliding-window rate limiter (keyed by SHA-256 hash)."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self._max_requests = max(1, max_requests)
        self._window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_record(self, api_key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) and record request if allowed."""
        key_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
        ts = time.monotonic() if now is None else now
        cutoff = ts - self._window_seconds

        with self._lock:
            bucket = self._buckets[key_digest]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                oldest = bucket[0]
                retry_after = max(1, int(self._window_seconds - (ts - oldest)) + 1)
                return False, retry_after
            bucket.append(ts)
            return True, 0


def encode_cursor(offset: int) -> str:
    """Encode a non-negative integer offset into an opaque base64url cursor."""
    if offset < 0:
        raise ValueError("Cursor offset must be non-negative.")
    raw = json.dumps({"o": offset}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(cursor: str | None) -> int:
    """Decode an opaque cursor back into a non-negative integer offset."""
    if cursor is None or not cursor.strip():
        return 0
    padded = cursor.strip() + "=" * (-len(cursor.strip()) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        offset = int(data["o"])
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
        raise ValueError("Invalid pagination cursor.") from exc
    if offset < 0:
        raise ValueError("Cursor offset must be non-negative.")
    return offset


def paginate_items[T](
    items: Sequence[T],
    *,
    cursor: str | None = None,
    limit: int | None = None,
    default_limit: int = 20,
    max_limit: int = 50,
) -> dict[str, Any]:
    """Slice items using cursor-based pagination and return a standard page envelope."""
    offset = decode_cursor(cursor)
    effective_limit = default_limit if limit is None else max(1, min(limit, max_limit))
    total_count = len(items)
    page = list(items[offset : offset + effective_limit])
    next_offset = offset + len(page)
    has_more = next_offset < total_count
    return {
        "items": page,
        "offset": offset,
        "total_count": total_count,
        "has_more": has_more,
        "next_cursor": encode_cursor(next_offset) if has_more else None,
    }


def _json_len(value: Any) -> int:
    """Length of the text the client actually receives.

    FastMCP serializes dict results with ``pydantic_core.to_json(..., indent=2)``; measuring
    compact JSON under-counted by 5~25% so a capped response could still exceed the builder's
    6,000-character tool-result limit and arrive cut off mid-JSON (2026-12-05 builder answer).
    """
    return len(pydantic_core.to_json(value, fallback=str, indent=2).decode())


def response_text_length(value: Any) -> int:
    """Public alias: characters the MCP client receives for this tool result."""
    return _json_len(value)


def _collect_nested_lists(
    node: Any,
    *,
    prefix: str = "",
    depth: int = 0,
    out: list[tuple[str, list[Any]]] | None = None,
) -> list[tuple[str, list[Any]]]:
    """Collect lists in dicts up to depth 3, excluding top-level 'items'/'truncated_fields'."""
    if out is None:
        out = []
    if depth >= 3 or not isinstance(node, dict):
        return out
    for key in sorted(node.keys(), key=lambda k: str(k)):
        key_str = str(key)
        if depth == 0 and key_str in ("items", "truncated_fields"):
            continue
        val = node[key]
        path = f"{prefix}.{key_str}" if prefix else key_str
        if isinstance(val, list):
            if len(val) > 1:
                out.append((path, val))
        elif isinstance(val, dict):
            _collect_nested_lists(val, prefix=path, depth=depth + 1, out=out)
    return out


def _collect_nested_strings(
    node: Any,
    *,
    prefix: str = "",
    depth: int = 0,
    out: list[tuple[str, dict[Any, Any] | list[Any], Any, str]] | None = None,
) -> list[tuple[str, dict[Any, Any] | list[Any], Any, str]]:
    """Collect strings up to depth 3 with parent container and key/index."""
    if out is None:
        out = []
    if depth >= 3:
        return out
    if isinstance(node, dict):
        for key in sorted(node.keys(), key=lambda k: str(k)):
            key_str = str(key)
            if depth == 0 and key_str in ("truncated", "truncated_fields"):
                continue
            val = node[key]
            path = f"{prefix}.{key_str}" if prefix else key_str
            if isinstance(val, str):
                out.append((path, node, key, val))
            elif isinstance(val, (dict, list)):
                _collect_nested_strings(val, prefix=path, depth=depth + 1, out=out)
    elif isinstance(node, list):
        for idx, val in enumerate(node):
            path = f"{prefix}[{idx}]"
            if isinstance(val, str):
                out.append((path, node, idx, val))
            elif isinstance(val, (dict, list)):
                _collect_nested_strings(val, prefix=path, depth=depth + 1, out=out)
    return out


def _is_preservable_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, bool):
        return True
    if isinstance(val, (int, float)):
        return True
    if isinstance(val, str):
        return len(val) <= 200
    return False


def cap_tool_response(payload: dict[str, Any], *, max_chars: int = 16000) -> dict[str, Any]:
    """Enforce serialized JSON character cap on MCP tool responses."""
    if _json_len(payload) <= max_chars:
        return payload

    capped = copy.deepcopy(payload)
    capped["truncated"] = True

    # 1) If paginated list envelope, pop trailing items until it fits.
    if isinstance(capped.get("items"), list):
        items = list(capped["items"])
        original_count = len(items)
        offset = int(capped.get("offset", 0)) if isinstance(capped.get("offset"), int) else 0
        def _page(kept: list[Any]) -> dict[str, Any]:
            # Measure with the has_more/next_cursor that will actually be sent; checking
            # without them let a borderline page overflow and fall through to the error
            # fallback, losing every item (found in TC-21 review).
            page = {**capped, "items": kept}
            if len(kept) < original_count:
                page["has_more"] = True
                page["next_cursor"] = encode_cursor(offset + len(kept))
            return page

        while len(items) > 1 and _json_len(_page(items)) > max_chars:
            items.pop()
        capped = _page(items)
        if _json_len(capped) <= max_chars:
            return capped

    # 2) Trim known large text fields if present.
    step2_trimmed_orig_lens: dict[str, int] = {}
    for key in ("safe_excerpt", "summary", "content", "diff", "message"):
        val = capped.get(key)
        if isinstance(val, str) and len(val) > 120:
            step2_trimmed_orig_lens[key] = len(val)
            capped[key] = val[: max(80, max_chars // 4)] + "...[truncated]"
            if _json_len(capped) <= max_chars:
                return capped

    truncated_fields: dict[str, dict[str, int]] = {}
    if isinstance(capped.get("truncated_fields"), dict):
        truncated_fields = dict(capped["truncated_fields"])

    # 2a) Reduce nested lists (excluding top-level 'items') up to depth 3 by halving the longest.
    original_list_totals: dict[str, int] = {}
    while (
        _json_len({**capped, "truncated_fields": truncated_fields} if truncated_fields else capped)
        > max_chars
    ):
        candidates = _collect_nested_lists(capped)
        if not candidates:
            break
        target_path, target_list = min(
            candidates,
            key=lambda item: (-_json_len(item[1]), item[0]),
        )

        if target_path not in original_list_totals:
            original_list_totals[target_path] = len(target_list)
        keep_count = max(1, len(target_list) // 2)
        del target_list[keep_count:]
        truncated_fields[target_path] = {
            "kept": keep_count,
            "total": original_list_totals[target_path],
        }
        capped["truncated_fields"] = truncated_fields
        if _json_len(capped) <= max_chars:
            return capped

    # 2b) Truncate long strings up to depth 3, longest first.
    keep_str_len = max(80, max_chars // 20)
    suffix = "...[truncated]"
    string_entries = _collect_nested_strings(capped)
    # Sort by current length descending, then path ascending for determinism.
    string_entries.sort(key=lambda item: (-len(item[3]), item[0]))
    for path, parent, key_or_idx, val in string_entries:
        if len(val) <= keep_str_len + len(suffix):
            continue
        orig_len = step2_trimmed_orig_lens.get(path, len(val))
        parent[key_or_idx] = val[:keep_str_len] + suffix
        truncated_fields[path] = {"truncated_chars": orig_len - keep_str_len}
        capped["truncated_fields"] = truncated_fields
        if _json_len(capped) <= max_chars:
            return capped

    # 3) Final fallback envelope guaranteed within max_chars, preserving top-level scalars.
    fallback: dict[str, Any] = {
        "truncated": True,
        "error": "RESPONSE_TOO_LARGE",
        "message": "Response exceeded max_chars limit; narrow query or page size.",
    }
    if _json_len(fallback) > max_chars:
        return {"truncated": True}

    for key in sorted(payload.keys(), key=lambda k: str(k)):
        key_str = str(key)
        if key_str in ("truncated", "error", "message", "truncated_fields"):
            continue
        val = payload[key]
        if not _is_preservable_scalar(val):
            continue
        candidate = {**fallback, key_str: val}
        if _json_len(candidate) <= max_chars:
            fallback[key_str] = val

    return fallback
