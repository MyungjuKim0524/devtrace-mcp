"""Shared security, rate-limiting, pagination, and response-cap helpers for contest MCP."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time
from collections import defaultdict, deque
from collections.abc import Sequence
from typing import Any


def verify_api_key_header(provided: str | None, expected: str) -> bool:
    """Compare API key header in constant time to prevent timing side-channels."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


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


def _json_len(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, default=str))


def cap_tool_response(payload: dict[str, Any], *, max_chars: int = 16000) -> dict[str, Any]:
    """Enforce serialized JSON character cap on MCP tool responses."""
    if _json_len(payload) <= max_chars:
        return payload

    capped = dict(payload)
    capped["truncated"] = True

    # 1) If paginated list envelope, pop trailing items until it fits.
    if isinstance(capped.get("items"), list):
        items = list(capped["items"])
        offset = int(capped.get("offset", 0)) if isinstance(capped.get("offset"), int) else 0
        while items and _json_len({**capped, "items": items}) > max_chars:
            items.pop()
        capped["items"] = items
        if items:
            capped["has_more"] = True
            capped["next_cursor"] = encode_cursor(offset + len(items))
        if _json_len(capped) <= max_chars:
            return capped

    # 2) Trim known large text fields if present.
    for key in ("safe_excerpt", "summary", "content", "diff", "message"):
        val = capped.get(key)
        if isinstance(val, str) and len(val) > 120:
            capped[key] = val[: max(80, max_chars // 4)] + "...[truncated]"
            if _json_len(capped) <= max_chars:
                return capped

    # 3) Final fallback envelope guaranteed within max_chars.
    fallback = {
        "truncated": True,
        "error": "RESPONSE_TOO_LARGE",
        "message": "Response exceeded max_chars limit; narrow query or page size.",
    }
    if _json_len(fallback) <= max_chars:
        return fallback
    return {"truncated": True}
