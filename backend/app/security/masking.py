"""Secret and PII masking utilities for traces, logs, LLM guard, and API errors."""

from __future__ import annotations

import re

from pydantic import BaseModel

_PEM_RE = re.compile(r"-----BEGIN [A-Z ]+-----[\s\S]*?-----END [A-Z ]+-----")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api_key|secret_key|secret|token|password|passwd|private_key)"
    r"\s*([:=])\s*(['\"]?)(?!\[MASKED:)([^\s'\"]{6,})\3"
)
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"ghp_[A-Za-z0-9]{10,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{10,}"),
]
# Lengths bounded by RFC 5321 (local <=64, domain <=253) so long unbroken tokens
# (base64, minified code) are scanned in linear time; unbounded `+` was O(n^2) (T01-23).
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}")
_KR_PHONE_RE = re.compile(
    r"(?<!\w)(?:01[016789]-\d{3,4}-\d{4}|01[016789]\d{7,8}|0\d{1,2}-\d{3,4}-\d{4})(?!\w)"
)
_WIN_HOME_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+", re.IGNORECASE)
_POSIX_HOME_RE = re.compile(r"/(?:Users|home)/[^/\s\"']+")


class ScanFindingResult(BaseModel):
    finding_id: str
    locator: str
    pattern_type: str
    excluded: bool = False


def mask_sensitive_text(text: str) -> str:
    """Mask secrets (PEM, JWT, key=value, tokens), emails, Korean phones, and home paths."""
    masked = _PEM_RE.sub("[MASKED:pem]", text)
    masked = _JWT_RE.sub("[MASKED:jwt]", masked)
    for pattern in _SECRET_PATTERNS:
        masked = pattern.sub("[MASKED:secret]", masked)
    masked = _KV_SECRET_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}[MASKED:secret]{m.group(3)}",
        masked,
    )
    masked = _EMAIL_RE.sub("[MASKED:email]", masked)
    masked = _KR_PHONE_RE.sub("[MASKED:phone]", masked)
    masked = _WIN_HOME_RE.sub("[MASKED:home_path]", masked)
    masked = _POSIX_HOME_RE.sub("[MASKED:home_path]", masked)
    return masked


def detect_sensitive_types(text: str) -> list[str]:
    """Detect sensitive pattern categories without returning raw secret values."""
    found: list[str] = []
    if _PEM_RE.search(text):
        found.append("PEM_BLOCK")
    if _JWT_RE.search(text):
        found.append("JWT_TOKEN")
    if any(p.search(text) for p in _SECRET_PATTERNS) or _KV_SECRET_RE.search(text):
        found.append("SECRET_TOKEN")
    if _EMAIL_RE.search(text):
        found.append("EMAIL")
    if _KR_PHONE_RE.search(text):
        found.append("KR_PHONE")
    if _WIN_HOME_RE.search(text) or _POSIX_HOME_RE.search(text):
        found.append("HOME_PATH")
    return found


def scan_sensitive_findings(text: str, locator: str) -> list[ScanFindingResult]:
    """Return masked finding metadata (G-04) without storing raw values."""
    return [
        ScanFindingResult(
            finding_id=f"scan-{idx}",
            locator=locator,
            pattern_type=f"{ptype} [MASKED]",
            excluded=False,
        )
        for idx, ptype in enumerate(detect_sensitive_types(text), start=1)
    ]
