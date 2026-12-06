"""Secret and PII masking utilities for traces, logs, LLM guard, and API errors."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from pydantic import BaseModel

_PEM_RE = re.compile(r"-----BEGIN [A-Z ]+-----[\s\S]*?-----END [A-Z ]+-----")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api_key|apikey|api-key|x-api-key|access_key|secret_key|secret|token|access_token"
    r"|refresh_token|auth_token|session_token|bearer_token"
    r"|client_secret|password|passwd|db_password|private_key|credential|credentials"
    r"|aws_secret_access_key)"
    r"\s*([:=])\s*(['\"]?)(?!\[MASKED:)([^\s'\"]{6,256})\3"
)
_URL_CRED_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.-]{0,20}://)(?!\[MASKED:credentials\]@)"
    r"([^/\s:@]{0,64}:[^/\s@]{1,128}@)([^\s\"'<>|]{1,512})"
)
_SECRET_PATTERNS = [
    re.compile(
        r"(?i)\bAuthorization\s*:\s*(?:Bearer|Basic|Token|ApiKey|Digest)\s+[^\s\"'<>]{6,256}"
    ),
    re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9+/=._-]{10,256}"),
    re.compile(r"sk-[A-Za-z0-9_-]{8,256}"),
    re.compile(r"ghp_[A-Za-z0-9]{10,128}"),
    # TC-11: other GitHub token kinds, Google API keys, Hugging Face and Slack tokens.
    re.compile(r"gh[ousr]_[A-Za-z0-9]{20,128}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,128}"),
    re.compile(r"\bgl(?:pat|oas|dt|rt)-[A-Za-z0-9_-]{20,100}\b"),
    re.compile(r"AIza[0-9A-Za-z_-]{30,128}"),
    re.compile(r"\bya29\.[0-9A-Za-z_-]{20,256}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,128}"),
    re.compile(r"xox[abprs]-[A-Za-z0-9-]{10,200}"),
    re.compile(r"\bxapp-\d-[A-Za-z0-9-]{10,200}\b"),
    re.compile(
        r"https://hooks\.slack\.com/services/T[A-Za-z0-9_]{4,32}/B[A-Za-z0-9_]{4,32}/[A-Za-z0-9_]{10,64}"
    ),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    # Stripe secret/restricted keys, npm and PyPI publish tokens.
    re.compile(r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{16,128}\b"),
    re.compile(r"\bnpm_[A-Za-z0-9]{36}\b"),
    re.compile(r"\bpypi-AgE[A-Za-z0-9_-]{40,256}"),
]
# Lengths bounded by RFC 5321 (local <=64, domain <=253) so long unbroken tokens
# (base64, minified code) are scanned in linear time; unbounded `+` was O(n^2) (T01-23).
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}")
# Korean resident / foreigner registration number (YYMMDD-Sxxxxxx). The hyphen is required
# so 13-digit values such as millisecond timestamps are not masked.
_KR_RRN_RE = re.compile(
    r"(?<!\d)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\s?-\s?[1-8]\d{6}(?!\d)"
)
_KR_PHONE_RE = re.compile(
    r"(?<!\w)(?:01[016789]-\d{3,4}-\d{4}|01[016789]\d{7,8}|0\d{1,2}-\d{3,4}-\d{4})(?!\w)"
)
_INTL_PHONE_RE = re.compile(
    r"(?<![\w+])\+[1-9]\d{0,2}(?:(?:[\s.-]?\(\d{1,4}\)|[\s.-]\d{1,4}){2,5}|\d{7,14})(?!\w)"
)
_WIN_HOME_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:[/\\]Users[/\\][^\s\"'<>|]+", re.IGNORECASE
)
_POSIX_HOME_RE = re.compile(r"/(?:Users|home)/[^\s\"'<>|]+")
_WIN_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[/\\][^\s\"'<>|]+")
_UNC_PATH_RE = re.compile(r"\\\\[A-Za-z0-9_.-]+\\[^\s\"'<>|]+")


class ScanFindingResult(BaseModel):
    finding_id: str
    locator: str
    pattern_type: str
    excluded: bool = False


def mask_sensitive_text(text: str) -> str:
    """Mask secrets (PEM, JWT, URL creds, auth headers, tokens), emails, phones, and paths."""
    masked = _PEM_RE.sub("[MASKED:pem]", text)
    masked = _JWT_RE.sub("[MASKED:jwt]", masked)
    masked = _URL_CRED_RE.sub(r"\1[MASKED:credentials]@\3", masked)
    for pattern in _SECRET_PATTERNS:
        masked = pattern.sub("[MASKED:secret]", masked)
    masked = _KV_SECRET_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}[MASKED:secret]{m.group(3)}",
        masked,
    )
    masked = _EMAIL_RE.sub("[MASKED:email]", masked)
    masked = _KR_RRN_RE.sub("[MASKED:rrn]", masked)
    masked = _KR_PHONE_RE.sub("[MASKED:phone]", masked)
    masked = _INTL_PHONE_RE.sub("[MASKED:phone]", masked)
    masked = _WIN_HOME_RE.sub("[MASKED:home_path]", masked)
    masked = _POSIX_HOME_RE.sub("[MASKED:home_path]", masked)
    masked = _WIN_ABS_PATH_RE.sub("[MASKED:abs_path]", masked)
    masked = _UNC_PATH_RE.sub("[MASKED:abs_path]", masked)
    return masked


def sanitize_repository_ref_for_display(source_type: str, repository_ref: str) -> str:
    """Return a safe display value for repository_ref without leaking local paths or URL creds."""
    cleaned = repository_ref.strip()
    if source_type == "local_path":
        if cleaned.startswith(("local://", "seed://")):
            return mask_sensitive_text(cleaned)
        parts = [p for p in re.split(r"[/\\]+", cleaned) if p]
        basename = parts[-1] if parts else ""
        if not basename or re.fullmatch(r"[A-Za-z]:", basename):
            return "local://repository"
        masked_base = mask_sensitive_text(basename)
        if not masked_base or masked_base in {"[MASKED:home_path]", "[MASKED:abs_path]"}:
            return "local://repository"
        return f"local://{masked_base}"

    if source_type == "remote_url":
        try:
            parsed = urlsplit(cleaned)
            if parsed.scheme and parsed.hostname:
                netloc = parsed.hostname
                if parsed.port:
                    netloc = f"{netloc}:{parsed.port}"
                rebuilt = f"{parsed.scheme}://{netloc}{parsed.path}"
                return mask_sensitive_text(rebuilt)
        except ValueError:
            pass
        return mask_sensitive_text(cleaned)

    if (
        _WIN_ABS_PATH_RE.match(cleaned)
        or _POSIX_HOME_RE.match(cleaned)
        or _UNC_PATH_RE.match(cleaned)
        or cleaned.startswith("/")
    ):
        parts = [p for p in re.split(r"[/\\]+", cleaned) if p]
        basename = parts[-1] if parts else ""
        masked_base = mask_sensitive_text(basename) if basename else ""
        if not masked_base or masked_base in {"[MASKED:home_path]", "[MASKED:abs_path]"}:
            return "archive://repository"
        return f"archive://{masked_base}"
    return mask_sensitive_text(cleaned)


def detect_sensitive_types(text: str) -> list[str]:
    """Detect sensitive pattern categories without returning raw secret values."""
    found: list[str] = []
    if _PEM_RE.search(text):
        found.append("PEM_BLOCK")
    if _JWT_RE.search(text):
        found.append("JWT_TOKEN")
    if any(p.search(text) for p in _SECRET_PATTERNS) or _KV_SECRET_RE.search(text):
        found.append("SECRET_TOKEN")
    if _URL_CRED_RE.search(text):
        found.append("CREDENTIALS_URL")
    if _EMAIL_RE.search(text):
        found.append("EMAIL")
    if _KR_RRN_RE.search(text):
        found.append("KR_RRN")
    if _KR_PHONE_RE.search(text) or _INTL_PHONE_RE.search(text):
        found.append("KR_PHONE")
    if (
        _WIN_HOME_RE.search(text)
        or _POSIX_HOME_RE.search(text)
        or _WIN_ABS_PATH_RE.search(text)
        or _UNC_PATH_RE.search(text)
    ):
        found.append("HOME_PATH")
    return found


def count_sensitive_findings(text: str) -> dict[str, int]:
    """Count sensitive pattern matches per category without returning raw secret values."""
    counts: dict[str, int] = {}

    def _add(name: str, matches: int) -> None:
        if matches > 0:
            counts[name] = counts.get(name, 0) + matches

    _add("PEM_BLOCK", len(_PEM_RE.findall(text)))
    _add("JWT_TOKEN", len(_JWT_RE.findall(text)))
    secret_hits = sum(len(p.findall(text)) for p in _SECRET_PATTERNS) + len(
        _KV_SECRET_RE.findall(text)
    )
    _add("SECRET_TOKEN", secret_hits)
    _add("CREDENTIALS_URL", len(_URL_CRED_RE.findall(text)))
    _add("EMAIL", len(_EMAIL_RE.findall(text)))
    _add("KR_RRN", len(_KR_RRN_RE.findall(text)))
    _add("KR_PHONE", len(_KR_PHONE_RE.findall(text)) + len(_INTL_PHONE_RE.findall(text)))
    path_hits = (
        len(_WIN_HOME_RE.findall(text))
        + len(_POSIX_HOME_RE.findall(text))
        + len(_WIN_ABS_PATH_RE.findall(text))
        + len(_UNC_PATH_RE.findall(text))
    )
    _add("HOME_PATH", path_hits)
    return counts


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
