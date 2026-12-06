"""Server-injected tool scope and sensitive-file exclusion guards (T01-07~11)."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from pydantic import BaseModel, Field

_SENSITIVE_DIR_NAMES = frozenset({"secrets", "private", "raw_logs", ".git", ".ssh", ".aws"})
# Credential files that must never be read even inside allowed_scope (lower-case names).
_SENSITIVE_FILE_NAMES = frozenset(
    {
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        ".npmrc",
        ".pypirc",
        ".netrc",
        "_netrc",
        ".htpasswd",
        ".git-credentials",
        "credentials.json",
        "service-account.json",
    }
)
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx")


class ToolScopeError(PermissionError):
    """Raised when a tool call attempts to access outside allowed_scope or a sensitive file."""


class ToolScopeContext(BaseModel):
    """Server-injected context that LLM inputs cannot override."""

    project_id: str
    baseline_commit: str
    allowed_scope: list[str] = Field(default_factory=list)
    repo_root: Path | None = None


def normalize_rel_path(raw_path: str) -> str:
    norm = raw_path.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in norm):
        # NUL/newline would make subprocess raise or alter git argv parsing downstream.
        raise ToolScopeError("Invalid relative path: control characters are not allowed.")
    if not norm or norm.startswith("/") or ":" in norm or ".." in PurePosixPath(norm).parts:
        raise ToolScopeError(f"Invalid relative path: {raw_path}")
    return norm


def is_sensitive_path(rel_path: str) -> bool:
    """Return True for .env*, secrets/, private/, .git/, .ssh/, key/keystore files, etc."""
    norm = rel_path.strip().replace("\\", "/").lower()
    parts = PurePosixPath(norm).parts
    if any(part in _SENSITIVE_DIR_NAMES for part in parts):
        return True
    name = parts[-1] if parts else ""
    if name == ".env" or name.startswith(".env."):
        return True
    if name in _SENSITIVE_FILE_NAMES:
        return True
    return name.endswith(_SENSITIVE_SUFFIXES)


def is_path_in_allowed_scope(rel_path: str, allowed_scope: list[str]) -> bool:
    norm = normalize_rel_path(rel_path)
    if is_sensitive_path(norm):
        return False
    for entry in allowed_scope:
        prefix = entry.strip().replace("\\", "/").rstrip("/")
        if not prefix:
            continue
        if norm == prefix or norm.startswith(prefix + "/"):
            return True
    return False


def require_allowed_path(rel_path: str, ctx: ToolScopeContext) -> str:
    norm = normalize_rel_path(rel_path)
    if is_sensitive_path(norm):
        raise ToolScopeError(f"Access to sensitive file blocked: {norm}")
    if not is_path_in_allowed_scope(norm, ctx.allowed_scope):
        raise ToolScopeError(f"Path outside allowed_scope: {norm}")
    return norm
