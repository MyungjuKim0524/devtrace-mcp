"""Project-scoped access token generation and constant-time verification (TC-22 / ADR-020)."""

from __future__ import annotations

import hashlib
import hmac
import secrets

PROJECT_TOKEN_PREFIX = "dtp_"
MAX_PROJECT_TOKEN_LENGTH = 200


def hash_project_token(token: str) -> str:
    """Return lowercase SHA-256 hex digest of a project access token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def generate_project_token() -> tuple[str, str]:
    """Generate a new (raw_token, sha256_hex_hash) pair. Never log or persist raw_token."""
    raw_token = f"{PROJECT_TOKEN_PREFIX}{secrets.token_urlsafe(32)}"
    return raw_token, hash_project_token(raw_token)


def verify_project_token(provided_token: str | None, stored_hash: str | None) -> bool:
    """Verify provided token against stored SHA-256 hex hash in constant time."""
    if not provided_token or not stored_hash:
        return False
    if not isinstance(provided_token, str) or not isinstance(stored_hash, str):
        return False
    if len(provided_token) > MAX_PROJECT_TOKEN_LENGTH:
        return False
    if not provided_token.startswith(PROJECT_TOKEN_PREFIX):
        return False
    if len(provided_token) <= len(PROJECT_TOKEN_PREFIX):
        return False
    if len(stored_hash) != 64:
        return False
    candidate_hash = hash_project_token(provided_token)
    return hmac.compare_digest(candidate_hash, stored_hash)
