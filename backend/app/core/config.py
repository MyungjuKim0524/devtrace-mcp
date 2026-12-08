"""Centralized typed configuration module (no import-time side effects)."""

from __future__ import annotations

import hmac
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root: <repo>/backend/app/core/config.py -> parents[3]
REPO_ROOT = Path(__file__).resolve().parents[3]

_config_logger = logging.getLogger("devtrace.config")

# Builder platform: a tool result is cut to its first 6,000 characters (2026-12-05 answer).
BUILDER_TOOL_RESULT_MAX_CHARS = 6000
BUILDER_SAFE_RESPONSE_CHARS = 5500

_PLACEHOLDER_SECRETS = frozenset(
    {
        "changeme",
        "change-me",
        "your-key-here",
        "your-local-api-key",
        "replace-me",
        "replace-with-random-key",
        "placeholder",
        "sk-test-placeholder",
        "sk-test-placeholder-do-not-use-real-key",
        "devtrace-local-key-placeholder",
        "<set-in-env>",
        "example-key",
        "secret",
        "password",
    }
)
_MIN_MCP_API_KEY_LENGTH = 16
_HTTP_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_RESERVED_AUTH_HEADER_NAMES = frozenset(
    {
        "host",
        "origin",
        "referer",
        "content-length",
        "transfer-encoding",
        "connection",
        "cookie",
        "set-cookie",
    }
)


def is_placeholder_secret(value: str) -> bool:
    """Return True if value looks like a blank or template placeholder secret."""
    lowered = value.strip().lower()
    if not lowered or lowered in _PLACEHOLDER_SECRETS:
        return True
    if "placeholder" in lowered or "changeme" in lowered or "replace-me" in lowered:
        return True
    return False


class Settings(BaseSettings):
    """Application settings loaded from environment / .env without side effects on import."""

    model_config = SettingsConfigDict(
        env_prefix="DEVTRACE_",
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        # Validation errors must never echo secrets (API keys) from the input.
        hide_input_in_errors=True,
    )

    env: Literal["development", "test"] = "development"
    profile: Literal["local", "contest"] = Field(
        default="local",
        description="Deployment profile: local (V1.0) or contest (ADR-016)",
    )
    host: str = Field(default="127.0.0.1", description="Local-only bind host (ADR-015)")
    port: int = Field(default=8000, ge=1024, le=65535)
    contest_host: str = Field(
        default="0.0.0.0",
        description="Contest-profile bind host (ADR-016)",
    )
    contest_port: int = Field(default=8000, ge=1024, le=65535)
    local_api_key: str = Field(default="", repr=False)
    local_api_key_header: str = Field(default="X-DevTrace-Local-Key")
    local_api_key_min_length: int = Field(default=16, ge=16, le=128)
    mcp_api_key: str = Field(default="", repr=False)
    mcp_api_key_header: str = Field(default="X-API-Key")
    remote_mcp_url: str = Field(
        default="",
        description="Remote contest MCP base URL for optional local-web bridge (TC-61)",
    )
    remote_mcp_api_key: str = Field(default="", repr=False)
    remote_mcp_api_key_header: str = Field(default="X-API-Key")
    mcp_rate_limit_per_minute: int = Field(default=60, ge=1, le=10000)
    mcp_max_request_bytes: int = Field(default=65536, ge=256, le=10485760)
    # Builder platform delivers only the first 6,000 characters of a tool result (2026-12-05
    # answer). 5,500 leaves margin; measured on the indent=2 JSON FastMCP actually sends.
    mcp_max_response_chars: int = Field(default=5500, ge=500, le=200000)
    mcp_default_page_size: int = Field(default=20, ge=1, le=100)
    mcp_max_page_size: int = Field(default=50, ge=1, le=200)
    path_b_daily_limit: int = Field(default=10, ge=1, le=1000)
    path_b_max_commits: int = Field(default=200, ge=1, le=10000)
    path_b_max_size_mb: int = Field(default=50, ge=1, le=500)
    path_b_timeout_seconds: int = Field(default=45, ge=5, le=300)
    # Builder re-calls a tool after 30 s, so create_private_project waits at most this long for
    # a linked clone and otherwise returns PENDING (attached later on first repo use).
    private_repo_link_wait_seconds: int = Field(default=20, ge=0, le=25)
    path_b_reuse_hours: int = Field(default=24, ge=1, le=168)
    path_b_max_retained_clones: int = Field(default=20, ge=1, le=200)
    repo_read_daily_limit: int = Field(default=200, ge=1, le=5000)
    repo_read_max_file_bytes: int = Field(default=1048576, ge=1024, le=10485760)
    private_log_max_chunk_chars: int = Field(default=40000, ge=1000, le=60000)
    private_log_max_chunks: int = Field(default=20, ge=1, le=100)
    private_log_max_messages: int = Field(default=2000, ge=1, le=20000)
    private_project_retention_hours: int = Field(default=72, ge=1, le=720)
    private_cleanup_interval_seconds: int = Field(default=300, ge=1, le=86400)
    private_project_daily_limit: int = Field(default=30, ge=1, le=1000)
    private_redact_terms_max: int = Field(default=50, ge=0, le=200)
    preview_token_secret: str = Field(default="", repr=False)
    preview_token_ttl_seconds: int = Field(default=600, ge=30, le=3600)
    preview_max_messages: int = Field(default=10, ge=1, le=50)
    preview_max_chars: int = Field(default=1800, ge=200, le=5000)
    builder_retention_days: int = Field(default=30, ge=1, le=365)
    contest_llm_enabled: bool = Field(
        default=False,
        description="Enable server LLM for contest private log investigation (ADR-020 / TC-24)",
    )
    contest_llm_max_extraction_calls_per_run: int = Field(default=10, ge=1, le=100)
    contest_llm_daily_limit_global: int = Field(default=100, ge=1, le=10000)
    contest_llm_daily_limit_per_project: int = Field(default=20, ge=1, le=1000)
    builder_window_max_attempts: int = Field(default=3, ge=1, le=20)
    builder_max_events_per_window: int = Field(default=20, ge=1, le=100)
    builder_event_summary_max_chars: int = Field(default=300, ge=50, le=1000)
    crosscheck_commit_range: int = Field(
        default=20,
        ge=1,
        le=100,
        description=(
            "TC-56: recent commits (up to the baseline) searched by the repo cross-check for "
            "path changes and commit SHAs; get_commit_history caps one call at 50"
        ),
    )
    quote_min_chars: int = Field(default=8, ge=4, le=100)
    quote_max_chars: int = Field(default=400, ge=50, le=2000)
    quote_max_count: int = Field(default=10, ge=1, le=50)
    review_statement_max_chars: int = Field(default=1000, ge=50, le=5000)
    review_max_per_project: int = Field(default=200, ge=1, le=2000)
    repo_doc_max_files: int = Field(default=20, ge=1, le=100)
    repo_doc_max_bytes: int = Field(default=65536, ge=1024, le=262144)
    repo_doc_excerpt_max_chars: int = Field(default=400, ge=100, le=2000)
    db_url: str = Field(default="sqlite:///./local_data/devtrace.db")
    log_dir: Path = Field(default=Path("logs"))
    repos_dir: Path = Field(default=Path("local_data/repos"))
    max_clone_size_mb: int = Field(default=100, ge=1, le=1024)
    clone_timeout_seconds: int = Field(default=60, ge=5, le=300)
    llm_provider: Literal["mock", "contest", "gemini_free"] = "mock"
    llm_api_key: str = Field(default="", repr=False)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    redaction_file: Path | None = Field(default=None)
    demo_seed_file: Path | None = Field(default=None)

    # Log upload limits (API_SPEC §50, ADR-017 / T01-23); enforced server-side.
    max_log_file_mb: int = Field(default=10, ge=1, le=100)
    max_sources_per_project: int = Field(default=20, ge=1, le=200)

    # Execution budget defaults (ADR-015: 8/15 are initial values tunable in T03)
    max_iterations: int = Field(default=8, ge=1, le=50)
    max_tool_calls: int = Field(default=15, ge=1, le=100)
    max_wall_time_seconds: int = Field(default=120, ge=5, le=600)
    max_tool_retries: int = Field(default=2, ge=0, le=5)

    # P3 Socratic learning session budgets, context caps, and retention
    learning_max_questions: int = Field(default=10, ge=1, le=50)
    learning_max_attempts_per_question: int = Field(default=3, ge=1, le=10)
    learning_max_llm_calls_per_session: int = Field(default=5, ge=0, le=50)
    learning_context_max_chars: int = Field(default=4000, ge=500, le=16000)
    learning_context_max_tokens: int = Field(default=1000, ge=100, le=4000)
    learning_answer_max_chars: int = Field(default=4000, ge=100, le=16000)
    learning_session_retention_hours: int = Field(default=168, ge=1, le=720)

    @property
    def mcp_auth_configured(self) -> bool:
        """True when DEVTRACE_MCP_API_KEY is a usable key (length floor, no template value)."""
        key = self.mcp_api_key.strip()
        return bool(key) and len(key) >= _MIN_MCP_API_KEY_LENGTH and not is_placeholder_secret(key)

    @field_validator("host")
    @classmethod
    def validate_local_bind_only(cls, value: str) -> str:
        """Enforce 127.0.0.1 binding for V1.0 local single-user mode (ADR-015)."""
        if value != "127.0.0.1":
            raise ValueError("V1.0 API server must bind to 127.0.0.1 only (ADR-015).")
        return value

    @field_validator(
        "contest_host",
        "mcp_api_key_header",
        "local_api_key_header",
        "remote_mcp_api_key_header",
    )
    @classmethod
    def validate_non_blank_str(cls, value: str) -> str:
        """Reject empty or whitespace-only contest host / API key header names."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Setting must not be blank.")
        return stripped

    @field_validator("mcp_api_key_header", "local_api_key_header", "remote_mcp_api_key_header")
    @classmethod
    def validate_auth_header_name(cls, value: str) -> str:
        """Require a real, non-reserved HTTP field name for credential headers."""
        if not _HTTP_HEADER_NAME_RE.fullmatch(value):
            raise ValueError("Authentication header name is not a valid HTTP field name.")
        if value.lower() in _RESERVED_AUTH_HEADER_NAMES:
            raise ValueError("Authentication header name is reserved.")
        return value

    @model_validator(mode="after")
    def validate_profile_requirements(self) -> Settings:
        """Enforce required auth keys per profile and forbid key reuse across profiles."""
        if self.profile == "contest":
            if self.mcp_max_response_chars > BUILDER_TOOL_RESULT_MAX_CHARS:
                # A deployed env var left at the old 16000 would let responses arrive truncated
                # mid-JSON. Clamp instead of failing startup so a redeploy cannot take the
                # service down; the clamp is logged once.
                _config_logger.warning(
                    "DEVTRACE_MCP_MAX_RESPONSE_CHARS=%d exceeds the builder limit; using %d.",
                    self.mcp_max_response_chars,
                    BUILDER_SAFE_RESPONSE_CHARS,
                )
                self.mcp_max_response_chars = BUILDER_SAFE_RESPONSE_CHARS
            # ADR-033: a missing or weak key no longer stops the process. The hosting platform's
            # automatic review starts the container before secrets exist and expects
            # initialize/tools/list to answer, so the server starts fail-closed instead:
            # every request that needs the key is refused (503) until a valid key is injected.
            if not self.mcp_auth_configured:
                _config_logger.warning(
                    "DEVTRACE_MCP_API_KEY is missing or too weak (need at least %d characters, "
                    "no template value); tool calls are refused until a valid key is set.",
                    _MIN_MCP_API_KEY_LENGTH,
                )
        if self.profile == "local":
            local_key = self.local_api_key.strip()
            if (
                not local_key
                or len(local_key) < self.local_api_key_min_length
                or is_placeholder_secret(local_key)
            ):
                raise ValueError(
                    "local profile requires a non-placeholder DEVTRACE_LOCAL_API_KEY "
                    f"of at least {self.local_api_key_min_length} characters."
                )
        if (
            self.local_api_key.strip()
            and self.mcp_api_key.strip()
            and hmac.compare_digest(self.local_api_key.strip(), self.mcp_api_key.strip())
        ):
            raise ValueError("DEVTRACE_LOCAL_API_KEY must not match DEVTRACE_MCP_API_KEY.")
        return self

    @property
    def effective_bind_host(self) -> str:
        """Return active bind host for the selected deployment profile."""
        return self.contest_host if self.profile == "contest" else self.host

    @property
    def effective_bind_port(self) -> int:
        """Return active bind port for the selected deployment profile."""
        return self.contest_port if self.profile == "contest" else self.port

    @field_validator("redaction_file", "demo_seed_file", mode="before")
    @classmethod
    def empty_optional_path_as_unset(cls, value: object) -> object:
        """Treat blank env values (e.g. `DEVTRACE_REDACTION_FILE=`) as unset (None)."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, (str, Path)):
            path = Path(value)
            if not path.is_absolute():
                return (REPO_ROOT / path).resolve()
            return path
        return value

    @field_validator("log_dir", "repos_dir", mode="before")
    @classmethod
    def resolve_log_dir_from_repo_root(cls, value: str | Path) -> Path:
        """Resolve relative log_dir/repos_dir against REPO_ROOT instead of CWD."""
        path = Path(value)
        if not path.is_absolute():
            return (REPO_ROOT / path).resolve()
        return path

    @field_validator("db_url")
    @classmethod
    def resolve_relative_sqlite_from_repo_root(cls, value: str) -> str:
        """Resolve relative sqlite:/// paths against REPO_ROOT instead of CWD."""
        prefix = "sqlite:///"
        if not value.startswith(prefix):
            return value
        raw_path = value[len(prefix) :]
        if raw_path == ":memory:" or raw_path.startswith("file:"):
            return value
        p = Path(raw_path)
        if not p.is_absolute():
            resolved = (REPO_ROOT / p).resolve()
            return f"sqlite:///{resolved.as_posix()}"
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance (override in FastAPI dependency injection for tests)."""
    return Settings()
