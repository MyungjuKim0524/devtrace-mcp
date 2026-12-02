"""Centralized typed configuration module (no import-time side effects)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root: <repo>/backend/app/core/config.py -> parents[3]
REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings loaded from environment / .env without side effects on import."""

    model_config = SettingsConfigDict(
        env_prefix="DEVTRACE_",
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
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
    mcp_api_key: str = Field(default="", repr=False)
    mcp_api_key_header: str = Field(default="X-API-Key")
    mcp_rate_limit_per_minute: int = Field(default=60, ge=1, le=10000)
    mcp_max_request_bytes: int = Field(default=65536, ge=256, le=10485760)
    mcp_max_response_chars: int = Field(default=16000, ge=500, le=200000)
    mcp_default_page_size: int = Field(default=20, ge=1, le=100)
    mcp_max_page_size: int = Field(default=50, ge=1, le=200)
    path_b_daily_limit: int = Field(default=10, ge=1, le=1000)
    path_b_max_commits: int = Field(default=200, ge=1, le=10000)
    path_b_max_size_mb: int = Field(default=50, ge=1, le=500)
    path_b_timeout_seconds: int = Field(default=45, ge=5, le=300)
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

    @field_validator("host")
    @classmethod
    def validate_local_bind_only(cls, value: str) -> str:
        """Enforce 127.0.0.1 binding for V1.0 local single-user mode (ADR-015)."""
        if value != "127.0.0.1":
            raise ValueError("V1.0 API server must bind to 127.0.0.1 only (ADR-015).")
        return value

    @field_validator("contest_host", "mcp_api_key_header")
    @classmethod
    def validate_non_blank_str(cls, value: str) -> str:
        """Reject empty or whitespace-only contest host / API key header names."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Setting must not be blank.")
        return stripped

    @model_validator(mode="after")
    def validate_contest_profile_requirements(self) -> Settings:
        """Refuse contest startup when DEVTRACE_MCP_API_KEY is unset or blank (ADR-016)."""
        if self.profile == "contest" and not self.mcp_api_key.strip():
            raise ValueError("contest profile requires a non-empty DEVTRACE_MCP_API_KEY.")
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
