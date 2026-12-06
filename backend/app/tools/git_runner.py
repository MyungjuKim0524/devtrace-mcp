"""Common read-only Git CLI runner with strict allowlist and safe.directory isolation."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from pathlib import Path

from app.core.fs import remove_tree
from app.security.masking import mask_sensitive_text

# Read-only subcommands only. "rev-list" is needed by path B registration for the commit-count
# limit check (contest_repo_b: rev-list --count HEAD); its absence made every real path B
# registration fail with ANALYSIS_FAILED (TC-14).
_ALLOWED_SUBCOMMANDS = frozenset(
    {"rev-parse", "rev-list", "cat-file", "ls-tree", "show", "log", "diff"}
)
_NONEXISTENT_HOOKS_PATH = "__devtrace_disabled_hooks__"
_CLONE_POLL_SECONDS = 0.5
_CLEANUP_RETRIES = 10
_CLEANUP_RETRY_SECONDS = 0.3
_PUBLIC_GITHUB_URL_RE = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?$"
)


class GitRunnerError(ValueError):
    """Raised when a Git command violates allowlist, path, or execution rules."""


def build_git_command(repo_root: Path, subcommand: str, args: list[str]) -> list[str]:
    """Build an allowlisted read-only Git command with per-repo safe.directory."""
    if subcommand not in _ALLOWED_SUBCOMMANDS:
        raise GitRunnerError(f"Git subcommand '{subcommand}' is not in the read-only allowlist.")
    resolved_repo = repo_root.resolve()
    if not resolved_repo.is_dir():
        raise GitRunnerError("Repository root directory does not exist.")
    repo_str = str(resolved_repo)
    return [
        "git",
        "-c",
        f"safe.directory={repo_str}",
        "-c",
        "core.fsmonitor=false",
        "-c",
        f"core.hooksPath={_NONEXISTENT_HOOKS_PATH}",
        "-C",
        repo_str,
        subcommand,
        *args,
    ]


_SECRET_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def _is_secret_env_name(name: str) -> bool:
    upper = name.upper()
    return upper.startswith("DEVTRACE_") or any(m in upper for m in _SECRET_ENV_MARKERS)


def build_git_env() -> dict[str, str]:
    """Return environment with read-only non-interactive Git flags.

    Application secrets (DEVTRACE_*, *KEY*, *TOKEN*, ...) are not passed to Git, which
    processes untrusted repositories; the system-wide Git config is ignored as well.
    """
    env = {k: v for k, v in os.environ.items() if not _is_secret_env_name(k)}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    # Ignore the server user's ~/.gitconfig too (credential helpers, url.insteadOf, aliases).
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_PAGER"] = "cat"
    return env


def run_git(
    repo_root: Path,
    subcommand: str,
    args: list[str],
    *,
    timeout: int = 10,
) -> str:
    """Execute an allowlisted read-only Git command without shell=True."""
    cmd = build_git_command(repo_root, subcommand, args)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=build_git_env(),
        shell=False,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raw_err = (proc.stderr or "git command failed").strip()
        resolved_str = str(repo_root.resolve())
        sanitized = raw_err.replace(resolved_str, "[REPO]").replace(repo_root.as_posix(), "[REPO]")
        err_msg = mask_sensitive_text(sanitized)[:200]
        raise GitRunnerError(f"Git {subcommand} failed: {err_msg}")
    return proc.stdout


def validate_public_github_url(url: str) -> str:
    """Allow only public https://github.com/<owner>/<repo>(.git) without tokens or redirects."""
    cleaned = url.strip()
    if "@" in cleaned or "?" in cleaned or "#" in cleaned:
        raise GitRunnerError("Repository URL must not contain credentials, queries, or fragments.")
    match = _PUBLIC_GITHUB_URL_RE.match(cleaned)
    if not match:
        raise GitRunnerError("Only public https://github.com/<owner>/<repo> URLs are allowed.")
    owner, repo = match.group(1), match.group(2)
    if owner in {".", ".."} or repo in {".", ".."}:
        raise GitRunnerError("Invalid GitHub owner or repository name.")
    return cleaned


def clone_public_github_repo(
    url: str,
    target_dir: Path,
    *,
    timeout_seconds: int = 60,
    max_size_mb: int = 100,
) -> Path:
    """Clone a public GitHub repo safely with submodules/LFS/hooks disabled and size cap."""
    safe_url = validate_public_github_url(url)
    resolved_target = target_dir.resolve()
    resolved_target.parent.mkdir(parents=True, exist_ok=True)
    if resolved_target.exists():
        remove_tree(resolved_target)

    # --no-checkout: every read goes through `git show <baseline>:<path>` / ls-tree, so the
    # untrusted tree is never written to disk (no symlinks, odd file names or checkout bombs).
    cmd = [
        "git",
        "-c",
        "core.fsmonitor=false",
        "-c",
        f"core.hooksPath={_NONEXISTENT_HOOKS_PATH}",
        "-c",
        "http.followRedirects=false",
        "clone",
        "--no-checkout",
        "--no-recurse-submodules",
        "--",
        safe_url,
        str(resolved_target),
    ]
    env = build_git_env()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    max_bytes = max_size_mb * 1024 * 1024

    try:
        # Enforce the size cap while downloading, not only afterwards: a large repository
        # must not be able to fill the server disk before the post-clone check runs.
        proc = subprocess.Popen(  # noqa: S603 - fixed argv, shell=False
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            shell=False,
            # Own process group so the helpers git spawns (remote-https, index-pack) can be
            # killed together; killing only `git` leaves them writing into the target dir.
            start_new_session=(os.name != "nt"),
        )
        deadline = time.monotonic() + timeout_seconds
        over_limit = False
        timed_out = False
        while True:
            try:
                proc.wait(timeout=_CLONE_POLL_SECONDS)
                break
            except subprocess.TimeoutExpired:
                pass
            if _dir_size_bytes(resolved_target) > max_bytes:
                over_limit = True
            elif time.monotonic() >= deadline:
                timed_out = True
            if over_limit or timed_out:
                _kill_process_tree(proc)
                break
        if timed_out:
            raise subprocess.TimeoutExpired(cmd, timeout_seconds)
        if over_limit:
            raise GitRunnerError(f"Cloned repository exceeds {max_size_mb}MB limit.")
        if proc.returncode != 0:
            raise GitRunnerError("Git clone failed for public repository.")
        if _dir_size_bytes(resolved_target) > max_bytes:
            raise GitRunnerError(f"Cloned repository exceeds {max_size_mb}MB limit.")
    except (subprocess.TimeoutExpired, GitRunnerError) as exc:
        _remove_partial_clone(resolved_target)
        if isinstance(exc, subprocess.TimeoutExpired):
            raise GitRunnerError("Git clone timed out.") from exc
        raise

    return resolved_target


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill git and the helper processes it spawned, then reap it."""
    pid = getattr(proc, "pid", None)
    if isinstance(pid, int):
        if os.name == "nt":
            subprocess.run(  # noqa: S603, S607 - fixed argv, system tool
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    proc.kill()
    proc.wait()


def _remove_partial_clone(target: Path) -> None:
    """Remove a rejected clone; retry briefly while killed helpers release file handles."""
    for _ in range(_CLEANUP_RETRIES):
        if not target.exists():
            return
        remove_tree(target, ignore_errors=True)
        if not target.exists():
            return
        time.sleep(_CLEANUP_RETRY_SECONDS)


def _dir_size_bytes(root: Path) -> int:
    """Total size of regular files under root (lstat, symlinks not followed or counted)."""
    total = 0
    try:
        for p in root.rglob("*"):
            try:
                if not p.is_symlink() and p.is_file():
                    total += p.lstat().st_size
            except OSError:
                continue
    except OSError:
        return total
    return total
