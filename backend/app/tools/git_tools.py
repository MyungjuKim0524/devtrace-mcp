"""Read-only Git tools: tree, read_code (T01-07) and history, diff (T01-08)."""

from __future__ import annotations

import re

from app.security.masking import mask_sensitive_text
from app.tools.git_runner import GitRunnerError, run_git
from app.tools.scope_guard import (
    ToolScopeContext,
    ToolScopeError,
    is_path_in_allowed_scope,
    require_allowed_path,
)

_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_DIFF_SECTION_SPLIT_RE = re.compile(r"(?m)^(?=diff --git )")
_DIFF_HEADER_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)")


def _filter_diff_to_scope(raw: str, allowed_scope: list[str]) -> str:
    """Keep only per-file diff sections whose old and new paths are both in scope."""
    kept: list[str] = []
    for section in _DIFF_SECTION_SPLIT_RE.split(raw):
        match = _DIFF_HEADER_RE.match(section)
        if match is None:
            continue
        old_path, new_path = match.groups()
        try:
            ok = is_path_in_allowed_scope(old_path, allowed_scope) and is_path_in_allowed_scope(
                new_path, allowed_scope
            )
        except ToolScopeError:
            ok = False
        if ok:
            kept.append(section)
    return "".join(kept)


def get_repository_tree(
    ctx: ToolScopeContext,
    *,
    path: str = "",
    depth: int = 3,
    limit: int = 100,
) -> dict[str, object]:
    """List allowlisted non-sensitive files pinned to ctx.baseline_commit."""
    if ctx.repo_root is None:
        raise ToolScopeError("Repository root is not configured.")
    prefix = path.strip().replace("\\", "/").strip("/")
    out = run_git(ctx.repo_root, "ls-tree", ["-r", "--name-only", ctx.baseline_commit])
    files: list[str] = []
    for line in out.splitlines():
        rel = line.strip()
        if not rel or not is_path_in_allowed_scope(rel, ctx.allowed_scope):
            continue
        if prefix and not (rel == prefix or rel.startswith(prefix + "/")):
            continue
        rel_depth = len(rel.split("/"))
        if rel_depth > max(1, depth):
            continue
        files.append(rel)
        if len(files) >= min(limit, 200):
            break
    return {
        "status": "success",
        "baseline_commit": ctx.baseline_commit,
        "files": files,
        "truncated": len(files) >= min(limit, 200),
    }


def read_code(
    ctx: ToolScopeContext,
    *,
    path: str,
    start_line: int = 1,
    end_line: int = 100,
) -> dict[str, object]:
    """Read masked line range from ctx.baseline_commit within allowed_scope."""
    if ctx.repo_root is None:
        raise ToolScopeError("Repository root is not configured.")
    norm = require_allowed_path(path, ctx)
    raw = run_git(ctx.repo_root, "show", [f"{ctx.baseline_commit}:{norm}"])
    lines = raw.splitlines()
    s = max(1, start_line)
    e = min(len(lines), max(s, end_line), s + 199)
    excerpt = "\n".join(lines[s - 1 : e])
    return {
        "status": "success",
        "locator": f"{norm}:L{s}-L{e}@{ctx.baseline_commit[:7]}",
        "baseline_commit": ctx.baseline_commit,
        "safe_excerpt": mask_sensitive_text(excerpt),
        "truncated": e < min(len(lines), end_line),
        "start_line": s,
        "end_line": e,
        "total_lines": len(lines),
        "is_binary": "\x00" in raw,
    }


def get_commit_history(
    ctx: ToolScopeContext,
    *,
    path: str | None = None,
    limit: int = 10,
) -> dict[str, object]:
    """Return commit metadata (including author as metadata only, not sole attribution)."""
    if ctx.repo_root is None:
        raise ToolScopeError("Repository root is not configured.")
    capped = max(1, min(limit, 50))
    args = [ctx.baseline_commit, f"-n{capped}", "--format=%H|%aI|%an|%s"]
    if path:
        norm = require_allowed_path(path, ctx)
        args.extend(["--", norm])
    out = run_git(ctx.repo_root, "log", args)
    commits: list[dict[str, str]] = []
    for line in out.splitlines():
        parts = line.split("|", 3)
        if len(parts) == 4:
            commits.append(
                {
                    "commit": parts[0],
                    "authored_at": parts[1],
                    "author_metadata": "[MASKED:author]",
                    "subject": mask_sensitive_text(parts[3]),
                }
            )
    return {"status": "success", "commits": commits}


def get_git_diff(
    ctx: ToolScopeContext,
    *,
    base_commit: str,
    target_commit: str,
    path: str | None = None,
) -> dict[str, object]:
    """Compare two commits (commit-to-commit only) within allowed_scope."""
    if ctx.repo_root is None:
        raise ToolScopeError("Repository root is not configured.")
    if not _SHA_RE.match(base_commit) or not _SHA_RE.match(target_commit):
        raise GitRunnerError("base_commit and target_commit must be valid commit SHAs.")
    args = [base_commit, target_commit]
    if path:
        norm = require_allowed_path(path, ctx)
        args.extend(["--", norm])
    else:
        # Whole-diff requests are limited to allowed_scope (T01-25): pathspec narrows the
        # output, then each file section is re-checked so sensitive files never pass.
        scopes = [
            e.strip().replace("\\", "/").rstrip("/") for e in ctx.allowed_scope if e.strip()
        ]
        if not scopes:
            raise ToolScopeError("allowed_scope is empty.")
        args.extend(["--", *scopes])
    raw = run_git(ctx.repo_root, "diff", args)
    if not path:
        raw = _filter_diff_to_scope(raw, ctx.allowed_scope)
    masked = mask_sensitive_text(raw)
    max_chars = 4000
    return {
        "status": "success",
        "base_commit": base_commit,
        "target_commit": target_commit,
        "safe_diff": masked[:max_chars],
        "truncated": len(masked) > max_chars,
    }


def get_commit_parents(
    ctx: ToolScopeContext,
    *,
    commit_sha: str,
) -> dict[str, object]:
    """Return actual parents of `commit_sha` and whether the selected parent object exists."""
    if ctx.repo_root is None:
        raise ToolScopeError("Repository root is not configured.")
    if not _SHA_RE.match(commit_sha):
        raise GitRunnerError("commit_sha must be a valid commit SHA.")
    # A shallow boundary is treated as a root by rev-list, but its commit headers retain parents.
    raw = run_git(ctx.repo_root, "cat-file", ["commit", commit_sha])
    headers = raw.partition("\n\n")[0].splitlines()
    parents = [line.removeprefix("parent ") for line in headers if line.startswith("parent ")]
    if not parents:
        return {
            "status": "success",
            "commit": commit_sha,
            "parents": [],
            "parent_type": "root",
            "selected_parent": None,
            "parent_available": True,
        }
    selected = parents[0]
    parent_available = True
    try:
        run_git(ctx.repo_root, "cat-file", ["-e", f"{selected}^{{commit}}"])
    except GitRunnerError:
        parent_available = False
    return {
        "status": "success",
        "commit": commit_sha,
        "parents": parents,
        "parent_type": "merge" if len(parents) > 1 else "single",
        "selected_parent": selected,
        "parent_available": parent_available,
    }
