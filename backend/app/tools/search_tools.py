"""Search tools for session logs and project documents (T01-09)."""

from __future__ import annotations

from app.security.masking import mask_sensitive_text
from app.services.log_parser import ParsedLogMessage
from app.tools.git_runner import run_git
from app.tools.scope_guard import ToolScopeContext, ToolScopeError, is_path_in_allowed_scope


def search_session_logs(
    ctx: ToolScopeContext,
    messages: list[ParsedLogMessage],
    *,
    query: str,
    limit: int = 10,
) -> dict[str, object]:
    """Search parsed session messages and return locators + masked excerpts."""
    q = query.strip().lower()
    if not q:
        raise ValueError("Search query must not be empty.")
    capped = max(1, min(limit, 50))
    hits: list[dict[str, object]] = []
    for msg in messages:
        if q in msg.text.lower():
            hits.append(
                {
                    "locator": msg.locator,
                    "role": msg.role,
                    "timestamp": msg.timestamp,
                    "safe_excerpt": mask_sensitive_text(msg.text)[:300],
                }
            )
            if len(hits) >= capped:
                break
    return {
        "status": "success",
        "project_id": ctx.project_id,
        "hits": hits,
        "truncated": len(hits) >= capped,
    }


def search_project_docs(
    ctx: ToolScopeContext,
    *,
    query: str,
    limit: int = 10,
) -> dict[str, object]:
    """Search markdown/text docs in allowed_scope pinned to ctx.baseline_commit."""
    if ctx.repo_root is None:
        raise ToolScopeError("Repository root is not configured.")
    q = query.strip().lower()
    if not q:
        raise ValueError("Search query must not be empty.")
    capped = max(1, min(limit, 50))
    tree_out = run_git(ctx.repo_root, "ls-tree", ["-r", "--name-only", ctx.baseline_commit])
    hits: list[dict[str, str]] = []
    for rel in tree_out.splitlines():
        rel = rel.strip()
        if not rel or not rel.endswith((".md", ".txt", ".rst")):
            continue
        if not is_path_in_allowed_scope(rel, ctx.allowed_scope):
            continue
        content = run_git(ctx.repo_root, "show", [f"{ctx.baseline_commit}:{rel}"])
        for line_no, line in enumerate(content.splitlines(), start=1):
            if q in line.lower():
                hits.append(
                    {
                        "locator": f"{rel}:L{line_no}@{ctx.baseline_commit[:7]}",
                        "safe_excerpt": mask_sensitive_text(line)[:300],
                    }
                )
                if len(hits) >= capped:
                    return {"status": "success", "hits": hits, "truncated": True}
    return {"status": "success", "hits": hits, "truncated": False}
