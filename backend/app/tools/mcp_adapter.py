"""FastMCP stdio adapter exposing allowlisted P0 tools (T01-11, ADR-015 O-09)."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from app.interfaces.tool import ToolSpec
from app.tools.git_tools import (
    get_commit_history,
    get_git_diff,
    get_repository_tree,
    read_code,
)
from app.tools.registry import ToolRegistry
from app.tools.scope_guard import ToolScopeContext
from app.tools.search_tools import search_project_docs


def build_default_p0_registry(trace_sink: object | None = None) -> ToolRegistry:
    """Register P0 read-only tools with strict per-tool safe_args allowlists."""
    reg = ToolRegistry(trace_sink=trace_sink)  # type: ignore[arg-type]
    reg.register(
        ToolSpec(
            name="get_repository_tree",
            read_only=True,
            allowed_args=["path", "depth", "limit"],
        ),
        lambda ctx, args: get_repository_tree(
            ctx,
            path=str(args.get("path", "")),
            depth=int(args.get("depth", 3)),
            limit=int(args.get("limit", 100)),
        ),
    )
    reg.register(
        ToolSpec(name="read_code", read_only=True, allowed_args=["path", "start_line", "end_line"]),
        lambda ctx, args: read_code(
            ctx,
            path=str(args["path"]),
            start_line=int(args.get("start_line", 1)),
            end_line=int(args.get("end_line", 100)),
        ),
    )
    reg.register(
        ToolSpec(name="get_commit_history", read_only=True, allowed_args=["path", "limit"]),
        lambda ctx, args: get_commit_history(
            ctx,
            path=str(args["path"]) if args.get("path") else None,
            limit=int(args.get("limit", 10)),
        ),
    )
    reg.register(
        ToolSpec(
            name="get_git_diff",
            read_only=True,
            allowed_args=["base_commit", "target_commit", "path"],
        ),
        lambda ctx, args: get_git_diff(
            ctx,
            base_commit=str(args["base_commit"]),
            target_commit=str(args["target_commit"]),
            path=str(args["path"]) if args.get("path") else None,
        ),
    )
    reg.register(
        ToolSpec(name="search_project_docs", read_only=True, allowed_args=["query", "limit"]),
        lambda ctx, args: search_project_docs(
            ctx,
            query=str(args["query"]),
            limit=int(args.get("limit", 10)),
        ),
    )
    return reg


def create_mcp_server(
    registry: ToolRegistry,
    ctx: ToolScopeContext,
    *,
    transport: str = "stdio",
) -> FastMCP:
    """Create a FastMCP server bound to stdio transport and server-injected ctx."""
    if transport != "stdio":
        raise ValueError("V1.0 MCP transport must be 'stdio' only (ADR-015 O-09).")

    mcp = FastMCP("devtrace-readonly")

    @mcp.tool()
    def get_repository_tree_tool(
        path: str = "", depth: int = 3, limit: int = 100
    ) -> dict[str, object]:
        res = registry.execute(
            ctx=ctx,
            trace_id="mcp-stdio",
            tool_name="get_repository_tree",
            args={"path": path, "depth": depth, "limit": limit},
        )
        return res.model_dump(mode="json")

    @mcp.tool()
    def read_code_tool(path: str, start_line: int = 1, end_line: int = 100) -> dict[str, object]:
        res = registry.execute(
            ctx=ctx,
            trace_id="mcp-stdio",
            tool_name="read_code",
            args={"path": path, "start_line": start_line, "end_line": end_line},
        )
        return res.model_dump(mode="json")

    return mcp
