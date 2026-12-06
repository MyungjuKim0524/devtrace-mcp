"""Tool-call classification for lifting the IMPLEMENT/VERIFY `UNDETERMINED` cap (TC-49, ADR-024 2).

A tool call recorded in a conversation log only *lifts the cap* that keeps unverified
IMPLEMENT/VERIFY claims at `UNDETERMINED`. It is never a promotion source: a log-only claim
stays at most `DIRECT_OBSERVED`; `CORROBORATED` requires two independent source groups
(TC-28) including code evidence.

- Edit tools (Edit, Write, MultiEdit, NotebookEdit) lift the cap for IMPLEMENT only.
- Exec tools (Bash) lift the cap for VERIFY only.
- A `tool` speaker message (tool_result output, TC-47) lifts the cap for VERIFY only.
- Read-type tools (Read, Grep, Glob, LS, WebFetch, WebSearch, TodoWrite, Task, ...) and any
  tool not listed here never lift the cap (conservative default, C04).
"""

from __future__ import annotations

from collections.abc import Iterable

EDIT_TOOLS: frozenset[str] = frozenset({"Edit", "Write", "MultiEdit", "NotebookEdit"})
EXEC_TOOLS: frozenset[str] = frozenset({"Bash"})
READ_TOOLS: frozenset[str] = frozenset(
    {"Read", "Grep", "Glob", "LS", "WebFetch", "WebSearch", "TodoWrite", "Task"}
)

TOOL_SPEAKER_ROLE = "tool"


def tool_call_lifts_cap(
    action: str,
    *,
    tool_names: Iterable[str] = (),
    speaker_role: str | None = None,
) -> bool:
    """Return True if the event's own message lifts the UNDETERMINED cap for `action`.

    Only the tool kinds of the message the event cites are considered, and only when they
    match the action (edit -> IMPLEMENT, exec or tool output -> VERIFY).
    """
    names = {str(n).strip() for n in tool_names}
    if action == "IMPLEMENT":
        return bool(names & EDIT_TOOLS)
    if action == "VERIFY":
        return speaker_role == TOOL_SPEAKER_ROLE or bool(names & EXEC_TOOLS)
    return False
