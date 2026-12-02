"""V1.0 deterministic investigation plan (ADR-017, T01-25, AGENT_HARNESS).

The LLM does not choose tools in V1.0. A fixed plan is derived from the goal and the
allowed scope, and later steps take their arguments from earlier tool results:

    1. get_repository_tree            -> files in allowed scope
    2. search_project_docs (<=3)      -> one call per goal keyword
    3. get_commit_history             -> parent of the baseline commit
    4. get_git_diff(parent, baseline) -> files changed by the baseline commit
    5. read_code (<= MAX_READ_FILES)  -> ranked candidate code files

All calls go through the loop, so allowlist, scope, budget, duplicate and trace rules
apply unchanged. This plan is the baseline that LLM tool selection is compared against
in T03 / V1.1.
"""

from __future__ import annotations

import re
from typing import Any

from app.interfaces.tool import ToolCallResult
from app.tools.scope_guard import ToolScopeContext

MAX_KEYWORDS = 3
MAX_READ_FILES = 3
HISTORY_LIMIT = 5
TREE_DEPTH = 10
TREE_LIMIT = 200
# One tree call per allowed_scope entry (TC-05e) so a large docs/ folder cannot push code
# folders past the per-call 200-file cap (ls-tree is alphabetical). Above this many
# entries, fall back to a single root call to stay within the default tool budget (15).
MAX_TREE_CALLS = 5
READ_END_LINE = 120

DOC_EXTENSIONS = (".md", ".txt", ".rst")

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]+|[가-힣]{2,}")
# Path-like mentions inside doc excerpts, e.g. "backend/auth.py".
_PATH_MENTION_RE = re.compile(r"[A-Za-z0-9_\-./]+\.[A-Za-z0-9]{1,5}")
_DIFF_FILE_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)$", re.MULTILINE)
# Common trailing Korean particles; stripped only when a 2+ char stem remains.
_JOSA = ("으로", "에서", "과", "와", "을", "를", "은", "는", "이", "가", "의", "에", "로")
_STOPWORDS = {
    # Korean goal boilerplate
    "조사", "확인", "결정", "핵심", "의사결정", "역할", "근거", "도입", "기여", "분석",
    "내용", "관련", "그리고", "누가", "무엇", "어떻게", "여부", "방식",
    # English boilerplate
    "the", "and", "for", "with", "check", "decision", "decide", "role", "investigate",
    "evidence", "who", "what", "how",
}


def extract_goal_keywords(goal: str, max_keywords: int = MAX_KEYWORDS) -> list[str]:
    """Return up to max_keywords lowercase keywords in goal order, without boilerplate."""
    out: list[str] = []
    for raw in _TOKEN_RE.findall(goal):
        word = raw.lower()
        if re.fullmatch(r"[가-힣]+", word):
            for josa in _JOSA:
                if word.endswith(josa) and len(word) - len(josa) >= 2:
                    word = word[: -len(josa)]
                    break
        if len(word) < 2 or word in _STOPWORDS or word in out:
            continue
        out.append(word)
        if len(out) >= max_keywords:
            break
    return out


def _is_code_file(path: str) -> bool:
    return not path.lower().endswith(DOC_EXTENSIONS)


class DeterministicPlan:
    """Stateful follow-up planner; one instance per run."""

    def __init__(self, *, goal: str, ctx: ToolScopeContext) -> None:
        self._ctx = ctx
        self.keywords = extract_goal_keywords(goal)
        self._tree_files: list[str] = []
        self._doc_mentions: list[str] = []
        self._changed_files: list[str] = []
        self._reads_planned = False

    def initial_calls(self) -> list[tuple[str, dict[str, Any]]]:
        if self._ctx.repo_root is None:
            # archive/remote projects without a local checkout: nothing to read.
            return []
        calls: list[tuple[str, dict[str, Any]]] = [
            ("get_repository_tree", {"path": path, "depth": TREE_DEPTH, "limit": TREE_LIMIT})
            for path in self._tree_paths()
        ]
        calls.extend(("search_project_docs", {"query": kw, "limit": 10}) for kw in self.keywords)
        calls.append(("get_commit_history", {"limit": HISTORY_LIMIT}))
        return calls

    def followup(
        self, tool_name: str, args: dict[str, Any], result: ToolCallResult
    ) -> list[tuple[str, dict[str, Any]]]:
        ok = result.status == "success"
        data = result.data if ok else {}

        if tool_name == "get_repository_tree":
            # Several scoped tree calls are merged (TC-05e).
            for f in data.get("files", []):
                if str(f) not in self._tree_files:
                    self._tree_files.append(str(f))
            return []

        if tool_name == "search_project_docs":
            for hit in data.get("hits", []):
                for mention in _PATH_MENTION_RE.findall(str(hit.get("safe_excerpt", ""))):
                    norm = mention.strip("./")
                    if norm not in self._doc_mentions:
                        self._doc_mentions.append(norm)
            return []

        if tool_name == "get_commit_history":
            commits = [str(c.get("commit", "")) for c in data.get("commits", [])]
            if len(commits) >= 2 and commits[1]:
                return [
                    (
                        "get_git_diff",
                        {"base_commit": commits[1], "target_commit": self._ctx.baseline_commit},
                    )
                ]
            return self._plan_reads()  # root commit or failure: no diff possible

        if tool_name == "get_git_diff":
            for _a, b in _DIFF_FILE_RE.findall(str(data.get("safe_diff", ""))):
                if b not in self._changed_files:
                    self._changed_files.append(b)
            return self._plan_reads()

        return []

    def _tree_paths(self) -> list[str]:
        """Tree call prefixes: each allowed_scope entry, or the root if there are many."""
        paths = list(
            dict.fromkeys(
                e.strip().replace("\\", "/").strip("/")
                for e in self._ctx.allowed_scope
                if e.strip().strip("/")
            )
        )
        if not paths or len(paths) > MAX_TREE_CALLS:
            return [""]
        return paths

    def candidate_files(self) -> list[str]:
        """Ranked: keyword in path > mentioned in matching docs > changed by baseline commit."""
        in_scope = [f for f in self._tree_files if _is_code_file(f)]
        scope_set = set(in_scope)
        ranked: list[str] = []

        def add(path: str) -> None:
            if path in scope_set and path not in ranked:
                ranked.append(path)

        for f in in_scope:
            if any(kw in f.lower() for kw in self.keywords):
                add(f)
        for mention in self._doc_mentions:
            add(mention)
        for changed in self._changed_files:
            add(changed)
        return ranked[:MAX_READ_FILES]

    def _plan_reads(self) -> list[tuple[str, dict[str, Any]]]:
        if self._reads_planned:
            return []
        self._reads_planned = True
        return [
            ("read_code", {"path": path, "start_line": 1, "end_line": READ_END_LINE})
            for path in self.candidate_files()
        ]
