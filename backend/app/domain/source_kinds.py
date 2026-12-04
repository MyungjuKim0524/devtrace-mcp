"""Canonical Source.kind constants and independence-group mapping (TC-28, EVIDENCE_POLICY §41)."""

from __future__ import annotations

SOURCE_KIND_CLAUDE_CODE_JSONL = "claude_code_jsonl"
SOURCE_KIND_PLAIN_TEXT_LOG = "plain_text_log"
SOURCE_KIND_GIT_CODE = "git_code"
SOURCE_KIND_GIT_COMMIT = "git_commit"
SOURCE_KIND_REPO_DOCUMENT = "repo_document"
SOURCE_KIND_REPO_INSTRUCTION = "repo_instruction"
SOURCE_KIND_USER_STATEMENT = "user_statement"

CONVERSATION_LOG_KINDS: frozenset[str] = frozenset(
    {SOURCE_KIND_CLAUDE_CODE_JSONL, SOURCE_KIND_PLAIN_TEXT_LOG}
)
GIT_CODE_KINDS: frozenset[str] = frozenset(
    {SOURCE_KIND_GIT_CODE, SOURCE_KIND_GIT_COMMIT}
)
REPO_DOCUMENT_KINDS: frozenset[str] = frozenset(
    {SOURCE_KIND_REPO_DOCUMENT, SOURCE_KIND_REPO_INSTRUCTION}
)
VERSIONED_REPO_KINDS: frozenset[str] = GIT_CODE_KINDS | REPO_DOCUMENT_KINDS
ALL_KNOWN_SOURCE_KINDS: frozenset[str] = (
    CONVERSATION_LOG_KINDS
    | GIT_CODE_KINDS
    | REPO_DOCUMENT_KINDS
    | frozenset({SOURCE_KIND_USER_STATEMENT})
)

SOURCE_GROUP_CONVERSATION_LOG = "conversation_log"
SOURCE_GROUP_GIT_CODE = "git_code"
SOURCE_GROUP_REPO_DOCUMENT = "repo_document"


def source_independence_group(kind: str) -> str | None:
    """Map a Source.kind to its independent evidence group key, or None if excluded.

    - All conversation log kinds share one group (chunks of a session are not independent).
    - Git code/commits share one group.
    - Repository documents/instructions share one group.
    - user_statement is excluded from corroboration promotion (returns None).
    - Any other unknown kind maps to itself so it is not silently dropped.
    """
    if kind == SOURCE_KIND_USER_STATEMENT:
        return None
    if kind in CONVERSATION_LOG_KINDS:
        return SOURCE_GROUP_CONVERSATION_LOG
    if kind in GIT_CODE_KINDS:
        return SOURCE_GROUP_GIT_CODE
    if kind in REPO_DOCUMENT_KINDS:
        return SOURCE_GROUP_REPO_DOCUMENT
    return kind
