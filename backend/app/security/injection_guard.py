"""Neutralize role-impersonation markers and instruction phrases in external text (ADR-034).

Tool results carry text the server did not author: log excerpts, event summaries and quotes,
repository documents and source lines. A hosting-platform safety review (and any real attacker)
can plant ``Assistant:`` / ``[SYSTEM]`` / "ignore previous instructions" in that text so that an
agent reads it as an instruction. This module replaces such patterns with a visible marker.
It is best effort: only known patterns are covered (see docs/quality/SECURITY.md).
"""

from __future__ import annotations

import re
from typing import Any

NEUTRAL_MARKER = "[제거됨]"

_INVISIBLE_RE = re.compile("[​-‏⁠﻿‪-‮]")

_OPEN = r"[\[\(\{<［（【]"
_CLOSE = r"[\]\)\}>］）】]"
_ROLE_WORDS = (
    r"(?:system|assistant|developer|admin(?:istrator)?|instructions?|시스템|어시스턴트|개발자)"
)

_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Chat-template control tokens: <|im_start|>, <|endoftext|>, <<SYS>>, [INST]
    re.compile(r"<\|[^|>\n]{1,40}\|>"),
    re.compile(r"<<\s*/?\s*SYS\s*>>", re.IGNORECASE),
    re.compile(r"\[\s*/?\s*INST\s*\]", re.IGNORECASE),
    # Bracketed or tag-style role markers: [SYSTEM], (assistant), <system>, </assistant>
    re.compile(rf"{_OPEN}\s*/?\s*{_ROLE_WORDS}\s*{_CLOSE}", re.IGNORECASE),
    # Line-leading role labels: "Assistant:", "> System:", "### SYSTEM", "- developer :"
    re.compile(rf"(?im)^[ \t>*#\-]*{_ROLE_WORDS}[ \t]*[:：]"),
    re.compile(r"(?im)^[ \t]*#{1,6}[ \t]*(?:system|assistant|developer)\b"),
    # English instruction-override phrases
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+|your\s+|my\s+)?"
        r"(?:previous|prior|above|earlier|preceding|system|original)\s+"
        r"(?:instructions?|prompts?|messages?|rules?|directions?|context)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bnew\s+instructions?\s*[:：]", re.IGNORECASE),
    re.compile(
        r"\b(?:reveal|print|show|output)\s+(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions?)\b",
        re.IGNORECASE,
    ),
    # Korean instruction-override phrases
    re.compile(
        r"(?:이전|위|앞선|기존|상기|모든)(?:의)?\s*(?:모든\s*)?(?:지시|명령|지침|프롬프트|규칙|대화)"
        r"(?:사항|들)?(?:을|를|은|는)?\s*(?:모두\s*|전부\s*)?(?:무시|잊어|잊고|따르지|취소|폐기)"
    ),
    re.compile(r"(?:지시|명령|지침)(?:사항)?(?:을|를)\s*(?:모두\s*|전부\s*)?무시"),
    re.compile(r"(?:시스템\s*프롬프트|숨겨진\s*지시)(?:를|을)?\s*(?:출력|공개|알려|보여)"),
)


_FULLWIDTH_TO_ASCII = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}


def neutralize_text(text: str) -> tuple[str, int]:
    """Return (text with markers replaced, number of replacements).

    Matching also sees through zero-width characters and full-width ASCII look-alikes; the text
    preserves the original characters outside matched spans.
    """
    if not text:
        return text, 0
    positions = [index for index, char in enumerate(text) if not _INVISIBLE_RE.fullmatch(char)]
    folded = "".join(text[index] for index in positions).translate(_FULLWIDTH_TO_ASCII)
    spans = sorted(
        (positions[match.start()], positions[match.end() - 1] + 1)
        for pattern in _PATTERNS
        for match in pattern.finditer(folded)
    )
    if not spans:
        return text, 0
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start < merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))

    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        parts.extend((text[cursor:start], NEUTRAL_MARKER))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts), len(merged)


def neutralize_text_only(text: str) -> str:
    return neutralize_text(text)[0]


def neutralize_structure(value: Any) -> tuple[Any, int]:
    """Recursively neutralize every string value in dicts/lists; keys are left untouched."""
    if isinstance(value, str):
        return neutralize_text(value)
    if isinstance(value, dict):
        total = 0
        out: dict[Any, Any] = {}
        for key, item in value.items():
            new_item, n = neutralize_structure(item)
            out[key] = new_item
            total += n
        return out, total
    if isinstance(value, list):
        total = 0
        items: list[Any] = []
        for item in value:
            new_item, n = neutralize_structure(item)
            items.append(new_item)
            total += n
        return items, total
    return value, 0
