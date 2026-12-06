"""Code path candidate rules for the TC-33 repository cross-check (TC-56, ADR-024 decision 6).

A string mentioned in a log excerpt becomes a repository path candidate only if it contains a
directory separator or ends with a known code/config extension. Version strings ("1.2.3",
"v1.0"), abbreviations ("e.g.") and domain names ("example.com") are not candidates, so they
never spend the per-decision tool budget. Candidates are then checked against the repository
tree at the baseline commit before any tool call is made for them.
"""

from __future__ import annotations

import re

# Lower-case extensions (without the dot) of source code, tests, build and config files.
KNOWN_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        # source
        "py",
        "pyi",
        "js",
        "jsx",
        "mjs",
        "cjs",
        "ts",
        "tsx",
        "java",
        "kt",
        "kts",
        "go",
        "rs",
        "rb",
        "php",
        "cs",
        "c",
        "h",
        "cc",
        "cpp",
        "hpp",
        "swift",
        "scala",
        "m",
        "mm",
        "dart",
        "lua",
        "sh",
        "bash",
        "ps1",
        "sql",
        "vue",
        "svelte",
        "html",
        "css",
        "scss",
        # config / build
        "json",
        "yaml",
        "yml",
        "toml",
        "ini",
        "cfg",
        "conf",
        "xml",
        "gradle",
        "lock",
        "md",
        "rst",
        "txt",
        "env",
        "example",
        "dockerfile",
        "mk",
    }
)
# Extension-less file names that are code/config by convention.
KNOWN_CODE_FILENAMES: frozenset[str] = frozenset(
    {"Dockerfile", "Makefile", "Procfile", "Gemfile", "Rakefile", "Jenkinsfile"}
)

# Token = path-like run of characters; trailing punctuation is stripped by the caller.
PATH_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-./]+")
_VERSION_LIKE_RE = re.compile(r"^v?\d+(\.\d+)+$", re.IGNORECASE)
# host-like first segment: labels separated by dots ending in an alphabetic TLD (2-6 chars)
_DOMAIN_RE = re.compile(r"^(?:[A-Za-z0-9-]+\.)+(?:com|org|net|io|dev|ai|co|kr|app|gov|edu)$")

_TEST_DIR_PARTS = frozenset({"tests", "test", "__tests__", "spec", "specs"})
_TEST_NAME_RE = re.compile(
    r"(^test_.+|.+_test\.[A-Za-z0-9]+$|.+\.(test|spec)\.[A-Za-z0-9]+$|^Test.+\.[A-Za-z0-9]+$)"
)


def normalize_path_token(token: str) -> str:
    """Trim surrounding dots/slashes and leading './' so 'src/a.py.' -> 'src/a.py'."""
    return token.strip().strip(".").strip("/")


def is_path_candidate(token: str) -> bool:
    """True if `token` looks like a repository path (separator or known code extension)."""
    norm = normalize_path_token(token)
    if not norm or _VERSION_LIKE_RE.match(norm):
        return False
    if "/" in norm:
        first = norm.split("/", 1)[0]
        if _DOMAIN_RE.match(first):
            return False  # URL host such as example.com/path
        # A path needs at least one real segment, not just "a/b" of digits/dots.
        return any(re.search(r"[A-Za-z_]", seg) for seg in norm.split("/"))
    if norm in KNOWN_CODE_FILENAMES:
        return True
    if "." not in norm:
        return False
    stem, _, ext = norm.rpartition(".")
    return bool(stem) and ext.lower() in KNOWN_CODE_EXTENSIONS


def extract_path_candidates(text: str) -> list[str]:
    """Path candidates in mention order (deduplicated)."""
    out: list[str] = []
    for raw in PATH_TOKEN_RE.findall(text or ""):
        norm = normalize_path_token(raw)
        if is_path_candidate(norm) and norm not in out:
            out.append(norm)
    return out


def is_test_path(path: str) -> bool:
    """tests/ directories, test_*.py, *_test.*, *.test.*, *.spec.* (VERIFY code evidence)."""
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    if not parts:
        return False
    if any(p.lower() in _TEST_DIR_PARTS for p in parts[:-1]):
        return True
    return bool(_TEST_NAME_RE.match(parts[-1]))
