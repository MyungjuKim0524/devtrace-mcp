"""Deterministic tech stack manifest parser and component classifier (TC-19, ADR-016).

Strictly treats repository contents as untrusted data (AGENTS C02):
- Uses Python standard library only (json, tomllib).
- Never executes, imports, or opens working-tree files directly; reads via
  scope-guarded run_git cat-file/show at the pinned baseline_commit.
- Enforces file size, count, string length, control-char, and masking limits.
"""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from pathlib import PurePosixPath
from typing import Any

from app.security.masking import mask_sensitive_text
from app.tools.git_runner import GitRunnerError, run_git
from app.tools.scope_guard import (
    ToolScopeContext,
    ToolScopeError,
    is_sensitive_path,
    require_allowed_path,
)

MAX_MANIFEST_BYTES = 256 * 1024
MAX_MANIFEST_FILES = 10
MAX_DEPENDENCIES = 40
MAX_LANGUAGES = 20
MAX_FRAMEWORKS = 20
MAX_DEP_NAME_LEN = 100
MAX_DEP_VERSION_LEN = 50
MAX_COMPONENTS = 30

_TARGET_MANIFEST_NAMES = frozenset({"package.json", "pyproject.toml", "requirements.txt"})

_FRAMEWORK_MAP: dict[str, str] = {
    "react": "React",
    "next": "Next.js",
    "vue": "Vue",
    "svelte": "Svelte",
    "vite": "Vite",
    "express": "Express",
    "@nestjs/core": "NestJS",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "three": "Three.js",
    "tailwindcss": "Tailwind CSS",
    "@supabase/supabase-js": "Supabase",
    "prisma": "Prisma",
    "sqlalchemy": "SQLAlchemy",
    "pydantic": "Pydantic",
    "pytest": "pytest",
    "vitest": "Vitest",
    "jest": "Jest",
    "typescript": "TypeScript",
}

_COMPONENT_GROUPS: dict[str, frozenset[str]] = {
    "frontend": frozenset({"frontend", "web", "client", "ui"}),
    "backend": frozenset({"backend", "server", "api"}),
    "docs": frozenset({"docs", "doc"}),
    "infra": frozenset({".github", "docker", "deploy", "infra", "k8s", "supabase"}),
    "tests": frozenset({"tests", "test", "e2e", "__tests__"}),
    "scripts": frozenset({"scripts", "tools"}),
}

_REQ_SPLIT_RE = re.compile(r"(===|~=|\!=|==|<=|>=|<|>|@)")


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def _clean_dep_name(raw: str) -> str | None:
    stripped = raw.strip()
    if not stripped or _has_control_chars(stripped):
        return None
    return mask_sensitive_text(stripped)[:MAX_DEP_NAME_LEN]


def _clean_dep_version(raw: str) -> str:
    stripped = raw.strip()
    if not stripped or _has_control_chars(stripped):
        return ""
    return mask_sensitive_text(stripped)[:MAX_DEP_VERSION_LEN]


def select_manifest_candidates(files: list[str]) -> list[str]:
    """Return up to 10 root or 1-level-deep manifest paths in deterministic order."""
    candidates: list[str] = []
    for rel in sorted(set(files)):
        posix = PurePosixPath(rel)
        if posix.name in _TARGET_MANIFEST_NAMES and len(posix.parts) <= 2:
            candidates.append(rel)
    return candidates[:MAX_MANIFEST_FILES]


def _parse_pep508_requirement(spec: str) -> tuple[str, str] | None:
    """Extract (package_name, version_spec) from a PEP 508 or requirements.txt line."""
    line = spec.split(";", 1)[0].strip()
    if not line:
        return None
    # Strip extras e.g. pydantic[email]>=2.0 -> pydantic>=2.0
    if "[" in line:
        head, _, tail = line.partition("[")
        if "]" in tail:
            _, _, after = tail.partition("]")
            line = f"{head}{after}".strip()
        else:
            line = head.strip()
    match = _REQ_SPLIT_RE.search(line)
    if match is None:
        return line.strip(), ""
    name = line[: match.start()].strip()
    version = line[match.start() :].strip()
    return (name, version) if name else None


def _parse_package_json(
    content: str,
) -> tuple[list[tuple[str, str, bool]], set[str]]:
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("package.json root must be an object")
    deps: list[tuple[str, str, bool]] = []
    for key, is_dev in (("dependencies", False), ("devDependencies", True)):
        section = data.get(key)
        if section is None:
            continue
        if not isinstance(section, dict):
            raise ValueError("dependencies section must be an object")
        for raw_name, raw_ver in section.items():
            if not isinstance(raw_name, str):
                continue
            ver_str = raw_ver if isinstance(raw_ver, str) else ""
            deps.append((raw_name, ver_str, is_dev))
    return deps, {"JavaScript/TypeScript"}


def _parse_pyproject_toml(
    content: str,
) -> tuple[list[tuple[str, str, bool]], set[str]]:
    data = tomllib.loads(content)
    if not isinstance(data, dict):
        raise ValueError("pyproject.toml root must be a table")
    deps: list[tuple[str, str, bool]] = []

    project_sec = data.get("project")
    if isinstance(project_sec, dict):
        proj_deps = project_sec.get("dependencies")
        if isinstance(proj_deps, list):
            for entry in proj_deps:
                if not isinstance(entry, str):
                    continue
                parsed = _parse_pep508_requirement(entry)
                if parsed is not None:
                    deps.append((parsed[0], parsed[1], False))

    tool_sec = data.get("tool")
    if isinstance(tool_sec, dict):
        poetry_sec = tool_sec.get("poetry")
        if isinstance(poetry_sec, dict):
            poetry_deps = poetry_sec.get("dependencies")
            if isinstance(poetry_deps, dict):
                for raw_name, raw_ver in poetry_deps.items():
                    if not isinstance(raw_name, str) or raw_name.lower() == "python":
                        continue
                    ver_str = raw_ver if isinstance(raw_ver, str) else ""
                    deps.append((raw_name, ver_str, False))
            groups = poetry_sec.get("group")
            if isinstance(groups, dict):
                for group_name, group_body in groups.items():
                    if not isinstance(group_body, dict):
                        continue
                    group_deps = group_body.get("dependencies")
                    if not isinstance(group_deps, dict):
                        continue
                    is_dev = str(group_name).lower() in {"dev", "test", "lint"}
                    for raw_name, raw_ver in group_deps.items():
                        if not isinstance(raw_name, str) or raw_name.lower() == "python":
                            continue
                        ver_str = raw_ver if isinstance(raw_ver, str) else ""
                        deps.append((raw_name, ver_str, is_dev))

    return deps, {"Python"}


def _parse_requirements_txt(
    content: str,
) -> tuple[list[tuple[str, str, bool]], set[str]]:
    deps: list[tuple[str, str, bool]] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        # Strip inline comment
        if " #" in line:
            line = line.split(" #", 1)[0].strip()
        lower = line.lower()
        if lower.startswith(("http://", "https://", "git+", "file:", "svn+", "hg+")):
            continue
        parsed = _parse_pep508_requirement(line)
        if parsed is not None:
            deps.append((parsed[0], parsed[1], False))
    return deps, {"Python"}


def extract_tech_stack(
    ctx: ToolScopeContext,
    files: list[str],
) -> dict[str, Any]:
    """Deterministically extract declared tech stack from scope-allowed manifests."""
    candidates = select_manifest_candidates(files)
    if not candidates:
        return {
            "available": False,
            "reason": "저장소 설정 파일 근거가 없습니다.",
        }

    manifests: list[str] = []
    languages: set[str] = set()
    frameworks: set[str] = set()
    all_deps: list[dict[str, Any]] = []
    parse_errors = 0

    for rel_path in candidates:
        if is_sensitive_path(rel_path):
            continue
        try:
            safe_path = require_allowed_path(rel_path, ctx)
            size_raw = run_git(
                ctx.repo_root, "cat-file", ["-s", f"{ctx.baseline_commit}:{safe_path}"]
            ).strip()
            if int(size_raw) > MAX_MANIFEST_BYTES:
                continue
            content = run_git(
                ctx.repo_root, "show", [f"{ctx.baseline_commit}:{safe_path}"]
            )
        except (ToolScopeError, GitRunnerError, ValueError, OSError, subprocess.TimeoutExpired):
            # A slow/odd untrusted repository must not break the whole tool response.
            continue

        filename = PurePosixPath(safe_path).name
        try:
            if filename == "package.json":
                parsed_deps, parsed_langs = _parse_package_json(content)
            elif filename == "pyproject.toml":
                parsed_deps, parsed_langs = _parse_pyproject_toml(content)
            elif filename == "requirements.txt":
                parsed_deps, parsed_langs = _parse_requirements_txt(content)
            else:
                continue
        except (
            json.JSONDecodeError,
            tomllib.TOMLDecodeError,
            UnicodeDecodeError,
            RecursionError,
            ValueError,
            TypeError,
            AttributeError,
        ):
            parse_errors += 1
            continue
        except Exception:  # noqa: BLE001 - last-resort guard for untrusted manifest content
            parse_errors += 1
            continue

        manifests.append(mask_sensitive_text(safe_path))
        languages.update(parsed_langs)
        for raw_name, raw_ver, is_dev in parsed_deps:
            clean_name = _clean_dep_name(raw_name)
            if clean_name is None:
                continue
            clean_ver = _clean_dep_version(raw_ver)
            all_deps.append(
                {
                    "manifest": mask_sensitive_text(safe_path),
                    "name": clean_name,
                    "version": clean_ver,
                    "dev": bool(is_dev),
                }
            )
            fw = _FRAMEWORK_MAP.get(clean_name.lower())
            if fw is not None:
                frameworks.add(fw)

    if not manifests:
        result: dict[str, Any] = {
            "available": False,
            "reason": "저장소 설정 파일 근거가 없습니다.",
        }
        if parse_errors > 0:
            result["parse_errors"] = parse_errors
        return result

    all_deps.sort(key=lambda d: (d["name"].lower(), d["manifest"], d["dev"]))
    dep_count = len(all_deps)
    return {
        "available": True,
        "basis": "declared_in_manifest",
        "status": "DIRECT_OBSERVED",
        "note": "설정 파일에 선언된 항목입니다. 실제 사용 여부는 확인하지 않았습니다.",
        "manifests": manifests,
        "languages": sorted(languages)[:MAX_LANGUAGES],
        "frameworks": sorted(frameworks)[:MAX_FRAMEWORKS],
        "dependencies": all_deps[:MAX_DEPENDENCIES],
        "dependency_count": dep_count,
        "truncated": dep_count > MAX_DEPENDENCIES,
        "parse_errors": parse_errors,
    }


def classify_area_name(top_dir: str) -> str:
    """Map a top-level directory name to a canonical component/area label (TC-19/TC-25)."""
    lowered = top_dir.strip().lower()
    if not lowered or lowered == "root":
        return "root"
    for group_name, aliases in _COMPONENT_GROUPS.items():
        if lowered in aliases:
            return group_name
    return mask_sensitive_text(top_dir)[:40] or "other"


def classify_components(top_dirs: list[str]) -> list[dict[str, str]]:
    """Classify top-level directories deterministically by folder name (INFERRED)."""
    components: list[dict[str, str]] = []
    for raw_dir in sorted(set(top_dirs))[:MAX_COMPONENTS]:
        lowered = raw_dir.lower()
        kind = "other"
        for group_kind, names in _COMPONENT_GROUPS.items():
            if lowered in names:
                kind = group_kind
                break
        components.append(
            {
                "path": mask_sensitive_text(raw_dir),
                "kind": kind,
                "basis": "directory_name",
                "status": "INFERRED",
            }
        )
    return components
