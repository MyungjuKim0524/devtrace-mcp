"""JSONL file TraceSink implementation (AGENT_HARNESS.md §실행 Trace 계약)."""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

from app.interfaces.trace import TraceEvent

_logger = logging.getLogger("devtrace.trace")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class JsonlTraceSink:
    """Writes one JSON line per event to logs/<project_id>/<run_id>.jsonl.

    Never raises on disk write failure: logs a single stderr warning and increments
    `write_failures` so agent execution can continue.
    """

    def __init__(self, base_dir: Path, emit_stdout_summary: bool = False) -> None:
        self._base_dir = base_dir
        self._emit_stdout_summary = emit_stdout_summary
        self.write_failures: int = 0
        self._warned_once: bool = False

    def target_path(self, project_id: str, trace_id: str) -> Path:
        if not _SAFE_ID_RE.match(project_id) or not _SAFE_ID_RE.match(trace_id):
            raise ValueError("Invalid project_id or trace_id format for TraceSink path.")
        resolved_base = self._base_dir.resolve()
        candidate = (resolved_base / project_id / f"{trace_id}.jsonl").resolve()
        if not candidate.is_relative_to(resolved_base):
            raise ValueError("TraceSink target path escapes base_dir.")
        return candidate

    def emit(self, event: TraceEvent) -> None:
        payload = event.model_dump(mode="json")
        # Enforce 1KB cap on safe_args JSON serialization
        args_json = json.dumps(payload.get("safe_args", {}), ensure_ascii=False)
        if len(args_json.encode("utf-8")) > 1024:
            payload["safe_args"] = {"_truncated": "safe_args exceeded 1KB limit"}

        line = json.dumps(payload, ensure_ascii=False)
        try:
            path = self.target_path(event.project_id, event.trace_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except (OSError, ValueError) as exc:
            self.write_failures += 1
            if not self._warned_once:
                self._warned_once = True
                _logger.warning(
                    "TraceSink write failed (%s): %s", type(exc).__name__, str(exc)[:120]
                )
                print(
                    f"[WARN] TraceSink write failed ({type(exc).__name__})",
                    file=sys.stderr,
                )

        if self._emit_stdout_summary:
            _logger.info(
                "%s %s %s %s %dms",
                event.trace_id,
                event.step,
                event.tool_name or "-",
                event.result_status,
                event.latency_ms,
            )
