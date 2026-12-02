"""DB + JSONL composite TraceSink (DB is API/UI source, JSONL is file copy)."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.db.models import ToolTrace
from app.interfaces.trace import TraceEvent, TraceSink


class CompositeTraceSink:
    """Persists trace events to DB tool_traces and mirrors them to a secondary sink (JSONL)."""

    def __init__(self, session: Session, file_sink: TraceSink | None = None) -> None:
        self._session = session
        self._file_sink = file_sink

    def emit(self, event: TraceEvent) -> None:
        self._session.add(
            ToolTrace(
                project_id=event.project_id,
                run_id=event.trace_id,
                step=event.step,
                tool_name=event.tool_name,
                safe_args=event.safe_args,
                result_status=event.result_status,
                attempt=event.attempt,
                latency_ms=event.latency_ms,
                usage=event.usage.model_dump(mode="json") if event.usage else None,
                error_code=event.error_code,
                error_detail=event.error_detail,
            )
        )
        self._session.flush()
        if self._file_sink is not None:
            self._file_sink.emit(event)
