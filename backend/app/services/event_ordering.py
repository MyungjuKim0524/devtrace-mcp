"""Shared deterministic event ordering by earliest linked evidence seq (P2)."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import DevelopmentEvent, EventEvidence, Evidence, Source
from app.domain.source_kinds import CONVERSATION_LOG_KINDS


def order_events_by_log_seq(
    db: Session, *, project_id: str, events: Sequence[DevelopmentEvent]
) -> list[DevelopmentEvent]:
    """Order events by MIN(Evidence.seq) via a single EventEvidence->Evidence join/group.

    - Conversation-log events (seq > 0 across chunks, UUID or line-N) sort by
      (min_seq, actor, action, summary, id).
    - Code-only and ungrounded events sort after log events by (inf, actor, action, summary, id).
      Only conversation-log Sources count: Path B repo documents and git commits also carry
      seq > 0 (registration order), so seq alone would interleave them with log messages.
    - Executes a single SQL query regardless of event count (no N+1).
    """
    ids = [e.id for e in events]
    if not ids:
        return []
    rows = db.execute(
        select(EventEvidence.event_id, func.min(Evidence.seq))
        .join(
            Evidence,
            (EventEvidence.project_id == Evidence.project_id)
            & (EventEvidence.evidence_id == Evidence.id),
        )
        .join(
            Source,
            (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
        )
        .where(
            EventEvidence.project_id == project_id,
            EventEvidence.event_id.in_(ids),
            Source.kind.in_(CONVERSATION_LOG_KINDS),
            Evidence.seq > 0,
        )
        .group_by(EventEvidence.event_id)
    ).all()
    seq_by_event = {eid: int(seq) for eid, seq in rows if seq is not None and int(seq) > 0}
    return sorted(
        events,
        key=lambda e: (
            seq_by_event.get(e.id, float("inf")),
            e.actor,
            e.action,
            e.summary,
            e.id,
        ),
    )
