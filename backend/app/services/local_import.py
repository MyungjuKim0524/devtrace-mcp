"""Import a builder-analysed project into the local DB (Phase C6 TC-61, plan D1·D2).

Flow: the local app sends a log to the contest server, the user runs the analysis in the
builder, then the local app fetches `export_private_project` pages and calls
`import_exported_project`. Every import creates a **new** local project (D2: re-importing never
overwrites, so local learning records keep pointing at the data they were made from).

Every row gets a fresh id (id columns are 36 chars, so prefixing the remote id does not fit),
and every reference is rewritten through the id map. A reference that cannot be resolved
aborts the whole import: silently dropping a link would make the local report differ from the
server's (C04).
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import (
    AgentRun,
    Claim,
    ClaimEvidence,
    DecisionEvent,
    DecisionRecord,
    DevelopmentEvent,
    EventEvidence,
    Evidence,
    ExtractionWindow,
    Project,
    Review,
    Source,
)
from app.services.contest_export import EXPORT_TABLES, EXPORT_VERSION, WINDOW_ITEMS_TABLE

IMPORTED_VISIBILITY = "imported"


class ImportIntegrityError(ValueError):
    """The exported data is incomplete or inconsistent; nothing was written."""


def _new_id() -> str:
    return uuid.uuid4().hex


def _local_stamp(moment: datetime) -> str:
    """Import time in this machine's zone with its UTC offset (TC-68: UTC was shown bare)."""
    local = moment.astimezone()
    offset = local.strftime("%z") or "+0000"
    return f"{local:%Y-%m-%d %H:%M} (UTC{offset[:3]}:{offset[3:]})"


def _dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


class _IdMap:
    def __init__(self) -> None:
        self._maps: dict[str, dict[str, str]] = {}

    def add(self, kind: str, old: str) -> str:
        new = _new_id()
        self._maps.setdefault(kind, {})[old] = new
        return new

    def get(self, kind: str, old: str | None, *, field: str) -> str | None:
        if old is None:
            return None
        try:
            return self._maps[kind][old]
        except KeyError as exc:
            raise ImportIntegrityError(f"{field} references an unknown {kind} id") from exc


def import_exported_project(
    db: Session,
    *,
    manifest: Mapping[str, Any],
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    now: datetime | None = None,
) -> str:
    """Write one exported project as a new local project and return its local id."""
    if manifest.get("export_version") != EXPORT_VERSION:
        raise ImportIntegrityError("unsupported export_version")
    counts = manifest.get("tables") or {}
    for name in EXPORT_TABLES:
        rows = tables.get(name, [])
        if len(rows) != int(counts.get(name, -1)):
            raise ImportIntegrityError(f"table {name}: row count does not match the manifest")

    src = manifest["project"]
    imported_at = now or datetime.now(UTC)
    ids = _IdMap()
    project_id = _new_id()
    name = f"{src['name']} · 빌더 분석 {_local_stamp(imported_at)}"[:120]

    try:
        db.add(
            Project(
                id=project_id,
                name=name,
                source_type=src["source_type"],
                repository_ref=src["repository_ref"],
                baseline_commit=src["baseline_commit"],
                allowed_scope=src["allowed_scope"],
                consent_scope=src.get("consent_scope"),
                consent_to_store_masked_excerpts=bool(src["consent_to_store_masked_excerpts"]),
                consent_to_builder_processing=bool(src["consent_to_builder_processing"]),
                consent_to_third_party_llm=bool(src["consent_to_third_party_llm"]),
                visibility=IMPORTED_VISIBILITY,
                access_token_hash=None,
                created_at=imported_at,
            )
        )
        db.flush()

        for r in tables.get("agent_runs", []):
            db.add(AgentRun(
                id=ids.add("run", r["id"]), project_id=project_id, mode=r["mode"],
                goal=r["goal"], baseline_commit=r["baseline_commit"], state=r["state"],
                budget={}, counters=r.get("counters") or {},
                termination_reason=r.get("termination_reason"),
                model_version=r.get("model_version"), prompt_version=r.get("prompt_version"),
                created_at=_dt(r.get("created_at")) or imported_at,
            ))
        for r in tables.get("sources", []):
            db.add(Source(
                id=ids.add("source", r["id"]), project_id=project_id, kind=r["kind"],
                external_id=r["external_id"], version=r["version"],
                collected_at=_dt(r.get("collected_at")), content_hash=r.get("content_hash"),
                validation_status=r.get("validation_status"),
                scan_findings_json=r.get("scan_findings_json"),
            ))
        db.flush()

        # Windows reference evidence ids, and evidence does not reference windows: map evidence
        # ids first, then write windows with the mapped list.
        evidence_rows = list(tables.get("evidence", []))
        for r in evidence_rows:
            ids.add("evidence", r["id"])
        items_by_window: dict[str, list[Mapping[str, Any]]] = {}
        for it in tables.get(WINDOW_ITEMS_TABLE, []):
            items_by_window.setdefault(str(it["window_id"]), []).append(it)
        window_ids = {str(r["id"]) for r in tables.get("extraction_windows", [])}
        if set(items_by_window) - window_ids:
            raise ImportIntegrityError(f"{WINDOW_ITEMS_TABLE} references an unknown window id")
        for r in tables.get("extraction_windows", []):
            items = sorted(items_by_window.get(str(r["id"]), []), key=lambda i: int(i["position"]))
            if [int(i["position"]) for i in items] != list(range(len(items))):
                raise ImportIntegrityError(f"{WINDOW_ITEMS_TABLE}: positions are not contiguous")
            db.add(ExtractionWindow(
                id=ids.add("window", r["id"]), project_id=project_id, status=r["status"],
                locator_list=[i["locator"] for i in items if i.get("locator") is not None],
                evidence_ids_json=[
                    ids.get("evidence", i["evidence_id"],
                            field=f"{WINDOW_ITEMS_TABLE}.evidence_id")
                    for i in items if i.get("evidence_id") is not None
                ],
                rubric_version=r.get("rubric_version"), attempts=r.get("attempts") or 0,
                rejected_count=r.get("rejected_count") or 0,
                issued_at=_dt(r.get("issued_at")), submitted_at=_dt(r.get("submitted_at")),
            ))
        for r in evidence_rows:
            db.add(Evidence(
                id=ids.get("evidence", r["id"], field="evidence.id"), project_id=project_id,
                source_id=ids.get("source", r["source_id"], field="evidence.source_id"),
                locator=r["locator"], safe_excerpt=r["safe_excerpt"],
                content_hash=r["content_hash"],
                analyzed_run_id=ids.get("run", r.get("analyzed_run_id"),
                                        field="evidence.analyzed_run_id"),
                seq=r.get("seq"), speaker_role=r.get("speaker_role"),
                tool_names_json=r.get("tool_names_json"),
            ))
        db.flush()

        event_rows = list(tables.get("development_events", []))
        for r in event_rows:
            ids.add("event", r["id"])
        for r in event_rows:
            db.add(DevelopmentEvent(
                id=ids.get("event", r["id"], field="development_events.id"),
                project_id=project_id, actor=r["actor"], action=r["action"],
                occurred_at=_dt(r.get("occurred_at")), summary=r["summary"],
                source_origin=r.get("source_origin"),
                window_id=ids.get("window", r.get("window_id"),
                                  field="development_events.window_id"),
                quote_text=r.get("quote_text"), attempt_count=r.get("attempt_count"),
                target_decision_event_id=None,  # self-reference: set after all events exist
                batch_index=r.get("batch_index"), target_link_quote=r.get("target_link_quote"),
                target_link_status=r.get("target_link_status"),
                unlinked_reason=r.get("unlinked_reason"),
            ))
        db.flush()
        # SQLite checks foreign keys row by row, so self-references are written in a second pass.
        for r in event_rows:
            target = ids.get("event", r.get("target_decision_event_id"),
                             field="development_events.target_decision_event_id")
            if target is not None:
                row = db.get(DevelopmentEvent, ids.get("event", r["id"], field="id"))
                assert row is not None
                row.target_decision_event_id = target
        db.flush()
        for r in tables.get("event_evidence", []):
            db.add(EventEvidence(
                project_id=project_id,
                event_id=ids.get("event", r["event_id"], field="event_evidence.event_id"),
                evidence_id=ids.get("evidence", r["evidence_id"],
                                    field="event_evidence.evidence_id"),
                relation_status=r.get("relation_status"),
            ))

        decision_rows = list(tables.get("decision_records", []))
        for r in decision_rows:
            ids.add("decision", r["id"])
        for r in decision_rows:
            db.add(DecisionRecord(
                id=ids.get("decision", r["id"], field="decision_records.id"),
                project_id=project_id, problem=r.get("problem"),
                alternatives=r.get("alternatives"), constraints=r.get("constraints"),
                decision=r["decision"], state=r["state"],
                previous_id=None,  # self-reference: set after all decisions exist
            ))
        db.flush()
        for r in decision_rows:
            previous = ids.get("decision", r.get("previous_id"),
                               field="decision_records.previous_id")
            if previous is not None:
                row = db.get(DecisionRecord, ids.get("decision", r["id"], field="id"))
                assert row is not None
                row.previous_id = previous
        db.flush()
        for r in tables.get("decision_events", []):
            db.add(DecisionEvent(
                project_id=project_id,
                decision_id=ids.get("decision", r["decision_id"],
                                    field="decision_events.decision_id"),
                event_id=ids.get("event", r["event_id"], field="decision_events.event_id"),
                relation_type=r["relation_type"], status=r.get("status"),
            ))
        for r in tables.get("claims", []):
            db.add(Claim(
                id=ids.add("claim", r["id"]), project_id=project_id, statement=r["statement"],
                verification_status=r["verification_status"],
                uncertainty_reason=r.get("uncertainty_reason"),
                decision_id=ids.get("decision", r.get("decision_id"), field="claims.decision_id"),
                claim_kind=r.get("claim_kind"),
                created_run_id=ids.get("run", r.get("created_run_id"),
                                       field="claims.created_run_id"),
            ))
        db.flush()
        for r in tables.get("claim_evidence", []):
            db.add(ClaimEvidence(
                project_id=project_id,
                claim_id=ids.get("claim", r["claim_id"], field="claim_evidence.claim_id"),
                evidence_id=ids.get("evidence", r["evidence_id"],
                                    field="claim_evidence.evidence_id"),
                relation_status=r.get("relation_status"),
            ))
        for r in tables.get("reviews", []):
            db.add(Review(
                id=_new_id(), project_id=project_id,
                claim_id=ids.get("claim", r.get("claim_id"), field="reviews.claim_id"),
                event_id=ids.get("event", r.get("event_id"), field="reviews.event_id"),
                review_status=r["review_status"], user_statement=r.get("user_statement"),
                created_at=_dt(r.get("created_at")) or imported_at,
            ))
        db.commit()
    except Exception:
        db.rollback()
        raise
    return project_id


ToolCall = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


async def fetch_export(
    call: ToolCall, *, project_id: str, project_token: str
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Read the manifest and every table page through `export_private_project`."""
    base = {"project_id": project_id, "project_token": project_token}
    manifest = await call("export_private_project", base)
    if manifest.get("error"):
        raise ImportIntegrityError(f"export failed: {manifest['error']}")
    tables: dict[str, list[dict[str, Any]]] = {}
    for name in EXPORT_TABLES:
        rows: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            args: dict[str, Any] = {**base, "table": name}
            if cursor:
                args["cursor"] = cursor
            page = await call("export_private_project", args)
            if page.get("error"):
                raise ImportIntegrityError(f"export {name} failed: {page['error']}")
            items = page.get("items") or []
            if page.get("has_more") and not items:
                raise ImportIntegrityError(f"export {name}: a single row exceeds the response cap")
            rows.extend(items)
            if not page.get("has_more"):
                break
            cursor = page.get("next_cursor")
        tables[name] = rows
    return manifest, tables
