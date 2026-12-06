"""Which log-window messages were actually delivered to the builder (ADR-027).

The builder platform passes only the first 6,000 characters of a tool result, so one
extraction window can span several `get_log_window` pages (ADR-026). An agent that submits
after reading only the first page would close the window with the remaining messages never
analyzed. `get_log_window` records the evidence ids it actually returned (after the response
cap), and `submit_extracted_events` refuses a submission until every message of the window was
delivered at least once.

State is process memory on purpose: no schema change, and the contest server runs as a single
instance. After a restart the record is empty and the check fails closed — the agent is told
to fetch the window again (cursor from the first undelivered message), which is harmless. The
store holds only window ids and evidence ids (no text) and is bounded (oldest windows dropped).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterable, Sequence

_MAX_TRACKED_WINDOWS = 2000


class WindowDeliveryTracker:
    """Bounded, thread-safe map window_id -> evidence ids delivered to the client."""

    def __init__(self, max_windows: int = _MAX_TRACKED_WINDOWS) -> None:
        self._max = max(1, max_windows)
        self._delivered: OrderedDict[str, set[str]] = OrderedDict()
        self._lock = threading.Lock()

    def record(self, window_id: str, evidence_ids: Iterable[str]) -> None:
        ids = {str(e) for e in evidence_ids if e}
        if not window_id or not ids:
            return
        with self._lock:
            seen = self._delivered.pop(window_id, set())
            seen |= ids
            self._delivered[window_id] = seen  # most recently used last
            while len(self._delivered) > self._max:
                self._delivered.popitem(last=False)

    def first_undelivered(
        self, window_id: str, ordered_evidence_ids: Sequence[str]
    ) -> tuple[int, int] | None:
        """(offset of the first undelivered message, undelivered count), or None if complete."""
        with self._lock:
            seen = set(self._delivered.get(window_id, set()))
        missing = [i for i, eid in enumerate(ordered_evidence_ids) if eid not in seen]
        if not missing:
            return None
        return missing[0], len(missing)

    def forget(self, window_id: str) -> None:
        with self._lock:
            self._delivered.pop(window_id, None)

    def clear(self) -> None:
        with self._lock:
            self._delivered.clear()


WINDOW_DELIVERY = WindowDeliveryTracker()
