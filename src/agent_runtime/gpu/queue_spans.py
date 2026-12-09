"""Arbiter event -> ``span/1.0`` (MC-13/MC-15 producer for the GPU queue). Same EventStore, no second store.

Plug it into the arbiter: ``GpuArbiter(..., on_event=QueueSpanSink(store))`` (or ``chained(sink, other)``). When a waiter finally
gets the GPU, the arbiter reports ``GPU_QUEUE_WAIT_ENDED`` with the wait it MEASURED on its monotonic clock; this sink writes one
closed span (``category: queue_wait``, ``resource: gpu``) ending now and starting ``waited_s`` earlier.

Unique id: ``gpu_queue_wait:<gpu_uuid>:<fencing token>``. The token only grows per GPU, so two grants for the same owner and workload
in the same second (or from two processes) never share a ``span_id``, and the id pairs with the ``gpu_lease:<gpu_uuid>:<token>`` span
of the same grant. An event without a token (an older arbiter) falls back to a random id: still unique, just not pairable.

Safety: observation only. It never touches admission, the lease or the GPU, and a failure to record NEVER breaks the job: it is
swallowed and warned about once.
"""
from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from agent_runtime.event_store import EventStore
from agent_runtime.span import emit_span

EVENT = "GPU_QUEUE_WAIT_ENDED"
SPAN_NAME = "gpu_queue_wait"
_log = logging.getLogger(__name__)


class QueueSpanSink:
    def __init__(self, store: EventStore, *, trace_id: Callable[[str], str] | None = None,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self._store = store
        self._trace = trace_id or (lambda owner: f"gpu:{owner}")
        self._now = now
        self._warned = False

    def __call__(self, name: str, data: dict) -> None:
        if name != EVENT:
            return
        try:
            end = self._now()
            owner, workload, waited = data["owner"], data["workload"], float(data["waited_s"])
            if not 0 <= waited < 7 * 24 * 3600:                       # absurd wait = a bad stamp, never a span
                return
            gpu, token = data.get("gpu"), data.get("token")
            span_id = f"gpu_queue_wait:{gpu}:{token}" if gpu and token is not None else f"gpu_queue_wait:{uuid.uuid4().hex}"
            emit_span(self._store, self._trace(owner), span_id, SPAN_NAME,
                      end - timedelta(seconds=waited), end=end, outcome="OK", category="queue_wait", resource="gpu",
                      session_id=owner, detail=f"workload {workload}; wait measured by the arbiter (monotonic)")
        except Exception as exc:                                       # never break the job over telemetry
            if not self._warned:
                self._warned = True
                _log.warning("gpu queue span not recorded (further failures are silent): %s: %s", exc.__class__.__name__, exc)


def chained(*sinks: Callable[[str, dict], None]) -> Callable[[str, dict], None]:
    """One ``on_event`` that feeds several observers; each is isolated from the others' failures."""
    def fan(name: str, data: dict) -> None:
        for sink in sinks:
            try:
                sink(name, data)
            except Exception:
                pass
    return fan
