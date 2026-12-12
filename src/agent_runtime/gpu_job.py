"""MC-14: run a local executor attempt under a GPU lease and record the lease as a measured span.

Safety: this module only WRAPS ``gpu_slot`` (which asks the arbiter, heartbeats and always releases). It changes no admission,
mutual exclusion, temperature or memory rule, adds no GPU monitor, and never retries or reroutes: a refusal (``GpuRefused``)
propagates so the caller keeps the job WAITING in its own queue. Recording the span is observation only and never breaks the job.
Deterministic and cloud candidates do not touch the GPU here and run ungated.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from .event_store import EventStore
from .execution import AttemptOutcome
from .gpu import GpuArbiter, gpu_slot
from .gpu.arbiter import Lease
from .local_job import run_local_job
from .routing import Candidate
from .span import emit_span

_LOG = logging.getLogger(__name__)
_WARNED = False


def lease_span_id(lease: Lease) -> str:
    """Unique per grant: the fencing token only grows per GPU, so (gpu, token) never repeats."""
    return f"gpu_lease:{lease.gpu_uuid}:{lease.token}"


def _record_lease_span(store: EventStore, trace_id: str, lease: Lease, start: datetime, end: datetime, outcome: str, *,
                       session_id: str | None, parent_span_id: str | None, workflow_id: str | None, run_id: str | None) -> None:
    global _WARNED
    try:
        emit_span(store, trace_id, lease_span_id(lease), "gpu_lease", start, end=end, outcome=outcome,
                  category="processing", resource="gpu", session_id=session_id, parent_span_id=parent_span_id,
                  workflow_id=workflow_id, run_id=run_id, detail=f"{lease.workload} {lease.vram_mib:.0f} MiB token {lease.token}")
    except Exception as exc:  # observation must never break the job
        if not _WARNED:
            _WARNED = True
            _LOG.warning("gpu lease span not recorded: %s", exc.__class__.__name__)


def run_local_job_gated(arbiter: GpuArbiter, candidate: Candidate, feedback: dict | None, *, owner: str, vram_mib: float,
                        task_id: str, workload: str = "ollama", peak_proven: bool = False, proof=None, heartbeat_s: float | None = None, store: EventStore | None = None,
                        trace_id: str | None = None, session_id: str | None = None, parent_span_id: str | None = None,
                        workflow_id: str | None = None, run_id: str | None = None,
                        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                        monotonic: Callable[[], float] = time.monotonic, **job_kwargs) -> AttemptOutcome:
    common = dict(task_id=task_id, store=store, trace_id=trace_id or f"task:{task_id}", session_id=session_id,
                  workflow_id=workflow_id, run_id=run_id, clock=clock, monotonic=monotonic, **job_kwargs)
    if candidate.kind != "local":
        return run_local_job(candidate, feedback, parent_span_id=parent_span_id, **common)
    beat = heartbeat_s if heartbeat_s is not None else arbiter.lease_seconds / 3          # the most the slot accepts
    lease: Lease | None = None
    start = end = None
    lease_outcome = "FAILED"
    writes: list[Callable[[], None]] = []          # span writes wait until the GPU is free
    try:
        with gpu_slot(arbiter, owner, workload, vram_mib, peak_proven=peak_proven, proof=proof, heartbeat_s=beat) as slot:   # GpuRefused propagates: stay WAITING
            lease = slot.lease
            start, t0 = clock(), monotonic()
            try:
                outcome = run_local_job(candidate, feedback, parent_span_id=lease_span_id(lease), write_span=writes.append,
                                        **common)
                lease_outcome = "FAILED" if slot.lost else "OK"
            except Exception:
                lease_outcome = "FAILED"
                raise
            except BaseException:                      # stopped from outside (KeyboardInterrupt, SystemExit): not a failure
                lease_outcome = "CANCELLED"
                raise
            finally:
                end = start + timedelta(seconds=max(0.0, monotonic() - t0))          # the job's hold, taken before any write
    finally:                                           # the lease is already released here: recording never lengthens the hold
        for write in writes:
            write()
        if store is not None and lease is not None and start is not None and end is not None:
            _record_lease_span(store, common["trace_id"], lease, start, end, lease_outcome, session_id=session_id,
                               parent_span_id=parent_span_id, workflow_id=workflow_id, run_id=run_id)
    return outcome
