"""``span/1.0`` (MISSION-CONTROL-002 MC-R28/R29/R31/R34): OpenTelemetry-shaped spans as RECORDED EventStore facts.

A span says what ran, when, under which trace/parent, and how its time is classified (processing, queue wait, lock wait).
Producers write; the Agent Bar only reads. Absent = unknown, never zero. No second store: one more RECORDED event type (``SPAN``).

``trace_summary`` never ADDS concurrent time: totals come from the union of intervals, and the critical path is the heaviest chain of
non-overlapping spans. Open spans (no ``end``) are listed, never counted as elapsed work.
"""
from __future__ import annotations

import bisect
import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from agent_runtime.agents.events import RecordError, _req, _utc_ts
from agent_runtime.event_store import EventStore

SPAN_SCHEMA = "span/1.0"
EVENT_TYPE = "SPAN"
CATEGORIES = ("processing", "queue_wait", "lock_wait")
OUTCOMES = ("OK", "FAILED", "CANCELLED", "UNKNOWN")
VRAY_MODES = ("cpu", "gpu", "unknown")
_OPTIONAL_STR = ("parent_span_id", "session_id", "executor_id", "camera", "resource", "model", "detail",
                 "workflow_id", "run_id")
MAX_TEXT = 512
MAX_BYTES = 4096


def _ts(v: str) -> datetime:
    return datetime.fromisoformat(v.replace("Z", "+00:00"))


def validate_span(rec: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(rec, Mapping):
        raise RecordError("span must be an object")
    try:
        if len(json.dumps(rec, sort_keys=True)) > MAX_BYTES:
            raise RecordError(f"span larger than {MAX_BYTES} bytes")
    except (TypeError, ValueError, RecursionError):
        raise RecordError("span is not JSON-serialisable") from None
    try:
        return _validate(rec)
    except (OverflowError, AttributeError, TypeError, RecursionError) as exc:
        raise RecordError(f"malformed span: {exc.__class__.__name__}") from None


def _validate(rec: Mapping[str, Any]) -> Mapping[str, Any]:
    if rec.get("schema") != SPAN_SCHEMA:
        raise RecordError(f"schema must be {SPAN_SCHEMA!r}")
    for k in ("trace_id", "span_id", "name", "start"):
        _req(rec, k, (str,))
        if not rec[k].strip() or len(rec[k]) > MAX_TEXT:
            raise RecordError(f"field {k!r} must be a non-empty string up to {MAX_TEXT} characters")
    _utc_ts(rec["start"])
    end = rec.get("end")
    if end is not None:
        if not isinstance(end, str):
            raise RecordError("end must be an ISO 8601 UTC string or null")
        _utc_ts(end)
        if _ts(end) < _ts(rec["start"]):
            raise RecordError("end before start")
        if rec.get("outcome") not in OUTCOMES:
            raise RecordError(f"a finished span needs outcome in {OUTCOMES}")
    elif rec.get("outcome") is not None:
        raise RecordError("an open span has no outcome yet")
    if rec.get("category", "processing") not in CATEGORIES:
        raise RecordError(f"category must be one of {CATEGORIES}")
    if rec.get("vray_mode") is not None and rec["vray_mode"] not in VRAY_MODES:
        raise RecordError(f"vray_mode must be one of {VRAY_MODES} (never guessed)")
    for k in _OPTIONAL_STR:
        v = rec.get(k)
        if v is not None and (not isinstance(v, str) or not v.strip() or len(v) > MAX_TEXT):
            raise RecordError(f"field {k!r} must be a non-empty string up to {MAX_TEXT} characters, or null")
    if rec.get("parent_span_id") == rec["span_id"]:
        raise RecordError("a span cannot be its own parent")
    return rec


def emit_span(store: EventStore, trace_id: str, span_id: str, name: str, start: datetime, *, end: datetime | None = None,
              outcome: str | None = None, **fields: Any) -> tuple[int, bool]:
    """Record a span (open when ``end`` is None; the finished span is a later event with the same span_id).
    Idempotent per (trace, span, open|closed)."""
    def iso(d: datetime) -> str:
        if d.tzinfo is None:
            raise RecordError("span times must be timezone-aware")
        return d.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

    if end is None and outcome is not None:
        raise RecordError("an open span has no outcome yet")
    rec = {"schema": SPAN_SCHEMA, "trace_id": trace_id, "span_id": span_id, "name": name, "start": iso(start),
           **({"end": iso(end), "outcome": outcome} if end is not None else {}),
           **{k: v for k, v in fields.items() if v is not None}}
    validate_span(rec)
    state = "closed" if end is not None else "open"
    digest = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:16]
    return store.publish(EVENT_TYPE, f"span:{trace_id}:{span_id}:{state}:{digest}", f"trace:{trace_id}", rec,
                         aggregate_type="trace", producer=fields.get("session_id") or "span")


def spans_for_trace(store: EventStore, trace_id: str) -> list[dict]:
    """One record per span_id: the closed version wins over the open one. Invalid payloads are skipped, never repaired."""
    best: dict[str, dict] = {}
    for ev in store.events_by_type(EVENT_TYPE):
        try:
            rec = json.loads(ev["payload"])
            validate_span(rec)
        except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
            continue
        if rec["trace_id"] != trace_id:
            continue
        cur = best.get(rec["span_id"])
        if cur is None or rec.get("end") is not None:          # closed wins over open; between closed versions the LATEST event wins
            best[rec["span_id"]] = rec
    return sorted(best.values(), key=lambda r: (_ts(r["start"]), r["span_id"]))


def _union_seconds(intervals: list[tuple[float, float]]) -> float:
    total, cur_end = 0.0, None
    for s, e in sorted(intervals):
        if cur_end is None or s > cur_end:
            total += e - s
            cur_end = e
        elif e > cur_end:
            total += e - cur_end
            cur_end = e
    return total


def _measure(intervals: list[tuple[float, float]]) -> float | None:
    return _union_seconds(intervals) if intervals else None                 # nothing of this kind was measured: unknown, not 0


def trace_summary(spans: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Wall-clock total, processing / queue-wait / lock-wait (each the UNION of its intervals, so overlap is never summed), and
    the critical path. Open spans are listed in ``open_spans`` and excluded from every number. Nothing finished -> every
    measure is None (unknown), never 0."""
    done = [s for s in spans if s.get("end") is not None]
    open_ids = sorted(s["span_id"] for s in spans if s.get("end") is None)
    if not done:
        return {"total_s": None, "processing_s": None, "queue_wait_s": None, "lock_wait_s": None,
                "critical_path": [], "critical_path_s": None, "open_spans": open_ids}
    iv = [(s, _ts(s["start"]).timestamp(), _ts(s["end"]).timestamp()) for s in done]
    by_cat = {c: [(a, b) for s, a, b in iv if s.get("category", "processing") == c] for c in CATEGORIES}
    # critical path = heaviest chain of non-overlapping finished spans; ties break by span_id for determinism
    ordered = sorted(iv, key=lambda t: (t[2], t[0]["span_id"]))
    ends = [t[2] for t in ordered]
    best = [0.0] * (len(ordered) + 1)
    take: list[bool] = [False] * len(ordered)
    prev: list[int] = [0] * len(ordered)
    for i, (_s, a, b) in enumerate(ordered):
        j = bisect.bisect_right(ends, a, 0, i)
        with_it = best[j] + (b - a)
        prev[i] = j
        if with_it > best[i]:
            best[i + 1], take[i] = with_it, True
        else:
            best[i + 1] = best[i]
    path: list[str] = []
    i = len(ordered)
    while i > 0:
        if take[i - 1]:
            path.append(ordered[i - 1][0]["span_id"])
            i = prev[i - 1]
        else:
            i -= 1
    path.reverse()
    return {"total_s": max(b for _s, _a, b in iv) - min(a for _s, a, _b in iv),
            "processing_s": _measure(by_cat["processing"]), "queue_wait_s": _measure(by_cat["queue_wait"]),
            "lock_wait_s": _measure(by_cat["lock_wait"]),
            "critical_path": path, "critical_path_s": best[-1], "open_spans": open_ids}
