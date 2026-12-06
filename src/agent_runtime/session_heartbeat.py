"""``session_heartbeat/1.0`` (MISSION-CONTROL-002 MC-R26): what a P2S session says about itself, written to the EventStore.

The session writes; the Agent Bar only reads. A field a session does not know stays absent: consumers show it as unknown and
never fill it by guess. A heartbeat older than the consumer's threshold is STALE, not RUNNING. No second store: this is one more
RECORDED event type in the existing EventStore (``SESSION_HEARTBEAT``).
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from agent_runtime.agents.events import ACTIVITY_STATES, RecordError, _check_correlation, _check_schema, _req, _utc_ts
from agent_runtime.event_store import EventStore

SESSION_HEARTBEAT_SCHEMA = "session_heartbeat/1.0"
EVENT_TYPE = "SESSION_HEARTBEAT"
_OPTIONAL_STR = ("progress_unit", "name", "goal", "current_task", "current_stage", "model", "blocked_reason", "parent_run_id", "executor_id")
_OPTIONAL_LISTS = ("agents", "depends_on", "links", "resource_claims")
MAX_TEXT = 1024        # characters per free-text field
MAX_ITEMS = 64         # items per list
MAX_BYTES = 8192       # whole payload, extra unknown fields included
# Consumers MUST render every free-text field and `links` as plain text: never markup, never a command, never an auto-opened URL.


def _ts(v: str) -> datetime:
    return datetime.fromisoformat(v.replace("Z", "+00:00"))


def validate_session_heartbeat(rec: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(rec, Mapping):
        raise RecordError("heartbeat must be an object")
    try:
        size = len(json.dumps(rec, sort_keys=True))
    except (TypeError, ValueError, RecursionError):
        raise RecordError("heartbeat is not JSON-serialisable") from None
    if size > MAX_BYTES:
        raise RecordError(f"heartbeat larger than {MAX_BYTES} bytes")
    try:
        return _validate(rec)
    except (OverflowError, AttributeError, TypeError, RecursionError) as exc:                  # hostile shapes surface as RecordError
        raise RecordError(f"malformed heartbeat: {exc.__class__.__name__}") from None


def _validate(rec: Mapping[str, Any]) -> Mapping[str, Any]:
    _check_schema(rec, SESSION_HEARTBEAT_SCHEMA)
    _req(rec, "session_id", (str,))
    if not rec["session_id"].strip():
        raise RecordError("session_id must be non-empty")
    _req(rec, "ts", (str,))
    _utc_ts(rec["ts"])
    state = rec.get("activity_state")
    if not isinstance(state, str) or state not in ACTIVITY_STATES:
        raise RecordError(f"activity_state must be one of the known states (UNKNOWN is valid), got {state!r}")
    for k in _OPTIONAL_STR:
        v = rec.get(k)
        if v is not None and (not isinstance(v, str) or not v.strip() or len(v) > MAX_TEXT):
            raise RecordError(f"field {k!r} must be a non-empty string up to {MAX_TEXT} characters, or null")
    if len(rec["session_id"]) > MAX_TEXT:
        raise RecordError("session_id too long")
    for k in _OPTIONAL_LISTS:
        v = rec.get(k)
        if v is not None and (not isinstance(v, list) or len(v) > MAX_ITEMS
                              or not all(isinstance(x, str) and x and len(x) <= MAX_TEXT for x in v)):
            raise RecordError(f"field {k!r} must be a list of up to {MAX_ITEMS} non-empty strings")
    _check_correlation(rec)
    return rec


def emit_heartbeat(store: EventStore, session_id: str, activity_state: str, *, now: datetime | None = None,
                   **fields: Any) -> tuple[int, bool]:
    """Validate and record one heartbeat. Idempotent per (session, second, content): the same content twice is one event,
    but a DIFFERENT state in the same second is a new event (a FAILED must never be swallowed by an earlier RUNNING)."""
    ts = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    rec = {"schema": SESSION_HEARTBEAT_SCHEMA, "session_id": session_id, "ts": ts.isoformat().replace("+00:00", "Z"),
           "activity_state": activity_state, **{k: v for k, v in fields.items() if v is not None}}
    validate_session_heartbeat(rec)
    digest = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:16]
    return store.publish(EVENT_TYPE, f"hb:{session_id}:{rec['ts']}:{digest}", f"session:{session_id}", rec,
                         aggregate_type="session", producer=session_id)


def latest_heartbeats(store: EventStore) -> dict[str, dict]:
    """Newest valid heartbeat per session (by its own ``ts``). Invalid payloads are skipped, never repaired."""
    best: dict[str, dict] = {}
    for ev in store.events_by_type(EVENT_TYPE):
        try:
            rec = json.loads(ev["payload"])
            validate_session_heartbeat(rec)
        except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
            continue
        cur = best.get(rec["session_id"])
        if cur is None or _ts(rec["ts"]) >= _ts(cur["ts"]):
            best[rec["session_id"]] = rec
    return best
