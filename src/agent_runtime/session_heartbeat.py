"""``session_heartbeat/1.0`` (MISSION-CONTROL-002 MC-R26): what a P2S session says about itself, written to the EventStore.

The session writes; the Agent Bar only reads. A field a session does not know stays absent: consumers show it as unknown and
never fill it by guess. A heartbeat older than the consumer's threshold is STALE, not RUNNING. No second store: this is one more
RECORDED event type in the existing EventStore (``SESSION_HEARTBEAT``).
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from agent_runtime.agents.events import ACTIVITY_STATES, RecordError, _check_correlation, _check_schema, _req, _utc_ts
from agent_runtime.event_store import EventStore

SESSION_HEARTBEAT_SCHEMA = "session_heartbeat/1.0"
EVENT_TYPE = "SESSION_HEARTBEAT"
_OPTIONAL_STR = ("name", "goal", "current_task", "current_stage", "model", "blocked_reason", "parent_run_id", "executor_id")
_OPTIONAL_LISTS = ("agents", "depends_on", "links")


def validate_session_heartbeat(rec: Mapping[str, Any]) -> Mapping[str, Any]:
    _check_schema(rec, SESSION_HEARTBEAT_SCHEMA)
    _req(rec, "session_id", (str,))
    if not rec["session_id"].strip():
        raise RecordError("session_id must be non-empty")
    _req(rec, "ts", (str,))
    _utc_ts(rec["ts"])
    state = rec.get("activity_state")
    if state is None:
        raise RecordError("activity_state is required (UNKNOWN is a valid value)")
    for k in _OPTIONAL_STR:
        if rec.get(k) is not None and (not isinstance(rec[k], str) or not rec[k].strip()):
            raise RecordError(f"field {k!r} must be a non-empty string or null")
    for k in _OPTIONAL_LISTS:
        v = rec.get(k)
        if v is not None and (not isinstance(v, list) or not all(isinstance(x, str) and x for x in v)):
            raise RecordError(f"field {k!r} must be a list of non-empty strings")
    _check_correlation({k: v for k, v in rec.items() if k not in ("session_id",)} | {"session_id": rec["session_id"]})
    if state not in ACTIVITY_STATES:
        raise RecordError(f"unknown activity_state {state!r}")
    return rec


def emit_heartbeat(store: EventStore, session_id: str, activity_state: str, *, now: datetime | None = None,
                   **fields: Any) -> tuple[int, bool]:
    """Validate and record one heartbeat. Idempotent per (session, second)."""
    ts = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    rec = {"schema": SESSION_HEARTBEAT_SCHEMA, "session_id": session_id, "ts": ts.isoformat().replace("+00:00", "Z"),
           "activity_state": activity_state, **{k: v for k, v in fields.items() if v is not None}}
    validate_session_heartbeat(rec)
    return store.publish(EVENT_TYPE, f"hb:{session_id}:{rec['ts']}", f"session:{session_id}", rec,
                         aggregate_type="session", producer=session_id)


def latest_heartbeats(store: EventStore) -> dict[str, dict]:
    """Newest valid heartbeat per session (by its own ``ts``). Invalid payloads are skipped, never repaired."""
    best: dict[str, dict] = {}
    for ev in store.events():
        if ev["event_type"] != EVENT_TYPE:
            continue
        try:
            rec = json.loads(ev["payload"])
            validate_session_heartbeat(rec)
        except (ValueError, TypeError):
            continue
        cur = best.get(rec["session_id"])
        if cur is None or rec["ts"] >= cur["ts"]:
            best[rec["session_id"]] = rec
    return best
