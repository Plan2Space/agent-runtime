"""Claude Code hook -> ``session_heartbeat/1.0``: "this session is working / waiting / stopped", on this machine only.

Contract with Claude Code, which matters more than the signal itself: exit 0 always (2 would block the session), print
nothing (stdout of some events enters the model's context), and give up quickly on a busy store.

Only these leave the hook event: a shortened session id, the state, and the model name. Never the prompt, the answer,
a tool's input or output, the folder, the transcript path or an error message.

The store is a file of its own, not the job queue's, so beats never contend with it. It is the same EventStore schema.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_runtime.event_store import EventStore
from agent_runtime.session_heartbeat import EVENT_TYPE, emit_heartbeat

KEEP_S = 48 * 3600          # older beats are deleted when a session starts
REPEAT_S = 30               # an unchanged state is not written again before this
BUSY_MS = 1000
MAX_INPUT = 4_000_000
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\[\]-]{0,79}\Z")
_STATE = {"SessionStart": "IDLE", "UserPromptSubmit": "RUNNING", "PostToolUse": "RUNNING", "Stop": "IDLE",
          "Interrupt": "IDLE", "PermissionRequest": "WAITING_DEPENDENCY", "StopFailure": "FAILED"}
_WAITS = ("permission_prompt", "agent_needs_input", "elicitation_dialog")


def default_db() -> Path:
    return Path(os.environ.get("P2S_HEARTBEAT_DB") or Path.home() / ".p2s" / "session-hook" / "heartbeats.sqlite")


def state_of(event: dict[str, Any]) -> str | None:
    name = event.get("hook_event_name")
    if name == "Notification":
        kind = event.get("notification_type")
        return "WAITING_DEPENDENCY" if kind in _WAITS else "IDLE" if kind == "idle_prompt" else None
    if name == "StopFailure" and event.get("error") == "rate_limit":
        return "RATE_LIMITED"
    return _STATE.get(name)


def _last(store: EventStore, session: str) -> tuple[str | None, float, str | None]:
    with store._conn() as db:
        row = db.execute("SELECT payload, created_at FROM events WHERE job_id=? AND event_type=? ORDER BY id DESC LIMIT 1",
                         (f"session:{session}", EVENT_TYPE)).fetchone()
    if row is None:
        return None, 0.0, None
    beat = json.loads(row["payload"])
    return beat.get("activity_state"), row["created_at"], beat.get("model")


def _delete(store: EventStore, where: str, args: tuple) -> None:
    with store._tx() as db:
        db.execute(f"DELETE FROM transitions WHERE event_id IN (SELECT id FROM events WHERE {where})", args)
        db.execute(f"DELETE FROM events WHERE {where}", args)


def prune(store: EventStore, now: float) -> None:
    _delete(store, "event_type=? AND created_at<?", (EVENT_TYPE, now - KEEP_S))


def record(event: dict[str, Any], db_path: Path, *, now: float | None = None) -> bool:
    """Apply one hook event to the store. True when something changed."""
    name = event.get("hook_event_name")
    state = state_of(event)
    raw = re.sub(r"[^A-Za-z0-9]", "", str(event.get("session_id") or ""))
    if (state is None and name != "SessionEnd") or not raw:
        return False
    now = time.time() if now is None else now
    session = f"cc-{raw[:12]}"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = EventStore(db_path, busy_timeout_ms=BUSY_MS, clock=lambda: now)
    if name == "SessionEnd":            # a closed session is not an idle one: it leaves the store
        _delete(store, "event_type=? AND job_id=?", (EVENT_TYPE, f"session:{session}"))
        return True
    if name == "SessionStart":
        prune(store, now)
    last, at, known = _last(store, session)
    subagent = bool(event.get("agent_id"))
    # A subagent working on does not answer the question the person was asked.
    if subagent and name == "PostToolUse" and last == "WAITING_DEPENDENCY":
        return False
    if last == state and now - at < REPEAT_S:
        return False
    model = None if subagent else event.get("model")          # a subagent's model is not the session's
    if not (isinstance(model, str) and _MODEL.match(model)):
        model = known
    emit_heartbeat(store, session, state, now=datetime.fromtimestamp(now, UTC), model=model)
    return True


def main() -> int:
    try:
        event = json.loads(sys.stdin.buffer.read(MAX_INPUT).decode("utf-8", "replace"))
        if isinstance(event, dict):
            record(event, default_db())
    except BaseException:  # noqa: BLE001, S110 - a signal that fails must never touch the session
        pass
    return 0
