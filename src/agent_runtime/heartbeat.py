"""``python -m agent_runtime.heartbeat``: the session-side emitter for ``session_heartbeat/1.0`` (MC-R26, MC-05b).

One call = one heartbeat written to the EXISTING EventStore (``EVENT_STORE_DB_PATH`` or ``--db``); no second store, no
daemon. A session calls it at start, at each stage and at the end::

    python -m agent_runtime.heartbeat --session P2S-S1-A-RENDER --state running --task "render 3 cameras" --stage export
    python -m agent_runtime.heartbeat --session P2S-S1-A-RENDER --state running --progress 2/3 --unit cameras
    python -m agent_runtime.heartbeat --session P2S-S1-A-RENDER --state done

Honest by construction: only the fields given are written (absent = unknown); progress needs ``--unit`` (the contract has no
unitless percentage); ``started_at`` is the first RUNNING/WAITING heartbeat of the current run of the session and is carried
over, never invented later; an identical heartbeat inside ``--throttle-s`` is skipped (a state change never is).
Exit codes: 0 written or throttled, 2 bad arguments / no store configured, 3 the contract refused the record.
"""
from __future__ import annotations

import argparse
import math
import os
import sqlite3
import sys
from collections.abc import Sequence
from datetime import datetime, timezone

from agent_runtime.agents.events import RecordError
from agent_runtime.event_store import EventStore
from agent_runtime.session_heartbeat import emit_heartbeat, latest_heartbeats

STATES = {"running": "RUNNING", "waiting": "WAITING_DEPENDENCY", "resource": "WAITING_RESOURCE", "done": "IDLE",
          "failed": "FAILED"}
STALE_RUN_S = 6 * 3600     # a previous beat older than this is a dead run: a new one starts a new started_at


def _parse_progress(text: str | None) -> tuple[float | None, float | None]:
    if text is None:
        return None, None
    try:
        cur, tot = (float(x) for x in text.split("/", 1))
    except ValueError:
        raise ValueError("--progress must be n/N (numbers)") from None
    if not (math.isfinite(cur) and math.isfinite(tot)):
        raise ValueError("--progress must be finite numbers")
    return (int(cur) if cur == int(cur) else cur), (int(tot) if tot == int(tot) else tot)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m agent_runtime.heartbeat", description=__doc__.splitlines()[0])
    ap.add_argument("--session", required=True, help="session id, e.g. P2S-S1-A-RENDER")
    ap.add_argument("--state", required=True, choices=sorted(STATES))
    ap.add_argument("--task"), ap.add_argument("--stage"), ap.add_argument("--goal"), ap.add_argument("--name")
    ap.add_argument("--model"), ap.add_argument("--blocked-reason")
    ap.add_argument("--agents", help="comma-separated, e.g. Claude,Ollama")
    ap.add_argument("--progress", help="n/N (needs --unit)")
    ap.add_argument("--unit", help="unit of --progress, e.g. cameras")
    ap.add_argument("--db", help="EventStore path (default: $EVENT_STORE_DB_PATH)")
    ap.add_argument("--create-db", action="store_true", help="allow creating the EventStore file (default: refuse)")
    ap.add_argument("--stale-s", type=float, default=STALE_RUN_S, help="previous beat older than this starts a new run")
    ap.add_argument("--throttle-s", type=float, default=10.0, help="skip an identical heartbeat younger than this")
    return ap


def run(argv: Sequence[str] | None = None, *, now: datetime | None = None, out=sys.stdout) -> int:
    a = build_parser().parse_args(argv)
    db = (a.db or os.environ.get("EVENT_STORE_DB_PATH") or "").strip()
    if not db:
        print("no EventStore: set EVENT_STORE_DB_PATH or pass --db", file=sys.stderr)
        return 2
    try:
        cur, tot = _parse_progress(a.progress)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not a.create_db and not os.path.isfile(db):
        print(f"EventStore not found: {db} (pass --create-db to create it)", file=sys.stderr)
        return 2
    t = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    state = STATES[a.state]
    agents = [x.strip() for x in a.agents.split(",") if x.strip()] if a.agents else None
    fields = dict(current_task=a.task, current_stage=a.stage, goal=a.goal, name=a.name, model=a.model,
                  blocked_reason=a.blocked_reason, agents=agents, progress_current=cur, progress_total=tot,
                  progress_unit=a.unit)
    try:
        store = EventStore(db)
        prev = latest_heartbeats(store).get(a.session)
    except sqlite3.Error as exc:
        print(f"EventStore unusable: {exc}", file=sys.stderr)
        return 2
    age = None
    if prev is not None:
        age = (t - datetime.fromisoformat(prev["ts"].replace("Z", "+00:00"))).total_seconds()
    started = None
    if state not in ("IDLE", "FAILED"):
        if (prev and prev.get("activity_state") not in ("IDLE", "FAILED", "UNKNOWN") and prev.get("started_at")
                and age is not None and age <= a.stale_s):
            started = prev["started_at"]                                           # same run: keep the original start
        else:
            started = t.isoformat().replace("+00:00", "Z")
    if prev is not None:
        same = prev.get("activity_state") == state and all(prev.get(k) == v for k, v in fields.items())
        if same and 0 <= age < a.throttle_s:
            print(f"throttled: identical heartbeat {age:.0f}s ago", file=out)
            return 0
    try:
        eid, new = emit_heartbeat(store, a.session, state, now=t, started_at=started, **fields)
    except RecordError as exc:
        print(f"refused by the contract: {exc}", file=sys.stderr)
        return 3
    print(f"heartbeat {a.session} {state} {'written' if new else 'already recorded'} (event {eid})", file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
