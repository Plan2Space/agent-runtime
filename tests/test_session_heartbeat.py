"""MC-05b: a session heartbeat is a validated, idempotent, RECORDED EventStore fact; absent fields stay absent."""
import json
from datetime import datetime, timezone

import pytest

from agent_runtime.agents.events import RecordError
from agent_runtime.event_store import EventStore
from agent_runtime.session_heartbeat import (SESSION_HEARTBEAT_SCHEMA, emit_heartbeat, latest_heartbeats,
                                             validate_session_heartbeat)

T0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)


def _store(tmp_path):
    return EventStore(tmp_path / "events.db")


def _rec(**kw):
    base = {"schema": SESSION_HEARTBEAT_SCHEMA, "session_id": "P2S-S1-A-RENDER", "ts": "2026-12-06T12:00:00Z",
            "activity_state": "RUNNING"}
    base.update(kw)
    return base


def test_minimal_heartbeat_is_valid_and_unknown_fields_are_absent():
    rec = validate_session_heartbeat(_rec())
    assert "current_task" not in rec and "progress_current" not in rec


@pytest.mark.parametrize("bad", [
    _rec(activity_state="FLYING"), _rec(activity_state=None), _rec(ts="2026-12-06T12:00:00+03:00"),
    _rec(session_id="  "), _rec(progress_current=3), _rec(progress_current=9, progress_total=3, progress_unit="x"),
    _rec(agents="claude"), _rec(goal=""), _rec(schema="session_heartbeat/2.0"),
])
def test_invalid_heartbeats_are_rejected(bad):
    with pytest.raises(RecordError):
        validate_session_heartbeat(bad)


def test_emit_is_recorded_not_consumable_and_idempotent(tmp_path):
    st = _store(tmp_path)
    eid, created = emit_heartbeat(st, "S1", "RUNNING", now=T0, current_task="render cam 3", progress_current=3,
                                  progress_total=8, progress_unit="câmeras")
    again, created2 = emit_heartbeat(st, "S1", "RUNNING", now=T0, current_task="other")
    assert created and not created2 and again == eid
    ev = st.get(eid)
    assert ev["status"] == "RECORDED" and json.loads(ev["payload"])["current_task"] == "render cam 3"


def test_latest_heartbeat_per_session_and_garbage_is_skipped(tmp_path):
    st = _store(tmp_path)
    emit_heartbeat(st, "S1", "RUNNING", now=T0)
    emit_heartbeat(st, "S1", "WAITING_RESOURCE", now=T0.replace(second=30), blocked_reason="gpu.lock")
    emit_heartbeat(st, "S2", "IDLE", now=T0)
    st.publish("SESSION_HEARTBEAT", "hb:bad", "session:bad", {"schema": "nope"}, aggregate_type="session")
    got = latest_heartbeats(st)
    assert set(got) == {"S1", "S2"} and got["S1"]["activity_state"] == "WAITING_RESOURCE"
    assert got["S1"]["blocked_reason"] == "gpu.lock"
