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
    again, created2 = emit_heartbeat(st, "S1", "RUNNING", now=T0, current_task="render cam 3", progress_current=3,
                                     progress_total=8, progress_unit="câmeras")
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


def test_latest_compares_instants_not_strings(tmp_path):
    st = _store(tmp_path)
    st.publish("SESSION_HEARTBEAT", "a", "session:S", _rec(session_id="S", ts="2026-12-06T12:00:00Z", activity_state="IDLE"),
               aggregate_type="session")
    st.publish("SESSION_HEARTBEAT", "b", "session:S", _rec(session_id="S", ts="2026-12-06T12:00:00.500+00:00",
                                                         activity_state="RUNNING"), aggregate_type="session")
    assert latest_heartbeats(st)["S"]["activity_state"] == "RUNNING"


def test_different_content_in_the_same_second_is_not_swallowed(tmp_path):
    st = _store(tmp_path)
    emit_heartbeat(st, "S", "RUNNING", now=T0)
    _, created = emit_heartbeat(st, "S", "FAILED", now=T0)
    assert created and latest_heartbeats(st)["S"]["activity_state"] == "FAILED"


@pytest.mark.parametrize("bad", [_rec(activity_state=["RUNNING"]), _rec(goal="x" * 2000), _rec(links=["l"] * 65),
                                 _rec(resource_claims=[""])])
def test_hostile_shapes_raise_record_error_not_type_error(bad):
    with pytest.raises(RecordError):
        validate_session_heartbeat(bad)


@pytest.mark.parametrize("bad", [_rec(progress_current=10**400, progress_total=10**400, progress_unit="x"),
                                 _rec(progress_unit="u" * 2000, progress_current=1), _rec(extra="x" * 9000), [1, 2]])
def test_overflow_oversize_and_non_object_are_record_errors(bad):
    with pytest.raises(RecordError):
        validate_session_heartbeat(bad)


def test_garbage_payloads_never_break_the_latest_read(tmp_path):
    st = _store(tmp_path)
    emit_heartbeat(st, "S", "IDLE", now=T0)
    st.publish("SESSION_HEARTBEAT", "g1", "session:g", [1, 2], aggregate_type="session")
    st.publish("SESSION_HEARTBEAT", "g2", "session:g", _rec(progress_current=10**400, progress_total=10**400,
                                                           progress_unit="x"), aggregate_type="session")
    assert set(latest_heartbeats(st)) == {"S"}


def test_deeply_nested_payload_cannot_crash_validate_or_the_latest_read(tmp_path):
    deep = "[" * 5000 + "]" * 5000
    with pytest.raises(RecordError):
        validate_session_heartbeat(_rec(extra=_nest(5000)))
    st = _store(tmp_path)
    emit_heartbeat(st, "S", "IDLE", now=T0)
    with st._tx() as db:                                                   # writer cru no SQLite: payload aninhado
        db.execute("INSERT INTO events(event_id,event_type,aggregate_type,idempotency_key,job_id,correlation_id,"
                   "parent_event_id,producer,payload,status,max_attempts,created_at,updated_at,available_at)"
                   " VALUES('x','SESSION_HEARTBEAT','session','deep','session:d','',NULL,'p',?,'RECORDED',3,0,0,0)", (deep,))
    assert set(latest_heartbeats(st)) == {"S"}


def _nest(n):
    x = []
    for _ in range(n):
        x = [x]
    return x
