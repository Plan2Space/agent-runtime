"""The session-side emitter: real EventStore writes, honest fields, carried started_at, throttle, contract refusals."""
import io
from datetime import datetime, timedelta, timezone

from agent_runtime import heartbeat as H
from agent_runtime.event_store import EventStore
from agent_runtime.session_heartbeat import latest_heartbeats

T0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)


def _run(tmp_path, args, at=T0):
    out = io.StringIO()
    code = H.run(["--db", str(tmp_path / "e.db"), "--create-db", *args], now=at, out=out)
    return code, out.getvalue()


def _hb(tmp_path, sid="S1"):
    return latest_heartbeats(EventStore(tmp_path / "e.db")).get(sid)


def test_start_writes_a_running_heartbeat_with_only_the_given_fields(tmp_path):
    code, _ = _run(tmp_path, ["--session", "S1", "--state", "running", "--task", "render"])
    rec = _hb(tmp_path)
    assert code == 0 and rec["activity_state"] == "RUNNING" and rec["current_task"] == "render"
    assert rec["started_at"] == "2026-12-06T12:00:00Z" and "progress_current" not in rec and "goal" not in rec


def test_started_at_is_carried_over_within_a_run_and_reset_after_done(tmp_path):
    _run(tmp_path, ["--session", "S1", "--state", "running"], T0)
    _run(tmp_path, ["--session", "S1", "--state", "running", "--stage", "export"], T0 + timedelta(minutes=5))
    assert _hb(tmp_path)["started_at"] == "2026-12-06T12:00:00Z"
    _run(tmp_path, ["--session", "S1", "--state", "done"], T0 + timedelta(minutes=6))
    assert _hb(tmp_path)["activity_state"] == "IDLE" and "started_at" not in _hb(tmp_path)
    _run(tmp_path, ["--session", "S1", "--state", "running"], T0 + timedelta(minutes=9))
    assert _hb(tmp_path)["started_at"] == "2026-12-06T12:09:00Z"


def test_identical_heartbeat_is_throttled_but_a_state_change_is_not(tmp_path):
    _run(tmp_path, ["--session", "S1", "--state", "running", "--task", "a"], T0)
    code, msg = _run(tmp_path, ["--session", "S1", "--state", "running", "--task", "a"], T0 + timedelta(seconds=3))
    assert code == 0 and "throttled" in msg
    code, msg = _run(tmp_path, ["--session", "S1", "--state", "waiting", "--task", "a", "--blocked-reason", "lock"],
                     T0 + timedelta(seconds=4))
    assert "written" in msg and _hb(tmp_path)["activity_state"] == "WAITING_DEPENDENCY"
    code, msg = _run(tmp_path, ["--session", "S1", "--state", "waiting", "--task", "a", "--blocked-reason", "lock"],
                     T0 + timedelta(seconds=60))
    assert "written" in msg                                                          # older than the throttle window


def test_progress_needs_a_unit_and_cannot_exceed_total(tmp_path):
    code, _ = _run(tmp_path, ["--session", "S1", "--state", "running", "--progress", "2/3"])
    assert code == 3 and _hb(tmp_path) is None                                       # contract: no unitless progress
    code, _ = _run(tmp_path, ["--session", "S1", "--state", "running", "--progress", "4/3", "--unit", "cameras"])
    assert code == 3
    code, _ = _run(tmp_path, ["--session", "S1", "--state", "running", "--progress", "2/3", "--unit", "cameras"])
    rec = _hb(tmp_path)
    assert code == 0 and (rec["progress_current"], rec["progress_total"], rec["progress_unit"]) == (2, 3, "cameras")


def test_no_store_configured_is_an_error_not_a_silent_file(tmp_path, monkeypatch):
    monkeypatch.delenv("EVENT_STORE_DB_PATH", raising=False)
    assert H.run(["--session", "S1", "--state", "running"], now=T0, out=io.StringIO()) == 2
    assert not list(tmp_path.iterdir())


def test_db_defaults_to_the_environment_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("EVENT_STORE_DB_PATH", str(tmp_path / "e.db"))
    assert H.run(["--create-db", "--session", "S9", "--state", "failed"], now=T0, out=io.StringIO()) == 0
    assert _hb(tmp_path, "S9")["activity_state"] == "FAILED"


def test_dropping_a_field_is_not_throttled_as_identical(tmp_path):
    _run(tmp_path, ["--session", "S1", "--state", "running", "--model", "X", "--agents", "Claude"], T0)
    code, msg = _run(tmp_path, ["--session", "S1", "--state", "running"], T0 + timedelta(seconds=2))
    assert code == 0 and "throttled" not in msg and "model" not in _hb(tmp_path)


def test_changed_model_is_written_inside_the_throttle_window(tmp_path):
    _run(tmp_path, ["--session", "S1", "--state", "running", "--model", "X"], T0)
    _, msg = _run(tmp_path, ["--session", "S1", "--state", "running", "--model", "Y"], T0 + timedelta(seconds=2))
    assert "throttled" not in msg and _hb(tmp_path)["model"] == "Y"


def test_stale_previous_run_does_not_donate_its_started_at(tmp_path):
    _run(tmp_path, ["--session", "S1", "--state", "running"], T0)
    later = T0 + timedelta(days=3)
    _run(tmp_path, ["--session", "S1", "--state", "running"], later)
    assert _hb(tmp_path)["started_at"] == "2026-12-09T12:00:00Z"


def test_bad_progress_exits_2(tmp_path):
    for bad in ("x", "inf/3", "nan/3", "1"):
        code, _ = _run(tmp_path, ["--session", "S1", "--state", "running", "--progress", bad, "--unit", "u"])
        assert code == 2, bad


def test_missing_store_is_refused_without_create_db(tmp_path):
    code = H.run(["--db", str(tmp_path / "nope.db"), "--session", "S1", "--state", "running"], now=T0, out=io.StringIO())
    assert code == 2 and not (tmp_path / "nope.db").exists()
    code = H.run(["--db", str(tmp_path / "no" / "dir" / "x.db"), "--create-db", "--session", "S1", "--state", "running"],
                 now=T0, out=io.StringIO())
    assert code == 2
