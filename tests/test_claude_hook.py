import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from agent_runtime import claude_hook as hook
from agent_runtime.event_store import EventStore
from agent_runtime.session_heartbeat import latest_heartbeats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import claude_sessions

NOW = 1_800_000_000.0
SID = "0f3a9c1d-7b2e-4d11-9a55-aaaaaaaaaaaa"


def event(name, **more):
    return {"hook_event_name": name, "session_id": SID, "cwd": "C:/private/folder", "prompt": "SECRET PROMPT",
            "tool_input": {"command": "SECRET"}, "last_assistant_message": "SECRET ANSWER", **more}


def beats(db):
    return EventStore(db).events_by_type("SESSION_HEARTBEAT")


def test_only_id_state_and_model_are_written(tmp_path):
    db = tmp_path / "h.sqlite"
    assert hook.record(event("SessionStart", model="claude-sonnet-5-6"), db, now=NOW)
    assert hook.record(event("UserPromptSubmit"), db, now=NOW + 1)
    text = "".join(e["payload"] for e in beats(db))
    assert "SECRET" not in text and "private" not in text
    got = latest_heartbeats(EventStore(db))["cc-0f3a9c1d7b2e"]
    assert got["activity_state"] == "RUNNING"
    assert got["model"] == "claude-sonnet-5-6"          # kept for the events that do not say it
    assert set(got) == {"schema", "session_id", "ts", "activity_state", "model"}


@pytest.mark.parametrize("given,state", [
    (event("Notification", notification_type="permission_prompt"), "WAITING_DEPENDENCY"),
    (event("Notification", notification_type="idle_prompt"), "IDLE"),
    (event("Notification", notification_type="auth_success"), None),
    (event("StopFailure", error="rate_limit"), "RATE_LIMITED"),
    (event("StopFailure", error="server_error"), "FAILED"),
    (event("PreCompact"), None),
    (event("Interrupt"), "IDLE"),
    (event("PermissionRequest"), "WAITING_DEPENDENCY"),
])
def test_states(given, state):
    assert hook.state_of(given) == state


def test_repeats_are_skipped_changes_never_and_old_beats_are_pruned(tmp_path):
    db = tmp_path / "h.sqlite"
    assert hook.record(event("PostToolUse"), db, now=NOW)
    assert not hook.record(event("PostToolUse"), db, now=NOW + hook.REPEAT_S - 1)
    assert hook.record(event("Stop"), db, now=NOW + 2)
    assert hook.record(event("PostToolUse"), db, now=NOW + 3)
    assert hook.record(event("SessionStart", session_id="other"), db, now=NOW + hook.KEEP_S + 10)
    assert len(beats(db)) == 1


def test_subagents_neither_answer_a_question_nor_rename_the_model_and_an_end_removes_the_session(tmp_path):
    db = tmp_path / "h.sqlite"
    hook.record(event("SessionStart", model="main-model"), db, now=NOW)
    hook.record(event("PermissionRequest"), db, now=NOW + 1)
    assert not hook.record(event("PostToolUse", agent_id="a1", model="small-model"), db, now=NOW + 60)
    assert hook.record(event("PostToolUse"), db, now=NOW + 61)
    assert latest_heartbeats(EventStore(db))["cc-0f3a9c1d7b2e"]["model"] == "main-model"
    hook.record(event("SessionStart", session_id="other"), db, now=NOW + 62)
    assert hook.record(event("SessionEnd"), db, now=NOW + 63)
    assert list(latest_heartbeats(EventStore(db))) == ["cc-other"]


@pytest.mark.parametrize("payload", [b"", b"not json", b"[1]", b'{"hook_event_name":"Stop"}'])
def test_never_fails_and_never_prints(tmp_path, monkeypatch, capsys, payload):
    monkeypatch.setenv("P2S_HEARTBEAT_DB", str(tmp_path / "h.sqlite"))
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(payload)))
    assert hook.main() == 0
    assert capsys.readouterr() == ("", "")


def test_an_unusable_store_still_exits_zero(tmp_path, monkeypatch):
    bad = tmp_path / "h.sqlite"
    bad.write_text("not a database")
    monkeypatch.setenv("P2S_HEARTBEAT_DB", str(bad))
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(json.dumps(event("Stop")).encode())))
    assert hook.main() == 0


def test_install_keeps_what_the_person_had_and_remove_takes_only_ours(tmp_path):
    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir()
    mine = {"model": "x", "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "mine"}]}]}}
    settings.write_text(json.dumps(mine), encoding="utf-8")
    first = claude_sessions.install(tmp_path, sys.executable)
    claude_sessions.install(tmp_path, sys.executable)
    on = json.loads(settings.read_text(encoding="utf-8"))
    assert json.loads(first.read_text(encoding="utf-8")) == mine
    assert len(on["hooks"]["Stop"]) == 2 and len(on["hooks"]["PostToolUse"]) == 1
    waited = {name for name in claude_sessions.EVENTS
              if not any(h.get("async") for g in on["hooks"][name] for h in g["hooks"] if h["command"] != "mine")}
    assert waited == set(claude_sessions.WAITED)
    assert claude_sessions.remove(tmp_path)
    assert json.loads(settings.read_text(encoding="utf-8")) == mine
    assert claude_sessions.remove(tmp_path) is None


def test_invalid_settings_are_left_alone(tmp_path):
    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir()
    settings.write_text("{broken", encoding="utf-8")
    assert claude_sessions.main(["install", "--home", str(tmp_path)]) == 1
    assert settings.read_text(encoding="utf-8") == "{broken"


def test_the_installed_copy_runs_by_itself(tmp_path):
    claude_sessions.install(tmp_path, sys.executable)
    db = tmp_path / "h.sqlite"
    env = {"P2S_HEARTBEAT_DB": str(db), "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")}
    runner = claude_sessions.hook_home(tmp_path) / claude_sessions.ENTRY
    done = subprocess.run([getattr(sys, "_base_executable", sys.executable), str(runner)],
                          input=json.dumps(event("UserPromptSubmit")).encode(), capture_output=True, env=env, cwd=tmp_path, check=False)
    assert (done.returncode, done.stdout, done.stderr) == (0, b"", b"")
    assert len(beats(db)) == 1
