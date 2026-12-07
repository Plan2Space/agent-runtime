"""MC-13: each local executor attempt is a MEASURED span on the real EventStore; recording never breaks the job."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_runtime import local_job
from agent_runtime.event_store import EventStore
from agent_runtime.local_job import run_local_job
from agent_runtime.routing import Candidate
from agent_runtime.span import spans_for_trace, trace_summary

SHA = "a" * 40
LOCAL = Candidate("ollama:llama3.1:8b@46e0c10c", "local", "LOCAL_PROVEN", "proof")
T0 = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)


class Mono:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        t, self.t = self.t, self.t + 7.0
        return t


def _runner(status="SUCCEEDED"):
    def run(argv, job_path, out_dir):
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        d = Path(out_dir) / job["job_id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "outcome.json").write_text(json.dumps({
            "schema": "p2s.local_outcome.v1", "job_id": job["job_id"], "task_type": "build", "status": status, "error": None,
            "failure_class": None, "tokens_measured": 10, "tokens_estimated": None, "cloud": {"tokens": 0, "providers_called": []}}),
            encoding="utf-8")
        return 0
    return run


def _go(tmp_path, store, **kw):
    return run_local_job(LOCAL, None, task_id="t1", task_type="build", inputs={"fixture_ref": "r"}, sha40=SHA, attempt=1,
                         work_dir=tmp_path, runner=kw.pop("runner", _runner()), store=store, clock=lambda: T0, monotonic=Mono(), **kw)


def test_a_successful_attempt_is_recorded_with_its_measured_duration(tmp_path):
    store = EventStore(tmp_path / "e.sqlite")
    out = _go(tmp_path, store, trace_id="tr", session_id="sess-1")
    assert out.status == "SUCCEEDED"
    (span,) = spans_for_trace(store, "tr")
    assert span["span_id"] == "local_job:t1-a1" and span["outcome"] == "OK" and span["session_id"] == "sess-1"
    assert span["model"] == "llama3.1:8b" and span["resource"] == "ollama" and span["executor_id"] == LOCAL.executor_id
    assert trace_summary([span])["processing_s"] == 7.0


def test_a_failed_attempt_is_recorded_as_failed(tmp_path):
    store = EventStore(tmp_path / "e.sqlite")
    assert _go(tmp_path, store, trace_id="tr", runner=lambda *a: 3).status == "FAILED"
    assert spans_for_trace(store, "tr")[0]["outcome"] == "FAILED"


def test_each_attempt_has_its_own_span_id(tmp_path):
    store = EventStore(tmp_path / "e.sqlite")
    for n in (1, 2):
        run_local_job(LOCAL, None, task_id="t1", task_type="build", inputs={"fixture_ref": "r"}, sha40=SHA, attempt=n,
                      work_dir=tmp_path, runner=_runner(), store=store, trace_id="tr", clock=lambda: T0, monotonic=Mono())
    assert [s["span_id"] for s in spans_for_trace(store, "tr")] == ["local_job:t1-a1", "local_job:t1-a2"]


def test_without_a_store_nothing_is_recorded_and_the_result_is_unchanged(tmp_path):
    out = run_local_job(LOCAL, None, task_id="t1", task_type="build", inputs={"fixture_ref": "r"}, sha40=SHA, attempt=1,
                        work_dir=tmp_path, runner=_runner())
    assert out.status == "SUCCEEDED" and out.tokens_measured == 10


def test_a_recording_failure_never_breaks_the_job_and_warns_once(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(local_job, "_WARNED", False)
    store = EventStore(tmp_path / "e.sqlite")
    with caplog.at_level(logging.WARNING):
        a = _go(tmp_path, store, trace_id="tr", session_id="  ")          # invalid session id: the span is refused
        b = _go(tmp_path, store, trace_id="tr", session_id="  ")
    assert a.status == b.status == "SUCCEEDED"
    assert sum("local_job span not recorded" in r.message for r in caplog.records) == 1
    assert spans_for_trace(store, "tr") == []
