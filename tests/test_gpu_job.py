"""MC-14: a local attempt runs under a GPU lease; the lease and the job are correlated, unique, measured spans on a real EventStore."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agent_runtime import gpu_job
from agent_runtime.event_store import EventStore
from agent_runtime.gpu.arbiter import GpuArbiter, Profile
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.slot import GpuRefused
from agent_runtime.gpu_job import lease_span_id, run_local_job_gated
from agent_runtime.routing import Candidate
from agent_runtime.span import spans_for_trace, trace_summary

SHA = "a" * 40
LOCAL = Candidate("ollama:llama3.1:8b@46e0c10c", "local", "LOCAL_PROVEN", "proof")
DET = Candidate("sketchup-det", "deterministic", "DETERMINISTIC", "proof")
T0 = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)


class Source:
    def read(self, now_ns):
        return make_sample(now_ns, 55.0, uuid=FAKE_UUID, used_mib=4000.0)


class Mono:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        t, self.t = self.t, self.t + 5.0
        return t


def _runner(calls):
    def run(argv, job_path, out_dir):
        calls.append(argv)
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        d = Path(out_dir) / job["job_id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "outcome.json").write_text(json.dumps({
            "schema": "p2s.local_outcome.v1", "job_id": job["job_id"], "task_type": "build", "status": "SUCCEEDED", "error": None,
            "failure_class": None, "tokens_measured": 1, "tokens_estimated": None, "cloud": {"tokens": 0, "providers_called": []}}),
            encoding="utf-8")
        return 0
    return run


@pytest.fixture
def arb(tmp_path):
    return GpuArbiter(tmp_path / "g.sqlite", Source(), lease_s=30.0, monitor_required=False, hold_settle_s=0.0)


def _go(tmp_path, arb, store, calls, cand=LOCAL, attempt=1, **kw):
    return run_local_job_gated(arb, cand, None, owner="sess-1", vram_mib=4000.0, peak_proven=True, task_id="t1",
                               task_type="build", inputs={"fixture_ref": "r"}, sha40=SHA, attempt=attempt, work_dir=tmp_path,
                               runner=_runner(calls), store=store, trace_id="tr", session_id="sess-1", workflow_id="wf-9",
                               run_id="run-3", clock=lambda: T0, monotonic=Mono(), **kw)


def test_a_local_attempt_is_leased_released_and_recorded_with_correlation(tmp_path, arb):
    store, calls = EventStore(tmp_path / "e.sqlite"), []
    assert _go(tmp_path, arb, store, calls).status == "SUCCEEDED"
    assert arb.status()["lease"] is None                                      # released
    by_name = {s["name"]: s for s in spans_for_trace(store, "tr")}
    lease, job = by_name["gpu_lease"], by_name["local_job"]
    assert lease["span_id"].startswith(f"gpu_lease:{FAKE_UUID}:") and lease["resource"] == "gpu"
    assert job["parent_span_id"] == lease["span_id"]
    for s in (lease, job):                                                    # every record keeps workflow, run and session
        assert (s["workflow_id"], s["run_id"], s["session_id"]) == ("wf-9", "run-3", "sess-1")
    assert trace_summary([lease])["processing_s"] == 15.0 and trace_summary([job])["processing_s"] == 5.0   # measured; the lease encloses the job


def test_each_grant_has_its_own_lease_span_id(tmp_path, arb):
    store, calls = EventStore(tmp_path / "e.sqlite"), []
    _go(tmp_path, arb, store, calls, attempt=1)
    _go(tmp_path, arb, store, calls, attempt=2)
    ids = [s["span_id"] for s in spans_for_trace(store, "tr") if s["name"] == "gpu_lease"]
    assert len(ids) == len(set(ids)) == 2
    assert lease_span_id.__name__ == "lease_span_id"


def test_a_refusal_keeps_the_job_waiting_and_records_nothing(tmp_path, arb):
    store, calls = EventStore(tmp_path / "e.sqlite"), []
    arb.set_profile(Profile.GAMING)
    with pytest.raises(GpuRefused):
        _go(tmp_path, arb, store, calls)
    assert calls == [] and spans_for_trace(store, "tr") == []


def test_a_deterministic_attempt_never_touches_the_gpu(tmp_path, arb):
    store, calls = EventStore(tmp_path / "e.sqlite"), []
    arb.set_profile(Profile.GAMING)                                           # would refuse any GPU request
    assert _go(tmp_path, arb, store, calls, cand=DET).status == "SUCCEEDED"
    assert [s["name"] for s in spans_for_trace(store, "tr")] == ["local_job"]


def test_a_recording_failure_never_breaks_the_job_or_the_release(tmp_path, arb, caplog, monkeypatch):
    monkeypatch.setattr(gpu_job, "_WARNED", False)
    store, calls = EventStore(tmp_path / "e.sqlite"), []
    with caplog.at_level(logging.WARNING):
        out = run_local_job_gated(arb, LOCAL, None, owner="s", vram_mib=4000.0, peak_proven=True, task_id="t1", task_type="build",
                                  inputs={"fixture_ref": "r"}, sha40=SHA, attempt=1, work_dir=tmp_path, runner=_runner(calls),
                                  store=store, trace_id="tr", session_id="  ")
    assert out.status == "SUCCEEDED" and arb.status()["lease"] is None
    assert sum("gpu lease span not recorded" in r.message for r in caplog.records) == 1
