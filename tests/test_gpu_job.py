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

pytestmark = pytest.mark.usefixtures("declared_peaks_count")   # peak_proven=True stands in for a recorded proof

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
    runner = kw.pop("runner", None) or _runner(calls)
    return run_local_job_gated(arb, cand, None, owner="sess-1", vram_mib=4000.0, peak_proven=True, task_id="t1",
                               task_type="build", inputs={"fixture_ref": "r"}, sha40=SHA, attempt=attempt, work_dir=tmp_path,
                               runner=runner, store=store, trace_id="tr", session_id="sess-1", workflow_id="wf-9",
                               run_id="run-3", clock=lambda: T0, monotonic=Mono(), **kw)


def test_a_local_attempt_is_leased_released_and_recorded_with_correlation(tmp_path, arb):
    store, calls = EventStore(tmp_path / "e.sqlite"), []
    assert _go(tmp_path, arb, store, calls).status == "SUCCEEDED"
    assert arb.status()["lease"] is None                                      # released
    by_name = {s["name"]: s for s in spans_for_trace(store, "tr")}
    lease, job = by_name["gpu_lease"], by_name["local_job"]
    assert lease["span_id"].startswith(f"gpu_lease:{FAKE_UUID}:") and lease["resource"] == "gpu" and lease["outcome"] == "OK"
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


def test_a_job_that_raises_still_leaves_the_lease_span_and_frees_the_gpu(tmp_path, arb):
    store = EventStore(tmp_path / "e.sqlite")

    def boom(*a):
        raise RuntimeError("executor crashed")

    with pytest.raises(RuntimeError):
        _go(tmp_path, arb, store, [], runner=boom)
    assert arb.status()["lease"] is None
    by_name = {s["name"]: s for s in spans_for_trace(store, "tr")}
    assert by_name["gpu_lease"]["outcome"] == "FAILED" and by_name["local_job"]["outcome"] == "FAILED"
    assert by_name["local_job"]["parent_span_id"] == by_name["gpu_lease"]["span_id"]          # the parent exists


def test_an_interruption_marks_the_lease_cancelled_and_frees_the_gpu(tmp_path, arb):
    store = EventStore(tmp_path / "e.sqlite")

    def stop(*a):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _go(tmp_path, arb, store, [], runner=stop)
    assert arb.status()["lease"] is None
    assert {s["name"]: s["outcome"] for s in spans_for_trace(store, "tr")} == {"gpu_lease": "CANCELLED", "local_job": "CANCELLED"}


def test_a_lease_lost_during_the_job_is_recorded_as_failed(tmp_path, arb, monkeypatch):
    import time
    from contextlib import contextmanager
    store, box, calls = EventStore(tmp_path / "e.sqlite"), {}, []
    real = gpu_job.gpu_slot

    @contextmanager
    def spy(*a, **k):
        with real(*a, **k) as h:
            box["slot"] = h
            yield h

    monkeypatch.setattr(gpu_job, "gpu_slot", spy)
    ok_runner = _runner(calls)

    def lose_the_lease(argv, job_path, out_dir):
        arb.release(box["slot"].lease)                  # the arbiter no longer knows this lease
        time.sleep(0.5)                                 # the slot's heartbeat notices
        return ok_runner(argv, job_path, out_dir)

    assert _go(tmp_path, arb, store, calls, runner=lose_the_lease, heartbeat_s=0.05).status == "SUCCEEDED"
    assert box["slot"].lost
    assert {s["name"]: s["outcome"] for s in spans_for_trace(store, "tr")}["gpu_lease"] == "FAILED"


def test_a_short_lease_arbiter_works_with_the_default_heartbeat(tmp_path):
    short = GpuArbiter(tmp_path / "s.sqlite", Source(), lease_s=6.0, monitor_required=False, hold_settle_s=0.0)
    assert _go(tmp_path, short, EventStore(tmp_path / "e.sqlite"), []).status == "SUCCEEDED"


@pytest.mark.parametrize("raises", [False, True])
def test_no_span_is_written_while_the_gpu_is_still_held(tmp_path, arb, monkeypatch, raises):
    from agent_runtime import local_job

    order: list[str] = []
    real_release = arb.release

    def release(*a, **kw):
        order.append("released")
        return real_release(*a, **kw)

    monkeypatch.setattr(arb, "release", release)
    for module in (local_job, gpu_job):
        real = module.emit_span

        def spy(store, trace_id, span_id, name, *a, _real=real, **kw):
            order.append(name)
            return _real(store, trace_id, span_id, name, *a, **kw)

        monkeypatch.setattr(module, "emit_span", spy)

    def boom(argv, job_path, out_dir):
        raise OSError("executor gone")

    store = EventStore(tmp_path / "e.sqlite")
    if raises:
        with pytest.raises(OSError):
            _go(tmp_path, arb, store, [], runner=boom)
    else:
        _go(tmp_path, arb, store, [])
    assert order == ["released", "local_job", "gpu_lease"], order
