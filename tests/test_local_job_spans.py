"""MC-13: each local executor attempt is a MEASURED span on the real EventStore; recording never breaks the job.

agent-runtime #109, items 3 to 5: the span reads its resource from the job document, every status of the outcome
contract has its span outcome, and a call that raises instead of answering still leaves its span.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_runtime import local_job
from agent_runtime.event_store import EventStore
from agent_runtime.local_job import run_local_job
from agent_runtime.routing import Candidate
from agent_runtime.span import spans_for_trace, trace_summary

SHA = "a" * 40
LOCAL = Candidate("ollama:llama3.1:8b@46e0c10c", "local", "LOCAL_PROVEN", "proof")
RECIPE = Candidate("recipe:build_room", "deterministic", "DETERMINISTIC", "recipe automates task type")
OUTCOME_SCHEMA = Path(__file__).parent / "contract" / "p2s_local" / "p2s.local_outcome.v1.schema.json"
# status of the executor's outcome -> outcome of the span (CONTRACT.md, "Span de tentativa local")
STATUS_TO_SPAN = {"SUCCEEDED": "OK", "CANCELLED": "CANCELLED", "FAILED": "FAILED", "TIMEOUT": "FAILED",
                  "TOOL_ERROR": "FAILED", "REFUSED": "FAILED"}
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


# -- #109 item 5: the status mapping -----------------------------------------------------------------------------------
@pytest.mark.parametrize("status", sorted(STATUS_TO_SPAN))
def test_each_status_of_the_outcome_contract_has_its_span_outcome_and_stays_in_the_detail(tmp_path, status):
    store = EventStore(tmp_path / "e.sqlite")
    assert _go(tmp_path, store, trace_id="tr", runner=_runner(status)).status == status      # the job's result is untouched
    (span,) = spans_for_trace(store, "tr")
    assert span["outcome"] == STATUS_TO_SPAN[status]
    assert span["detail"] == f"build attempt 1 {status}"                                     # the original status is kept


def test_the_mapping_covers_exactly_the_statuses_of_the_outcome_contract():
    contract = json.loads(OUTCOME_SCHEMA.read_text(encoding="utf-8"))["properties"]["status"]["enum"]
    assert sorted(contract) == sorted(STATUS_TO_SPAN)          # a new status in the contract needs a decision here


def test_a_status_outside_the_contract_is_a_failed_span_never_ok(tmp_path):
    store = EventStore(tmp_path / "e.sqlite")
    _go(tmp_path, store, trace_id="tr", runner=_runner("SUCCEEDED_MAYBE"))
    (span,) = spans_for_trace(store, "tr")
    assert span["outcome"] == "FAILED" and span["detail"] == "build attempt 1 SUCCEEDED_MAYBE"


# -- #109 item 4: a call that raises instead of answering ----------------------------------------------------------------
class Boom(RuntimeError):
    pass


def _raising(exc):
    def run(argv, job_path, out_dir):
        raise exc
    return run


def test_a_runner_that_raises_leaves_a_failed_span_and_the_exception_goes_on(tmp_path):
    store = EventStore(tmp_path / "e.sqlite")
    with pytest.raises(Boom, match="token=abc"):                                             # the caller sees it unchanged
        _go(tmp_path, store, trace_id="tr", session_id="sess-1", runner=_raising(Boom("token=abc in C:/private/path")))
    (span,) = spans_for_trace(store, "tr")
    assert span["span_id"] == "local_job:t1-a1" and span["outcome"] == "FAILED" and span["session_id"] == "sess-1"
    assert span["detail"] == "build attempt 1 RAISED Boom"                                   # the class, never the message
    assert "token" not in json.dumps(span) and "private" not in json.dumps(span)
    assert span["resource"] == "ollama" and span["model"] == "llama3.1:8b" and span["executor_id"] == LOCAL.executor_id
    assert trace_summary([span])["processing_s"] == 7.0                                      # measured up to the raise


def test_an_executor_that_cannot_be_started_is_on_the_trail(tmp_path):
    """No fake runner: the real subprocess call with an interpreter that does not exist."""
    store = EventStore(tmp_path / "e.sqlite")
    with pytest.raises(OSError):
        run_local_job(LOCAL, None, task_id="t1", task_type="build", inputs={"fixture_ref": "r"}, sha40=SHA, attempt=1,
                      work_dir=tmp_path, python=str(tmp_path / "no-such-python.exe"), store=store, trace_id="tr")
    (span,) = spans_for_trace(store, "tr")
    assert span["outcome"] == "FAILED" and span["detail"].startswith("build attempt 1 RAISED ")
    assert datetime.fromisoformat(span["end"]) >= datetime.fromisoformat(span["start"])     # a real, non-negative duration


class Stop(BaseException):
    """Stands for any stop signal that is not an ``Exception``: the rule is the class hierarchy, not a list of names."""


@pytest.mark.parametrize("signal", [KeyboardInterrupt, Stop])
def test_an_interrupted_attempt_is_a_cancelled_span_and_the_interrupt_goes_on(tmp_path, signal):
    store = EventStore(tmp_path / "e.sqlite")
    with pytest.raises(signal):
        _go(tmp_path, store, trace_id="tr", runner=_raising(signal()))
    (span,) = spans_for_trace(store, "tr")
    assert span["outcome"] == "CANCELLED" and span["detail"] == f"build attempt 1 INTERRUPTED {signal.__name__}"
    assert trace_summary([span])["processing_s"] == 7.0                                      # measured up to the interruption


def test_a_recording_failure_never_hides_the_exception_of_the_runner(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(local_job, "_WARNED", False)
    store = EventStore(tmp_path / "e.sqlite")
    with caplog.at_level(logging.WARNING), pytest.raises(Boom):
        _go(tmp_path, store, trace_id="tr", session_id="  ", runner=_raising(Boom()))       # invalid session id: span refused
    assert spans_for_trace(store, "tr") == []
    assert sum("local_job span not recorded" in r.message for r in caplog.records) == 1


def test_without_a_store_a_raising_runner_just_raises(tmp_path):
    with pytest.raises(Boom):
        run_local_job(LOCAL, None, task_id="t1", task_type="build", inputs={"fixture_ref": "r"}, sha40=SHA, attempt=1,
                      work_dir=tmp_path, runner=_raising(Boom()))


def test_a_job_refused_before_the_executor_is_called_is_not_an_attempt(tmp_path):
    store, called = EventStore(tmp_path / "e.sqlite"), []
    cloud = Candidate("claude:sonnet", "cloud", "CLOUD", "strategy")
    with pytest.raises(ValueError, match="do not run through the local job boundary"):
        run_local_job(cloud, None, task_id="t1", task_type="build", inputs={"fixture_ref": "r"}, sha40=SHA, attempt=1,
                      work_dir=tmp_path, runner=lambda *a: called.append(a) or 0, store=store, trace_id="tr")
    assert called == [] and spans_for_trace(store, "tr") == []


# -- #109 item 3: the resource is the one the job names -------------------------------------------------------------------
def test_a_deterministic_attempt_names_cpu_and_no_model(tmp_path):
    store = EventStore(tmp_path / "e.sqlite")
    out = run_local_job(RECIPE, None, task_id="t1", task_type="build", inputs={"fixture_ref": "r"}, sha40=SHA, attempt=1,
                        work_dir=tmp_path, runner=_runner(), store=store, trace_id="tr", clock=lambda: T0, monotonic=Mono())
    assert out.status == "SUCCEEDED"
    (span,) = spans_for_trace(store, "tr")
    assert span["resource"] == "cpu" and "model" not in span and span["executor_id"] == RECIPE.executor_id


@pytest.mark.parametrize(("executor", "resource"), [
    ({"kind": "local", "model_id": "m", "adapter": "ollama", "tier": "t"}, "ollama"),
    ({"kind": "local", "model_id": "m", "adapter": "llama.cpp", "tier": "t"}, "llama.cpp"),  # local, but not Ollama
    ({"kind": "local", "model_id": "m", "tier": "t"}, None),                                 # the job does not say: unknown
    ({"kind": "local", "model_id": "m", "adapter": " ", "tier": "t"}, None),
    ({"kind": "local", "model_id": "m", "adapter": 7, "tier": "t"}, None),
    ({"kind": "deterministic", "tier": "t"}, "cpu"),
    ({"kind": "deterministic", "adapter": "ollama", "tier": "t"}, "cpu"),                    # a recipe runs no model
    ({"kind": "something-else"}, None),
    ({}, None),
])
def test_the_resource_is_read_from_the_executor_the_job_names(executor, resource):
    assert local_job._attempt_resource({"executor": executor}) == resource


def _with_adapter(monkeypatch, adapter):
    """The job as the executor would receive it from a local adapter other than Ollama (none exists in v1 yet)."""
    real = local_job.build_job

    def build(*a, **kw):
        job = real(*a, **kw)
        if adapter is None:
            del job["executor"]["adapter"]
        else:
            job["executor"]["adapter"] = adapter
        return job
    monkeypatch.setattr(local_job, "build_job", build)


def test_a_local_attempt_outside_ollama_is_not_recorded_as_ollama(tmp_path, monkeypatch):
    _with_adapter(monkeypatch, "llama.cpp")
    store = EventStore(tmp_path / "e.sqlite")
    assert _go(tmp_path, store, trace_id="tr").status == "SUCCEEDED"
    (span,) = spans_for_trace(store, "tr")
    assert span["resource"] == "llama.cpp" and span["model"] == "llama3.1:8b"


def test_a_local_attempt_whose_job_names_no_adapter_claims_no_resource(tmp_path, monkeypatch):
    _with_adapter(monkeypatch, None)
    store = EventStore(tmp_path / "e.sqlite")
    assert _go(tmp_path, store, trace_id="tr").status == "SUCCEEDED"
    (span,) = spans_for_trace(store, "tr")
    assert "resource" not in span and span["outcome"] == "OK"                                # absent = unknown, never a guess
