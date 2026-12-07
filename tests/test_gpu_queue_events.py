"""GPU queue observation: read-only peek(), measured queue wait as a real span/1.0 in a real EventStore, failures never break the job."""
import hashlib
import logging
from datetime import datetime, timezone

import pytest

from agent_runtime.event_store import EventStore
from agent_runtime.gpu.arbiter import GpuArbiter, Profile
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.queue_spans import QueueSpanSink, chained
from agent_runtime.gpu.telemetry import NS_PER_S
from agent_runtime.span import spans_for_trace, trace_summary


class Clock:
    def __init__(self):
        self.ns = 1_000 * NS_PER_S

    def __call__(self):
        return self.ns

    def advance(self, seconds):
        self.ns += int(seconds * NS_PER_S)


class Source:
    def __init__(self):
        self.reads = 0

    def read(self, now_ns):
        self.reads += 1
        return make_sample(now_ns, 55.0, uuid=FAKE_UUID, used_mib=4000.0)


def _world(tmp_path, on_event=None):
    clock, src = Clock(), Source()
    arb = GpuArbiter(tmp_path / "gpu.sqlite", src, clock_ns=clock, lease_s=30, alive=lambda pid: True, on_event=on_event,
                     monitor_required=False, hold_settle_s=0.0)
    return arb, src, clock


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_peek_shows_lease_and_waiters_without_writing_or_reading_the_gpu(tmp_path):
    arb, src, clock = _world(tmp_path)
    assert arb.request("holder", "llama", 8000.0, 111, peak_proven=True).granted
    arb.set_profile(Profile.GAMING)
    assert not arb.request("waiter", "render", 4000.0, 222, peak_proven=True).granted
    clock.advance(12)
    reads, before = src.reads, _digest(tmp_path / "gpu.sqlite")
    snap = arb.peek()
    assert snap["available"] and snap["lease"]["owner"] == "holder" and snap["lease"]["held_s"] == pytest.approx(12.0)
    assert [(w["owner"], w["workload"]) for w in snap["waiters"]] == [("waiter", "render")]
    assert snap["waiters"][0]["queued_s"] == pytest.approx(12.0)
    assert src.reads == reads and _digest(tmp_path / "gpu.sqlite") == before          # no telemetry read, no write


def test_peek_of_a_missing_arbiter_file_is_unavailable_not_an_empty_queue(tmp_path):
    arb, _, _ = _world(tmp_path)
    (tmp_path / "gpu.sqlite").unlink()
    snap = arb.peek()
    assert snap["available"] is False and snap["reason"]


def test_a_wait_that_ends_in_a_grant_becomes_a_measured_queue_wait_span(tmp_path):
    store = EventStore(tmp_path / "events.sqlite")
    end = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
    arb, _, clock = _world(tmp_path, QueueSpanSink(store, now=lambda: end))
    arb.set_profile(Profile.GAMING)
    assert not arb.request("S1", "render", 4000.0, 222, peak_proven=True).granted
    clock.advance(12)
    arb.set_profile(Profile.ECO)
    assert arb.request("S1", "render", 4000.0, 222, peak_proven=True).granted
    spans = spans_for_trace(store, "gpu:S1")
    assert len(spans) == 1 and spans[0]["category"] == "queue_wait" and spans[0]["resource"] == "gpu"
    assert spans[0]["session_id"] == "S1" and spans[0]["outcome"] == "OK"
    assert trace_summary(spans)["queue_wait_s"] == pytest.approx(12.0)


def test_a_grant_without_any_wait_writes_no_span(tmp_path):
    store = EventStore(tmp_path / "events.sqlite")
    arb, _, _ = _world(tmp_path, QueueSpanSink(store))
    assert arb.request("S1", "render", 4000.0, 222, peak_proven=True).granted
    assert spans_for_trace(store, "gpu:S1") == []


def test_a_failing_store_never_breaks_admission_and_warns_once(tmp_path, caplog):
    class Broken(EventStore):
        def publish(self, *a, **k):
            raise RuntimeError("disk gone")

    arb, _, clock = _world(tmp_path, QueueSpanSink(Broken(tmp_path / "events.sqlite")))
    arb.set_profile(Profile.GAMING)
    for owner in ("a", "b"):
        arb.request(owner, "w", 4000.0, 222, peak_proven=True)
    clock.advance(5)
    arb.set_profile(Profile.ECO)
    with caplog.at_level(logging.WARNING):
        a = arb.request("a", "w", 4000.0, 222, peak_proven=True)
        arb.release(a.lease)
        b = arb.request("b", "w", 4000.0, 333, peak_proven=True)
    assert a.granted and isinstance(b.granted, bool)                       # the arbiter answered both; recording failed silently
    assert sum("gpu queue span not recorded" in r.message for r in caplog.records) == 1


def test_an_oversized_owner_is_not_recorded_but_admission_still_works(tmp_path, caplog):
    store = EventStore(tmp_path / "events.sqlite")
    arb, _, clock = _world(tmp_path, QueueSpanSink(store))
    owner = "S" * 600
    arb.set_profile(Profile.GAMING)
    arb.request(owner, "w", 4000.0, 222, peak_proven=True)
    clock.advance(3)
    arb.set_profile(Profile.ECO)
    with caplog.at_level(logging.WARNING):
        assert arb.request(owner, "w", 4000.0, 222, peak_proven=True).granted
    assert sum("gpu queue span not recorded" in r.message for r in caplog.records) == 1
    assert spans_for_trace(store, f"gpu:{owner}") == []


def test_chained_isolates_observers_from_each_others_failures():
    seen = []
    chained(lambda n, d: (_ for _ in ()).throw(RuntimeError("x")), lambda n, d: seen.append(n))("E", {})
    assert seen == ["E"]
