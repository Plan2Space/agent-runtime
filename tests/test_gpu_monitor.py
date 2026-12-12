"""GpuMonitor: it beats, a failure is counted not raised, and a stopped monitor closes the gate."""

import threading
import time

import pytest

from agent_runtime.gpu import monitor as monitor_module
from agent_runtime.gpu.arbiter import GpuArbiter
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.monitor import GpuMonitor
from agent_runtime.gpu.policy import REASON_TELEMETRY

pytestmark = pytest.mark.usefixtures("declared_peaks_count")   # peak_proven=True stands in for a recorded proof


class WallSource:
    def __init__(self):
        self.fail = False

    def read(self, now_ns):
        if self.fail:
            raise RuntimeError("driver exploded")
        return make_sample(now_ns, 55.0, uuid=FAKE_UUID, used_mib=4000.0)


class StepClock:
    """Arbiter clock that only moves when the test moves it (#122): staleness of the monitor stamp is judged on it, so a
    monitor thread starved of CPU cannot make a beating monitor look dead."""

    def __init__(self):
        self.ns = 10**12

    def __call__(self):
        return self.ns


@pytest.fixture
def clock_kw():
    """The arbiter clock for the tests that run the monitor thread."""
    return {"clock_ns": StepClock()}


def wait_for(predicate, seconds=30.0):                 # hang guard, not a performance claim (#122)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_the_monitor_beats_and_opens_the_gate_without_waiting_one_interval(tmp_path, clock_kw):
    arb = GpuArbiter(tmp_path / "g.sqlite", WallSource(), monitor_stale_s=0.5, **clock_kw)
    mon = GpuMonitor(arb, interval_s=0.05)
    mon.start()
    try:
        assert mon.beats >= 1                                           # the first beat is immediate
        assert wait_for(lambda: mon.beats >= 4)
        assert arb.request("a", "x", 1000.0, 111, peak_proven=True).granted
    finally:
        mon.stop()


def test_a_stopped_monitor_closes_the_gate_after_the_stale_limit(tmp_path, clock_kw):
    arb = GpuArbiter(tmp_path / "g.sqlite", WallSource(), monitor_stale_s=0.3, **clock_kw)
    mon = GpuMonitor(arb, interval_s=0.05)
    mon.start()
    mon.stop()
    clock_kw["clock_ns"].ns += 500_000_000                 # past the stale limit, on the arbiter's clock
    r = arb.request("a", "x", 1000.0, 111, peak_proven=True)
    assert not r.granted and r.reasons == (REASON_TELEMETRY,) and "monitor" in r.detail


def test_a_failing_beat_is_counted_and_reported_never_raised(tmp_path):
    src, errors = WallSource(), []
    mon = GpuMonitor(GpuArbiter(tmp_path / "g.sqlite", src), interval_s=0.05, on_error=errors.append)
    src.fail = True
    mon.beat()
    assert mon.failures == 1 and mon.beats == 0 and isinstance(errors[0], RuntimeError)


def test_an_error_handler_that_raises_does_not_stop_the_monitor(tmp_path):
    src = WallSource()
    src.fail = True

    def bad_handler(_exc):
        raise ValueError("handler bug")

    mon = GpuMonitor(GpuArbiter(tmp_path / "g.sqlite", src), interval_s=0.05, on_error=bad_handler)
    mon.beat()
    assert mon.failures == 1


def test_start_twice_runs_one_thread_and_stop_ends_it(tmp_path):
    mon = GpuMonitor(GpuArbiter(tmp_path / "g.sqlite", WallSource()), interval_s=0.05)
    mon.start()
    first = mon._thread
    mon.start()
    assert mon._thread is first
    mon.stop()
    assert not first.is_alive()


def test_bad_interval_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        GpuMonitor(GpuArbiter(tmp_path / "g.sqlite", WallSource()), interval_s=0)


def test_the_command_line_beats_once_and_exits(tmp_path, monkeypatch):
    from agent_runtime.gpu import nvml
    monkeypatch.setattr(nvml, "NvmlSource", lambda expected_uuid=None: WallSource())
    assert monitor_module.main(["--db", str(tmp_path / "g.sqlite"), "--once"]) == 0
    arb = GpuArbiter(tmp_path / "g.sqlite", WallSource(), monitor_stale_s=5.0)
    assert arb.request("a", "x", 1000.0, 111, peak_proven=True).granted        # the beat from main() left the stamp


# ---- #122: CPU load must not decide these tests ------------------------------------------------------------------

def test_a_starved_monitor_thread_does_not_close_the_gate_on_arbiter_time_that_stood_still(tmp_path, clock_kw):
    """The monitor thread gets no CPU for longer than the stale limit (real time), as under load. Staleness is judged
    on the arbiter's clock, so a test that means "the monitor is beating" must not let real time leak into it."""
    arb = GpuArbiter(tmp_path / "g.sqlite", WallSource(), monitor_stale_s=0.5, **clock_kw)
    mon = GpuMonitor(arb, interval_s=0.05)
    mon.start()
    try:
        assert wait_for(lambda: mon.beats >= 4)
        real, gate = arb.tick, threading.Event()
        arb.tick = lambda: (gate.wait(), real())[1]
        try:
            time.sleep(0.8)                                # longer than the 0.5 s stale limit
            assert arb.request("a", "x", 1000.0, 111, peak_proven=True).granted
        finally:
            gate.set()
            arb.tick = real
    finally:
        mon.stop()


def test_slow_beats_under_load_are_waited_for(tmp_path, clock_kw):
    """Under load one beat (a SQLite write) has taken over a second. The wait for more beats is only a hang guard."""
    arb = GpuArbiter(tmp_path / "g.sqlite", WallSource(), monitor_stale_s=0.5, **clock_kw)
    real = arb.tick
    arb.tick = lambda: (time.sleep(1.1), real())[1]
    mon = GpuMonitor(arb, interval_s=0.05)
    mon.start()
    try:
        assert wait_for(lambda: mon.beats >= 4)
    finally:
        mon.stop()
