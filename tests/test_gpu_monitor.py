"""GpuMonitor: it beats, a failure is counted not raised, and a stopped monitor closes the gate."""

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


def wait_for(predicate, seconds=3.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_the_monitor_beats_and_opens_the_gate_without_waiting_one_interval(tmp_path):
    arb = GpuArbiter(tmp_path / "g.sqlite", WallSource(), monitor_stale_s=0.5)
    mon = GpuMonitor(arb, interval_s=0.05)
    mon.start()
    try:
        assert mon.beats >= 1                                           # the first beat is immediate
        assert wait_for(lambda: mon.beats >= 4)
        assert arb.request("a", "x", 1000.0, 111, peak_proven=True).granted
    finally:
        mon.stop()


def test_a_stopped_monitor_closes_the_gate_after_the_stale_limit(tmp_path):
    arb = GpuArbiter(tmp_path / "g.sqlite", WallSource(), monitor_stale_s=0.3)
    mon = GpuMonitor(arb, interval_s=0.05)
    mon.start()
    mon.stop()
    time.sleep(0.5)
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
