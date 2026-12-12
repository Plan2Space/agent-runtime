"""GPU arbiter: atomic admission, fencing, no reuse of an expired lease, restart-safe latches, OOM cool-off, profiles."""

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from agent_runtime.gpu import arbiter as arbiter_module
from agent_runtime.gpu.arbiter import (REASON_EXTERNAL, REASON_LEASE_LOST, REASON_MEMORY, REASON_WAIT, GpuArbiter, Profile)
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.policy import REASON_TELEMETRY, REASON_THERMAL
from agent_runtime.gpu.procs import pid_alive
from agent_runtime.gpu.telemetry import NS_PER_S, invalid_sample

pytestmark = pytest.mark.usefixtures("declared_peaks_count")   # peak_proven=True stands in for a recorded proof


class Clock:
    def __init__(self):
        self.ns = 1_000 * NS_PER_S

    def __call__(self):
        return self.ns

    def advance(self, seconds):
        self.ns += int(seconds * NS_PER_S)


class Source:
    """One mutable reading. Total 16303, used 4000, so 12303 free: allowed is 12303 - 2048 - 1024 (ECO) = 9231."""

    def __init__(self, clock):
        self.clock = clock
        self.temp, self.used, self.util, self.uuid = 55.0, 4000.0, 5.0, FAKE_UUID
        self.invalid = False
        self.stale_by_s = 0.0

    def read(self, now_ns):
        if self.invalid:
            return invalid_sample(now_ns, "fake", "driver gone")
        s = make_sample(now_ns - int(self.stale_by_s * NS_PER_S), self.temp, uuid=self.uuid, used_mib=self.used)
        return s.__class__(**{**s.__dict__, "util_gpu_pct": self.util})


@pytest.fixture
def world(tmp_path):
    clock = Clock()
    src = Source(clock)
    alive = {"pids": {111, 222, 333}}
    events = []
    arb = GpuArbiter(tmp_path / "gpu.sqlite", src, clock_ns=clock, lease_s=30, alive=lambda pid: pid in alive["pids"],
                     on_event=lambda name, data: events.append((name, data)), monitor_required=False, hold_settle_s=0.0)
    return arb, src, clock, alive, events, tmp_path


def grant(arb, owner="a", workload="llama", vram=8000.0, pid=111, **kw):
    return arb.request(owner, workload, vram, pid, peak_proven=kw.pop("peak_proven", True), **kw)


def test_idle_gpu_grants_and_tokens_only_grow(world):
    arb, src, clock, alive, events, _ = world
    first = grant(arb)
    assert first.granted and first.lease.token == 1 and first.lease.gpu_uuid == FAKE_UUID
    assert arb.release(first.lease).released
    second = grant(arb, owner="b", pid=222)
    assert second.lease.token == 2
    assert [e[0] for e in events][:4] == ["GPU_LEASE_GRANTED", "GPU_LEASE_RELEASED", "GPU_HOLD_CLEARED", "GPU_LEASE_GRANTED"]


def test_second_request_waits_while_the_lease_is_live(world):
    arb, *_ = world
    grant(arb)
    r = grant(arb, owner="b", workload="deepseek", pid=222)
    assert not r.granted and r.reasons == (REASON_WAIT,) and "held by a" in r.detail and r.retry_after_s > 0
    assert arb.status()["waiters"][0]["owner"] == "b"


def test_racing_requests_grant_exactly_one(world):
    arb, *_ = world
    results = []

    def go(i):
        results.append(grant(arb, owner=f"w{i}", workload=f"m{i}", pid=111))

    threads = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(r.granted for r in results) == 1 and len(results) == 8


def test_a_stale_worker_is_fenced_out_after_its_lease_is_reclaimed(world):
    arb, src, clock, alive, *_ = world
    old = grant(arb).lease
    assert arb.validate(old)
    alive["pids"].discard(111)                      # the first holder died
    clock.advance(31)
    new = grant(arb, owner="b", pid=222)
    assert new.granted and new.lease.token == 2
    assert not arb.validate(old) and arb.heartbeat(old) is None
    assert arb.advise(old).request_stop and arb.advise(old).reasons == (REASON_LEASE_LOST,)


def test_an_expired_lease_with_a_live_holder_is_not_reused(world):
    arb, src, clock, alive, events, _ = world
    grant(arb)
    clock.advance(31)                                # expired, but pid 111 is still alive
    r = grant(arb, owner="b", pid=222)
    assert not r.granted and r.reasons == (REASON_LEASE_LOST, REASON_WAIT) and "still alive" in r.detail


def test_a_holder_that_exits_early_frees_the_gpu(world):
    arb, src, clock, alive, events, _ = world
    grant(arb)
    alive["pids"].discard(111)
    r = grant(arb, owner="b", pid=222)
    assert r.granted and any(e[0] == "GPU_LEASE_RECLAIMED" for e in events)


def test_heartbeat_extends_and_a_lapsed_one_does_not(world):
    arb, src, clock, *_ = world
    lease = grant(arb).lease
    clock.advance(20)
    renewed = arb.heartbeat(lease)
    assert renewed and renewed.expires_ns > lease.expires_ns
    clock.advance(31)
    assert arb.heartbeat(renewed) is None


def test_vram_budget_keeps_the_desktop_reserve(world):
    arb, *_ = world
    assert not grant(arb, vram=9232.0).granted
    r = grant(arb, vram=9231.0)
    assert r.granted
    arb.release(r.lease)
    over = grant(arb, vram=9232.0)
    assert over.reasons == (REASON_MEMORY,) and "9231" in over.detail


def test_unproven_peak_is_refused_unless_it_is_an_isolated_benchmark(world):
    arb, *_ = world
    r = arb.request("a", "x", 4000.0, 111, peak_proven=False)
    assert not r.granted and "not proven" in r.detail
    assert arb.request("a", "x", 4000.0, 111, peak_proven=False, isolated_benchmark=True).granted


def test_telemetry_failures_close_the_gate(world):
    arb, src, clock, *_ = world
    src.invalid = True
    assert grant(arb).reasons == (REASON_TELEMETRY,)
    src.invalid, src.stale_by_s = False, 7.0
    r = grant(arb)
    assert not r.granted and "stale" in r.detail
    src.stale_by_s, src.uuid = 0.0, "GPU-OTHER"
    arb2 = GpuArbiter(world[5] / "other.sqlite", src, clock_ns=clock, policy=type(arb._policy)(expected_uuid=FAKE_UUID),
                      monitor_required=False, hold_settle_s=0.0)
    assert not arb2.request("a", "x", 1000.0, 111, peak_proven=True).granted


def beat(arb, clock, seconds, every=2.0):
    """What the monitor does: one tick every 2 s for ``seconds`` seconds."""
    for _ in range(int(seconds / every)):
        arb.tick()
        clock.advance(every)


def test_heat_blocks_and_the_latch_survives_a_restart(world):
    arb, src, clock, alive, events, tmp = world
    src.temp = 79.0
    assert grant(arb).reasons == (REASON_THERMAL,)
    src.temp = 70.0
    fresh = GpuArbiter(tmp / "gpu.sqlite", src, clock_ns=clock, alive=lambda p: p in alive["pids"], monitor_required=False, hold_settle_s=0.0)
    beat(fresh, clock, 60)                                              # a restarted process; 60 s of the 120 s cool-down
    r = fresh.request("a", "x", 4000.0, 111, peak_proven=True)
    assert not r.granted and r.reasons == (REASON_THERMAL,)
    beat(fresh, clock, 62)                                              # 122 s of continuous beats: reopens
    assert fresh.request("a", "x", 4000.0, 111, peak_proven=True).granted


def test_requests_alone_never_count_as_a_continuous_cool_down(world):
    arb, src, clock, *_ = world
    src.temp = 79.0
    assert not grant(arb).granted
    src.temp = 70.0
    for _ in range(4):                                                  # a request every 60 s, no monitor beats between
        clock.advance(60)
        assert grant(arb).reasons == (REASON_THERMAL,)


def test_a_missing_monitor_closes_the_gate(tmp_path):
    clock = Clock()
    arb = GpuArbiter(tmp_path / "m.sqlite", Source(clock), clock_ns=clock, alive=lambda p: True)       # monitor required
    r = arb.request("a", "x", 1000.0, 111, peak_proven=True)
    assert not r.granted and r.reasons == (REASON_TELEMETRY,) and "monitor" in r.detail
    arb.tick()
    assert arb.request("a", "x", 1000.0, 111, peak_proven=True).granted


def test_a_monitor_that_goes_quiet_closes_the_gate_again(tmp_path):
    clock = Clock()
    arb = GpuArbiter(tmp_path / "m.sqlite", Source(clock), clock_ns=clock, alive=lambda p: True, hold_settle_s=0.0)
    arb.tick()
    clock.advance(9)
    first = arb.request("a", "x", 1000.0, 111, peak_proven=True)
    assert first.granted
    arb.release(first.lease)
    clock.advance(2)                                                    # 11 s since the last beat
    assert arb.request("a", "x", 1000.0, 111, peak_proven=True).reasons == (REASON_TELEMETRY,)
    arb.tick()
    assert arb.request("a", "x", 1000.0, 111, peak_proven=True).granted


def test_a_clock_that_went_backwards_is_not_a_fresh_monitor(tmp_path):
    clock = Clock()
    arb = GpuArbiter(tmp_path / "m.sqlite", Source(clock), clock_ns=clock, alive=lambda p: True)
    arb.tick()
    clock.ns -= 500 * NS_PER_S                                          # a reboot restarted the monotonic clock
    assert not arb.request("a", "x", 1000.0, 111, peak_proven=True).granted


def test_a_slow_read_is_judged_by_its_start_not_its_end(tmp_path):
    clock = Clock()

    class Hanging(Source):
        def read(self, now_ns):
            s = super().read(now_ns)
            clock.advance(10)                                           # the driver call hangs for 10 s
            return s

    arb = GpuArbiter(tmp_path / "s.sqlite", Hanging(clock), clock_ns=clock, alive=lambda p: True, monitor_required=False, hold_settle_s=0.0)
    r = arb.request("a", "x", 1000.0, 111, peak_proven=True)
    assert not r.granted and r.reasons == (REASON_TELEMETRY,) and "stale" in r.detail


def test_tick_reports_a_thermal_state_change_once(world):
    arb, src, clock, alive, events, _ = world
    arb.tick()
    arb.tick()
    src.temp = 79.0
    arb.tick()
    arb.tick()
    states = [data["state"] for name, data in events if name == "GPU_THERMAL_STATE"]
    assert states == ["NORMAL", "NO_INCREASE"]


def test_oom_cools_off_and_doubles_without_a_retry_storm(world):
    arb, src, clock, *_ = world
    assert arb.report_oom("llama") == 30.0
    r = grant(arb)
    assert not r.granted and r.reasons == (REASON_WAIT,) and 29 < r.retry_after_s <= 30
    clock.advance(31)
    assert grant(arb).granted
    assert arb.report_oom("llama") == 60.0 and arb.report_oom("llama") == 120.0
    arb.clear_oom("llama")
    assert arb.report_oom("llama") == 30.0
    assert grant(arb, workload="other", owner="z", pid=333).reasons == (REASON_WAIT,)    # lease still held: not an OOM reason


def test_gaming_refuses_new_work_and_asks_the_holder_to_wind_down_without_killing(world):
    arb, src, clock, alive, *_ = world
    lease = grant(arb).lease
    arb.set_profile(Profile.GAMING)
    assert 111 in alive["pids"]
    advice = arb.advise(lease)
    assert advice.lease_valid and advice.request_stop and advice.reasons == (REASON_WAIT,)
    arb.release(lease)
    r = grant(arb, owner="b", pid=222)
    assert not r.granted and "GAMING" in r.detail


def test_external_load_is_respected_per_profile(world):
    arb, src, *_ = world
    src.util = 80.0
    assert grant(arb).reasons == (REASON_EXTERNAL,)
    arb.set_profile(Profile.PERFORMANCE)
    assert grant(arb).granted


def test_profile_changes_the_margin_never_the_thermal_limits(world):
    arb, src, *_ = world
    arb.set_profile(Profile.PERFORMANCE)
    lease = grant(arb, vram=9800.0).lease              # 12303 - 2048 - 256 = 9999 allowed
    assert lease
    arb.release(lease)
    src.temp = 82.0
    assert grant(arb, owner="b", pid=222).reasons == (REASON_THERMAL,)


def test_advice_during_a_lease_follows_the_temperature(world):
    arb, src, clock, *_ = world
    lease = grant(arb).lease
    assert not arb.advise(lease).request_stop
    src.temp = 83.0
    a = arb.advise(lease)
    assert a.lease_valid and a.request_stop and a.request_reduce and a.reasons == (REASON_THERMAL,)


def test_release_checks_that_vram_came_back(world):
    arb, src, *_ = world
    lease = grant(arb).lease
    src.used = 4100.0
    assert arb.release(lease).vram_recovered is True
    lease = grant(arb, owner="b", pid=222).lease
    src.used = 11000.0
    r = arb.release(lease)
    assert r.released and r.vram_recovered is False and "not recovered" in r.detail
    src.used = 4000.0
    lease = grant(arb, owner="c", pid=333).lease
    src.invalid = True
    assert arb.release(lease).vram_recovered is None


def test_releasing_a_lease_that_is_not_yours_does_nothing(world):
    arb, *_ = world
    lease = grant(arb).lease
    other = type(lease)(**{**lease.__dict__, "token": 99})
    assert not arb.release(other).released and arb.validate(lease)


def test_reconcile_drops_only_dead_holders(world):
    arb, src, clock, alive, *_ = world
    grant(arb)
    assert arb.reconcile() == []
    alive["pids"].discard(111)
    assert [lease.owner for lease in arb.reconcile()] == ["a"]
    assert grant(arb, owner="b", pid=222).granted


def test_status_carries_what_the_ui_shows(world):
    arb, src, *_ = world
    grant(arb)
    s = arb.status()
    assert s["profile"] == "ECO" and s["lease"]["owner"] == "a" and s["sample"]["temp_c"] == 55.0
    assert s["thermal"]["state"] == "NORMAL" and s["sample"]["uuid"] == FAKE_UUID


def test_an_observer_that_raises_cannot_break_admission(tmp_path):
    clock = Clock()
    arb = GpuArbiter(tmp_path / "g.sqlite", Source(clock), clock_ns=clock, alive=lambda p: True, monitor_required=False, hold_settle_s=0.0,
                     on_event=lambda *_: (_ for _ in ()).throw(RuntimeError("observer bug")))
    assert arb.request("a", "x", 1000.0, 111, peak_proven=True).granted


def test_bad_arguments_are_rejected(world):
    arb, *_ = world
    for args in [("", "x", 1.0, 1), ("a", "", 1.0, 1), ("a", "x", 0.0, 1), ("a", "x", 1.0, 0)]:
        with pytest.raises(ValueError):
            arb.request(*args)


def test_the_arbiter_never_signals_or_ends_a_process():
    for module in (arbiter_module, sys.modules["agent_runtime.gpu.procs"]):
        src = Path(module.__file__).read_text(encoding="utf-8")
        body = re.sub(r'""".*?"""', "", src, flags=re.S)           # docstrings may say "kill"; code may not
        assert not re.search(r"\b(TerminateProcess|taskkill|psutil|SIGKILL|SIGTERM|subprocess|Popen)\b", body)
        if module is arbiter_module:
            assert "os.kill" not in body


def test_pid_alive_probes_without_ending_anything(monkeypatch):
    def forbidden(*_a, **_k):
        raise AssertionError("os.kill must not be used as a probe on Windows")
    if sys.platform == "win32":
        monkeypatch.setattr(os, "kill", forbidden)
    assert pid_alive(os.getpid())
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert not pid_alive(child.pid)
    assert not pid_alive(0) and not pid_alive(-5)
