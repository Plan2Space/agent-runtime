"""Second review of the arbiter (#95): readings older than a hold, holds that do not wait, a clock read before the database wait,
a missing thermal record in a used file, a reset from another process, pid reuse, and the monitor's own limits."""

import os
import sqlite3
import sys
from contextlib import contextmanager

import pytest

from agent_runtime.gpu import procs
from agent_runtime.gpu.arbiter import REASON_MEMORY, GpuArbiter
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.monitor import GpuMonitor
from agent_runtime.gpu.policy import REASON_TELEMETRY, REASON_THERMAL, ThermalConfig
from agent_runtime.gpu.telemetry import NS_PER_S, invalid_sample

pytestmark = pytest.mark.usefixtures("declared_peaks_count")   # peak_proven=True stands in for a recorded proof


class Clock:
    def __init__(self, start=1_000):
        self.ns = start * NS_PER_S

    def __call__(self):
        return self.ns

    def advance(self, seconds):
        self.ns += int(seconds * NS_PER_S)


class Source:
    """Total 16303, used 4000 MiB. ``behind_s`` makes the sample look as if it had been taken that long ago."""

    def __init__(self, clock):
        self.clock = clock
        self.temp, self.used, self.util, self.invalid, self.behind_s = 55.0, 4000.0, 5.0, False, 0.0

    def read(self, now_ns):
        if self.invalid:
            return invalid_sample(now_ns, "fake", "driver gone")
        s = make_sample(now_ns - int(self.behind_s * NS_PER_S), self.temp, uuid=FAKE_UUID, used_mib=self.used)
        return s.__class__(**{**s.__dict__, "util_gpu_pct": self.util})


class Rig:
    def __init__(self, tmp_path, **kw):
        self.clock = Clock()
        self.src = Source(self.clock)
        self.alive = {111, 222}
        self.starts = {}
        self.path = tmp_path / "gpu.sqlite"
        self.kw = {**dict(monitor_required=False, lease_s=30, boot=lambda: 10_000), **kw}
        self.arb = self.make()

    def make(self, **over):
        kw = {**self.kw, **over}
        return GpuArbiter(self.path, self.src, clock_ns=self.clock, alive=lambda p: p in self.alive,
                          start_time=lambda p: self.starts.get(p), **kw)

    def grant(self, arb=None, owner="a", pid=111, vram=2000.0):
        return (arb or self.arb).request(owner, "llama", vram, pid, peak_proven=True)

    def beat(self, seconds, every=2.0, arb=None):
        for _ in range(int(seconds / every)):
            (arb or self.arb).tick()
            self.clock.advance(every)

    def sql(self, statement, *params):
        con = sqlite3.connect(self.path)
        try:
            con.execute(statement, params)
            con.commit()
        finally:
            con.close()


@pytest.fixture
def r(tmp_path):
    return Rig(tmp_path)                                # the default 20 s hold settle


# ---- 95b-2: a reading older than the hold cannot lift it ------------------------------------------------------

def test_a_reading_taken_before_the_job_ended_cannot_lift_its_hold(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    lease = r.grant().lease
    r.clock.advance(2)
    r.src.used = 11000.0
    r.arb.release(lease)                                # the VRAM is still taken; the hold begins now
    r.clock.advance(1)
    # a reading that looks low, taken 2 s ago: after the last one the policy saw, but BEFORE the release
    r.src.used, r.src.behind_s = 4000.0, 2.0
    refused = r.grant(owner="b", pid=222, vram=1000.0)
    assert not refused.granted and refused.reasons == (REASON_MEMORY,)
    r.src.behind_s = 0.0
    assert r.grant(owner="b", pid=222, vram=1000.0).granted


def test_a_late_monitor_beat_with_an_old_reading_does_not_lift_the_hold(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    lease = r.grant().lease
    r.src.used = 11000.0
    r.arb.release(lease)
    r.clock.advance(1)
    r.src.used, r.src.behind_s = 4000.0, 3.0
    r.arb.tick()
    assert r.arb.status()["hold"] is not None


# ---- 95b-3: the hold has to wait ----------------------------------------------------------------------------

def test_a_released_gpu_is_not_free_until_the_vram_stays_back_for_the_settle_time(r):
    lease = r.grant().lease
    r.arb.release(lease)
    first = r.grant(owner="b", pid=222)                 # VRAM looks fine at once, but a server may still be unloading
    assert not first.granted and first.reasons == (REASON_MEMORY,) and "must stay back" in first.detail
    r.beat(16)
    assert not r.grant(owner="b", pid=222).granted      # 16 s of 20
    r.beat(10)
    assert r.grant(owner="b", pid=222).granted


def test_a_high_reading_restarts_the_settle_count(r):
    lease = r.grant().lease
    r.arb.release(lease)
    r.beat(14)
    r.src.used = 9000.0                                 # the server loads something again
    r.arb.tick()
    r.clock.advance(2)
    r.src.used = 4000.0
    r.beat(14)                                          # 14 s since the spike: not enough
    assert not r.grant(owner="b", pid=222).granted
    r.beat(10)
    assert r.grant(owner="b", pid=222).granted


def test_a_gap_in_the_readings_restarts_the_settle_count(r):
    lease = r.grant().lease
    r.arb.release(lease)
    r.beat(14)
    r.clock.advance(12)                                 # no monitor for 12 s: longer than the continuity limit
    r.beat(14)
    assert not r.grant(owner="b", pid=222).granted
    r.beat(10)
    assert r.grant(owner="b", pid=222).granted


def test_a_holder_that_dies_while_the_server_is_still_loading_does_not_free_the_gpu(r):
    r.grant()
    r.alive.discard(111)
    first = r.grant(owner="b", pid=222)                 # VRAM still low, the server has not loaded yet
    assert not first.granted
    r.src.used = 12000.0                                # now it loads
    r.beat(30)
    assert not r.grant(owner="b", pid=222, vram=1000.0).granted


# ---- 95b-4: the clock is read INSIDE the transaction ---------------------------------------------------------

@contextmanager
def _slow_database(arb, clock, seconds):
    original = arb._tx

    @contextmanager
    def waiting():
        with original() as db:
            clock.advance(seconds)                      # the lock took this long to get
            yield db
    arb._tx = waiting
    try:
        yield
    finally:
        arb._tx = original


def test_a_long_wait_for_the_database_makes_the_reading_old(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    with _slow_database(r.arb, r.clock, 14):
        result = r.grant()
    assert not result.granted and result.reasons == (REASON_TELEMETRY,) and "stale" in result.detail


def test_a_long_wait_for_the_database_makes_the_monitor_stale(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0, monitor_required=True, monitor_stale_s=10.0)
    r.arb.tick()
    r.clock.advance(5)
    r.src.behind_s = 0.0
    with _slow_database(r.arb, r.clock, 7):             # the beat was 5 s old when asked, 12 s old when decided
        result = r.grant()
    assert not result.granted


def test_advice_for_a_lease_that_expired_while_waiting_for_the_database(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0, lease_s=10)
    lease = r.grant().lease
    with _slow_database(r.arb, r.clock, 14):
        advice = r.arb.advise(lease)
    assert not advice.lease_valid and advice.request_stop


# ---- 95b-5 and 95b-6: the thermal record --------------------------------------------------------------------

def test_a_thermal_record_missing_from_a_used_file_closes_the_gate(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    r.grant()
    r.sql("DELETE FROM gpu_state WHERE key='thermal'")
    r.src.temp = 77.0
    result = r.grant(arb=r.make(), owner="b", pid=222)
    assert not result.granted and REASON_THERMAL in result.reasons


def test_a_brand_new_file_is_clean(tmp_path):
    assert Rig(tmp_path).grant().granted


def test_a_reset_from_another_process_keeps_a_standing_stop_request(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    lease = r.grant().lease
    r.src.temp = 83.0
    r.arb.tick()                                        # stop requested and stored
    other = r.make()                                    # another process, with a fresh in-memory policy
    other.reset_thermal_latch()
    r.src.invalid = True                                # and now the sensor is blind
    advice = other.advise(lease)
    assert advice.request_stop and advice.request_reduce


# ---- pid reuse and clear_hold -------------------------------------------------------------------------------

def test_a_reused_pid_is_not_the_holder(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    r.starts[111] = 5_000
    r.grant()
    r.starts[111] = 9_999                               # another program now owns pid 111
    result = r.grant(owner="b", pid=222)
    assert result.granted and result.lease.token == 2


def test_a_pid_whose_start_time_cannot_be_read_is_trusted_as_the_holder(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    r.grant()                                           # starts has no entry: start time unknown
    assert not r.grant(owner="b", pid=222).granted


# ---- the monitor's own limits -------------------------------------------------------------------------------

def test_routing_counts_on_nothing_when_the_monitor_is_dead(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0, monitor_required=True, monitor_stale_s=10.0)
    r.arb.tick()
    assert r.arb.routing_free_vram_mib() == 9231
    r.clock.advance(11)
    assert r.arb.routing_free_vram_mib() == 0


def test_a_monitor_interval_that_could_never_make_the_cool_down_continuous_is_refused(tmp_path):
    r = Rig(tmp_path)
    assert GpuMonitor(r.arb, interval_s=3.0)
    with pytest.raises(ValueError, match="continuous"):
        GpuMonitor(r.arb, interval_s=3.5)


def test_a_staleness_limit_that_admits_old_readings_is_refused():
    with pytest.raises(ValueError):
        ThermalConfig(stale_after_s=31.0)
    assert ThermalConfig(stale_after_s=30.0)


# ---- procs: the process start time ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform != "win32", reason="Windows process times")
def test_the_start_time_is_stable_for_a_process_and_differs_between_processes():
    import subprocess
    first = procs.process_start_time(os.getpid())
    assert isinstance(first, int) and first == procs.process_start_time(os.getpid())
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        other = procs.process_start_time(child.pid)
        assert isinstance(other, int) and other != first
    finally:
        child.kill()
        child.wait()


@pytest.mark.parametrize("pid", [0, -1, 2**32, 2**32 + 7])
def test_the_start_time_of_an_impossible_pid_is_unknown(pid):
    assert procs.process_start_time(pid) is None


def test_a_partial_return_of_the_vram_does_not_lift_the_hold(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    lease = r.grant().lease
    r.src.used = 5200.0                                 # 1200 MiB above the pre-job level, more than the 512 MiB tolerance
    r.arb.release(lease)
    assert not r.grant(owner="b", pid=222, vram=1000.0).granted
    r.src.used = 4400.0                                 # within the tolerance
    assert r.grant(owner="b", pid=222, vram=1000.0).granted


def test_two_incidents_two_hours_apart_are_not_one_repeated_incident(tmp_path):
    from agent_runtime.gpu.policy import ThermalPolicy, ThermalState
    p = ThermalPolicy()
    t0 = 100 * NS_PER_S
    assert p.evaluate(make_sample(t0, 83.0), t0).state is ThermalState.BLOCKED
    for i in range(70):
        t = t0 + (2 + 2 * i) * NS_PER_S
        p.evaluate(make_sample(t, 70.0), t)
    later = t0 + 7_200 * NS_PER_S
    assert p.evaluate(make_sample(later, 83.0), later).state is ThermalState.BLOCKED


def test_a_new_hold_restarts_the_recovery_count_even_over_an_old_one(tmp_path):
    """Defensive: if a hold is written while another stands, only readings taken after the NEW one may count."""
    r = Rig(tmp_path, hold_settle_s=0.0)
    lease = r.grant().lease
    r.arb.release(lease)                                # a hold begins now
    first_since = r.arb.status()["hold"]["since_ns"]
    r.clock.advance(100)
    r.sql("INSERT INTO gpu_lease(gpu_uuid, owner, token, workload, vram_mib, used_at_grant_mib, pid, granted_ns, expires_ns) "
          "VALUES(?,?,?,?,?,?,?,?,?)", FAKE_UUID, "c", 9, "llama", 1000.0, 4000.0, 333, r.clock.ns, r.clock.ns + 30 * NS_PER_S)
    r.alive.discard(333)                                # that holder is gone
    r.arb.reconcile()
    assert r.arb.status()["hold"]["since_ns"] == r.clock.ns > first_since


# ---- third review (95c) --------------------------------------------------------------------------------------

def test_an_older_reading_cannot_withdraw_a_stop_request_made_by_a_newer_one(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    lease = r.grant().lease
    r.clock.advance(4)
    r.src.temp = 83.0
    r.arb.tick()                                        # the newer reading: stop requested
    r.clock.advance(1)
    r.src.temp, r.src.behind_s = 70.0, 3.0              # an older, cool reading arrives late
    advice = r.arb.advise(lease)
    assert advice.request_stop and "out-of-order" in advice.detail
    r.src.invalid, r.src.behind_s = True, 0.0           # and the sensor goes blind
    assert r.arb.advise(lease).request_stop


def test_a_queue_of_late_old_readings_cannot_lift_a_hold(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    lease = r.grant().lease
    r.src.used = 11000.0
    r.arb.release(lease)
    r.clock.advance(25)
    r.src.used, r.src.behind_s = 4000.0, 21.0           # taken after the hold began, but 21 s ago
    r.arb.tick()
    assert r.arb.status()["hold"] is not None


def test_an_invalid_reading_in_the_middle_restarts_the_settle_count(r):
    lease = r.grant().lease
    r.arb.release(lease)
    r.beat(10)
    r.src.invalid = True
    r.beat(4)
    r.src.invalid = False
    r.beat(12)                                          # 26 s since the release, but only 12 s since the invalid reading
    assert not r.grant(owner="b", pid=222).granted
    r.beat(10)
    assert r.grant(owner="b", pid=222).granted


@pytest.mark.parametrize("util", [float("nan"), float("inf"), -1.0, 101.0, 250.0])
def test_a_utilisation_that_is_not_a_percentage_is_not_an_idle_gpu(tmp_path, util):
    r = Rig(tmp_path, hold_settle_s=0.0)
    r.src.util = util
    result = r.grant()
    assert not result.granted and "unknown or invalid" in result.detail
    assert r.arb.routing_free_vram_mib() == 0


@pytest.mark.parametrize("kwargs", [dict(alert_c=76.0), dict(no_increase_c=79.0), dict(block_c=83.0), dict(resume_at_c=71.0),
                                    dict(resume_hold_s=60.0), dict(latch_after_blocks=6)])
def test_the_thermal_limits_cannot_be_loosened(kwargs):
    with pytest.raises(ValueError, match="at or below"):
        ThermalConfig(**kwargs)
    assert ThermalConfig(alert_c=74.0, resume_hold_s=180.0)


def test_a_used_file_that_lost_only_its_thermal_record_and_ids_still_has_the_monitor_stamp(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    r.arb.tick()
    r.sql("DELETE FROM gpu_state WHERE key IN ('thermal', 'gpu_uuid', 'last_state')")
    r.sql("DELETE FROM gpu_fence")
    r.src.temp = 77.0
    result = r.grant(arb=r.make())
    assert not result.granted and REASON_THERMAL in result.reasons


def test_an_unreadable_boot_stamp_is_rewritten_not_fatal(tmp_path):
    r = Rig(tmp_path, hold_settle_s=0.0)
    r.arb.tick()
    r.sql("UPDATE gpu_state SET value='garbage' WHERE key='lease_boot'")
    assert r.grant(arb=r.make()).granted
    lease = r.arb.status()["lease"]
    assert lease is not None
