"""Findings of the independent review of the arbiter (#95): every case that opened the GPU when it should have stayed shut."""

import multiprocessing
import os
import sqlite3

import pytest

from agent_runtime.gpu.arbiter import (OOM_MAX_S, REASON_EXTERNAL, REASON_MEMORY, GpuArbiter, Lease, Profile)
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.policy import REASON_TELEMETRY, REASON_THERMAL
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
    """Total 16303, used 4000 MiB: 12303 free, so ECO allows 12303 - 2048 - 1024 = 9231."""

    def __init__(self):
        self.temp, self.used, self.util, self.uuid, self.invalid = 55.0, 4000.0, 5.0, FAKE_UUID, False

    def read(self, now_ns):
        if self.invalid:
            return invalid_sample(now_ns, "fake", "driver gone")
        s = make_sample(now_ns, self.temp, uuid=self.uuid, used_mib=self.used)
        return s.__class__(**{**s.__dict__, "util_gpu_pct": self.util})


class World:
    def __init__(self, tmp_path, *, boot=10_000, name="gpu.sqlite"):
        self.clock, self.src = Clock(), Source()
        self.alive = {111, 222, 333}
        self.starts = {}
        self.boot_box = [boot]
        self.path = tmp_path / name
        self.arb = self.make()

    def make(self, **kw):
        kw.setdefault("monitor_required", False)
        kw.setdefault("hold_settle_s", 0.0)
        return GpuArbiter(self.path, self.src, clock_ns=self.clock, lease_s=30, alive=lambda pid: pid in self.alive,
                          start_time=lambda pid: self.starts.get(pid), boot=lambda: self.boot_box[0], **kw)

    def grant(self, arb=None, owner="a", workload="llama", vram=8000.0, pid=111, **kw):
        return (arb or self.arb).request(owner, workload, vram, pid, peak_proven=kw.pop("peak_proven", True), **kw)

    def beat(self, seconds, arb=None, every=2.0):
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
def w(tmp_path):
    return World(tmp_path)


# ---- 95-1 and 95-2: the GPU is not free just because a lease ended ------------------------------------------

def test_release_with_vram_still_taken_keeps_the_gpu_on_hold(w):
    lease = w.grant().lease
    w.src.used = 11000.0                               # the server still holds the model
    r = w.arb.release(lease)
    assert r.released and r.vram_recovered is False
    refused = w.grant(owner="b", pid=222, vram=1000.0)
    assert not refused.granted and refused.reasons == (REASON_MEMORY,) and "has not come back" in refused.detail
    assert w.arb.status()["hold"]["owner"] == "a"
    w.src.used = 4100.0                                 # the memory returned
    assert w.grant(owner="b", pid=222, vram=1000.0).granted
    assert w.arb.status()["hold"] is None


def test_the_monitor_beat_settles_a_hold_once_the_vram_is_back(w):
    lease = w.grant().lease
    w.src.used = 11000.0
    w.arb.release(lease)
    w.arb.tick()                                        # VRAM still taken: the hold stands
    assert w.arb.status()["hold"] is not None
    w.src.used = 4100.0
    w.arb.tick()                                        # a beat is enough; no request needed
    assert w.arb.status()["hold"] is None


def test_a_release_that_cannot_measure_keeps_the_hold_until_it_can(w):
    lease = w.grant().lease
    w.src.invalid = True
    assert w.arb.release(lease).vram_recovered is None
    w.src.invalid = False
    assert w.arb.status()["hold"] is not None
    assert w.grant(owner="b", pid=222).granted                        # first valid, recovered sample clears it


def test_a_dead_wrapper_whose_server_kept_the_vram_does_not_free_the_gpu(w):
    w.grant()
    w.alive.discard(111)                                # the wrapper died; the model server did not
    w.src.used = 12000.0
    r = w.grant(owner="b", pid=222, vram=1000.0)
    assert not r.granted and r.reasons == (REASON_MEMORY,) and "holder exited" in r.detail
    w.src.used = 4000.0
    assert w.grant(owner="b", pid=222, vram=1000.0).granted


def test_reconcile_also_leaves_a_hold_not_a_free_gpu(w):
    w.grant()
    w.alive.discard(111)
    w.src.used = 12000.0
    assert [lease.owner for lease in w.arb.reconcile()] == ["a"]
    assert not w.grant(owner="b", pid=222, vram=1000.0).granted


def test_the_owner_can_clear_a_hold_explicitly(w):
    lease = w.grant().lease
    w.src.used = 11000.0
    w.arb.release(lease)
    assert not w.grant(owner="b", pid=222, vram=1000.0).granted
    hold = w.arb.status()["hold"]
    assert w.arb.clear_hold("someone-else", hold["since_ns"]) == 0 and w.arb.clear_hold(hold["owner"], hold["since_ns"] + 1) == 0
    assert w.arb.clear_hold(hold["owner"], hold["since_ns"]) == 1
    assert w.grant(owner="b", pid=222, vram=1000.0).granted


# ---- fencing: the token and the owner both matter -----------------------------------------------------------

def test_the_same_owner_with_an_old_token_is_fenced_out(w):
    old = w.grant().lease
    w.arb.release(old)
    new = w.grant().lease                              # same owner, new token
    assert new.token == old.token + 1
    assert not w.arb.validate(old) and w.arb.heartbeat(old) is None and not w.arb.release(old).released
    assert w.arb.validate(new)


def test_a_lease_copy_with_another_owner_is_refused(w):
    lease = w.grant().lease
    impostor = Lease(**{**lease.__dict__, "owner": "someone-else"})
    assert not w.arb.validate(impostor) and not w.arb.release(impostor).released and w.arb.heartbeat(impostor) is None
    assert w.arb.validate(lease)


def test_routing_counts_on_nothing_while_the_gpu_is_on_hold(w):
    lease = w.grant().lease
    w.src.used = 11000.0
    w.arb.release(lease)                               # VRAM not back: a hold
    assert w.arb.routing_free_vram_mib() == 0          # 5303 MiB free would otherwise leave 2231 for the router
    w.src.used = 4000.0
    assert w.arb.routing_free_vram_mib() == 9231       # hold cleared by the next valid, recovered sample


def test_a_reboot_that_lands_two_seconds_after_the_saved_clock_is_still_a_reboot(tmp_path):
    """The monotonic clock alone cannot tell: the new uptime can coincide with the saved one. The boot identity can."""
    w = World(tmp_path)
    w.src.temp = 83.0
    w.arb.tick()
    w.src.temp = 70.0
    w.beat(20)
    w.boot_box[0] = 90_000                              # a different boot...
    w.clock.advance(2)                                  # ...whose uptime happens to sit 2 s past the last beat
    d = w.make().tick()
    assert not d.admit_new_heavy and d.resume_in_s == pytest.approx(120.0)


# ---- 95-3: a reboot is a reboot, whatever the new uptime ----------------------------------------------------

def test_after_a_reboot_the_dead_holders_lease_becomes_a_hold_that_settles(tmp_path):
    w = World(tmp_path)
    w.grant()
    w.alive.discard(111)                                # a real reboot: the old process is gone
    w.boot_box[0] = 90_000                              # a different boot
    w.clock.advance(5_000)
    fresh = w.make()
    r = w.grant(arb=fresh, owner="b", pid=222)
    assert r.granted and r.lease.token == 2            # the fencing token survives the reboot


def test_a_clock_step_that_looks_like_a_reboot_never_drops_a_live_holders_lease(tmp_path):
    """The boot time comes from the wall clock; an NTP step or drift must not free a GPU that is still in use."""
    w = World(tmp_path)
    lease = w.grant().lease
    w.src.used = 11000.0                                # the holder's model is loaded
    w.boot_box[0] = 10_000 + 40                         # the wall clock stepped by 40 s: "a different boot"
    fresh = w.make()
    r = w.grant(arb=fresh, owner="b", pid=222, vram=1000.0)
    assert not r.granted and "held by a" in r.detail
    assert fresh.validate(lease)
    assert fresh.release(lease).released                # the legitimate release still works and leaves its hold
    assert fresh.status()["hold"] is not None


def test_a_boot_change_forgets_the_old_monitor_stamp(tmp_path):
    """A monitor stamp from before a reboot must not make a dead monitor look alive."""
    w = World(tmp_path)
    arb = w.make(monitor_required=True, monitor_stale_s=10.0)
    arb.tick()
    w.boot_box[0] = 90_000
    w.clock.advance(3)                                  # the new uptime lands 3 s after the last stamp
    r = w.make(monitor_required=True, monitor_stale_s=10.0).request("a", "x", 1000.0, 111, peak_proven=True)
    assert not r.granted and "monitor" in r.detail


def test_a_reboot_with_a_larger_uptime_still_restarts_the_cool_down(tmp_path):
    w = World(tmp_path)
    w.src.temp = 83.0
    w.arb.tick()
    w.src.temp = 70.0
    w.beat(20)
    w.boot_box[0] = 90_000
    w.clock.advance(4_000)                              # the monotonic clock is now FAR ahead of the saved one
    fresh = w.make()
    d = fresh.tick()
    assert not d.admit_new_heavy and d.resume_in_s == pytest.approx(120.0)


def test_a_reboot_keeps_the_latch(tmp_path):
    w = World(tmp_path)
    for _ in range(2):
        w.src.temp = 83.0
        w.arb.tick()
        w.clock.advance(2)
        w.src.temp = 70.0
        w.beat(130)
    w.src.temp = 83.0
    w.arb.tick()
    assert w.arb.status()["thermal"]["state"] == "LATCHED"
    w.boot_box[0] = 90_000
    w.clock.advance(9_000)
    w.src.temp = 55.0
    assert w.make().tick().state.value == "LATCHED"


def test_the_oom_cool_off_is_capped_after_a_reboot(tmp_path):
    w = World(tmp_path)
    for _ in range(10):
        w.arb.report_oom("llama")
    w.boot_box[0] = 90_000
    w.clock.advance(100)
    r = w.grant(arb=w.make())
    assert not r.granted and r.retry_after_s <= OOM_MAX_S


# ---- 95-4: one arbiter file is one GPU ----------------------------------------------------------------------

def test_a_sample_from_another_gpu_is_refused(w):
    w.grant()
    w.src.uuid = "GPU-OTHER"
    r = w.grant(owner="b", pid=222)
    assert not r.granted and r.reasons == (REASON_TELEMETRY,) and "identity mismatch" in r.detail


def test_an_arbiter_file_refuses_to_be_opened_for_another_gpu(w):
    w.arb.tick()
    with pytest.raises(ValueError, match="one arbiter file per GPU"):
        GpuArbiter(w.path, w.src, gpu_uuid="GPU-OTHER", monitor_required=False)


def test_two_gpus_do_not_share_a_thermal_state(tmp_path):
    a, b = World(tmp_path, name="a.sqlite"), World(tmp_path, name="b.sqlite")
    a.src.temp = 83.0
    a.arb.tick()
    assert not a.grant().granted
    assert b.grant().granted                            # a hot GPU A says nothing about a cold GPU B


# ---- 95-5: a state that cannot be read is not a clean state -------------------------------------------------

@pytest.mark.parametrize("raw", ["{}", "null", "not json", '{"restricted": true}', "[1, 2]", '{"restricted": "yes"}'])
def test_unreadable_thermal_state_closes_the_gate_until_the_owner_resets(w, raw):
    w.arb.tick()
    w.sql("UPDATE gpu_state SET value=? WHERE key='thermal'", raw)
    r = w.grant()
    assert not r.granted and REASON_THERMAL in r.reasons
    w.arb.reset_thermal_latch()
    w.src.temp = 60.0
    assert not w.grant().granted                        # reset does not skip the cool-down
    w.beat(124)
    assert w.grant().granted


def test_an_unreadable_profile_closes_the_gate(w):
    w.arb.set_profile(Profile.ECO)
    w.sql("UPDATE gpu_state SET value='TURBO' WHERE key='profile'")
    r = w.grant()
    assert not r.granted and "GAMING" in r.detail


def test_the_thermal_latch_survives_a_restart(w):
    for _ in range(2):
        w.src.temp = 83.0
        w.arb.tick()
        w.clock.advance(2)
        w.src.temp = 70.0
        w.beat(130)
    w.src.temp = 83.0
    w.arb.tick()
    fresh = w.make()
    assert fresh.status()["thermal"]["state"] == "LATCHED"
    w.src.temp = 55.0
    assert not w.grant(arb=fresh).granted
    fresh.reset_thermal_latch()
    w.beat(124, arb=fresh)
    assert w.grant(arb=fresh).granted


def test_resetting_a_latch_then_cooling_reopens_and_a_no_op_reset_would_not(w):
    for _ in range(2):
        w.src.temp = 83.0
        w.arb.tick()
        w.clock.advance(2)
        w.src.temp = 70.0
        w.beat(130)
    w.src.temp = 83.0
    w.arb.tick()
    w.src.temp = 60.0
    w.beat(130)
    assert not w.grant().granted                        # latched, however cool it is
    w.arb.reset_thermal_latch()
    assert w.arb.status()["thermal"]["state"] == "RECOVERING"
    w.beat(124)
    assert w.grant().granted


# ---- 95-6: inputs that used to slip through -----------------------------------------------------------------

def test_unknown_utilisation_is_not_an_idle_gpu(w):
    w.src.util = None
    r = w.grant()
    assert not r.granted and r.reasons == (REASON_EXTERNAL,) and "unknown" in r.detail
    assert w.arb.routing_free_vram_mib() == 0


@pytest.mark.parametrize("kwargs", [dict(reserve_mib=float("nan")), dict(reserve_mib=float("inf")), dict(reserve_mib=-1.0),
                                    dict(lease_s=float("nan")), dict(lease_s=0), dict(monitor_stale_s=float("inf")),
                                    dict(isolated_cap_mib=float("nan"))])
def test_unsafe_arbiter_settings_are_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        GpuArbiter(tmp_path / "x.sqlite", Source(), **kwargs)


@pytest.mark.parametrize("vram", [float("nan"), float("inf"), 0.0, -5.0])
def test_a_vram_request_must_be_a_finite_positive_number(w, vram):
    with pytest.raises(ValueError):
        w.grant(vram=vram)


@pytest.mark.parametrize("pid", [0, -1, 2**32, 2**32 + 111])
def test_a_pid_must_be_a_real_one(w, pid):
    with pytest.raises(ValueError):
        w.grant(pid=pid)


def test_an_isolated_benchmark_has_a_ceiling(w):
    big = w.arb.request("a", "x", 6000.0, 111, peak_proven=False, isolated_benchmark=True)
    assert not big.granted and "benchmark up to 4096" in big.detail
    small = w.arb.request("a", "x", 3000.0, 111, peak_proven=False, isolated_benchmark=True)
    assert small.granted


def test_the_oom_cool_off_has_a_ceiling(w):
    waits = [w.arb.report_oom("llama") for _ in range(9)]
    assert waits[0] == 30.0 and waits[1] == 60.0 and max(waits) == OOM_MAX_S == waits[-1]


# ---- 95-8: the database is never held by a slow driver ------------------------------------------------------

def test_a_hung_driver_read_does_not_hold_the_database(tmp_path):
    clock = Clock()
    seen = {}

    class Slow(Source):
        def read(self, now_ns):
            con = sqlite3.connect(tmp_path / "gpu.sqlite", timeout=0.2)     # another process wanting the file
            try:
                con.execute("BEGIN IMMEDIATE")                              # succeeds only if the arbiter holds no transaction
                con.execute("ROLLBACK")
                seen["free"] = True
            except sqlite3.OperationalError:
                seen["free"] = False
            finally:
                con.close()
            return super().read(now_ns)

    arb = GpuArbiter(tmp_path / "gpu.sqlite", Slow(), clock_ns=clock, alive=lambda p: True, monitor_required=False)
    arb.request("a", "x", 1000.0, 111, peak_proven=True)
    assert seen["free"] is True
    for call in (arb.tick, arb.status, arb.routing_free_vram_mib):
        seen.clear()
        call()
        assert seen["free"] is True, call.__name__


# ---- the race between PROCESSES, not threads ----------------------------------------------------------------

class StaticSource:
    def read(self, now_ns):
        s = make_sample(now_ns, 55.0, uuid=FAKE_UUID, used_mib=4000.0)
        return s.__class__(**{**s.__dict__, "util_gpu_pct": 5.0})


def _race_child(db_path, index, start, out, done):
    """Stays alive until every racer has asked: a holder that has exited would (correctly) lose its lease."""
    try:
        arb = GpuArbiter(db_path, StaticSource(), monitor_required=False)
        start.wait(30)
        r = arb.request(f"p{index}", f"m{index}", 1000.0, os.getpid(), isolated_benchmark=True)
        out.put(("granted" if r.granted else "refused", index))
    except BaseException as exc:                       # a crash is a failed race, not a pass
        out.put((f"error:{type(exc).__name__}:{exc}", index))
    done.wait(60)


@pytest.mark.parametrize("round_", [1, 2])
def test_processes_racing_for_the_gpu_grant_exactly_one(tmp_path, round_):
    ctx = multiprocessing.get_context("spawn")
    start, done, out = ctx.Event(), ctx.Event(), ctx.Queue()
    db = str(tmp_path / f"race{round_}.sqlite")
    GpuArbiter(db, StaticSource(), monitor_required=False)                  # create the file before the race
    procs = [ctx.Process(target=_race_child, args=(db, i, start, out, done)) for i in range(6)]
    for p in procs:
        p.start()
    start.set()
    results = [out.get(timeout=60) for _ in procs]
    done.set()
    for p in procs:
        p.join(30)
    verdicts = [r[0] for r in results]
    assert all(v in ("granted", "refused") for v in verdicts), verdicts
    assert verdicts.count("granted") == 1, verdicts
