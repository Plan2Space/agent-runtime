"""gpu_slot: the heartbeat keeps the lease, a refusal never starts the work, release always happens."""

import os
import sqlite3
import threading
import time

import pytest

from agent_runtime.gpu.arbiter import REASON_WAIT, GpuArbiter, Profile
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.slot import GpuRefused, gpu_slot
from agent_runtime.gpu.telemetry import invalid_sample

pytestmark = pytest.mark.usefixtures("declared_peaks_count")   # peak_proven=True stands in for a recorded proof


class WallSource:
    def __init__(self, temp=55.0):
        self.temp = temp
        self.invalid = False

    def read(self, now_ns):
        if self.invalid:
            return invalid_sample(now_ns, "fake", "gone")
        return make_sample(now_ns, self.temp, uuid=FAKE_UUID, used_mib=4000.0)


class StepClock:
    """Arbiter clock that only moves when the test moves it: lease expiry no longer depends on CPU load (#102)."""

    def __init__(self):
        self.ns = 10**12

    def __call__(self):
        return self.ns


@pytest.fixture
def clock():
    return StepClock()


@pytest.fixture
def arb(tmp_path, clock):
    """Arbiter time stands still unless the test moves ``clock``: a starved heartbeat thread cannot expire the lease
    behind the test's back (#122). Tests about expiry move the clock themselves."""
    src = WallSource()
    return GpuArbiter(tmp_path / "g.sqlite", src, lease_s=0.6, monitor_required=False, hold_settle_s=0.0,
                      clock_ns=clock), src


def test_work_runs_inside_the_slot_and_the_lease_is_released(arb):
    a, _ = arb
    with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1) as slot:
        assert slot.still_valid() and a.status()["lease"]["owner"] == "me"
    assert a.status()["lease"] is None and slot.released.released


def _expires(db):
    with sqlite3.connect(db) as c:
        row = c.execute("SELECT expires_ns FROM gpu_lease").fetchone()
    c.close()
    return None if row is None else row[0]


def test_the_heartbeat_keeps_the_lease_past_its_first_expiry(tmp_path):
    clock, db = StepClock(), tmp_path / "g.sqlite"
    a = GpuArbiter(db, WallSource(), lease_s=0.6, monitor_required=False, hold_settle_s=0.0, clock_ns=clock)
    half = 300_000_000                                    # half a lease per step
    with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1) as slot:
        for _ in range(5):                                # 5 half-leases = 2.5 lease lengths of arbiter time
            clock.ns += half
            deadline = time.monotonic() + 30              # a starved thread only makes this slower, never wrong
            while _expires(db) != clock.ns + 600_000_000:   # the heartbeat renewed the lease at the new arbiter time
                assert time.monotonic() < deadline, "heartbeat never renewed the lease"
                assert not slot.lost
                time.sleep(0.01)
        assert slot.still_valid() and not slot.lost


def test_without_a_heartbeat_the_same_arbiter_time_expires_the_lease(tmp_path):
    """Control for the test above: the step clock really expires a lease nobody renews."""
    clock, db = StepClock(), tmp_path / "g.sqlite"
    a = GpuArbiter(db, WallSource(), lease_s=0.6, monitor_required=False, hold_settle_s=0.0, clock_ns=clock)
    adm = a.request("me", "llama", 4000.0, os.getpid(), peak_proven=True)
    assert adm.granted and a.validate(adm.lease)
    clock.ns += 700_000_000
    assert not a.validate(adm.lease)


def test_a_refusal_raises_and_the_body_never_runs(arb):
    a, _ = arb
    a.set_profile(Profile.GAMING)
    ran = []
    with pytest.raises(GpuRefused) as err:
        with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1):
            ran.append(1)
    assert not ran and err.value.reasons == (REASON_WAIT,)


def test_a_second_holder_is_refused_while_the_first_works(arb):
    a, _ = arb
    with gpu_slot(a, "one", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1):
        with pytest.raises(GpuRefused) as err:
            with gpu_slot(a, "two", "deepseek", 4000.0, peak_proven=True, heartbeat_s=0.1):
                pass
    assert err.value.retry_after_s is not None


def test_the_slot_is_released_when_the_work_raises(arb):
    a, _ = arb
    with pytest.raises(RuntimeError):
        with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1):
            raise RuntimeError("model crashed")
    assert a.status()["lease"] is None


def test_a_lost_lease_is_visible_to_the_work(arb):
    a, _ = arb
    with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.2) as slot:
        a.heartbeat = lambda lease: None                    # the arbiter no longer recognises this lease
        assert wait_for(lambda: slot.lost)
        assert not slot.still_valid()


def test_a_heartbeat_that_cannot_reach_the_arbiter_is_not_silent(arb):
    a, _ = arb

    def locked(_lease):
        raise sqlite3.OperationalError("database is locked")

    with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1) as slot:
        a.heartbeat = locked
        assert wait_for(lambda: slot.heartbeat_errors >= 2)
        assert not slot.lost                                # inside the lease: still hopeful, but counted
        assert wait_for(lambda: slot.lost)                  # past the lease: told to stop
        assert not slot.still_valid()


def test_the_renewed_lease_is_the_one_the_work_holds(arb, clock):
    a, _ = arb
    with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1) as slot:
        first = slot.lease.expires_ns
        clock.ns += 100_000_000                            # arbiter time moves; the next heartbeat renews from there
        assert wait_for(lambda: slot.lease.expires_ns > first)


def test_a_release_that_fails_never_hides_the_error_of_the_work(arb):
    a, _ = arb

    def broken(_lease):
        raise sqlite3.OperationalError("database is locked")

    with pytest.raises(RuntimeError, match="model crashed"):
        with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1) as slot:
            a.release = broken
            raise RuntimeError("model crashed")
    assert isinstance(slot.release_error, sqlite3.OperationalError)


def test_a_heartbeat_slower_than_a_third_of_the_lease_is_refused(arb):
    with pytest.raises(ValueError):
        with gpu_slot(arb[0], "me", "x", 1000.0, peak_proven=True, heartbeat_s=0.3):
            pass


def wait_for(predicate, seconds=30.0):                 # hang guard, not a performance claim (#122)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_advice_asks_to_stop_when_the_gpu_overheats(arb):
    a, src = arb
    with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1) as slot:
        src.temp = 83.0
        assert slot.advice().request_stop and slot.advice().request_reduce


def test_routing_gets_zero_when_it_must_not_start_anything(arb):
    a, src = arb
    assert a.routing_free_vram_mib() == 9231                # 12303 free - 2048 reserve - 1024 ECO margin
    with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1):
        assert a.routing_free_vram_mib() == 0               # a lease is held
    src.invalid = True
    assert a.routing_free_vram_mib() == 0                   # no telemetry: zero, not a guess
    src.invalid, src.temp = False, 79.0
    assert a.routing_free_vram_mib() == 0
    src.temp = 55.0
    a.reset_thermal_latch()
    a.set_profile(Profile.GAMING)
    assert a.routing_free_vram_mib() == 0


def test_the_heartbeat_thread_does_not_outlive_the_slot(arb):
    a, _ = arb
    before = {t.name for t in threading.enumerate()}
    with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1):
        pass
    assert not [t for t in threading.enumerate() if t.name.startswith("gpu-heartbeat") and t.name not in before]


def test_bad_heartbeat_interval_is_rejected(arb):
    with pytest.raises(ValueError):
        with gpu_slot(arb[0], "me", "x", 1.0, heartbeat_s=0):
            pass
    assert os.getpid() > 0


# ---- #122: CPU load must not decide these tests ------------------------------------------------------------------

def _starve(obj, name, seconds):
    """Load, made deterministic: the background thread that calls ``obj.name`` gets no CPU for ``seconds`` of real
    time (each call blocks until the pause is over), as when the machine runs several gates at once."""
    real, gate = getattr(obj, name), threading.Event()

    def blocked(*args, **kwargs):
        gate.wait()
        return real(*args, **kwargs)

    setattr(obj, name, blocked)
    time.sleep(seconds)
    gate.set()
    setattr(obj, name, real)


def test_a_starved_heartbeat_does_not_cost_the_lease_inside_the_slot(arb):
    a, _ = arb
    with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1) as slot:
        _starve(a, "heartbeat", 0.9)                       # longer than the 0.6 s lease, in real time
        assert slot.still_valid() and a.status()["lease"]["owner"] == "me"


def test_a_starved_heartbeat_does_not_turn_overheating_advice_into_a_lost_lease(arb):
    a, src = arb
    with gpu_slot(a, "me", "llama", 4000.0, peak_proven=True, heartbeat_s=0.1) as slot:
        _starve(a, "heartbeat", 0.9)
        src.temp = 83.0
        advice = slot.advice()
        assert advice.lease_valid and advice.request_stop and advice.request_reduce
