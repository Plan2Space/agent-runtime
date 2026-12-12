"""#126: a "lease released" hold settles without any external monitor, by its own VRAM rule, never by clear_hold."""

import threading
import time

import pytest

from agent_runtime.gpu.arbiter import REASON_TELEMETRY, GpuArbiter
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.slot import GpuRefused, gpu_slot

BASELINE_MIB = 4000.0
pytestmark = pytest.mark.usefixtures("declared_peaks_count")   # peak_proven=True stands in for a recorded proof


class CountingSource:
    def __init__(self):
        self.used = BASELINE_MIB
        self.reads = 0

    def read(self, now_ns):
        self.reads += 1
        return make_sample(now_ns, 55.0, uuid=FAKE_UUID, used_mib=self.used)


def wait_for(predicate, seconds=60.0):               # hang guard, not a performance claim
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


class SkippingClock:
    """Real monotonic time plus what the test skips: the monitor stamp goes stale without waiting for it."""

    def __init__(self):
        self.skipped = 0

    def __call__(self):
        return time.monotonic_ns() + self.skipped

    def monitor_goes_quiet(self):
        self.skipped += 60 * 10**9


def make(tmp_path, clock=time.monotonic_ns):
    src = CountingSource()
    arb = GpuArbiter(tmp_path / "g.sqlite", src, hold_settle_s=0.2, clock_ns=clock)
    arb.tick()                                       # one beat, so the first lease can be granted; no monitor runs
    return arb, src


def ask(arb):
    return arb.request("next", "llama", 1000.0, 111, peak_proven=True)


def samplers_of(arb):
    return [th for th in threading.enumerate() if th.name.startswith("gpu-hold-sampler") and str(arb.path) in th.name]


def hold_of(arb):
    return arb.status()["hold"]


def test_the_released_hold_settles_with_no_monitor(tmp_path):
    arb, _ = make(tmp_path)
    with gpu_slot(arb, "me", "llama", 1000.0, peak_proven=True):
        pass
    assert wait_for(lambda: hold_of(arb) is None)


def test_the_hold_does_not_settle_while_the_vram_is_not_back(tmp_path):
    arb, src = make(tmp_path)
    with gpu_slot(arb, "me", "llama", 1000.0, peak_proven=True):
        src.used = BASELINE_MIB + 2000.0             # the job leaves its VRAM behind
    after_release = src.reads
    assert wait_for(lambda: src.reads >= after_release + 3)          # someone is sampling
    assert hold_of(arb)["why"] == "lease released"
    src.used = BASELINE_MIB
    assert wait_for(lambda: hold_of(arb) is None)


def test_a_waiter_settles_the_hold_of_an_owner_that_is_gone(tmp_path):
    clock = SkippingClock()
    arb, _ = make(tmp_path, clock)
    arb.release(arb.request("dead", "llama", 1000.0, 111, peak_proven=True).lease)     # nothing of the owner keeps running
    clock.monitor_goes_quiet()
    arb_waiter = GpuArbiter(arb.path, CountingSource(), hold_settle_s=0.2, clock_ns=clock)
    try:
        with gpu_slot(arb_waiter, "other", "llama", 1000.0, peak_proven=True):
            raise AssertionError("granted over a hold that nothing has measured")
    except GpuRefused:
        pass
    assert wait_for(lambda: hold_of(arb_waiter) is None)
    arb_waiter.tick()                                # a real monitor beat: only now is work admitted
    assert ask(arb_waiter).granted


def test_the_sampler_settles_the_hold_but_is_not_a_monitor(tmp_path):
    clock = SkippingClock()
    arb, _ = make(tmp_path, clock)
    with gpu_slot(arb, "me", "llama", 1000.0, peak_proven=True):
        clock.monitor_goes_quiet()                   # the monitor died with the job still running
    assert wait_for(lambda: hold_of(arb) is None)
    refused = ask(arb)
    assert not refused.granted and refused.reasons == (REASON_TELEMETRY,) and "monitor" in refused.detail


def test_one_sampler_per_arbiter_file(tmp_path):
    arb, src = make(tmp_path)
    with gpu_slot(arb, "me", "llama", 1000.0, peak_proven=True):
        src.used = BASELINE_MIB + 2000.0             # keeps the hold, so the sampler stays
    for _ in range(5):
        other = CountingSource()
        other.used = src.used
        try:
            with gpu_slot(GpuArbiter(arb.path, other, hold_settle_s=0.2), "w", "llama", 1000.0, peak_proven=True):
                pass
        except GpuRefused:
            pass
    assert len(samplers_of(arb)) == 1
    src.used = BASELINE_MIB
    assert wait_for(lambda: not samplers_of(arb))


def test_two_samplers_do_not_read_for_the_same_hold(tmp_path):
    clock = SkippingClock()
    arb, src = make(tmp_path, clock)
    arb.release(arb.request("me", "llama", 1000.0, 111, peak_proven=True).lease)
    clock.monitor_goes_quiet()
    src.used = BASELINE_MIB + 2000.0
    assert arb.sample_if_held(unless_beaten_within_s=30.0) is True
    reads = src.reads
    assert arb.sample_if_held(unless_beaten_within_s=30.0) is True and src.reads == reads


def test_a_hold_that_somebody_else_is_sampling_is_not_sampled_twice(tmp_path):
    arb, src = make(tmp_path)
    arb.release(arb.request("me", "llama", 1000.0, 111, peak_proven=True).lease)
    arb.tick()
    reads = src.reads
    assert arb.sample_if_held(unless_beaten_within_s=60.0) is True and src.reads == reads
