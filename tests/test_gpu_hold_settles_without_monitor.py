"""#126: a "lease released" hold settles without any external monitor, by its own VRAM rule, never by clear_hold."""

import time

from agent_runtime.gpu.arbiter import GpuArbiter
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.slot import GpuRefused, gpu_slot

BASELINE_MIB = 4000.0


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


def make(tmp_path):
    src = CountingSource()
    arb = GpuArbiter(tmp_path / "g.sqlite", src, hold_settle_s=0.2)
    arb.tick()                                       # one beat, so the first lease can be granted; no monitor runs
    return arb, src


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
    arb, _ = make(tmp_path)
    arb.release(arb.request("dead", "llama", 1000.0, 111, peak_proven=True).lease)     # nothing of the owner keeps running
    arb_waiter = GpuArbiter(arb.path, CountingSource(), hold_settle_s=0.2)
    try:
        with gpu_slot(arb_waiter, "other", "llama", 1000.0, peak_proven=True):
            raise AssertionError("granted over a hold that nothing has measured")
    except GpuRefused:
        pass
    assert wait_for(lambda: hold_of(arb_waiter) is None)
    with gpu_slot(arb_waiter, "other", "llama", 1000.0, peak_proven=True):
        pass


def test_a_hold_that_somebody_else_is_sampling_is_not_sampled_twice(tmp_path):
    arb, src = make(tmp_path)
    arb.release(arb.request("me", "llama", 1000.0, 111, peak_proven=True).lease)
    arb.tick()
    reads = src.reads
    assert arb.sample_if_held(unless_beaten_within_s=60.0) is True and src.reads == reads
