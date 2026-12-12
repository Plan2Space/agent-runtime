"""A hold written in an earlier boot carries a monotonic stamp from that boot. After a reboot the clock starts again
from about zero, so the stamp is in the future and no reading could ever be "taken after the hold began": the GPU
stayed on hold until the new boot's clock caught up (hours). Every database here is a temporary file."""

import sqlite3

import pytest

from agent_runtime.gpu.arbiter import REASON_MEMORY, GpuArbiter
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.telemetry import NS_PER_S

OLD_BOOT, NEW_BOOT = 10_000, 90_000          # wall-clock seconds of each boot, far beyond the tolerance
SETTLE_S = 20.0

pytestmark = pytest.mark.usefixtures("declared_peaks_count")   # peak_proven=True stands in for a recorded proof


class Clock:
    def __init__(self, seconds):
        self.ns = int(seconds * NS_PER_S)

    def __call__(self):
        return self.ns

    def advance(self, seconds):
        self.ns += int(seconds * NS_PER_S)


class Source:
    def __init__(self):
        self.used = 4000.0

    def read(self, now_ns):
        return make_sample(now_ns, 55.0, uuid=FAKE_UUID, used_mib=self.used)


class Host:
    """One machine: the database file outlives the arbiter process, the clock and the boot stamp do not."""

    def __init__(self, tmp_path, seconds=60_000, boot=OLD_BOOT):
        self.path = tmp_path / "gpu.sqlite"
        self.src = Source()
        self.boot(seconds, boot)

    def boot(self, seconds, boot):
        self.clock = Clock(seconds)
        self.arb = GpuArbiter(self.path, self.src, clock_ns=self.clock, alive=lambda p: p in {111, 222},
                              start_time=lambda p: None, monitor_required=False, lease_s=30,
                              hold_settle_s=SETTLE_S, boot=lambda: boot)

    def grant(self, owner="b", pid=222, vram=1000.0):
        return self.arb.request(owner, "llama", vram, pid, peak_proven=True)

    def beat(self, seconds, every=2.0):
        for _ in range(int(seconds / every)):
            self.arb.tick()
            self.clock.advance(every)

    def hold_row(self):
        con = sqlite3.connect(self.path)
        try:
            return con.execute("SELECT since_ns, recovered_since_ns, last_ok_ns FROM gpu_hold").fetchone()
        finally:
            con.close()

    def leave_a_hold(self):
        """A job ends with its VRAM still taken: the hold begins at the current clock."""
        lease = self.grant(owner="a", pid=111, vram=2000.0).lease
        self.src.used = 11000.0
        self.arb.release(lease)
        self.clock.advance(1)
        return self.hold_row()[0]


def test_a_hold_from_an_earlier_boot_settles_on_the_new_clock(tmp_path):
    host = Host(tmp_path)
    old_since = host.leave_a_hold()
    host.boot(5, NEW_BOOT)                              # reboot: the monotonic clock restarts near zero
    host.src.used = 4000.0                              # the VRAM is back to what it was before the job
    assert old_since > host.clock()
    host.beat(26)
    assert host.grant().granted


def test_a_hold_from_an_earlier_boot_still_waits_the_full_settle_time(tmp_path):
    host = Host(tmp_path)
    host.leave_a_hold()
    host.boot(5, NEW_BOOT)
    host.src.used = 4000.0
    first = host.grant()
    assert not first.granted and first.reasons == (REASON_MEMORY,)
    host.beat(16)
    assert not host.grant().granted                     # 16 s of 20
    host.beat(10)
    assert host.grant().granted


def test_a_hold_from_an_earlier_boot_is_not_lifted_while_the_vram_stays_high(tmp_path):
    host = Host(tmp_path)
    host.leave_a_hold()
    host.boot(5, NEW_BOOT)                              # VRAM still 11000 MiB: above the baseline
    host.beat(60)
    assert not host.grant().granted
    assert host.arb.status()["hold"] is not None


def test_the_hold_from_an_earlier_boot_is_restamped_to_the_new_clock(tmp_path):
    host = Host(tmp_path)
    old_since = host.leave_a_hold()
    host.boot(5, NEW_BOOT)
    host.src.used = 4000.0
    now = host.clock()
    host.arb.tick()
    since, recovered, last_ok = host.hold_row()
    assert since == now                                 # "now" of the first reading after the reboot, not the old stamp
    assert recovered in (None, since) and last_ok in (None, since)   # nothing measured before the restamp counts
    assert host.arb.status()["hold"]["since_ns"] == since != old_since


def test_clearing_with_the_stamp_from_before_the_reboot_clears_nothing(tmp_path):
    host = Host(tmp_path)
    old_since = host.leave_a_hold()
    host.boot(5, NEW_BOOT)
    host.arb.tick()
    assert host.arb.clear_hold("a", old_since) == 0     # a stale acknowledgement names a hold that no longer exists
    shown = host.arb.status()["hold"]
    assert host.arb.clear_hold(shown["owner"], shown["since_ns"]) == 1


@pytest.mark.parametrize("after_s", [0.0, 3.0])
def test_a_hold_of_the_current_boot_keeps_its_stamp_and_its_timing(tmp_path, after_s):
    host = Host(tmp_path)
    since = host.leave_a_hold()
    host.clock.advance(after_s)
    host.src.used = 4000.0
    assert since <= host.clock()
    first = host.grant()
    assert not first.granted and "must stay back" in first.detail
    host.beat(16)
    assert host.hold_row()[0] == since                  # never restamped in the same boot
    assert not host.grant().granted
    host.beat(10)
    assert host.grant().granted

