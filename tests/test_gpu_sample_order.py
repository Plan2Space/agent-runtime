"""A reading is taken before its transaction, so another reader (the monitor, the hold sampler, another process) can
take a newer one and commit first. That is not broken telemetry: the arbiter reads again. A source that keeps
returning old readings is still refused."""

import pytest

from agent_runtime.gpu.arbiter import GpuArbiter
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.telemetry import invalid_sample

pytestmark = pytest.mark.usefixtures("declared_peaks_count")


class Clock:
    def __init__(self):
        self.ns = 10**12

    def __call__(self):
        self.ns += 1_000_000
        return self.ns


class Source:
    """``overtake`` runs once, between this reading being taken and being evaluated."""
    overtake = None
    stuck_ns = None

    def read(self, now_ns):
        taken, self.overtake, run = self.stuck_ns or now_ns, None, self.overtake
        if run:
            run()
        return make_sample(taken, 55.0, uuid=FAKE_UUID, used_mib=4000.0)


@pytest.fixture
def made(tmp_path):
    clock, mine, other = Clock(), Source(), Source()
    db = tmp_path / "g.sqlite"
    kw = dict(monitor_required=False, hold_settle_s=0.0, clock_ns=clock)
    return GpuArbiter(db, mine, **kw), mine, GpuArbiter(db, other, **kw)


def test_a_newer_reading_committed_first_does_not_refuse_the_request(made):
    a, source, other = made
    source.overtake = other.tick
    admission = a.request("me", "llama", 4000.0, 1234, peak_proven=True)
    assert admission.granted, admission.detail


def test_a_source_that_keeps_returning_an_old_reading_is_still_refused(made):
    a, source, other = made
    source.stuck_ns = 10**12
    other.tick()
    admission = a.request("me", "llama", 4000.0, 1234, peak_proven=True)
    assert not admission.granted and "out-of-order" in admission.detail


def test_a_failed_reading_is_evaluated_even_when_overtaken(made):
    a, source, other = made

    def fails_after_being_overtaken(now_ns):
        other.tick()
        del source.read                                     # only this reading fails
        return invalid_sample(now_ns - 500_000_000, "fake", "gone")

    source.read = fails_after_being_overtaken
    admission = a.request("me", "llama", 4000.0, 1234, peak_proven=True)
    assert not admission.granted and "invalid sample" in admission.detail
