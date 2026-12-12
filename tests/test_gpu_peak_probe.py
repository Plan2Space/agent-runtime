"""Peak probe (GPU-SAFETY amendment, Fase 1 FA-08): how a model whose VRAM peak is not proven (a 14B) gets its peak
measured without an unbounded admission.

- the probe is admitted above the isolated cap ONLY on an idle GPU (nothing else in VRAM beyond the desktop), with
  every other admission rule intact (thermal, telemetry, profile, lease, hold, free VRAM minus reserve and margin);
- the meter samples NVML under the same lease, aborts and unloads (keep_alive 0) the moment the measured delta crosses
  the declared ceiling, on lost telemetry and on overtime, and never touches a thermal or power setting;
- the record carries model, digest, num_ctx, workload, baseline, peak, ceiling, duration and verdict; only a PROVEN
  record is returned as a proven peak.
"""

import pytest

from agent_runtime.gpu.arbiter import REASON_EXTERNAL, REASON_MEMORY, GpuArbiter
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.peak import PeakMeter, Verdict
from agent_runtime.gpu.policy import REASON_THERMAL
from agent_runtime.gpu.telemetry import NS_PER_S, invalid_sample


class Clock:
    def __init__(self):
        self.ns = 1_000 * NS_PER_S

    def __call__(self):
        return self.ns

    def advance(self, seconds):
        self.ns += int(seconds * NS_PER_S)


class Source:
    """One mutable reading: total 16303 MiB. Idle desktop = 2300 MiB used."""

    def __init__(self):
        self.temp, self.used, self.util = 45.0, 2300.0, 3.0
        self.invalid = False

    def read(self, now_ns):
        if self.invalid:
            return invalid_sample(now_ns, "fake", "driver gone")
        s = make_sample(now_ns, self.temp, uuid=FAKE_UUID, used_mib=self.used)
        return s.__class__(**{**s.__dict__, "util_gpu_pct": self.util})


@pytest.fixture
def world(tmp_path):
    clock, src, events = Clock(), Source(), []
    arb = GpuArbiter(tmp_path / "gpu.sqlite", src, clock_ns=clock, lease_s=30, alive=lambda pid: pid == 111,
                     on_event=lambda name, data: events.append((name, data)), monitor_required=False, hold_settle_s=0.0)
    return arb, src, clock, events


def probe(arb, vram=10000.0, **kw):                                         # <= 14003 free - 2048 - 1024 (ECO)
    return arb.request("f1a-peak", "ollama+sketchup", vram, 111, peak_probe=True, **kw)


# ------------------------------------------------------------------------------------------------ admission
def test_a_peak_probe_is_admitted_above_the_isolated_cap_on_an_idle_gpu(world):
    arb, _, _, events = world
    adm = probe(arb)
    assert adm.granted, adm.detail
    granted = [d for n, d in events if n == "GPU_LEASE_GRANTED"][-1]
    assert granted["peak_probe"] is True and granted["isolated_benchmark"] is False


def test_an_unproven_peak_without_a_probe_is_still_capped(world):
    arb, _, _, _ = world
    adm = arb.request("f1a-peak", "ollama+sketchup", 11000.0, 111, peak_proven=False, isolated_benchmark=True)
    assert not adm.granted and REASON_MEMORY in adm.reasons


def test_a_peak_probe_is_refused_when_something_else_is_already_in_vram(world):
    arb, src, _, _ = world
    src.used = 6500.0                                                     # someone else's model resident, no lease
    adm = probe(arb, vram=7000.0)
    assert not adm.granted and REASON_MEMORY in adm.reasons and "idle" in adm.detail


def test_a_peak_probe_is_refused_when_the_gpu_is_busy(world):
    arb, src, _, _ = world
    src.util = 95.0
    adm = probe(arb)
    assert not adm.granted and REASON_EXTERNAL in adm.reasons


def test_a_peak_probe_obeys_the_thermal_policy(world):
    arb, src, _, _ = world
    src.temp = 85.0
    adm = probe(arb)
    assert not adm.granted and REASON_THERMAL in adm.reasons


def test_a_peak_probe_never_asks_more_than_free_minus_reserve_and_margin(world):
    arb, _, _, _ = world
    adm = probe(arb, vram=13500.0)                                       # 14003 free - 2048 reserve - 1024 margin
    assert not adm.granted and REASON_MEMORY in adm.reasons


# ------------------------------------------------------------------------------------------------ meter
def meter(src, clock, unloads, **kw):
    args = {"model": "qwen3:14b", "digest": "bdbd181c" + "0" * 56, "num_ctx": 8192, "workload": "ollama+sketchup",
            "ceiling_mib": 9000.0, "baseline_mib": 2300.0, "max_s": 600.0}
    args.update(kw)
    return PeakMeter(src, clock, unload=lambda: unloads.append(1) or True, **args)


def test_the_meter_records_a_proven_peak_with_model_digest_ctx_and_duration(world):
    _, src, clock, _ = world
    unloads = []
    m = meter(src, clock, unloads)
    for used in (4000.0, 9800.0, 10900.0, 8000.0):
        src.used = used
        assert m.observe() is True
        clock.advance(0.5)
    rec = m.finish()
    assert rec.verdict is Verdict.PROVEN and rec.peak_mib == 10900.0 and rec.peak_delta_mib == 8600.0
    assert (rec.model, rec.num_ctx, rec.workload, rec.ceiling_mib) == ("qwen3:14b", 8192, "ollama+sketchup", 9000.0)
    assert rec.digest.startswith("bdbd181c") and rec.duration_s == pytest.approx(2.0) and rec.samples == 4
    assert unloads == []                                                  # a clean probe unloads in the caller's finally


def test_the_meter_aborts_and_unloads_once_when_the_ceiling_is_crossed(world):
    _, src, clock, _ = world
    unloads = []
    m = meter(src, clock, unloads)
    src.used = 11400.0                                                    # +9100 over the 2300 baseline > 9000
    assert m.observe() is False
    assert m.observe() is False                                           # stays aborted, unloads only once
    rec = m.finish()
    assert rec.verdict is Verdict.ABORTED_OVER_CEILING and unloads == [1] and rec.peak_delta_mib == 9100.0


def test_the_meter_aborts_on_lost_telemetry(world):
    _, src, clock, _ = world
    unloads = []
    m = meter(src, clock, unloads)
    src.invalid = True
    assert m.observe() is False
    assert m.finish().verdict is Verdict.ABORTED_TELEMETRY and unloads == [1]


def test_the_meter_aborts_on_overtime(world):
    _, src, clock, _ = world
    unloads = []
    m = meter(src, clock, unloads, max_s=10.0)
    src.used = 5000.0
    assert m.observe() is True
    clock.advance(11.0)
    assert m.observe() is False
    assert m.finish().verdict is Verdict.ABORTED_TIMEOUT and unloads == [1]


def test_the_meter_has_no_thermal_or_power_control():
    forbidden = ("power_limit", "set_power", "clock", "fan", "persistence", "nvmlDeviceSet")
    names = [n for n in dir(PeakMeter) if not n.startswith("__")]
    assert not [n for n in names if any(f in n.lower() for f in forbidden)]


# ------------------------------------------------------------------------------------------------ record
def test_only_a_proven_record_is_a_proven_peak(world):
    arb, src, clock, _ = world
    m = meter(src, clock, [])
    src.used = 10000.0
    m.observe()
    arb.record_peak(m.finish())
    bad = meter(src, clock, [], num_ctx=16384)
    src.used = 12000.0
    bad.observe()
    arb.record_peak(bad.finish())
    assert arb.proven_peak("qwen3:14b", "bdbd181c" + "0" * 56, 8192, "ollama+sketchup") == 7700.0
    assert arb.proven_peak("qwen3:14b", "bdbd181c" + "0" * 56, 16384, "ollama+sketchup") is None
    assert arb.proven_peak("qwen3:14b", "other-digest", 8192, "ollama+sketchup") is None
