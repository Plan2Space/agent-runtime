"""Peak probe (GPU-SAFETY amendment GPU-R17, Fase 1 FA-08): how a model whose VRAM peak is not proven (a 14B) gets its
peak measured without an unbounded admission, and without a probe that measured nothing passing as a proven peak.

- admission: a probe needs a NAMED approval for exactly its key (model, digest, num_ctx, workload hash, driver, Ollama
  version, flash-attn, KV type, num_parallel, num_batch), checked by the arbiter, with attempts and a cooldown; on top
  of that, an idle GPU and every other admission rule;
- the meter: baseline before AND after the load, load confirmed by /api/ps, workload completed, minimum samples, a
  positive delta; anything else is FAILED, INVALID or OOM, never PROVEN. It aborts (cancel -> unload) over the
  ceiling, on lost telemetry or a sample gap (also from an independent watchdog), on overtime, at 78 C or when the
  arbiter advises stop, and has no thermal or power control of its own;
- the record: written only under the live probe lease of that key (fencing), append-only (triggers), with the R13
  fields; a proven peak needs 3 PROVEN repetitions of the same key, is the largest of them, and expires.
"""

import re
from pathlib import Path

import pytest

from agent_runtime.gpu.arbiter import REASON_EXTERNAL, REASON_MEMORY, REASON_PROBE, GpuArbiter
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.peak import MAX_PROBE_S, PeakMeter, ProbeKey, Verdict
from agent_runtime.gpu.policy import REASON_THERMAL
from agent_runtime.gpu.telemetry import NS_PER_S, invalid_sample

pytestmark = pytest.mark.usefixtures("declared_peaks_count")   # peak_proven=True stands in for a recorded proof

APPROVAL = "APROVADO HIGH " + "a" * 40


class Clock:
    """Monotonic clock plus a wall clock that keeps running across a simulated reboot (monotonic back to ~0)."""

    def __init__(self):
        self.ns = 1_000 * NS_PER_S
        self.wall_offset = 1_765_500_000 * NS_PER_S

    def __call__(self):
        return self.ns

    def wall(self):
        return self.wall_offset + self.ns

    def advance(self, seconds):
        self.ns += int(seconds * NS_PER_S)

    def reboot(self, down_s=60.0):
        self.wall_offset += self.ns + int(down_s * NS_PER_S) - 5 * NS_PER_S
        self.ns = 5 * NS_PER_S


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


def key(**kw) -> ProbeKey:
    args = {"model": "qwen3:14b", "digest": "bdbd181c" + "0" * 56, "num_ctx": 4096, "workload_sha256": "c" * 64,
            "driver": "610.88", "ollama_version": "0.13.0", "flash_attn": False, "kv_cache_type": "f16",
            "num_parallel": 1, "num_batch": 512}
    args.update(kw)
    return ProbeKey(**args)


@pytest.fixture
def world(tmp_path):
    clock, src, events = Clock(), Source(), []
    arb = GpuArbiter(tmp_path / "gpu.sqlite", src, clock_ns=clock, wall_ns=clock.wall, lease_s=30,
                     alive=lambda pid: pid == 111, on_event=lambda name, data: events.append((name, data)),
                     monitor_required=False, hold_settle_s=0.0, boot=lambda: None)
    return arb, src, clock, events


def probe(arb, vram=10000.0, k=None, **kw):                                 # <= 14003 free - 2048 - 1024 (ECO)
    return arb.request("f1a-peak", "ollama-inference", vram, 111, peak_probe=k or key(), **kw)


def approve(arb, k=None, ref=APPROVAL, **kw):
    arb.approve_probe(k or key(), approval_ref=ref, approved_by="felipe", **kw)


# ------------------------------------------------------------------------------------------------ admission
def test_a_peak_probe_is_admitted_above_the_isolated_cap_on_an_idle_gpu_with_its_approval(world):
    arb, _, _, events = world
    approve(arb)
    adm = probe(arb)
    assert adm.granted, adm.detail
    granted = [d for n, d in events if n == "GPU_LEASE_GRANTED"][-1]
    assert granted["peak_probe"] == key().id() and granted["isolated_benchmark"] is False


def test_a_peak_probe_without_a_named_approval_for_its_exact_key_is_refused(world):
    arb, _, _, _ = world
    adm = probe(arb)
    assert not adm.granted and REASON_PROBE in adm.reasons and "approval" in adm.detail
    approve(arb, key(num_ctx=8192))                                       # approval for another key
    adm = probe(arb)
    assert not adm.granted and REASON_PROBE in adm.reasons


def test_an_approval_must_name_a_high_approval_on_a_sha40(world):
    arb, _, _, _ = world
    for ref in ("ok", "APROVADO MEDIUM " + "a" * 40, "APROVADO HIGH abc"):
        with pytest.raises(ValueError):
            arb.approve_probe(key(), approval_ref=ref, approved_by="felipe")
    with pytest.raises(ValueError):
        arb.approve_probe(key(), approval_ref=APPROVAL, approved_by="")


def test_a_peak_probe_obeys_its_cooldown_and_attempt_limit(world):
    arb, _, clock, _ = world
    approve(arb, max_attempts=2, cooldown_s=900)
    first = probe(arb)
    assert first.granted
    arb.release(first.lease)
    clock.advance(60)
    again = probe(arb)
    assert not again.granted and REASON_PROBE in again.reasons and again.retry_after_s == pytest.approx(840)
    clock.advance(900)
    second = probe(arb)
    assert second.granted, second.detail
    arb.release(second.lease)
    clock.advance(1000)
    third = probe(arb)
    assert not third.granted and "2 attempts" in third.detail


def test_an_unproven_peak_without_a_probe_is_still_capped(world):
    arb, _, _, _ = world
    adm = arb.request("f1a-peak", "ollama-inference", 11000.0, 111, peak_proven=False, isolated_benchmark=True)
    assert not adm.granted and REASON_MEMORY in adm.reasons


def test_a_peak_probe_is_refused_when_something_else_is_already_in_vram(world):
    arb, src, _, _ = world
    approve(arb)
    src.used = 6500.0                                                     # someone else's model resident, no lease
    adm = probe(arb, vram=7000.0)
    assert not adm.granted and REASON_MEMORY in adm.reasons and "idle" in adm.detail


def test_a_busy_desktop_of_3400_mib_is_still_idle_enough_and_above_4096_is_not(world):
    arb, src, _, _ = world
    approve(arb, cooldown_s=0)
    src.used = 4097.0
    adm = probe(arb, vram=7000.0)
    assert not adm.granted and REASON_MEMORY in adm.reasons and "4096 MiB (reserve + 2048)" in adm.detail
    src.used = 3400.0
    adm = probe(arb, vram=7000.0)
    assert adm.granted, adm.detail


def test_the_idle_slack_of_one_probe_can_be_raised_up_to_the_fixed_maximum(world):
    arb, src, _, _ = world
    approve(arb)
    src.used = 5121.0
    adm = probe(arb, vram=7000.0, idle_slack_mib=3072.0)
    assert not adm.granted and "5120 MiB (reserve + 3072)" in adm.detail
    src.used = 5120.0
    adm = probe(arb, vram=7000.0, idle_slack_mib=3072)
    assert adm.granted, adm.detail


@pytest.mark.parametrize("bad", [-1.0, 3072.5, 1e9, float("nan"), float("inf"), True, "2048"])
def test_an_idle_slack_outside_the_limits_is_rejected(world, bad):
    arb, _, _, _ = world
    approve(arb)
    with pytest.raises(ValueError, match="idle_slack_mib"):
        probe(arb, idle_slack_mib=bad)


def test_the_idle_slack_only_applies_to_a_probe(world):
    arb, _, _, _ = world
    with pytest.raises(ValueError, match="peak probe"):
        arb.request("x", "ollama-inference", 1000.0, 111, isolated_benchmark=True, idle_slack_mib=3000.0)


def test_the_probe_key_id_does_not_change():
    assert key().id() == "8c838414bb083702fd98ff464ad0154e14553bd4cd12708dc1cf379446d81fe9"


def test_a_peak_probe_is_refused_when_the_gpu_is_busy(world):
    arb, src, _, _ = world
    approve(arb)
    src.util = 95.0
    adm = probe(arb)
    assert not adm.granted and REASON_EXTERNAL in adm.reasons


def test_a_peak_probe_obeys_the_thermal_policy(world):
    arb, src, _, _ = world
    approve(arb)
    src.temp = 85.0
    adm = probe(arb)
    assert not adm.granted and REASON_THERMAL in adm.reasons


def test_a_peak_probe_never_asks_more_than_free_minus_reserve_and_margin(world):
    arb, _, _, _ = world
    approve(arb)
    adm = probe(arb, vram=13500.0)                                       # 14003 free - 2048 reserve - 1024 margin
    assert not adm.granted and REASON_MEMORY in adm.reasons


# ------------------------------------------------------------------------------------------------ meter
class Calls:
    def __init__(self):
        self.log = []

    def cancel(self):
        self.log.append("cancel")
        return True

    def unload(self):
        self.log.append("unload")
        return True


PS_OK = [{"name": "qwen3:14b", "digest": "bdbd181c" + "0" * 56, "context_length": 4096, "size": 2**30, "size_vram": 2**30}]


def meter(src, clock, calls=None, advise=None, **kw):
    calls = calls or Calls()
    args = {"ceiling_mib": 9000.0, "max_s": 300.0}
    args.update(kw)
    return PeakMeter(src, clock, key(), cancel=calls.cancel, unload=calls.unload, advise=advise, **args)


def base(m, src, clock, used=2300.0, n=5, post=False):
    for _ in range(n):
        src.used = used
        assert (m.observe_post() if post else m.observe_base()) is True
        clock.advance(0.5)


def load(m, src, clock, values):
    for used in values:
        src.used = used
        if not m.observe():
            return False
        clock.advance(0.5)
    return True


def clean_probe(src, clock, peak=10900.0, post=2300.0, calls=None):
    m = meter(src, clock, calls)
    base(m, src, clock)
    m.start_load()
    assert m.confirm_loaded(PS_OK)
    assert load(m, src, clock, [4000.0] * 4 + [9800.0, peak, 8000.0] + [6000.0] * 4)
    m.workload_done()
    m.stop()
    base(m, src, clock, used=post, post=True)
    return m.finish()


def test_a_clean_probe_is_proven_with_the_delta_over_the_lowest_baseline(world):
    _, src, clock, _ = world
    calls = Calls()
    rec = clean_probe(src, clock, calls=calls)
    assert rec.verdict is Verdict.PROVEN, rec.detail
    assert rec.peak_mib == 10900.0 and rec.peak_delta_mib == 8600.0 and rec.samples == 11
    assert rec.vram_recovered is True and calls.log == ["unload"]         # a clean end unloads, nothing to cancel
    assert rec.key == key() and rec.max_step_mib == pytest.approx(5800.0)


def test_post_baseline_lower_than_pre_raises_the_delta(world):
    _, src, clock, _ = world
    rec = clean_probe(src, clock, post=2000.0)                            # the desktop gave memory back meanwhile
    assert rec.verdict is Verdict.PROVEN and rec.peak_delta_mib == 8900.0


def test_a_probe_with_no_load_samples_is_failed_not_proven(world):
    _, src, clock, _ = world
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    m.confirm_loaded(PS_OK)
    m.workload_done()
    m.stop()
    base(m, src, clock, post=True)
    rec = m.finish()
    assert rec.verdict is Verdict.FAILED and "samples" in rec.detail


def test_a_probe_whose_model_load_was_not_confirmed_is_failed(world):
    _, src, clock, _ = world
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    assert m.confirm_loaded([]) is False
    assert m.finish().verdict is Verdict.FAILED


def test_a_probe_with_another_digest_or_context_loaded_is_failed(world):
    _, src, clock, _ = world
    for ps in ([{**PS_OK[0], "digest": "f" * 64}], [{**PS_OK[0], "context_length": 2048}]):
        m = meter(src, clock)
        base(m, src, clock)
        m.start_load()
        assert m.confirm_loaded(ps) is False
        rec = m.finish()
        assert rec.verdict is Verdict.FAILED and "/api/ps" in rec.detail


def test_a_probe_whose_workload_did_not_complete_is_failed(world):
    _, src, clock, _ = world
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    m.confirm_loaded(PS_OK)
    load(m, src, clock, [9000.0] * 12)
    m.stop()
    base(m, src, clock, post=True)
    rec = m.finish()
    assert rec.verdict is Verdict.FAILED and "workload" in rec.detail


def test_a_probe_with_a_non_positive_delta_is_failed(world):
    _, src, clock, _ = world
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    m.confirm_loaded(PS_OK)
    assert load(m, src, clock, [2300.0] * 12)                             # /api/ps said loaded, VRAM never moved
    m.workload_done()
    m.stop()
    base(m, src, clock, post=True)
    rec = m.finish()
    assert rec.verdict is Verdict.FAILED and "non-positive" in rec.detail


def test_vram_that_does_not_come_back_after_the_load_invalidates_the_probe(world):
    _, src, clock, _ = world
    rec = clean_probe(src, clock, post=3400.0)                             # > 512 MiB over the pre baseline
    assert rec.verdict is Verdict.INVALID and rec.vram_recovered is False


def test_vram_below_the_baseline_during_the_load_aborts_as_invalid(world):
    _, src, clock, _ = world
    calls = Calls()
    m = meter(src, clock, calls)
    base(m, src, clock)
    m.start_load()
    m.confirm_loaded(PS_OK)
    assert load(m, src, clock, [5000.0, 1500.0]) is False                   # something else released memory
    assert m.finish().verdict is Verdict.INVALID and calls.log == ["cancel", "unload"]


def test_an_unsteady_pre_baseline_is_invalid(world):
    _, src, clock, _ = world
    m = meter(src, clock)
    for used in (2300.0, 2300.0, 3100.0, 2300.0, 2300.0):
        src.used = used
        m.observe_base()
        clock.advance(0.5)
    with pytest.raises(RuntimeError):
        m.start_load()
    assert m.finish().verdict is Verdict.INVALID


def test_an_oom_is_its_own_verdict(world):
    _, src, clock, _ = world
    calls = Calls()
    m = meter(src, clock, calls)
    base(m, src, clock)
    m.start_load()
    m.confirm_loaded(PS_OK)
    m.oom("CUDA error: out of memory")
    assert m.finish().verdict is Verdict.OOM and calls.log == ["cancel", "unload"]


def test_the_meter_aborts_cancel_then_unload_when_the_ceiling_is_crossed(world):
    _, src, clock, _ = world
    calls = Calls()
    m = meter(src, clock, calls)
    base(m, src, clock)
    m.start_load()
    assert load(m, src, clock, [11400.0]) is False                         # +9100 over the 2300 baseline > 9000
    assert m.observe() is False                                           # stays aborted, cancels/unloads only once
    rec = m.finish()
    assert rec.verdict is Verdict.ABORTED_OVER_CEILING and calls.log == ["cancel", "unload"]


def test_the_meter_aborts_on_lost_telemetry(world):
    _, src, clock, _ = world
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    src.invalid = True
    assert m.observe() is False
    assert m.finish().verdict is Verdict.ABORTED_TELEMETRY


def test_a_gap_between_samples_aborts_as_lost_telemetry(world):
    _, src, clock, _ = world
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    assert load(m, src, clock, [5000.0])
    clock.advance(3.0)                                                    # > 2 s without a sample
    assert m.observe() is False
    assert m.finish().verdict is Verdict.ABORTED_TELEMETRY


def test_the_watchdog_aborts_without_any_sample(world):
    _, src, clock, _ = world
    calls = Calls()
    m = meter(src, clock, calls, max_s=10.0)
    base(m, src, clock)
    m.start_load()
    clock.advance(1.0)
    assert m.watchdog() is True
    clock.advance(2.5)                                                    # the sampler thread is stuck
    assert m.watchdog() is False and calls.log == ["cancel", "unload"]
    assert m.finish().verdict is Verdict.ABORTED_TELEMETRY


def test_the_meter_aborts_on_overtime(world):
    _, src, clock, _ = world
    m = meter(src, clock, max_s=10.0)
    base(m, src, clock)
    m.start_load()
    for _ in range(25):                                                   # 12.5 s > 10 s
        if not load(m, src, clock, [5000.0]):
            break
    assert m.finish().verdict is Verdict.ABORTED_TIMEOUT


def test_the_meter_stops_at_78_degrees(world):
    _, src, clock, _ = world
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    src.temp = 78.0
    assert m.observe() is False
    assert m.finish().verdict is Verdict.ABORTED_THERMAL


def test_the_meter_stops_when_the_arbiter_advises_it(world):
    from agent_runtime.gpu.arbiter import Advice
    _, src, clock, _ = world
    stop = Advice(True, True, True, (REASON_THERMAL,), "82 C")
    m = meter(src, clock, advise=lambda: stop)
    base(m, src, clock)
    m.start_load()
    assert m.observe() is False
    assert m.finish().verdict is Verdict.ABORTED_THERMAL


def test_the_probe_duration_has_a_hard_maximum(world):
    _, src, clock, _ = world
    with pytest.raises(ValueError):
        meter(src, clock, max_s=MAX_PROBE_S + 1)


def test_the_meter_has_no_thermal_or_power_control():
    text = (Path(__file__).parents[1] / "src" / "agent_runtime" / "gpu" / "peak.py").read_text(encoding="utf-8")
    for forbidden in ("nvmlDeviceSet", "PowerManagementLimit", "ApplicationsClock", "FanSpeed", "nvidia-smi -pl"):
        assert forbidden not in text


def test_the_key_id_changes_with_every_field():
    ids = {key().id()}
    for field, value in (("model", "x"), ("digest", "d" * 64), ("num_ctx", 8192), ("workload_sha256", "e" * 64),
                         ("driver", "611.00"), ("ollama_version", "0.14.0"), ("flash_attn", True),
                         ("kv_cache_type", "q8_0"), ("num_parallel", 2), ("num_batch", 256)):
        ids.add(key(**{field: value}).id())
    assert len(ids) == 11


# ------------------------------------------------------------------------------------------------ record
def granted_probe(arb):
    approve(arb)
    adm = probe(arb)
    assert adm.granted, adm.detail
    return adm.lease


def test_a_record_needs_the_live_probe_lease_of_its_key(world):
    arb, src, clock, _ = world
    lease = granted_probe(arb)
    rec = clean_probe(src, clock)
    other = rec.__class__(**{**rec.__dict__, "key": key(num_ctx=8192)})
    with pytest.raises(PermissionError):
        arb.record_peak(lease, other)
    arb.record_peak(lease, rec, run_id="r1")
    arb.release(lease)
    with pytest.raises(PermissionError):
        arb.record_peak(lease, rec, run_id="r1")                          # released: fenced out


def test_a_normal_lease_cannot_record_a_peak(world):
    arb, src, clock, _ = world
    adm = arb.request("f1a", "ollama-inference", 3000.0, 111, isolated_benchmark=True)
    assert adm.granted
    with pytest.raises(PermissionError):
        arb.record_peak(adm.lease, clean_probe(src, clock), run_id="r1")


def test_records_are_append_only_and_keep_the_r13_fields(world):
    import sqlite3
    arb, src, clock, _ = world
    lease = granted_probe(arb)
    rec = clean_probe(src, clock)
    arb.record_peak(lease, rec, run_id="r1")
    rows = arb.peak_records(key())
    assert len(rows) == 1
    row = rows[0]
    assert row["run_id"] == "r1" and row["owner"] == "f1a-peak" and row["token"] == lease.token
    assert row["gpu_uuid"] == FAKE_UUID and row["profile"] == "ECO" and row["verdict"] == "PROVEN"
    assert row["vram_recovered"] == 1 and row["detail"] is not None
    with sqlite3.connect(arb.path) as db:
        for sql in ("UPDATE gpu_peak_record SET verdict='X'", "DELETE FROM gpu_peak_record"):
            with pytest.raises(sqlite3.DatabaseError):
                db.execute(sql)


def records(arb, src, clock, peaks):
    n = len(arb.probe_approvals(key())) + 1                                # a reference no other approval here uses
    approve(arb, max_attempts=10, cooldown_s=0, ref="APROVADO HIGH " + f"{n:x}".rjust(40, "0"))
    for p in peaks:
        adm = probe(arb)
        assert adm.granted, adm.detail
        arb.record_peak(adm.lease, clean_probe(src, clock, peak=p), run_id=f"r{p}")
        arb.release(adm.lease)
        clock.advance(1)


def test_a_proven_peak_needs_three_proven_repetitions_and_is_the_largest(world):
    arb, src, clock, _ = world
    records(arb, src, clock, [10900.0, 11100.0])
    assert arb.proven_peak(key()) is None                                  # only 2 PROVEN
    records(arb, src, clock, [10800.0])
    assert arb.proven_peak(key()) == pytest.approx(8800.0)                 # 11100 - 2300
    assert arb.proven_peak(key(driver="611.00")) is None


def test_an_aborted_probe_is_never_a_proven_peak(world):
    arb, src, clock, _ = world
    approve(arb, max_attempts=5, cooldown_s=0)
    for _ in range(3):
        adm = probe(arb)
        m = meter(src, clock)
        base(m, src, clock)
        m.start_load()
        load(m, src, clock, [11400.0])
        arb.record_peak(adm.lease, m.finish(), run_id="x")
        arb.release(adm.lease)
        src.used = 2300.0                                                 # the fake GPU drops the unloaded model
        clock.advance(1)
    assert arb.proven_peak(key()) is None


def test_a_proven_peak_expires(world):
    arb, src, clock, _ = world
    records(arb, src, clock, [10900.0, 10900.0, 10900.0])
    assert arb.proven_peak(key()) is not None
    clock.advance(31 * 86400)
    assert arb.proven_peak(key()) is None


# ------------------------------------------------------------------------------------------------ review round 2
def test_one_lease_records_one_probe_and_proven_peak_counts_distinct_probes(world):           # N1
    arb, src, clock, _ = world
    lease = granted_probe(arb)
    rec = clean_probe(src, clock)
    arb.record_peak(lease, rec, run_id="r1")
    with pytest.raises(PermissionError):
        arb.record_peak(lease, rec, run_id="r1-again")
    assert len(arb.peak_records(key())) == 1 and arb.proven_peak(key()) is None


@pytest.mark.parametrize("bad", [{"samples": 0}, {"peak_delta_mib": -5.0}, {"peak_delta_mib": None},
                                 {"load_confirmed": False}, {"workload_completed": False}, {"vram_recovered": False},
                                 {"baseline_post_mib": None}])
def test_an_incoherent_proven_record_is_refused_by_the_arbiter(world, bad):                     # N2
    arb, src, clock, _ = world
    lease = granted_probe(arb)
    rec = clean_probe(src, clock)
    with pytest.raises(ValueError):
        arb.record_peak(lease, rec.__class__(**{**rec.__dict__, **bad}), run_id="r1")


def test_a_later_oom_or_invalid_probe_revokes_earlier_proven_ones(world):                       # N2
    arb, src, clock, _ = world
    records(arb, src, clock, [10900.0, 10900.0, 10900.0])
    assert arb.proven_peak(key()) is not None
    approve(arb, max_attempts=1, cooldown_s=0, ref="APROVADO HIGH " + "b" * 40)
    adm = probe(arb)
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    m.confirm_loaded(PS_OK)
    m.oom("CUDA error: out of memory")
    arb.record_peak(adm.lease, m.finish(), run_id="oom")
    assert arb.proven_peak(key()) is None


def test_the_ttl_and_the_cooldown_use_the_wall_clock_across_a_reboot(world):                    # N3
    arb, src, clock, _ = world
    records(arb, src, clock, [10900.0, 10900.0, 10900.0])
    clock.reboot()                                                        # monotonic restarts near zero
    assert arb.proven_peak(key()) is not None
    clock.advance(31 * 86400)
    assert arb.proven_peak(key()) is None
    approve(arb, max_attempts=3, cooldown_s=900, ref="APROVADO HIGH " + "c" * 40)
    first = probe(arb)
    assert first.granted
    arb.release(first.lease)
    clock.advance(1)
    arb.tick()                                                            # the hold of that lease settles before the reboot
    clock.reboot()
    again = probe(arb)
    assert not again.granted and "cooling down" in again.detail


def test_records_carry_the_real_wall_clock(tmp_path):                                           # N3, real clock
    import time
    src, clock = Source(), Clock()
    arb = GpuArbiter(tmp_path / "gpu.sqlite", src, clock_ns=clock, lease_s=30, alive=lambda pid: pid == 111,
                     monitor_required=False, hold_settle_s=0.0)
    approve(arb)
    before = time.time_ns()
    lease = probe(arb).lease
    arb.record_peak(lease, clean_probe(src, clock), run_id="r1")
    after = time.time_ns()
    assert before <= arb.peak_records(key())[0]["measured_wall_ns"] <= after


def test_reapproving_keeps_attempts_and_cooldown_and_history(world):                            # N4
    arb, _, clock, _ = world
    approve(arb, max_attempts=1, cooldown_s=900)
    adm = probe(arb)
    arb.release(adm.lease)
    with pytest.raises(ValueError):
        approve(arb, max_attempts=1, cooldown_s=900)                      # same reference twice
    approve(arb, max_attempts=2, cooldown_s=900, ref="APROVADO HIGH " + "d" * 40)
    clock.advance(10)
    again = probe(arb)
    assert not again.granted and "cooling down" in again.detail          # the cooldown survives the new approval
    clock.advance(900)
    assert probe(arb).granted                                             # a new reference is a new budget
    assert len(arb.probe_approvals(key())) == 2


def test_a_dip_below_the_baseline_cannot_shrink_the_delta(world):                               # N6
    _, src, clock, _ = world
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    m.confirm_loaded(PS_OK)
    assert load(m, src, clock, [1900.0] + [4000.0] * 4 + [10900.0] + [6000.0] * 5)  # 400 below, within tolerance
    m.workload_done()
    m.stop()
    base(m, src, clock, post=True)
    rec = m.finish()
    assert rec.verdict is Verdict.PROVEN and rec.peak_delta_mib == 9000.0   # 10900 - 1900, not 10900 - 2300


def test_an_unsteady_post_baseline_is_invalid(world):                                           # N10
    _, src, clock, _ = world
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    m.confirm_loaded(PS_OK)
    load(m, src, clock, [4000.0] * 5 + [10900.0] + [6000.0] * 5)
    m.workload_done()
    m.stop()
    for used in (2300.0, 2300.0, 2700.0, 2300.0, 2300.0):
        src.used = used
        m.observe_post()
        clock.advance(0.5)
    rec = m.finish()
    assert rec.verdict is Verdict.INVALID and "post baseline unsteady" in rec.detail


def test_a_probe_cannot_also_bring_a_proof(world):                                              # N12
    arb, _, _, _ = world
    approve(arb)
    with pytest.raises(ValueError):
        probe(arb, proof=key())


def test_an_approval_allows_at_most_ten_attempts(world):                                        # N12
    arb, _, _, _ = world
    with pytest.raises(ValueError):
        approve(arb, max_attempts=11)


# ------------------------------------------------------------------------------------------------ review round 3
@pytest.mark.parametrize("bad", [{"peak_mib": None}, {"peak_delta_mib": 1.0}, {"peak_delta_mib": 99999.0},
                                 {"peak_mib": 99999.0}, {"ceiling_mib": 0.0}, {"duration_s": 601.0},
                                 {"max_gap_s": 2.5}])
def test_a_proven_record_must_be_numerically_coherent(world, bad):                               # F1, F3
    arb, src, clock, _ = world
    lease = granted_probe(arb)
    rec = clean_probe(src, clock)
    with pytest.raises(ValueError):
        arb.record_peak(lease, rec.__class__(**{**rec.__dict__, **bad}), run_id="r1")


def test_a_record_cannot_declare_a_ceiling_above_its_lease(world):                              # F2
    arb, src, clock, _ = world
    lease = granted_probe(arb)                                            # lease of 10000 MiB
    rec = clean_probe(src, clock)
    with pytest.raises(ValueError):
        arb.record_peak(lease, rec.__class__(**{**rec.__dict__, "ceiling_mib": 10500.0}), run_id="r1")


def test_a_proven_record_cannot_last_longer_than_its_lease_has_existed(world):                  # F3
    arb, src, clock, _ = world
    lease = granted_probe(arb)
    rec = clean_probe(src, clock)                                         # ~11 s of clock since the grant
    with pytest.raises(ValueError):
        arb.record_peak(lease, rec.__class__(**{**rec.__dict__, "duration_s": 300.0}), run_id="r1")


def test_the_ttl_survives_a_reboot_that_resets_the_monotonic_clock(world):                      # F5
    arb, src, clock, _ = world
    clock.advance(40 * 86400)                                             # the machine was up 40 days
    records(arb, src, clock, [10900.0, 10900.0, 10900.0])
    clock.reboot()
    clock.advance(31 * 86400)                                             # monotonic 31 d < the 40 d stamps
    assert arb.proven_peak(key()) is None                                 # a monotonic TTL would still accept them


def test_a_read_only_import_of_the_arbiter_does_not_load_the_peak_meter():                      # peek
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-c", "import sys, agent_runtime.gpu.arbiter; "
                          "print('agent_runtime.gpu.peak' in sys.modules)"], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_the_table_itself_refuses_a_second_record_of_the_same_probe(world):                    # UNIQUE
    import sqlite3
    arb, src, clock, _ = world
    lease = granted_probe(arb)
    arb.record_peak(lease, clean_probe(src, clock), run_id="r1")
    with sqlite3.connect(arb.path) as db:
        db.execute("DROP TRIGGER gpu_peak_record_no_update")
        cols = [r[1] for r in db.execute("PRAGMA table_info(gpu_peak_record)")]
        row = db.execute("SELECT * FROM gpu_peak_record").fetchone()
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(f"INSERT INTO gpu_peak_record({','.join(cols)}) VALUES({','.join('?' * len(cols))})", row)


def test_a_later_oom_revokes_even_when_the_wall_clock_went_back(world):                         # F6
    arb, src, clock, _ = world
    records(arb, src, clock, [10900.0, 10900.0, 10900.0])
    clock.wall_offset -= 3600 * NS_PER_S                                  # NTP pulls the wall clock back an hour
    approve(arb, max_attempts=1, cooldown_s=0, ref="APROVADO HIGH " + "e" * 40)
    adm = probe(arb)
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    m.confirm_loaded(PS_OK)
    m.oom("CUDA error: out of memory")
    arb.record_peak(adm.lease, m.finish(), run_id="oom")
    assert arb.proven_peak(key()) is None


# ------------------------------------------------------------------------------------------------ review round 4
def test_a_legitimate_proven_with_a_dip_may_record_a_delta_above_the_ceiling(world):            # M1
    arb, src, clock, _ = world
    lease = granted_probe(arb)                                            # ceiling 9000, base 2300
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    m.confirm_loaded(PS_OK)
    assert load(m, src, clock, [1800.0] + [4000.0] * 4 + [11300.0] + [6000.0] * 5)   # 11300 - 2300 = 9000: at the ceiling
    m.workload_done()
    m.stop()
    base(m, src, clock, post=True)
    rec = m.finish()
    assert rec.verdict is Verdict.PROVEN and rec.peak_delta_mib == 9500.0    # 11300 - 1800 > the 9000 ceiling
    arb.record_peak(lease, rec, run_id="dip")                             # the meter's own rule, so it is accepted


def test_a_new_approval_cannot_lower_the_cooldown(world):                                       # M2
    arb, _, clock, _ = world
    approve(arb, max_attempts=10, cooldown_s=900)
    arb.release(probe(arb).lease)
    approve(arb, max_attempts=10, cooldown_s=0, ref="APROVADO HIGH " + "f" * 40)
    clock.advance(10)
    again = probe(arb)
    assert not again.granted and "cooling down" in again.detail


def test_a_wall_clock_pulled_back_waits_exactly_the_cooldown(world):                            # L1, NTP limit
    arb, _, clock, _ = world
    approve(arb, max_attempts=10, cooldown_s=900)
    arb.release(probe(arb).lease)
    clock.wall_offset -= 86400 * NS_PER_S                                 # a day back
    again = probe(arb)
    assert not again.granted and again.retry_after_s == pytest.approx(900.0)


@pytest.mark.parametrize("bad, name", [
    ({"peak_mib": None}, "peak_mib"), ({"peak_mib": float("inf")}, "peak_mib"),
    ({"ceiling_mib": 0.0}, "ceiling_mib"),
    ({"peak_mib": 11400.0, "peak_delta_mib": 9100.0}, "peak - baseline_pre vs ceiling"),
    ({"peak_delta_mib": 9200.0}, "peak - delta vs baselines"),             # low 1700 < 2300 - 512
    ({"duration_s": 601.0}, "duration_s"), ({"duration_s": float("nan")}, "duration_s"),
    ({"max_gap_s": 2.5}, "max_gap_s")])
def test_each_proven_check_names_itself(world, bad, name):                                       # L1
    arb, src, clock, _ = world
    lease = granted_probe(arb)
    rec = clean_probe(src, clock)
    with pytest.raises(ValueError, match=re.escape(name)):
        arb.record_peak(lease, rec.__class__(**{**rec.__dict__, **bad}), run_id="r1")


def test_an_oom_with_a_ceiling_above_the_lease_is_still_recorded_and_revokes(world):           # L3
    arb, src, clock, _ = world
    records(arb, src, clock, [10900.0, 10900.0, 10900.0])
    approve(arb, max_attempts=1, cooldown_s=0, ref="APROVADO HIGH " + "9" * 40)
    adm = probe(arb)
    m = meter(src, clock, ceiling_mib=12000.0)                            # the caller declared more than it leased
    base(m, src, clock)
    m.start_load()
    m.oom("CUDA error: out of memory")
    arb.record_peak(adm.lease, m.finish(), run_id="oom")
    assert arb.proven_peak(key()) is None


# ------------------------------------------------------------------------------------------------ review round 5
@pytest.mark.parametrize("bad, name", [
    ({"baseline_pre_mib": 50000.0, "peak_mib": 20000.0, "peak_delta_mib": 17700.0}, "post vs pre baseline"),  # inflated pre
    ({"baseline_pre_mib": float("nan")}, "baselines finite"), ({"baseline_post_mib": float("inf")}, "baselines finite"),
    ({"baseline_pre_mib": 0.0}, "baselines finite"),
    ({"peak_delta_mib": 9000.0 + 512 + 1, "peak_mib": 11813.0, "baseline_pre_mib": 2300.0,
      "baseline_post_mib": 2300.0}, "delta vs ceiling"),
    ({"duration_s": 0.0}, "duration_s")])
def test_a_proven_record_with_impossible_baselines_or_delta_is_refused(world, bad, name):       # M-A, L-2
    arb, src, clock, _ = world
    lease = granted_probe(arb)
    rec = clean_probe(src, clock)
    with pytest.raises(ValueError, match=re.escape(name)):
        arb.record_peak(lease, rec.__class__(**{**rec.__dict__, **bad}), run_id="r1")


def test_a_post_baseline_far_below_the_pre_one_is_invalid(world):                               # M-A, meter side
    _, src, clock, _ = world
    rec = clean_probe(src, clock, post=1700.0)                             # 600 MiB under the 2300 pre baseline
    assert rec.verdict is Verdict.INVALID and "post baseline" in rec.detail


def test_an_oom_with_non_finite_numbers_is_still_recorded_and_revokes(world):                  # L-1
    arb, src, clock, _ = world
    records(arb, src, clock, [10900.0, 10900.0, 10900.0])
    approve(arb, max_attempts=1, cooldown_s=0, ref="APROVADO HIGH " + "8" * 40)
    adm = probe(arb)
    m = meter(src, clock)
    base(m, src, clock)
    m.start_load()
    m.oom("CUDA error: out of memory")
    rec = m.finish()
    rec = rec.__class__(**{**rec.__dict__, "ceiling_mib": float("nan"), "duration_s": float("inf"),
                           "max_gap_s": float("nan")})
    arb.record_peak(adm.lease, rec, run_id="oom")
    assert arb.proven_peak(key()) is None
    row = arb.peak_records(key())[-1]
    assert row["verdict"] == "OOM" and row["ceiling_mib"] is None and row["duration_s"] is None


def test_an_older_branch_database_gets_the_approval_id_column(tmp_path):                        # L-2, migration
    import sqlite3
    db = tmp_path / "gpu.sqlite"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE gpu_probe_attempt (key_id TEXT NOT NULL, owner TEXT NOT NULL, token INTEGER NOT NULL,"
                    " granted_wall_ns INTEGER NOT NULL)")
    GpuArbiter(db, Source(), clock_ns=Clock(), monitor_required=False)
    with sqlite3.connect(db) as con:
        assert "approval_id" in [r[1] for r in con.execute("PRAGMA table_info(gpu_probe_attempt)")]


# ------------------------------------------------------------------------------------------------ slot and duck-typed arbiters
class _Admit:
    granted, reasons, detail, retry_after_s = False, ("NOPE",), "refused", None


class _NoProbeArbiter:
    """An arbiter (a test fake of another module, say) whose request() predates peak_probe."""
    lease_seconds = 30.0

    def __init__(self):
        self.kwargs = None

    def request(self, owner, workload, vram_mib, pid, *, peak_proven=False, isolated_benchmark=False):
        self.kwargs = {"peak_proven": peak_proven, "isolated_benchmark": isolated_benchmark}
        return _Admit()


def test_a_slot_without_a_probe_works_with_an_arbiter_that_has_no_probe_parameter():
    from agent_runtime.gpu.slot import GpuRefused, gpu_slot
    arb = _NoProbeArbiter()
    with pytest.raises(GpuRefused):
        with gpu_slot(arb, "o", "w", 100.0, heartbeat_s=5.0):
            pass
    assert arb.kwargs == {"peak_proven": False, "isolated_benchmark": False}


def test_a_probe_always_reaches_request_and_an_arbiter_without_it_fails_loudly():
    from agent_runtime.gpu.slot import gpu_slot
    with pytest.raises(TypeError, match="peak_probe"):
        with gpu_slot(_NoProbeArbiter(), "o", "w", 100.0, heartbeat_s=5.0, peak_probe=key()):
            pass
    seen = {}

    class Recording(_NoProbeArbiter):
        def request(self, *a, peak_probe=None, **kw):
            seen["probe"] = peak_probe
            return _Admit()
    from agent_runtime.gpu.slot import GpuRefused
    with pytest.raises(GpuRefused):
        with gpu_slot(Recording(), "o", "w", 100.0, heartbeat_s=5.0, peak_probe=key()):
            pass
    assert seen["probe"] == key()
