"""Above the isolated cap a lease is admitted only by a RECORDED proof (GPU-R06/R17). A declaration does nothing.

This module runs the arbiter as it is: it never uses the ``declared_peaks_count`` stand-in."""
from __future__ import annotations

import dataclasses
import sqlite3

import pytest

from agent_runtime.gpu import GpuArbiter, gpu_slot
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.peak import EngineKey, PeakMeter, ProbeKey, Verdict
from agent_runtime.gpu.telemetry import NS_PER_S

OTHER_GPU = "GPU-11111111-1111-1111-1111-111111111111"
CAP = 4096.0
LOADED_BYTES = 6000 * 2**20                                   # what /api/ps would report: floor 4500 MiB


class Clock:
    ns = 100 * NS_PER_S

    def __call__(self):
        return self.ns


class Source:
    used, uuid = 2300.0, FAKE_UUID

    def read(self, now_ns):
        s = make_sample(now_ns, 45.0, uuid=self.uuid, used_mib=self.used)
        return s.__class__(**{**s.__dict__, "util_gpu_pct": 3.0})


def model_key(**kw) -> ProbeKey:
    args = {"model": "llama3.1:8b", "digest": "4" * 64, "num_ctx": 8192, "workload_sha256": "c" * 64,
            "driver": "610.88", "ollama_version": "0.40.22", "flash_attn": True, "kv_cache_type": "f16",
            "num_parallel": 1, "num_batch": 1024}
    args.update(kw)
    return ProbeKey(**args)


def render_key(**kw) -> EngineKey:
    args = {"kind": "render", "sketchup_version": "26.0.429", "vray_version": "7.0", "scene_class": "single-room",
            "resolution": "1600x900", "render_device": "gpu_rtx", "preset": "noise0.02", "gpu_uuid": FAKE_UUID,
            "driver": "610.88"}
    args.update(kw)
    return EngineKey(**args)


@pytest.fixture
def world(tmp_path):
    clock, src, events = Clock(), Source(), []
    arb = GpuArbiter(tmp_path / "g.sqlite", src, clock_ns=clock, wall_ns=clock, lease_s=30, hold_settle_s=0.0,
                     monitor_required=False, boot=lambda: None, alive=lambda pid: True,
                     on_event=lambda n, d: events.append((n, d)))
    return arb, src, clock, events


def measure(world, key, delta, size=LOADED_BYTES, offload=1.0):
    """One real probe of ``key`` through the arbiter and the meter, ``delta`` MiB over a 2300 MiB baseline."""
    arb, src, clock, _ = world
    if not arb.probe_approvals(key):
        arb.approve_probe(key, approval_ref="APROVADO HIGH " + "f" * 40, approved_by="t", max_attempts=10,
                          cooldown_s=0)
    clock.ns += 10 * NS_PER_S
    adm = arb.request("probe", "peak", 10000.0, 111, peak_probe=key)
    assert adm.granted, adm.detail
    meter = PeakMeter(src, clock, key, ceiling_mib=10000.0, max_s=300.0, cancel=lambda: True, unload=lambda: True)
    for _ in range(5):
        assert meter.observe_base()
        clock.ns += NS_PER_S // 2
    meter.start_load()
    if isinstance(key, EngineKey):
        assert meter.confirm_running(True)
    else:
        entry = {"name": key.model, "digest": key.digest, "context_length": key.num_ctx}
        assert meter.confirm_loaded([entry if size is None else {**entry, "size": size, "size_vram": int(size * offload)}])
    src.used = 2300.0 + delta
    for _ in range(12):
        clock.ns += NS_PER_S // 2
        assert meter.observe()
    meter.workload_done()
    meter.stop()
    src.used = 2300.0
    for _ in range(5):
        clock.ns += NS_PER_S // 2
        meter.observe_post()
    return meter.finish(), adm.lease


def prove(world, key, peaks=(7900.0, 8000.0, 7800.0)):
    arb = world[0]
    for delta in peaks:
        record, lease = measure(world, key, delta)
        assert record.verdict is Verdict.PROVEN, record.detail
        arb.record_peak(lease, record)
        arb.release(lease)
    world[2].ns += 10 * NS_PER_S


def ask(arb, mib, **kw):
    adm = arb.request("job", "work", mib, 222, **kw)
    if adm.granted:
        arb.release(adm.lease)
    return adm


# ----------------------------------------------------------------------------------------------- declaration
@pytest.mark.parametrize("mib", [7000.0, 3000.0])
def test_a_declared_peak_without_a_probe_is_refused(world, mib):
    adm = ask(world[0], mib, peak_proven=True)
    assert not adm.granted and "not proven" in adm.detail and "peak_proven has no effect" in adm.detail


def test_the_isolated_benchmark_cap_is_unchanged(world):
    assert ask(world[0], CAP, isolated_benchmark=True).granted
    assert not ask(world[0], CAP + 1, isolated_benchmark=True, peak_proven=True).granted


# ----------------------------------------------------------------------------------------------------- proof
def test_three_proven_probes_admit_above_the_cap(world):
    arb, _, _, events = world
    prove(world, model_key())
    events.clear()
    adm = ask(arb, 8800.0, proof=model_key())
    assert adm.granted, adm.detail
    assert [d["isolated_benchmark"] for n, d in events if n == "GPU_LEASE_GRANTED"] == [False]


def test_two_probes_are_not_a_proof(world):
    prove(world, model_key(), peaks=(7900.0, 8000.0))
    adm = ask(world[0], 8800.0, proof=model_key())
    assert not adm.granted and "not proven" in adm.detail


@pytest.mark.parametrize("isolated", [False, True])
def test_a_lease_smaller_than_the_proven_peak_is_refused(world, isolated):
    prove(world, model_key())
    adm = ask(world[0], 4000.0, proof=model_key(), isolated_benchmark=isolated)
    assert not adm.granted and "proven peak" in adm.detail and "8000" in adm.detail


@pytest.mark.parametrize("change", [{"model": "qwen3:14b"}, {"num_ctx": 16384}, {"ollama_version": "0.40.23"},
                                    {"driver": "611.00"}, {"digest": "5" * 64}, {"num_batch": 512}])
def test_a_key_that_diverges_from_the_probed_one_is_refused(world, change):
    prove(world, model_key())
    assert not ask(world[0], 8800.0, proof=model_key(**change)).granted


def test_a_proof_of_another_gpu_does_not_count(world):
    prove(world, model_key())
    world[1].uuid = OTHER_GPU
    assert not ask(world[0], 8800.0, proof=model_key()).granted


def test_an_expired_proof_is_refused(world):
    prove(world, model_key())
    world[2].ns += 31 * 86400 * NS_PER_S
    assert not ask(world[0], 8800.0, proof=model_key()).granted


def test_a_proof_and_a_probe_exclude_each_other(world):
    with pytest.raises(ValueError):
        world[0].request("a", "x", 1000.0, 1, proof=model_key(), peak_probe=model_key())


def test_gpu_slot_takes_the_proof(world):
    prove(world, model_key())
    with gpu_slot(world[0], "job", "work", 8800.0, proof=model_key(), heartbeat_s=10.0) as slot:
        assert slot.lease.vram_mib == 8800.0


# ------------------------------------------------------------------------------------------------ engine key
def test_an_engine_key_is_proven_and_admits_a_render(world):
    prove(world, render_key(), peaks=(7000.0, 7500.0, 7200.0))
    assert ask(world[0], 8250.0, proof=render_key()).granted
    assert not ask(world[0], 8249.0, proof=render_key()).granted          # below the largest proven + 10 %


@pytest.mark.parametrize("change", [{"kind": "build", "vray_version": "", "resolution": "", "render_device": "", "preset": ""},
                                    {"render_device": "gpu_cuda"}, {"render_device": "cpu"}, {"preset": "noise0.01"},
                                    {"sketchup_version": "26.1"}, {"vray_version": "7.1"},
                                    {"scene_class": "apartment"}, {"resolution": "3840x2160"}, {"driver": "611.00"}])
def test_a_different_engine_setup_is_not_covered(world, change):
    prove(world, render_key())
    assert not ask(world[0], 8800.0, proof=render_key(**change)).granted


def test_an_engine_key_of_another_gpu_is_refused_even_as_a_probe(world):
    key = render_key(gpu_uuid=OTHER_GPU)
    world[0].approve_probe(key, approval_ref="APROVADO HIGH " + "a" * 40, approved_by="t")
    adm = world[0].request("probe", "peak", 9000.0, 111, peak_probe=key)
    assert not adm.granted and "another GPU" in adm.detail


def test_the_engine_key_names_no_commit_and_never_collides_with_a_model_key(world):
    fields = {f.name for f in dataclasses.fields(EngineKey)}
    assert fields == {"kind", "sketchup_version", "vray_version", "scene_class", "resolution", "render_device", "preset",
                      "gpu_uuid", "driver"}
    assert render_key().id() != model_key().id() and len(render_key().id()) == 64


@pytest.mark.parametrize("bad", [{"kind": "other"}, {"sketchup_version": ""}, {"scene_class": ""}, {"gpu_uuid": ""},
                                 {"driver": ""}, {"vray_version": ""}, {"resolution": "big"},
                                 {"render_device": ""}, {"render_device": "gpu"}, {"preset": ""},
                                 {"kind": "build"}])
def test_an_incomplete_engine_key_is_rejected(bad):
    with pytest.raises(ValueError):
        render_key(**bad)


def test_the_meter_confirms_each_key_only_its_own_way(world):
    _, src, clock, _ = world
    meter = PeakMeter(src, clock, model_key(), ceiling_mib=9000.0, max_s=60.0, cancel=lambda: True, unload=lambda: True)
    with pytest.raises(ValueError):
        meter.confirm_running(True)                                       # a model is confirmed by /api/ps only
    engine = PeakMeter(src, clock, render_key(), ceiling_mib=9000.0, max_s=60.0, cancel=lambda: True,
                       unload=lambda: True)
    assert not engine.confirm_running(False) and engine.aborted


@pytest.mark.parametrize("delta, size", [(3.0, LOADED_BYTES), (4000.0, LOADED_BYTES), (7900.0, None)])
def test_a_peak_implausible_for_the_model_is_never_a_proof(world, delta, size):
    record, lease = measure(world, model_key(), delta, size)
    assert record.verdict is Verdict.INVALID, record.detail
    with pytest.raises(ValueError, match="implausible"):
        world[0].record_peak(lease, dataclasses.replace(record, verdict=Verdict.PROVEN))


def test_an_engine_run_that_barely_touches_the_gpu_is_not_a_proof(world):
    record, _ = measure(world, render_key(), 3.0, None)
    assert record.verdict is Verdict.INVALID and "implausible" in record.detail


# --------------------------------------------------------------------------------------------- revocation
def test_a_later_probe_over_the_ceiling_revokes_the_proof(world):
    arb, src, clock, _ = world
    prove(world, model_key())
    clock.ns += 10 * NS_PER_S
    adm = arb.request("probe", "peak", 9000.0, 111, peak_probe=model_key())
    assert adm.granted, adm.detail
    meter = PeakMeter(src, clock, model_key(), ceiling_mib=9000.0, max_s=60.0, cancel=lambda: True, unload=lambda: True)
    for _ in range(5):
        meter.observe_base()
        clock.ns += NS_PER_S // 2
    meter.start_load()
    src.used = 2300.0 + 9500.0
    clock.ns += NS_PER_S // 2
    assert not meter.observe()
    src.used = 2300.0
    record = meter.finish()
    assert record.verdict is Verdict.ABORTED_OVER_CEILING
    arb.record_peak(adm.lease, record)
    arb.release(adm.lease)
    assert arb.proven_peak(model_key()) is None


def granted(world, mib=8800.0, workload="chat"):
    clock = world[2]
    clock.ns += 10 * NS_PER_S
    adm = world[0].request("job", workload, mib, 222, proof=model_key())
    assert adm.granted, adm.detail
    return adm.lease


@pytest.mark.parametrize("after_release", [False, True])
def test_an_out_of_memory_in_production_revokes_the_proof_of_that_workload(world, after_release):
    arb, _, _, events = world
    prove(world, model_key())
    lease = granted(world)
    if after_release:
        arb.release(lease)
    arb.report_oom("chat")
    assert arb.proven_peak(model_key()) is None
    assert [d["key_id"] for n, d in events if n == "GPU_PROOF_REVOKED"] == [model_key().id()]


def test_an_out_of_memory_of_another_workload_revokes_nothing(world):
    arb = world[0]
    prove(world, model_key())
    arb.release(granted(world))
    arb.report_oom("render")
    assert arb.proven_peak(model_key()) == pytest.approx(8000.0)


def test_a_lease_without_a_proof_forgets_the_earlier_one_of_that_workload(world):
    arb, _, clock, _ = world
    prove(world, model_key())
    arb.release(granted(world))
    clock.ns += 10 * NS_PER_S
    adm = arb.request("job", "chat", 1000.0, 222, isolated_benchmark=True)
    assert adm.granted, adm.detail
    arb.report_oom("chat")
    assert arb.proven_peak(model_key()) == pytest.approx(8000.0)


def test_a_proof_revoked_can_be_earned_again(world):
    arb = world[0]
    prove(world, model_key())
    arb.release(granted(world))
    arb.report_oom("chat")
    world[2].ns += 3600 * NS_PER_S
    prove(world, model_key())
    assert arb.proven_peak(model_key()) == pytest.approx(8000.0)


def test_using_more_than_the_lease_asked_revokes_the_proof(world):
    arb, src, _, events = world
    prove(world, model_key())
    lease = granted(world)
    src.used = 2300.0 + 8800.0 + 512.0                       # exactly the tolerance: kept
    arb.tick()
    assert arb.proven_peak(model_key()) == pytest.approx(8000.0)
    src.used += 1.0
    arb.tick()
    arb.tick()
    assert arb.proven_peak(model_key()) is None
    assert len([n for n, _ in events if n == "GPU_PROOF_REVOKED"]) == 1
    assert arb.validate(lease)                               # the lease itself is left alone


@pytest.mark.parametrize("offload", [0.9, 0.0])
def test_a_partly_offloaded_model_is_never_a_proof(world, offload):
    record, lease = measure(world, model_key(), 7900.0, offload=offload)
    assert record.verdict is Verdict.INVALID and "size_vram" in record.detail, record.detail
    with pytest.raises(ValueError, match="fully on the GPU"):
        world[0].record_peak(lease, dataclasses.replace(record, verdict=Verdict.PROVEN))


@pytest.mark.parametrize("statement", ["UPDATE gpu_peak_revocation SET after_rowid=0",
                                       "DELETE FROM gpu_peak_revocation"])
def test_a_revocation_cannot_be_undone(world, statement):
    arb = world[0]
    prove(world, model_key())
    arb.release(granted(world))
    arb.report_oom("chat")
    with sqlite3.connect(arb.path) as db, pytest.raises(sqlite3.DatabaseError):
        db.execute(statement)


@pytest.mark.parametrize("peak, floor", [(8000.0, 8800.0), (2000.0, 2512.0)])     # +10 %, at least 512 MiB
def test_a_proven_lease_asks_the_peak_plus_the_margin(world, peak, floor):
    arb = world[0]
    for _ in range(3):
        record, lease = measure(world, model_key(), peak, size=int(peak) * 2**20)
        assert record.verdict is Verdict.PROVEN, record.detail
        arb.record_peak(lease, record)
        arb.release(lease)
    world[2].ns += 10 * NS_PER_S
    short = ask(world[0], floor - 1, proof=model_key())
    assert not short.granted and f"{floor:.0f}" in short.detail, short.detail
    assert ask(world[0], floor, proof=model_key()).granted
