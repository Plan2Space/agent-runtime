"""Thermal policy replays: 74/75/78/82 degrees, cooldown, stale or missing telemetry, repeated incidents."""

import pytest

from agent_runtime.gpu.fake import FAKE_UUID, ScriptedSource, make_sample
from agent_runtime.gpu.policy import REASON_TELEMETRY, REASON_THERMAL, ThermalConfig, ThermalPolicy, ThermalState
from agent_runtime.gpu.telemetry import NS_PER_S, invalid_sample

S = ThermalState


def run(policy, readings, *, step_s=2.0, start_s=100.0):
    """Feed one reading per step; returns the decisions. A reading is a temperature, a sample or None."""
    out, t = [], start_s
    for r in readings:
        now = int(t * NS_PER_S)
        sample = make_sample(now, r) if isinstance(r, (int, float)) else r
        out.append(policy.evaluate(sample, now))
        t += step_s
    return out


def test_thresholds_are_applied_exactly():
    p = ThermalPolicy()
    states = [d.state for d in run(p, [69.9, 74.0, 75.0])]
    assert states == [S.NORMAL, S.NORMAL, S.ALERT]
    d = run(ThermalPolicy(), [75.0])[0]
    assert d.admit_new_heavy and not d.request_reduce


def test_78_stops_new_work_and_asks_to_reduce():
    d = run(ThermalPolicy(), [78.0])[0]
    assert (d.state, d.admit_new_heavy, d.request_reduce, d.request_stop) == (S.NO_INCREASE, False, True, False)
    assert d.reasons == (REASON_THERMAL,)


def test_82_blocks_and_asks_for_a_safe_stop():
    d = run(ThermalPolicy(), [82.0])[0]
    assert (d.state, d.admit_new_heavy, d.request_reduce, d.request_stop) == (S.BLOCKED, False, True, True)


def test_cooling_below_the_hold_threshold_does_not_reopen_admission_early():
    p = ThermalPolicy()
    ds = run(p, [79.0, 74.0, 72.0, 71.0, 70.0])
    assert all(not d.admit_new_heavy for d in ds)
    assert ds[-1].state is S.RECOVERING


def test_resume_needs_120_continuous_seconds_at_or_below_70():
    p = ThermalPolicy()
    run(p, [80.0])
    ds = run(p, [70.0] * 62, start_s=102.0)          # 61 steps of 2 s = 122 s after the first cool sample
    first_open = next(i for i, d in enumerate(ds) if d.admit_new_heavy)
    assert not any(d.admit_new_heavy for d in ds[:first_open])
    assert first_open == 60 and ds[first_open].state is S.NORMAL
    assert ds[1].resume_in_s is not None and ds[1].resume_in_s < 120


def test_a_bump_above_70_restarts_the_cool_count():
    p = ThermalPolicy()
    run(p, [80.0])
    ds = run(p, [70.0] * 40 + [73.0] + [70.0] * 40, start_s=102.0)   # 80 s + bump + 80 s: never 120 s straight
    assert not any(d.admit_new_heavy for d in ds)


def test_oscillation_around_the_threshold_does_not_thrash_admission():
    p = ThermalPolicy()
    ds = run(p, [77.0, 78.5, 77.0, 78.5, 77.0, 78.5, 71.0, 78.5])
    assert [d.admit_new_heavy for d in ds[1:]] == [False] * 7


def test_missing_sample_blocks():
    d = ThermalPolicy().evaluate(None, 5 * NS_PER_S)
    assert d.state is S.TELEMETRY_BLOCKED and not d.admit_new_heavy and d.reasons == (REASON_TELEMETRY,)


def test_stale_sample_blocks_even_when_cool():
    p = ThermalPolicy()
    old = make_sample(100 * NS_PER_S, 50.0)
    assert p.evaluate(old, int(105.9 * NS_PER_S)).admit_new_heavy
    d = p.evaluate(old, int(106.1 * NS_PER_S))
    assert not d.admit_new_heavy and d.reasons == (REASON_TELEMETRY,) and "stale" in d.detail


def test_invalid_sample_blocks():
    d = ThermalPolicy().evaluate(invalid_sample(10 * NS_PER_S, "nvml", "driver gone"), 10 * NS_PER_S)
    assert not d.admit_new_heavy and "driver gone" in d.detail


def test_nan_temperature_blocks():
    d = run(ThermalPolicy(), [float("nan")])[0]
    assert not d.admit_new_heavy and d.reasons == (REASON_TELEMETRY,)


def test_swapped_uuid_blocks():
    p = ThermalPolicy(expected_uuid=FAKE_UUID)
    d = run(p, [make_sample(100 * NS_PER_S, 50.0, uuid="GPU-OTHER")])[0]
    assert not d.admit_new_heavy and "identity mismatch" in d.detail


def test_telemetry_gap_during_cooldown_restarts_the_count():
    p = ThermalPolicy()
    run(p, [80.0])
    run(p, [70.0] * 50, start_s=102.0)                 # 100 s cool
    p.evaluate(None, int(205 * NS_PER_S))              # telemetry drops
    ds = run(p, [70.0] * 10, start_s=207.0)            # 20 s more: would be 120 s if the gap did not count
    assert not any(d.admit_new_heavy for d in ds)


def test_telemetry_returning_hot_after_a_gap_stays_blocked():
    p = ThermalPolicy()
    p.evaluate(None, 1 * NS_PER_S)
    assert not run(p, [79.0], start_s=3.0)[0].admit_new_heavy


def test_telemetry_returning_cool_without_any_incident_reopens_immediately():
    p = ThermalPolicy()
    p.evaluate(None, 1 * NS_PER_S)
    assert run(p, [60.0], start_s=3.0)[0].admit_new_heavy


def test_repeated_blocking_latches_until_explicit_reset():
    p = ThermalPolicy()
    run(p, [83.0, 70.0, 70.0], start_s=0.0)
    run(p, [70.0] * 70, start_s=10.0)                  # cooled for >120 s: first incident released
    ds = run(p, [83.0], start_s=200.0)
    assert ds[0].state is S.LATCHED
    ds = run(p, [60.0] * 100, start_s=202.0)
    assert not any(d.admit_new_heavy for d in ds) and ds[-1].state is S.LATCHED
    p.reset()
    assert run(p, [60.0], start_s=500.0)[0].admit_new_heavy


def test_a_single_incident_released_after_cooldown_is_not_latched():
    p = ThermalPolicy()
    run(p, [83.0])
    ds = run(p, [69.0] * 62, start_s=102.0)
    assert ds[-1].state is S.NORMAL and ds[-1].admit_new_heavy


def test_scripted_source_replays_through_the_policy():
    src, p = ScriptedSource([60.0, 79.0, "FAIL", 60.0]), ThermalPolicy()
    out = [p.evaluate(src.read(int(t * NS_PER_S)), int(t * NS_PER_S)) for t in (10.0, 12.0, 14.0, 16.0)]
    assert [d.admit_new_heavy for d in out] == [True, False, False, False]
    assert out[2].reasons[0] == REASON_TELEMETRY


@pytest.mark.parametrize("kwargs", [dict(alert_c=70.0), dict(no_increase_c=75.0), dict(block_c=78.0), dict(resume_hold_s=0),
                                    dict(stale_after_s=0), dict(latch_after_blocks=0)])
def test_unsafe_or_incoherent_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ThermalConfig(**kwargs)
