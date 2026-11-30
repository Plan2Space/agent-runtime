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
    after = run(p, [60.0] * 62, start_s=500.0)                  # reset clears the latch, NOT the 120 s cool-down
    assert not after[0].admit_new_heavy and after[0].state is S.RECOVERING
    assert after[-1].admit_new_heavy and after[-1].state is S.NORMAL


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


# ---- findings of the independent review of #94 -------------------------------------------------------------

from agent_runtime.gpu.telemetry import GpuSample, Quality  # noqa: E402


def test_two_fresh_samples_120_s_apart_with_nothing_between_do_not_reopen():
    p = ThermalPolicy()
    run(p, [80.0], start_s=0.0)
    first = run(p, [70.0], start_s=2.0)[0]
    second = run(p, [70.0], start_s=122.0)[0]          # no sample in between: the cool-down was not continuous
    assert not first.admit_new_heavy and not second.admit_new_heavy and second.state is S.RECOVERING


def test_a_gap_longer_than_the_stale_limit_restarts_the_count_even_with_both_ends_cool():
    p = ThermalPolicy()
    run(p, [80.0])
    run(p, [70.0] * 30, start_s=102.0)                  # 58 s cool
    d = run(p, [70.0] * 40, start_s=170.0)               # 8 s hole (> 6 s), then 78 s more: never 120 s straight
    assert not any(x.admit_new_heavy for x in d)


@pytest.mark.parametrize("hot,expect_stop", [(83.0, True), (80.0, False)])
def test_losing_the_sensor_keeps_the_standing_request(hot, expect_stop):
    p = ThermalPolicy()
    run(p, [hot])
    lost = p.evaluate(None, 110 * NS_PER_S)
    assert not lost.admit_new_heavy and lost.request_reduce and lost.request_stop is expect_stop
    assert p.evaluate(invalid_sample(112 * NS_PER_S, "nvml", "gone"), 112 * NS_PER_S).request_reduce


def test_a_request_that_was_never_made_is_not_invented_when_the_sensor_is_lost():
    d = ThermalPolicy().evaluate(None, 5 * NS_PER_S)
    assert not d.request_reduce and not d.request_stop and not d.admit_new_heavy


def test_a_good_cool_reading_after_a_gap_clears_the_standing_request():
    p = ThermalPolicy()
    run(p, [83.0])
    run(p, [70.0], start_s=104.0)
    assert not p.evaluate(None, 110 * NS_PER_S).request_stop


def test_partial_quality_is_enough_to_admit_because_the_decision_rests_on_temperature_and_memory():
    s = make_sample(100 * NS_PER_S, 60.0, with_optional=False)
    assert s.quality is Quality.PARTIAL
    assert ThermalPolicy().evaluate(s, 100 * NS_PER_S).admit_new_heavy


@pytest.mark.parametrize("temp", [float("nan"), float("inf"), -1.0, 0.0, 125.0, 300.0])
def test_the_quality_label_is_not_trusted_for_the_temperature(temp):
    s = GpuSample(uuid=FAKE_UUID, name="x", taken_ns=100 * NS_PER_S, source="fake", quality=Quality.VALID, temp_c=temp,
                  vram_total_mib=16303.0, vram_used_mib=100.0)
    d = ThermalPolicy().evaluate(s, 100 * NS_PER_S)
    assert not d.admit_new_heavy and d.reasons == (REASON_TELEMETRY,) and "implausible" in d.detail


@pytest.mark.parametrize("kwargs", [dict(stale_after_s=float("nan")), dict(block_c=float("inf")), dict(resume_hold_s=float("inf")),
                                    dict(alert_c=float("nan")), dict(latch_window_s=float("nan")),
                                    dict(block_hysteresis_c=0.0), dict(block_hysteresis_c=4.0), dict(latch_window_s=0)])
def test_non_finite_or_incoherent_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ThermalConfig(**kwargs)


def test_an_hour_old_sample_cannot_be_admitted_by_a_loose_config():
    with pytest.raises(ValueError):
        ThermalConfig(stale_after_s=float("nan"))
    p = ThermalPolicy()
    assert not p.evaluate(make_sample(0, 50.0), 3600 * NS_PER_S).admit_new_heavy


def test_reset_does_not_open_the_gate_before_the_cool_down_is_served():
    p = ThermalPolicy()
    run(p, [83.0, 70.0], start_s=0.0)
    p.reset()
    assert run(p, [77.0], start_s=10.0)[0].state is S.RECOVERING and not run(p, [77.0], start_s=12.0)[0].admit_new_heavy


def test_a_blocking_reading_leaves_the_gate_shut_until_the_cool_down_even_after_the_first_incident():
    p = ThermalPolicy()
    d = run(p, [83.0, 70.0])
    assert d[0].state is S.BLOCKED and not d[1].admit_new_heavy and d[1].state is S.RECOVERING


@pytest.mark.parametrize("reheat", [79.0, 83.0])
def test_reheating_throws_away_the_cool_count_that_was_building(reheat):
    p = ThermalPolicy()
    run(p, [80.0])
    run(p, [70.0] * 45, start_s=102.0)                  # ~88 s cool
    run(p, [reheat], start_s=192.0)
    ds = run(p, [70.0] * 40, start_s=194.0)             # 78 s: with the old count it would have reopened
    assert not any(x.admit_new_heavy for x in ds)


def test_the_stop_request_has_hysteresis_and_a_dip_is_not_a_second_incident():
    p = ThermalPolicy()
    d = run(p, [83.0, 81.0, 83.0])
    assert [x.state for x in d] == [S.BLOCKED, S.BLOCKED, S.BLOCKED]            # 81 is still inside the 2 C band
    assert d[1].request_stop
    after = run(p, [79.9], start_s=110.0)[0]
    assert not after.request_stop and after.request_reduce                      # out of the band: stop off, reduce on


def test_one_lost_sample_inside_an_incident_does_not_count_as_a_second_incident():
    p = ThermalPolicy()
    run(p, [83.0])
    p.evaluate(None, 105 * NS_PER_S)
    d = run(p, [83.0], start_s=107.0)[0]
    assert d.state is S.BLOCKED                         # not LATCHED


def test_incidents_far_apart_are_not_counted_together():
    p = ThermalPolicy(ThermalConfig(latch_window_s=1000.0))
    run(p, [83.0], start_s=0.0)
    run(p, [70.0] * 65, start_s=2.0)
    d = run(p, [83.0], start_s=2000.0)[0]
    assert d.state is S.BLOCKED
    run(p, [70.0] * 65, start_s=2002.0)
    assert run(p, [83.0], start_s=2300.0)[0].state is S.LATCHED                   # two inside the 1000 s window


def test_reset_forgets_the_incidents():
    p = ThermalPolicy()
    run(p, [83.0])
    run(p, [70.0] * 65, start_s=102.0)
    assert run(p, [83.0], start_s=300.0)[0].state is S.LATCHED
    p.reset()
    run(p, [70.0] * 65, start_s=400.0)
    assert run(p, [83.0], start_s=600.0)[0].state is S.BLOCKED


def test_the_latch_stays_visible_while_the_sensor_is_lost():
    p = ThermalPolicy()
    run(p, [83.0])
    run(p, [70.0] * 65, start_s=102.0)
    run(p, [83.0], start_s=300.0)
    d = p.evaluate(None, 310 * NS_PER_S)
    assert d.state is S.LATCHED and d.reasons == (REASON_TELEMETRY, REASON_THERMAL)


def test_state_survives_an_export_and_import():
    a = ThermalPolicy()
    run(a, [83.0])
    saved = a.export_state(110 * NS_PER_S)
    b = ThermalPolicy()
    b.import_state(saved, 111 * NS_PER_S)
    assert b.evaluate(None, 112 * NS_PER_S).request_stop                       # the standing request came across
    d = b.evaluate(make_sample(113 * NS_PER_S, 70.0), 113 * NS_PER_S)
    assert not d.admit_new_heavy and d.state is S.RECOVERING


def test_a_reboot_keeps_the_restriction_and_restarts_the_cool_count():
    a = ThermalPolicy()
    run(a, [83.0])
    run(a, [70.0] * 55, start_s=102.0)                  # ~108 s cool, saved far in the "future"
    saved = a.export_state(10_000 * NS_PER_S)
    b = ThermalPolicy()
    b.import_state(saved, 5 * NS_PER_S)                 # the clock restarted: 5 s after boot
    d = b.evaluate(make_sample(5 * NS_PER_S, 70.0), 5 * NS_PER_S)
    assert not d.admit_new_heavy and d.state is S.RECOVERING and d.resume_in_s == pytest.approx(120.0)
    assert b.export_state(5 * NS_PER_S)["block_times"] and max(b.export_state(5 * NS_PER_S)["block_times"]) <= 5 * NS_PER_S


def test_importing_no_record_means_a_clean_start():
    p = ThermalPolicy()
    p.import_state(None, 1)
    assert run(p, [60.0])[0].admit_new_heavy


@pytest.mark.parametrize("bad", [{}, {"restricted": True}, {"restricted": "yes"}, {"block_times": [1], "saved_ns": 1}, [], "x", 5])
def test_a_record_that_cannot_be_read_closes_the_gate(bad):
    p = ThermalPolicy()
    p.import_state(bad, 100 * NS_PER_S)
    d = run(p, [55.0])[0]
    assert not d.admit_new_heavy and d.state is S.LATCHED


def test_a_different_boot_keeps_the_restriction_even_when_the_saved_clock_looks_older():
    a = ThermalPolicy()
    run(a, [83.0], start_s=0.0)
    run(a, [70.0] * 20, start_s=2.0)
    saved = a.export_state(42 * NS_PER_S)
    b = ThermalPolicy()
    b.import_state(saved, 5_000 * NS_PER_S, same_boot=False)          # uptime now larger than the saved one
    d = b.evaluate(make_sample(5_000 * NS_PER_S, 70.0), 5_000 * NS_PER_S)
    assert not d.admit_new_heavy and d.resume_in_s == pytest.approx(120.0)


def test_a_saved_state_older_than_the_stale_limit_does_not_carry_a_cool_count():
    a = ThermalPolicy()
    run(a, [83.0], start_s=0.0)
    run(a, [70.0] * 25, start_s=2.0)                  # about 48 s of cool, last mark at 50 s
    saved = a.export_state(50 * NS_PER_S)
    b = ThermalPolicy()
    b.import_state(saved, 150 * NS_PER_S)             # 100 s later with nothing in between
    d = b.evaluate(make_sample(150 * NS_PER_S, 70.0), 150 * NS_PER_S)
    assert not d.admit_new_heavy and d.resume_in_s == pytest.approx(120.0)


def test_a_reboot_is_detected_from_the_clock_even_when_the_saved_cool_marks_look_plausible():
    a = ThermalPolicy()
    run(a, [83.0], start_s=0.0)
    run(a, [70.0] * 6, start_s=2.0)                    # cool marks at 2 s and 12 s: both would fit a "now" of 15 s
    saved = a.export_state(10_000 * NS_PER_S)          # saved long "after" the new boot time
    b = ThermalPolicy()
    b.import_state(saved, 15 * NS_PER_S)               # 3 s after the last cool mark: no gap to explain a restart
    d = b.evaluate(make_sample(15 * NS_PER_S, 70.0), 15 * NS_PER_S)
    assert d.state is S.RECOVERING and d.resume_in_s == pytest.approx(120.0)      # restarted, not 107 s left
