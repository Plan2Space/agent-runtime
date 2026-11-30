"""Thermal admission policy as a pure function of samples and time (GPU-R03, GPU-R04, GPU-R05).

This module decides nothing about processes. It answers one question: "may NEW heavy GPU work start
now, and should the work already running be asked to back off?" It is not wired to any executor in
this change; the arbiter (GS-04) consumes it.

Contract:
- ``evaluate(sample, now_ns)`` is the only entry point that moves state. The clock is an argument, so a
  replay of 74/75/78/82 degrees needs no GPU and no sleeping.
- Fail-closed: a missing, stale, invalid, non-finite, implausible or wrong-identity sample blocks new heavy
  work. The quality label is not trusted: the temperature itself is checked here.
- Latching: once the temperature reaches the hold threshold, admission stays closed until the temperature
  has been at or below ``resume_at_c`` for ``resume_hold_s`` seconds of CONTINUOUS valid samples. "Continuous"
  means no gap longer than ``stale_after_s`` between two cool samples; a gap restarts the count.
- Losing the sensor never withdraws a request that was already standing: if the last good reading asked to
  reduce or stop, the next decisions keep asking until a good reading says otherwise.
- The stop request has hysteresis (on at ``block_c``, off below ``block_c - block_hysteresis_c``), and a brief
  dip or a lost sample inside one incident does not count as a second incident.
- Repeated blocking incidents (``latch_after_blocks`` within ``latch_window_s``) need an explicit ``reset()``.
  ``reset()`` clears the incident count only: the 120 s cool-down still has to be served afterwards.
- The thresholds are conservative defaults, not manufacturer limits, and not a promise that software prevents
  hardware failure.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field

from .telemetry import NS_PER_S, TEMP_MAX_C, TEMP_MIN_C, GpuSample, Quality

MAX_STALE_AFTER_S = 30.0       # a reading older than this is never "fresh", whatever the configuration says
REASON_TELEMETRY = "GPU_TELEMETRY_UNAVAILABLE"
REASON_THERMAL = "GPU_THERMAL_HOLD"


class ThermalState(enum.Enum):
    NORMAL = "NORMAL"
    ALERT = "ALERT"                    # warn; admission still open
    NO_INCREASE = "NO_INCREASE"        # do not raise the load; ask running work to reduce
    BLOCKED = "BLOCKED"                # no admission; ask running managed work to stop at a safe point
    TELEMETRY_BLOCKED = "TELEMETRY_BLOCKED"
    RECOVERING = "RECOVERING"          # was hot; cool, waiting out the hold period
    LATCHED = "LATCHED"                # repeated incident; explicit reset needed


@dataclass(frozen=True)
class ThermalConfig:
    alert_c: float = 75.0
    no_increase_c: float = 78.0
    block_c: float = 82.0
    block_hysteresis_c: float = 2.0
    resume_at_c: float = 70.0
    resume_hold_s: float = 120.0
    stale_after_s: float = 6.0
    latch_after_blocks: int = 2
    latch_window_s: float = 3600.0

    def __post_init__(self) -> None:
        numbers = (self.alert_c, self.no_increase_c, self.block_c, self.block_hysteresis_c, self.resume_at_c,
                   self.resume_hold_s, self.stale_after_s, self.latch_window_s)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in numbers):
            raise ValueError("every threshold and duration must be a finite number")
        if not (self.resume_at_c < self.alert_c < self.no_increase_c < self.block_c):
            raise ValueError("thresholds must satisfy resume_at < alert < no_increase < block")
        if not (0 < self.block_hysteresis_c < self.block_c - self.no_increase_c):
            raise ValueError("block_hysteresis_c must be positive and smaller than block_c - no_increase_c")
        if self.resume_hold_s <= 0 or self.stale_after_s <= 0 or self.latch_window_s <= 0 or self.latch_after_blocks < 1:
            raise ValueError("resume_hold_s, stale_after_s, latch_window_s and latch_after_blocks must be positive")
        if (self.alert_c > 75.0 or self.no_increase_c > 78.0 or self.block_c > 82.0 or self.resume_at_c > 70.0
                or self.resume_hold_s < 120.0 or self.latch_after_blocks > 5):
            raise ValueError("thresholds may only be set at or below 75/78/82/70 C, and the cool-down at 120 s or more "
                             "(P2S-GPU-RESOURCE-SAFETY-001 GPU-R04, GPU-R05)")
        if self.stale_after_s > MAX_STALE_AFTER_S:
            raise ValueError(f"stale_after_s above {MAX_STALE_AFTER_S:.0f} s would admit work on a stale reading")


@dataclass(frozen=True)
class Decision:
    state: ThermalState
    admit_new_heavy: bool
    request_reduce: bool
    request_stop: bool
    reasons: tuple[str, ...]
    detail: str
    resume_in_s: float | None = None


@dataclass
class ThermalPolicy:
    config: ThermalConfig = field(default_factory=ThermalConfig)
    expected_uuid: str | None = None
    _restricted: bool = field(default=False, init=False)
    _cool_since_ns: int | None = field(default=None, init=False)
    _last_cool_ns: int | None = field(default=None, init=False)
    _block_times: list = field(default_factory=list, init=False)
    _in_block: bool = field(default=False, init=False)
    _latched: bool = field(default=False, init=False)
    _last_reduce: bool = field(default=False, init=False)
    _last_stop: bool = field(default=False, init=False)
    _last_taken_ns: int | None = field(default=None, init=False)

    def reset(self) -> None:
        """The owner's explicit acknowledgement after a repeated incident. Clears the incident count and the
        latch, but NOT the cool-down: the GPU still has to be at or below ``resume_at_c`` for the full hold."""
        self._latched = False
        self._block_times = []
        self._in_block = False
        self._restricted = True
        self._cool_since_ns = None
        self._last_cool_ns = None

    def export_state(self, now_ns: int) -> dict:
        """The latches, so another process or a restart picks up where this one stopped."""
        return {"restricted": self._restricted, "cool_since_ns": self._cool_since_ns, "last_cool_ns": self._last_cool_ns,
                "block_times": list(self._block_times), "in_block": self._in_block, "latched": self._latched,
                "last_reduce": self._last_reduce, "last_stop": self._last_stop, "last_taken_ns": self._last_taken_ns,
                "saved_ns": now_ns}

    @staticmethod
    def valid_state(state: object) -> bool:
        """Is this a complete, well-typed record? Anything else must not be read as "clean"."""
        if not isinstance(state, dict):
            return False
        flags = ("restricted", "in_block", "latched", "last_reduce", "last_stop")
        ints_or_none = ("cool_since_ns", "last_cool_ns")
        if not all(isinstance(state.get(k), bool) for k in flags):
            return False
        if not all(state.get(k) is None or (isinstance(state.get(k), int) and not isinstance(state.get(k), bool)) for k in ints_or_none):
            return False
        times = state.get("block_times")
        saved = state.get("saved_ns")
        return (isinstance(times, list) and all(isinstance(t, int) and not isinstance(t, bool) for t in times)
                and isinstance(saved, int) and not isinstance(saved, bool))

    def fail_closed(self) -> None:
        """State that could not be read: shut the gate and latch it. Only the owner's ``reset()`` plus a full
        cool-down opens it again."""
        self._restricted = True
        self._latched = True
        self._cool_since_ns = None
        self._last_cool_ns = None

    def import_state(self, state: dict | None, now_ns: int, *, same_boot: bool = True) -> None:
        """Restore latches. A different boot, a saved clock ahead of now, or a gap longer than ``stale_after_s``
        since the state was saved means the cool count is not continuous: keep every restriction and incident, but
        restart the count, never assume it was already cool."""
        if state is None:
            return                              # no record at all: a new file, clean
        if not self.valid_state(state):
            self.fail_closed()                  # a record that cannot be read is not "clean"
            return
        saved = int(state.get("saved_ns", 0))
        rebooted = (not same_boot) or saved > now_ns or (now_ns - saved) / NS_PER_S > self.config.stale_after_s
        self._restricted = bool(state.get("restricted", False))
        self._in_block = bool(state.get("in_block", False))
        self._latched = bool(state.get("latched", False))
        self._last_reduce = bool(state.get("last_reduce", False))
        self._last_stop = bool(state.get("last_stop", False))
        self._block_times = [min(int(t), now_ns) for t in state.get("block_times", [])]
        taken = state.get("last_taken_ns")
        self._last_taken_ns = taken if (isinstance(taken, int) and not isinstance(taken, bool) and not rebooted) else None
        cool, last = state.get("cool_since_ns"), state.get("last_cool_ns")
        ok = not rebooted and cool is not None and last is not None and cool <= now_ns and last <= now_ns
        self._cool_since_ns = cool if ok else None
        self._last_cool_ns = last if ok else None

    def evaluate(self, sample: GpuSample | None, now_ns: int) -> Decision:
        problem = self._telemetry_problem(sample, now_ns)
        if problem is not None:
            self._cool_since_ns = None          # a gap breaks "continuous"
            self._last_cool_ns = None
            # the incident, if any, goes on through the gap; a standing request to reduce or stop stands
            return Decision(ThermalState.LATCHED if self._latched else ThermalState.TELEMETRY_BLOCKED, False,
                            self._last_reduce, self._last_stop,
                            (REASON_TELEMETRY,) + ((REASON_THERMAL,) if self._latched else ()), problem)
        temp = sample.temp_c  # type: ignore[union-attr]  # _telemetry_problem guarantees a finite temperature
        self._last_taken_ns = sample.taken_ns if self._last_taken_ns is None else max(self._last_taken_ns, sample.taken_ns)
        cfg = self.config
        blocking = temp >= cfg.block_c or (self._in_block and temp >= cfg.block_c - cfg.block_hysteresis_c)
        if blocking:
            if not self._in_block:
                self._in_block = True
                window = cfg.latch_window_s * NS_PER_S
                self._block_times = [t for t in self._block_times if now_ns - t <= window] + [now_ns]
                if len(self._block_times) >= cfg.latch_after_blocks:
                    self._latched = True
            self._restricted = True
            self._cool_since_ns = None
            self._last_cool_ns = None
            self._last_reduce, self._last_stop = True, True
            return Decision(ThermalState.LATCHED if self._latched else ThermalState.BLOCKED, False, True, True,
                            (REASON_THERMAL,), f"{temp:.0f} C at or above {cfg.block_c:.0f} C")
        self._in_block = False
        self._last_stop = False
        if temp >= cfg.no_increase_c:
            self._restricted = True
            self._cool_since_ns = None
            self._last_cool_ns = None
            self._last_reduce = True
            return Decision(ThermalState.LATCHED if self._latched else ThermalState.NO_INCREASE, False, True, False,
                            (REASON_THERMAL,), f"{temp:.0f} C at or above {cfg.no_increase_c:.0f} C")
        self._last_reduce = False
        if self._restricted or self._latched:
            return self._cooling(temp, now_ns)
        if temp >= cfg.alert_c:
            return Decision(ThermalState.ALERT, True, False, False, (), f"{temp:.0f} C at or above {cfg.alert_c:.0f} C")
        return Decision(ThermalState.NORMAL, True, False, False, (), f"{temp:.0f} C")

    def _cooling(self, temp: float, now_ns: int) -> Decision:
        cfg = self.config
        state = ThermalState.LATCHED if self._latched else ThermalState.RECOVERING
        if temp > cfg.resume_at_c:
            self._cool_since_ns = None
            self._last_cool_ns = None
            return Decision(state, False, False, False, (REASON_THERMAL,),
                            f"{temp:.0f} C, waiting for {cfg.resume_at_c:.0f} C or less")
        gap = self._last_cool_ns is None or (now_ns - self._last_cool_ns) / NS_PER_S > cfg.stale_after_s or now_ns < self._last_cool_ns
        if self._cool_since_ns is None or gap:
            self._cool_since_ns = now_ns
        self._last_cool_ns = now_ns
        held = (now_ns - self._cool_since_ns) / NS_PER_S
        if self._latched:
            return Decision(ThermalState.LATCHED, False, False, False, (REASON_THERMAL,),
                            "repeated thermal incident: explicit reset required")
        if held >= cfg.resume_hold_s:
            self._restricted = False
            self._cool_since_ns = None
            self._last_cool_ns = None
            return Decision(ThermalState.NORMAL, True, False, False, (), f"{temp:.0f} C after {held:.0f} s cool")
        return Decision(state, False, False, False, (REASON_THERMAL,),
                        f"{temp:.0f} C, cool for {held:.0f} of {cfg.resume_hold_s:.0f} s", cfg.resume_hold_s - held)

    def _telemetry_problem(self, sample: GpuSample | None, now_ns: int) -> str | None:
        if sample is None:
            return "no sample"
        if sample.quality is Quality.INVALID or sample.temp_c is None:
            return "invalid sample: " + ("; ".join(sample.notes) or "no reason given")
        if not math.isfinite(sample.temp_c) or not (TEMP_MIN_C < sample.temp_c < TEMP_MAX_C):
            return f"implausible temperature: {sample.temp_c}"
        if self.expected_uuid is not None and sample.uuid != self.expected_uuid:
            return f"GPU identity mismatch: expected {self.expected_uuid}, got {sample.uuid}"
        age = sample.age_s(now_ns)
        if age > self.config.stale_after_s:
            return f"stale sample: {age:.1f} s old, limit {self.config.stale_after_s:.0f} s"
        if self._last_taken_ns is not None and sample.taken_ns < self._last_taken_ns:
            return "out-of-order sample: older than a reading already evaluated"
        return None
