"""Thermal admission policy as a pure function of samples and time (GPU-R03, GPU-R04, GPU-R05).

This module decides nothing about processes. It answers one question: "may NEW heavy GPU work start
now, and should the work already running be asked to back off?" It is not wired to any executor in
this change; the arbiter (GS-04) will consume it.

Contract:
- ``evaluate(sample, now_ns)`` is the only entry point that moves state. The clock is an argument, so a
  replay of 74/75/78/82 degrees needs no GPU and no sleeping.
- Fail-closed: a missing, stale, invalid or wrong-identity sample blocks new heavy work.
- Latching: once the temperature reaches the hold threshold, admission stays closed until the
  temperature has been at or below ``resume_at_c`` for ``resume_hold_s`` seconds of CONTINUOUS valid,
  fresh samples. A gap in telemetry restarts that count.
- Repeated blocking incidents need an explicit ``reset()``: no loop of automatic restarts.
- The thresholds are conservative defaults, not manufacturer limits, and they are not a promise that
  software prevents hardware failure.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from .telemetry import NS_PER_S, GpuSample, Quality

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
    resume_at_c: float = 70.0
    resume_hold_s: float = 120.0
    stale_after_s: float = 6.0
    latch_after_blocks: int = 2

    def __post_init__(self) -> None:
        if not (self.resume_at_c < self.alert_c < self.no_increase_c < self.block_c):
            raise ValueError("thresholds must satisfy resume_at < alert < no_increase < block")
        if self.resume_hold_s <= 0 or self.stale_after_s <= 0 or self.latch_after_blocks < 1:
            raise ValueError("resume_hold_s, stale_after_s and latch_after_blocks must be positive")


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
    _block_episodes: int = field(default=0, init=False)
    _in_block: bool = field(default=False, init=False)
    _latched: bool = field(default=False, init=False)

    def reset(self) -> None:
        """The owner's explicit acknowledgement after a repeated incident. Clears every latch."""
        self._restricted = False
        self._cool_since_ns = None
        self._block_episodes = 0
        self._in_block = False
        self._latched = False

    def export_state(self, now_ns: int) -> dict:
        """The latches, so another process or a restart picks up where this one stopped."""
        return {"restricted": self._restricted, "cool_since_ns": self._cool_since_ns, "block_episodes": self._block_episodes,
                "in_block": self._in_block, "latched": self._latched, "saved_ns": now_ns}

    def import_state(self, state: dict | None, now_ns: int) -> None:
        """Restore latches. A saved clock ahead of now means a reboot (monotonic time restarted): keep the
        restriction but restart the cool count, never assume it was already cool."""
        if not state:
            return
        self._restricted = bool(state.get("restricted", False))
        self._block_episodes = int(state.get("block_episodes", 0))
        self._in_block = bool(state.get("in_block", False))
        self._latched = bool(state.get("latched", False))
        cool, saved = state.get("cool_since_ns"), int(state.get("saved_ns", 0))
        self._cool_since_ns = cool if (cool is not None and saved <= now_ns and cool <= now_ns) else None

    def evaluate(self, sample: GpuSample | None, now_ns: int) -> Decision:
        problem = self._telemetry_problem(sample, now_ns)
        if problem is not None:
            self._cool_since_ns = None          # a gap breaks "continuous"
            self._in_block = False
            return Decision(ThermalState.LATCHED if self._latched else ThermalState.TELEMETRY_BLOCKED,
                            False, False, False, (REASON_TELEMETRY,) + ((REASON_THERMAL,) if self._latched else ()),
                            problem)
        temp = sample.temp_c  # type: ignore[union-attr]  # _telemetry_problem guarantees a sample with a temperature
        cfg = self.config
        if temp >= cfg.block_c:
            if not self._in_block:
                self._in_block = True
                self._block_episodes += 1
                if self._block_episodes >= cfg.latch_after_blocks:
                    self._latched = True
            self._restricted = True
            self._cool_since_ns = None
            state = ThermalState.LATCHED if self._latched else ThermalState.BLOCKED
            return Decision(state, False, True, True, (REASON_THERMAL,), f"{temp:.0f} C at or above {cfg.block_c:.0f} C")
        self._in_block = False
        if temp >= cfg.no_increase_c:
            self._restricted = True
            self._cool_since_ns = None
            return Decision(ThermalState.LATCHED if self._latched else ThermalState.NO_INCREASE, False, True, False,
                            (REASON_THERMAL,), f"{temp:.0f} C at or above {cfg.no_increase_c:.0f} C")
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
            return Decision(state, False, False, False, (REASON_THERMAL,),
                            f"{temp:.0f} C, waiting for {cfg.resume_at_c:.0f} C or less")
        if self._cool_since_ns is None:
            self._cool_since_ns = now_ns
        held = (now_ns - self._cool_since_ns) / NS_PER_S
        if self._latched:
            return Decision(ThermalState.LATCHED, False, False, False, (REASON_THERMAL,),
                            "repeated thermal incident: explicit reset required")
        if held >= cfg.resume_hold_s:
            self._restricted = False
            self._cool_since_ns = None
            return Decision(ThermalState.NORMAL, True, False, False, (), f"{temp:.0f} C after {held:.0f} s cool")
        return Decision(state, False, False, False, (REASON_THERMAL,),
                        f"{temp:.0f} C, cool for {held:.0f} of {cfg.resume_hold_s:.0f} s", cfg.resume_hold_s - held)

    def _telemetry_problem(self, sample: GpuSample | None, now_ns: int) -> str | None:
        if sample is None:
            return "no sample"
        if sample.quality is Quality.INVALID or sample.temp_c is None:
            return "invalid sample: " + ("; ".join(sample.notes) or "no reason given")
        if self.expected_uuid is not None and sample.uuid != self.expected_uuid:
            return f"GPU identity mismatch: expected {self.expected_uuid}, got {sample.uuid}"
        age = sample.age_s(now_ns)
        if age > self.config.stale_after_s:
            return f"stale sample: {age:.1f} s old, limit {self.config.stale_after_s:.0f} s"
        return None
