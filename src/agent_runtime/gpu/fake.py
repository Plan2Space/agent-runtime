"""Scripted telemetry for tests and replays. No hardware, no sleeping, no clock of its own.

``ScriptedSource`` plays a list of steps. Each step is either a temperature, a ready-made ``GpuSample``,
or a failure marker. Simulated heat here is a number in a test; nothing in this module touches a GPU.
"""

from __future__ import annotations

from collections.abc import Iterable

from .telemetry import GpuSample, Quality, grade, invalid_sample

FAKE_UUID = "GPU-00000000-0000-0000-0000-000000000000"
FAIL = "FAIL"


def make_sample(now_ns: int, temp_c: float | None, *, uuid: str | None = FAKE_UUID, total_mib: float = 16303.0,
                used_mib: float = 4000.0, source: str = "fake", with_optional: bool = True) -> GpuSample:
    fields = {"uuid": uuid, "temp_c": temp_c, "vram_total_mib": total_mib, "vram_used_mib": used_mib}
    if with_optional:
        fields.update(util_gpu_pct=10.0, power_w=120.0, power_limit_w=360.0, fan_pct=35.0)
    quality, notes = grade(fields, expected_uuid=None)
    return GpuSample(uuid=uuid, name="Fake GPU", taken_ns=now_ns, source=source, quality=quality,
                     temp_c=temp_c, vram_total_mib=total_mib, vram_used_mib=used_mib,
                     util_gpu_pct=fields.get("util_gpu_pct"), power_w=fields.get("power_w"),
                     power_limit_w=fields.get("power_limit_w"), fan_pct=fields.get("fan_pct"), notes=notes)


class ScriptedSource:
    source_name = "fake"

    def __init__(self, steps: Iterable[float | GpuSample | str | None]):
        self._steps = list(steps)
        self._i = 0

    def read(self, now_ns: int) -> GpuSample:
        if self._i >= len(self._steps):
            return invalid_sample(now_ns, self.source_name, "script exhausted")
        step = self._steps[self._i]
        self._i += 1
        if step == FAIL:
            return invalid_sample(now_ns, self.source_name, "scripted failure")
        if isinstance(step, GpuSample):
            return step
        return make_sample(now_ns, step)


__all__ = ["ScriptedSource", "make_sample", "FAKE_UUID", "FAIL", "Quality"]
