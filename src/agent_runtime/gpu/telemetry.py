"""GPU telemetry model (P2S-GPU-RESOURCE-SAFETY-001, GPU-R02 and GPU-R03).

Contract:
- A ``GpuSample`` is immutable and carries where it came from, when it was taken (monotonic clock),
  which physical GPU it describes (UUID, never the CUDA index) and how far it can be trusted.
- A metric that could not be read is ``None``. It is never ``0`` and never an estimate.
- ``quality`` is ``INVALID`` when identity, temperature or memory is missing or implausible. ``PARTIAL`` means
  those three are good and only an optional metric (utilisation, power, power limit, fan) is missing: it IS
  enough to admit work, because the decision rests on temperature and memory. ``VALID`` has them all.
  The thermal policy re-checks the temperature itself and never trusts the label alone.
- A source never raises from ``read``. A failure becomes an ``INVALID`` sample that says why.

This module only models and validates samples. It reads nothing from the machine and writes nothing.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from typing import Protocol

NS_PER_S = 1_000_000_000
TEMP_MIN_C = 0.0          # NVML reports 0 for "no reading" on some boards; treated as invalid below
TEMP_MAX_C = 125.0        # above this the reading is a driver glitch, not a temperature


class Quality(enum.Enum):
    VALID = "VALID"
    PARTIAL = "PARTIAL"
    INVALID = "INVALID"


@dataclass(frozen=True)
class GpuSample:
    uuid: str | None
    name: str | None
    taken_ns: int
    source: str
    quality: Quality
    temp_c: float | None = None
    hotspot_c: float | None = None
    mem_temp_c: float | None = None
    vram_total_mib: float | None = None
    vram_used_mib: float | None = None
    util_gpu_pct: float | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    fan_pct: float | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def vram_free_mib(self) -> float | None:
        if self.vram_total_mib is None or self.vram_used_mib is None:
            return None
        return self.vram_total_mib - self.vram_used_mib

    def age_s(self, now_ns: int) -> float:
        """Seconds since the sample was taken. Negative ages (clock mix-up) read as infinitely old."""
        delta = now_ns - self.taken_ns
        return math.inf if delta < 0 else delta / NS_PER_S


class TelemetrySource(Protocol):
    def read(self, now_ns: int) -> GpuSample: ...


def invalid_sample(now_ns: int, source: str, reason: str, *, uuid: str | None = None,
                   name: str | None = None) -> GpuSample:
    """The sample a source returns when it cannot measure. Carries the reason, no numbers."""
    return GpuSample(uuid=uuid, name=name, taken_ns=now_ns, source=source, quality=Quality.INVALID, notes=(reason,))


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def grade(sample_fields: dict, *, expected_uuid: str | None) -> tuple[Quality, tuple[str, ...]]:
    """Decide the quality of the fields a source collected, and name every reason for a downgrade."""
    notes: list[str] = []
    uuid = sample_fields.get("uuid")
    temp = sample_fields.get("temp_c")
    total = sample_fields.get("vram_total_mib")
    used = sample_fields.get("vram_used_mib")
    invalid = False
    if not uuid:
        notes.append("GPU identity unknown")
        invalid = True
    elif expected_uuid is not None and uuid != expected_uuid:
        notes.append(f"GPU identity mismatch: expected {expected_uuid}, got {uuid}")
        invalid = True
    if not _finite(temp):
        notes.append("temperature unavailable")
        invalid = True
    elif not (TEMP_MIN_C < temp < TEMP_MAX_C):
        notes.append(f"temperature out of range: {temp}")
        invalid = True
    if not (_finite(total) and _finite(used)):
        notes.append("VRAM unavailable")
        invalid = True
    elif total <= 0 or used < 0 or used > total:
        notes.append(f"VRAM inconsistent: used {used} of {total}")
        invalid = True
    if invalid:
        return Quality.INVALID, tuple(notes)
    optional = ("util_gpu_pct", "power_w", "power_limit_w", "fan_pct")
    missing = [k for k in optional if not _finite(sample_fields.get(k))]
    if missing:
        notes.append("not available: " + ", ".join(missing))
        return Quality.PARTIAL, tuple(notes)
    return Quality.VALID, tuple(notes)
