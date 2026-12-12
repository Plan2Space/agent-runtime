"""Peak meter for a peak probe (GPU-SAFETY amendment, Fase 1 FA-08).

Runs inside the probe's own lease (``gpu_slot(..., peak_probe=True)``). The caller feeds it one NVML sample at a time
(``observe()``, every ~0.5 s from a thread of its own); the meter keeps the peak of the VRAM used on the whole GPU
against the baseline taken before the load, and stops the probe the moment it must:

- the delta crosses the declared ceiling        -> ``ABORTED_OVER_CEILING``
- telemetry is invalid (fail-closed, GPU-R03)  -> ``ABORTED_TELEMETRY``
- the probe runs past ``max_s``                -> ``ABORTED_TIMEOUT``

Stopping means calling ``unload`` once (for Ollama: ``keep_alive: 0``) and returning False, so the caller stops the
load and releases the lease. The meter only READS telemetry: it has no thermal, power, clock or fan control, and the
thermal policy stays with the arbiter. On Windows (WDDM) NVML gives no per-process VRAM, so the delta is the whole
GPU's and the probe is only admitted on an idle GPU.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass

from .telemetry import NS_PER_S, Quality


class Verdict(enum.Enum):
    PROVEN = "PROVEN"
    ABORTED_OVER_CEILING = "ABORTED_OVER_CEILING"
    ABORTED_TELEMETRY = "ABORTED_TELEMETRY"
    ABORTED_TIMEOUT = "ABORTED_TIMEOUT"


@dataclass(frozen=True)
class PeakRecord:
    model: str
    digest: str
    num_ctx: int
    workload: str
    verdict: Verdict
    baseline_mib: float
    peak_mib: float | None
    peak_delta_mib: float | None
    ceiling_mib: float
    duration_s: float
    samples: int
    max_temp_c: float | None
    abort_detail: str | None = None


class PeakMeter:
    def __init__(self, source, clock_ns: Callable[[], int], *, model: str, digest: str, num_ctx: int, workload: str,
                 ceiling_mib: float, baseline_mib: float, max_s: float, unload: Callable[[], bool]):
        if not model or not digest or not workload or num_ctx <= 0 or ceiling_mib <= 0 or max_s <= 0:
            raise ValueError("model, digest, workload and positive num_ctx, ceiling_mib and max_s are required")
        self._source, self._now, self._unload = source, clock_ns, unload
        self._meta = {"model": model, "digest": digest, "num_ctx": int(num_ctx), "workload": workload}
        self._ceiling, self._baseline, self._max_ns = float(ceiling_mib), float(baseline_mib), int(max_s * NS_PER_S)
        self._t0 = clock_ns()
        self._last = self._t0
        self._peak: float | None = None
        self._temp: float | None = None
        self._n = 0
        self._verdict: Verdict | None = None
        self._detail: str | None = None

    @property
    def aborted(self) -> bool:
        return self._verdict is not None

    def observe(self) -> bool:
        """Take one sample. True = keep going; False = the probe is stopped (the model was asked to unload)."""
        if self.aborted:
            return False
        now = self._now()
        sample = self._source.read(now)
        self._last = now
        if sample.quality is Quality.INVALID or sample.vram_used_mib is None:
            return self._abort(Verdict.ABORTED_TELEMETRY, "telemetry invalid: " + "; ".join(sample.notes or ()))
        self._n += 1
        self._peak = sample.vram_used_mib if self._peak is None else max(self._peak, sample.vram_used_mib)
        if sample.temp_c is not None:
            self._temp = sample.temp_c if self._temp is None else max(self._temp, sample.temp_c)
        if sample.vram_used_mib - self._baseline > self._ceiling:
            return self._abort(Verdict.ABORTED_OVER_CEILING, f"{sample.vram_used_mib - self._baseline:.0f} MiB over the "
                                                             f"baseline, ceiling {self._ceiling:.0f}")
        if now - self._t0 > self._max_ns:
            return self._abort(Verdict.ABORTED_TIMEOUT, f"probe ran past {self._max_ns / NS_PER_S:.0f} s")
        return True

    def _abort(self, verdict: Verdict, detail: str) -> bool:
        self._verdict, self._detail = verdict, detail
        try:
            unloaded = bool(self._unload())
        except Exception as exc:                                              # noqa: BLE001 - the abort stands anyway
            unloaded = False
            detail += f"; unload raised {type(exc).__name__}"
        self._detail = detail + ("" if unloaded else "; unload NOT confirmed: the caller must stop the load itself")
        return False

    def finish(self) -> PeakRecord:
        """The record. Without an abort the verdict is PROVEN; duration runs from the start to now (or to the abort)."""
        delta = None if self._peak is None else self._peak - self._baseline
        return PeakRecord(**self._meta, verdict=self._verdict or Verdict.PROVEN, baseline_mib=self._baseline,
                          peak_mib=self._peak, peak_delta_mib=delta, ceiling_mib=self._ceiling,
                          duration_s=((self._last if self.aborted else self._now()) - self._t0) / NS_PER_S,
                          samples=self._n, max_temp_c=self._temp,
                          abort_detail=self._detail)


__all__ = ["PeakMeter", "PeakRecord", "Verdict"]
