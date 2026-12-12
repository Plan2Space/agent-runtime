"""Peak meter for a peak probe (GPU-SAFETY amendment GPU-R17, Fase 1 FA-08).

A probe runs inside its own lease (``gpu_slot(..., peak_probe=key)``) and goes through four phases, each fed by the
caller one NVML sample at a time:

1. ``observe_base()`` before the load: at least ``BASE_SAMPLES`` samples; the pre baseline is their median and must be
   steady (spread <= ``BASE_SPREAD_MIB``), else the probe is INVALID before it starts.
2. ``start_load()``, ``confirm_loaded(/api/ps models)`` and ``observe()`` every ~0.5 s while the workload runs, then
   ``workload_done()`` when it completed. An independent timer calls ``watchdog()`` (no NVML read): a sampler that
   stalls longer than ``max_gap_s`` or a probe past ``max_s`` is aborted even if ``observe()`` is never called again.
3. ``stop()`` unloads the model (a clean end), or an abort does it: **cancel** the running request first (an unload
   usually waits for it), then **unload** (``keep_alive: 0``).
4. ``observe_post()`` after the unload: the post baseline (median of ``BASE_SAMPLES``). The VRAM must come back to
   the pre baseline (GPU-R07, tolerance ``RECOVERY_TOLERANCE_MIB``).

``finish()`` is ``PROVEN`` only with: steady pre and post baselines, load confirmed (model, digest and context in /api/ps),
workload completed, at least ``MIN_LOAD_SAMPLES``, post baseline back, and a positive delta. The delta is
``peak - min(pre, post, lowest load sample)``: a desktop that gave memory back meanwhile (by up to
``RECOVERY_TOLERANCE_MIB`` before the probe is INVALID) can only raise the delta, never hide part of the peak.
Anything else is ``FAILED`` (nothing reliable was measured), ``INVALID`` (contaminated: VRAM fell below the baseline,
did not come back, or the baseline was unsteady), ``OOM`` or one of the ``ABORTED_*`` verdicts.

The meter only READS telemetry: it has no thermal, power, clock or fan control. It stops the probe at the R04
no-increase threshold (78 C) and whenever the arbiter's ``advise()`` asks for a reduction or a stop, but the thermal
policy itself stays with the arbiter. On Windows (WDDM) NVML gives no per-process VRAM, so the delta is the whole
GPU's: the probe is only admitted on an idle GPU, and the arbiter holds one lease per GPU, so no other managed job
runs meanwhile. A load outside the arbiter shows up as a baseline that does not hold (INVALID).
"""

from __future__ import annotations

import enum
import hashlib
import json
import re
import statistics
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass

from .telemetry import NS_PER_S, Quality

MAX_PROBE_S = 600.0            # a probe is short and supervised (GPU-R16: no soak)
MAX_GAP_S = 2.0                # samples every ~0.5 s; four missed in a row = telemetry lost
BASE_SAMPLES = 5
BASE_SPREAD_MIB = 256.0
MIN_LOAD_SAMPLES = 10
MIN_PEAK_OF_LOAD = 0.75          # of the loaded size /api/ps reports; a run on the CPU shows a few MiB
MIN_ENGINE_PEAK_MIB = 512.0      # SketchUp/V-Ray doing GPU work takes far more than this
RECOVERY_TOLERANCE_MIB = 512.0  # same tolerance as the arbiter's hold (VRAM_RECOVERY_TOLERANCE_MIB)
NO_INCREASE_C = 78.0           # GPU-R04: at 78 C no load may grow; a probe only grows, so it stops


class Verdict(enum.Enum):
    PROVEN = "PROVEN"
    FAILED = "FAILED"
    INVALID = "INVALID"
    OOM = "OOM"
    ABORTED_OVER_CEILING = "ABORTED_OVER_CEILING"
    ABORTED_TELEMETRY = "ABORTED_TELEMETRY"
    ABORTED_TIMEOUT = "ABORTED_TIMEOUT"
    ABORTED_THERMAL = "ABORTED_THERMAL"


@dataclass(frozen=True)
class ProbeKey:
    """Everything that changes the VRAM of the same model. A proven peak is valid only for exactly this key."""

    model: str
    digest: str
    num_ctx: int
    workload_sha256: str
    driver: str
    ollama_version: str
    flash_attn: bool
    kv_cache_type: str
    num_parallel: int
    num_batch: int

    def __post_init__(self) -> None:
        if not self.model or len(self.digest) != 64 or len(self.workload_sha256) != 64:
            raise ValueError("model, a sha256 digest and a sha256 of the workload spec are required")
        if not self.driver or not self.ollama_version or not self.kv_cache_type:
            raise ValueError("driver, ollama_version and kv_cache_type are required")
        if min(self.num_ctx, self.num_parallel, self.num_batch) <= 0:
            raise ValueError("num_ctx, num_parallel and num_batch must be positive")

    def id(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class EngineKey:
    """A SketchUp build or a V-Ray render: what drives its VRAM. No engine commit and no single fixture, so a merge
    does not throw the proof away. Nothing records the commit either: neither the approval nor the peak record binds the
    engine's commit or the job file."""

    kind: str                       # "build" or "render"
    sketchup_version: str
    vray_version: str               # "" for a build
    scene_class: str                # e.g. "single-room": the size of scene the peak was measured with
    resolution: str                 # "1600x900" for a render, "" for a build
    render_device: str              # what V-Ray renders on: "cpu", "gpu_cuda" or "gpu_rtx"; "" for a build
    preset: str                     # the render's quality preset, e.g. "noise0.02"; "" for a build
    gpu_uuid: str
    driver: str

    def __post_init__(self) -> None:
        if self.kind not in ("build", "render"):
            raise ValueError("kind must be 'build' or 'render'")
        if not all((self.sketchup_version, self.scene_class, self.gpu_uuid, self.driver)):
            raise ValueError("sketchup_version, scene_class, gpu_uuid and driver are required")
        if self.kind == "render" and not (self.vray_version and re.fullmatch(r"[1-9]\d*x[1-9]\d*", self.resolution)):
            raise ValueError("a render key needs vray_version and a WxH resolution")
        if self.kind == "render" and not (self.render_device in ("cpu", "gpu_cuda", "gpu_rtx") and self.preset):
            raise ValueError("a render key needs render_device (cpu, gpu_cuda or gpu_rtx) and a preset")
        if self.kind == "build" and (self.vray_version or self.resolution or self.render_device or self.preset):
            raise ValueError("a build key has no vray_version, resolution, render_device or preset")

    @property
    def model(self) -> str:         # the name the arbiter's messages and events use for any key
        return f"engine:{self.kind}"

    @property
    def num_ctx(self) -> int:
        return 0

    def id(self) -> str:
        return hashlib.sha256(json.dumps({"engine": asdict(self)}, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class PeakRecord:
    key: ProbeKey
    verdict: Verdict
    detail: str
    baseline_pre_mib: float | None
    baseline_post_mib: float | None
    peak_mib: float | None
    peak_delta_mib: float | None
    ceiling_mib: float
    duration_s: float
    samples: int
    max_gap_s: float
    max_step_mib: float | None
    max_temp_c: float | None
    load_confirmed: bool
    workload_completed: bool
    vram_recovered: bool
    load_mib: float | None = None   # a model's loaded size as /api/ps reports it (not stored: checked before recording)
    fully_on_gpu: bool = False      # /api/ps size_vram == size (not stored: checked before recording; models only)


def peak_floor_mib(key, load_mib: float | None) -> float | None:
    """The smallest VRAM delta a real GPU run of ``key`` can show; None when it cannot be judged (no model size)."""
    if isinstance(key, EngineKey):
        return MIN_ENGINE_PEAK_MIB
    return None if load_mib is None else MIN_PEAK_OF_LOAD * load_mib


class PeakMeter:
    def __init__(self, source, clock_ns: Callable[[], int], key: ProbeKey, *, ceiling_mib: float, max_s: float,
                 cancel: Callable[[], bool], unload: Callable[[], bool], advise: Callable[[], object] | None = None,
                 max_gap_s: float = MAX_GAP_S):
        if ceiling_mib <= 0 or not 0 < max_s <= MAX_PROBE_S or not 0 < max_gap_s <= MAX_GAP_S:
            raise ValueError(f"ceiling_mib > 0, 0 < max_s <= {MAX_PROBE_S:.0f} and 0 < max_gap_s <= {MAX_GAP_S} required")
        self._source, self._now, self._key = source, clock_ns, key
        self._cancel, self._unload, self._advise = cancel, unload, advise
        self._ceiling, self._max_ns, self._gap_ns = float(ceiling_mib), int(max_s * NS_PER_S), int(max_gap_s * NS_PER_S)
        self._pre: list[float] = []
        self._post: list[float] = []
        self._base: float | None = None
        self._t0: int | None = None
        self._t_end: int | None = None
        self._last: int | None = None
        self._max_gap = 0
        self._prev: float | None = None
        self._step: float | None = None
        self._peak: float | None = None
        self._low: float | None = None
        self._temp: float | None = None
        self._n = 0
        self._loaded = self._done = self._stopped = False
        self._load_mib: float | None = None
        self._size_vram: tuple = (None, None)
        self._verdict: Verdict | None = None
        self._detail: str | None = None

    @property
    def aborted(self) -> bool:
        return self._verdict is not None

    # ---- phase 1: pre baseline -------------------------------------------------------------------------
    def observe_base(self) -> bool:
        if self._t0 is not None or self.aborted:
            return False
        s = self._source.read(self._now())
        if s.quality is Quality.INVALID or s.vram_used_mib is None:
            self._verdict, self._detail = Verdict.FAILED, "telemetry invalid while taking the pre baseline"
            return False
        self._pre.append(float(s.vram_used_mib))
        return True

    def start_load(self) -> None:
        """Freeze the pre baseline and start the clock. Raises if the baseline is missing or unsteady."""
        if len(self._pre) < BASE_SAMPLES:
            self._verdict, self._detail = Verdict.FAILED, f"pre baseline has {len(self._pre)} samples, {BASE_SAMPLES} needed"
            raise RuntimeError(self._detail)
        spread = max(self._pre) - min(self._pre)
        if spread > BASE_SPREAD_MIB:
            self._verdict = Verdict.INVALID
            self._detail = f"pre baseline unsteady: spread {spread:.0f} MiB > {BASE_SPREAD_MIB:.0f}"
            raise RuntimeError(self._detail)
        self._base = statistics.median(self._pre)
        self._t0 = self._last = self._now()

    # ---- phase 2: load ---------------------------------------------------------------------------------
    def confirm_loaded(self, ps_models: Iterable[Mapping]) -> bool:
        """``ps_models`` is the ``models`` list of Ollama's ``GET /api/ps``. Loaded means one entry whose ``name`` equals
        ``key.model`` exactly, whose ``digest`` equals the full sha256 ``key.digest`` and whose ``context_length``
        equals ``key.num_ctx``. Only those three are checked against the system; the other key fields (driver,
        Ollama version, flash-attn, KV type, num_parallel, num_batch, workload hash) are the caller's declaration.
        A mismatch aborts the probe as FAILED (cancel, then unload)."""
        for m in ps_models:
            if (m.get("name") == self._key.model and m.get("digest") == self._key.digest
                    and int(m.get("context_length") or 0) == self._key.num_ctx):
                self._loaded = True
                size = m.get("size")
                self._load_mib = size / 2**20 if isinstance(size, int) and size > 0 else None
                self._size_vram = (m.get("size_vram"), size)
                return True
        if not self.aborted:
            self._abort(Verdict.FAILED, f"/api/ps does not show {self._key.model} with digest {self._key.digest[:12]} "
                                        f"and context {self._key.num_ctx}")
        return False

    def confirm_running(self, running: bool) -> bool:
        """The load check of an ``EngineKey``: the caller saw its own SketchUp process alive. A model key is confirmed
        by ``/api/ps`` only (``confirm_loaded``). Not running aborts the probe as FAILED."""
        if not isinstance(self._key, EngineKey):
            raise ValueError("a model probe is confirmed by /api/ps (confirm_loaded)")
        if running:
            self._loaded = True
        elif not self.aborted:
            self._abort(Verdict.FAILED, "the engine process is not running")
        return self._loaded

    def observe(self) -> bool:
        """Take one load sample. True = keep going; False = the probe is stopped (cancelled and unloaded)."""
        if self.aborted or self._t0 is None or self._stopped:
            return False
        now = self._now()
        if self._stale(now):
            return False
        sample = self._source.read(now)
        self._max_gap = max(self._max_gap, now - self._last)
        self._last = now
        if sample.quality is Quality.INVALID or sample.vram_used_mib is None:
            return self._abort(Verdict.ABORTED_TELEMETRY, "telemetry invalid: " + "; ".join(sample.notes or ()))
        used = float(sample.vram_used_mib)
        self._n += 1
        if self._prev is not None and used - self._prev > (self._step or 0.0):
            self._step = used - self._prev
        self._prev = used
        self._peak = used if self._peak is None else max(self._peak, used)
        self._low = used if self._low is None else min(self._low, used)
        if sample.temp_c is not None:
            self._temp = sample.temp_c if self._temp is None else max(self._temp, sample.temp_c)
            if sample.temp_c >= NO_INCREASE_C:
                return self._abort(Verdict.ABORTED_THERMAL, f"{sample.temp_c:.0f} C >= {NO_INCREASE_C:.0f} C (GPU-R04)")
        if used < self._base - RECOVERY_TOLERANCE_MIB:
            return self._abort(Verdict.INVALID, f"VRAM {used:.0f} MiB fell below the baseline {self._base:.0f}: "
                                                "memory outside the probe changed, the delta would hide part of the peak")
        if used - self._base > self._ceiling:
            return self._abort(Verdict.ABORTED_OVER_CEILING,
                               f"{used - self._base:.0f} MiB over the baseline, ceiling {self._ceiling:.0f}")
        if self._advise is not None:
            advice = self._advise()
            if not advice.lease_valid or advice.request_reduce or advice.request_stop:
                verdict = Verdict.ABORTED_THERMAL if advice.lease_valid else Verdict.ABORTED_TELEMETRY
                return self._abort(verdict, "arbiter advised stop: " + advice.detail)
        return True

    def watchdog(self) -> bool:
        """Called by an independent timer, never by the sampler: no NVML read, only the clock."""
        if self.aborted or self._t0 is None or self._stopped:
            return not self.aborted
        return not self._stale(self._now())

    def _stale(self, now: int) -> bool:
        if now - self._last > self._gap_ns:
            return not self._abort(Verdict.ABORTED_TELEMETRY,
                                   f"no sample for {(now - self._last) / NS_PER_S:.1f} s (max {self._gap_ns / NS_PER_S:.1f})")
        if now - self._t0 > self._max_ns:
            return not self._abort(Verdict.ABORTED_TIMEOUT, f"probe ran past {self._max_ns / NS_PER_S:.0f} s")
        return False

    def oom(self, detail: str) -> None:
        """The caller saw an out-of-memory error from the workload."""
        if not self.aborted:
            self._abort(Verdict.OOM, "out of memory: " + detail)

    def workload_done(self) -> None:
        if not self.aborted:
            self._done = True

    # ---- phase 3: stop -----------------------------------------------------------------------------------
    def stop(self) -> None:
        """Clean end: unload the model. After an abort the model was already cancelled and unloaded."""
        if self._stopped:
            return
        self._t_end = self._now()
        self._stopped = True
        if not self.aborted:
            self._call(self._unload, "unload")

    def _abort(self, verdict: Verdict, detail: str) -> bool:
        self._verdict, self._detail = verdict, detail
        self._t_end, self._stopped = self._now(), True
        self._call(self._cancel, "cancel")
        self._call(self._unload, "unload")
        return False

    def _call(self, fn: Callable[[], bool], name: str) -> None:
        try:
            ok = bool(fn())
        except Exception as exc:                                              # noqa: BLE001 - the stop stands anyway
            ok, name = False, f"{name} raised {type(exc).__name__}"
        if not ok:
            self._detail = (self._detail or "") + f"; {name} NOT confirmed: the caller must stop the load itself"

    # ---- phase 4: post baseline ----------------------------------------------------------------------------
    def observe_post(self) -> bool:
        if not self._stopped:
            return False
        s = self._source.read(self._now())
        if s.quality is Quality.INVALID or s.vram_used_mib is None:
            return False
        self._post.append(float(s.vram_used_mib))
        return True

    def finish(self) -> PeakRecord:
        post = statistics.median(self._post) if len(self._post) >= BASE_SAMPLES else None
        recovered = post is not None and self._base is not None and post <= self._base + RECOVERY_TOLERANCE_MIB
        low = None if self._base is None else min(v for v in (self._base, post, self._low) if v is not None)
        delta = None if self._peak is None or low is None else self._peak - low
        verdict, detail = self._verdict, self._detail
        if verdict is None:
            verdict, detail = self._judge(post, recovered, delta)
        start = self._t0 or self._now()
        return PeakRecord(key=self._key, verdict=verdict, detail=detail, baseline_pre_mib=self._base,
                          baseline_post_mib=post, peak_mib=self._peak, peak_delta_mib=delta, ceiling_mib=self._ceiling,
                          duration_s=((self._t_end or self._now()) - start) / NS_PER_S, samples=self._n,
                          max_gap_s=self._max_gap / NS_PER_S, max_step_mib=self._step, max_temp_c=self._temp,
                          load_confirmed=self._loaded, workload_completed=self._done, vram_recovered=recovered,
                          load_mib=self._load_mib, fully_on_gpu=self._fully_on_gpu())

    def _fully_on_gpu(self) -> bool:
        vram, size = self._size_vram
        return isinstance(size, int) and size > 0 and vram == size

    def _judge(self, post, recovered, delta) -> tuple[Verdict, str]:
        if self._t0 is None:
            return Verdict.FAILED, "the load never started"
        if not self._loaded:
            return Verdict.FAILED, "load not confirmed (/api/ps for a model, the live process for the engine)"
        if not self._done:
            return Verdict.FAILED, "workload did not complete"
        if self._n < MIN_LOAD_SAMPLES:
            return Verdict.FAILED, f"{self._n} load samples, {MIN_LOAD_SAMPLES} needed"
        if post is None:
            return Verdict.FAILED, f"post baseline missing ({len(self._post)} of {BASE_SAMPLES} samples)"
        spread = max(self._post) - min(self._post)
        if spread > BASE_SPREAD_MIB:
            return Verdict.INVALID, f"post baseline unsteady: spread {spread:.0f} MiB > {BASE_SPREAD_MIB:.0f}"
        if post < self._base - RECOVERY_TOLERANCE_MIB:
            return Verdict.INVALID, (f"post baseline {post:.0f} MiB is more than {RECOVERY_TOLERANCE_MIB:.0f} below the pre "
                                     f"baseline {self._base:.0f}: memory outside the probe changed")
        if not recovered:
            return Verdict.INVALID, (f"VRAM did not come back: post {post:.0f} MiB vs pre {self._base:.0f} "
                                     f"(tolerance {RECOVERY_TOLERANCE_MIB:.0f}, GPU-R07)")
        if delta is None or delta <= 0:
            return Verdict.FAILED, f"non-positive delta ({delta}): nothing was loaded"
        if isinstance(self._key, ProbeKey) and not self._fully_on_gpu():
            vram, size = self._size_vram
            return Verdict.INVALID, f"the model was not fully on the GPU: size_vram {vram} of size {size}"
        floor = peak_floor_mib(self._key, self._load_mib)
        if floor is None:
            return Verdict.INVALID, "/api/ps did not report the model's size: the peak cannot be judged"
        if delta < floor:
            return Verdict.INVALID, (f"implausible peak: {delta:.0f} MiB, at least {floor:.0f} expected for what was "
                                     "loaded (it did not run on the GPU, or the measurement missed it)")
        return Verdict.PROVEN, (f"peak {self._peak:.0f} MiB - lowest baseline = {delta:.0f} MiB over {self._n} samples; "
                                f"largest step {self._step or 0:.0f} MiB, largest gap {self._max_gap / NS_PER_S:.1f} s")


__all__ = ["EngineKey", "MAX_PROBE_S", "MIN_LOAD_SAMPLES", "PeakMeter", "PeakRecord", "ProbeKey", "Verdict"]
