"""The GPU monitor: beats ``GpuArbiter.tick`` every 2 s (GPU-R03).

Two reasons it exists. The thermal policy needs samples at most ``stale_after_s`` apart to count a cool-down as
continuous, and requests alone do not arrive that often. And the arbiter refuses new heavy work when the
monitor has not beaten for ``MONITOR_STALE_S``, so a dead monitor closes the gate instead of leaving it open.

The monitor can run as a thread beside the executor, or as its own process (``python -m agent_runtime.gpu.monitor``)
so that it survives a crash of the inference process. Both write the same arbiter file. It never starts, stops or
signals any workload.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from collections.abc import Callable

from .arbiter import GpuArbiter

DEFAULT_INTERVAL_S = 2.0
HOLD_SAMPLER_MAX_ERRORS = 30      # consecutive: a broken driver or database ends the sampler, the next asker starts one

_samplers: dict[str, threading.Thread] = {}         # one per arbiter file, however many arbiter objects open it
_samplers_lock = threading.Lock()


def sample_while_held(arbiter: GpuArbiter) -> None:
    """Keep a hold measured from this process until it settles, so it does not depend on whoever held the lease keeping
    a monitor alive (#126). It is not a monitor: admission still needs one. At most one daemon thread per arbiter file;
    it ends when there is no hold, or with the process (a short process leaves the hold to the next one that asks)."""
    key = os.path.normcase(os.path.abspath(arbiter.path))
    with _samplers_lock:
        running = _samplers.get(key)
        if running is not None and running.is_alive():
            return
        thread = threading.Thread(target=_sample_hold, args=(arbiter, key), name=f"gpu-hold-sampler:{arbiter.path}", daemon=True)
        _samplers[key] = thread
        thread.start()


def _sample_hold(arbiter: GpuArbiter, key: str) -> None:
    errors = 0
    interval = min(DEFAULT_INTERVAL_S, arbiter.thermal_stale_after_s / 2)
    while errors < HOLD_SAMPLER_MAX_ERRORS:
        try:
            if not arbiter.sample_if_held(unless_beaten_within_s=interval * 0.75):
                with _samplers_lock:                # a release between the two looks must not be left without a sampler
                    if not arbiter.has_hold():
                        _samplers.pop(key, None)
                        return
            errors = 0
        except Exception:
            errors += 1
        time.sleep(interval)
    with _samplers_lock:
        _samplers.pop(key, None)


class GpuMonitor:
    def __init__(self, arbiter: GpuArbiter, *, interval_s: float = DEFAULT_INTERVAL_S,
                 on_error: Callable[[BaseException], None] | None = None):
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        limit = arbiter.thermal_stale_after_s / 2
        if interval_s > limit:
            raise ValueError(f"interval_s {interval_s} is above {limit:.1f} s (half the continuity limit): the cool-down could never "
                             f"count as continuous and the gate would stay shut")
        self._arbiter = arbiter
        self._interval = interval_s
        self._on_error = on_error or (lambda _exc: None)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.beats = 0
        self.failures = 0

    def beat(self) -> None:
        """One beat. A failure is counted and reported, never raised: the watchdog is what reacts to silence."""
        try:
            self._arbiter.tick()
            self.beats += 1
        except Exception as exc:
            self.failures += 1
            try:
                self._on_error(exc)
            except Exception:
                pass

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self.beat()                                  # the first beat is immediate, so the gate can open without a 2 s wait
        self._thread = threading.Thread(target=self._run, name="gpu-monitor", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.beat()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval + 5)


def main(argv: list[str] | None = None) -> int:
    from .nvml import NvmlSource

    ap = argparse.ArgumentParser(description="GPU monitor: read-only NVML sampling that feeds the arbiter's watchdog")
    ap.add_argument("--db", required=True, help="the arbiter's SQLite file")
    ap.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S)
    ap.add_argument("--gpu-uuid", default=None, help="expected GPU UUID; recommended on hosts with more than one GPU")
    ap.add_argument("--once", action="store_true", help="one beat, then exit (smoke test)")
    args = ap.parse_args(argv)
    arbiter = GpuArbiter(args.db, NvmlSource(expected_uuid=args.gpu_uuid))
    monitor = GpuMonitor(arbiter, interval_s=args.interval)
    if args.once:
        monitor.beat()
        return 0 if monitor.failures == 0 else 1
    monitor.start()
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
