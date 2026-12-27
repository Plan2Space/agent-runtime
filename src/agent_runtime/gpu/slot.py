"""A held GPU slot for the work that runs in this process (GPU-R01, GPU-R08).

``with gpu_slot(...)`` asks the arbiter, keeps the lease alive with a heartbeat, and always releases it.
A refusal raises ``GpuRefused``: the caller keeps the job WAITING in its own queue. Nothing here retries,
escalates to another provider, or ends a process. If the lease is lost or the arbiter asks to stop, the
handle says so and the work stops at its own next safe point.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from .arbiter import Admission, Advice, GpuArbiter, Lease, Released

if TYPE_CHECKING:
    from .peak import EngineKey, ProbeKey


class GpuRefused(Exception):
    def __init__(self, admission: Admission):
        super().__init__(f"{', '.join(admission.reasons)}: {admission.detail}")
        self.admission = admission

    @property
    def reasons(self) -> tuple[str, ...]:
        return self.admission.reasons

    @property
    def retry_after_s(self) -> float | None:
        return self.admission.retry_after_s


def _settle(arbiter: GpuArbiter) -> None:
    """A release, or a refusal, may leave a hold that no monitor is measuring: measure it from here (#126)."""
    if hasattr(arbiter, "sample_if_held"):          # a duck-typed fake has nothing to sample
        from .monitor import sample_while_held   # here: a process that only reads never loads the monitor
        sample_while_held(arbiter)


class SlotHandle:
    def __init__(self, arbiter: GpuArbiter, lease: Lease):
        self._arbiter = arbiter
        self._lease = lease
        self._lost = threading.Event()
        self._guard = threading.Lock()
        self._last_ok = time.monotonic()
        self.released: Released | None = None
        self.release_error: Exception | None = None
        self.heartbeat_errors = 0

    @property
    def lease(self) -> Lease:
        with self._guard:
            return self._lease

    @property
    def lost(self) -> bool:
        return self._lost.is_set()

    def _beat(self) -> bool:
        """One heartbeat. ``False`` means the lease is lost and the thread should stop. A failure to reach the arbiter
        (a locked database, say) is NOT silent: it is counted, and once the lease could have lapsed the work is told
        it is lost."""
        current = self.lease
        try:
            renewed = self._arbiter.heartbeat(current)
        except Exception:
            self.heartbeat_errors += 1
            if time.monotonic() - self._last_ok > self._arbiter.lease_seconds:
                self._lost.set()
                return False
            return True
        if renewed is None:
            self._lost.set()
            return False
        with self._guard:
            self._lease = renewed
            self._last_ok = time.monotonic()
        return True

    def advice(self) -> Advice:
        """Poll between safe points. ``request_stop`` means: finish or cancel at the next safe point and leave."""
        return self._arbiter.advise(self.lease)

    def still_valid(self) -> bool:
        """Fencing check just before an irreversible step (loading a model, opening a render)."""
        return not self.lost and self._arbiter.validate(self.lease)


@contextmanager
def gpu_slot(arbiter: GpuArbiter, owner: str, workload: str, vram_mib: float, *, pid: int | None = None,
             peak_proven: bool = False, isolated_benchmark: bool = False, peak_probe: ProbeKey | EngineKey | None = None,
             proof: ProbeKey | EngineKey | None = None, idle_slack_mib: float | None = None,
             heartbeat_s: float = 10.0) -> Iterator[SlotHandle]:
    if heartbeat_s <= 0 or heartbeat_s * 3 > arbiter.lease_seconds * (1 + 1e-9):
        raise ValueError("heartbeat_s must be positive and at most a third of the lease")
    # peak_probe goes to request() only when there is a probe: an arbiter whose request() predates it (a duck-typed
    # fake) still serves ordinary slots, and with a probe present a request() that does not take it raises TypeError
    probe = {k: v for k, v in
             (("peak_probe", peak_probe), ("proof", proof), ("idle_slack_mib", idle_slack_mib)) if v is not None}
    admission = arbiter.request(owner, workload, vram_mib, pid or os.getpid(), peak_proven=peak_proven,
                                isolated_benchmark=isolated_benchmark, **probe)
    if not admission.granted:
        _settle(arbiter)
        raise GpuRefused(admission)
    handle = SlotHandle(arbiter, admission.lease)
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(heartbeat_s):
            if not handle._beat():
                return

    thread = threading.Thread(target=beat, name=f"gpu-heartbeat-{workload}", daemon=True)
    thread.start()
    try:
        yield handle
    except BaseException:
        stop.set()
        thread.join(timeout=heartbeat_s + 5)
        try:
            handle.released = arbiter.release(handle.lease)
        except Exception as exc:        # never let the release hide the error of the work itself
            handle.release_error = exc
        _settle(arbiter)
        raise
    else:
        stop.set()
        thread.join(timeout=heartbeat_s + 5)
        handle.released = arbiter.release(handle.lease)
        _settle(arbiter)
