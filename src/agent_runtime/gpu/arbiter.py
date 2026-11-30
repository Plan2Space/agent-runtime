"""One arbiter per physical GPU (P2S-GPU-RESOURCE-SAFETY-001, GPU-R01, R03 to R09, R11, R14).

Decides whether ONE heavy GPU job may start, and keeps the lease that says who holds the GPU.

Contract:
- State lives in a small SQLite file bound to ONE GPU (its UUID, never an index): ``BEGIN IMMEDIATE`` makes every
  decision atomic across processes, and a second GPU needs its own file. A sample from another GPU is a refusal.
- Admission needs, in order: a profile that admits, a monitor that has beaten lately, valid and fresh telemetry,
  an open thermal policy, no live lease, no unreturned VRAM from a previous job, no OOM cool-off, known and low
  external load, and a proven VRAM peak that fits after the desktop reserve. Any miss is a typed refusal.
- A lease is never reused because it expired. An expired lease whose holder is alive blocks the GPU. A lease that
  ends (released, or its holder died) puts the GPU on HOLD until the VRAM it used has really come back; the pid
  in a lease is only the wrapper's, so the hold is what protects against a server that kept running.
- Every grant carries a fencing token that only grows. A worker that kept an old token fails ``validate``.
- Thermal latches and the boot identity are persisted. State that cannot be read closes the gate (latched);
  only an ABSENT record in a new file means "clean".
- The telemetry read happens BEFORE the transaction, so a hung driver call can never hold the database.
- The arbiter never kills, suspends or signals a process, touches no hardware setting and starts no workload.
"""

from __future__ import annotations

import enum
import json
import math
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .policy import REASON_TELEMETRY, Decision, ThermalPolicy
from .procs import boot_epoch_s, pid_alive
from .telemetry import NS_PER_S, GpuSample, Quality, TelemetrySource

REASON_WAIT = "GPU_WAIT"
REASON_MEMORY = "GPU_MEMORY_PRESSURE"
REASON_EXTERNAL = "GPU_EXTERNAL_BUSY"
REASON_LEASE_LOST = "GPU_LEASE_LOST"

DEFAULT_RESERVE_MIB = 2048.0
OOM_BASE_S = 30.0
OOM_MAX_S = 1800.0
VRAM_RECOVERY_TOLERANCE_MIB = 512.0
MONITOR_STALE_S = 10.0       # the monitor beats every 2 s; silent for 10 s, nothing new is admitted
ISOLATED_CAP_MIB = 4096.0    # an unproven job may only run as a small, isolated benchmark
BOOT_TOLERANCE_S = 30.0      # the boot time is derived from the wall clock, which jitters
MAX_PID = 2**32 - 1
WAITER_TTL_S = 3600.0


class Profile(enum.Enum):
    ECO = "ECO"
    BALANCED = "BALANCED"
    PERFORMANCE = "PERFORMANCE"
    GAMING = "GAMING"


# extra VRAM margin on top of the reserve, and the GPU load above which someone else is using it.
# No profile changes a thermal threshold: profiles trade speed for margin, never safety.
_RULES = {
    Profile.ECO: (1024.0, 50.0),
    Profile.BALANCED: (512.0, 70.0),
    Profile.PERFORMANCE: (256.0, 90.0),
    Profile.GAMING: (0.0, 0.0),
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS gpu_fence (gpu_uuid TEXT PRIMARY KEY, token INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS gpu_lease (
  gpu_uuid TEXT PRIMARY KEY, owner TEXT NOT NULL, token INTEGER NOT NULL, workload TEXT NOT NULL,
  vram_mib REAL NOT NULL, used_at_grant_mib REAL NOT NULL, pid INTEGER NOT NULL,
  granted_ns INTEGER NOT NULL, expires_ns INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS gpu_hold (
  gpu_uuid TEXT PRIMARY KEY, owner TEXT NOT NULL, baseline_mib REAL NOT NULL, since_ns INTEGER NOT NULL, why TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS gpu_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS gpu_oom (workload TEXT PRIMARY KEY, count INTEGER NOT NULL, until_ns INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS gpu_waiters (owner TEXT NOT NULL, workload TEXT NOT NULL, since_ns INTEGER NOT NULL,
  reason TEXT NOT NULL, PRIMARY KEY (owner, workload));
"""


@dataclass(frozen=True)
class Lease:
    gpu_uuid: str
    owner: str
    token: int
    workload: str
    vram_mib: float
    pid: int
    granted_ns: int
    expires_ns: int


@dataclass(frozen=True)
class Admission:
    granted: bool
    lease: Lease | None
    reasons: tuple[str, ...]
    detail: str
    retry_after_s: float | None = None


@dataclass(frozen=True)
class Advice:
    lease_valid: bool
    request_reduce: bool
    request_stop: bool
    reasons: tuple[str, ...]
    detail: str


@dataclass(frozen=True)
class Released:
    released: bool
    vram_recovered: bool | None      # None: could not measure; never guessed
    detail: str


def _finite(*values: float) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


class GpuArbiter:
    def __init__(self, db_path: str | Path, source: TelemetrySource, *, policy: ThermalPolicy | None = None,
                 gpu_uuid: str | None = None, clock_ns: Callable[[], int] = time.monotonic_ns, lease_s: float = 30.0,
                 reserve_mib: float = DEFAULT_RESERVE_MIB, alive: Callable[[int], bool] = pid_alive,
                 on_event: Callable[[str, dict], None] | None = None, monitor_required: bool = True,
                 monitor_stale_s: float = MONITOR_STALE_S, isolated_cap_mib: float = ISOLATED_CAP_MIB,
                 boot: Callable[[], int | None] = boot_epoch_s):
        if not _finite(lease_s, reserve_mib, monitor_stale_s, isolated_cap_mib):
            raise ValueError("lease_s, reserve_mib, monitor_stale_s and isolated_cap_mib must be finite numbers")
        if lease_s <= 0 or reserve_mib < 0 or monitor_stale_s <= 0 or isolated_cap_mib <= 0:
            raise ValueError("lease_s, monitor_stale_s and isolated_cap_mib must be positive and reserve_mib not negative")
        self._path = str(db_path)
        self._source = source
        self._policy = policy or ThermalPolicy()
        self._gpu_param = gpu_uuid or self._policy.expected_uuid
        self._clock = clock_ns
        self._lease_s = float(lease_s)
        self._lease_ns = int(lease_s * NS_PER_S)
        self._reserve = float(reserve_mib)
        self._alive = alive
        self._on_event = on_event or (lambda _name, _data: None)
        self._monitor_required = monitor_required
        self._monitor_stale_ns = int(monitor_stale_s * NS_PER_S)
        self._isolated_cap = float(isolated_cap_mib)
        self._boot = boot
        self._mutex = threading.Lock()      # the policy object is shared by the threads of this process
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self._path, timeout=15)
        try:
            con.executescript(_SCHEMA)
            con.commit()
            row = con.execute("SELECT value FROM gpu_state WHERE key='gpu_uuid'").fetchone()
        finally:
            con.close()
        if self._gpu_param and row and row[0] != self._gpu_param:
            raise ValueError(f"{self._path} belongs to GPU {row[0]}, not {self._gpu_param}: one arbiter file per GPU")

    @property
    def lease_seconds(self) -> float:
        return self._lease_s

    # ---- plumbing -------------------------------------------------------------------------------------

    @contextmanager
    def _tx(self):
        con = sqlite3.connect(self._path, timeout=15, isolation_level=None)
        con.row_factory = sqlite3.Row
        try:
            con.execute("BEGIN IMMEDIATE")
            yield con
            con.execute("COMMIT")
        except BaseException:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def _emit(self, events: list[tuple[str, dict]]) -> None:
        for name, data in events:
            try:
                self._on_event(name, data)
            except Exception:       # an observer must never break admission
                pass

    @staticmethod
    def _get(db, key: str) -> str | None:
        row = db.execute("SELECT value FROM gpu_state WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    @staticmethod
    def _put(db, key: str, value: str) -> None:
        db.execute("INSERT INTO gpu_state(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def _read(self) -> tuple[GpuSample, int]:
        """Read the source, then the clock, BEFORE any transaction. The sample keeps the time the read STARTED, so a
        driver call that hangs for 10 s is judged 10 s old, and it can never hold the database while it hangs."""
        started = self._clock()
        sample = self._source.read(started)
        return sample, self._clock()

    def _enter(self, db, now: int, events: list) -> None:
        """A different boot than the one that wrote the leases: every holder is gone, and monotonic times restarted."""
        current = self._boot()
        stored = self._get(db, "lease_boot")
        if current is not None and stored is not None and abs(int(stored) - current) > BOOT_TOLERANCE_S:
            n = db.execute("SELECT COUNT(*) FROM gpu_lease").fetchone()[0]
            db.execute("DELETE FROM gpu_lease")
            db.execute("DELETE FROM gpu_hold")
            db.execute("UPDATE gpu_oom SET until_ns=MIN(until_ns, ?)", (now + int(OOM_MAX_S * NS_PER_S),))
            db.execute("DELETE FROM gpu_waiters")
            events.append(("GPU_BOOT_CHANGED", {"leases_dropped": n}))
        if current is not None and (stored is None or abs(int(stored) - current) > BOOT_TOLERANCE_S):
            self._put(db, "lease_boot", str(current))

    def _bind(self, db, sample: GpuSample) -> None:
        stored = self._get(db, "gpu_uuid")
        bound = stored or self._gpu_param
        if bound is None and sample.uuid and sample.quality is not Quality.INVALID:
            bound = sample.uuid
        if bound is not None and stored != bound:
            self._put(db, "gpu_uuid", bound)
        self._policy.expected_uuid = bound

    def _thermal(self, db, sample: GpuSample, now: int) -> Decision:
        self._bind(db, sample)
        raw = self._get(db, "thermal")
        current_boot = self._boot()
        if raw is not None:
            try:
                state = json.loads(raw)
            except ValueError:
                state = None
            if state is None or not ThermalPolicy.valid_state(state):
                self._policy.fail_closed()       # unreadable state is not "clean": it needs the owner's reset
            else:
                saved_boot = state.get("boot_epoch")
                same_boot = current_boot is None or saved_boot is None or abs(int(saved_boot) - current_boot) <= BOOT_TOLERANCE_S
                self._policy.import_state(state, now, same_boot=same_boot)
        decision = self._policy.evaluate(sample, now)
        state = self._policy.export_state(now)
        state["boot_epoch"] = current_boot
        self._put(db, "thermal", json.dumps(state))
        return decision

    def _profile(self, db) -> Profile:
        value = self._get(db, "profile")
        try:
            return Profile(value) if value else Profile.ECO
        except ValueError:
            return Profile.GAMING          # an unreadable profile closes the gate instead of opening it

    @staticmethod
    def _lease_from(row) -> Lease:
        return Lease(row["gpu_uuid"], row["owner"], row["token"], row["workload"], row["vram_mib"], row["pid"],
                     row["granted_ns"], row["expires_ns"])

    @staticmethod
    def _hold(db, gpu: str, owner: str, baseline: float, now: int, why: str) -> None:
        db.execute("INSERT INTO gpu_hold(gpu_uuid,owner,baseline_mib,since_ns,why) VALUES(?,?,?,?,?) ON CONFLICT(gpu_uuid) DO UPDATE SET "
                   "owner=excluded.owner, baseline_mib=MIN(gpu_hold.baseline_mib, excluded.baseline_mib), why=excluded.why",
                   (gpu, owner, baseline, now, why))

    @staticmethod
    def _settle_hold(db, sample: GpuSample, events: list):
        """The hold row if it still stands. It is cleared here, and only here, when a valid sample shows the VRAM back
        within tolerance of what it was before the job."""
        if sample.uuid is None or sample.quality is Quality.INVALID or sample.vram_used_mib is None:
            return db.execute("SELECT * FROM gpu_hold").fetchone()
        hold = db.execute("SELECT * FROM gpu_hold WHERE gpu_uuid=?", (sample.uuid,)).fetchone()
        if hold is not None and sample.vram_used_mib <= hold["baseline_mib"] + VRAM_RECOVERY_TOLERANCE_MIB:
            db.execute("DELETE FROM gpu_hold WHERE gpu_uuid=?", (sample.uuid,))
            events.append(("GPU_HOLD_CLEARED", {"gpu": sample.uuid, "owner": hold["owner"], "vram_used_mib": sample.vram_used_mib}))
            return None
        return hold

    # ---- admission ------------------------------------------------------------------------------------

    def request(self, owner: str, workload: str, vram_mib: float, pid: int, *, peak_proven: bool = False,
                isolated_benchmark: bool = False) -> Admission:
        if not owner or not workload or not isinstance(pid, int) or not (0 < pid <= MAX_PID):
            raise ValueError("owner, workload and a pid between 1 and 2**32-1 are required")
        if not _finite(vram_mib) or vram_mib <= 0:
            raise ValueError("vram_mib must be a finite positive number")
        events: list[tuple[str, dict]] = []
        sample, now = self._read()
        with self._mutex, self._tx() as db:
            self._enter(db, now, events)
            result = self._decide(db, owner, workload, float(vram_mib), pid, peak_proven, isolated_benchmark, sample, now, events)
        self._emit(events)
        return result

    def _refuse(self, db, owner, workload, now, reasons, detail, events, retry_after_s=None) -> Admission:
        db.execute("INSERT INTO gpu_waiters(owner,workload,since_ns,reason) VALUES(?,?,?,?) "
                   "ON CONFLICT(owner,workload) DO UPDATE SET reason=excluded.reason", (owner, workload, now, reasons[0]))
        events.append(("GPU_ADMISSION_REFUSED", {"owner": owner, "workload": workload, "reasons": list(reasons), "detail": detail}))
        return Admission(False, None, tuple(reasons), detail, retry_after_s)

    def _decide(self, db, owner, workload, vram_mib, pid, peak_proven, isolated, sample, now, events) -> Admission:
        profile = self._profile(db)
        margin, busy_above = _RULES[profile]
        if profile is Profile.GAMING:
            return self._refuse(db, owner, workload, now, (REASON_WAIT,), "profile GAMING: no new heavy AI or render work", events)
        decision = self._thermal(db, sample, now)
        if self._monitor_required:
            last = self._get(db, "monitor_ns")
            age_ns = now - int(last) if last else None
            if age_ns is None or age_ns < 0 or age_ns > self._monitor_stale_ns:
                return self._refuse(db, owner, workload, now, (REASON_TELEMETRY,),
                                    "GPU monitor is not running or is stale: no new heavy work", events)
        if not decision.admit_new_heavy:
            return self._refuse(db, owner, workload, now, decision.reasons, decision.detail, events, decision.resume_in_s)
        gpu = sample.uuid
        row = db.execute("SELECT * FROM gpu_lease WHERE gpu_uuid=?", (gpu,)).fetchone()
        if row is not None:
            held = self._lease_from(row)
            if not self._alive(held.pid):
                db.execute("DELETE FROM gpu_lease WHERE gpu_uuid=?", (gpu,))
                self._hold(db, gpu, held.owner, row["used_at_grant_mib"], now, "holder exited")
                events.append(("GPU_LEASE_RECLAIMED", {"gpu": gpu, "owner": held.owner, "token": held.token, "why": "holder exited"}))
            elif now >= held.expires_ns:
                return self._refuse(db, owner, workload, now, (REASON_LEASE_LOST, REASON_WAIT),
                                    f"lease of {held.owner} expired but its process {held.pid} is still alive; not reusing the GPU", events)
            else:
                return self._refuse(db, owner, workload, now, (REASON_WAIT,), f"GPU held by {held.owner} ({held.workload})", events,
                                    max(0.0, (held.expires_ns - now) / NS_PER_S))
        hold = self._settle_hold(db, sample, events)
        if hold is not None:
            return self._refuse(db, owner, workload, now, (REASON_MEMORY,),
                                    f"VRAM of the previous job ({hold['owner']}, {hold['why']}) has not come back: "
                                    f"{sample.vram_used_mib:.0f} MiB used against {hold['baseline_mib']:.0f} MiB before it; "
                                    f"waiting, or clear_hold() by the owner", events)
        oom = db.execute("SELECT * FROM gpu_oom WHERE workload=?", (workload,)).fetchone()
        if oom is not None and oom["until_ns"] > now:
            wait = (oom["until_ns"] - now) / NS_PER_S
            return self._refuse(db, owner, workload, now, (REASON_WAIT,), f"cooling off after {oom['count']} OOM(s): retry in {wait:.0f} s",
                                events, wait)
        if sample.util_gpu_pct is None:
            return self._refuse(db, owner, workload, now, (REASON_EXTERNAL,),
                                "GPU utilisation unknown: cannot tell whether someone else is using it", events)
        if sample.util_gpu_pct > busy_above:
            return self._refuse(db, owner, workload, now, (REASON_EXTERNAL,),
                                f"GPU at {sample.util_gpu_pct:.0f} % with no lease of ours (limit {busy_above:.0f} % in {profile.value})", events)
        if not peak_proven:
            if not isolated:
                return self._refuse(db, owner, workload, now, (REASON_MEMORY,), "VRAM peak not proven: admit only as an isolated benchmark", events)
            if vram_mib > self._isolated_cap:
                return self._refuse(db, owner, workload, now, (REASON_MEMORY,),
                                    f"an unproven peak may only run as a benchmark up to {self._isolated_cap:.0f} MiB, asked {vram_mib:.0f}", events)
        allowed = sample.vram_free_mib - self._reserve - margin
        if vram_mib > allowed:
            return self._refuse(db, owner, workload, now, (REASON_MEMORY,),
                                f"needs {vram_mib:.0f} MiB, {max(allowed, 0):.0f} MiB allowed ({sample.vram_free_mib:.0f} free, "
                                f"{self._reserve:.0f} reserved, {margin:.0f} margin)", events)
        token = (db.execute("SELECT token FROM gpu_fence WHERE gpu_uuid=?", (gpu,)).fetchone() or {"token": 0})["token"] + 1
        db.execute("INSERT INTO gpu_fence(gpu_uuid,token) VALUES(?,?) ON CONFLICT(gpu_uuid) DO UPDATE SET token=excluded.token", (gpu, token))
        lease = Lease(gpu, owner, token, workload, vram_mib, pid, now, now + self._lease_ns)
        db.execute("INSERT INTO gpu_lease VALUES(?,?,?,?,?,?,?,?,?)",
                   (gpu, owner, token, workload, vram_mib, sample.vram_used_mib, pid, now, lease.expires_ns))
        db.execute("DELETE FROM gpu_waiters WHERE owner=? AND workload=?", (owner, workload))
        events.append(("GPU_LEASE_GRANTED", {"gpu": gpu, "owner": owner, "workload": workload, "token": token, "vram_mib": vram_mib,
                                             "profile": profile.value, "temp_c": sample.temp_c,
                                             "isolated_benchmark": bool(isolated and not peak_proven)}))
        return Admission(True, lease, (), f"granted token {token}")

    # ---- lease life -----------------------------------------------------------------------------------

    def _current(self, db, lease: Lease, now: int):
        row = db.execute("SELECT * FROM gpu_lease WHERE gpu_uuid=?", (lease.gpu_uuid,)).fetchone()
        if row is None or row["token"] != lease.token or row["owner"] != lease.owner or now >= row["expires_ns"]:
            return None
        return row

    def validate(self, lease: Lease) -> bool:
        """Fencing check. A worker calls this right before it loads a model or starts a render."""
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            now = self._clock()
            self._enter(db, now, events)
            ok = self._current(db, lease, now) is not None
        self._emit(events)
        return ok

    def heartbeat(self, lease: Lease) -> Lease | None:
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            now = self._clock()
            self._enter(db, now, events)
            if self._current(db, lease, now) is None:
                events.append(("GPU_LEASE_LOST", {"gpu": lease.gpu_uuid, "owner": lease.owner, "token": lease.token}))
                renewed = None
            else:
                expires = now + self._lease_ns
                db.execute("UPDATE gpu_lease SET expires_ns=? WHERE gpu_uuid=?", (expires, lease.gpu_uuid))
                renewed = Lease(lease.gpu_uuid, lease.owner, lease.token, lease.workload, lease.vram_mib, lease.pid, lease.granted_ns, expires)
        self._emit(events)
        return renewed

    def release(self, lease: Lease) -> Released:
        """Give the lease back. The GPU stays on HOLD until the VRAM the job used has really come back, and it is
        never assumed: a measurement that fails keeps the hold."""
        events: list[tuple[str, dict]] = []
        sample, now = self._read()
        with self._mutex, self._tx() as db:
            self._enter(db, now, events)
            row = db.execute("SELECT * FROM gpu_lease WHERE gpu_uuid=?", (lease.gpu_uuid,)).fetchone()
            if row is None or row["token"] != lease.token or row["owner"] != lease.owner:
                return Released(False, None, "not the current holder: nothing released")
            baseline = row["used_at_grant_mib"]
            db.execute("DELETE FROM gpu_lease WHERE gpu_uuid=?", (lease.gpu_uuid,))
            if sample.quality is Quality.INVALID or sample.vram_used_mib is None:
                recovered, detail = None, "released; VRAM could not be measured, so the GPU stays on hold until it can"
            elif sample.vram_used_mib <= baseline + VRAM_RECOVERY_TOLERANCE_MIB:
                recovered, detail = True, "released"
            else:
                recovered = False
                detail = (f"released, but VRAM is {sample.vram_used_mib:.0f} MiB against {baseline:.0f} MiB before the job: "
                          f"not recovered, the GPU stays on hold")
            if recovered is not True:
                self._hold(db, lease.gpu_uuid, lease.owner, baseline, now, "VRAM not recovered at release")
            events.append(("GPU_LEASE_RELEASED", {"gpu": lease.gpu_uuid, "owner": lease.owner, "token": lease.token,
                                                  "vram_recovered": recovered}))
        self._emit(events)
        return Released(True, recovered, detail)

    def clear_hold(self) -> int:
        """The owner's explicit acknowledgement that the VRAM of an ended job is not coming back by itself."""
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            n = db.execute("DELETE FROM gpu_hold").rowcount
            if n:
                events.append(("GPU_HOLD_CLEARED", {"by": "owner", "holds": n}))
        self._emit(events)
        return n

    def reconcile(self) -> list[Lease]:
        """On startup or restart: a lease whose holder is gone becomes a hold; a live holder keeps its lease."""
        events: list[tuple[str, dict]] = []
        reclaimed: list[Lease] = []
        with self._mutex, self._tx() as db:
            now = self._clock()
            self._enter(db, now, events)
            for row in db.execute("SELECT * FROM gpu_lease").fetchall():
                held = self._lease_from(row)
                if not self._alive(held.pid):
                    db.execute("DELETE FROM gpu_lease WHERE gpu_uuid=?", (held.gpu_uuid,))
                    self._hold(db, held.gpu_uuid, held.owner, row["used_at_grant_mib"], now, "holder exited (reconcile)")
                    reclaimed.append(held)
                    events.append(("GPU_LEASE_RECLAIMED", {"gpu": held.gpu_uuid, "owner": held.owner, "token": held.token, "why": "reconcile"}))
        self._emit(events)
        return reclaimed

    # ---- advice to the running work -------------------------------------------------------------------

    def advise(self, lease: Lease) -> Advice:
        """What the holder should do now. The holder acts at a safe point; the arbiter never forces it."""
        events: list[tuple[str, dict]] = []
        sample, now = self._read()
        with self._mutex, self._tx() as db:
            self._enter(db, now, events)
            if self._current(db, lease, now) is None:
                advice = Advice(False, False, True, (REASON_LEASE_LOST,), "lease lost or superseded: stop at a safe point")
            else:
                decision = self._thermal(db, sample, now)
                if self._profile(db) is Profile.GAMING:
                    advice = Advice(True, True, True, (REASON_WAIT,), "profile GAMING: finish or stop at a safe point and release")
                else:
                    advice = Advice(True, decision.request_reduce, decision.request_stop, decision.reasons, decision.detail)
        self._emit(events)
        return advice

    def tick(self) -> Decision:
        """One monitor beat (called every ~2 s by ``GpuMonitor``): read, evaluate the thermal policy, persist its
        latches, and stamp the watchdog. Without these beats the cool-down can never be 'continuous' and a request
        finds the monitor stale and refuses (GPU-R03)."""
        events: list[tuple[str, dict]] = []
        sample, now = self._read()
        with self._mutex, self._tx() as db:
            self._enter(db, now, events)
            decision = self._thermal(db, sample, now)
            self._settle_hold(db, sample, events)
            self._put(db, "monitor_ns", str(now))
            if decision.state.value != self._get(db, "last_state"):
                events.append(("GPU_THERMAL_STATE", {"state": decision.state.value, "detail": decision.detail}))
            self._put(db, "last_state", decision.state.value)
            db.execute("DELETE FROM gpu_waiters WHERE since_ns < ?", (now - int(WAITER_TTL_S * NS_PER_S),))
        self._emit(events)
        return decision

    def routing_free_vram_mib(self) -> int:
        """VRAM the Task Router may count on (``Resources.free_vram_mib``): free, minus the desktop reserve and the
        profile margin. Zero, never a guess, when telemetry is unusable, the profile is GAMING, a lease or a hold is
        in place, or the load from someone else is high or unknown."""
        events: list[tuple[str, dict]] = []
        sample, now = self._read()
        with self._mutex, self._tx() as db:
            self._enter(db, now, events)
            profile = self._profile(db)
            decision = self._thermal(db, sample, now)
            held = self._settle_hold(db, sample, events)
            if profile is Profile.GAMING or not decision.admit_new_heavy or sample.uuid is None:
                free = 0
            elif db.execute("SELECT 1 FROM gpu_lease WHERE gpu_uuid=?", (sample.uuid,)).fetchone() is not None:
                free = 0
            elif held is not None:
                free = 0
            elif sample.util_gpu_pct is None or sample.util_gpu_pct > _RULES[profile][1]:
                free = 0
            else:
                free = max(0, int(sample.vram_free_mib - self._reserve - _RULES[profile][0]))
        self._emit(events)
        return free

    # ---- OOM, profile, status -------------------------------------------------------------------------

    def report_oom(self, workload: str) -> float:
        """Record an out-of-memory. The workload cools off for 30 s, doubling to 30 min: no retry storm."""
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            now = self._clock()
            self._enter(db, now, events)
            row = db.execute("SELECT count FROM gpu_oom WHERE workload=?", (workload,)).fetchone()
            count = (row["count"] if row else 0) + 1
            wait = min(OOM_BASE_S * 2 ** min(count - 1, 20), OOM_MAX_S)
            db.execute("INSERT INTO gpu_oom(workload,count,until_ns) VALUES(?,?,?) ON CONFLICT(workload) DO UPDATE SET "
                       "count=excluded.count, until_ns=excluded.until_ns", (workload, count, now + int(wait * NS_PER_S)))
            events.append(("GPU_OOM_RECORDED", {"workload": workload, "count": count, "cool_off_s": wait}))
        self._emit(events)
        return wait

    def clear_oom(self, workload: str) -> None:
        """A run that finished clears the history, so one old OOM does not penalise the workload forever."""
        with self._mutex, self._tx() as db:
            db.execute("DELETE FROM gpu_oom WHERE workload=?", (workload,))

    def set_profile(self, profile: Profile) -> None:
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            self._put(db, "profile", profile.value)
            events.append(("GPU_PROFILE_CHANGED", {"profile": profile.value}))
        self._emit(events)

    def reset_thermal_latch(self) -> None:
        """The owner's explicit acknowledgement after a repeated incident or unreadable state (GPU-R05). It clears the
        latch, not the cool-down: the GPU still has to be cool for the full hold."""
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            now = self._clock()
            self._policy.reset()
            state = self._policy.export_state(now)
            state["boot_epoch"] = self._boot()
            self._put(db, "thermal", json.dumps(state))
            events.append(("GPU_THERMAL_LATCH_RESET", {}))
        self._emit(events)

    def status(self) -> dict:
        """Everything the UI shows, read from here so the UI keeps no policy of its own (GPU-R12)."""
        events: list[tuple[str, dict]] = []
        sample, now = self._read()
        with self._mutex, self._tx() as db:
            self._enter(db, now, events)
            decision = self._thermal(db, sample, now)
            row = db.execute("SELECT * FROM gpu_lease WHERE gpu_uuid=?", (sample.uuid,)).fetchone() if sample.uuid else None
            hold = db.execute("SELECT * FROM gpu_hold WHERE gpu_uuid=?", (sample.uuid,)).fetchone() if sample.uuid else None
            waiters = [dict(r) for r in db.execute("SELECT owner,workload,reason,since_ns FROM gpu_waiters ORDER BY since_ns")]
            oom = [dict(r) for r in db.execute("SELECT workload,count,until_ns FROM gpu_oom WHERE until_ns>?", (now,))]
            result = {
                "profile": self._profile(db).value,
                "sample": {
                    "uuid": sample.uuid, "name": sample.name, "quality": sample.quality.value, "age_s": sample.age_s(now),
                    "temp_c": sample.temp_c, "vram_total_mib": sample.vram_total_mib, "vram_used_mib": sample.vram_used_mib,
                    "util_gpu_pct": sample.util_gpu_pct, "power_w": sample.power_w, "power_limit_w": sample.power_limit_w,
                    "fan_pct": sample.fan_pct, "notes": list(sample.notes)},
                "thermal": {"state": decision.state.value, "admit_new_heavy": decision.admit_new_heavy,
                            "reasons": list(decision.reasons), "detail": decision.detail},
                "lease": None if row is None else {"owner": row["owner"], "workload": row["workload"], "token": row["token"],
                                                   "vram_mib": row["vram_mib"], "pid": row["pid"],
                                                   "expires_in_s": (row["expires_ns"] - now) / NS_PER_S},
                "hold": None if hold is None else {"owner": hold["owner"], "why": hold["why"], "baseline_mib": hold["baseline_mib"]},
                "waiters": waiters,
                "oom_cool_off": oom,
            }
        self._emit(events)
        return result
