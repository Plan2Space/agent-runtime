"""One arbiter per physical GPU (P2S-GPU-RESOURCE-SAFETY-001, GPU-R01, R03 to R09, R11, R14).

Decides whether ONE heavy GPU job may start, and keeps the lease that says who holds the GPU.

Contract:
- State lives in a small SQLite file (``BEGIN IMMEDIATE`` makes every decision atomic across processes). The
  GPU is the UUID from telemetry, never an index.
- Admission needs: profile that admits, valid and fresh telemetry, thermal policy open, no live lease, no
  external load, no OOM cool-off, and a proven VRAM peak that fits after the desktop reserve. Any miss is a
  typed refusal with a versioned reason; nothing is retried here.
- A lease is never reused because it expired. An expired lease whose holder is still alive blocks the GPU
  (``GPU_LEASE_LOST`` for the old holder) until the holder is gone. A dead holder's lease is reclaimed.
- Every grant carries a fencing token that only grows. A worker that kept an old token fails ``validate``.
- Thermal latches are persisted with the lease, so a restart or a second process starts from the same state.
- The arbiter never kills, suspends or signals a process. Cancelling is a request that the owner of the work
  honours at a safe point (``advise``).
- It touches no hardware setting and starts no workload. It is not wired to an executor yet (GS-05/M3).
"""

from __future__ import annotations

import enum
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .policy import Decision, ThermalPolicy
from .procs import pid_alive
from .telemetry import NS_PER_S, GpuSample, Quality, TelemetrySource

REASON_WAIT = "GPU_WAIT"
REASON_MEMORY = "GPU_MEMORY_PRESSURE"
REASON_EXTERNAL = "GPU_EXTERNAL_BUSY"
REASON_LEASE_LOST = "GPU_LEASE_LOST"

DEFAULT_RESERVE_MIB = 2048.0
OOM_BASE_S = 30.0
OOM_MAX_S = 1800.0
VRAM_RECOVERY_TOLERANCE_MIB = 512.0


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


class GpuArbiter:
    def __init__(self, db_path: str | Path, source: TelemetrySource, *, policy: ThermalPolicy | None = None,
                 clock_ns: Callable[[], int] = time.monotonic_ns, lease_s: float = 30.0,
                 reserve_mib: float = DEFAULT_RESERVE_MIB, alive: Callable[[int], bool] = pid_alive,
                 on_event: Callable[[str, dict], None] | None = None):
        if lease_s <= 0 or reserve_mib < 0:
            raise ValueError("lease_s must be positive and reserve_mib must not be negative")
        self._path = str(db_path)
        self._source = source
        self._policy = policy or ThermalPolicy()
        self._clock = clock_ns
        self._lease_ns = int(lease_s * NS_PER_S)
        self._reserve = reserve_mib
        self._alive = alive
        self._on_event = on_event or (lambda _name, _data: None)
        self._mutex = threading.Lock()      # the policy object is shared by the threads of this process
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self._path, timeout=15)
        try:
            con.executescript(_SCHEMA)
            con.commit()
        finally:
            con.close()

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
            con.execute("ROLLBACK") if con.in_transaction else None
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

    def _thermal(self, db, sample: GpuSample | None, now: int) -> Decision:
        stored = self._get(db, "thermal")
        self._policy.import_state(json.loads(stored) if stored else None, now)
        decision = self._policy.evaluate(sample, now)
        self._put(db, "thermal", json.dumps(self._policy.export_state(now)))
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

    # ---- admission ------------------------------------------------------------------------------------

    def request(self, owner: str, workload: str, vram_mib: float, pid: int, *, peak_proven: bool = False,
                isolated_benchmark: bool = False) -> Admission:
        if not owner or not workload or pid <= 0 or vram_mib <= 0:
            raise ValueError("owner, workload, a positive pid and a positive vram_mib are required")
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            now = self._clock()
            result = self._decide(db, owner, workload, float(vram_mib), pid, peak_proven, isolated_benchmark, now, events)
        self._emit(events)
        return result

    def _refuse(self, db, owner, workload, now, reasons, detail, events, retry_after_s=None) -> Admission:
        db.execute("INSERT INTO gpu_waiters(owner,workload,since_ns,reason) VALUES(?,?,?,?) "
                   "ON CONFLICT(owner,workload) DO UPDATE SET reason=excluded.reason", (owner, workload, now, reasons[0]))
        events.append(("GPU_ADMISSION_REFUSED", {"owner": owner, "workload": workload, "reasons": list(reasons), "detail": detail}))
        return Admission(False, None, tuple(reasons), detail, retry_after_s)

    def _decide(self, db, owner, workload, vram_mib, pid, peak_proven, isolated, now, events) -> Admission:
        profile = self._profile(db)
        margin, busy_above = _RULES[profile]
        if profile is Profile.GAMING:
            return self._refuse(db, owner, workload, now, (REASON_WAIT,), "profile GAMING: no new heavy AI or render work", events)
        sample = self._source.read(now)
        decision = self._thermal(db, sample, now)
        if not decision.admit_new_heavy:
            return self._refuse(db, owner, workload, now, decision.reasons, decision.detail, events, decision.resume_in_s)
        gpu = sample.uuid
        row = db.execute("SELECT * FROM gpu_lease WHERE gpu_uuid=?", (gpu,)).fetchone()
        if row is not None:
            held = self._lease_from(row)
            holder_alive = self._alive(held.pid)
            if not holder_alive:
                db.execute("DELETE FROM gpu_lease WHERE gpu_uuid=?", (gpu,))
                events.append(("GPU_LEASE_RECLAIMED", {"gpu": gpu, "owner": held.owner, "token": held.token, "why": "holder exited"}))
            elif now >= held.expires_ns:
                return self._refuse(db, owner, workload, now, (REASON_LEASE_LOST, REASON_WAIT),
                                    f"lease of {held.owner} expired but its process {held.pid} is still alive; not reusing the GPU", events)
            else:
                return self._refuse(db, owner, workload, now, (REASON_WAIT,), f"GPU held by {held.owner} ({held.workload})", events,
                                    max(0.0, (held.expires_ns - now) / NS_PER_S))
        oom = db.execute("SELECT * FROM gpu_oom WHERE workload=?", (workload,)).fetchone()
        if oom is not None and oom["until_ns"] > now:
            wait = (oom["until_ns"] - now) / NS_PER_S
            return self._refuse(db, owner, workload, now, (REASON_WAIT,), f"cooling off after {oom['count']} OOM(s): retry in {wait:.0f} s",
                                events, wait)
        if sample.util_gpu_pct is not None and sample.util_gpu_pct > busy_above:
            return self._refuse(db, owner, workload, now, (REASON_EXTERNAL,),
                                f"GPU at {sample.util_gpu_pct:.0f} % with no lease of ours (limit {busy_above:.0f} % in {profile.value})", events)
        if not peak_proven and not isolated:
            return self._refuse(db, owner, workload, now, (REASON_MEMORY,), "VRAM peak not proven: admit only as an isolated benchmark", events)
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
                                             "profile": profile.value, "temp_c": sample.temp_c}))
        return Admission(True, lease, (), f"granted token {token}")

    # ---- lease life -----------------------------------------------------------------------------------

    def _current(self, db, lease: Lease, now: int):
        row = db.execute("SELECT * FROM gpu_lease WHERE gpu_uuid=?", (lease.gpu_uuid,)).fetchone()
        if row is None or row["token"] != lease.token or row["owner"] != lease.owner or now >= row["expires_ns"]:
            return None
        return row

    def validate(self, lease: Lease) -> bool:
        """Fencing check. A worker calls this right before it loads a model or starts a render."""
        with self._mutex, self._tx() as db:
            return self._current(db, lease, self._clock()) is not None

    def heartbeat(self, lease: Lease) -> Lease | None:
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            now = self._clock()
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
        """Give the GPU back and check that the VRAM really came back. Never assumes."""
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            now = self._clock()
            row = db.execute("SELECT * FROM gpu_lease WHERE gpu_uuid=?", (lease.gpu_uuid,)).fetchone()
            if row is None or row["token"] != lease.token or row["owner"] != lease.owner:
                return Released(False, None, "not the current holder: nothing released")
            baseline = row["used_at_grant_mib"]
            db.execute("DELETE FROM gpu_lease WHERE gpu_uuid=?", (lease.gpu_uuid,))
            sample = self._source.read(now)
            if sample.quality is Quality.INVALID or sample.vram_used_mib is None:
                recovered, detail = None, "released; VRAM could not be measured"
            else:
                recovered = sample.vram_used_mib <= baseline + VRAM_RECOVERY_TOLERANCE_MIB
                detail = "released" if recovered else (f"released, but VRAM is {sample.vram_used_mib:.0f} MiB against "
                                                       f"{baseline:.0f} MiB before the job: not recovered")
            events.append(("GPU_LEASE_RELEASED", {"gpu": lease.gpu_uuid, "owner": lease.owner, "token": lease.token,
                                                  "vram_recovered": recovered}))
        self._emit(events)
        return Released(True, recovered, detail)

    def reconcile(self) -> list[Lease]:
        """On startup or restart: drop leases whose holder is gone. A live holder keeps its lease."""
        events: list[tuple[str, dict]] = []
        reclaimed: list[Lease] = []
        with self._mutex, self._tx() as db:
            for row in db.execute("SELECT * FROM gpu_lease").fetchall():
                held = self._lease_from(row)
                if not self._alive(held.pid):
                    db.execute("DELETE FROM gpu_lease WHERE gpu_uuid=?", (held.gpu_uuid,))
                    reclaimed.append(held)
                    events.append(("GPU_LEASE_RECLAIMED", {"gpu": held.gpu_uuid, "owner": held.owner, "token": held.token, "why": "reconcile"}))
        self._emit(events)
        return reclaimed

    # ---- advice to the running work -------------------------------------------------------------------

    def advise(self, lease: Lease) -> Advice:
        """What the holder should do now. The holder acts at a safe point; the arbiter never forces it."""
        with self._mutex, self._tx() as db:
            now = self._clock()
            if self._current(db, lease, now) is None:
                return Advice(False, False, True, (REASON_LEASE_LOST,), "lease lost or superseded: stop at a safe point")
            decision = self._thermal(db, self._source.read(now), now)
            if self._profile(db) is Profile.GAMING:
                return Advice(True, True, True, (REASON_WAIT,), "profile GAMING: finish or stop at a safe point and release")
            return Advice(True, decision.request_reduce, decision.request_stop, decision.reasons, decision.detail)

    def routing_free_vram_mib(self) -> int:
        """VRAM the Task Router may count on (``Resources.free_vram_mib``): free, minus the desktop reserve and the
        profile margin. Zero, never a guess, when telemetry is unusable, the profile is GAMING or a lease is held."""
        with self._mutex, self._tx() as db:
            now = self._clock()
            profile = self._profile(db)
            sample = self._source.read(now)
            decision = self._thermal(db, sample, now)
            if profile is Profile.GAMING or not decision.admit_new_heavy or sample.uuid is None:
                return 0
            if db.execute("SELECT 1 FROM gpu_lease WHERE gpu_uuid=?", (sample.uuid,)).fetchone() is not None:
                return 0
            if sample.util_gpu_pct is not None and sample.util_gpu_pct > _RULES[profile][1]:
                return 0
            return max(0, int(sample.vram_free_mib - self._reserve - _RULES[profile][0]))

    # ---- OOM, profile, status -------------------------------------------------------------------------

    def report_oom(self, workload: str) -> float:
        """Record an out-of-memory. The workload cools off for 30 s, doubling to 30 min: no retry storm."""
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            now = self._clock()
            row = db.execute("SELECT count FROM gpu_oom WHERE workload=?", (workload,)).fetchone()
            count = (row["count"] if row else 0) + 1
            wait = min(OOM_BASE_S * 2 ** (count - 1), OOM_MAX_S)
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
        """The owner's explicit acknowledgement after a repeated incident (GPU-R05)."""
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            self._policy.reset()
            self._put(db, "thermal", json.dumps(self._policy.export_state(self._clock())))
            events.append(("GPU_THERMAL_LATCH_RESET", {}))
        self._emit(events)

    def status(self) -> dict:
        """Everything the UI shows, read from here so the UI keeps no policy of its own (GPU-R12)."""
        with self._mutex, self._tx() as db:
            now = self._clock()
            sample = self._source.read(now)
            decision = self._thermal(db, sample, now)
            row = db.execute("SELECT * FROM gpu_lease WHERE gpu_uuid=?", (sample.uuid,)).fetchone() if sample.uuid else None
            waiters = [dict(r) for r in db.execute("SELECT owner,workload,reason,since_ns FROM gpu_waiters ORDER BY since_ns")]
            oom = [dict(r) for r in db.execute("SELECT workload,count,until_ns FROM gpu_oom WHERE until_ns>?", (now,))]
            return {
                "profile": self._profile(db).value,
                "sample": None if sample is None else {
                    "uuid": sample.uuid, "name": sample.name, "quality": sample.quality.value, "age_s": sample.age_s(now),
                    "temp_c": sample.temp_c, "vram_total_mib": sample.vram_total_mib, "vram_used_mib": sample.vram_used_mib,
                    "util_gpu_pct": sample.util_gpu_pct, "power_w": sample.power_w, "power_limit_w": sample.power_limit_w,
                    "fan_pct": sample.fan_pct, "notes": list(sample.notes)},
                "thermal": {"state": decision.state.value, "admit_new_heavy": decision.admit_new_heavy,
                            "reasons": list(decision.reasons), "detail": decision.detail},
                "lease": None if row is None else {"owner": row["owner"], "workload": row["workload"], "token": row["token"],
                                                   "vram_mib": row["vram_mib"], "pid": row["pid"],
                                                   "expires_in_s": (row["expires_ns"] - now) / NS_PER_S},
                "waiters": waiters,
                "oom_cool_off": oom,
            }
