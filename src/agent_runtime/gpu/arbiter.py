"""One arbiter per physical GPU (P2S-GPU-RESOURCE-SAFETY-001, GPU-R01, R03 to R09, R11, R14).

Decides whether ONE heavy GPU job may start, and keeps the lease that says who holds the GPU.

Contract:
- State lives in a small SQLite file bound to ONE GPU (its UUID, never an index): ``BEGIN IMMEDIATE`` makes every
  decision atomic across processes, and a second GPU needs its own file. A sample from another GPU is a refusal.
- Admission needs, in order: a profile that admits, a monitor that has beaten lately, valid and fresh telemetry,
  an open thermal policy, no live lease, no unreturned VRAM from a previous job, no OOM cool-off, known and low
  external load, and a proven VRAM peak that fits after the desktop reserve. Any miss is a typed refusal.
- A lease is never reused because it expired, and never dropped because a clock looked odd. It ends only when its
  holder (pid AND process start time, so a reused pid is not the holder) is gone, or the holder releases it.
- Every lease that ends leaves the GPU on HOLD. A hold is lifted only by samples that STARTED after it began and
  show the VRAM back near its pre-job level, continuously for ``hold_settle_s`` (a server that is still loading or
  unloading must not look recovered because of one early or one lucky reading).
- Every grant carries a fencing token that only grows. A worker that kept an old token fails ``validate``.
- Thermal latches are persisted. A record that cannot be read, or that is missing from a file already in use,
  closes the gate (latched); only the absence of ANY record in a new file means "clean".
- The telemetry read happens BEFORE the transaction, and every judgement of age, monitor and expiry uses the
  clock read INSIDE it, so neither a hung driver call nor a long wait for the database can make a reading look fresh.
- The arbiter never kills, suspends or signals a process, touches no hardware setting and starts no workload.
- ``peek_file`` looks at an arbiter file without being an arbiter: read-only, it builds nothing and reads no telemetry.
"""

from __future__ import annotations

import enum
import json
import math
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:                     # type hints only: a read-only peek must not load more modules
    from .peak import EngineKey, PeakRecord, ProbeKey
from .policy import REASON_TELEMETRY, Decision, ThermalPolicy
from .procs import boot_epoch_s, pid_alive, process_start_time
from .telemetry import NS_PER_S, GpuSample, Quality, TelemetrySource

REASON_WAIT = "GPU_WAIT"
REASON_MEMORY = "GPU_MEMORY_PRESSURE"
REASON_EXTERNAL = "GPU_EXTERNAL_BUSY"
REASON_LEASE_LOST = "GPU_LEASE_LOST"
REASON_PROBE = "GPU_PROBE_NOT_ALLOWED"

DEFAULT_RESERVE_MIB = 2048.0
OOM_BASE_S = 30.0
OOM_MAX_S = 1800.0
VRAM_RECOVERY_TOLERANCE_MIB = 512.0
HOLD_SETTLE_S = 20.0         # the VRAM must stay back for this long, on samples taken after the hold began
MONITOR_STALE_S = 10.0       # the monitor beats every 2 s; silent for 10 s, nothing new is admitted
ISOLATED_CAP_MIB = 4096.0    # an unproven job may only run as a small, isolated benchmark
# a peak probe (FA-08) measures an unproven peak above the cap, but only on an idle GPU: nothing in VRAM beyond the
# desktop, i.e. at most the reserve plus this slack. Every other admission rule still applies. A caller may ask another
# slack for one probe, never above the fixed maximum: past it a small model left resident could pass as "desktop".
PROBE_IDLE_SLACK_MIB = 2048.0
PROBE_IDLE_SLACK_MAX_MIB = 3072.0
PROBE_APPROVAL_RE = re.compile(r"APROVADO HIGH [0-9a-f]{40}")
PROVEN_REPEATS = 3           # a proven peak is the largest of at least 3 PROVEN probes of the same key
PEAK_TTL_S = 30 * 86400.0    # and expires; a new driver or Ollama version is a new key anyway
PEAK_MARGIN = 0.10           # a lease admitted by proof asks the proven peak plus this share,
PEAK_MARGIN_MIN_MIB = 512.0  # and at least this much (P2S-GPU-RESOURCE-SAFETY-001 §2.1)
BOOT_TOLERANCE_S = 30.0      # the boot time is derived from the wall clock, which jitters
MAX_PID = 2**32 - 1
SAMPLE_ATTEMPTS = 3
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
  granted_ns INTEGER NOT NULL, expires_ns INTEGER NOT NULL, pid_start INTEGER);
CREATE TABLE IF NOT EXISTS gpu_hold (
  gpu_uuid TEXT PRIMARY KEY, owner TEXT NOT NULL, baseline_mib REAL NOT NULL, since_ns INTEGER NOT NULL, why TEXT NOT NULL,
  recovered_since_ns INTEGER, last_ok_ns INTEGER);
CREATE TABLE IF NOT EXISTS gpu_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS gpu_oom (workload TEXT PRIMARY KEY, count INTEGER NOT NULL, until_ns INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS gpu_waiters (owner TEXT NOT NULL, workload TEXT NOT NULL, since_ns INTEGER NOT NULL,
  reason TEXT NOT NULL, PRIMARY KEY (owner, workload));
CREATE TABLE IF NOT EXISTS gpu_probe_approval (id INTEGER PRIMARY KEY AUTOINCREMENT, key_id TEXT NOT NULL,
  key_json TEXT NOT NULL, approval_ref TEXT NOT NULL, approved_by TEXT NOT NULL, max_attempts INTEGER NOT NULL,
  cooldown_s REAL NOT NULL, created_wall_ns INTEGER NOT NULL, UNIQUE(key_id, approval_ref));
CREATE TABLE IF NOT EXISTS gpu_probe_attempt (key_id TEXT NOT NULL, approval_id INTEGER NOT NULL, owner TEXT NOT NULL,
  token INTEGER NOT NULL, granted_wall_ns INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS gpu_peak_record (
  key_id TEXT NOT NULL, key_json TEXT NOT NULL, run_id TEXT, gpu_uuid TEXT NOT NULL, owner TEXT NOT NULL,
  token INTEGER NOT NULL, profile TEXT NOT NULL, verdict TEXT NOT NULL, detail TEXT, baseline_pre_mib REAL,
  baseline_post_mib REAL, peak_mib REAL, peak_delta_mib REAL, ceiling_mib REAL, duration_s REAL,
  samples INTEGER NOT NULL, max_gap_s REAL, max_step_mib REAL, max_temp_c REAL, load_confirmed INTEGER NOT NULL,
  workload_completed INTEGER NOT NULL, vram_recovered INTEGER NOT NULL, measured_wall_ns INTEGER NOT NULL,
  UNIQUE(key_id, token));
CREATE TRIGGER IF NOT EXISTS gpu_peak_record_no_update BEFORE UPDATE ON gpu_peak_record
  BEGIN SELECT RAISE(ABORT, 'gpu_peak_record is append-only'); END;
CREATE TRIGGER IF NOT EXISTS gpu_peak_record_no_delete BEFORE DELETE ON gpu_peak_record
  BEGIN SELECT RAISE(ABORT, 'gpu_peak_record is append-only'); END;
"""
_REVOCATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS gpu_peak_revocation (key_id TEXT NOT NULL, after_rowid INTEGER NOT NULL, token INTEGER NOT NULL,
  why TEXT NOT NULL, revoked_wall_ns INTEGER NOT NULL);
CREATE TRIGGER IF NOT EXISTS gpu_peak_revocation_no_update BEFORE UPDATE ON gpu_peak_revocation
  BEGIN SELECT RAISE(ABORT, 'gpu_peak_revocation is append-only'); END;
CREATE TRIGGER IF NOT EXISTS gpu_peak_revocation_no_delete BEFORE DELETE ON gpu_peak_revocation
  BEGIN SELECT RAISE(ABORT, 'gpu_peak_revocation is append-only'); END;
"""
_ADDED_COLUMNS = (("gpu_lease", "pid_start", "INTEGER"), ("gpu_lease", "probe_key", "TEXT"),
                  ("gpu_probe_attempt", "approval_id", "INTEGER"), ("gpu_hold", "recovered_since_ns", "INTEGER"),
                  ("gpu_hold", "last_ok_ns", "INTEGER"), ("gpu_lease", "proof_key", "TEXT"),
                  ("gpu_probe_attempt", "idle_slack_mib", "REAL"), ("gpu_peak_record", "idle_slack_mib", "REAL"))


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
    vram_recovered: bool | None      # what the release itself measured; the GPU stays on hold regardless
    detail: str


def check_idle_slack(value: float) -> float:
    """The idle slack of one peak probe (MiB): finite, from 0 to ``PROBE_IDLE_SLACK_MAX_MIB``; ValueError otherwise."""
    if not _finite(value) or not 0 <= value <= PROBE_IDLE_SLACK_MAX_MIB:
        raise ValueError(f"idle_slack_mib must be a finite number from 0 to {PROBE_IDLE_SLACK_MAX_MIB:.0f}, not {value!r}")
    return float(value)


def _check_proven(r) -> None:
    """The arbiter does not trust the caller's PROVEN: it re-checks what the meter requires (peak.py)."""
    if r.verdict.value != "PROVEN":
        return
    from .peak import MAX_GAP_S, MAX_PROBE_S, MIN_LOAD_SAMPLES, RECOVERY_TOLERANCE_MIB, peak_floor_mib
    peak, delta, ceiling = r.peak_mib, r.peak_delta_mib, r.ceiling_mib
    pre, post = r.baseline_pre_mib, r.baseline_post_mib
    bases = [b for b in (pre, post) if b is not None]
    finite_bases = len(bases) == 2 and all(_finite(b) and b > 0 for b in bases)
    low = None if peak is None or delta is None else peak - delta        # the lowest baseline the meter used
    problems = [n for n, bad in (("samples", r.samples < MIN_LOAD_SAMPLES),
                                 ("peak_mib", peak is None or not _finite(peak) or peak <= 0),
                                 ("ceiling_mib", not _finite(ceiling) or ceiling <= 0),
                                 ("peak_delta_mib", delta is None or not _finite(delta) or not delta > 0),
                                 ("baselines finite", not finite_bases),
                                 # the meter calls a post baseline far below the pre one contamination (INVALID): an
                                 # inflated pre baseline would otherwise disarm the ceiling
                                 ("post vs pre baseline", not finite_bases or post < pre - RECOVERY_TOLERANCE_MIB),
                                 ("delta vs ceiling", not finite_bases or delta is None or not _finite(ceiling)
                                  or delta > ceiling + RECOVERY_TOLERANCE_MIB + max(0.0, pre - post)),
                                 # the ceiling bounds what the meter watches (peak - pre baseline); the recorded delta
                                 # can exceed it by the tolerated dip or by a lower post baseline
                                 ("peak - baseline_pre vs ceiling", peak is None or r.baseline_pre_mib is None
                                  or not peak - r.baseline_pre_mib <= ceiling),
                                 # low = min(pre, post, lowest load sample): at or below both baselines, and never more
                                 # than the dip tolerance below them (a deeper dip is INVALID)
                                 ("peak - delta vs baselines", low is None or not bases or low > min(bases) + 1e-6
                                  or low < min(bases) - RECOVERY_TOLERANCE_MIB - 1e-6),
                                 ("duration_s", not 0 < r.duration_s <= MAX_PROBE_S),           # NaN and inf fail the range too
                                 ("max_gap_s", not 0 <= r.max_gap_s <= MAX_GAP_S),
                                 ("load_confirmed", not r.load_confirmed), ("workload_completed", not r.workload_completed),
                                 ("vram_recovered", not r.vram_recovered), ("baseline_pre_mib", r.baseline_pre_mib is None),
                                 ("baseline_post_mib", r.baseline_post_mib is None)) if bad]
    if hasattr(r.key, "digest") and not r.fully_on_gpu:
        problems.append("model not fully on the GPU")
    floor = peak_floor_mib(r.key, r.load_mib)
    if floor is None or delta is None or not delta >= floor:
        problems.append("peak implausible for what was loaded")
    if problems:
        raise ValueError("a PROVEN record must satisfy the meter's conditions; failing: " + ", ".join(problems))


def _finite(*values: float) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def peek_file(db_path: str | Path, clock_ns: Callable[[], int] = time.monotonic_ns) -> dict:
    """READ-ONLY look at an arbiter file: who holds the GPU and who waits, for dashboards (MC-15). It needs no ``GpuArbiter``
    (whose constructor creates the folder and writes the schema) and no ``TelemetrySource``, so a consumer that must never
    write, like the Agent Bar, can call it. ``GpuArbiter.peek()`` is this function on the arbiter's own file and clock.
    ``clock_ns`` must be the clock the arbiter writes with (``time.monotonic_ns``, the default of both): an age is that clock
    minus a stamp in the file, and a stamp from the future is reported as ``None``.
    It opens the file with ``mode=ro``: no write lock, no ``_enter`` housekeeping, no telemetry read, no policy change. It can
    never admit, refuse, release or expire anything, so it cannot compete with a job for the GPU. It creates nothing: a
    missing file, or a missing folder, stays missing. Anything unreadable, a path that cannot name a file included, is
    ``available: False`` with the reason (never an empty queue by omission). A column holding the wrong type
    (text where a stamp/count belongs, a non-finite number) is likewise ``available: False`` naming the column,
    never coerced and never a ``TypeError`` leaking to a read-only consumer (#113).
    The lease carries its expiry: ``expires_in_s`` is the time left on the arbiter clock (the number ``status()`` gives)
    and goes NEGATIVE once the lease is past its time (how long ago it expired); ``expired`` is the arbiter's own test
    (``now >= expires_ns``, the one ``validate`` and ``request`` use), so a dashboard never re-derives the boundary. An
    expired lease is still the row in the file: nothing is cleaned up here, and the arbiter does not reuse a GPU because
    a lease expired (GPU-R14). ``expired`` means "the holder stopped renewing", never "the GPU is free".
    The "creates no file" guarantee assumes the rollback-journal mode this arbiter uses (it never sets WAL)."""
    try:
        con = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True, timeout=2)
    except (sqlite3.Error, OSError, ValueError, TypeError) as exc:  # TypeError: the path is not text/PathLike
        return {"available": False, "reason": f"{exc.__class__.__name__}: {exc}"}
    try:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA query_only=ON")
        now = clock_ns()

        def col(row, table, name, kinds):
            v = row[name]
            if isinstance(v, bool) or not isinstance(v, kinds) or (isinstance(v, float) and not math.isfinite(v)):
                raise ValueError(f"{table}.{name} is {type(v).__name__}, not {'/'.join(k.__name__ for k in kinds)}")
            return v

        def age(row, table, name):
            stamp = col(row, table, name, (int,))
            return None if stamp > now else (now - stamp) / NS_PER_S

        gpu = con.execute("SELECT value FROM gpu_state WHERE key='gpu_uuid'").fetchone()
        lease = con.execute("SELECT * FROM gpu_lease LIMIT 1").fetchone()
        hold = con.execute("SELECT * FROM gpu_hold LIMIT 1").fetchone()
        waiters = [{"owner": col(r, "gpu_waiters", "owner", (str,)),
                    "workload": col(r, "gpu_waiters", "workload", (str,)),
                    "reason": col(r, "gpu_waiters", "reason", (str,)),
                    "queued_s": age(r, "gpu_waiters", "since_ns")}
                   for r in con.execute("SELECT owner,workload,reason,since_ns FROM gpu_waiters ORDER BY since_ns")]
        oom = [{"workload": col(r, "gpu_oom", "workload", (str,)),
                "count": col(r, "gpu_oom", "count", (int,)),
                "cool_off_s": max(0.0, (col(r, "gpu_oom", "until_ns", (int,)) - now) / NS_PER_S)}
               for r in con.execute("SELECT workload,count,until_ns FROM gpu_oom WHERE until_ns>?", (now,))]
        return {"available": True,
                "gpu_uuid": None if gpu is None else col(gpu, "gpu_state", "value", (str,)),
                "lease": None if lease is None else {
                    "owner": col(lease, "gpu_lease", "owner", (str,)),
                    "workload": col(lease, "gpu_lease", "workload", (str,)),
                    "vram_mib": col(lease, "gpu_lease", "vram_mib", (int, float)),
                    "pid": col(lease, "gpu_lease", "pid", (int,)),
                    "token": col(lease, "gpu_lease", "token", (int,)),
                    "held_s": age(lease, "gpu_lease", "granted_ns"),
                    "expires_in_s": (col(lease, "gpu_lease", "expires_ns", (int,)) - now) / NS_PER_S,
                    "expired": now >= col(lease, "gpu_lease", "expires_ns", (int,))},
                "hold": None if hold is None else {
                    "owner": col(hold, "gpu_hold", "owner", (str,)),
                    "why": col(hold, "gpu_hold", "why", (str,)),
                    "held_s": age(hold, "gpu_hold", "since_ns")},
                "waiters": waiters, "oom_cool_off": oom}
    except (sqlite3.Error, ValueError) as exc:  # ValueError: a column of the wrong type (col above, #113)
        return {"available": False, "reason": f"{exc.__class__.__name__}: {exc}"}
    finally:
        con.close()


class GpuArbiter:
    def __init__(self, db_path: str | Path, source: TelemetrySource, *, policy: ThermalPolicy | None = None,
                 gpu_uuid: str | None = None, clock_ns: Callable[[], int] = time.monotonic_ns, lease_s: float = 30.0,
                 reserve_mib: float = DEFAULT_RESERVE_MIB, alive: Callable[[int], bool] = pid_alive,
                 start_time: Callable[[int], int | None] = process_start_time,
                 on_event: Callable[[str, dict], None] | None = None, monitor_required: bool = True,
                 monitor_stale_s: float = MONITOR_STALE_S, isolated_cap_mib: float = ISOLATED_CAP_MIB,
                 hold_settle_s: float = HOLD_SETTLE_S, boot: Callable[[], int | None] = boot_epoch_s,
                 wall_ns: Callable[[], int] = time.time_ns):
        """``monitor_required=False`` exists for tests and tools that read the arbiter without a monitor; a service that
        admits work must leave it True."""
        if not _finite(lease_s, reserve_mib, monitor_stale_s, isolated_cap_mib, hold_settle_s):
            raise ValueError("lease_s, reserve_mib, monitor_stale_s, isolated_cap_mib and hold_settle_s must be finite numbers")
        if lease_s <= 0 or reserve_mib < 0 or monitor_stale_s <= 0 or isolated_cap_mib <= 0 or hold_settle_s < 0:
            raise ValueError("lease_s, monitor_stale_s and isolated_cap_mib must be positive; reserve_mib and hold_settle_s not negative")
        self._path = str(db_path)
        self._wall = wall_ns                # approvals, attempts and peak records outlive a reboot: wall clock, not monotonic
        self._source = source
        self._policy = policy or ThermalPolicy()
        self._gpu_param = gpu_uuid or self._policy.expected_uuid
        self._clock = clock_ns
        self._lease_s = float(lease_s)
        self._lease_ns = int(lease_s * NS_PER_S)
        self._reserve = float(reserve_mib)
        self._alive = alive
        self._start_time = start_time
        self._on_event = on_event or (lambda _name, _data: None)
        self._monitor_required = monitor_required
        self._monitor_stale_ns = int(monitor_stale_s * NS_PER_S)
        self._isolated_cap = float(isolated_cap_mib)
        self._settle_ns = int(hold_settle_s * NS_PER_S)
        self._boot = boot
        self._mutex = threading.Lock()      # the policy object is shared by the threads of this process
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self._path, timeout=15)
        try:
            con.executescript(_SCHEMA)
            con.executescript(_REVOCATION_SCHEMA)
            for table, column, kind in _ADDED_COLUMNS:
                if column not in {r[1] for r in con.execute(f"PRAGMA table_info({table})")}:
                    try:
                        con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
                    except sqlite3.OperationalError:     # another process added it between the check and the statement
                        pass
            con.commit()
            row = con.execute("SELECT value FROM gpu_state WHERE key='gpu_uuid'").fetchone()
        finally:
            con.close()
        if self._gpu_param and row and row[0] != self._gpu_param:
            raise ValueError(f"{self._path} belongs to GPU {row[0]}, not {self._gpu_param}: one arbiter file per GPU")

    @property
    def lease_seconds(self) -> float:
        return self._lease_s

    @property
    def thermal_stale_after_s(self) -> float:
        return self._policy.config.stale_after_s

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

    @contextmanager
    def _sampled_tx(self):
        """``(db, sample)``: a reading and the transaction that judges it. The reading is taken outside the transaction,
        so another reader may take a newer one and commit first; this one is then read again, or the policy would call a
        working source "out of order" and refuse. Bounded: a source stuck on old readings reaches the policy and is refused."""
        for attempt in range(SAMPLE_ATTEMPTS):
            sample = self._read()
            with self._mutex, self._tx() as db:
                if attempt + 1 < SAMPLE_ATTEMPTS and self._overtaken(db, sample):
                    continue
                yield db, sample
                return

    def _overtaken(self, db, sample: GpuSample) -> bool:
        if sample.quality is Quality.INVALID:
            return False        # a failed reading is evidence too: the policy breaks the cool-down and refuses
        try:
            taken = json.loads(self._get(db, "thermal") or "{}").get("last_taken_ns")
        except (ValueError, AttributeError):
            return False        # unreadable state is judged by _load_policy, which fails closed
        return isinstance(taken, int) and sample.taken_ns < taken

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

    def _read(self) -> GpuSample:
        """Read the source BEFORE any transaction: a driver call that hangs can never hold the database. The sample keeps
        the time the read STARTED; callers judge its age by a clock read INSIDE the transaction."""
        return self._source.read(self._clock())

    def _enter(self, db, now: int, events: list) -> None:
        """A different boot than the one last seen: monotonic times restarted. Leases and holds are NOT touched (a boot
        time derived from the wall clock can be wrong after a clock step; a holder is judged by its process, not by
        the clock). What is stale is the monitor stamp, the OOM cool-offs and the waiters."""
        current = self._boot()
        raw = self._get(db, "lease_boot")
        try:
            stored = int(raw) if raw is not None else None
        except ValueError:
            stored = -10**9                      # an unreadable boot stamp counts as a different boot, and is rewritten
        changed = current is not None and stored is not None and abs(stored - current) > BOOT_TOLERANCE_S
        if changed:
            db.execute("DELETE FROM gpu_state WHERE key='monitor_ns'")
            db.execute("UPDATE gpu_oom SET until_ns=MIN(until_ns, ?)", (now + int(OOM_MAX_S * NS_PER_S),))
            db.execute("DELETE FROM gpu_waiters")
            events.append(("GPU_BOOT_CHANGED", {}))
        if current is not None and (stored is None or changed):
            self._put(db, "lease_boot", str(current))

    def _bind(self, db, sample: GpuSample) -> None:
        stored = self._get(db, "gpu_uuid")
        bound = stored or self._gpu_param
        if bound is None and sample.uuid and sample.quality is not Quality.INVALID:
            bound = sample.uuid
        if bound is not None and stored != bound:
            self._put(db, "gpu_uuid", bound)
        self._policy.expected_uuid = bound

    def _load_policy(self, db, now: int) -> int | None:
        """Bring the in-memory policy to what is stored. Returns the boot time it used."""
        raw = self._get(db, "thermal")
        current_boot = self._boot()
        if raw is None:
            in_use = (any(self._get(db, key) is not None for key in ("gpu_uuid", "monitor_ns", "last_state"))
                      or db.execute("SELECT 1 FROM gpu_fence LIMIT 1").fetchone() is not None)
            if in_use:
                self._policy.fail_closed()       # a file that has run before and lost its record is not "new"
            return current_boot
        try:
            state = json.loads(raw)
        except ValueError:
            state = None
        if state is None or not ThermalPolicy.valid_state(state):
            self._policy.fail_closed()           # unreadable state is not "clean": it needs the owner's reset
        else:
            saved_boot = state.get("boot_epoch")
            same_boot = current_boot is None or saved_boot is None or abs(int(saved_boot) - current_boot) <= BOOT_TOLERANCE_S
            self._policy.import_state(state, now, same_boot=same_boot)
        return current_boot

    def _save_policy(self, db, now: int, current_boot: int | None) -> None:
        state = self._policy.export_state(now)
        state["boot_epoch"] = current_boot
        self._put(db, "thermal", json.dumps(state))

    def _thermal(self, db, sample: GpuSample, now: int) -> Decision:
        current_boot = self._load_policy(db, now)
        self._bind(db, sample)
        decision = self._policy.evaluate(sample, now)
        self._save_policy(db, now, current_boot)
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

    def _holder_alive(self, pid: int, started) -> bool:
        """The holder is the process that took the lease, not whoever has its pid now. When the start time cannot be
        read the pid alone decides, on the safe side (alive)."""
        if not self._alive(pid):
            return False
        if started is None:
            return True
        now_started = self._start_time(pid)
        return now_started is None or now_started == started

    @staticmethod
    def _util_known(sample: GpuSample) -> bool:
        """Utilisation is a percentage, or it is not known: NaN, infinity and out-of-range numbers are not 'idle'."""
        u = sample.util_gpu_pct
        return u is not None and math.isfinite(u) and 0.0 <= u <= 100.0

    def _monitor_problem(self, db, now: int) -> str | None:
        if not self._monitor_required:
            return None
        last = self._get(db, "monitor_ns")
        age_ns = now - int(last) if last else None
        if age_ns is None or age_ns < 0 or age_ns > self._monitor_stale_ns:
            return "GPU monitor is not running or is stale: no new heavy work"
        return None

    @staticmethod
    def _hold(db, gpu: str, owner: str, baseline: float, now: int, why: str) -> None:
        """Put the GPU on hold. A new hold restarts the recovery count: nothing measured before ``now`` counts."""
        db.execute("INSERT INTO gpu_hold(gpu_uuid,owner,baseline_mib,since_ns,why,recovered_since_ns,last_ok_ns) VALUES(?,?,?,?,?,NULL,NULL) "
                   "ON CONFLICT(gpu_uuid) DO UPDATE SET owner=excluded.owner, "
                   "baseline_mib=MIN(gpu_hold.baseline_mib, excluded.baseline_mib), since_ns=excluded.since_ns, why=excluded.why, "
                   "recovered_since_ns=NULL, last_ok_ns=NULL", (gpu, owner, baseline, now, why))

    def _settle_hold(self, db, sample: GpuSample, now: int, events: list):
        """The hold row if it still stands. It is lifted only by samples that STARTED at or after the hold began, are
        no older than the staleness limit, and show the VRAM within tolerance of what it was before the job, with no
        gap longer than the thermal continuity limit, for ``hold_settle_s`` in a row. A sample that is invalid, stale,
        older than the hold or too high restarts the count."""
        hold = db.execute("SELECT * FROM gpu_hold WHERE gpu_uuid=?", (sample.uuid,)).fetchone() if sample.uuid else \
            db.execute("SELECT * FROM gpu_hold LIMIT 1").fetchone()
        if hold is None:
            return None
        if hold["since_ns"] > now:
            # Written in an earlier boot: its monotonic stamp is ahead of this boot's clock, so no reading could ever be
            # "after the hold began". The hold stands, but its count starts again now (the full settle time), and a
            # ``clear_hold`` naming the old stamp no longer matches it.
            db.execute("UPDATE gpu_hold SET since_ns=?, recovered_since_ns=NULL, last_ok_ns=NULL WHERE gpu_uuid=?",
                       (now, hold["gpu_uuid"]))
            events.append(("GPU_HOLD_RESTAMPED", {"gpu": hold["gpu_uuid"], "owner": hold["owner"], "old_since_ns": hold["since_ns"],
                                                  "since_ns": now}))
            hold = db.execute("SELECT * FROM gpu_hold WHERE gpu_uuid=?", (hold["gpu_uuid"],)).fetchone()
        usable = (sample.uuid is not None and sample.quality is not Quality.INVALID and sample.vram_used_mib is not None
                  and sample.taken_ns >= hold["since_ns"] and sample.age_s(now) <= self._policy.config.stale_after_s)
        if not usable or sample.vram_used_mib > hold["baseline_mib"] + VRAM_RECOVERY_TOLERANCE_MIB:
            if hold["recovered_since_ns"] is not None:
                db.execute("UPDATE gpu_hold SET recovered_since_ns=NULL, last_ok_ns=NULL WHERE gpu_uuid=?", (hold["gpu_uuid"],))
            return hold
        gap_ns = int(self._policy.config.stale_after_s * NS_PER_S)
        last = hold["last_ok_ns"]
        began = hold["recovered_since_ns"]
        if began is None or last is None or sample.taken_ns - last > gap_ns or sample.taken_ns < last:
            began = sample.taken_ns
        if sample.taken_ns - began >= self._settle_ns:
            db.execute("DELETE FROM gpu_hold WHERE gpu_uuid=?", (hold["gpu_uuid"],))
            events.append(("GPU_HOLD_CLEARED", {"gpu": hold["gpu_uuid"], "owner": hold["owner"], "vram_used_mib": sample.vram_used_mib}))
            return None
        db.execute("UPDATE gpu_hold SET recovered_since_ns=?, last_ok_ns=? WHERE gpu_uuid=?", (began, sample.taken_ns, hold["gpu_uuid"]))
        return hold

    # ---- admission ------------------------------------------------------------------------------------

    def request(self, owner: str, workload: str, vram_mib: float, pid: int, *, peak_proven: bool = False,
                isolated_benchmark: bool = False, peak_probe: ProbeKey | EngineKey | None = None,
                proof: ProbeKey | EngineKey | None = None, idle_slack_mib: float | None = None) -> Admission:
        """Above the isolated cap a lease needs ``proof``: a key with a recorded ``proven_peak()`` on this GPU, asking
        at least that peak (GPU-R06/R17). ``peak_proven`` is accepted and IGNORED: a caller's word is not a proof.
        ``peak_probe`` is the key of an approved peak probe. The arbiter takes the key as what the caller will run;
        the numbers are its own records. ``idle_slack_mib`` (probe only) replaces ``PROBE_IDLE_SLACK_MIB`` for this
        request, up to ``PROBE_IDLE_SLACK_MAX_MIB``."""
        if not owner or not workload or not isinstance(pid, int) or not (0 < pid <= MAX_PID):
            raise ValueError("owner, workload and a pid between 1 and 2**32-1 are required")
        if peak_probe is not None and proof is not None:
            raise ValueError("a peak probe measures an unproven peak: proof and peak_probe exclude each other")
        if not _finite(vram_mib) or vram_mib <= 0:
            raise ValueError("vram_mib must be a finite positive number")
        if idle_slack_mib is not None and peak_probe is None:
            raise ValueError("idle_slack_mib only applies to a peak probe")
        slack = PROBE_IDLE_SLACK_MIB if idle_slack_mib is None else check_idle_slack(idle_slack_mib)
        events: list[tuple[str, dict]] = []
        started = self._start_time(pid)
        with self._sampled_tx() as (db, sample):
            now = self._clock()
            self._enter(db, now, events)
            result = self._decide(db, owner, workload, float(vram_mib), pid, started, peak_proven, isolated_benchmark, sample, now,
                                  events, peak_probe, proof, slack)
        self._emit(events)
        return result

    def _refuse(self, db, owner, workload, now, reasons, detail, events, retry_after_s=None) -> Admission:
        db.execute("INSERT INTO gpu_waiters(owner,workload,since_ns,reason) VALUES(?,?,?,?) "
                   "ON CONFLICT(owner,workload) DO UPDATE SET reason=excluded.reason", (owner, workload, now, reasons[0]))
        events.append(("GPU_ADMISSION_REFUSED", {"owner": owner, "workload": workload, "reasons": list(reasons), "detail": detail}))
        return Admission(False, None, tuple(reasons), detail, retry_after_s)

    def _probe_check(self, db, key, now) -> tuple[int | None, str | None, float | None]:
        """(approval id, refusal detail, retry_after_s): a granted probe has an id and no detail."""
        kid, wall = key.id(), self._wall()
        ok = db.execute("SELECT * FROM gpu_probe_approval WHERE key_id=? ORDER BY id DESC LIMIT 1", (kid,)).fetchone()
        if ok is None:
            return None, (f"no named approval for this peak probe key {kid[:12]} ({key.model}, ctx {key.num_ctx}): "
                          "approve_probe() with an APROVADO HIGH first"), None
        used = db.execute("SELECT COUNT(*) AS n FROM gpu_probe_attempt WHERE approval_id=?", (ok["id"],)).fetchone()["n"]
        if used >= ok["max_attempts"]:
            return None, f"peak probe {kid[:12]} already used its {ok['max_attempts']} attempts under {ok['approval_ref']}", None
        last = db.execute("SELECT MAX(granted_wall_ns) AS t FROM gpu_probe_attempt WHERE key_id=?", (kid,)).fetchone()["t"]
        # the cooldown is the LARGEST of all approvals of this key (a new approval cannot lower it) and runs from the
        # last attempt under any of them
        cool = db.execute("SELECT MAX(cooldown_s) AS c FROM gpu_probe_approval WHERE key_id=?", (kid,)).fetchone()["c"]
        if last is not None and cool > 0:
            # a wall clock pulled back (NTP) never makes the wait longer than the cooldown itself
            wait = min(cool, cool - (wall - last) / NS_PER_S)
            if wait > 0:
                return None, f"peak probe {kid[:12]} is cooling down: {wait:.0f} s left of {cool:.0f}", wait
        return ok["id"], None, None

    def _decide(self, db, owner, workload, vram_mib, pid, started, peak_proven, isolated, sample, now, events,
                probe=None, proof=None, idle_slack=PROBE_IDLE_SLACK_MIB) -> Admission:
        profile = self._profile(db)
        margin, busy_above = _RULES[profile]
        if profile is Profile.GAMING:
            return self._refuse(db, owner, workload, now, (REASON_WAIT,), "profile GAMING: no new heavy AI or render work", events)
        decision = self._thermal(db, sample, now)
        problem = self._monitor_problem(db, now)
        if problem:
            return self._refuse(db, owner, workload, now, (REASON_TELEMETRY,), problem, events)
        if not decision.admit_new_heavy:
            return self._refuse(db, owner, workload, now, decision.reasons, decision.detail, events, decision.resume_in_s)
        gpu = sample.uuid
        row = db.execute("SELECT * FROM gpu_lease WHERE gpu_uuid=?", (gpu,)).fetchone()
        if row is not None:
            held = self._lease_from(row)
            if not self._holder_alive(held.pid, row["pid_start"]):
                db.execute("DELETE FROM gpu_lease WHERE gpu_uuid=?", (gpu,))
                self._hold(db, gpu, held.owner, row["used_at_grant_mib"], now, "holder exited")
                events.append(("GPU_LEASE_RECLAIMED", {"gpu": gpu, "owner": held.owner, "token": held.token, "why": "holder exited"}))
            elif now >= held.expires_ns:
                return self._refuse(db, owner, workload, now, (REASON_LEASE_LOST, REASON_WAIT),
                                    f"lease of {held.owner} expired but its process {held.pid} is still alive; not reusing the GPU", events)
            else:
                return self._refuse(db, owner, workload, now, (REASON_WAIT,), f"GPU held by {held.owner} ({held.workload})", events,
                                    max(0.0, (held.expires_ns - now) / NS_PER_S))
        hold = self._settle_hold(db, sample, now, events)
        if hold is not None:
            if sample.vram_used_mib > hold["baseline_mib"] + VRAM_RECOVERY_TOLERANCE_MIB:
                detail = (f"VRAM of the previous job ({hold['owner']}, {hold['why']}) has not come back: "
                          f"{sample.vram_used_mib:.0f} MiB used against {hold['baseline_mib']:.0f} MiB before it")
            else:
                detail = (f"GPU on hold after the job of {hold['owner']} ({hold['why']}): VRAM must stay back "
                          f"for {self._settle_ns / NS_PER_S:.0f} s on samples taken after the job ended")
            return self._refuse(db, owner, workload, now, (REASON_MEMORY,), detail + "; waiting, or clear_hold() by the owner", events,
                                self._settle_ns / NS_PER_S or None)
        oom = db.execute("SELECT * FROM gpu_oom WHERE workload=?", (workload,)).fetchone()
        if oom is not None and oom["until_ns"] > now:
            wait = (oom["until_ns"] - now) / NS_PER_S
            return self._refuse(db, owner, workload, now, (REASON_WAIT,), f"cooling off after {oom['count']} OOM(s): retry in {wait:.0f} s",
                                events, wait)
        if not self._util_known(sample):
            return self._refuse(db, owner, workload, now, (REASON_EXTERNAL,),
                                "GPU utilisation unknown or invalid: cannot tell whether someone else is using it", events)
        if sample.util_gpu_pct > busy_above:
            return self._refuse(db, owner, workload, now, (REASON_EXTERNAL,),
                                f"GPU at {sample.util_gpu_pct:.0f} % with no lease of ours (limit {busy_above:.0f} % in {profile.value})", events)
        for k in (probe, proof):
            if getattr(k, "gpu_uuid", gpu) != gpu:
                return self._refuse(db, owner, workload, now, (REASON_PROBE if probe is not None else REASON_MEMORY,),
                                    "the engine key names another GPU", events)
        proven = False
        if probe is not None:
            approval_id, refused, retry = self._probe_check(db, probe, now)
            if refused is not None:
                return self._refuse(db, owner, workload, now, (REASON_PROBE,), refused, events, retry)
            idle_max = self._reserve + idle_slack
            if sample.vram_used_mib > idle_max:
                return self._refuse(db, owner, workload, now, (REASON_MEMORY,),
                                    f"a peak probe needs an idle GPU: {sample.vram_used_mib:.0f} MiB in use, idle is at most "
                                    f"{idle_max:.0f} MiB (reserve + {idle_slack:.0f})", events)
        else:
            known = None if proof is None else self._proven(db, proof.id())
            if known is not None:
                floor = known + max(PEAK_MARGIN * known, PEAK_MARGIN_MIN_MIB)
                if vram_mib < floor:
                    return self._refuse(db, owner, workload, now, (REASON_MEMORY,),
                                        f"asks {vram_mib:.0f} MiB, the proven peak of this key is {known:.0f} MiB and the "
                                        f"lease must ask at least {floor:.0f} with the margin", events)
            proven = self._covered(known, peak_proven)
        if probe is None and not proven:
            if not isolated:
                why = "no proof key" if proof is None else f"no proven peak for key {proof.id()[:12]}"
                if peak_proven:
                    why += "; a declared peak_proven has no effect"
                return self._refuse(db, owner, workload, now, (REASON_MEMORY,),
                                    f"VRAM peak not proven ({why}): admit only as an isolated benchmark", events)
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
        probe_id = None if probe is None else probe.id()
        db.execute("INSERT INTO gpu_lease(gpu_uuid,owner,token,workload,vram_mib,used_at_grant_mib,pid,granted_ns,expires_ns,pid_start,"
                   "probe_key,proof_key) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                   (gpu, owner, token, workload, vram_mib, sample.vram_used_mib, pid, now, lease.expires_ns, started, probe_id,
                    None if proof is None else proof.id()))
        # an OOM reported for this workload, even after the release, is about the key of its LAST lease
        self._put(db, f"proof:{workload}", "" if proof is None else proof.id())
        if probe_id is not None:
            db.execute("INSERT INTO gpu_probe_attempt(key_id,approval_id,owner,token,granted_wall_ns,idle_slack_mib) "
                       "VALUES(?,?,?,?,?,?)", (probe_id, approval_id, owner, token, self._wall(), idle_slack))
        waiter = db.execute("SELECT since_ns FROM gpu_waiters WHERE owner=? AND workload=?", (owner, workload)).fetchone()
        db.execute("DELETE FROM gpu_waiters WHERE owner=? AND workload=?", (owner, workload))
        if waiter is not None and now >= waiter["since_ns"]:          # a waiter that finally got the GPU: the wait was MEASURED (monotonic)
            events.append(("GPU_QUEUE_WAIT_ENDED", {"gpu": gpu, "owner": owner, "workload": workload,
                                                    "token": token, "waited_s": (now - waiter["since_ns"]) / NS_PER_S}))
        events.append(("GPU_LEASE_GRANTED", {"gpu": gpu, "owner": owner, "workload": workload, "token": token, "vram_mib": vram_mib,
                                             "profile": profile.value, "temp_c": sample.temp_c,
                                             "isolated_benchmark": bool(isolated and not proven and probe is None),
                                             "peak_probe": probe_id}))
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
        """Give the lease back. The GPU goes on HOLD in every case: it is free again only when samples taken after this
        moment show the VRAM back and steady for ``hold_settle_s``. ``vram_recovered`` reports what this instant showed."""
        events: list[tuple[str, dict]] = []
        with self._sampled_tx() as (db, sample):
            now = self._clock()
            self._enter(db, now, events)
            row = db.execute("SELECT * FROM gpu_lease WHERE gpu_uuid=?", (lease.gpu_uuid,)).fetchone()
            if row is None or row["token"] != lease.token or row["owner"] != lease.owner:
                return Released(False, None, "not the current holder: nothing released")
            baseline = row["used_at_grant_mib"]
            db.execute("DELETE FROM gpu_lease WHERE gpu_uuid=?", (lease.gpu_uuid,))
            if sample.quality is Quality.INVALID or sample.vram_used_mib is None:
                recovered, detail = None, "released; VRAM could not be measured"
            elif sample.vram_used_mib <= baseline + VRAM_RECOVERY_TOLERANCE_MIB:
                recovered, detail = True, "released; VRAM looked back at this moment"
            else:
                recovered = False
                detail = f"released, but VRAM is {sample.vram_used_mib:.0f} MiB against {baseline:.0f} MiB before the job: not recovered"
            self._hold(db, lease.gpu_uuid, lease.owner, baseline, now, "lease released")
            events.append(("GPU_LEASE_RELEASED", {"gpu": lease.gpu_uuid, "owner": lease.owner, "token": lease.token,
                                                  "vram_recovered": recovered}))
        self._emit(events)
        return Released(True, recovered, detail + f"; the GPU stays on hold for {self._settle_ns / NS_PER_S:.0f} s of steady VRAM")

    @property
    def path(self) -> str:
        return self._path

    # ---- measured peaks (GPU-R17) ----------------------------------------------------------------------

    def approve_probe(self, key: ProbeKey, *, approval_ref: str, approved_by: str, max_attempts: int = 3,
                      cooldown_s: float = 900.0) -> None:
        """Append a named approval for one peak probe key. ``approval_ref`` is the literal ``APROVADO HIGH <sha40>``.
        Approvals are history, never overwritten: the newest one sets the attempt budget (counted from its own time),
        the same reference cannot be used twice for a key, and the cooldown runs from the last attempt under any
        approval. The arbiter checks that an approval exists for exactly the key it admits; it does NOT check the
        sha40 against any PR nor authenticate who wrote it (the same limit as any APROVADO on a PR)."""
        if not PROBE_APPROVAL_RE.fullmatch(approval_ref or "") or not approved_by:
            raise ValueError("approval_ref must be 'APROVADO HIGH <sha40>' and approved_by must name the approver")
        if not 1 <= int(max_attempts) <= 10 or not _finite(cooldown_s) or cooldown_s < 0:
            raise ValueError("max_attempts between 1 and 10 and a non-negative cooldown_s are required")
        with self._mutex, self._tx() as db:
            if db.execute("SELECT 1 FROM gpu_probe_approval WHERE key_id=? AND approval_ref=?",
                          (key.id(), approval_ref)).fetchone() is not None:
                raise ValueError(f"{approval_ref} was already used for this key: a new approval needs a new reference")
            db.execute("INSERT INTO gpu_probe_approval(key_id,key_json,approval_ref,approved_by,max_attempts,cooldown_s,"
                       "created_wall_ns) VALUES(?,?,?,?,?,?,?)",
                       (key.id(), json.dumps(asdict(key), sort_keys=True), approval_ref, approved_by, int(max_attempts),
                        float(cooldown_s), self._wall()))
        self._emit([("GPU_PROBE_APPROVED", {"key_id": key.id(), "model": key.model, "num_ctx": key.num_ctx,
                                            "approval_ref": approval_ref, "max_attempts": int(max_attempts)})])

    def record_peak(self, lease: Lease, record: PeakRecord, *, run_id: str | None = None) -> None:
        """Keep the record of a peak probe, whatever its verdict. Only the live probe lease of that same key may write
        it (fencing, GPU-R14), once per lease; a PROVEN record must satisfy the meter's own conditions (ValueError
        otherwise); the table refuses UPDATE and DELETE (append-only)."""
        _check_proven(record)
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            now = self._clock()
            row = self._current(db, lease, now)
            if row is None or row["probe_key"] != record.key.id():
                raise PermissionError("record_peak needs the live peak-probe lease of this same key")
            if record.verdict.value == "PROVEN" and record.ceiling_mib > row["vram_mib"]:
                raise ValueError(f"ceiling {record.ceiling_mib:.0f} MiB is above the lease's {row['vram_mib']:.0f} MiB: "
                                 "the probe's ceiling is what its lease asked for")
            if record.verdict.value == "PROVEN" and record.duration_s > (now - row["granted_ns"]) / NS_PER_S + 1.0:
                raise ValueError(f"a {record.duration_s:.0f} s probe cannot fit in a lease granted "
                                 f"{(now - row['granted_ns']) / NS_PER_S:.0f} s ago")
            if db.execute("SELECT 1 FROM gpu_peak_record WHERE key_id=? AND token=?",
                          (record.key.id(), lease.token)).fetchone() is not None:
                raise PermissionError(f"lease token {lease.token} already recorded its probe: one probe, one record")
            attempt = db.execute("SELECT idle_slack_mib FROM gpu_probe_attempt WHERE key_id=? AND token=?",
                                 (record.key.id(), lease.token)).fetchone()
            r = record
            num = (lambda v: v if v is not None and _finite(v) else None) if r.verdict.value != "PROVEN" else (lambda v: v)
            db.execute("INSERT INTO gpu_peak_record(key_id,key_json,run_id,gpu_uuid,owner,token,profile,verdict,detail,"
                       "baseline_pre_mib,baseline_post_mib,peak_mib,peak_delta_mib,ceiling_mib,duration_s,samples,max_gap_s,"
                       "max_step_mib,max_temp_c,load_confirmed,workload_completed,vram_recovered,measured_wall_ns,"
                       "idle_slack_mib) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (r.key.id(), json.dumps(asdict(r.key), sort_keys=True), run_id, lease.gpu_uuid, lease.owner,
                        lease.token, self._profile(db).value, r.verdict.value, r.detail, num(r.baseline_pre_mib),
                        num(r.baseline_post_mib), num(r.peak_mib), num(r.peak_delta_mib), num(r.ceiling_mib),
                        num(r.duration_s), r.samples, num(r.max_gap_s), num(r.max_step_mib), num(r.max_temp_c), int(r.load_confirmed), int(r.workload_completed),
                        int(r.vram_recovered), self._wall(), None if attempt is None else attempt["idle_slack_mib"]))
            events.append(("GPU_PEAK_RECORDED", {"run_id": run_id, "gpu": lease.gpu_uuid, "owner": lease.owner,
                                                 "token": lease.token, "key_id": r.key.id(), "model": r.key.model,
                                                 "digest": getattr(r.key, "digest", None), "num_ctx": r.key.num_ctx,
                                                 "verdict": r.verdict.value, "peak_delta_mib": r.peak_delta_mib,
                                                 "duration_s": r.duration_s, "vram_recovered": r.vram_recovered}))
        self._emit(events)

    def peak_records(self, key: ProbeKey) -> list[dict]:
        with self._mutex, self._tx() as db:
            rows = db.execute("SELECT * FROM gpu_peak_record WHERE key_id=? ORDER BY measured_wall_ns", (key.id(),)).fetchall()
        return [dict(r) for r in rows]

    def probe_approvals(self, key: ProbeKey) -> list[dict]:
        with self._mutex, self._tx() as db:
            rows = db.execute("SELECT * FROM gpu_probe_approval WHERE key_id=? ORDER BY id", (key.id(),)).fetchall()
        return [dict(r) for r in rows]

    def proven_peak(self, key: ProbeKey) -> float | None:
        """The largest PROVEN peak delta (MiB) for exactly this key, once at least ``PROVEN_REPEATS`` distinct probes
        (lease tokens) recorded PROVEN within ``PEAK_TTL_S`` of wall-clock time AND after the latest OOM or INVALID
        record of the key (a later OOM, contamination or probe over its ceiling revokes them) and after its latest
        revocation (an OOM reported in production, or a lease that used more than it asked); None otherwise. ``request()`` consults the same
        rule. The file is bound to one GPU, so are its records."""
        with self._mutex, self._tx() as db:
            return self._proven(db, key.id())

    @staticmethod
    def _covered(known: float | None, declared: bool) -> bool:
        """Whether this lease counts as proven. ``declared`` is deliberately unused: it exists so a test of OTHER
        rules can stand in for a recorded proof by replacing this method."""
        return known is not None

    def _proven(self, db, kid: str) -> float | None:
        since = self._wall() - int(PEAK_TTL_S * NS_PER_S)
        # "later" is insertion order (rowid), not the wall clock, which NTP can move backwards
        bad = db.execute("SELECT MAX(rowid) AS r FROM gpu_peak_record WHERE key_id=? AND verdict IN "
                         "('OOM','INVALID','ABORTED_OVER_CEILING')", (kid,)).fetchone()["r"]
        revoked = db.execute("SELECT MAX(after_rowid) AS r FROM gpu_peak_revocation WHERE key_id=?", (kid,)).fetchone()["r"]
        bad = max((r for r in (bad, revoked) if r is not None), default=None)
        row = db.execute("SELECT COUNT(DISTINCT token) AS n, MAX(peak_delta_mib) AS p FROM gpu_peak_record "
                         "WHERE key_id=? AND verdict='PROVEN' AND measured_wall_ns>=? AND rowid>?",
                         (kid, since, -1 if bad is None else bad)).fetchone()
        return float(row["p"]) if row["n"] >= PROVEN_REPEATS and row["p"] is not None else None

    def clear_hold(self, owner: str, since_ns: int) -> int:
        """The owner's explicit acknowledgement that the VRAM of an ended job is not coming back by itself. It names the
        hold it has seen (``status()["hold"]`` gives ``owner`` and ``since_ns``), so a stale click clears nothing else."""
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            n = db.execute("DELETE FROM gpu_hold WHERE owner=? AND since_ns=?", (owner, since_ns)).rowcount
            if n:
                events.append(("GPU_HOLD_CLEARED", {"by": "owner", "hold_owner": owner, "since_ns": since_ns}))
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
                if not self._holder_alive(held.pid, row["pid_start"]):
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
        with self._sampled_tx() as (db, sample):
            now = self._clock()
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
        latches, count the VRAM recovery of a hold, and stamp the watchdog. Without these beats the cool-down can
        never be 'continuous' and a request finds the monitor stale and refuses (GPU-R03)."""
        events: list[tuple[str, dict]] = []
        with self._sampled_tx() as (db, sample):
            now = self._clock()
            self._enter(db, now, events)
            decision = self._thermal(db, sample, now)
            self._settle_hold(db, sample, now, events)
            self._watch_lease(db, sample, events)
            self._put(db, "monitor_ns", str(now))
            if decision.state.value != self._get(db, "last_state"):
                events.append(("GPU_THERMAL_STATE", {"state": decision.state.value, "detail": decision.detail}))
            self._put(db, "last_state", decision.state.value)
            db.execute("DELETE FROM gpu_waiters WHERE since_ns < ?", (now - int(WAITER_TTL_S * NS_PER_S),))
        self._emit(events)
        return decision

    def _revoke(self, db, kid: str, token: int, why: str, events: list) -> None:
        """Every record the key has now stops counting; only new probes can prove it again."""
        last = db.execute("SELECT MAX(rowid) AS r FROM gpu_peak_record WHERE key_id=?", (kid,)).fetchone()["r"]
        if last is None or db.execute("SELECT 1 FROM gpu_peak_revocation WHERE key_id=? AND after_rowid>=?",
                                      (kid, last)).fetchone() is not None:
            return
        db.execute("INSERT INTO gpu_peak_revocation(key_id,after_rowid,token,why,revoked_wall_ns) VALUES(?,?,?,?,?)",
                   (kid, last, token, why, self._wall()))
        events.append(("GPU_PROOF_REVOKED", {"key_id": kid, "token": token, "why": why}))

    def _watch_lease(self, db, sample: GpuSample, events: list) -> None:
        """A lease admitted by a proof that uses more than it asked disproves the key. The delta is the whole card's, so
        another program's memory also revokes (fail closed). The running lease is not touched."""
        if sample.quality is Quality.INVALID or sample.vram_used_mib is None:
            return
        row = db.execute("SELECT * FROM gpu_lease WHERE gpu_uuid=?", (sample.uuid,)).fetchone()
        if row is None or not row["proof_key"]:
            return
        used = sample.vram_used_mib - row["used_at_grant_mib"]
        if used > row["vram_mib"] + VRAM_RECOVERY_TOLERANCE_MIB:
            self._revoke(db, row["proof_key"], row["token"],
                         f"{used:.0f} MiB used by a lease of {row['vram_mib']:.0f} MiB", events)

    def has_hold(self) -> bool:
        with self._mutex, self._tx() as db:
            return db.execute("SELECT 1 FROM gpu_hold LIMIT 1").fetchone() is not None

    def sample_if_held(self, unless_beaten_within_s: float) -> bool:
        """One sample for a hold that nobody else is measuring (#126). ``False`` when there is no hold. It reads nothing
        while the monitor, or another sampler, did so within ``unless_beaten_within_s``. It never stamps the monitor
        watchdog: admission still needs a real monitor. The hold is lifted only by the rule of ``_settle_hold``."""
        with self._mutex, self._tx() as db:
            now = self._clock()
            if db.execute("SELECT 1 FROM gpu_hold LIMIT 1").fetchone() is None:
                return False
            stamps = [self._get(db, key) for key in ("monitor_ns", "hold_sample_ns")]
        if any(s and 0 <= now - int(s) < unless_beaten_within_s * NS_PER_S for s in stamps):
            return True
        events: list[tuple[str, dict]] = []
        with self._sampled_tx() as (db, sample):
            now = self._clock()
            self._enter(db, now, events)
            self._thermal(db, sample, now)
            self._settle_hold(db, sample, now, events)
            self._put(db, "hold_sample_ns", str(now))
        self._emit(events)
        return True

    def routing_free_vram_mib(self) -> int:
        """VRAM the Task Router may count on (``Resources.free_vram_mib``): free, minus the desktop reserve and the
        profile margin. Zero, never a guess, when the monitor is not beating, telemetry is unusable, the profile is
        GAMING, a lease or a hold is in place, or the load from someone else is high or unknown."""
        events: list[tuple[str, dict]] = []
        with self._sampled_tx() as (db, sample):
            now = self._clock()
            self._enter(db, now, events)
            profile = self._profile(db)
            decision = self._thermal(db, sample, now)
            held = self._settle_hold(db, sample, now, events)
            if profile is Profile.GAMING or not decision.admit_new_heavy or sample.uuid is None:
                free = 0
            elif self._monitor_problem(db, now):
                free = 0
            elif db.execute("SELECT 1 FROM gpu_lease WHERE gpu_uuid=?", (sample.uuid,)).fetchone() is not None:
                free = 0
            elif held is not None:
                free = 0
            elif not self._util_known(sample) or sample.util_gpu_pct > _RULES[profile][1]:
                free = 0
            else:
                free = max(0, int(sample.vram_free_mib - self._reserve - _RULES[profile][0]))
        self._emit(events)
        return free

    # ---- OOM, profile, status -------------------------------------------------------------------------

    def report_oom(self, workload: str) -> float:
        """Record an out-of-memory. The workload cools off for 30 s, doubling to 30 min: no retry storm. The proof that
        admitted the workload's last lease is revoked."""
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
            if kid := self._get(db, f"proof:{workload}"):
                self._revoke(db, kid, 0, f"out of memory reported for {workload}", events)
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
        latch, not the cool-down: the GPU still has to be cool for the full hold. The stored state is loaded first, so
        a standing request to reduce or stop survives the reset."""
        events: list[tuple[str, dict]] = []
        with self._mutex, self._tx() as db:
            now = self._clock()
            current_boot = self._load_policy(db, now)
            self._policy.reset()
            self._save_policy(db, now, current_boot)
            events.append(("GPU_THERMAL_LATCH_RESET", {}))
        self._emit(events)

    def peek(self) -> dict:
        """``peek_file`` on this arbiter's own file and clock: the READ-ONLY look at who holds the GPU and who waits (MC-15).
        The queries live in ``peek_file`` only; it says what the result carries and what a look can never do."""
        return peek_file(self._path, self._clock)

    def status(self) -> dict:
        """Everything the UI shows, read from here so the UI keeps no policy of its own (GPU-R12)."""
        events: list[tuple[str, dict]] = []
        with self._sampled_tx() as (db, sample):
            now = self._clock()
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
                "hold": None if hold is None else {"owner": hold["owner"], "why": hold["why"], "baseline_mib": hold["baseline_mib"],
                                                   "since_ns": hold["since_ns"]},
                "waiters": waiters,
                "oom_cool_off": oom,
            }
        self._emit(events)
        return result
