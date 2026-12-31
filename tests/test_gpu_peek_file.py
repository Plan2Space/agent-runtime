"""peek_file(): the arbiter file read WITHOUT building a GpuArbiter (agent-bar #312).

A consumer that must never write cannot build an arbiter (the constructor creates the folder and writes the schema) and has no
telemetry source. It gets the same look as ``GpuArbiter.peek()``, from the one implementation of the queries. The arbiter that
writes the files below is real; only the clock and the GPU reading are test doubles, as in the other arbiter tests."""
import hashlib
import inspect
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent_runtime.gpu.arbiter import GpuArbiter, Profile, peek_file
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.telemetry import NS_PER_S

pytestmark = pytest.mark.usefixtures("declared_peaks_count")   # peak_proven=True stands in for a recorded proof

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"  # present in the repository; absent when the suite runs against an installed wheel


class Clock:
    def __init__(self):
        self.ns = 1_000 * NS_PER_S

    def __call__(self):
        return self.ns

    def advance(self, seconds):
        self.ns += int(seconds * NS_PER_S)


class Source:
    def __init__(self):
        self.reads = 0

    def read(self, now_ns):
        self.reads += 1
        return make_sample(now_ns, 55.0, uuid=FAKE_UUID, used_mib=4000.0)


def _world(tmp_path):
    clock, src = Clock(), Source()
    db = tmp_path / "gpu.sqlite"
    arb = GpuArbiter(db, src, clock_ns=clock, lease_s=30, alive=lambda pid: True, monitor_required=False, hold_settle_s=0.0)
    return arb, src, clock, db


def _snapshot(folder):
    """Every entry under the folder, files with the hash of their bytes: what a look must leave exactly as it found it."""
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "folder"
            for p in sorted(folder.rglob("*"))}


def test_peek_file_of_a_missing_file_is_unavailable_with_the_reason_and_creates_nothing(tmp_path):
    for path in (tmp_path / "gpu.sqlite", tmp_path / "state" / "gpu" / "gpu.sqlite"):
        snap = peek_file(path, Clock())
        assert snap["available"] is False and snap["reason"] and set(snap) == {"available", "reason"}
    assert list(tmp_path.iterdir()) == []                 # no file, no journal, and not the parent folder either


def test_peek_file_reads_what_the_arbiter_itself_reads_at_every_stage_of_a_lease(tmp_path):
    arb, _, clock, db = _world(tmp_path)
    only_the_schema = {"available": True, "gpu_uuid": None, "lease": None, "hold": None, "waiters": [], "oom_cool_off": []}
    assert peek_file(db, clock) == arb.peek() == only_the_schema
    lease = arb.request("holder", "llama", 8000.0, 111, peak_proven=True).lease
    arb.set_profile(Profile.GAMING)
    assert not arb.request("waiter", "render", 4000.0, 222, peak_proven=True).granted
    assert arb.report_oom("bake") == 30.0
    clock.advance(12)
    held = {"available": True, "gpu_uuid": FAKE_UUID,
            "lease": {"owner": "holder", "workload": "llama", "vram_mib": 8000.0, "pid": 111, "token": 1, "held_s": 12.0,
                      "expires_in_s": 18.0, "expired": False},
            "hold": None,
            "waiters": [{"owner": "waiter", "workload": "render", "reason": "GPU_WAIT", "queued_s": 12.0}],
            "oom_cool_off": [{"workload": "bake", "count": 1, "cool_off_s": 18.0}]}
    assert peek_file(db, clock) == arb.peek() == held      # every field, pid and fencing token included
    assert peek_file(str(db), clock) == held               # the path may be text
    clock.advance(33)                                      # 15 s past the 30 s lease, and past the OOM cool-off
    past = peek_file(db, clock)
    assert past == arb.peek() and past["lease"]["expired"] is True and past["lease"]["expires_in_s"] == -15.0
    assert past["oom_cool_off"] == [] and past["waiters"][0]["queued_s"] == 45.0
    assert arb.release(lease).released
    on_hold = peek_file(db, clock)
    assert on_hold == arb.peek() and on_hold["lease"] is None
    assert on_hold["hold"] == {"owner": "holder", "why": "lease released", "held_s": 0.0}


def test_peek_file_writes_nothing_reads_no_telemetry_and_leaves_no_file_behind(tmp_path):
    arb, src, clock, db = _world(tmp_path)
    assert arb.request("holder", "llama", 8000.0, 111, peak_proven=True).granted
    clock.advance(45)                                      # an expired lease: where a reader could be tempted to tidy up
    reads, before = src.reads, _snapshot(tmp_path)
    first = peek_file(db, clock)
    assert first["lease"]["expired"] is True and peek_file(db, clock) == first        # looking twice changes nothing
    assert src.reads == reads                              # it has no source to read
    assert _snapshot(tmp_path) == before and list(before) == ["gpu.sqlite"]           # same bytes; no journal, -wal or -shm


def test_peek_file_takes_no_write_lock_so_it_reads_while_a_decision_holds_it(tmp_path):
    arb, _, clock, db = _world(tmp_path)
    assert arb.request("holder", "llama", 8000.0, 111, peak_proven=True).granted
    deciding = sqlite3.connect(db, isolation_level=None)
    try:
        deciding.execute("BEGIN IMMEDIATE")                # what every arbiter decision holds while it decides
        snap = peek_file(db, clock)                        # a reader that asked for the write lock would time out: unavailable
    finally:
        deciding.execute("ROLLBACK")
        deciding.close()
    assert snap["available"] is True and snap["lease"]["owner"] == "holder"


def test_peek_file_reports_a_stamp_from_the_future_as_unknown_never_as_a_negative_age(tmp_path):
    arb, _, clock, db = _world(tmp_path)
    assert arb.request("holder", "llama", 8000.0, 111, peak_proven=True).granted
    arb.set_profile(Profile.GAMING)
    assert not arb.request("waiter", "render", 4000.0, 222, peak_proven=True).granted
    clock.ns -= 400 * NS_PER_S                             # the reader's clock is behind the stamps (a clock that restarted)
    snap = peek_file(db, clock)
    assert snap == arb.peek() and snap["lease"]["held_s"] is None and snap["waiters"][0]["queued_s"] is None


def _garbage(folder):
    (folder / "gpu.sqlite").write_bytes(b"not a database " * 64)
    return folder / "gpu.sqlite"


def _empty(folder):
    (folder / "gpu.sqlite").write_bytes(b"")
    return folder / "gpu.sqlite"


def _another_database(folder):
    con = sqlite3.connect(folder / "other.sqlite")
    con.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, type TEXT)")
    con.commit()
    con.close()
    return folder / "other.sqlite"


def _a_folder(folder):
    return folder


def _a_nul_in_the_path(folder):
    return folder / "gpu\0.sqlite"


@pytest.mark.parametrize("make", [_garbage, _empty, _another_database, _a_folder, _a_nul_in_the_path])
def test_peek_file_reports_what_it_cannot_read_as_unavailable_with_the_reason(tmp_path, make):
    path = make(tmp_path)
    before = _snapshot(tmp_path)
    snap = peek_file(path, Clock())
    assert snap["available"] is False and snap["reason"] and set(snap) == {"available", "reason"}
    assert _snapshot(tmp_path) == before


def test_the_instance_peek_delegates_and_keeps_no_copy_of_the_queries():
    names = set(GpuArbiter.peek.__code__.co_names)
    assert {"peek_file", "_path", "_clock"} <= names and not names & {"sqlite3", "connect", "execute"}


def test_the_default_clock_of_peek_file_is_the_default_clock_of_the_arbiter():
    reader = inspect.signature(peek_file).parameters["clock_ns"].default
    writer = inspect.signature(GpuArbiter.__init__).parameters["clock_ns"].default
    assert reader is writer is time.monotonic_ns           # a consumer that passes no clock reads on the clock that wrote


# A process that only reads: it imports the function, looks once with the default clock, and reports what the import cost.
_READER = """
import json, sys
before = set(sys.modules)
from agent_runtime.gpu.arbiter import peek_file

snap = peek_file(sys.argv[1])
added = set(sys.modules) - before
print(json.dumps({"snap": snap,
                  "ours": sorted(m for m in added if m.split(".")[0] == "agent_runtime"),
                  "third_party": sorted({m.split(".")[0] for m in added} - set(sys.stdlib_module_names) - {"agent_runtime"}),
                  "ctypes": "ctypes" in added}))
"""


def test_a_process_that_only_reads_loads_no_gpu_binding_and_no_telemetry_source(tmp_path):
    arb, _, _, db = _world(tmp_path)
    assert arb.request("holder", "llama", 8000.0, 111, peak_proven=True).granted
    before = _snapshot(tmp_path)
    env = {**os.environ, "PYTHONUTF8": "1"}
    if SRC.is_dir():
        env["PYTHONPATH"] = str(SRC)
    out = subprocess.run([sys.executable, "-c", _READER, str(db)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
                         check=False)
    assert out.returncode == 0, out.stderr
    seen = json.loads(out.stdout)
    assert seen["snap"]["available"] is True and seen["snap"]["lease"]["owner"] == "holder"
    # the whole import a read-only consumer pays for: no NVML binding, no scripted source, no monitor, no Event Store.
    # A new entry here is a decision about what the Agent Bar loads, not an accident.
    assert seen["ours"] == ["agent_runtime", "agent_runtime.gpu", "agent_runtime.gpu.arbiter", "agent_runtime.gpu.policy",
                            "agent_runtime.gpu.procs", "agent_runtime.gpu.slot", "agent_runtime.gpu.telemetry"]
    assert seen["third_party"] == [] and seen["ctypes"] is False       # standard library only, and no native library loaded
    assert _snapshot(tmp_path) == before


def _corrupt(db, sql):
    con = sqlite3.connect(db)
    con.execute(sql)
    con.commit()
    con.close()


@pytest.mark.parametrize("sql,column", [
    ("UPDATE gpu_lease SET expires_ns='amanha'", "gpu_lease.expires_ns"),
    ("UPDATE gpu_lease SET granted_ns='ontem'", "gpu_lease.granted_ns"),
    ("UPDATE gpu_lease SET vram_mib='muita'", "gpu_lease.vram_mib"),
    ("UPDATE gpu_lease SET pid='eu'", "gpu_lease.pid"),
    ("UPDATE gpu_waiters SET since_ns='cedo'", "gpu_waiters.since_ns"),
    ("UPDATE gpu_oom SET until_ns='tarde'", "gpu_oom.until_ns"),
    ("UPDATE gpu_oom SET count='muitos'", "gpu_oom.count"),
])
def test_peek_file_a_column_of_the_wrong_type_is_unavailable_naming_the_column(tmp_path, sql, column):
    """#113: arithmetic on a text stamp used to leak TypeError to the read-only consumer (and text sorts above
    integers in SQLite, so a corrupt until_ns even passes the WHERE). Never coerced, never the value in the reason."""
    arb, _, clock, db = _world(tmp_path)
    assert arb.request("holder", "llama", 8000.0, 111, peak_proven=True).granted
    arb.set_profile(Profile.GAMING)
    assert not arb.request("waiter", "render", 4000.0, 222, peak_proven=True).granted
    assert arb.report_oom("bake") == 30.0
    _corrupt(db, sql)
    before = _snapshot(tmp_path)
    snap = peek_file(db, clock)
    assert snap["available"] is False and column in snap["reason"] and set(snap) == {"available", "reason"}
    assert _snapshot(tmp_path) == before  # peek writes nothing, not even on the error path


def test_peek_file_a_corrupt_hold_stamp_is_unavailable(tmp_path):
    arb, _, clock, db = _world(tmp_path)
    lease = arb.request("holder", "llama", 8000.0, 111, peak_proven=True).lease
    assert arb.release(lease).released
    _corrupt(db, "UPDATE gpu_hold SET since_ns='agora'")
    snap = peek_file(db, clock)
    assert snap["available"] is False and "gpu_hold.since_ns" in snap["reason"]


def test_peek_file_a_path_that_is_not_text_is_unavailable_not_typeerror():
    snap = peek_file(None, Clock())
    assert snap["available"] is False and set(snap) == {"available", "reason"}


def test_peek_file_sets_query_only_on_its_connection(tmp_path, monkeypatch):
    """#113 item 2: removing PRAGMA query_only=ON must turn a test red."""
    arb, _, clock, db = _world(tmp_path)
    assert arb.request("holder", "llama", 8000.0, 111, peak_proven=True).granted
    seen = []
    real_connect = sqlite3.connect

    class Proxy:
        def __init__(self, con):
            self._con = con

        def execute(self, sql, *a):
            seen.append(sql)
            return self._con.execute(sql, *a)

        def __getattr__(self, name):
            return getattr(self._con, name)

        def __setattr__(self, name, value):
            if name == "_con":
                object.__setattr__(self, name, value)
            else:
                setattr(self._con, name, value)

    import agent_runtime.gpu.arbiter as arbiter_mod
    monkeypatch.setattr(arbiter_mod.sqlite3, "connect", lambda *a, **k: Proxy(real_connect(*a, **k)))
    assert peek_file(db, clock)["available"] is True
    assert "PRAGMA query_only=ON" in seen
