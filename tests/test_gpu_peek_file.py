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


def _everything_at_once(tmp_path):
    """One real file with a row in every table the look reads: a lease, a waiter and an OOM cool-off."""
    arb, _, clock, db = _world(tmp_path)
    lease = arb.request("holder", "llama", 8000.0, 111, peak_proven=True).lease
    arb.set_profile(Profile.GAMING)
    assert not arb.request("waiter", "render", 4000.0, 222, peak_proven=True).granted
    assert arb.report_oom("bake") == 30.0
    return arb, clock, db, lease


def _damage(db, table, column, value):
    con = sqlite3.connect(db)
    try:
        assert con.execute(f"UPDATE {table} SET {column}=?" + (" WHERE key='gpu_uuid'" if table == "gpu_state" else ""), (value,)).rowcount == 1
        con.commit()
    finally:
        con.close()


@pytest.mark.parametrize(("table", "column", "value"), [
    ("gpu_lease", "expires_ns", "amanha"), ("gpu_lease", "granted_ns", "ontem"), ("gpu_lease", "vram_mib", "muito"),
    ("gpu_lease", "pid", "um"), ("gpu_lease", "token", b"\x01"), ("gpu_lease", "owner", b"\xff"),
    ("gpu_lease", "workload", b"\xff"), ("gpu_waiters", "since_ns", "cedo"), ("gpu_waiters", "owner", b"\xff"),
    ("gpu_waiters", "workload", b"\xff"), ("gpu_waiters", "reason", b"\xff"), ("gpu_oom", "until_ns", "depois"),
    ("gpu_oom", "count", "duas"), ("gpu_oom", "workload", b"\xff"), ("gpu_state", "value", b"\xff"),
    ("gpu_hold", "since_ns", "ontem"), ("gpu_hold", "owner", b"\xff"), ("gpu_hold", "why", b"\xff")])
def test_peek_file_reports_a_column_of_the_wrong_type_as_unavailable_naming_the_column(tmp_path, table, column, value):
    arb, clock, db, lease = _everything_at_once(tmp_path)
    if table == "gpu_hold":
        assert arb.release(lease).released
    assert peek_file(db, clock)["available"] is True
    _damage(db, table, column, value)
    before = _snapshot(tmp_path)
    snap = peek_file(db, clock)
    assert snap["available"] is False and set(snap) == {"available", "reason"}
    assert f"{table}.{column}" in snap["reason"]
    assert _snapshot(tmp_path) == before


def test_peek_file_reports_a_table_that_lost_a_column_as_unavailable(tmp_path):
    _, clock, db, _ = _everything_at_once(tmp_path)
    con = sqlite3.connect(db)
    try:
        con.execute("ALTER TABLE gpu_lease DROP COLUMN expires_ns")
        con.commit()
    finally:
        con.close()
    snap = peek_file(db, clock)
    assert snap["available"] is False and set(snap) == {"available", "reason"} and "expires_ns" in snap["reason"]


def test_peek_file_reports_a_schema_that_is_not_utf8_as_unavailable(tmp_path):
    """One damaged byte in the stored CREATE TABLE text: sqlite3 fails to decode the column names with a UnicodeDecodeError."""
    _, clock, db, _ = _everything_at_once(tmp_path)
    raw = db.read_bytes()
    assert raw.count(b"used_at_grant_mib") == 1
    db.write_bytes(raw.replace(b"used_at_grant_mib", b"\xffsed_at_grant_mib"))
    snap = peek_file(db, clock)
    assert snap["available"] is False and snap["reason"] and set(snap) == {"available", "reason"}


@pytest.mark.parametrize(("table", "column", "value"), [
    ("gpu_lease", "expires_ns", float("inf")), ("gpu_lease", "vram_mib", float("inf")),
    ("gpu_waiters", "since_ns", float("-inf")), ("gpu_oom", "until_ns", float("inf"))])
def test_peek_file_reports_an_infinite_number_as_unavailable(tmp_path, table, column, value):
    _, clock, db, _ = _everything_at_once(tmp_path)
    _damage(db, table, column, value)
    snap = peek_file(db, clock)
    assert snap["available"] is False and f"{table}.{column}" in snap["reason"]


def test_peek_file_reads_through_a_query_only_connection(tmp_path, monkeypatch):
    """The second barrier behind mode=ro. The pragma cannot be seen from outside, so it is asked on the look's own
    connection while the look runs (the clock is read in the middle of it)."""
    _, clock, db, _ = _everything_at_once(tmp_path)
    connect, opened, asked = sqlite3.connect, [], []

    def recording_connect(*args, **kwargs):
        opened.append(connect(*args, **kwargs))
        return opened[-1]

    def asking_clock():
        asked.append(opened[-1].execute("PRAGMA query_only").fetchone()[0])
        return clock()

    monkeypatch.setattr(sqlite3, "connect", recording_connect)
    assert peek_file(db, asking_clock)["available"] is True
    assert len(opened) == 1 and asked == [1]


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
