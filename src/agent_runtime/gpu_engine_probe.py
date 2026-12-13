"""Runs ONE GPU-R17 peak probe of the Plan2Space engine: a SketchUp build or a V-Ray GPU render, under a probe lease.

The driver only executes and measures. The ``EngineKey`` (and its named approval) comes from outside. It runs the engine's
own command line as a child process and, if it has to stop, kills that process tree only (by PID, never by name).
PROVEN needs the whole job done AND seen doing GPU work: versions of the run equal to the key, every planned frame
rendered by V-Ray GPU at the key's resolution, the ``vray.exe`` PROCESS busy on the GPU (NVML per-process utilisation, not
the whole card's) for at least half of the time it ran, no process left behind. No per-process data: not proven.

    python -m agent_runtime.gpu_engine_probe --keys keys.json --key-id <id> --ceiling-mib 9000 --gpu-arbiter-db <db>
        --engine-repo <checkout> --engine-python <python> --out-dir <dir>

A render key says ``render_device`` "gpu_rtx" and ``preset`` "noise<threshold>" of the spec's engine.

A job file (``workloads`` in keys.json; its paths are relative to the engine checkout): ``{"fixture": ...}`` for a
build, ``{"render_spec": ..., "skp": ..., "only": ["scene_camera", ...]}`` for a render.
One JSON line. Exit 0: PROVEN. 1: recorded with another verdict. 2: refused, nothing ran. 3: an error that left no
record (check for SketchUp/V-Ray processes)."""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import re
import struct
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .gpu import GpuRefused, gpu_slot
from .gpu.peak import BASE_SAMPLES, MAX_PROBE_S, RECOVERY_TOLERANCE_MIB, EngineKey, PeakMeter, Verdict
from .gpu.telemetry import NS_PER_S

OWNER = "gpu-probe"
TICK_S = 0.5
SETTLE_S = 60.0
IMAGES = ("SketchUp.exe", "vray.exe")
RTX_FLAG = "-rtEngine=7"
BUSY_UTIL_PCT = 50.0
MIN_BUSY_SHARE = 0.5            # of the time vray.exe runs (and of the frame time); a CPU render leaves the GPU idle
FRESH_S = 2.0                   # how long a per-process sample speaks for the process
MIN_SEEN_SHARE = 0.8            # of the frame time V-Ray reports: vray.exe has to have been watched that long
OUT_OF_MEMORY = re.compile(r"out[ _]?of[ _]?(device[ _]?)?memory|cudaErrorMemoryAllocation|failed to allocate|"
                           r"unable to allocate|cudamalloc|not enough memory", re.IGNORECASE)


class Refused(Exception):
    """Nothing ran."""


def running_images() -> dict[str, set[int]]:
    """The PIDs of SketchUp/V-Ray, by image name; only the ones running. Raises when the table cannot be read."""
    out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, check=True, timeout=30,
                         stdin=subprocess.DEVNULL).stdout.decode("cp1252", "replace")    # one call, every tick
    names = {n.lower(): n for n in IMAGES}
    found: dict[str, set[int]] = {}
    for row in csv.reader(out.splitlines()):
        if len(row) > 1 and row[0].lower() in names and row[1].isdigit():
            found.setdefault(names[row[0].lower()], set()).add(int(row[1]))
    return found


def nvidia_driver() -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                          text=True, check=True, timeout=30).stdout.strip()


def spawn(cmd: list[str], cwd: Path, log: Path):
    with open(log, "wb") as out:
        return subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)


def kill_tree(proc) -> bool:
    """Our child and its descendants, by PID. Once it has exited its PID may belong to someone else: do nothing."""
    if proc.poll() is None:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False, timeout=30)
    return True


class _Tap:
    """The telemetry source, keeping for the samples taken while ``vray.exe`` runs: the seconds, and those in which
    that process (by PID, not the whole card) was busy on the GPU."""

    def __init__(self, source):
        self.source, self.pids, self.vray_s, self.busy_s, self._last = source, set(), 0.0, 0.0, None
        self.overlap, self._since_us, self._busy_at = False, 0, None

    def read(self, now_ns):
        s = self.source.read(now_ns)
        if self.pids and self._last is not None:
            dt = min((now_ns - self._last) / NS_PER_S, 2.0)
            self.vray_s += dt
            samples = [x for x in self.source.process_utilization(self._since_us) if x[2] > self._since_us]
            self._since_us = max([self._since_us, *(ts for _, _, ts in samples)])
            mine = [sm for pid, sm, _ in samples if pid in self.pids]
            if mine:
                self._busy_at = now_ns if sum(mine) / len(mine) >= BUSY_UTIL_PCT else None
            if self._busy_at is not None and now_ns - self._busy_at <= FRESH_S * NS_PER_S:
                self.busy_s += dt
        self._last = now_ns
        return s


def _command(key: EngineKey, job: dict, repo: Path, python: str, out_dir: Path, run_id: str) -> list[str]:
    tail = ["--out-dir", str(out_dir), "--run-id", run_id]
    if key.kind == "build":
        return [python, "-m", "p2s_engine.run", str(repo / job["fixture"]), *tail]
    return [python, "-m", "p2s_engine.render", str(repo / job["render_spec"]), str(repo / job["skp"]), *tail,
            "--only", *job["only"]]


def _checks(key: EngineKey, job: dict, repo: Path, python: str, source, driver_version, processes, clock_ns) -> None:
    if not Path(python).is_file():
        raise Refused(f"engine python not found: {python}")
    needed = ("fixture",) if key.kind == "build" else ("render_spec", "skp")
    for name in needed:
        if not (repo / job[name]).is_file():
            raise Refused(f"{name} not found in the engine checkout: {job[name]}")
    if key.kind == "render":
        if not job.get("only"):
            raise Refused("a render job names its frames in 'only'")
        spec = json.loads((repo / job["render_spec"]).read_text(encoding="utf-8"))
        engine = spec.get("engine") or {}
        if engine.get("kind") != "gpu_rtx":
            raise Refused("the render spec is not engine gpu_rtx: a CPU render proves nothing about the GPU")
        preset = f"noise{engine.get('noise_threshold')}"
        if (key.render_device, key.preset) != ("gpu_rtx", preset):
            raise Refused(f"the spec renders on gpu_rtx with preset {preset}, the key says {key.render_device} "
                          f"{key.preset}")
    if (d := driver_version()) != key.driver:
        raise Refused(f"driver is {d}, the key says {key.driver}")
    if (uuid := source.read(clock_ns()).uuid) != key.gpu_uuid:
        raise Refused(f"this GPU is {uuid}, the key names another one")
    if busy := processes():
        raise Refused(f"already running: {', '.join(sorted(busy))}; the probe needs them closed")


def run_probe(arbiter, source, key: EngineKey, job: dict, *, repo: Path, python: str, out_dir: Path,
              ceiling_mib: float, max_s: float = MAX_PROBE_S, run_id: str | None = None,
              driver_version: Callable[[], str] = nvidia_driver, processes=running_images, start=spawn,
              kill=kill_tree, clock_ns: Callable[[], int] = time.monotonic_ns,
              sleep: Callable[[float], None] = time.sleep) -> dict:
    out = {"status": "REFUSED", "key_id": key.id(), "kind": key.kind}
    repo, out_dir = Path(repo).resolve(), Path(out_dir).resolve()
    run_id = run_id or f"probe-{key.id()[:8]}-{time.time_ns() // NS_PER_S}"
    try:
        try:
            _checks(key, job, repo, python, source, driver_version, processes, clock_ns)
            if (out_dir / run_id).exists():
                raise Refused(f"{out_dir / run_id} already exists: an old manifest must not be read as this run")
            out_dir.mkdir(parents=True, exist_ok=True)
        except Refused:
            raise
        except Exception as exc:                                                # noqa: BLE001 - nothing ran
            raise Refused(f"could not check this machine: {type(exc).__name__}: {exc}") from exc
        with gpu_slot(arbiter, OWNER, f"peak-probe:engine-{key.kind}", ceiling_mib, peak_probe=key,
                      heartbeat_s=arbiter.lease_seconds / 3) as slot:
            try:                              # the grant spent an attempt: whatever happens now is recorded
                if busy := processes():
                    raise RuntimeError(f"started while the lease was being granted: {', '.join(sorted(busy))}")
                cmd = _command(key, job, repo, python, out_dir, run_id)
                record = _measure(slot, _Tap(source), key, job, cmd, repo, out_dir / run_id,
                                  out_dir / f"{run_id}.log", ceiling_mib, max_s, processes, start, kill, clock_ns, sleep)
            except Exception as exc:                                            # noqa: BLE001 - recorded, not lost
                record = _unmeasured(source, clock_ns, key, ceiling_mib, f"{type(exc).__name__}: {exc}")
            arbiter.record_peak(slot.lease, record, run_id=run_id)
    except (Refused, GpuRefused) as exc:
        return {**out, "detail": str(exc)}
    return {**out, "status": "RECORDED", "run_id": run_id, "verdict": record.verdict.value, "detail": record.detail,
            "peak_delta_mib": record.peak_delta_mib, "duration_s": record.duration_s,
            "proven_peak_mib": arbiter.proven_peak(key)}


def _unmeasured(source, clock_ns, key, ceiling_mib, why):
    record = PeakMeter(source, clock_ns, key, ceiling_mib=ceiling_mib, max_s=MAX_PROBE_S, cancel=lambda: True,
                       unload=lambda: True).finish()
    return dataclasses.replace(record, verdict=Verdict.FAILED, detail=why)


def _measure(slot, tap, key, job, cmd, repo, run_dir, log, ceiling_mib, max_s, processes, start, kill, clock_ns,
             sleep):
    proc = None

    def stop_child() -> bool:
        return proc is None or kill(proc)

    meter = PeakMeter(tap, clock_ns, key, ceiling_mib=ceiling_mib, max_s=max_s, cancel=stop_child, unload=stop_child,
                      advise=slot.advice)
    base = tap.read(clock_ns()).vram_used_mib
    for _ in range(BASE_SAMPLES):
        meter.observe_base()
        sleep(TICK_S)
    try:
        meter.start_load()
    except RuntimeError:
        return meter.finish()
    done = threading.Event()

    def watch() -> None:
        while not done.wait(TICK_S):
            meter.watchdog()

    watcher = threading.Thread(target=watch, name="engine-probe-watchdog", daemon=True)
    seen, failure = False, None
    try:
        try:
            proc = start(cmd, repo, log)
            watcher.start()
            while not meter.aborted:
                running = processes()
                if not seen and running:
                    seen = meter.confirm_running(True)
                tap.pids = set(running.get("vray.exe", ()))
                tap.overlap = tap.overlap or len(tap.pids) > 1
                if not meter.observe() or proc.poll() is not None:
                    break
                sleep(TICK_S)
            if not meter.aborted:
                if not seen:
                    meter.confirm_running(False)
                elif proc.poll() == 0:
                    meter.workload_done()
        except Exception as exc:                                                # noqa: BLE001 - recorded, not lost
            failure = f"{type(exc).__name__}: {exc}"
    finally:
        tap.pids = set()
        done.set()
        stop_child()                        # also on an interruption: never leave the engine running
    meter.stop()
    left: dict[str, set[int]] | None = None
    for _ in range(int(SETTLE_S / TICK_S)):
        try:
            left = processes()
            used = tap.source.read(clock_ns()).vram_used_mib
        except Exception as exc:                                                # noqa: BLE001
            failure, used = failure or f"{type(exc).__name__}: {exc}", None
        if not left and used is not None and base is not None and used <= base + RECOVERY_TOLERANCE_MIB:
            break
        sleep(TICK_S)
    for _ in range(BASE_SAMPLES):
        meter.observe_post()
        sleep(TICK_S)
    record = meter.finish()
    if left is None or left:
        failure = failure or f"the engine left a process behind: {', '.join(sorted(left or ['unknown']))}"
    if failure and record.verdict in (Verdict.PROVEN, Verdict.FAILED):
        record = dataclasses.replace(record, verdict=Verdict.FAILED, detail=f"{failure}; {record.detail}")
    if OUT_OF_MEMORY.search(_text(log, *sorted(run_dir.glob("renders/*.vray.log")))) and \
            record.verdict is not Verdict.INVALID:
        return dataclasses.replace(record, verdict=Verdict.OOM,
                                   detail=f"out of memory in the engine's log; {record.detail}")
    if record.verdict is Verdict.PROVEN:
        try:
            wrong = _judge_run(key, job, run_dir, tap)
        except Exception as exc:                                                # noqa: BLE001 - unreadable = unproven
            wrong = (Verdict.FAILED, f"the run's manifest could not be read: {type(exc).__name__}: {exc}")
        if wrong:
            record = dataclasses.replace(record, verdict=wrong[0], detail=f"{wrong[1]}; {record.detail}")
        elif key.kind == "render":              # what the 50 % threshold was judged on, for its calibration
            frame_s = sum(o["render"]["frame_s"] for o in _manifest(key, run_dir)["outputs"])
            record = dataclasses.replace(record, detail=f"vray.exe busy_s={tap.busy_s:.1f} vray_s={tap.vray_s:.1f} "
                                                        f"frame_s={frame_s:.0f}; {record.detail}")
    return record


def _text(*paths: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in paths if p.is_file())


def _manifest(key: EngineKey, run_dir: Path) -> dict:
    name = "run_manifest.json" if key.kind == "build" else "render_manifest.json"
    return json.loads((run_dir / name).read_text(encoding="utf-8"))


def _judge_run(key: EngineKey, job: dict, run_dir: Path, tap: _Tap) -> tuple[Verdict, str] | None:
    """None when the run is what the key describes and really used the GPU."""
    m = _manifest(key, run_dir)
    if m.get("status") != "OK" or m.get("verdict") != "PASS":
        return Verdict.FAILED, f"the engine run ended {m.get('status')} / {m.get('verdict')}"
    info = m["sketchup"] if key.kind == "build" else m["export"]
    sketchup = info["version" if key.kind == "build" else "sketchup_version"]
    if str(sketchup) != str(key.sketchup_version):
        return Verdict.INVALID, f"SketchUp is {sketchup}, the key says {key.sketchup_version}"
    if key.kind == "build":
        return None
    if str(info["vray_version"]) != str(key.vray_version):   # the engine writes a number (72001)
        return Verdict.INVALID, f"V-Ray is {info['vray_version']}, the key says {key.vray_version}"
    outputs = m["outputs"]
    if sorted(o["key"] for o in outputs) != sorted(job["only"]):
        return Verdict.FAILED, f"frames rendered {[o['key'] for o in outputs]}, planned {job['only']}"
    frame_s = 0.0
    for o in outputs:
        r = o["render"]
        if RTX_FLAG not in r["engine_args"]:
            return Verdict.INVALID, f"frame {o['key']} was not rendered by V-Ray GPU"
        if r["exit_code"] != 0 or r["errors"] != 0 or not r["png_written"] or not r["frame_s"]:
            return Verdict.FAILED, f"frame {o['key']} did not finish cleanly"
        head = (run_dir / o["png"]).read_bytes()[:24]
        width, height = struct.unpack(">II", head[16:24])
        if f"{width}x{height}" != key.resolution:
            return Verdict.INVALID, f"frame {o['key']} is {width}x{height}, the key says {key.resolution}"
        frame_s += r["frame_s"]
    vray_s, busy_s = tap.vray_s, tap.busy_s
    if tap.overlap:
        return Verdict.INVALID, "more than one vray.exe at once: the GPU work cannot be told apart"
    if vray_s < MIN_SEEN_SHARE * frame_s:
        return Verdict.INVALID, f"vray.exe was watched for {vray_s:.0f} s of {frame_s:.0f} s of frames"
    if busy_s < MIN_BUSY_SHARE * max(vray_s, frame_s):
        return Verdict.INVALID, (f"vray.exe was busy on the GPU for {busy_s:.0f} s of the {vray_s:.0f} s it ran: "
                                 "the render did not run on it")
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run ONE GPU-R17 peak probe of the engine (SketchUp build or render).")
    ap.add_argument("--keys", required=True, type=Path)
    ap.add_argument("--key-id", required=True)
    ap.add_argument("--ceiling-mib", required=True, type=float)
    ap.add_argument("--gpu-arbiter-db", required=True)
    ap.add_argument("--engine-repo", required=True, type=Path)
    ap.add_argument("--engine-python", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--max-s", type=float, default=MAX_PROBE_S)
    a = ap.parse_args(argv)
    try:
        try:
            doc = json.loads(a.keys.read_text(encoding="utf-8"))
            entry = next((k for k in doc["keys"] if k["key_id"] == a.key_id), None)
            if entry is None:
                raise Refused(f"no key {a.key_id} in {a.keys}")
            key = EngineKey(**entry["key"])
            job = json.loads((a.keys.parent / doc["workloads"][entry["workload"]]["file"]).read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise Refused(f"cannot read the key from {a.keys}: {type(exc).__name__}: {exc}") from exc
        if key.id() != a.key_id:
            raise Refused("the key_id in the file is not the id of its own fields")
        from .local_gate import open_arbiter
        arbiter, why = open_arbiter(a.gpu_arbiter_db)
        if arbiter is None:
            raise Refused(why)
        from .gpu.nvml import NvmlSource
        out = run_probe(arbiter, NvmlSource(), key, job, repo=a.engine_repo, python=a.engine_python,
                        out_dir=a.out_dir, ceiling_mib=a.ceiling_mib, max_s=a.max_s)
    except Refused as exc:
        out = {"status": "REFUSED", "detail": str(exc)}
    except Exception as exc:                                                   # noqa: BLE001 - never exit 1 by accident
        out = {"status": "ERROR", "detail": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(out, ensure_ascii=False))
    if out["status"] != "RECORDED":
        return 2 if out["status"] == "REFUSED" else 3
    return 0 if out["verdict"] == "PROVEN" else 1


if __name__ == "__main__":
    raise SystemExit(main())
