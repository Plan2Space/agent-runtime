"""Runs ONE GPU-R17 peak probe of a model workload: the model alone, one /api/chat call, under a probe lease. The
workloads are "conversa" (no tools) and "ferramentas" (the engine's tool definitions; no tool is executed).

The driver only executes and measures. The key (and its named approval) comes from outside: without an approval the
arbiter refuses and nothing is loaded. Before the lease it refuses a key that cannot match this machine (workload hash,
model digest, Ollama version, driver, a model already loaded). A load that was not entirely on the GPU (/api/ps
``size_vram`` below ``size``, or layers not all offloaded) or that differs from the key in Ollama's server.log is
recorded INVALID; Ollama's settings are never changed to match. Once the lease is granted, a failure is RECORDED.

    python -m agent_runtime.gpu_probe --keys keys.json --key-id <id> --ceiling-mib 9000 --gpu-arbiter-db <db>

One JSON line. Exit 0: PROVEN. 1: recorded with another verdict. 2: refused, nothing was loaded. 3: an error that left
no record (check /api/ps)."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import http.client
import json
import os
import re
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

from .gpu import GpuRefused, gpu_slot
from .gpu.arbiter import PROBE_IDLE_SLACK_MAX_MIB, PROBE_IDLE_SLACK_MIB, check_idle_slack
from .gpu.peak import BASE_SAMPLES, MAX_PROBE_S, MIN_LOAD_SAMPLES, RECOVERY_TOLERANCE_MIB, PeakMeter, ProbeKey, Verdict
from .gpu.telemetry import NS_PER_S

OWNER, WORKLOAD_NAME = "gpu-probe", "conversa"
TOOLS_WORKLOAD_NAME = "ferramentas"
TICK_S = 0.5
SETTLE_S = 60.0                 # how long the unload may take to give the memory back before the post baseline
LOOPBACK = ("127.0.0.1", "localhost", "::1")
OUT_OF_MEMORY = re.compile(r"out[ _]?of[ _]?(device[ _]?)?memory|cudaErrorMemoryAllocation|failed to allocate|"
                           r"unable to allocate|cudamalloc|allocation[^\n]{0,40}failed", re.IGNORECASE)


class Refused(Exception):
    """Nothing was loaded."""


class Ollama:
    """The calls a probe needs, over http.client to a loopback address. ``cancel`` drops the running chat."""

    def __init__(self, url: str, *, timeout_s: float = MAX_PROBE_S):
        parts = urlsplit(url)
        if parts.scheme != "http" or parts.hostname not in LOOPBACK:
            raise Refused(f"Ollama must be a loopback http endpoint, not {url!r}")
        self.host, self.port, self.timeout = parts.hostname, parts.port or 11434, timeout_s
        self._chat: http.client.HTTPConnection | None = None
        self._cancelled = False

    def _call(self, method: str, path: str, body: dict | None = None, *, chat: bool = False) -> dict:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout if chat else 30.0)
        if chat:
            self._chat = conn
            if self._cancelled:             # cancelled before the request left: it must not load anything
                raise RuntimeError("cancelled")
        try:
            conn.request(method, path, body=None if body is None else json.dumps(body).encode("utf-8"),
                         headers={"Content-Type": "application/json"} if body else {})
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"{method} {path} answered HTTP {resp.status}: {raw[:300]!r}")
            return json.loads(raw) if raw.strip() else {}
        finally:
            conn.close()

    def version(self) -> str:
        return self._call("GET", "/api/version")["version"]

    def tags(self) -> list[dict]:
        return self._call("GET", "/api/tags")["models"]

    def show(self, model: str) -> dict:
        return self._call("POST", "/api/show", {"model": model})

    def ps(self) -> list[dict]:
        return self._call("GET", "/api/ps")["models"]

    def chat(self, payload: dict) -> dict:
        return self._call("POST", "/api/chat", payload, chat=True)

    def cancel(self) -> bool:
        self._cancelled = True
        conn = self._chat
        if conn is not None and conn.sock is not None:
            conn.sock.shutdown(socket.SHUT_RDWR)
        return True

    def unload(self, model: str) -> bool:
        self._call("POST", "/api/generate", {"model": model, "keep_alive": 0})
        return True


def nvidia_driver() -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                          text=True, check=True, timeout=30).stdout.strip()


def loaded_config(text: str) -> tuple[int, dict]:
    """(number of loads, what the last one reports) from a piece of Ollama's server.log."""
    pieces = text.split('msg="starting llama-server"')
    last = pieces[-1] if len(pieces) > 1 else ""
    seen: dict = {}
    for field, pattern in (("num_parallel", r"n_seq_max\s+= (\d+)"), ("num_ctx", r"llama_context: n_ctx\s+= (\d+)"),
                           ("num_batch", r"llama_context: n_batch\s+= (\d+)"), ("kv_cache_type", r"\bK \((\w+)\)")):
        if m := re.search(pattern, last):
            seen[field] = m.group(1) if field == "kv_cache_type" else int(m.group(1))
    if m := re.search(r"offloaded (\d+)/(\d+) layers to GPU", last):
        seen["layers"] = (int(m.group(1)), int(m.group(2)))
    # "flash_attn = auto" says nothing: the effective choice is the resolve line
    if m := re.search(r"Flash Attention (enabled|disabled)|flash_attn\s+= (enabled|disabled)", last):
        seen["flash_attn"] = (m.group(1) or m.group(2)) == "enabled"
    return len(pieces) - 1, seen


def _mismatch(key: ProbeKey, text: str) -> str:
    loads, seen = loaded_config(text)
    if loads != 1:
        return f"server.log shows {loads} loads during the probe, exactly 1 expected"
    wrong = [f"{f}: key {getattr(key, f)}, loaded {seen.get(f, 'not reported')}"
             for f in ("num_parallel", "num_ctx", "num_batch", "kv_cache_type", "flash_attn")
             if seen.get(f) != getattr(key, f)]
    done, total = seen.get("layers", (0, 0))
    if not total or done != total:
        wrong.append(f"layers on the GPU: {f'{done} of {total}' if total else 'not reported'}")
    return "; ".join(wrong)


def _checks(ollama, key: ProbeKey, workload: dict, workload_bytes: bytes, server_log: Path,
               driver_version: Callable[[], str]) -> None:
    name = workload.get("name")
    if name not in (WORKLOAD_NAME, TOOLS_WORKLOAD_NAME) or workload.get("api") != "/api/chat" or workload.get("images") \
            or bool(workload.get("tools")) != (name == TOOLS_WORKLOAD_NAME):
        raise Refused(f"this driver only runs {WORKLOAD_NAME!r} (/api/chat, no tools, no images) and "
                      f"{TOOLS_WORKLOAD_NAME!r} (/api/chat with tools, no images)")
    if hashlib.sha256(workload_bytes).hexdigest() != key.workload_sha256:
        raise Refused("the workload file is not the one of the key (sha256 differs)")
    if not Path(server_log).is_file():
        raise Refused(f"server.log not found at {server_log}: the load could not be checked against the key")
    if (v := ollama.version()) != key.ollama_version:
        raise Refused(f"Ollama is {v}, the key says {key.ollama_version}")
    if (d := driver_version()) != key.driver:
        raise Refused(f"driver is {d}, the key says {key.driver}")
    if not any(m.get("name") == key.model and m.get("digest") == key.digest for m in ollama.tags()):
        raise Refused(f"{key.model} with digest {key.digest[:12]} is not installed")
    if loaded := [m.get("name") for m in ollama.ps()]:
        raise Refused(f"a model is already loaded ({', '.join(map(str, loaded))}): the probe needs the GPU idle")


def _preflight(*args) -> None:
    try:
        _checks(*args)
    except Refused:
        raise
    except Exception as exc:                                                   # noqa: BLE001 - nothing was loaded
        raise Refused(f"could not check this machine: {type(exc).__name__}: {exc}") from exc


def run_probe(arbiter, source, ollama, key: ProbeKey, *, workload: dict, workload_bytes: bytes, ceiling_mib: float,
              server_log: Path, max_s: float = MAX_PROBE_S, driver_version: Callable[[], str] = nvidia_driver,
              clock_ns: Callable[[], int] = time.monotonic_ns, sleep: Callable[[float], None] = time.sleep,
              run_id: str | None = None, idle_slack_mib: float | None = None) -> dict:
    out = {"status": "REFUSED", "key_id": key.id(), "model": key.model, "num_ctx": key.num_ctx}
    try:
        if idle_slack_mib is not None:
            try:
                check_idle_slack(idle_slack_mib)
            except ValueError as exc:
                raise Refused(str(exc)) from exc
        _preflight(ollama, key, workload, workload_bytes, server_log, driver_version)
        with gpu_slot(arbiter, OWNER, f"peak-probe:{workload['name']}", ceiling_mib, peak_probe=key,
                      idle_slack_mib=idle_slack_mib, heartbeat_s=arbiter.lease_seconds / 3) as slot:
            if ollama.ps():                         # something may have loaded while the lease was being granted
                raise Refused("a model was loaded while the lease was being granted: nothing was measured")
            offset = Path(server_log).stat().st_size
            record = _measure(slot, source, ollama, key, workload, ceiling_mib, max_s, clock_ns, sleep)
            if record.load_confirmed:
                with open(server_log, "rb") as f:
                    f.seek(offset)
                    wrong = _mismatch(key, f.read().decode("utf-8", errors="replace"))
                if wrong:
                    record = dataclasses.replace(record, verdict=Verdict.INVALID,
                                                 detail=f"loaded config differs from the key: {wrong}; {record.detail}")
            arbiter.record_peak(slot.lease, record, run_id=run_id)
    except (Refused, GpuRefused) as exc:
        return {**out, "detail": str(exc)}
    return {**out, "status": "RECORDED", "verdict": record.verdict.value, "detail": record.detail,
            "peak_delta_mib": record.peak_delta_mib, "duration_s": record.duration_s,
            "proven_peak_mib": arbiter.proven_peak(key)}


def _measure(slot, source, ollama, key, workload, ceiling_mib, max_s, clock_ns, sleep):
    meter = PeakMeter(source, clock_ns, key, ceiling_mib=ceiling_mib, max_s=max_s, cancel=ollama.cancel,
                      unload=lambda: ollama.unload(key.model), advise=slot.advice)
    base = source.read(clock_ns()).vram_used_mib       # what the unload has to give back
    for _ in range(BASE_SAMPLES):
        meter.observe_base()
        sleep(TICK_S)
    try:
        meter.start_load()
    except RuntimeError:                    # unsteady or missing baseline: the meter holds the verdict
        return meter.finish()
    payload = {"model": key.model, "messages": workload["messages"], "stream": False, "keep_alive": "5m",
               "options": {**workload.get("options", {}), "num_ctx": key.num_ctx}}
    if workload.get("tools"):
        payload["tools"] = workload["tools"]
    if "think" in workload:
        payload["think"] = workload["think"]
    result: dict = {}

    def load() -> None:
        try:
            result["answer"] = ollama.chat(payload)
        except Exception as exc:                                              # noqa: BLE001 - judged below
            result["error"] = f"{type(exc).__name__}: {exc}"

    done = threading.Event()

    def watch() -> None:                    # independent of the sampler: a stalled NVML read still gets stopped
        while not done.wait(TICK_S):
            meter.watchdog()

    worker = threading.Thread(target=load, name="peak-probe-chat", daemon=True)
    watcher = threading.Thread(target=watch, name="peak-probe-watchdog", daemon=True)
    resident: dict | None = None
    samples, clean, failure = 0, False, None
    try:
        try:
            worker.start()
            watcher.start()
            while not meter.aborted:
                if resident is None:
                    entry = [m for m in ollama.ps() if m.get("name") == key.model and m.get("context_length")]
                    if entry and meter.confirm_loaded(entry):
                        resident = entry[0]
                if not meter.observe():
                    break
                samples += 1
                if not worker.is_alive():
                    if "error" in result or resident is None or samples >= MIN_LOAD_SAMPLES:
                        break
                sleep(TICK_S)
            if OUT_OF_MEMORY.search(result.get("error", "")):
                meter.oom(result["error"])
            elif resident is None and not meter.aborted:
                meter.confirm_loaded([])
            elif "answer" in result:
                meter.workload_done()
        except Exception as exc:                                               # noqa: BLE001 - recorded, not lost
            failure = f"{type(exc).__name__}: {exc}"
            _quietly(ollama.cancel)
        meter.stop()
        clean = True
    finally:
        done.set()
        if not clean:                        # an interruption: never leave the model loading
            _quietly(ollama.cancel)
        worker.join(timeout=30)
        _quietly(ollama.unload, key.model)   # a cancel that came before the connection did not stop the load
    loaded = True
    for _ in range(int(SETTLE_S / TICK_S)):
        try:
            loaded = bool(ollama.ps())
            used = source.read(clock_ns()).vram_used_mib
        except Exception as exc:                                               # noqa: BLE001
            failure, used = failure or f"{type(exc).__name__}: {exc}", None
        if not loaded and used is not None and base is not None and used <= base + RECOVERY_TOLERANCE_MIB:
            break
        sleep(TICK_S)
    for _ in range(BASE_SAMPLES):
        meter.observe_post()
        sleep(TICK_S)
    record = meter.finish()
    if loaded:
        failure = failure or "the model is still loaded after the unload"
    if worker.is_alive():
        failure = failure or "the chat did not stop"
    if failure and record.verdict in (Verdict.PROVEN, Verdict.FAILED):
        record = dataclasses.replace(record, verdict=Verdict.FAILED, detail=failure)
    if resident is not None:
        size, vram = resident.get("size"), resident.get("size_vram")
        if not (isinstance(size, int) and isinstance(vram, int) and vram >= size > 0):
            record = dataclasses.replace(record, verdict=Verdict.INVALID,
                                         detail=f"not entirely on the GPU: size_vram {vram} of size {size}")
    return record


def _quietly(fn, *args) -> None:
    """A stop that fails is seen afterwards, in /api/ps; it must not hide the measurement."""
    try:
        fn(*args)
    except Exception:                                                          # noqa: BLE001
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run ONE GPU-R17 peak probe of a model workload.")
    ap.add_argument("--keys", required=True, type=Path, help="keys.json with the keys and their workload files")
    ap.add_argument("--key-id", required=True)
    ap.add_argument("--ceiling-mib", required=True, type=float)
    ap.add_argument("--gpu-arbiter-db", required=True)
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--server-log", type=Path,
                    default=Path(os.environ.get("LOCALAPPDATA", ".")) / "Ollama" / "server.log")
    ap.add_argument("--max-s", type=float, default=MAX_PROBE_S)
    ap.add_argument("--idle-slack-mib", type=float,
                    help=f"VRAM in use allowed above the reserve before the probe (default {PROBE_IDLE_SLACK_MIB:.0f}, "
                         f"max {PROBE_IDLE_SLACK_MAX_MIB:.0f})")
    a = ap.parse_args(argv)
    try:
        ollama = Ollama(a.ollama)
        try:
            doc = json.loads(a.keys.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Refused(f"cannot read {a.keys}: {exc}") from exc
        entry = next((k for k in doc["keys"] if k["key_id"] == a.key_id), None)
        if entry is None:
            raise Refused(f"no key {a.key_id} in {a.keys}")
        key = ProbeKey(**entry["key"])
        if key.id() != a.key_id:
            raise Refused("the key_id in the file is not the id of its own fields")
        raw = (a.keys.parent / doc["workloads"][entry["workload"]]["file"]).read_bytes()
        from .local_gate import open_arbiter
        arbiter, why = open_arbiter(a.gpu_arbiter_db)
        if arbiter is None:
            raise Refused(why)
        from .gpu.nvml import NvmlSource
        out = run_probe(arbiter, NvmlSource(), ollama, key, workload=json.loads(raw), workload_bytes=raw,
                        ceiling_mib=a.ceiling_mib, server_log=a.server_log, max_s=a.max_s,
                        run_id=f"probe-{int(time.time_ns() // NS_PER_S)}", idle_slack_mib=a.idle_slack_mib)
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
