"""Writes, on this machine, the files ``gpu_probe`` reads: ``keys.json`` and the "conversa" workload.

It records no approval, never opens the arbiter and loads no model: it asks Ollama (loopback) for its version, tags and
show, and nvidia-smi for the GPU and driver. Each key still needs its own named approval before a probe.

Where the four server settings of the key come from (no API reports them), in ``server_source``:
- ``server.log``: the last load of THIS model (same weights file) at THIS num_ctx with every layer on the GPU;
- ``declared``: with no such load, all four given on the command line. ``gpu_probe`` checks them against the real load
  and records INVALID on a difference, so a wrong declaration costs an approved attempt, never a false proof.
A declaration that the log contradicts is refused.

    python -m agent_runtime.gpu_probe_keys --out <dir> --model llama3.1:8b --num-ctx 8192

One JSON line. Exit 0: written. 2: refused, nothing written."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from .gpu.peak import ProbeKey
from .gpu_probe import WORKLOAD_NAME, Ollama, Refused, loaded_config

LOAD_MARK = 'msg="starting llama-server"'
BLOB = re.compile(r"sha256-([0-9a-f]{64})")
FIELDS = ("flash_attn", "kv_cache_type", "num_parallel", "num_batch")
WORKLOAD_FILE = "workload-conversa.json"

WORKLOAD = {   # what the app asks in a plain message: the model alone, no tools, no SketchUp or V-Ray
    "schema": "p2s.peak_probe_workload.v1",
    "name": WORKLOAD_NAME,
    "api": "/api/chat",
    "messages": [{"role": "user", "content": "Oi! Me explica em poucas frases o que você consegue fazer por mim hoje."}],
    "options": {"temperature": 0, "seed": 42, "num_predict": 256},
    "num_ctx": "per key",
    "think": False,
    "tools": [],
    "images": [],
    "stream": False,
    "alone": "nenhum outro modelo, SketchUp ou V-Ray carregado; sem gate nem render em paralelo",
}


def gpu_and_driver() -> tuple[str, str]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True, timeout=30).stdout.strip().splitlines()
    if len(out) != 1:
        raise Refused(f"exactly one GPU expected, nvidia-smi lists {len(out)}")
    name, driver = (part.strip() for part in out[0].rsplit(",", 1))
    return name, driver


def from_log(text: str, blob: str, num_ctx: int) -> dict:
    """The settings of the last load of ``blob`` at ``num_ctx`` with every layer on the GPU; {} without one."""
    for piece in reversed(text.split(LOAD_MARK)[1:]):
        command = piece.split("\n", 1)[0]
        _, seen = loaded_config(LOAD_MARK + piece)
        done, total = seen.get("layers", (0, 0))
        if blob in BLOB.findall(command) and seen.get("num_ctx") == num_ctx and total and done == total:
            return {f: seen[f] for f in FIELDS if f in seen}
    return {}


def server_settings(seen: dict, declared: dict) -> tuple[dict, str]:
    given = {f: v for f, v in declared.items() if v is not None}
    if wrong := [f"{f}: declared {v}, server.log {seen[f]}" for f, v in given.items() if f in seen and seen[f] != v]:
        raise Refused("declared values differ from the load in server.log: " + "; ".join(wrong))
    if len(seen) == len(FIELDS):
        return seen, "server.log"
    if len(given) == len(FIELDS):
        return given, "declared"
    raise Refused("server.log has no complete load of this model at this num_ctx with every layer on the GPU: load it "
                  "once under the arbiter, or declare all of --flash-attn, --kv-cache-type, --num-parallel and "
                  "--num-batch")


def build(ollama, a) -> tuple[dict, bytes]:
    tag = next((m for m in ollama.tags() if m.get("name") == a.model), None)
    if tag is None:
        raise Refused(f"{a.model} is not installed")
    found = re.search(r"^FROM .*?sha256-([0-9a-f]{64})", ollama.show(a.model).get("modelfile", ""), re.MULTILINE)
    if not found:
        raise Refused(f"/api/show does not name the weights file of {a.model}")
    log = a.server_log.read_text(encoding="utf-8", errors="replace") if a.server_log.is_file() else ""
    declared = {"flash_attn": None if a.flash_attn is None else a.flash_attn == "on",
                "kv_cache_type": a.kv_cache_type, "num_parallel": a.num_parallel, "num_batch": a.num_batch}
    settings, source = server_settings(from_log(log, found.group(1), a.num_ctx), declared)
    raw = json.dumps(WORKLOAD, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    gpu, driver = gpu_and_driver()
    version = ollama.version()
    key = ProbeKey(model=a.model, digest=tag["digest"], num_ctx=a.num_ctx, driver=driver, ollama_version=version,
                   workload_sha256=hashlib.sha256(raw).hexdigest(), **settings)
    doc = {"workloads": {WORKLOAD_NAME: {"sha256": key.workload_sha256, "file": WORKLOAD_FILE}},
           "gpu": gpu, "driver": driver, "ollama_version": version,
           "keys": [{"workload": WORKLOAD_NAME, "key": dataclasses.asdict(key), "key_id": key.id(),
                     "server_source": source}]}
    return doc, raw


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write the GPU-R17 probe key of the 'conversa' workload. Records nothing.")
    ap.add_argument("--out", required=True, type=Path, help="directory for keys.json and the workload file")
    ap.add_argument("--model", required=True)
    ap.add_argument("--num-ctx", required=True, type=int)
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--server-log", type=Path,
                    default=Path(os.environ.get("LOCALAPPDATA", ".")) / "Ollama" / "server.log")
    ap.add_argument("--flash-attn", choices=("on", "off"))
    ap.add_argument("--kv-cache-type")
    ap.add_argument("--num-parallel", type=int)
    ap.add_argument("--num-batch", type=int)
    a = ap.parse_args(argv)
    try:
        doc, raw = build(Ollama(a.ollama), a)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / WORKLOAD_FILE).write_bytes(raw)
        (a.out / "keys.json").write_bytes(json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8"))
    except Refused as exc:
        print(json.dumps({"status": "REFUSED", "detail": str(exc)}, ensure_ascii=False))
        return 2
    except Exception as exc:                                                   # noqa: BLE001 - one JSON line, always
        print(json.dumps({"status": "REFUSED", "detail": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 2
    print(json.dumps({"status": "WRITTEN", "keys": [{k: e[k] for k in ("key_id", "server_source")}
                                                    for e in doc["keys"]]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
