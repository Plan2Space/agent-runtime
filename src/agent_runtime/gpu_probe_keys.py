"""Writes, on this machine, the files ``gpu_probe`` reads: ``keys.json`` and one workload: "conversa", or
"ferramentas" (``--workload ferramentas --engine-root <checkout>``: the local tool loop's system prompt, one build
request and the engine's own tool definitions).

It records no approval, never opens the arbiter and loads no model: it asks Ollama (loopback) for its version, tags and
show, and nvidia-smi for the GPU and driver. Each key still needs its own named approval before a probe.

Existing files with other content are never overwritten: one directory holds one key.

Where the four server settings of the key come from (no API reports them), in ``server_source``:
- ``server.log``: the last load of THIS model (same weights file, no other installed tag using it) at THIS num_ctx, one
  parallel sequence, with every layer on the GPU;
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
from .gpu_probe import TOOLS_WORKLOAD_NAME, WORKLOAD_NAME, Ollama, Refused, loaded_config

LOAD_MARK = 'msg="starting llama-server"'
BLOB = re.compile(r"sha256-([0-9a-f]{64})")
FIELDS = ("flash_attn", "kv_cache_type", "num_parallel", "num_batch")
KV_TYPES = ("f16", "q8_0", "q4_0")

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


def tools_workload_bytes(system: str, tools: list[dict], prompt: str) -> bytes:
    """The "ferramentas" workload file, byte for byte: what a key hashes, so whoever asks with tools can compare."""
    return _bytes({**WORKLOAD, "name": TOOLS_WORKLOAD_NAME, "tools": tools,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                   "alone": "o modelo com as ferramentas; nenhuma ferramenta é executada e nada mais está na GPU"})


def _bytes(workload: dict) -> bytes:
    return json.dumps(workload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def loop_prompt() -> str:
    from .local_tool_loop import DEFAULT_FIXTURES

    return f"Construa no SketchUp a fixture {DEFAULT_FIXTURES[0].fixture_path}."


def tools_workload(engine_root: Path | None, engine_python: str | None) -> bytes:
    """What the local tool loop asks with tools: its system prompt, a build of its first fixture, the engine's tools."""
    from .local_tool_loop import SYSTEM, TOOLS, EngineCli

    if engine_root is None:
        raise Refused(f"the {TOOLS_WORKLOAD_NAME} workload needs --engine-root: its tools are the engine's")
    answer = EngineCli(engine_root, python=engine_python).tools(list(TOOLS))
    tools = answer.get("tools") or []
    if answer.get("status") != "OK" or len(tools) != len(TOOLS):
        raise Refused(f"the engine did not offer {list(TOOLS)}")
    return tools_workload_bytes(SYSTEM, tools, loop_prompt())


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
        if (blob in BLOB.findall(command) and seen.get("num_ctx") == num_ctx and seen.get("num_parallel") == 1
                and total and done == total):
            return {f: seen[f] for f in FIELDS if f in seen}
    return {}


def weights_of(ollama, model: str) -> str | None:
    found = re.search(r"^FROM .*?sha256-([0-9a-f]{64})", ollama.show(model).get("modelfile", ""), re.MULTILINE)
    return found.group(1) if found else None


def server_settings(seen: dict, declared: dict, shared: list[str]) -> tuple[dict, str]:
    given = {f: v for f, v in declared.items() if v is not None}
    if wrong := [f"{f}: declared {v}, server.log {seen[f]}" for f, v in given.items() if f in seen and seen[f] != v]:
        raise Refused("declared values differ from the load in server.log: " + "; ".join(wrong))
    if len(seen) == len(FIELDS):
        return seen, "server.log"
    if len(given) == len(FIELDS):
        return given, "declared"
    if shared:
        raise Refused(f"the weights are also used by {', '.join(shared)}: server.log cannot tell their loads apart, "
                      "declare all of --flash-attn, --kv-cache-type, --num-parallel and --num-batch")
    raise Refused("server.log has no complete load of this model at this num_ctx with every layer on the GPU: load it "
                  "once under the arbiter, or declare all of --flash-attn, --kv-cache-type, --num-parallel and "
                  "--num-batch")


def build(ollama, a) -> tuple[dict, bytes]:
    tags = ollama.tags()
    tag = next((m for m in tags if m.get("name") == a.model), None)
    if tag is None:
        raise Refused(f"{a.model} is not installed")
    blob = weights_of(ollama, a.model)
    if not blob:
        raise Refused(f"/api/show does not name the weights file of {a.model}")
    if not a.server_log.is_file():
        raise Refused(f"server.log not found at {a.server_log}: the probe needs it to check the load")
    if a.num_parallel not in (None, 1):
        raise Refused("only one parallel sequence: the probe compares the n_ctx of the load, which is then the total")
    shared = sorted(m["name"] for m in tags if m["name"] != a.model and weights_of(ollama, m["name"]) == blob)
    log = "" if shared else a.server_log.read_text(encoding="utf-8", errors="replace")
    declared = {"flash_attn": None if a.flash_attn is None else a.flash_attn == "on",
                "kv_cache_type": a.kv_cache_type, "num_parallel": a.num_parallel, "num_batch": a.num_batch}
    settings, source = server_settings(from_log(log, blob, a.num_ctx), declared, shared)
    raw = _bytes(WORKLOAD) if a.workload == WORKLOAD_NAME else tools_workload(a.engine_root, a.engine_python)
    gpu, driver = gpu_and_driver()
    version = ollama.version()
    key = ProbeKey(model=a.model, digest=tag["digest"], num_ctx=a.num_ctx, driver=driver, ollama_version=version,
                   workload_sha256=hashlib.sha256(raw).hexdigest(), **settings)
    doc = {"workloads": {a.workload: {"sha256": key.workload_sha256, "file": f"workload-{a.workload}.json"}},
           "gpu": gpu, "driver": driver, "ollama_version": version,
           "keys": [{"workload": a.workload, "key": dataclasses.asdict(key), "key_id": key.id(),
                     "server_source": source}]}
    return doc, raw


def write_new(out: Path, files: dict[str, bytes]) -> None:
    """All or nothing: a file already there with other content (another model's key, an approved set) is kept."""
    if other := [n for n, data in files.items() if (out / n).exists() and (out / n).read_bytes() != data]:
        raise Refused(f"{', '.join(other)} already exists in {out} with other content: use an empty directory")
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write the GPU-R17 probe key of a model workload. Records nothing.")
    ap.add_argument("--out", required=True, type=Path, help="directory for keys.json and the workload file")
    ap.add_argument("--model", required=True)
    ap.add_argument("--num-ctx", required=True, type=int)
    ap.add_argument("--workload", choices=(WORKLOAD_NAME, TOOLS_WORKLOAD_NAME), default=WORKLOAD_NAME)
    ap.add_argument("--engine-root", type=Path, help="engine checkout, for the ferramentas workload")
    ap.add_argument("--engine-python")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--server-log", type=Path,
                    default=Path(os.environ.get("LOCALAPPDATA", ".")) / "Ollama" / "server.log")
    ap.add_argument("--flash-attn", choices=("on", "off"))
    ap.add_argument("--kv-cache-type", choices=KV_TYPES)
    ap.add_argument("--num-parallel", type=int)
    ap.add_argument("--num-batch", type=int)
    a = ap.parse_args(argv)
    try:
        doc, raw = build(Ollama(a.ollama), a)
        write_new(a.out, {f"workload-{a.workload}.json": raw,
                          "keys.json": json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8")})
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
