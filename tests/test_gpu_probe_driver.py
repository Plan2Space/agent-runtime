"""The driver of a GPU-R17 peak probe: fake Ollama, fake telemetry, fake clock. Nothing here touches a GPU."""
from __future__ import annotations

import hashlib
import json
import threading
import time

import pytest

from agent_runtime import gpu_probe
from agent_runtime.gpu import GpuArbiter
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.peak import ProbeKey
from agent_runtime.gpu.telemetry import NS_PER_S

MODEL = "llama3.1:8b"
DIGEST = "46e0c10c" + "0" * 56
WORKLOAD = {"name": "conversa", "api": "/api/chat", "tools": [], "images": [],
            "messages": [{"role": "user", "content": "oi"}], "options": {"temperature": 0, "num_predict": 16}}
BYTES = json.dumps(WORKLOAD, sort_keys=True).encode()
BASE, LOADED = 2300.0, 8000.0


def load_lines(ctx=8192, batch=1024, seq=1, flash="enabled", type_k="f16"):
    return ('level=INFO source=llama_server.go msg="starting llama-server" cmd="x --flash-attn auto"\n'
            f"llama_context: n_seq_max             = {seq}\n"
            f"llama_context: n_ctx                 = {ctx}\n"
            f"llama_context: n_batch               = {batch}\n"
            "llama_context: flash_attn            = auto\n"
            f"llama_kv_cache: size = 1024.00 MiB (  8192 cells), K ({type_k}):  512.00 MiB, V ({type_k}):  512.00 MiB\n"
            f"resolve_fused_ops: Flash Attention {flash}\n")


def key(**kw) -> ProbeKey:
    args = {"model": MODEL, "digest": DIGEST, "num_ctx": 8192, "workload_sha256": hashlib.sha256(BYTES).hexdigest(),
            "driver": "610.88", "ollama_version": "0.40.22", "flash_attn": True, "kv_cache_type": "f16",
            "num_parallel": 1, "num_batch": 1024}
    args.update(kw)
    return ProbeKey(**args)


class Clock:
    ns = 10 * NS_PER_S

    def __call__(self):
        return self.ns


class Source:
    used = BASE

    def read(self, now_ns):
        s = make_sample(now_ns, 45.0, uuid=FAKE_UUID, used_mib=self.used)
        return s.__class__(**{**s.__dict__, "util_gpu_pct": 3.0})


class Ollama:
    """Loads into the fake GPU on chat and writes the load lines; unload gives the memory back."""

    def __init__(self, src, log, *, lines=None, peak=LOADED, error=None):
        self.src, self.log, self.peak, self.error = src, log, peak, error
        self.lines = load_lines() if lines is None else lines
        self.loaded, self.calls, self.release = False, [], threading.Event()

    def version(self):
        return "0.40.22"

    def tags(self):
        return [{"name": MODEL, "digest": DIGEST}]

    def ps(self):
        return [{"name": MODEL, "digest": DIGEST, "context_length": 8192}] if self.loaded else []

    def chat(self, payload):
        self.calls.append(("chat", payload))
        with self.log.open("a", encoding="utf-8") as f:
            f.write(self.lines)
        self.src.used, self.loaded = self.peak, True
        self.release.wait(5)
        if self.error:
            raise RuntimeError(self.error)
        return {"done": True}

    def cancel(self):
        self.calls.append(("cancel", None))
        self.release.set()
        return True

    def unload(self, model):
        self.calls.append(("unload", model))
        self.src.used, self.loaded = BASE, False
        return True


@pytest.fixture
def world(tmp_path):
    clock, src = Clock(), Source()
    arb = GpuArbiter(tmp_path / "g.sqlite", src, clock_ns=clock, wall_ns=clock, lease_s=30.0,
                     monitor_required=False, hold_settle_s=0.0, boot=lambda: None)
    log = tmp_path / "server.log"
    log.write_text("old line\n" + load_lines(flash="disabled"), encoding="utf-8")     # an older load is not this one
    return arb, src, clock, log


def approve(arb, k=None, **kw):
    arb.approve_probe(k or key(), approval_ref="APROVADO HIGH " + "a" * 40, approved_by="test", **kw)


def run(world, ollama, k=None, **kw):
    arb, src, clock, log = world
    ticks = [0]

    def sleep(seconds):
        clock.ns += int(seconds * NS_PER_S)
        time.sleep(0.002)
        if ollama.loaded:
            ticks[0] += 1
            if ticks[0] >= 14:
                ollama.release.set()
    args = {"workload": WORKLOAD, "workload_bytes": BYTES, "ceiling_mib": 9000.0, "server_log": log,
            "driver_version": lambda: "610.88", "clock_ns": clock, "sleep": sleep}
    args.update(kw)
    return gpu_probe.run_probe(arb, src, ollama, k or key(), **args)


def test_an_approved_probe_is_recorded_proven_with_the_measured_delta(world):
    arb, src, _, log = world
    approve(arb)
    ollama = Ollama(src, log)
    out = run(world, ollama)
    assert out["status"] == "RECORDED" and out["verdict"] == "PROVEN", out
    assert out["peak_delta_mib"] == LOADED - BASE and out["key_id"] == key().id()
    assert [r["verdict"] for r in arb.peak_records(key())] == ["PROVEN"]
    payload = ollama.calls[0][1]
    assert payload["options"] == {"temperature": 0, "num_predict": 16, "num_ctx": 8192} and payload["stream"] is False
    assert not ollama.loaded                                         # unloaded before the lease went back


def test_without_an_approval_nothing_is_loaded(world):
    ollama = Ollama(world[1], world[3])
    out = run(world, ollama)
    assert out["status"] == "REFUSED" and "approval" in out["detail"] and ollama.calls == []


@pytest.mark.parametrize("change, word", [
    ({"k": key(digest="f" * 64)}, "digest"),
    ({"k": key(ollama_version="0.1.0")}, "Ollama"),
    ({"k": key(driver="1.0")}, "driver"),
    ({"k": key(workload_sha256="c" * 64)}, "workload"),
    ({"workload": {**WORKLOAD, "name": "build", "tools": ["build_room"]}}, "conversa"),
    ({"server_log": "missing.log"}, "server.log"),
])
def test_a_probe_that_cannot_match_its_key_is_refused_before_the_lease(world, change, word):
    arb, src, _, log = world
    approve(arb, change.get("k"), max_attempts=1)
    ollama = Ollama(src, log)
    out = run(world, ollama, **change)
    assert out["status"] == "REFUSED" and word in out["detail"] and ollama.calls == []
    assert arb.status()["leases"] == [] if "leases" in arb.status() else True
    assert arb.peak_records(change.get("k") or key()) == []


def test_a_model_already_loaded_refuses_the_probe(world):
    approve(world[0])
    ollama = Ollama(world[1], world[3])
    ollama.loaded = True
    out = run(world, ollama)
    assert out["status"] == "REFUSED" and "loaded" in out["detail"] and ollama.calls == []


@pytest.mark.parametrize("lines, word", [
    (load_lines(flash="disabled"), "flash_attn"),
    (load_lines(batch=512), "num_batch"),
    (load_lines(seq=4), "num_parallel"),
    (load_lines(ctx=4096), "num_ctx"),
    (load_lines(type_k="q8_0"), "kv_cache_type"),
    (load_lines() + load_lines(), "2 loads"),
    ("nothing useful\n", "0 loads"),
])
def test_a_load_that_differs_from_the_key_is_recorded_invalid(world, lines, word):
    arb, src, _, log = world
    approve(arb)
    out = run(world, Ollama(src, log, lines=lines))
    assert out["verdict"] == "INVALID" and word in out["detail"], out
    assert [r["verdict"] for r in arb.peak_records(key())] == ["INVALID"]


def test_a_load_over_the_ceiling_is_cancelled_and_unloaded(world):
    arb, src, _, log = world
    approve(arb)
    ollama = Ollama(src, log, peak=BASE + 9500.0)
    out = run(world, ollama)
    assert out["verdict"] == "ABORTED_OVER_CEILING", out
    assert [n for n, _ in ollama.calls][1:3] == ["cancel", "unload"] and not ollama.loaded


@pytest.mark.parametrize("error, verdict", [("CUDA error: out of memory", "OOM"), ("boom", "FAILED")])
def test_a_workload_that_fails_is_never_proven(world, error, verdict):
    arb, src, _, log = world
    approve(arb)
    ollama = Ollama(src, log, error=error)
    assert run(world, ollama)["verdict"] == verdict and not ollama.loaded


def test_an_interrupted_probe_still_unloads(world):
    arb, src, clock, log = world
    approve(arb)
    ollama = Ollama(src, log)

    def sleep(seconds):
        clock.ns += int(seconds * NS_PER_S)
        if ollama.loaded:
            raise KeyboardInterrupt
        time.sleep(0.002)
    with pytest.raises(KeyboardInterrupt):
        run(world, ollama, sleep=sleep)
    assert [n for n, _ in ollama.calls][-2:] == ["cancel", "unload"] and not ollama.loaded


def test_the_driver_cannot_approve_a_probe():
    src = open(gpu_probe.__file__, encoding="utf-8").read()
    assert "approve_probe(" not in src and "peak_proven" not in src


def test_the_cli_refuses_an_endpoint_that_is_not_loopback(tmp_path, capsys):
    rc = gpu_probe.main(["--keys", str(tmp_path / "k.json"), "--key-id", "x", "--ceiling-mib", "9000",
                         "--gpu-arbiter-db", "x", "--ollama", "http://example.invalid:11434"])
    assert rc == 2 and "loopback" in json.loads(capsys.readouterr().out)["detail"]
