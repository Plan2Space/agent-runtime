"""The driver of a GPU-R17 peak probe: fake Ollama, fake telemetry, fake clock. Nothing here touches a GPU."""
from __future__ import annotations

import dataclasses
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


def load_lines(ctx=8192, batch=1024, seq=1, flash="enabled", type_k="f16", layers="33/33"):
    offload = f"load_tensors: offloaded {layers} layers to GPU\n" if layers else ""
    return ('level=INFO source=llama_server.go msg="starting llama-server" cmd="x --flash-attn auto"\n'
            f"{offload}"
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

    def __init__(self, src, log, *, lines=None, peak=LOADED, error=None, size=5000, size_vram=5000):
        self.size, self.size_vram = size, size_vram
        self.src, self.log, self.peak, self.error = src, log, peak, error
        self.lines = load_lines() if lines is None else lines
        self.loaded, self.calls, self.release = False, [], threading.Event()

    def version(self):
        return "0.40.22"

    def tags(self):
        return [{"name": MODEL, "digest": DIGEST}]

    def ps(self):
        return [{"name": MODEL, "digest": DIGEST, "context_length": 8192, "size": self.size,
                 "size_vram": self.size_vram}] if self.loaded else []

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


def test_the_idle_slack_reaches_the_arbiter_and_is_kept_with_the_record(world):
    arb, src, _, log = world
    approve(arb)
    ollama = Ollama(src, log)
    out = run(world, ollama, idle_slack_mib=3000.0)
    assert out["verdict"] == "PROVEN", out
    assert [r["idle_slack_mib"] for r in arb.peak_records(key())] == [3000.0]


def test_an_idle_slack_above_the_maximum_is_refused_and_loads_nothing(world):
    arb, src, _, log = world
    approve(arb)
    ollama = Ollama(src, log)
    out = run(world, ollama, idle_slack_mib=4000.0)
    assert out["status"] == "REFUSED" and "3072" in out["detail"] and ollama.calls == []


def test_the_cli_takes_the_idle_slack(tmp_path, capsys, monkeypatch):
    seen = {}
    keys = tmp_path / "keys.json"
    (tmp_path / "w.json").write_bytes(BYTES)
    keys.write_text(json.dumps({"keys": [{"key_id": key().id(), "workload": "conversa", "key": dataclasses.asdict(key())}],
                                "workloads": {"conversa": {"file": "w.json"}}}), encoding="utf-8")
    monkeypatch.setattr("agent_runtime.local_gate.open_arbiter", lambda db: (object(), ""))
    monkeypatch.setattr("agent_runtime.gpu.nvml.NvmlSource", object)
    monkeypatch.setattr(gpu_probe, "run_probe", lambda *a, **kw: seen.update(kw) or {"status": "REFUSED"})
    gpu_probe.main(["--keys", str(keys), "--key-id", key().id(), "--ceiling-mib", "9000", "--gpu-arbiter-db", "x",
                    "--idle-slack-mib", "3000"])
    assert seen["idle_slack_mib"] == 3000.0


def test_the_driver_cannot_approve_a_probe():
    src = open(gpu_probe.__file__, encoding="utf-8").read()
    assert "approve_probe(" not in src and "peak_proven" not in src


def test_the_cli_refuses_an_endpoint_that_is_not_loopback(tmp_path, capsys):
    rc = gpu_probe.main(["--keys", str(tmp_path / "k.json"), "--key-id", "x", "--ceiling-mib", "9000",
                         "--gpu-arbiter-db", "x", "--ollama", "http://example.invalid:11434"])
    assert rc == 2 and "loopback" in json.loads(capsys.readouterr().out)["detail"]


# ----------------------------------------------------------------------------------- review of #130
@pytest.mark.parametrize("ollama_kw, word", [
    ({"size_vram": 0, "lines": load_lines(layers="0/33"), "peak": BASE + 3}, "size_vram 0"),
    ({"size_vram": 2500}, "size_vram 2500"),
    ({"size": 0, "size_vram": 0}, "size_vram 0"),
    ({"lines": load_lines(layers="11/33")}, "11 of 33"),
    ({"lines": load_lines(layers="")}, "not reported"),
])
def test_a_load_that_is_not_entirely_on_the_gpu_is_never_proven(world, ollama_kw, word):
    arb, src, _, log = world
    approve(arb)
    out = run(world, Ollama(src, log, **ollama_kw))
    assert out["verdict"] == "INVALID" and word in out["detail"], out
    assert [r["verdict"] for r in arb.peak_records(key())] == ["INVALID"]


def test_an_error_after_the_load_is_recorded_not_refused(world):
    arb, src, _, log = world
    approve(arb)
    ollama = Ollama(src, log)
    real, calls = ollama.ps, []

    def ps():
        calls.append(1)
        if ollama.loaded:
            raise ConnectionError("ollama went away")
        return real()
    ollama.ps = ps
    out = run(world, ollama)
    assert out["status"] == "RECORDED" and out["verdict"] == "FAILED" and "went away" in out["detail"], out
    assert [r["verdict"] for r in arb.peak_records(key())] == ["FAILED"] and not ollama.loaded


def test_a_cancel_that_came_too_early_is_followed_by_another_unload(world):
    arb, src, _, log = world
    approve(arb)
    ollama = Ollama(src, log, peak=BASE + 9500.0)
    real_join_order = []
    real_chat = ollama.chat

    def chat(payload):
        answer = real_chat(payload)
        src.used, ollama.loaded = BASE + 9500.0, True                  # the request loads after the cancel
        real_join_order.append("late load")
        return answer
    ollama.chat = chat
    run(world, ollama)
    assert real_join_order and not ollama.loaded and ollama.calls[-1][0] == "unload"


def test_a_cancelled_client_sends_no_chat():
    client = gpu_probe.Ollama("http://127.0.0.1:1")
    client.cancel()
    with pytest.raises(RuntimeError, match="cancelled"):
        client.chat({})


def test_a_stalled_sampler_is_stopped_by_the_watchdog(world):
    arb, src, clock, log = world
    approve(arb)
    ollama = Ollama(src, log)
    real, seen = ollama.ps, []

    def ps():
        if ollama.loaded and not seen:
            clock.ns += 10 * NS_PER_S
            time.sleep(1.2)                                              # the sampler is stuck here
            seen.append([n for n, _ in ollama.calls])
        return real()
    ollama.ps = ps
    out = run(world, ollama)
    assert "cancel" in seen[0] and out["verdict"] == "ABORTED_TELEMETRY", out


def test_the_arbiter_advice_stops_the_probe(world, monkeypatch):
    arb, src, _, log = world
    approve(arb)
    real = arb.advise
    monkeypatch.setattr(arb, "advise",
                        lambda lease: dataclasses.replace(real(lease), request_stop=True, detail="yield"))
    ollama = Ollama(src, log)
    out = run(world, ollama)
    assert out["verdict"] == "ABORTED_THERMAL" and "yield" in out["detail"] and not ollama.loaded, out


def test_the_post_baseline_waits_for_the_memory_to_come_back(world):
    arb, src, clock, log = world
    approve(arb)
    ollama = Ollama(src, log)
    pending = []

    def unload(model):
        ollama.calls.append(("unload", model))
        ollama.loaded = False
        if not pending:
            pending.append(8)
        return True
    ollama.unload = unload

    def sleep(seconds):
        clock.ns += int(seconds * NS_PER_S)
        time.sleep(0.002)
        if ollama.loaded:
            pending_load.append(1)
            if len(pending_load) >= 14:
                ollama.release.set()
        elif pending:
            pending[0] -= 1
            if pending[0] <= 0:
                src.used = BASE
    pending_load: list = []
    out = run(world, ollama, sleep=sleep)
    assert out["verdict"] == "PROVEN", out


@pytest.mark.parametrize("change", [{"tools": [{"type": "function"}]}, {"images": ["x"]}])
def test_the_conversa_workload_takes_no_tools_and_no_images(world, change):
    workload = {**WORKLOAD, **change}
    raw = json.dumps(workload, sort_keys=True).encode()
    k = key(workload_sha256=hashlib.sha256(raw).hexdigest())
    approve(world[0], k)
    ollama = Ollama(world[1], world[3])
    out = run(world, ollama, k, workload=workload, workload_bytes=raw)
    assert out["status"] == "REFUSED" and "no tools" in out["detail"] and ollama.calls == []


def test_a_model_loaded_while_the_lease_was_granted_stops_the_probe(world):
    approve(world[0])
    ollama = Ollama(world[1], world[3])
    answers = [[], [{"name": "other"}]]
    ollama.ps = lambda: answers.pop(0) if answers else []
    out = run(world, ollama)
    assert out["status"] == "REFUSED" and "while the lease" in out["detail"] and ollama.calls == []


def test_the_workload_think_flag_is_sent(world):
    workload = {**WORKLOAD, "think": False}
    raw = json.dumps(workload, sort_keys=True).encode()
    k = key(workload_sha256=hashlib.sha256(raw).hexdigest())
    approve(world[0], k)
    ollama = Ollama(world[1], world[3])
    run(world, ollama, k, workload=workload, workload_bytes=raw)
    assert ollama.calls[0][1]["think"] is False


@pytest.mark.parametrize("error", ["llama runner: failed to allocate buffer", "cudaMalloc failed",
                                   "unable to allocate CUDA0 buffer"])
def test_allocation_errors_are_out_of_memory(world, error):
    arb, src, _, log = world
    approve(arb)
    assert run(world, Ollama(src, log, error=error))["verdict"] == "OOM"


def test_an_unexpected_error_exits_3_never_1(tmp_path, capsys, monkeypatch):
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({"keys": [{"key_id": key().id(), "workload": "conversa", "key": dataclasses.asdict(key())}]}),
                    encoding="utf-8")                                  # no "workloads": a KeyError
    rc = gpu_probe.main(["--keys", str(keys), "--key-id", key().id(), "--ceiling-mib", "9000",
                         "--gpu-arbiter-db", "x"])
    assert rc == 3 and json.loads(capsys.readouterr().out)["status"] == "ERROR"


def test_the_unload_is_waited_for_even_when_the_memory_already_looks_free(world):
    arb, src, clock, log = world
    approve(arb)
    ollama = Ollama(src, log)
    pending: list = []

    def unload(model):
        ollama.calls.append(("unload", model))
        src.used = BASE                                        # the memory reading drops first
        if not pending:
            pending.append(6)
        return True
    ollama.unload = unload

    def sleep(seconds):
        clock.ns += int(seconds * NS_PER_S)
        time.sleep(0.002)
        if pending:
            pending[0] -= 1
            if pending[0] <= 0:
                ollama.loaded = False                          # /api/ps empties a few ticks later
        elif ollama.loaded:
            load.append(1)
            if len(load) >= 14:
                ollama.release.set()
    load: list = []
    out = run(world, ollama, sleep=sleep)
    assert out["verdict"] == "PROVEN", out


TOOLS_WORKLOAD = {**WORKLOAD, "name": "ferramentas", "tools": [{"type": "function", "function": {"name": "build_room"}}]}
TOOLS_BYTES = json.dumps(TOOLS_WORKLOAD, sort_keys=True).encode()


def test_the_tools_workload_sends_its_tools_and_is_proven_under_its_own_key(world):
    ollama = Ollama(world[1], world[3])
    k = key(workload_sha256=hashlib.sha256(TOOLS_BYTES).hexdigest())
    approve(world[0], k)
    out = run(world, ollama, k, workload=TOOLS_WORKLOAD, workload_bytes=TOOLS_BYTES)
    assert out["verdict"] == "PROVEN", out
    assert next(p for n, p in ollama.calls if n == "chat")["tools"] == TOOLS_WORKLOAD["tools"]


def test_a_tools_workload_without_tools_is_refused(world):
    ollama = Ollama(world[1], world[3])
    empty = {**TOOLS_WORKLOAD, "tools": []}
    raw = json.dumps(empty, sort_keys=True).encode()
    out = run(world, ollama, key(workload_sha256=hashlib.sha256(raw).hexdigest()), workload=empty, workload_bytes=raw)
    assert out["status"] == "REFUSED" and ollama.calls == []
