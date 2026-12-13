"""Writing a probe key from the machine itself: fake Ollama and fake server.log. Nothing here loads a model."""
from __future__ import annotations

import hashlib
import json

import pytest

from agent_runtime import gpu_probe_keys as gk
from agent_runtime.gpu.peak import ProbeKey

MODEL = "llama3.1:8b"
DIGEST = "46e0c10c" + "0" * 56
BLOB, OTHER_BLOB = "667b0c19" + "a" * 56, "970aa74c" + "b" * 56
DECLARED = ["--flash-attn", "on", "--kv-cache-type", "f16", "--num-parallel", "1", "--num-batch", "1024"]


def load(blob=BLOB, ctx=8192, batch=1024, flash="enabled", type_k="f16", layers="33/33", seq=1):
    return (f'level=INFO msg="starting llama-server" cmd="llama-server.exe --model X:\\\\blobs\\\\sha256-{blob} -c {ctx}"\n'
            + (f"load_tensors: offloaded {layers} layers to GPU\n" if layers else "")
            + f"llama_context: n_seq_max             = {seq}\n"
            f"llama_context: n_ctx                 = {ctx}\n"
            f"llama_context: n_batch               = {batch}\n"
            f"llama_kv_cache: size = 1 MiB, K ({type_k}): 1 MiB, V ({type_k}): 1 MiB\n"
            f"resolve_fused_ops: Flash Attention {flash}\n")


class Ollama:
    def __init__(self, url="http://127.0.0.1:11434"):
        self.calls = []

    def version(self):
        return "0.40.22"

    def tags(self):
        return [{"name": MODEL, "digest": DIGEST}]

    def show(self, model):
        return {"modelfile": f"# x\nFROM X:\\blobs\\sha256-{BLOB}\nPARAMETER stop x\n"}


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gk, "Ollama", Ollama)
    monkeypatch.setattr(gk, "gpu_and_driver", lambda: ("Fake GPU", "610.88"))

    def _run(log=None, extra=(), model=MODEL, ctx="8192"):
        path = tmp_path / "server.log"
        if log is not None:
            path.write_text(log, encoding="utf-8")
        out = tmp_path / "out"
        code = gk.main(["--out", str(out), "--model", model, "--num-ctx", ctx, "--server-log", str(path), *extra])
        return code, json.loads(capsys.readouterr().out), out

    return _run


def keys_doc(out):
    return json.loads((out / "keys.json").read_text(encoding="utf-8"))


def test_the_server_fields_come_from_the_last_gpu_load_of_this_model_and_context(run):
    log = (load(batch=2048) + load(batch=1024) + load(blob=OTHER_BLOB, batch=4096)
           + load(ctx=256, batch=256) + load(batch=512, layers="0/33") + load(batch=300, layers="20/33"))
    code, said, out = run(log)
    assert code == 0 and said["status"] == "WRITTEN"
    entry = keys_doc(out)["keys"][0]
    assert entry["server_source"] == "server.log"
    assert entry["key"] == {"model": MODEL, "digest": DIGEST, "num_ctx": 8192, "driver": "610.88",
                            "ollama_version": "0.40.22", "flash_attn": True, "kv_cache_type": "f16",
                            "num_parallel": 1, "num_batch": 1024, "workload_sha256": entry["key"]["workload_sha256"]}


def test_the_written_files_are_what_the_probe_driver_reads(run):
    _, said, out = run(load())
    doc = keys_doc(out)
    entry = doc["keys"][0]
    raw = (out / doc["workloads"][entry["workload"]]["file"]).read_bytes()
    workload = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == entry["key"]["workload_sha256"]
    assert (workload["name"], workload["api"], workload["tools"], workload["images"]) == ("conversa", "/api/chat", [], [])
    assert ProbeKey(**entry["key"]).id() == entry["key_id"] == said["keys"][0]["key_id"]
    assert doc["gpu"] == "Fake GPU" and doc["driver"] == "610.88"


def test_running_twice_writes_the_same_bytes(run):
    _, _, out = run(load())
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    run(load())
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first


@pytest.mark.parametrize("log", [None, "", load(blob=OTHER_BLOB), load(ctx=4096), load(layers="0/33"), load(layers="")])
def test_with_no_load_to_read_and_nothing_declared_it_refuses_and_writes_nothing(run, log):
    code, said, out = run(log)
    assert code == 2 and said["status"] == "REFUSED" and "--num-batch" in said["detail"] and not out.exists()


def test_declared_values_are_used_when_there_is_no_load_and_are_marked_as_declared(run):
    code, _, out = run("", extra=DECLARED)
    entry = keys_doc(out)["keys"][0]
    assert code == 0 and entry["server_source"] == "declared" and entry["key"]["num_batch"] == 1024
    assert entry["key"]["flash_attn"] is True


def test_part_of_the_declared_values_is_refused(run):
    code, said, out = run("", extra=DECLARED[:-2])
    assert code == 2 and "--num-batch" in said["detail"] and not out.exists()


def test_a_declared_value_the_log_contradicts_is_refused(run):
    code, said, out = run(load(batch=512), extra=DECLARED)
    assert code == 2 and "num_batch" in said["detail"] and not out.exists()


def test_a_load_that_does_not_report_a_field_is_not_completed_by_guess(run):
    code, said, out = run(load().replace("resolve_fused_ops: Flash Attention enabled\n", ""))
    assert code == 2 and "--num-batch" in said["detail"] and not out.exists()


def test_a_model_that_is_not_installed_is_refused(run):
    code, said, out = run(load(), model="nope:1b")
    assert code == 2 and "not installed" in said["detail"] and not out.exists()


def test_it_never_opens_the_arbiter(run, monkeypatch):
    from agent_runtime import local_gate
    monkeypatch.setattr(local_gate, "open_arbiter", lambda *a: pytest.fail("the key command must not record anything"))
    assert run(load())[0] == 0
