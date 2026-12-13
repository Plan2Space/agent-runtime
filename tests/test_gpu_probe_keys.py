"""Writing a probe key from the machine itself: fake Ollama and fake server.log. Nothing here loads a model."""
from __future__ import annotations

import hashlib
import json
import types
from typing import ClassVar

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
    weights: ClassVar[dict] = {}           # other installed tags -> weights blob

    def __init__(self, url="http://127.0.0.1:11434"):
        self.calls = []

    def version(self):
        return "0.40.22"

    def tags(self):
        return [{"name": n, "digest": DIGEST} for n in (MODEL, *self.weights)]

    def show(self, model):
        return {"modelfile": f"# x\nFROM X:\\blobs\\sha256-{self.weights.get(model, BLOB)}\nPARAMETER stop x\n"}


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gk, "Ollama", Ollama)
    monkeypatch.setattr(gk, "gpu_and_driver", lambda: ("Fake GPU", "610.88"))

    def _run(log="", extra=(), model=MODEL, ctx="8192"):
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


@pytest.mark.parametrize("log", ["", load(blob=OTHER_BLOB), load(ctx=4096), load(layers="0/33"), load(layers="")])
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


def test_the_workload_bytes_are_pinned_because_they_are_part_of_the_key(run):
    _, _, out = run(load())
    assert hashlib.sha256((out / "workload-conversa.json").read_bytes()).hexdigest() == \
        "4aed4c5ef0b5cacc9780da02ccf438fb73045e0b7549cafb0055475deed87880"


@pytest.mark.parametrize("name", ["keys.json", "workload-conversa.json"])
def test_an_existing_file_with_other_content_is_never_overwritten(run, tmp_path, name):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / name).write_bytes(b'{"keys": ["eight approved keys"]}')
    code, said, out = run(load())
    assert code == 2 and name in said["detail"]
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {name: b'{"keys": ["eight approved keys"]}'}


def test_a_second_model_in_the_same_directory_is_refused(run):
    _, _, out = run(load())
    first = (out / "keys.json").read_bytes()
    Ollama.weights = {"other:8b": OTHER_BLOB}
    try:
        code, said, _ = run(load(blob=OTHER_BLOB), model="other:8b")
    finally:
        Ollama.weights = {}
    assert code == 2 and "keys.json" in said["detail"] and (out / "keys.json").read_bytes() == first


def test_weights_shared_with_another_tag_make_the_log_unusable(run, monkeypatch):
    monkeypatch.setattr(Ollama, "weights", {"llama3.1-tools:8b": BLOB})
    code, said, out = run(load())
    assert code == 2 and "llama3.1-tools:8b" in said["detail"] and not out.exists()
    code, _, out = run(load(), extra=DECLARED)
    assert code == 0 and keys_doc(out)["keys"][0]["server_source"] == "declared"


@pytest.mark.parametrize("log, extra", [(load(ctx=8192, seq=4), []),
                                        ("", [*DECLARED[:4], "--num-parallel", "4", *DECLARED[6:]])])
def test_more_than_one_parallel_sequence_is_refused(run, log, extra):
    code, _, out = run(log, extra=extra)                  # the probe compares n_ctx, which is then the total
    assert code == 2 and not out.exists()


def test_a_server_log_that_does_not_exist_is_refused(run, tmp_path):
    code, said, out = run(None, extra=DECLARED)
    assert code == 2 and "server.log not found" in said["detail"] and not out.exists()


def test_an_unknown_kv_cache_type_is_refused(run):
    with pytest.raises(SystemExit):
        run("", extra=[*DECLARED[:3], "fp16", *DECLARED[4:]])


def test_flash_attn_off_is_written_as_off(run):
    _, _, out = run("", extra=["--flash-attn", "off", *DECLARED[2:]])
    assert keys_doc(out)["keys"][0]["key"]["flash_attn"] is False


def test_a_partial_log_and_a_partial_declaration_are_not_merged(run):
    partial = load().replace("resolve_fused_ops: Flash Attention enabled\n", "")
    code, _, out = run(partial, extra=["--flash-attn", "on"])
    assert code == 2 and not out.exists()


def test_more_than_one_gpu_is_refused(monkeypatch):
    two = types.SimpleNamespace(stdout="Fake A, 610.88\nFake B, 610.88\n")
    monkeypatch.setattr(gk.subprocess, "run", lambda *a, **kw: two)
    with pytest.raises(gk.Refused, match="one GPU"):
        gk.gpu_and_driver()


def test_the_tools_workload_is_what_the_loop_sends_with_the_engines_tools(run, monkeypatch, tmp_path):
    from agent_runtime import local_tool_loop as loop

    tools = [{"type": "function", "function": {"name": n}} for n in loop.TOOLS]
    monkeypatch.setattr(loop.EngineCli, "tools", lambda self, names: {"status": "OK", "tools": tools})
    code, said, out = run(load(), extra=["--workload", "ferramentas", "--engine-root", str(tmp_path)])
    assert code == 0, said
    doc = keys_doc(out)
    workload = json.loads((out / doc["workloads"]["ferramentas"]["file"]).read_bytes())
    assert workload["tools"] == tools and workload["messages"][0] == {"role": "system", "content": loop.SYSTEM}
    assert workload["options"]["num_predict"] == 256 and doc["keys"][0]["workload"] == "ferramentas"


@pytest.mark.parametrize("answer", [None, {"status": "OK", "tools": []}])
def test_without_the_engines_tools_no_tools_key_is_written(run, monkeypatch, tmp_path, answer):
    from agent_runtime import local_tool_loop as loop

    monkeypatch.setattr(loop.EngineCli, "tools", lambda self, names: answer)
    extra = ["--workload", "ferramentas"] + (["--engine-root", str(tmp_path)] if answer else [])
    code, said, out = run(load(), extra=extra)
    assert code == 2 and not out.exists()
