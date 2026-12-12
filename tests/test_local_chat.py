"""Chat-only mode of the local loop: no engine tools, no GPU lease, the model on the CPU (options.num_gpu = 0).

Guards (coordinator brief, 2026-12-12): (a) no tool schema is ever sent and any tool_call is refused; (b) /api/ps must
show size_vram 0 for the model after the chat, else a typed abort (no fall back to the GPU); (c) never unload, replace
or evict a model another owner has on the GPU; (d) LOCAL_ONLY: loopback only, no cloud model."""
from __future__ import annotations

import json

import pytest

from agent_runtime.local_chat import SCHEMA, LocalChat
from agent_runtime.local_tool_loop import LocalOnlyError

MODEL = "llama3.1:8b"
DIGEST = "46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e"
NUM_CTX = 8192
HELLO = [{"role": "user", "content": "Oi, tudo bem?"}]


class ChatOllama:
    """/api/ps reflects what is loaded and where (size_vram); a chat loads the model on CPU unless told otherwise."""

    def __init__(self, *, loaded=None, reply=None, vram_on_load=0, context_length=NUM_CTX, evicts=(), show=None,
                 endpoint="127.0.0.1:11434"):
        self.loaded = dict(loaded or {})            # name -> size_vram
        self.reply = reply if reply is not None else {"role": "assistant", "content": "Tudo bem!"}
        self.vram_on_load, self.context_length, self.evicts = vram_on_load, context_length, evicts
        self.show_doc = show if show is not None else {"details": {"family": "llama"}}
        self.endpoint = endpoint
        self.calls: list[tuple[str, object]] = []

    def show(self, model):
        self.calls.append(("show", model))
        return self.show_doc

    def chat(self, payload):
        self.calls.append(("chat", payload))
        for name in self.evicts:
            self.loaded.pop(name, None)
        self.loaded[payload["model"]] = self.vram_on_load
        return {"message": self.reply}

    def ps(self):
        self.calls.append(("ps", None))
        return {"models": [{"name": n, "model": n, "digest": DIGEST, "context_length": self.context_length,
                            "size_vram": v, "size": 5_000_000_000} for n, v in sorted(self.loaded.items())]}

    def unload(self, model):
        self.calls.append(("unload", model))
        self.loaded.pop(model, None)


def chat(tmp_path, ollama, **kw):
    return LocalChat(ollama=ollama, model=kw.pop("model", MODEL), num_ctx=kw.pop("num_ctx", NUM_CTX),
                     record_dir=tmp_path / "rec", **kw)


def sent(ollama):
    return [p for n, p in ollama.calls if n == "chat"]


def test_a_chat_answers_on_the_cpu_and_is_recorded(tmp_path):
    ollama = ChatOllama()
    rec = chat(tmp_path, ollama).reply("c1", HELLO)
    assert rec["status"] == "COMPLETED" and rec["reply"] == {"role": "assistant", "content": "Tudo bem!"}
    assert rec["schema"] == SCHEMA and rec["mode"] == "chat_cpu" and rec["gpu_lease"] is None
    assert rec["model"] == {"name": MODEL, "digest": DIGEST, "num_ctx": NUM_CTX, "context_length": NUM_CTX,
                            "size_vram": 0}
    payload = sent(ollama)[0]
    assert payload["options"] == {"num_ctx": NUM_CTX, "num_gpu": 0} and payload["stream"] is False
    on_disk = json.loads((tmp_path / "rec" / "c1" / "chat-outcome.json").read_text(encoding="utf-8"))
    assert on_disk == rec


def test_no_tool_schema_is_ever_sent(tmp_path):                                                            # (a)
    ollama = ChatOllama()
    chat(tmp_path, ollama).reply("c1", HELLO)
    assert "tools" not in sent(ollama)[0]


def test_a_tool_call_from_the_model_is_refused(tmp_path):                                                  # (a)
    reply = {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "build_room", "arguments": {"fixture_path": "x"}}}]}
    rec = chat(tmp_path, ChatOllama(reply=reply)).reply("c1", HELLO)
    assert rec["status"] == "FAILED" and rec["error"]["code"] == "CHAT_TOOL_CALL_REFUSED" and rec["reply"] is None


@pytest.mark.parametrize("bad", [
    [{"role": "tool", "content": "x"}], [{"role": "user", "content": "x", "tool_calls": []}],
    [{"role": "user", "content": 3}], [], "texto"])
def test_messages_that_carry_tools_or_are_malformed_never_reach_the_model(tmp_path, bad):                  # (a)
    ollama = ChatOllama()
    rec = chat(tmp_path, ollama).reply("c1", bad)
    assert rec["error"]["code"] == "INVALID_MESSAGES" and not sent(ollama)


def test_a_model_left_on_the_gpu_after_the_chat_aborts_without_unloading_it(tmp_path):                     # (b)
    ollama = ChatOllama(vram_on_load=4_000_000_000)
    rec = chat(tmp_path, ollama).reply("c1", HELLO)
    assert rec["status"] == "FAILED" and rec["error"]["code"] == "CHAT_NOT_ON_CPU" and rec["reply"] is None
    assert rec["model"]["size_vram"] == 4_000_000_000
    assert not [n for n, _ in ollama.calls if n == "unload"]                 # never pulled from the GPU blindly
    assert len(sent(ollama)) == 1                                            # and no retry on the GPU


def test_the_same_model_already_on_the_gpu_is_refused_before_any_chat(tmp_path):                         # (c)
    ollama = ChatOllama(loaded={MODEL: 6_000_000_000})
    rec = chat(tmp_path, ollama).reply("c1", HELLO)
    assert rec["error"]["code"] == "CHAT_MODEL_ON_GPU"
    assert not sent(ollama) and not [n for n, _ in ollama.calls if n == "unload"]
    assert ollama.loaded == {MODEL: 6_000_000_000}                           # the other owner's model is untouched


def test_the_same_model_already_on_the_cpu_is_reused(tmp_path):
    ollama = ChatOllama(loaded={MODEL: 0})
    assert chat(tmp_path, ollama).reply("c1", HELLO)["status"] == "COMPLETED"


def test_another_models_eviction_is_reported_not_hidden(tmp_path):                                        # (c)
    ollama = ChatOllama(loaded={"qwen3:14b": 9_000_000_000}, evicts=("qwen3:14b",))
    rec = chat(tmp_path, ollama).reply("c1", HELLO)
    assert rec["error"]["code"] == "OTHER_MODEL_EVICTED" and "qwen3:14b" in rec["error"]["message"]
    assert rec["others_before"] == {"qwen3:14b": 9_000_000_000} and rec["others_after"] == {}


def test_other_models_on_the_gpu_are_left_alone(tmp_path):                                               # (c)
    ollama = ChatOllama(loaded={"qwen3:14b": 9_000_000_000})
    rec = chat(tmp_path, ollama).reply("c1", HELLO)
    assert rec["status"] == "COMPLETED" and ollama.loaded["qwen3:14b"] == 9_000_000_000
    assert not [n for n, _ in ollama.calls if n == "unload"]


def test_a_context_other_than_asked_is_typed(tmp_path):
    rec = chat(tmp_path, ChatOllama(context_length=4096)).reply("c1", HELLO)
    assert rec["error"]["code"] == "CONTEXT_MISMATCH"


@pytest.mark.parametrize("show", [{"remote_host": "https://ollama.com"}, {"remote_model": "x"}])
def test_a_model_served_remotely_is_refused(tmp_path, show):                                               # (d)
    ollama = ChatOllama(show=show)
    rec = chat(tmp_path, ollama).reply("c1", HELLO)
    assert rec["error"]["code"] == "CLOUD_MODEL_REFUSED" and not sent(ollama)


@pytest.mark.parametrize("name", ["gpt-oss:120b-cloud", "qwen3:cloud", "llama3.1"])
def test_cloud_or_untagged_model_names_are_refused_up_front(tmp_path, name):                              # (d)
    with pytest.raises((LocalOnlyError, ValueError)):
        chat(tmp_path, ChatOllama(), model=name)


@pytest.mark.parametrize("endpoint", ["10.0.0.5:11434", "ollama.com:443", "localhost:11434"])
def test_a_non_loopback_ollama_is_refused_up_front(tmp_path, endpoint):                                     # (d)
    with pytest.raises(LocalOnlyError) as e:
        chat(tmp_path, ChatOllama(endpoint=endpoint))
    assert e.value.code == "NON_LOOPBACK_ENDPOINT"


def test_the_chat_mode_never_asks_the_gpu_arbiter(tmp_path):
    import inspect

    from agent_runtime import local_chat
    src = inspect.getsource(local_chat)
    assert "gpu_slot" not in src and "GpuArbiter" not in src and "EngineCli" not in src


def test_an_unreachable_ollama_is_typed(tmp_path):
    class Down(ChatOllama):
        def show(self, model):
            raise LocalOnlyError("OLLAMA_UNAVAILABLE", "GET /api/show: ConnectionRefusedError")
    rec = chat(tmp_path, Down()).reply("c1", HELLO)
    assert rec["error"]["code"] == "OLLAMA_UNAVAILABLE"
