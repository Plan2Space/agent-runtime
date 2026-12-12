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
    """/api/ps reflects what is loaded and where (size_vram); a chat loads the model on CPU unless told otherwise.
    ``digests`` and ``blobs`` say which names share a manifest digest or a weights file."""

    def __init__(self, *, loaded=None, reply=None, vram_on_load=0, context_length=NUM_CTX, evicts=(), show=None,
                 endpoint="127.0.0.1:11434", digests=None, blobs=None, ps_drop=(), chat_error=None, demotes=None):
        self.digests, self.blobs, self.ps_drop = dict(digests or {}), dict(blobs or {}), ps_drop
        self.chat_error, self.demotes = chat_error, dict(demotes or {})    # name -> size_vram after the chat
        self.loaded = dict(loaded or {})            # name -> size_vram
        self.reply = reply if reply is not None else {"role": "assistant", "content": "Tudo bem!"}
        self.vram_on_load, self.context_length, self.evicts = vram_on_load, context_length, evicts
        self.show_doc = show if show is not None else {"details": {"family": "llama"}}
        self.endpoint = endpoint
        self.calls: list[tuple[str, object]] = []

    def digest(self, name):
        return self.digests.get(name, DIGEST if name == MODEL else f"{name:0<64}"[:64])

    def show(self, model):
        self.calls.append(("show", model))
        blob = self.blobs.get(model, f"C:/blobs/sha256-{self.digest(model)}")
        return {**self.show_doc, "modelfile": f"# generated\nFROM {blob}\nPARAMETER x 1\n"}

    def tags(self):
        self.calls.append(("tags", None))
        names = {MODEL, *self.loaded, *self.digests}
        return {"models": [{"name": n, "model": n, "digest": self.digest(n)} for n in sorted(names)]}

    def chat(self, payload):
        self.calls.append(("chat", payload))
        if self.chat_error:
            raise self.chat_error
        for name in self.evicts:
            self.loaded.pop(name, None)
        self.loaded.update(self.demotes)
        self.loaded[payload["model"]] = self.vram_on_load
        return {"message": self.reply}

    def ps(self):
        self.calls.append(("ps", None))
        return {"models": [{k: x for k, x in {"name": n, "model": n, "digest": self.digest(n),
                                              "context_length": self.context_length, "size_vram": v,
                                              "size": 5_000_000_000}.items() if k not in self.ps_drop}
                           for n, v in sorted(self.loaded.items())]}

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


def test_another_models_eviction_is_reported_with_the_answer_not_instead_of_it(tmp_path):                # (c)
    ollama = ChatOllama(loaded={"qwen3:14b": 9_000_000_000}, evicts=("qwen3:14b",))
    rec = chat(tmp_path, ollama).reply("c1", HELLO)
    assert rec["status"] == "COMPLETED" and rec["reply"]["content"] == "Tudo bem!"
    assert rec["warnings"] == [{"code": "OTHER_MODEL_LEFT", "models": ["qwen3:14b"], "was_on_gpu": ["qwen3:14b"]}]
    assert rec["others_before"] == {"qwen3:14b": 9_000_000_000} and rec["others_after"] == {}


@pytest.mark.parametrize("key", ["size_vram", "digest"])
def test_a_ps_entry_without_a_field_is_typed_never_read_as_zero(tmp_path, key):                            # (b)(c)
    ollama = ChatOllama(loaded={MODEL: 0}, ps_drop=(key,))
    rec = chat(tmp_path, ollama).reply("c1", HELLO)
    assert rec["error"]["code"] == "PS_INCOMPLETE" and not sent(ollama)


@pytest.mark.parametrize("alias, kw", [
    ("llama3.1:latest", {"digests": {"llama3.1:latest": DIGEST},                  # same manifest, other name;
                         "blobs": {"llama3.1:latest": "C:/blobs/sha256-other"}}),        # caught by digest alone
    ("meu:latest", {"blobs": {"meu:latest": f"C:/blobs/sha256-{DIGEST}"}}),        # a derived tag, same weights
])
def test_the_same_model_on_the_gpu_under_another_name_is_refused(tmp_path, alias, kw):                     # (c)
    ollama = ChatOllama(loaded={alias: 6_000_000_000}, **kw)
    rec = chat(tmp_path, ollama).reply("c1", HELLO)
    assert rec["error"]["code"] == "CHAT_MODEL_ON_GPU" and alias in rec["error"]["message"] and not sent(ollama)
    assert ollama.loaded == {alias: 6_000_000_000}


def test_a_model_that_is_not_installed_is_typed(tmp_path):
    class Empty(ChatOllama):
        def tags(self):
            return {"models": []}
    rec = chat(tmp_path, Empty()).reply("c1", HELLO)
    assert rec["error"]["code"] == "MODEL_NOT_INSTALLED"


def test_a_history_larger_than_the_context_is_refused_never_truncated(tmp_path):
    ollama = ChatOllama()
    chat(tmp_path, ollama).reply("c1", HELLO)
    assert sent(ollama)[0]["truncate"] is False
    too_big = LocalOnlyError("OLLAMA_UNAVAILABLE", "POST /api/chat answered HTTP 400: request (812 tokens) "
                                                   "exceeds the available context size (256 tokens)")
    rec = chat(tmp_path, ChatOllama(chat_error=too_big)).reply("c2", HELLO)
    assert rec["error"]["code"] == "CONTEXT_OVERFLOW" and "812 tokens" in rec["error"]["message"]


def test_ipv6_loopback_is_accepted(tmp_path):
    from agent_runtime.local_tool_loop import OllamaHttp
    real = OllamaHttp("http://[::1]:11434")
    assert real.endpoint == "[::1]:11434"
    assert chat(tmp_path, ChatOllama(endpoint=real.endpoint)).reply("c1", HELLO)["status"] == "COMPLETED"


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


def test_the_http_client_keeps_the_server_reason_of_a_refusal(monkeypatch):
    import http.server
    import threading

    from agent_runtime.local_tool_loop import OllamaHttp

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"error":"request (812 tokens) exceeds the available context size (256 tokens)"}'
            self.send_response(400)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(LocalOnlyError) as e:
            OllamaHttp(f"http://127.0.0.1:{srv.server_port}").chat({"model": "m"})
    finally:
        srv.shutdown()
        srv.server_close()
    assert "exceeds the available context size" in e.value.message


def test_a_model_that_left_from_the_cpu_is_not_said_to_have_been_on_the_gpu(tmp_path):                  # (c)
    ollama = ChatOllama(loaded={"qwen3:14b": 0}, evicts=("qwen3:14b",))
    rec = chat(tmp_path, ollama).reply("c1", HELLO)
    assert rec["warnings"] == [{"code": "OTHER_MODEL_LEFT", "models": ["qwen3:14b"], "was_on_gpu": []}]


@pytest.mark.parametrize("after", [0, 8_999_999_999])
def test_another_model_pushed_off_the_gpu_is_reported_though_it_stayed_loaded(tmp_path, after):          # (c)
    ollama = ChatOllama(loaded={"qwen3:14b": 9_000_000_000}, demotes={"qwen3:14b": after})
    rec = chat(tmp_path, ollama).reply("c1", HELLO)
    assert rec["status"] == "COMPLETED"
    assert rec["warnings"] == [{"code": "OTHER_MODEL_OFF_GPU", "models": ["qwen3:14b"]}]


def test_another_model_that_gained_vram_is_not_a_warning(tmp_path):                                      # (c)
    ollama = ChatOllama(loaded={"qwen3:14b": 5_000}, demotes={"qwen3:14b": 6_000})
    assert chat(tmp_path, ollama).reply("c1", HELLO)["warnings"] == []
