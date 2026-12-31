"""Local tool loop: a local model (Ollama on loopback) chooses one of the engine's tools and the runtime runs the
engine's CLI under GPU leases. No GPU, no Ollama and no SketchUp here: fakes for Ollama and the engine, a real
arbiter on a fake GPU."""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from agent_runtime import local_tool_loop as ltl
from agent_runtime.agents.tools import Bounded
from agent_runtime.gpu.arbiter import GpuArbiter
from agent_runtime.gpu.fake import make_sample
from agent_runtime.local_tool_loop import (EngineCli, FixturePlan, LeasePlan, LocalOnlyError, LocalToolLoop,
                                           OllamaHttp, check_endpoint, check_model_name)

MODEL = "llama3.1:8b"
DIGEST = "46e0c10c039e" + "0" * 52
NUM_CTX = 8192
FIXTURE = "tests/fixtures/furnishing/plan_alt_5x3.e3a.furnishing.json"
SPEC = "tests/fixtures/render/plan_alt_5x3.sample.render.json"
CAMS = ("amostra_perspectiva", "amostra_lateral")


# ------------------------------------------------------------------------------------------------------- fakes
def tool_defs() -> list[dict]:
    return [{"type": "function", "function": {"name": "build_room", "description": "build", "parameters": {
                "type": "object", "properties": {"fixture_path": {"type": "string"}, "out_dir": {"type": "string"},
                                                 "run_id": {"type": "string"}}, "required": ["fixture_path"]}}},
            {"type": "function", "function": {"name": "render_room", "description": "render", "parameters": {
                "type": "object", "properties": {"render_spec": {"type": "string"}, "skp": {"type": "string"},
                                                 "cameras": {"type": "array", "items": {"type": "string"}},
                                                 "slot": {"type": "string"}},
                "required": ["render_spec", "skp", "cameras", "slot"]}}}]


def digest_of(tools: list[dict]) -> str:
    return hashlib.sha256(json.dumps(tools, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class FakeOllama:
    """Scripted /api/chat replies; /api/ps reflects what is loaded; keep_alive 0 unloads unless told not to."""

    def __init__(self, replies, *, context_length=NUM_CTX, unload_works=True, chat_error=None, show=None):
        self.replies = list(replies)
        self.context_length = context_length
        self.unload_works = unload_works
        self.chat_error = chat_error
        self.show_doc = show if show is not None else {"details": {"family": "llama"}}
        self.loaded: set[str] = set()
        self.calls: list[tuple[str, object]] = []
        self.endpoint = "127.0.0.1:11434"

    def show(self, model):
        self.calls.append(("show", model))
        return self.show_doc

    def chat(self, payload):
        self.calls.append(("chat", payload))
        if self.chat_error:
            raise self.chat_error
        self.loaded.add(payload["model"])
        return {"message": self.replies.pop(0)}

    def ps(self):
        self.calls.append(("ps", None))
        return {"models": [{"name": m, "model": m, "digest": DIGEST, "context_length": self.context_length}
                           for m in sorted(self.loaded)]}

    def unload(self, model):
        self.calls.append(("unload", model))
        if self.unload_works:
            self.loaded.discard(model)


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


class FakeEngine:
    def __init__(self, root: Path, *, tools=None, build_verdict="PASS", render_status="OK", digest=None):
        self.root = root
        self._tools = tool_defs() if tools is None else tools
        self._digest = digest
        self.build_verdict = build_verdict
        self.render_status = render_status
        self.calls: list[tuple[str, dict]] = []

    def tools(self, names):
        self.calls.append(("tools", {"names": list(names)}))
        return {"status": "OK", "tools": self._tools, "digest": self._digest or digest_of(self._tools),
                "engine": {"repo": "Plan2Space/sketchup-mcp-next", "commit": "c" * 40, "dirty": False}}

    on_build = None

    def build(self, fixture, out_dir, run_id):
        self.calls.append(("build", {"fixture": fixture, "out_dir": out_dir, "run_id": run_id}))
        if self.on_build:
            self.on_build()
        run_dir = Path(out_dir) / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "room.skp").write_bytes(b"skp")
        (run_dir / "run_manifest.json").write_text(json.dumps(
            {"artifacts": [{"role": "skp", "path": "room.skp", "sha256": "x", "bytes": 3}]}), encoding="utf-8")
        return {"status": "OK", "run_id": run_id, "run_dir": str(run_dir),
                "manifest_path": str(run_dir / "run_manifest.json"), "verdict": self.build_verdict, "error": None}

    def render(self, **kw):
        self.calls.append(("render", kw))
        return {"status": self.render_status, "run_id": kw["run_id"], "run_dir": str(Path(kw["out_dir"]) / kw["run_id"]),
                "verdict": "PASS" if self.render_status == "OK" else None, "error": None}


class Source:
    def read(self, now_ns):
        return make_sample(now_ns, 55.0, used_mib=4000.0)


class Sleeps:
    def __init__(self, on_sleep=None):
        self.slept: list[float] = []
        self.t = 0.0
        self.on_sleep = on_sleep

    def sleep(self, s):
        self.slept.append(s)
        self.t += s
        if self.on_sleep:
            self.on_sleep()

    def monotonic(self):
        return self.t


@pytest.fixture
def engine_root(tmp_path):
    root = tmp_path / "engine"
    (root / "runs").mkdir(parents=True)
    for rel in (FIXTURE, SPEC):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / FIXTURE).write_text("{}", encoding="utf-8")
    (root / SPEC).write_text(json.dumps({"cameras": [{"name": c} for c in (*CAMS, "outra")]}), encoding="utf-8")
    return root


class ProofAwareArbiter(GpuArbiter):
    """Stands in for an arbiter that holds a proof of the loop's peaks. The loop itself declares none."""

    @staticmethod
    def _covered(known, declared):
        return True


@pytest.fixture
def arb(tmp_path):
    return ProofAwareArbiter(tmp_path / "g.sqlite", Source(), lease_s=30.0, monitor_required=False, hold_settle_s=0.0)


PLAN = FixturePlan("plan_alt_5x3_e3a", FIXTURE, SPEC, CAMS)
LEASES = LeasePlan(ollama_mib=6000.0, build_mib=3000.0, render_mib=9000.0,
                   basis="test: declared, not measured")


def loop(arb, engine_root, tmp_path, ollama, engine=None, **kw):
    engine = engine or FakeEngine(engine_root)
    clock = kw.pop("sleeps", None) or Sleeps()
    lp = LocalToolLoop(arbiter=arb, ollama=ollama, engine=engine, engine_root=engine_root, model=kw.pop("model_override", MODEL),
                       num_ctx=kw.pop("num_ctx", NUM_CTX), fixtures=kw.pop("fixtures", (PLAN,)),
                       leases=kw.pop("leases", LEASES), record_dir=tmp_path / "records", owner="test",
                       sleep=clock.sleep, monotonic=clock.monotonic, unload_poll_s=0.5, unload_timeout_s=2.0,
                       heartbeat_s=5.0, **kw)
    return lp, engine


BUILD = "Construa no SketchUp a fixture " + FIXTURE + "."
RENDER = "Renderize {build.skp} com o render_spec " + SPEC + " nas cameras amostra_perspectiva e amostra_lateral."


def happy_replies():
    return [call("build_room", fixture_path=FIXTURE),
            call("render_room", render_spec=SPEC, skp="{skp}", cameras=list(CAMS), slot="qualquer")]


class SkpAware(FakeOllama):
    """Replies with the skp path the driver put in the prompt (the model copies it, as in FA-01)."""

    def chat(self, payload):
        reply = super().chat(payload)
        msg = reply["message"]
        for c in msg.get("tool_calls") or []:
            a = c["function"]["arguments"]
            if isinstance(a, dict) and a.get("skp") == "{skp}":
                prompt = payload["messages"][-1]["content"]
                a["skp"] = prompt.split("Renderize ")[1].split(" com o render_spec")[0]
        return reply


def records(tmp_path):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((tmp_path / "records").glob("*/outcome.json"))]


# ------------------------------------------------------------------------------------------------------- happy path
def test_the_model_builds_then_renders_under_leases_with_unload_confirmed(arb, engine_root, tmp_path):
    ollama = SkpAware(happy_replies())
    lp, engine = loop(arb, engine_root, tmp_path, ollama)
    rec = lp.run_session("s1", [BUILD, RENDER])
    assert rec["status"] == "COMPLETED" and rec["error"] is None
    assert [t["tool"] for t in rec["turns"]] == ["build_room", "render_room"]
    assert [lease["workload"] for lease in rec["leases"]] == ["ollama", "sketchup", "ollama", "vray"]
    assert all(u["confirmed"] for u in rec["unloads"]) and len(rec["unloads"]) == 2
    assert rec["model"] == {"name": MODEL, "digest": DIGEST, "num_ctx": NUM_CTX, "context_length": NUM_CTX}
    assert rec["tools_sha256"] == digest_of(tool_defs())
    assert rec["fixture"] == {"ref": "plan_alt_5x3_e3a", "fixture_path": FIXTURE, "render_spec": SPEC,
                              "cameras": list(CAMS)}
    assert rec["lease_plan"]["basis"] == "test: declared, not measured"
    assert rec["endpoints_called"] == ["127.0.0.1:11434"]
    render = [c for n, c in engine.calls if n == "render"][0]
    vray = rec["leases"][3]
    assert render["slot"] == f"gpu_lease:{vray['gpu_uuid']}:{vray['token']}"
    assert render["cameras"] == list(CAMS) and render["parent_run_id"] == rec["turns"][0]["engine"]["run_id"]
    assert render["requested_by"] == {"provider": "ollama", "model_id": MODEL, "model_digest": DIGEST}
    assert rec["turns"][1]["overridden"] == ["slot"]
    assert records(tmp_path) == [rec]
    assert arb.status()["lease"] is None                                          # every lease released


def test_every_chat_sends_num_ctx_both_tools_and_no_stream(arb, engine_root, tmp_path):
    ollama = SkpAware(happy_replies())
    lp, _ = loop(arb, engine_root, tmp_path, ollama)
    lp.run_session("s1", [BUILD, RENDER])
    chats = [p for n, p in ollama.calls if n == "chat"]
    assert len(chats) == 2
    for p in chats:
        assert p["options"]["num_ctx"] == NUM_CTX and p["stream"] is False
        assert [t["function"]["name"] for t in p["tools"]] == ["build_room", "render_room"]
    assert "{build.skp}" not in chats[1]["messages"][-1]["content"]


# ------------------------------------------------------------------------------------------------------- LOCAL_ONLY
@pytest.mark.parametrize("name", ["gpt-oss:120b-cloud", "qwen3-coder:480b-cloud", "minimax:cloud", "x-cloud"])
def test_a_cloud_model_is_refused_before_any_call(arb, engine_root, tmp_path, name):
    ollama = FakeOllama([])
    with pytest.raises(LocalOnlyError) as e:
        loop(arb, engine_root, tmp_path, ollama, model_override=name)
    assert e.value.code == "CLOUD_MODEL_REFUSED" and ollama.calls == []


def test_a_model_that_ollama_reports_as_remote_is_refused(arb, engine_root, tmp_path):
    ollama = FakeOllama([], show={"remote_host": "https://example.invalid:443", "remote_model": "x"})
    lp, engine = loop(arb, engine_root, tmp_path, ollama)
    rec = lp.run_session("s1", [BUILD])
    assert rec["status"] == "FAILED" and rec["error"]["code"] == "CLOUD_MODEL_REFUSED"
    assert [n for n, _ in ollama.calls] == ["show"] and [n for n, _ in engine.calls] == ["tools"]


@pytest.mark.parametrize("url", ["http://10.0.0.5:11434", "https://127.0.0.1:11434", "http://user@127.0.0.1:11434",
                                 "http://example.com:11434", "http://127.0.0.1:11434/v1", "ftp://127.0.0.1",
                                 "http://localhost:11434", "http://localhost.example.com:11434", "http://0.0.0.0:11434"])
def test_a_non_loopback_endpoint_is_refused(url):
    with pytest.raises(LocalOnlyError) as e:
        check_endpoint(url)
    assert e.value.code == "NON_LOOPBACK_ENDPOINT"


@pytest.mark.parametrize("url, host", [("http://127.0.0.1:11434", "127.0.0.1"), ("http://127.0.0.2:11434", "127.0.0.2"),
                                       ("http://[::1]:11434", "::1"), ("http://127.0.0.1:11434/", "127.0.0.1")])
def test_loopback_endpoints_are_accepted(url, host):
    assert check_endpoint(url) == (host, 11434)


@pytest.mark.parametrize("name", ["llama3.1:8b", "qwen3:14b", "llama3.1:latest"])
def test_local_model_names_pass(name):
    check_model_name(name)


def test_a_model_without_a_tag_is_refused_so_an_unload_cannot_be_confirmed_by_a_name_mismatch():
    with pytest.raises(ValueError, match="explicit tag"):
        check_model_name("llama3.1")


def test_ollama_down_is_a_typed_error_without_fallback(arb, engine_root, tmp_path):
    ollama = FakeOllama([], chat_error=ConnectionRefusedError("refused"))
    lp, engine = loop(arb, engine_root, tmp_path, ollama)
    rec = lp.run_session("s1", [BUILD])
    assert rec["status"] == "FAILED" and rec["error"]["code"] == "OLLAMA_UNAVAILABLE"
    assert [n for n, _ in engine.calls] == ["tools"]                       # the engine never ran, nothing else was asked
    assert rec["unloads"][0]["requested"] and arb.status()["lease"] is None
    assert rec["endpoints_called"] == ["127.0.0.1:11434"]


# ------------------------------------------------------------------------------------------------------- context and unload
def test_a_context_other_than_num_ctx_stops_before_the_engine(arb, engine_root, tmp_path):
    ollama = FakeOllama([call("build_room", fixture_path=FIXTURE)], context_length=4096)
    lp, engine = loop(arb, engine_root, tmp_path, ollama)
    rec = lp.run_session("s1", [BUILD])
    assert rec["error"]["code"] == "CONTEXT_MISMATCH" and "4096" in rec["error"]["message"]
    assert [n for n, _ in engine.calls] == ["tools"] and rec["unloads"][0]["confirmed"]


def test_an_unload_that_ollama_does_not_confirm_stops_the_session(arb, engine_root, tmp_path):
    ollama = FakeOllama([call("build_room", fixture_path=FIXTURE)], unload_works=False)
    sleeps = Sleeps()
    lp, engine = loop(arb, engine_root, tmp_path, ollama, sleeps=sleeps)
    rec = lp.run_session("s1", [BUILD])
    assert rec["error"]["code"] == "UNLOAD_NOT_CONFIRMED"
    assert rec["unloads"][0] == {"model": MODEL, "requested": True, "confirmed": False, "polls": 5}
    assert [n for n, _ in engine.calls] == ["tools"] and arb.status()["lease"] is None


@pytest.mark.parametrize("bad", [0, -1, 2.5, None, True])
def test_num_ctx_must_be_a_positive_integer(arb, engine_root, tmp_path, bad):
    with pytest.raises(ValueError, match="num_ctx"):
        loop(arb, engine_root, tmp_path, FakeOllama([]), num_ctx=bad)


# ------------------------------------------------------------------------------------------------------- tool calls
@pytest.mark.parametrize("reply, code", [
    ({"role": "assistant", "content": "ok"}, "NO_TOOL_CALL"),
    (call("delete_everything", path="/"), "UNKNOWN_TOOL"),
    ({"role": "assistant", "content": "", "tool_calls": [call("build_room", fixture_path=FIXTURE)["tool_calls"][0]] * 2},
     "MULTIPLE_TOOL_CALLS"),
    ({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "build_room", "arguments": "{nope"}}]},
     "INVALID_ARGUMENTS"),
    (call("build_room", fixture_path="tests/fixtures/rooms/other.json"), "FIXTURE_NOT_ALLOWED"),
    (call("build_room", fixture_path="tests/fixtures/furnishing/../../../" + FIXTURE), "FIXTURE_NOT_ALLOWED"),
    (call("build_room"), "INVALID_ARGUMENTS"),
    (call("build_room", fixture_path=FIXTURE, extra="x"), "ARGUMENT_NOT_ALLOWED")])
def test_a_bad_tool_call_never_reaches_the_engine(arb, engine_root, tmp_path, reply, code):
    lp, engine = loop(arb, engine_root, tmp_path, FakeOllama([reply]))
    rec = lp.run_session("s1", [BUILD])
    assert rec["status"] == "FAILED" and rec["error"]["code"] == code
    assert [n for n, _ in engine.calls] == ["tools"] and arb.status()["lease"] is None


def test_string_arguments_are_parsed(arb, engine_root, tmp_path):
    reply = {"role": "assistant", "content": "", "tool_calls": [{"function": {
        "name": "build_room", "arguments": json.dumps({"fixture_path": FIXTURE})}}]}
    lp, engine = loop(arb, engine_root, tmp_path, FakeOllama([reply]))
    assert lp.run_session("s1", [BUILD])["status"] == "COMPLETED"


def test_out_dir_and_run_id_are_the_drivers(arb, engine_root, tmp_path):
    lp, engine = loop(arb, engine_root, tmp_path,
                      FakeOllama([call("build_room", fixture_path=FIXTURE, out_dir="C:/Windows", run_id="../x")]))
    rec = lp.run_session("s1", [BUILD])
    build = [c for n, c in engine.calls if n == "build"][0]
    assert Path(build["out_dir"]) == engine_root / "runs" and build["run_id"] == "s1-t1-build"
    assert rec["turns"][0]["overridden"] == ["out_dir", "run_id"]


def render_session(arb, engine_root, tmp_path, render_reply):
    ollama = SkpAware([call("build_room", fixture_path=FIXTURE), render_reply])
    lp, engine = loop(arb, engine_root, tmp_path, ollama)
    return lp.run_session("s1", [BUILD, RENDER]), engine


@pytest.mark.parametrize("args, code", [
    ({"cameras": ["amostra_perspectiva", "amostra_lateral", "outra"]}, "CAMERA_NOT_ALLOWED"),
    ({"cameras": ["outra"]}, "CAMERA_NOT_ALLOWED"),                         # in the spec, not in this fixture's list
    ({"cameras": ["amostra_lateral", "amostra_lateral"]}, "CAMERA_NOT_ALLOWED"),
    ({"cameras": []}, "CAMERA_NOT_ALLOWED"),
    ({"skp": "runs/elsewhere/room.skp"}, "RUN_NOT_RENDERABLE"),
    ({"render_spec": "tests/fixtures/render/planta_74_suite_01.render.json"}, "RENDER_SPEC_NOT_ALLOWED"),
    ({"material_overrides": {"a": "b"}}, "ARGUMENT_NOT_ALLOWED")])
def test_a_bad_render_call_never_opens_vray(arb, engine_root, tmp_path, args, code):
    reply = call("render_room", **{"render_spec": SPEC, "skp": "{skp}", "cameras": list(CAMS), "slot": "s", **args})
    rec, engine = render_session(arb, engine_root, tmp_path, reply)
    assert rec["error"]["code"] == code
    assert [n for n, _ in engine.calls] == ["tools", "build"]
    assert [lease["workload"] for lease in rec["leases"]] == ["ollama", "sketchup", "ollama"]


def test_a_failed_build_is_not_renderable_and_stops_the_session(arb, engine_root, tmp_path):
    ollama = SkpAware(happy_replies())
    lp, engine = loop(arb, engine_root, tmp_path, ollama, engine=FakeEngine(engine_root, build_verdict="FAIL"))
    rec = lp.run_session("s1", [BUILD, RENDER])
    assert rec["error"]["code"] == "ENGINE_FAILED" and len(rec["turns"]) == 1
    assert rec["turns"][0]["engine"]["verdict"] == "FAIL"


# ------------------------------------------------------------------------------------------------------- tools pin
def test_the_tools_sent_must_hash_to_the_engines_digest(arb, engine_root, tmp_path):
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([]), engine=FakeEngine(engine_root, digest="0" * 64))
    rec = lp.run_session("s1", [BUILD])
    assert rec["error"]["code"] == "TOOLS_DIGEST_MISMATCH"


def test_a_pinned_tools_digest_that_changed_is_refused(arb, engine_root, tmp_path):
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([]), tools_sha256="f" * 64)
    assert lp.run_session("s1", [BUILD])["error"]["code"] == "TOOLS_DIGEST_MISMATCH"


def test_the_engine_must_offer_both_tools(arb, engine_root, tmp_path):
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([]), engine=FakeEngine(engine_root, tools=tool_defs()[:1]))
    assert lp.run_session("s1", [BUILD])["error"]["code"] == "TOOLS_INCOMPLETE"


# ------------------------------------------------------------------------------------------------------- fixtures
def test_a_fixture_camera_missing_from_its_render_spec_is_refused_at_start(arb, engine_root, tmp_path):
    bad = FixturePlan("plan_alt_5x3_e3a", FIXTURE, SPEC, ("nao_existe",))
    with pytest.raises(ValueError, match="nao_existe"):
        loop(arb, engine_root, tmp_path, FakeOllama([]), fixtures=(bad,))


def test_a_fixture_outside_the_engine_roots_is_refused_at_start(arb, engine_root, tmp_path):
    bad = FixturePlan("x", "../outside.json", None, ())
    with pytest.raises(ValueError, match="outside"):
        loop(arb, engine_root, tmp_path, FakeOllama([]), fixtures=(bad,))


def test_the_lease_plan_must_say_where_its_numbers_come_from():
    with pytest.raises(ValueError, match="basis"):
        LeasePlan(ollama_mib=6000.0, build_mib=3000.0, render_mib=9000.0, basis=" ")


# ------------------------------------------------------------------------------------------------------- GPU
def test_a_permanent_refusal_is_a_typed_error_and_nothing_runs(arb, engine_root, tmp_path):
    big = LeasePlan(ollama_mib=99999.0, build_mib=3000.0, render_mib=9000.0, basis="test")
    ollama = FakeOllama([call("build_room", fixture_path=FIXTURE)])
    lp, engine = loop(arb, engine_root, tmp_path, ollama, leases=big)
    rec = lp.run_session("s1", [BUILD])
    assert rec["error"]["code"] == "GPU_REFUSED" and not [n for n, _ in ollama.calls if n == "chat"]


def test_a_busy_gpu_is_waited_for_within_the_bound(arb, engine_root, tmp_path):
    other = arb.request("other", "other", 1000.0, os.getpid(), peak_proven=True).lease
    assert other is not None
    released = []

    def free():
        if not released:
            released.append(arb.release(other))
    sleeps = Sleeps(on_sleep=free)
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([call("build_room", fixture_path=FIXTURE)]), sleeps=sleeps)
    rec = lp.run_session("s1", [BUILD])
    assert rec["status"] == "COMPLETED" and sleeps.slept and rec["leases"][0]["waited_s"] > 0


def test_a_busy_gpu_past_the_bound_is_a_typed_error(arb, engine_root, tmp_path):
    assert arb.request("other", "other", 1000.0, os.getpid(), peak_proven=True).granted
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([]), gpu_wait_s=10.0)
    rec = lp.run_session("s1", [BUILD])
    assert rec["error"]["code"] == "GPU_WAIT_EXCEEDED"


# ------------------------------------------------------------------------------------------------------- record
def test_a_failed_session_still_writes_its_record(arb, engine_root, tmp_path):
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([{"role": "assistant", "content": "x"}]))
    rec = lp.run_session("s1", [BUILD])
    assert records(tmp_path) == [rec] and rec["schema"] == "p2s.local_tool_loop.v1"
    assert rec["visual_verdict"] == "PENDING_HUMAN"


@pytest.mark.parametrize("sid", ["../x", "a b", "", "x" * 81])
def test_a_session_id_outside_the_contract_is_refused(arb, engine_root, tmp_path, sid):
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([]))
    with pytest.raises(ValueError, match="session"):
        lp.run_session(sid, [BUILD])


# ------------------------------------------------------------------------------------------------------- EngineCli
class Runner:
    def __init__(self, stdout='{"status": "OK"}', rc=0, exc=None, timed_out=False, kill_failed=False):
        self.stdout, self.rc, self.exc = stdout, rc, exc
        self.timed_out, self.kill_failed = timed_out, kill_failed
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        if self.exc:
            raise self.exc
        return Bounded(None if self.timed_out else self.rc, self.timed_out, self.stdout, "", 0.1,
                       kill_failed=self.kill_failed)


def test_engine_cli_builds_through_the_model_channel(tmp_path):
    environ = {"OPENAI_API_KEY": "x", "ANTHROPIC_BASE_URL": "x", "PATH": "kept", "P2S_VRAY_EXE": "kept",
               "VRAY_AUTH_CLIENT_FILE_PATH": "kept", "PYTHONPATH": "x", "HTTPS_PROXY": "x", "OLLAMA_HOST": "x",
               "GH_TOKEN": "x", "AWS_SECRET_ACCESS_KEY": "x", "VRAY_LICENSE_TOKEN": "x", "HF_TOKEN": "x"}
    run = Runner()
    cli = EngineCli(tmp_path, python="py.exe", runner=run, build_timeout_s=11.0, environ=environ)
    assert cli.build(FIXTURE, str(tmp_path / "runs"), "r1") == {"status": "OK"}
    argv, kw = run.calls[0]
    assert argv == ["py.exe", "-m", "p2s_engine.run", FIXTURE, "--out-dir", str(tmp_path / "runs"), "--run-id", "r1",
                    "--via", "tool-cli"]
    assert kw["cwd"] == tmp_path and kw["timeout"] == 11.0
    kept = {k for k, v in environ.items() if v == "kept"}
    assert kept <= set(kw["env"]) and not (set(environ) - kept) & set(kw["env"])
    assert cli.env_removed == len(environ) - len(kept)


def test_engine_cli_renders_in_request_mode(tmp_path):
    run = Runner()
    EngineCli(tmp_path, python="py.exe", runner=run).render(
        render_spec=SPEC, skp="runs/b/room.skp", out_dir="runs", run_id="r2", cameras=list(CAMS), slot="gpu_lease:u:3",
        parent_run_id="b", requested_by={"provider": "ollama", "model_id": MODEL, "model_digest": DIGEST})
    argv = run.calls[0][0]
    assert argv[:5] == ["py.exe", "-m", "p2s_engine.render", SPEC, "runs/b/room.skp"]
    assert argv[argv.index("--cameras") + 1:argv.index("--cameras") + 3] == list(CAMS)
    assert argv[argv.index("--slot") + 1] == "gpu_lease:u:3" and argv[argv.index("--parent-run-id") + 1] == "b"
    assert json.loads(argv[argv.index("--requested-by-json") + 1])["model_digest"] == DIGEST


@pytest.mark.parametrize("runner, code", [
    (Runner(stdout="not json"), "ENGINE_FAILED"), (Runner(stdout="[1]"), "ENGINE_FAILED"),
    (Runner(stdout="", timed_out=True), "ENGINE_TIMEOUT"), (Runner(exc=OSError("gone")), "ENGINE_FAILED"),
    (Runner(stdout='{"status": "OK"}', timed_out=True), "ENGINE_TIMEOUT"),
    (Runner(stdout="", timed_out=True, kill_failed=True), "ENGINE_KILL_FAILED")])
def test_engine_cli_failures_are_typed(tmp_path, runner, code):
    with pytest.raises(LocalOnlyError) as e:
        EngineCli(tmp_path, python="py.exe", runner=runner).build(FIXTURE, "runs", "r1")
    assert e.value.code == code


def test_engine_cli_reads_the_tool_definitions_in_ollama_format(tmp_path):
    run = Runner(stdout=json.dumps({"status": "OK", "tools": [], "digest": "d"}))
    EngineCli(tmp_path, python="py.exe", runner=run).tools(["build_room", "render_room"])
    assert run.calls[0][0] == ["py.exe", "-m", "p2s_engine.tool_definitions", "--format", "ollama", "--tools",
                               "build_room", "render_room"]


# ------------------------------------------------------------------------------------------------------- OllamaHttp
class _Handler(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def _reply(self, doc):
        body = json.dumps(doc).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.seen.append(("GET", self.path, None))
        self._reply({"models": []})

    def do_POST(self):
        doc = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(("POST", self.path, doc))
        self._reply({"message": {"role": "assistant", "content": "hi"}} if self.path == "/api/chat" else {})


def test_ollama_http_talks_to_loopback_only(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://10.9.9.9:3128")                # a proxy must never be used
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        _Handler.seen = []
        client = OllamaHttp(f"http://127.0.0.1:{srv.server_address[1]}")
        assert client.chat({"model": MODEL, "messages": []})["message"]["content"] == "hi"
        assert client.ps() == {"models": []}
        client.unload(MODEL)
        assert _Handler.seen[2] == ("POST", "/api/generate", {"model": MODEL, "keep_alive": 0})
        assert client.endpoint == f"127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
    with pytest.raises(LocalOnlyError):
        OllamaHttp("http://192.168.0.10:11434")


def test_ollama_http_refuses_a_redirect():
    class Redirect(_Handler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))     # unread body: Windows may reset the reply
            self.send_response(307)
            self.send_header("Location", "https://example.invalid/api/chat")
            self.send_header("Content-Length", "0")
            self.end_headers()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(LocalOnlyError) as e:
            OllamaHttp(f"http://127.0.0.1:{srv.server_address[1]}").chat({"model": MODEL})
        assert e.value.code == "OLLAMA_UNAVAILABLE" and "307" in str(e.value)
    finally:
        srv.shutdown()


def test_the_module_never_imports_a_cloud_client():
    src = Path(ltl.__file__).read_text(encoding="utf-8")
    for name in ("anthropic", "openai", "requests", "urllib.request"):
        assert f"import {name}" not in src and f"from {name}" not in src


def test_the_loop_declares_no_proven_peak_so_the_real_arbiter_refuses(engine_root, tmp_path):
    real = GpuArbiter(tmp_path / "real.sqlite", Source(), lease_s=30.0, monitor_required=False, hold_settle_s=0.0)
    ollama = FakeOllama([])
    lp, _ = loop(real, engine_root, tmp_path, ollama)
    rec = lp.run_session("s1", [BUILD])
    assert rec["error"]["code"] == "GPU_REFUSED" and "not proven" in rec["error"]["message"]
    assert "peak_proven" not in rec["lease_plan"] and not [n for n, _ in ollama.calls if n == "chat"]


def test_a_lease_that_is_no_longer_valid_stops_before_the_model_loads(arb, engine_root, tmp_path, monkeypatch):
    monkeypatch.setattr(arb, "validate", lambda lease: False)
    ollama = FakeOllama([call("build_room", fixture_path=FIXTURE)])
    lp, _ = loop(arb, engine_root, tmp_path, ollama)
    rec = lp.run_session("s1", [BUILD])
    assert rec["error"]["code"] == "LEASE_LOST" and not [n for n, _ in ollama.calls if n == "chat"]


def test_the_cli_refuses_to_run_without_an_arbiter(tmp_path, capsys):
    rc = ltl.main(["--session", "s1", "--prompt", "x", "--engine-root", str(tmp_path), "--record-dir", str(tmp_path),
                   "--model", MODEL, "--num-ctx", "8192", "--gpu-arbiter-db", str(tmp_path / "missing.sqlite"),
                   "--lease-ollama", "6000", "--lease-build", "3000", "--lease-render", "9000",
                   "--lease-basis", "estimate"])
    assert rc == 2 and json.loads(capsys.readouterr().out)["error"]["code"] == "GPU_ARBITER_UNAVAILABLE"


def test_the_default_fixture_matches_the_engine_sample_spec():
    (plan,) = ltl.DEFAULT_FIXTURES
    assert plan.cameras == ("amostra_perspectiva", "amostra_lateral") and plan.render_spec.endswith(".render.json")


# ------------------------------------------------------------------------------------------------------- review of #124
@pytest.mark.parametrize("skp", ["\\\\attacker\\share\\room.skp", "//attacker/share/room.skp", "C:/x/room.skp",
                                 "C:room.skp", "/abs/room.skp", "runs/../runs/s1-t1-build/room.skp"])
def test_a_skp_path_the_model_writes_never_reaches_the_filesystem(arb, engine_root, tmp_path, monkeypatch, skp):  # M1
    real_resolve = Path.resolve

    def guarded(self, *a, **kw):
        assert "attacker" not in str(self) and "abs" not in str(self) and not str(self).startswith("C:\\x"), self
        return real_resolve(self, *a, **kw)
    monkeypatch.setattr(Path, "resolve", guarded)
    reply = call("render_room", render_spec=SPEC, skp=skp, cameras=list(CAMS), slot="s")
    rec, engine = render_session(arb, engine_root, tmp_path, reply)
    assert rec["error"]["code"] == "RUN_NOT_RENDERABLE"
    assert [n for n, _ in engine.calls] == ["tools", "build"]


def test_a_lease_taken_over_during_the_build_fails_the_turn(arb, engine_root, tmp_path, monkeypatch):     # M2
    engine = FakeEngine(engine_root)
    engine.on_build = lambda: monkeypatch.setattr(arb, "validate", lambda lease: False)
    lp, _ = loop(arb, engine_root, tmp_path, SkpAware(happy_replies()), engine=engine)
    rec = lp.run_session("s1", [BUILD, RENDER])
    assert rec["error"]["code"] == "LEASE_LOST" and rec["leases"][1]["lost"] is True
    assert [n for n, _ in engine.calls] == ["tools", "build"]


def test_the_build_runs_inside_its_own_sketchup_lease(arb, engine_root, tmp_path):                        # B7
    engine = FakeEngine(engine_root)
    held = []
    engine.on_build = lambda: held.append(arb.status()["lease"]["workload"])
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([call("build_room", fixture_path=FIXTURE)]), engine=engine)
    assert lp.run_session("s1", [BUILD])["status"] == "COMPLETED" and held == ["sketchup"]


def test_an_engine_that_fails_inside_the_lease_releases_it_and_is_typed(arb, engine_root, tmp_path):     # B7
    engine = FakeEngine(engine_root)

    def boom():
        raise LocalOnlyError("ENGINE_TIMEOUT", "build took too long; its process tree was killed")
    engine.on_build = boom
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([call("build_room", fixture_path=FIXTURE)]), engine=engine)
    rec = lp.run_session("s1", [BUILD])
    assert rec["error"]["code"] == "ENGINE_TIMEOUT" and arb.status()["lease"] is None
    assert [lease["workload"] for lease in rec["leases"]] == ["ollama", "sketchup"]


@pytest.mark.parametrize("cams", [[{"a": 1}], [1, 2], ["amostra_lateral", None]])
def test_a_camera_that_is_not_a_string_is_not_allowed(arb, engine_root, tmp_path, cams):                   # B4
    reply = call("render_room", render_spec=SPEC, skp="{skp}", cameras=cams, slot="s")
    rec, _ = render_session(arb, engine_root, tmp_path, reply)
    assert rec["error"]["code"] == "CAMERA_NOT_ALLOWED"


class _Tree:
    """An engine that spawns a grandchild sleeping 600 s. The kill is held back until the grandchild exists: under
    load the timeout can fire before it is spawned, and ``taskkill /T`` cannot see a process that is not there yet.
    Whatever survives the test (a failing run) is killed at teardown, by the PIDs this tree itself reported."""

    def __init__(self, tmp_path, monkeypatch):
        import time

        from agent_runtime.agents import tools
        self.pidfile = tmp_path / "tree.pids"
        self.code = ("import os,subprocess,sys,time;"
                     "c=subprocess.Popen([sys.executable,'-c','import time;time.sleep(600)']);"
                     f"open(r'{self.pidfile}.tmp','w').write(f'{{os.getpid()}} {{c.pid}}');"
                     f"os.replace(r'{self.pidfile}.tmp',r'{self.pidfile}');time.sleep(600)")
        self.kill_started = None
        real = tools._kill_tree

        def kill_once_the_tree_exists(proc):
            deadline = time.monotonic() + 60
            while not self.pidfile.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.kill_started = time.monotonic()
            return real(proc)
        monkeypatch.setattr(tools, "_kill_tree", kill_once_the_tree_exists)

    def pids(self) -> list[int]:
        return [int(x) for x in self.pidfile.read_text().split()] if self.pidfile.exists() else []

    def cleanup(self) -> None:
        import signal
        for pid in self.pids():
            try:
                os.kill(pid, signal.SIGTERM)          # TerminateProcess on Windows
            except OSError:
                pass                                  # already gone


@pytest.fixture
def tree(tmp_path, monkeypatch):
    t = _Tree(tmp_path, monkeypatch)
    yield t
    t.cleanup()


def test_an_engine_timeout_kills_the_whole_tree_and_returns_in_bounded_time(tmp_path, tree):               # M2
    import time
    done = ltl.run_engine([sys.executable, "-c", tree.code], cwd=tmp_path, env=dict(os.environ), timeout=3.0)
    assert time.monotonic() - tree.kill_started < 30.0     # a grandchild holding the pipes cannot hang the lease
    assert done.timed_out and not done.kill_failed          # the tree was confirmed dead, not just the child
    assert len(tree.pids()) == 2                            # the grandchild did exist when the kill ran


@pytest.mark.skipif(sys.platform != "win32", reason="tasklist is Windows-only")
def test_the_grandchild_is_gone_after_an_engine_timeout(tmp_path, tree):                                    # M2
    done = ltl.run_engine([sys.executable, "-c", tree.code], cwd=tmp_path, env=dict(os.environ), timeout=3.0)
    assert len(tree.pids()) == 2 and not done.kill_failed
    for pid in tree.pids():                                 # what kill_failed=False claims, checked against the OS
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                             check=False).stdout           # bytes: tasklist writes the OEM code page
        assert out and str(pid).encode() not in out         # the grandchild (a SketchUp, say) is gone too


def test_a_tree_that_could_not_be_killed_is_its_own_code_and_the_gpu_is_not_handed_on(arb, engine_root, tmp_path):
    engine = FakeEngine(engine_root)

    def survivor():
        raise LocalOnlyError("ENGINE_KILL_FAILED", "build timed out and its tree could not be confirmed dead")
    engine.on_build = survivor
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([call("build_room", fixture_path=FIXTURE)]), engine=engine)
    rec = lp.run_session("s1", [BUILD])
    assert rec["error"]["code"] == "ENGINE_KILL_FAILED"
    assert rec["leases"][-1]["workload"] == "sketchup" and rec["leases"][-1]["release"]["released"] is True


def test_a_lease_lost_during_the_only_build_fails_the_session(arb, engine_root, tmp_path, monkeypatch):    # :562
    engine = FakeEngine(engine_root)
    engine.on_build = lambda: monkeypatch.setattr(arb, "validate", lambda lease: False)
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([call("build_room", fixture_path=FIXTURE)]), engine=engine)
    rec = lp.run_session("s1", [BUILD])
    assert rec["error"]["code"] == "LEASE_LOST" and rec["leases"][-1]["lost"] is True


def test_the_cli_has_no_flag_to_declare_a_peak_proven(tmp_path, capsys):                               # B7, GPU-R06
    with pytest.raises(SystemExit) as exc:
        ltl.main(["--session", "s1", "--prompt", "x", "--engine-root", str(tmp_path), "--record-dir", str(tmp_path),
                  "--model", MODEL, "--num-ctx", "8192", "--gpu-arbiter-db", "x", "--lease-ollama", "6000",
                  "--lease-build", "3000", "--lease-render", "9000", "--lease-basis", "estimate", "--peak-proven"])
    assert exc.value.code == 2 and "--peak-proven" in capsys.readouterr().err


def _cli(tmp_path, **over):
    a = {"--session": "s1", "--prompt": "x", "--engine-root": str(tmp_path / "engine"), "--record-dir": str(tmp_path),
         "--model": MODEL, "--num-ctx": "8192", "--gpu-arbiter-db": "x", "--lease-ollama": "6000",
         "--lease-build": "3000", "--lease-render": "9000", "--lease-basis": "estimate"}
    a.update({f"--{k.replace('_', '-')}": v for k, v in over.items()})
    return [part for pair in a.items() for part in pair]


@pytest.mark.parametrize("over, code", [
    ({"ollama": "http://10.0.0.5:11434"}, "NON_LOOPBACK_ENDPOINT"),
    ({"ollama": "http://127.0.0.1:notaport"}, "NON_LOOPBACK_ENDPOINT"),
    ({"model": "qwen3:cloud"}, "CLOUD_MODEL_REFUSED"),
    ({"model": "llama3.1"}, "INVALID_CONFIGURATION"),
    ({"lease_ollama": "-1"}, "INVALID_CONFIGURATION"),
    ({"session": "../x"}, "INVALID_CONFIGURATION"),
    ({}, "INVALID_CONFIGURATION"),                              # the engine root has none of the default fixtures
])
def test_a_refusal_at_construction_is_json_and_exit_2_never_a_traceback(tmp_path, monkeypatch, capsys, over, code):
    monkeypatch.setattr("agent_runtime.local_gate.open_arbiter",
                        lambda db: (GpuArbiter(tmp_path / "g.sqlite", Source(), monitor_required=False), ""))
    rc = ltl.main(_cli(tmp_path, **over))
    out = json.loads(capsys.readouterr().out)
    assert rc == 2 and out["status"] == "FAILED" and out["error"]["code"] == code and out["error"]["message"]


# ------------------------------------------------------------------------------------------------------- ELC-02
class ReportingEngine(FakeEngine):
    """A build and a render that write their reports as the real engine does (55 checks there, 3 here): the build
    manifest lists the report with its sha256; the render returns only ``run_dir`` and its manifest lists nothing."""

    def build(self, fixture, out_dir, run_id):
        res = super().build(fixture, out_dir, run_id)
        report = Path(res["run_dir"]) / "validation_report.json"
        report.write_text(json.dumps(
            {"verdict": self.build_verdict, "checks": [{"pass": True}, {"pass": True}, {"pass": False}]}),
            encoding="utf-8")
        manifest = Path(res["manifest_path"])
        body = json.loads(manifest.read_text(encoding="utf-8"))
        body["artifacts"].append({"role": "validation_report", "path": report.name,
                                  "sha256": hashlib.sha256(report.read_bytes()).hexdigest(), "bytes": 1})
        manifest.write_text(json.dumps(body), encoding="utf-8")
        return res

    def render(self, **kw):
        res = super().render(**kw)
        run_dir = Path(res["run_dir"])
        run_dir.mkdir(parents=True)
        (run_dir / "render_report.json").write_text(json.dumps(
            {"run_id": kw["run_id"], "verdict": "PASS", "checks": [{"pass": True}] * 11}), encoding="utf-8")
        (run_dir / "render_manifest.json").write_text(json.dumps(
            {"run_id": kw["run_id"], "verdict": "PASS", "outputs": []}), encoding="utf-8")
        return res


@pytest.mark.parametrize("verdict, status", [("PASS", "COMPLETED"), ("FAIL", "FAILED")])
def test_each_turn_records_the_n_of_m_the_loop_counted(arb, engine_root, tmp_path, verdict, status):      # ELC-02
    engine = ReportingEngine(engine_root, build_verdict=verdict)
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([call("build_room", fixture_path=FIXTURE)]), engine=engine)
    rec = lp.run_session("s1", [BUILD])
    assert rec["status"] == status                          # a failed build still says how many checks failed
    assert rec["turns"][0]["verification"] == [
        {"report": "validation_report.json", "verdict": verdict, "n": 2, "m": 3, "warnings": 0}]


def test_a_manifest_outside_the_engine_runs_is_not_read(arb, engine_root, tmp_path):                       # ELC-02
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    report = outside / "validation_report.json"
    report.write_text(json.dumps({"verdict": "PASS", "checks": [{"pass": True}]}), encoding="utf-8")
    (outside / "run_manifest.json").write_text(json.dumps({"artifacts": [
        {"role": "validation_report", "sha256": hashlib.sha256(report.read_bytes()).hexdigest()}]}), encoding="utf-8")

    class Elsewhere(FakeEngine):
        def build(self, fixture, out_dir, run_id):
            return {**super().build(fixture, out_dir, run_id), "run_dir": str(outside),
                    "manifest_path": str(outside / "run_manifest.json")}
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([call("build_room", fixture_path=FIXTURE)]),
                 engine=Elsewhere(engine_root))
    turn = lp.run_session("s1", [BUILD])["turns"][0]
    assert turn["verification"] == [{"report": "validation_report.json", "verdict": None, "n": None, "m": None,
                                     "warnings": None}]


def test_a_render_turn_is_counted_from_its_run_folder(arb, engine_root, tmp_path):                        # ELC-02
    lp, _ = loop(arb, engine_root, tmp_path, SkpAware(happy_replies()), engine=ReportingEngine(engine_root))
    rec = lp.run_session("s1", [BUILD, RENDER])
    assert rec["status"] == "COMPLETED", rec["error"]
    assert rec["turns"][1]["verification"] == [
        {"report": "render_report.json", "verdict": "PASS", "n": 11, "m": 11, "warnings": 0}]


# ------------------------------------------------------------------------------------------------------- #129-A
def test_each_turn_records_its_artifacts_measured_on_the_real_file(arb, engine_root, tmp_path):
    """#129-A: the manifest's declared sha (the fake's "x") is never trusted; the turn carries the file's own
    sha/bytes, relative to the engine root, and the divergence is named, not corrected in silence."""
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([call("build_room", fixture_path=FIXTURE)]))
    turn = lp.run_session("s1", [BUILD])["turns"][0]
    assert turn["artifacts"] == [{"role": "skp", "path": "runs/s1-t1-build/room.skp",
                                  "sha256": hashlib.sha256(b"skp").hexdigest(), "bytes": 3,
                                  "sha256_mismatch": True, "declared_sha256": "x"}]
    assert "artifacts_error" not in turn


def test_an_artifact_path_escaping_runs_is_recorded_never_followed(arb, engine_root, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("fora", encoding="utf-8")

    class Escaping(FakeEngine):
        def build(self, fixture, out_dir, run_id):
            res = super().build(fixture, out_dir, run_id)
            manifest = Path(res["manifest_path"])
            body = json.loads(manifest.read_text(encoding="utf-8"))
            body["artifacts"] = [{"role": "skp", "path": "room.skp",
                                  "sha256": hashlib.sha256(b"skp").hexdigest(), "bytes": 3},
                                 {"role": "leak", "path": str(secret), "sha256": "y", "bytes": 4},
                                 {"role": "gone", "path": "nope.png", "sha256": "z", "bytes": 1}]
            manifest.write_text(json.dumps(body), encoding="utf-8")
            return res
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([call("build_room", fixture_path=FIXTURE)]),
                 engine=Escaping(engine_root))
    turn = lp.run_session("s1", [BUILD])["turns"][0]
    assert turn["artifacts"][0] == {"role": "skp", "path": "runs/s1-t1-build/room.skp",
                                    "sha256": hashlib.sha256(b"skp").hexdigest(), "bytes": 3}
    assert turn["artifacts"][1]["error"] == "outside_runs" and "sha256" not in turn["artifacts"][1]
    assert turn["artifacts"][2]["error"] == "missing"


def test_an_unreadable_manifest_is_an_error_not_a_confirmed_empty_list(arb, engine_root, tmp_path):
    class Broken(FakeEngine):
        def build(self, fixture, out_dir, run_id):
            res = super().build(fixture, out_dir, run_id)
            Path(res["manifest_path"]).write_text("{quebrado", encoding="utf-8")
            return res
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([call("build_room", fixture_path=FIXTURE)]),
                 engine=Broken(engine_root))
    rec = lp.run_session("s1", [BUILD])
    turn = rec["turns"][0]
    assert turn["artifacts"] == [] and turn["artifacts_error"].startswith("manifest_unreadable:")


def test_an_artifact_that_cannot_be_read_is_recorded_never_a_crash(arb, engine_root, tmp_path, monkeypatch):
    """Review rodada 3: read_bytes failing (vanished/unreadable after is_file) records unreadable:<class> on the
    entry; the turn and the session record survive a successful engine run."""
    lp, _ = loop(arb, engine_root, tmp_path, FakeOllama([call("build_room", fixture_path=FIXTURE)]))
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes",
                        lambda self: (_ for _ in ()).throw(PermissionError("no")) if self.name == "room.skp"
                        else real(self))
    rec = lp.run_session("s1", [BUILD])
    turn = rec["turns"][0]
    assert turn["artifacts"] == [{"role": "skp", "path": "runs/s1-t1-build/room.skp",
                                  "error": "unreadable:PermissionError"}]
