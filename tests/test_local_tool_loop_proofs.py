"""The loop admitted by recorded proof: keys come from keys.json, never a declared number; OOM is reported."""
from __future__ import annotations

import json
import os

import pytest
from test_local_tool_loop import (
    BUILD,
    DIGEST,
    FIXTURE,
    MODEL,
    NUM_CTX,
    RENDER,
    SPEC,
    FakeEngine,
    FakeOllama,
    SkpAware,
    Source,
    call,
    engine_root,  # noqa: F401 - fixture
    happy_replies,
    loop,
)

from agent_runtime.gpu import GpuArbiter
from agent_runtime.gpu.peak import EngineKey, ProbeKey
from agent_runtime.local_tool_loop import LocalOnlyError, Proofs, load_proofs

GPU = Source().read(0).uuid
DRIVER = "610.88"
MODEL_KEY = ProbeKey(model=MODEL, digest=DIGEST, num_ctx=NUM_CTX, workload_sha256="a" * 64, driver=DRIVER,
                     ollama_version="0.40.22", flash_attn=True, kv_cache_type="f16", num_parallel=1, num_batch=1024)
BUILD_KEY = EngineKey(kind="build", sketchup_version="26.0.429", vray_version="", scene_class="single-room",
                      resolution="", render_device="", preset="", gpu_uuid=GPU, driver=DRIVER)
RENDER_KEY = EngineKey(kind="render", sketchup_version="26.0.429", vray_version="72001", scene_class="single-room",
                       resolution="640x400", render_device="gpu_rtx", preset="noise0.1", gpu_uuid=GPU, driver=DRIVER)
PROOFS = Proofs(model=MODEL_KEY, build=BUILD_KEY, render=RENDER_KEY)


class Proven(GpuArbiter):
    """The real admission rules over peaks recorded elsewhere: only these key ids have one."""

    peaks = {MODEL_KEY.id(): 5000.0, BUILD_KEY.id(): 2000.0, RENDER_KEY.id(): 8000.0}

    def _proven(self, db, kid):
        return self.peaks.get(kid)


class Versioned:
    """FakeOllama plus the two calls a model proof is checked with."""

    version_said, digest_said = "0.40.22", DIGEST

    def version(self):
        return {"version": self.version_said}

    def tags(self):
        return {"models": [{"name": MODEL, "digest": self.digest_said}]}


class Ollama(Versioned, FakeOllama):
    pass


class SkpOllama(Versioned, SkpAware):
    pass


@pytest.fixture
def proven(tmp_path):
    return Proven(tmp_path / "p.sqlite", Source(), lease_s=30.0, monitor_required=False, hold_settle_s=0.0)


@pytest.fixture
def gpu_spec(engine_root):  # noqa: F811
    spec = json.loads((engine_root / SPEC).read_text(encoding="utf-8"))
    spec["engine"] = {"kind": "gpu_rtx", "noise_threshold": 0.1}
    (engine_root / SPEC).write_text(json.dumps(spec), encoding="utf-8")
    return engine_root


def run(arb, root, tmp_path, ollama, engine=None, prompts=(BUILD, RENDER), proofs=PROOFS, **kw):
    lp, engine = loop(arb, root, tmp_path, ollama, engine, proofs=proofs, driver_version=lambda: DRIVER, **kw)
    return lp.run_session("s1", list(prompts)), engine


def test_every_lease_is_admitted_by_the_recorded_proof_of_its_key(proven, gpu_spec, tmp_path):
    rec, _ = run(proven, gpu_spec, tmp_path, SkpOllama(happy_replies()))
    assert rec["status"] == "COMPLETED", rec["error"]
    assert [lease["proof_key"] for lease in rec["leases"]] == [
        MODEL_KEY.id(), BUILD_KEY.id(), MODEL_KEY.id(), RENDER_KEY.id()]


def test_without_a_proof_key_the_real_arbiter_refuses(proven, gpu_spec, tmp_path):
    rec, engine = run(proven, gpu_spec, tmp_path, Ollama([]), proofs=Proofs())
    assert rec["error"]["code"] == "GPU_REFUSED" and "not proven" in rec["error"]["message"]


@pytest.mark.parametrize("change", ["digest", "version", "driver", "num_ctx", "model"])
def test_a_model_key_of_another_setup_stops_before_any_lease(proven, gpu_spec, tmp_path, change):
    ollama = Ollama([])
    if change == "digest":
        ollama.digest_said = "f" * 64
    if change == "version":
        ollama.version_said = "0.41.0"
    fields = {"driver": {"driver": "999.0"}, "num_ctx": {"num_ctx": NUM_CTX * 2}, "model": {"model": "other:8b"}}
    key = ProbeKey(**{**MODEL_KEY.__dict__, **fields.get(change, {})})
    rec, _ = run(proven, gpu_spec, tmp_path, ollama, proofs=Proofs(model=key))
    assert rec["error"]["code"] == "PROOF_MISMATCH" and rec["leases"] == []


def test_a_build_key_of_another_driver_stops_before_any_lease(proven, gpu_spec, tmp_path):
    key = EngineKey(**{**BUILD_KEY.__dict__, "driver": "999.0"})
    rec, engine = run(proven, gpu_spec, tmp_path, Ollama([]), proofs=Proofs(model=MODEL_KEY, build=key))
    assert rec["error"]["code"] == "PROOF_MISMATCH" and rec["leases"] == []


def test_a_gpu_render_key_never_covers_a_cpu_render(proven, engine_root, tmp_path):  # noqa: F811
    rec, engine = run(proven, engine_root, tmp_path, SkpOllama(happy_replies()))
    assert rec["error"]["code"] == "PROOF_MISMATCH" and not [n for n, _ in engine.calls if n == "render"]


def test_a_load_with_other_server_settings_than_the_key_stops_the_session(proven, gpu_spec, tmp_path):
    log = tmp_path / "server.log"
    log.write_text("old\n", encoding="utf-8")

    class Loads(Ollama):
        def chat(self, payload):
            with log.open("a", encoding="utf-8") as f:
                f.write('msg="starting llama-server"\nn_seq_max     = 1\nllama_context: n_ctx         = %d\n'
                        "llama_context: n_batch       = 512\nK (f16)\nFlash Attention enabled\n" % NUM_CTX)
            return super().chat(payload)

    rec, engine = run(proven, gpu_spec, tmp_path, Loads([call("build_room", fixture_path=FIXTURE)]),
                      prompts=[BUILD], server_log=log)
    assert rec["error"]["code"] == "PROOF_MISMATCH" and "num_batch" in rec["error"]["message"]
    assert not [n for n, _ in engine.calls if n == "build"]


def test_an_ollama_out_of_memory_is_reported_and_the_workload_cools_off(proven, gpu_spec, tmp_path):
    ollama = Ollama([], chat_error=LocalOnlyError("OLLAMA_UNAVAILABLE", "HTTP 500: cudaMalloc: out of memory"))
    rec, _ = run(proven, gpu_spec, tmp_path, ollama, prompts=[BUILD])
    assert rec["error"]["code"] == "GPU_OOM"
    assert rec["oom"] == [{"workload": "ollama", "cool_off_s": 30.0}]
    refused = proven.request("x", "ollama", 6000.0, os.getpid(), proof=MODEL_KEY)
    assert not refused.granted and "OOM" in refused.detail


def test_an_engine_out_of_memory_in_the_render_log_is_reported(proven, gpu_spec, tmp_path):
    class Oom(FakeEngine):
        def render(self, **kw):
            log = self.root / "runs" / kw["run_id"] / "renders" / "a.vray.log"
            log.parent.mkdir(parents=True)
            log.write_text("error: Failed to allocate 512 MB\n", encoding="utf-8")
            return {"status": "ERROR", "verdict": "FAIL"}

    rec, _ = run(proven, gpu_spec, tmp_path, SkpOllama(happy_replies()), Oom(gpu_spec))
    assert rec["error"]["code"] == "GPU_OOM" and rec["oom"][0]["workload"] == "vray"


def test_a_failure_that_is_not_memory_reports_no_oom(proven, gpu_spec, tmp_path):
    rec, _ = run(proven, gpu_spec, tmp_path, Ollama([call("build_room", fixture_path=FIXTURE)]),
                 FakeEngine(gpu_spec, build_verdict="FAIL"), prompts=[BUILD])
    assert rec["error"]["code"] == "ENGINE_FAILED" and rec["oom"] == []


def keys_file(tmp_path, *keys, lie=False, name="keys.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"keys": [{"key": k.__dict__, "key_id": ("0" * 64) if lie else k.id()} for k in keys]}),
                    encoding="utf-8")
    return path


def test_proofs_are_read_from_keys_json_by_id(tmp_path):
    a, b = keys_file(tmp_path, MODEL_KEY), keys_file(tmp_path, BUILD_KEY, RENDER_KEY, name="engine.json")
    assert load_proofs([a, b], model=MODEL_KEY.id(), build=BUILD_KEY.id(), render=RENDER_KEY.id()) == PROOFS
    assert load_proofs([a]) == Proofs()


@pytest.mark.parametrize("bad", ["missing", "wrong_id", "wrong_kind"])
def test_a_key_that_cannot_be_read_as_asked_is_refused(tmp_path, bad):
    path = keys_file(tmp_path, MODEL_KEY, BUILD_KEY, lie=bad == "wrong_id")
    ask = {"missing": {"render": RENDER_KEY.id()}, "wrong_id": {"model": "0" * 64},
           "wrong_kind": {"render": BUILD_KEY.id()}}[bad]
    with pytest.raises(ValueError):
        load_proofs([path], **ask)


def test_a_run_made_with_another_sketchup_than_the_key_stops_the_session(proven, gpu_spec, tmp_path):
    class Newer(FakeEngine):
        def build(self, fixture, out_dir, run_id):
            res = super().build(fixture, out_dir, run_id)
            path = self.root / "runs" / run_id / "run_manifest.json"
            body = json.loads(path.read_text(encoding="utf-8"))
            path.write_text(json.dumps({**body, "sketchup": {"version": "27.0.1"}}), encoding="utf-8")
            return res

    rec, _ = run(proven, gpu_spec, tmp_path, Ollama([call("build_room", fixture_path=FIXTURE)]), Newer(gpu_spec),
                 prompts=[BUILD])
    assert rec["error"]["code"] == "PROOF_MISMATCH" and "27.0.1" in rec["error"]["message"]
