"""Local tool loop: a local model (Ollama, loopback only) chooses one of the engine's tools; the runtime runs the
engine's CLI. LOCAL_ONLY by construction, with no fallback anywhere.

One turn = one user prompt:

1. under a GPU lease (workload ``ollama``) the model gets the prompt and the engine's ``build_room``/``render_room``
   definitions (emitted by the engine, pinned by their sha256) with an explicit ``num_ctx``;
   ``/api/ps`` must show the model loaded with exactly that context;
2. the model is unloaded (``keep_alive 0``) on every path and the unload is confirmed on ``/api/ps`` before the
   lease is released; an unconfirmed unload stops the session;
3. the tool call is validated against this runtime's allowlist (fixture paths, render spec and cameras per fixture,
   a ``.skp`` only from a build of this session). Paths, run names, the slot and ``requested_by`` are the
   driver's, never the model's;
4. under a second lease (``sketchup`` for a build, ``vray`` for a render) the engine CLI runs as a subprocess,
   through its model channel (``--via tool-cli`` / request mode), with cloud provider variables removed from its
   environment.

A lease is admitted by the recorded proof of its key (GPU-R06/R17): ``Proofs`` holds the model's ``ProbeKey`` and
the build's and render's ``EngineKey``, read from ``keys.json``; no peak is ever declared. Before any lease the
keys are compared with this machine (model, digest, ``num_ctx``, workload hash, Ollama and driver versions); a
render key also with the render spec and each asked camera's resolution; after a run with the server settings in Ollama's ``server.log`` and the SketchUp/V-Ray
versions in the manifest. A difference ends the session (``PROOF_MISMATCH``). An out-of-memory is reported to the
arbiter (``report_oom``: cool-off and revocation of the proof) and ends the session (``GPU_OOM``).

Every failure is a ``LocalOnlyError`` with a code; a session that fails stops and is recorded. Nothing retries
the model, switches model or provider, or calls anything but the loopback endpoint and the engine CLI. The record
(``p2s.local_tool_loop.v1``) carries the model digest, ``num_ctx``, the tools' sha256, the fixture, each lease and
each unload, and per turn the run's ``artifacts`` as its manifest lists them, each checked against the real file
inside the engine's ``runs/`` (a divergence is recorded, never corrected in silence). Visual verdicts are never
made here (``PENDING_HUMAN``).

Declared limits: a timed-out engine subprocess is killed, but a SketchUp it started is not (the engine closes its
own PID; this module never ends a process it did not start). The lease sizes are what the caller declares in
``LeasePlan`` with their ``basis``; nothing here measures them, and the arbiter refuses one below the proven peak
of its key plus its margin. ``scene_class`` of an engine key is not checked against the fixture, and a model that
was already resident has the server settings of its load unchecked.
"""
from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from urllib.parse import urlsplit

from .agents.tools import _SECRET_ENV, Bounded, run_bounded, scrubbed_env
from .durable_file import write_durable
from .gpu import GpuArbiter, GpuRefused, SlotHandle, gpu_slot
from .gpu.peak import EngineKey, ProbeKey
from .gpu_engine_probe import OUT_OF_MEMORY as ENGINE_OOM
from .gpu_job import lease_span_id
from .gpu_probe import OUT_OF_MEMORY as MODEL_OOM
from .gpu_probe import _mismatch, loaded_config, nvidia_driver
from .gpu_probe_keys import loop_prompt, tools_workload_bytes
from .run_counts import MANIFEST, verification

SCHEMA = "p2s.local_tool_loop.v1"
TOOLS = ("build_room", "render_room")
DEFAULT_PORT = 11434
MAX_CAMERAS = 2
_ID = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
# the engine subprocess gets agents.tools' allowlist (system variables only, never credential-shaped) plus what the
# engine, SketchUp and V-Ray read: P2S_* (P2S_VRAY_EXE), VRAY*/SKETCHUP* (licence, paths), CUDA_*/NVIDIA_* and the
# Windows identity variables. Everything else (provider keys, proxies, OLLAMA_HOST, PYTHONPATH, GH_TOKEN...) is dropped.
_ENGINE_ENV = re.compile(r"^(P2S_|VRAY|SKETCHUP|CUDA_|NVIDIA_)|^(ALLUSERSPROFILE|USERNAME|USERDOMAIN|COMPUTERNAME|"
                         r"PUBLIC|PROCESSOR_IDENTIFIER|PROCESSOR_LEVEL|PROCESSOR_REVISION)$", re.IGNORECASE)
_BUILD_KEYS = frozenset({"fixture_path"})
_RENDER_KEYS = frozenset({"render_spec", "skp", "cameras"})
_DRIVER_KEYS = frozenset({"out_dir", "run_id", "slot", "request_id", "parent_run_id", "requested_by"})
SYSTEM = ("Você opera o motor Plan2Space. Para cada pedido, chame exatamente UMA ferramenta, com os argumentos "
          "escritos no pedido. Não invente caminhos nem câmeras.")


class LocalOnlyError(Exception):
    def __init__(self, code: str, message: str, *, oom: bool = False):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.oom = oom or code == "GPU_OOM"      # reported to the arbiter, whatever the code says


# ------------------------------------------------------------------------------------------------ guards
def check_endpoint(url: str) -> tuple[str, int]:
    """``http://`` on a LITERAL loopback IP (127.0.0.0/8 or ::1), with no user, path, query or fragment. A name such
    as ``localhost`` is refused: it goes through the resolver (hosts file, DNS), which this module does not trust."""
    parts = urlsplit(url)
    try:
        port = parts.port or DEFAULT_PORT
        ip = ipaddress.ip_address(parts.hostname or "")
    except ValueError as exc:
        raise LocalOnlyError("NON_LOOPBACK_ENDPOINT", f"only a literal loopback IP: {url!r}") from exc
    if (parts.scheme != "http" or parts.username is not None or parts.password is not None or not ip.is_loopback
            or parts.path not in ("", "/") or parts.query or parts.fragment):
        raise LocalOnlyError("NON_LOOPBACK_ENDPOINT", f"only http on a loopback IP with no path: {url!r}")
    return str(ip), port


def check_model_name(name: str) -> None:
    """Ollama cloud models are named ``<model>:cloud`` or ``<model>:<size>-cloud``; they never run here."""
    low = (name or "").strip().lower()
    tag = low.rsplit(":", 1)[1] if ":" in low else ""
    if not low or tag == "cloud" or tag.endswith("-cloud") or low.endswith("-cloud"):
        raise LocalOnlyError("CLOUD_MODEL_REFUSED", f"{name!r} is not a local model")
    if not tag:
        # /api/ps names a model with its tag; without one, "not in /api/ps" could never be told from "unloaded"
        raise ValueError(f"model {name!r} needs an explicit tag (e.g. {name}:latest)")


# ------------------------------------------------------------------------------------------------ plans
@dataclass(frozen=True)
class FixturePlan:
    """A fixture the model may build, with the render spec and the cameras it may render (engine-relative paths)."""
    ref: str
    fixture_path: str
    render_spec: str | None
    cameras: tuple[str, ...]

    def as_dict(self) -> dict:
        return {"ref": self.ref, "fixture_path": self.fixture_path, "render_spec": self.render_spec,
                "cameras": list(self.cameras)}


@dataclass(frozen=True)
class LeasePlan:
    """VRAM asked of the arbiter per workload, and where those numbers come from (recorded as given).

    There is deliberately no way to declare a peak proven here (GPU-R06): a number typed by the caller is not proof,
    so every lease is asked as unproven and the arbiter decides. ``basis`` says what backs the numbers (which fixture
    was measured, or that they are an estimate); nothing here checks it."""
    ollama_mib: float
    build_mib: float
    render_mib: float
    basis: str

    def __post_init__(self) -> None:
        for name in ("ollama_mib", "build_mib", "render_mib"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be a positive number")
        if not (self.basis or "").strip():
            raise ValueError("basis must say where the lease sizes come from (measured fixture, estimate...)")


@dataclass(frozen=True)
class Proofs:
    """The keys whose recorded peaks admit the leases. A missing one leaves that lease unproven: the arbiter refuses."""
    model: ProbeKey | None = None
    build: EngineKey | None = None
    render: EngineKey | None = None


def load_proofs(files: Sequence[Path], *, model: str | None = None, build: str | None = None,
                render: str | None = None) -> Proofs:
    """The keys named by id, out of the ``keys.json`` files of the probe drivers. ``ValueError`` when an id is not
    there, is not the id of its own fields, or names a key of another kind."""
    entries: dict[str, dict] = {}
    for path in files:
        try:
            for e in json.loads(Path(path).read_text(encoding="utf-8"))["keys"]:
                entries[e["key_id"]] = e["key"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"{path} is not a keys.json: {exc!r}") from exc

    def key(kid: str | None, what: str):
        if kid is None:
            return None
        if kid not in entries:
            raise ValueError(f"no key {kid[:12]} for {what} in the keys files")
        try:
            found = ProbeKey(**entries[kid]) if what == "model" else EngineKey(**entries[kid])
        except TypeError as exc:
            raise ValueError(f"key {kid[:12]} is not a {what} key: {exc}") from exc
        if found.id() != kid or (what != "model" and found.kind != what):
            raise ValueError(f"key {kid[:12]} is not the {what} key it was asked as")
        return found

    return Proofs(key(model, "model"), key(build, "build"), key(render, "render"))


def _norm(rel: str) -> str:
    return str(PurePosixPath(str(rel).replace("\\", "/")))


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


# ------------------------------------------------------------------------------------------------ Ollama
class OllamaHttp:
    """Ollama over ``http.client`` to a loopback address: no proxy is ever consulted and no redirect followed."""

    def __init__(self, base_url: str, *, timeout_s: float = 30.0, chat_timeout_s: float = 600.0):
        self.host, self.port = check_endpoint(base_url)
        self.endpoint = f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"
        self._timeout = timeout_s
        self._chat_timeout = chat_timeout_s

    def _call(self, method: str, path: str, body: dict | None, timeout: float) -> dict:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            data = None if body is None else json.dumps(body).encode("utf-8")
            conn.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                body_text = raw.decode("utf-8", errors="replace").strip()
                why, sign = body_text[:300], MODEL_OOM.search(body_text)
                if sign and sign.group(0) not in why:       # the sign of an OOM must survive the cut
                    why = f"{why} ... {sign.group(0)}"
                raise LocalOnlyError("OLLAMA_UNAVAILABLE", f"{method} {path} answered HTTP {resp.status}: {why}")
            return json.loads(raw.decode("utf-8")) if raw.strip() else {}
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise LocalOnlyError("OLLAMA_UNAVAILABLE", f"{method} {path}: {exc.__class__.__name__}: {exc}") from exc
        finally:
            conn.close()

    def show(self, model: str) -> dict:
        return self._call("POST", "/api/show", {"model": model}, self._timeout)

    def chat(self, payload: dict) -> dict:
        return self._call("POST", "/api/chat", payload, self._chat_timeout)

    def tags(self) -> dict:
        return self._call("GET", "/api/tags", None, self._timeout)

    def version(self) -> dict:
        return self._call("GET", "/api/version", None, self._timeout)

    def ps(self) -> dict:
        return self._call("GET", "/api/ps", None, self._timeout)

    def unload(self, model: str) -> None:
        self._call("POST", "/api/generate", {"model": model, "keep_alive": 0}, self._timeout)


# ------------------------------------------------------------------------------------------------ engine
class EngineCli:
    """The engine's entry points as subprocesses (no import of the engine): ``p2s_engine.tool_definitions``,
    ``p2s_engine.run`` and ``p2s_engine.render``. Each prints one JSON document; that document is the answer."""

    def __init__(self, engine_root: Path, *, python: str | None = None,
                 runner: Callable[..., subprocess.CompletedProcess] | None = None,
                 environ: Mapping[str, str] | None = None, tools_timeout_s: float = 120.0,
                 build_timeout_s: float = 1800.0, render_timeout_s: float = 3600.0):
        self.root = Path(engine_root)
        default = self.root / ".venv" / "Scripts" / "python.exe"
        self.python = python or str(default)
        self._run = runner or run_engine
        self._environ = os.environ if environ is None else environ
        self._timeouts = {"tools": tools_timeout_s, "build": build_timeout_s, "render": render_timeout_s}
        self.env_removed = 0

    def _env(self) -> dict[str, str]:
        env = scrubbed_env(source=self._environ)
        env.update({k: v for k, v in self._environ.items() if _ENGINE_ENV.search(k) and not _SECRET_ENV.search(k)})
        self.env_removed = sum(1 for k in self._environ if k not in env)
        return env

    def _invoke(self, kind: str, argv: list[str]) -> dict:
        try:
            done = self._run(argv, cwd=self.root, env=self._env(), timeout=self._timeouts[kind])
        except (OSError, subprocess.SubprocessError) as exc:
            raise LocalOnlyError("ENGINE_FAILED", f"{kind} did not start: {exc.__class__.__name__}") from exc
        if done.kill_failed:
            # Something the engine started may still hold the GPU. The lease is NOT handed on as free: the arbiter
            # keeps the GPU on hold after the release until the VRAM is back near its pre-job level (GPU-R14), so a
            # surviving SketchUp/V-Ray blocks the next admission instead of sharing the card with it.
            raise LocalOnlyError("ENGINE_KILL_FAILED", f"{kind} timed out or was stopped and its process tree could "
                                                       "not be confirmed dead")
        if done.timed_out:
            raise LocalOnlyError("ENGINE_TIMEOUT", f"{kind} took more than {self._timeouts[kind]:.0f} s; its process "
                                                   "tree was killed")
        try:
            doc = json.loads(done.stdout)
        except ValueError as exc:
            if ENGINE_OOM.search(f"{done.stdout}\n{done.stderr}"):
                raise LocalOnlyError("GPU_OOM", f"{kind} ran out of memory (exit {done.exit_code})") from exc
            raise LocalOnlyError("ENGINE_FAILED", f"{kind} printed no JSON (exit {done.exit_code})") from exc
        if not isinstance(doc, dict):
            raise LocalOnlyError("ENGINE_FAILED", f"{kind} printed {type(doc).__name__}, not an object")
        return doc

    def tools(self, names: Sequence[str]) -> dict:
        return self._invoke("tools", [self.python, "-m", "p2s_engine.tool_definitions", "--format", "ollama",
                                      "--tools", *names])

    def build(self, fixture: str, out_dir: str, run_id: str) -> dict:
        return self._invoke("build", [self.python, "-m", "p2s_engine.run", fixture, "--out-dir", out_dir,
                                      "--run-id", run_id, "--via", "tool-cli"])

    def render(self, *, render_spec: str, skp: str, out_dir: str, run_id: str, cameras: list[str], slot: str,
               parent_run_id: str, requested_by: dict) -> dict:
        return self._invoke("render", [self.python, "-m", "p2s_engine.render", render_spec, skp, "--out-dir", out_dir,
                                       "--run-id", run_id, "--cameras", *cameras, "--slot", slot,
                                       "--parent-run-id", parent_run_id,
                                       "--requested-by-json", json.dumps(requested_by, sort_keys=True)])


def run_engine(argv: list[str], *, cwd: Path, env: dict[str, str], timeout: float) -> Bounded:
    """One engine subprocess, no shell, through ``agents.tools.run_bounded``: on timeout the WHOLE process tree is
    killed and the pipes are read with a bounded grace, so this returns in at most ``timeout`` + ~15 s even when a
    grandchild (a SketchUp or V-Ray) survives and holds the pipes. Such a survivor comes back as ``kill_failed``,
    never as a hang that would keep the GPU lease alive by heartbeat. Every process ended here was started by this
    call."""
    return run_bounded(argv, cwd, timeout, env=env)


def tools_digest(tools: list[dict]) -> str:
    """The engine's own digest rule (``p2s_engine.tool_definitions``): sha256 of the sorted-key JSON."""
    import hashlib
    return hashlib.sha256(json.dumps(tools, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------ the loop
class LocalToolLoop:
    def __init__(self, *, arbiter: GpuArbiter, ollama: Any, engine: Any, engine_root: Path, model: str, num_ctx: int,
                 fixtures: Sequence[FixturePlan], leases: LeasePlan, record_dir: Path, owner: str,
                 tools_sha256: str | None = None, gpu_wait_s: float = 900.0, heartbeat_s: float | None = None,
                 unload_poll_s: float = 0.5, unload_timeout_s: float = 30.0,
                 sleep: Callable[[float], None] = time.sleep, monotonic: Callable[[], float] = time.monotonic,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc), proofs: Proofs = Proofs(),
                 driver_version: Callable[[], str] = nvidia_driver, server_log: Path | None = None):
        check_model_name(model)
        if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx <= 0:
            raise ValueError(f"num_ctx must be a positive integer, got {num_ctx!r}")
        self.arbiter, self.ollama, self.engine = arbiter, ollama, engine
        self.root = Path(engine_root)
        self.model, self.num_ctx, self.leases, self.owner = model, num_ctx, leases, owner
        self.record_dir = Path(record_dir)
        self.tools_pin = tools_sha256
        self.gpu_wait_s, self.unload_poll_s, self.unload_timeout_s = gpu_wait_s, unload_poll_s, unload_timeout_s
        self.heartbeat_s = heartbeat_s if heartbeat_s is not None else arbiter.lease_seconds / 3
        self._sleep, self._mono, self._now = sleep, monotonic, now
        self.proofs, self._driver_version = proofs, driver_version
        self.server_log = None if server_log is None else Path(server_log)
        self.fixtures = {_norm(f.fixture_path): self._check_fixture(f) for f in fixtures}
        if not self.fixtures:
            raise ValueError("at least one fixture plan")

    def _check_fixture(self, f: FixturePlan) -> FixturePlan:
        path = self.root / f.fixture_path
        roots = (self.root / "tests" / "fixtures", self.root / "runs")
        if not any(_inside(path, r) for r in roots) or not path.is_file():
            raise ValueError(f"fixture {f.ref}: {f.fixture_path} is missing or outside the engine's fixture roots")
        if f.render_spec is not None:
            spec = self.root / f.render_spec
            if not _inside(spec, self.root / "tests" / "fixtures" / "render") or not spec.is_file():
                raise ValueError(f"fixture {f.ref}: render spec {f.render_spec} is missing or outside the render roots")
            names = {c.get("name") for c in json.loads(spec.read_text(encoding="utf-8")).get("cameras") or []
                     if isinstance(c, dict)}
            missing = sorted(set(f.cameras) - names)
            if missing or not f.cameras:
                raise ValueError(f"fixture {f.ref}: cameras {missing or '(none)'} are not in {f.render_spec}")
        return f

    # -------------------------------------------------------------------------------------------- GPU
    @contextmanager
    def _lease(self, rec: dict, workload: str, mib: float,
               proof: ProbeKey | EngineKey | None) -> Iterator[SlotHandle]:
        t0 = self._mono()
        while True:
            stack = ExitStack()
            try:
                slot = stack.enter_context(gpu_slot(self.arbiter, self.owner, workload, mib, proof=proof,
                                                    heartbeat_s=self.heartbeat_s))
                break
            except GpuRefused as exc:
                waited = self._mono() - t0
                if exc.retry_after_s is None:
                    raise LocalOnlyError("GPU_REFUSED", f"{workload}: {exc}") from exc
                if waited >= self.gpu_wait_s:
                    raise LocalOnlyError("GPU_WAIT_EXCEEDED", f"{workload}: waited {waited:.0f} s: {exc}") from exc
                self._sleep(min(max(exc.retry_after_s, 1.0), 30.0, self.gpu_wait_s - waited))
        lease = slot.lease
        entry = {"workload": workload, "vram_mib": mib, "gpu_uuid": lease.gpu_uuid, "token": lease.token,
                 "proof_key": None if proof is None else proof.id(), "waited_s": round(self._mono() - t0, 3),
                 "lost": False}
        rec["leases"].append(entry)
        try:
            with stack:
                try:
                    yield slot
                except LocalOnlyError as exc:
                    if exc.oom:
                        rec["oom"].append({"workload": workload, "cool_off_s": self.arbiter.report_oom(workload)})
                    raise
                entry["lost"] = slot.lost or not slot.still_valid()     # fencing AFTER the work too: lost or taken over
        finally:
            done = slot.released        # what the release measured; the GPU stays on hold until the VRAM is back
            entry["release"] = (None if done is None else
                                {"released": done.released, "vram_recovered": done.vram_recovered})

    @staticmethod
    def _fence(slot: SlotHandle, what: str) -> None:
        if not slot.still_valid():
            raise LocalOnlyError("LEASE_LOST", f"the GPU lease is no longer valid before {what}")

    # -------------------------------------------------------------------------------------------- proofs
    def _check_proofs(self, rec: dict, tools: list[dict]) -> None:
        """Before any lease: a key of another setup proves nothing about this one."""
        p = self.proofs
        keys = [k for k in (p.model, p.build, p.render) if k is not None]
        if not keys:
            return
        try:
            driver = self._driver_version()
        except (OSError, subprocess.SubprocessError) as exc:
            raise LocalOnlyError("PROOF_MISMATCH", f"the driver version cannot be read: {exc}") from exc
        wrong = [f"{k.model}: driver is {driver}, the key says {k.driver}" for k in keys if k.driver != driver]
        if key := p.model:
            version = (self._ollama(rec, self.ollama.version) or {}).get("version")
            tags = (self._ollama(rec, self.ollama.tags) or {}).get("models") or []
            if (key.model, key.num_ctx) != (self.model, self.num_ctx):
                wrong.append(f"the model key is of {key.model} at {key.num_ctx}, the session is {self.model} "
                             f"at {self.num_ctx}")
            asked = hashlib.sha256(tools_workload_bytes(SYSTEM, tools, loop_prompt())).hexdigest()
            if key.workload_sha256 != asked:
                wrong.append("the model key is of another workload than this loop with these tools")
            if version != key.ollama_version:
                wrong.append(f"Ollama is {version}, the key says {key.ollama_version}")
            if not any(m.get("name") == self.model and m.get("digest") == key.digest for m in tags):
                wrong.append(f"{self.model} is not installed with the digest of the key")
            if self.server_log is not None and not self.server_log.is_file():
                wrong.append(f"server.log not found at {self.server_log}: the load cannot be checked")
        if wrong:
            raise LocalOnlyError("PROOF_MISMATCH", "; ".join(wrong))

    def _check_load(self, offset: int, resident: bool) -> None:
        """The load made since ``offset``, against the model key, by the probe's own rule. Only a model that was
        already resident may leave no load line."""
        with open(self.server_log, "rb") as f:
            f.seek(offset)
            text = f.read().decode("utf-8", errors="replace")
        if resident and not loaded_config(text)[0]:
            return
        if wrong := _mismatch(self.proofs.model, text):
            raise LocalOnlyError("PROOF_MISMATCH", "the load differs from the model key: " + wrong)

    def _check_render_key(self, plan: FixturePlan, cameras: list[str]) -> None:
        key = self.proofs.render
        if key is None:
            return
        spec = json.loads((self.root / plan.render_spec).read_text(encoding="utf-8"))
        own = {c.get("name"): c.get("image") for c in spec.get("cameras") or []}
        for name in cameras:                    # the engine's rule: a camera's own image, else the spec's
            image = own.get(name) or spec.get("image") or {}
            size = f"{image.get('width')}x{image.get('height')}"
            if size != key.resolution:
                raise LocalOnlyError("PROOF_MISMATCH", f"camera {name} renders {size}, the render key is of "
                                                       f"{key.resolution}")
        engine = spec.get("engine") or {}
        device, preset = engine.get("kind") or "cpu", f"noise{engine.get('noise_threshold')}"
        if device != key.render_device or (device == "gpu_rtx" and preset != key.preset):
            raise LocalOnlyError("PROOF_MISMATCH", f"{plan.render_spec} renders on {device} ({preset}), the render "
                                                   f"key is of {key.render_device} ({key.preset})")

    def _check_versions(self, kind: str, res: dict) -> None:
        """What the run's manifest says it used, against the engine key; a manifest without it is left as it is."""
        key = self.proofs.build if kind == "build" else self.proofs.render
        run_dir = res.get("run_dir")
        if key is None or not isinstance(run_dir, str) or not _inside(Path(run_dir), self.root / "runs"):
            return
        try:
            doc = json.loads((Path(run_dir) / MANIFEST[kind]).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        info = doc.get("sketchup" if kind == "build" else "export") or {}
        used = {"sketchup_version": info.get("version" if kind == "build" else "sketchup_version"),
                "vray_version": info.get("vray_version") if kind == "render" else None}
        wrong = [f"{f}: key {getattr(key, f)}, run {v}" for f, v in used.items()
                 if v is not None and str(v) != str(getattr(key, f))]
        if wrong:
            raise LocalOnlyError("PROOF_MISMATCH", f"{kind}: " + "; ".join(wrong))

    def _engine(self, kind: str, run_id: str, call: Callable[[], dict]) -> dict:
        """One engine run; a failed one that ran out of memory, by its answer or its V-Ray logs, is ``GPU_OOM``."""
        renders = self.root / "runs" / run_id / "renders"
        try:
            res = call()
        except LocalOnlyError as exc:
            if not exc.oom and self._oom_in("", renders):
                if exc.code == "ENGINE_KILL_FAILED":        # keeps its code: something may still hold the GPU
                    raise LocalOnlyError(exc.code, exc.message, oom=True) from exc
                raise LocalOnlyError("GPU_OOM", f"{kind} ran out of memory ({exc.code})") from exc
            raise
        if (res.get("status") != "OK" or res.get("verdict") != "PASS") and self._oom_in(json.dumps(res), renders):
            raise LocalOnlyError("GPU_OOM", f"{kind} ran out of memory")
        return res

    @staticmethod
    def _oom_in(answer: str, renders: Path) -> bool:
        texts = [answer, *(p.read_text(encoding="utf-8", errors="replace") for p in renders.glob("*.vray.log"))]
        return any(ENGINE_OOM.search(t) for t in texts)

    # -------------------------------------------------------------------------------------------- Ollama
    def _ollama(self, rec: dict, fn: Callable[..., Any], *args: Any) -> Any:
        endpoint = getattr(self.ollama, "endpoint", "?")
        if endpoint not in rec["endpoints_called"]:
            rec["endpoints_called"].append(endpoint)
        try:
            return fn(*args)
        except LocalOnlyError:
            raise
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise LocalOnlyError("OLLAMA_UNAVAILABLE", f"{exc.__class__.__name__}: {exc}") from exc

    def _loaded(self, rec: dict) -> dict | None:
        for m in (self._ollama(rec, self.ollama.ps) or {}).get("models") or []:
            if self.model in (m.get("name"), m.get("model")):
                return m
        return None

    def _unload(self, rec: dict) -> dict:
        out = {"model": self.model, "requested": False, "confirmed": False, "polls": 0}
        try:
            self._ollama(rec, self.ollama.unload, self.model)
            out["requested"] = True
        except LocalOnlyError:
            pass
        t0 = self._mono()
        while True:
            out["polls"] += 1
            try:
                if self._loaded(rec) is None:
                    out["confirmed"] = True
                    break
            except LocalOnlyError:
                pass
            if self._mono() - t0 >= self.unload_timeout_s:
                break
            self._sleep(self.unload_poll_s)
        return out

    def _ask(self, rec: dict, tools: list[dict], prompt: str) -> dict:
        with self._lease(rec, "ollama", self.leases.ollama_mib, self.proofs.model) as slot:
            self._fence(slot, "loading the model")
            checked_log = self.proofs.model is not None and self.server_log is not None
            offset = self.server_log.stat().st_size if checked_log else 0
            resident = checked_log and self._loaded(rec) is not None
            try:
                reply = self._ollama(rec, self.ollama.chat, {
                    "model": self.model, "stream": False, "tools": tools, "options": {"num_ctx": self.num_ctx},
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
                loaded = self._loaded(rec)
                if loaded is None:
                    raise LocalOnlyError("MODEL_NOT_LOADED", f"{self.model} is not in /api/ps after the chat")
                ctx = loaded.get("context_length")
                if ctx != self.num_ctx:
                    raise LocalOnlyError("CONTEXT_MISMATCH", f"asked num_ctx {self.num_ctx}, /api/ps shows {ctx}")
                rec["model"].update(digest=loaded.get("digest"), context_length=ctx)
                if self.proofs.model is not None and loaded.get("digest") != self.proofs.model.digest:
                    raise LocalOnlyError("PROOF_MISMATCH", f"{self.model} is loaded with another digest than the key's")
                if checked_log:
                    self._check_load(offset, resident)
                if slot.lost:
                    raise LocalOnlyError("LEASE_LOST", "the GPU lease was lost during the chat")
            except LocalOnlyError as exc:
                if exc.code == "OLLAMA_UNAVAILABLE" and MODEL_OOM.search(exc.message):
                    raise LocalOnlyError("GPU_OOM", f"the model ran out of memory: {exc.message}") from exc
                raise
            finally:
                unload = self._unload(rec)
                rec["unloads"].append(unload)
            if not unload["confirmed"]:
                raise LocalOnlyError("UNLOAD_NOT_CONFIRMED", f"{self.model} still in /api/ps after keep_alive 0")
        self.arbiter.clear_oom("ollama")
        return (reply or {}).get("message") or {}

    # -------------------------------------------------------------------------------------------- tool call
    @staticmethod
    def _tool_call(message: dict) -> tuple[str, dict]:
        calls = message.get("tool_calls") or []
        if not calls:
            raise LocalOnlyError("NO_TOOL_CALL", "the model answered without calling a tool")
        if len(calls) > 1:
            raise LocalOnlyError("MULTIPLE_TOOL_CALLS", f"{len(calls)} tool calls; exactly one is accepted")
        fn = calls[0].get("function") or {}
        name, args = fn.get("name"), fn.get("arguments")
        if name not in TOOLS:
            raise LocalOnlyError("UNKNOWN_TOOL", f"{name!r} is not one of {list(TOOLS)}")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError as exc:
                raise LocalOnlyError("INVALID_ARGUMENTS", "arguments are not JSON") from exc
        if not isinstance(args, dict):
            raise LocalOnlyError("INVALID_ARGUMENTS", "arguments are not an object")
        return name, args

    @staticmethod
    def _split(args: dict, allowed: frozenset[str]) -> list[str]:
        extra = sorted(set(args) - allowed - _DRIVER_KEYS)
        if extra:
            raise LocalOnlyError("ARGUMENT_NOT_ALLOWED", f"arguments not accepted here: {extra}")
        return sorted(set(args) & _DRIVER_KEYS)

    def _build_plan(self, args: dict) -> FixturePlan:
        fixture = args.get("fixture_path")
        if not isinstance(fixture, str) or not fixture:
            raise LocalOnlyError("INVALID_ARGUMENTS", "fixture_path is required")
        plan = self.fixtures.get(_norm(fixture))
        if plan is None:
            raise LocalOnlyError("FIXTURE_NOT_ALLOWED", f"{fixture!r} is not an allowed fixture")
        return plan

    def _render_plan(self, args: dict, builds: dict[str, dict]) -> tuple[dict, list[str]]:
        skp = args.get("skp")
        if not isinstance(skp, str) or not skp:
            raise LocalOnlyError("INVALID_ARGUMENTS", "skp is required")
        # string comparison only: a path the model wrote is never handed to the filesystem (a UNC path would open SMB
        # to any host before the allowlist), so absolute, drive, UNC and ".." are refused as text
        win = PureWindowsPath(skp)
        if win.drive or win.root or skp.startswith(("/", "\\")) or ".." in PurePosixPath(skp.replace("\\", "/")).parts:
            raise LocalOnlyError("RUN_NOT_RENDERABLE", f"{skp!r}: only the engine-relative .skp of this session's build")
        build = builds.get(_norm(skp))
        if build is None:
            raise LocalOnlyError("RUN_NOT_RENDERABLE", f"{skp!r} is not the .skp of a passing build of this session")
        plan: FixturePlan = build["plan"]
        spec = args.get("render_spec")
        if plan.render_spec is None or not isinstance(spec, str) or _norm(spec) != _norm(plan.render_spec):
            raise LocalOnlyError("RENDER_SPEC_NOT_ALLOWED", f"{spec!r} is not the render spec of {plan.ref}")
        cams = args.get("cameras")
        if (not isinstance(cams, list) or not all(isinstance(c, str) for c in cams) or not 1 <= len(cams) <= MAX_CAMERAS
                or len(set(cams)) != len(cams) or not set(cams) <= set(plan.cameras)):
            raise LocalOnlyError("CAMERA_NOT_ALLOWED",
                                 f"{cams!r}: 1 to {MAX_CAMERAS} distinct cameras of {list(plan.cameras)}")
        return build, [str(c) for c in cams]

    # -------------------------------------------------------------------------------------------- engine
    def _verification(self, res: dict, kind: str) -> list[dict]:
        """The "N of M" per report (§2.2), counted here and only from this run's folder inside the engine's ``runs/``.
        ``build_room`` returns ``manifest_path``; ``render_room`` returns only ``run_dir``."""
        run_dir = res.get("run_dir")
        path = None
        if isinstance(run_dir, str) and _inside(Path(run_dir), self.root / "runs"):
            path = Path(run_dir) / MANIFEST[kind]
        return verification(path, kind)

    def _artifacts(self, res: dict, kind: str) -> tuple[list[dict], str | None]:
        """What this run wrote, from its manifest inside ``runs/`` (#129): ``[{role, path, sha256, bytes}]`` with
        ``path`` relative to the engine root and sha/bytes MEASURED on the real file. A manifest path is never
        followed outside ``runs/``; an escaping or missing artifact is recorded with ``error``, not read. A
        declared sha/bytes that differ from the file add ``sha256_mismatch``/``bytes_mismatch`` plus the declared
        values -- recorded, never corrected in silence. An unreadable manifest is ``([], <error>)``: absent is
        not a confirmed empty list."""
        run_dir = res.get("run_dir")
        if not isinstance(run_dir, str) or not _inside(Path(run_dir), self.root / "runs"):
            return [], "run_dir_outside_runs"
        try:
            manifest = json.loads((Path(run_dir) / MANIFEST[kind]).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return [], f"manifest_unreadable:{exc.__class__.__name__}"
        if not isinstance(manifest, dict):
            return [], "manifest_not_object"
        listed = manifest.get("artifacts")
        if listed is None:
            return [], None
        if not isinstance(listed, list):
            return [], "artifacts_not_list"
        out: list[dict] = []
        for a in listed:
            if not isinstance(a, dict) or not isinstance(a.get("role"), str) or not isinstance(a.get("path"), str):
                out.append({"role": a.get("role") if isinstance(a, dict) else None, "error": "artifact_malformed"})
                continue
            entry: dict[str, Any] = {"role": a["role"]}
            target = (Path(run_dir) / a["path"]).resolve()
            if not _inside(target, self.root / "runs"):
                entry.update(path=a["path"], error="outside_runs")
            elif not target.is_file():
                entry.update(path=self._rel(target), error="missing")
            else:
                try:
                    data = target.read_bytes()
                except OSError as exc:  # vanished or unreadable between the check and the read: recorded, never a crash
                    entry.update(path=self._rel(target), error=f"unreadable:{exc.__class__.__name__}")
                    out.append(entry)
                    continue
                entry.update(path=self._rel(target), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
                if a.get("sha256") != entry["sha256"]:
                    entry.update(sha256_mismatch=True, declared_sha256=a.get("sha256"))
                if a.get("bytes") != entry["bytes"]:
                    entry.update(bytes_mismatch=True, declared_bytes=a.get("bytes"))
            out.append(entry)
        return out, None

    def _record_artifacts(self, turn: dict, res: dict, kind: str) -> None:
        turn["artifacts"], error = self._artifacts(res, kind)
        if error is not None:
            turn["artifacts_error"] = error

    def _check_result(self, kind: str, res: dict) -> None:
        if res.get("status") != "OK" or res.get("verdict") != "PASS":
            err = res.get("error") or {}
            raise LocalOnlyError("ENGINE_FAILED", f"{kind}: status {res.get('status')}, verdict {res.get('verdict')}"
                                                  f"{', ' + str(err.get('code')) if isinstance(err, dict) and err else ''}")

    def _skp_of(self, res: dict) -> Path:
        try:
            manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
            rel = next(a["path"] for a in manifest.get("artifacts") or [] if a.get("role") == "skp")
        except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
            raise LocalOnlyError("ENGINE_FAILED", "the build manifest names no .skp") from exc
        skp = (Path(res["run_dir"]) / rel).resolve()
        if not _inside(skp, self.root / "runs") or not skp.is_file():
            raise LocalOnlyError("ENGINE_FAILED", "the build .skp is missing or outside the engine's runs/")
        return skp

    def _rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.root.resolve()).as_posix()

    # -------------------------------------------------------------------------------------------- session
    def run_session(self, session_id: str, prompts: Sequence[str]) -> dict:
        if not isinstance(session_id, str) or not _ID.match(session_id):
            raise ValueError(f"session id outside [A-Za-z0-9._-]{{1,80}}: {session_id!r}")
        rec: dict[str, Any] = {
            "schema": SCHEMA, "session_id": session_id, "status": "RUNNING", "error": None,
            "started_at": self._now().isoformat(), "finished_at": None,
            "model": {"name": self.model, "digest": None, "num_ctx": self.num_ctx, "context_length": None},
            "endpoints_called": [], "tools_sha256": None, "engine": None, "fixture": None,
            "fixtures_allowed": [f.ref for f in self.fixtures.values()], "lease_plan": asdict(self.leases),
            "leases": [], "unloads": [], "oom": [], "turns": [], "visual_verdict": "PENDING_HUMAN",
            "local_only": {"fallback": None, "engine_env_removed": None}}
        try:
            self._session(rec, prompts)
            rec["status"] = "COMPLETED"
        except LocalOnlyError as exc:
            rec["status"], rec["error"] = "FAILED", {"code": exc.code, "message": exc.message}
        except Exception as exc:
            rec["status"], rec["error"] = "FAILED", {"code": "INTERNAL_ERROR", "message": exc.__class__.__name__}
            raise
        finally:
            rec["finished_at"] = self._now().isoformat()
            rec["local_only"]["engine_env_removed"] = getattr(self.engine, "env_removed", None)
            out = self.record_dir / session_id / "outcome.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            write_durable(out, json.dumps(rec, indent=2, ensure_ascii=False, sort_keys=True))
        return rec

    def _session(self, rec: dict, prompts: Sequence[str]) -> None:
        res = self.engine.tools(list(TOOLS))
        tools = res.get("tools") or []
        rec["engine"] = res.get("engine")
        if res.get("status") != "OK" or sorted(t.get("function", {}).get("name") for t in tools) != sorted(TOOLS):
            raise LocalOnlyError("TOOLS_INCOMPLETE", f"the engine must offer exactly {list(TOOLS)}")
        digest = tools_digest(tools)
        if digest != res.get("digest") or (self.tools_pin is not None and digest != self.tools_pin):
            raise LocalOnlyError("TOOLS_DIGEST_MISMATCH", f"tools hash to {digest}; engine said {res.get('digest')}, "
                                                          f"pin {self.tools_pin}")
        rec["tools_sha256"] = digest
        self._check_proofs(rec, tools)
        show = self._ollama(rec, self.ollama.show, self.model) or {}
        if show.get("remote_host") or show.get("remote_model"):
            raise LocalOnlyError("CLOUD_MODEL_REFUSED", f"Ollama serves {self.model} from a remote host")
        builds: dict[str, dict] = {}
        last: dict | None = None
        for n, template in enumerate(prompts, 1):
            prompt = template
            if "{build." in prompt:
                if last is None:
                    raise LocalOnlyError("PROMPT_UNRESOLVED", f"turn {n} refers to a build and none passed yet")
                prompt = prompt.replace("{build.skp}", last["skp_rel"]).replace("{build.run_id}", last["run_id"])
            message = self._ask(rec, tools, prompt)
            turn: dict[str, Any] = {"n": n, "prompt": prompt, "tool": None, "arguments": None, "overridden": [],
                                    "engine": None}
            rec["turns"].append(turn)
            name, args = self._tool_call(message)
            turn.update(tool=name, arguments=args)
            run_id = f"{rec['session_id']}-t{n}-{'build' if name == 'build_room' else 'render'}"
            out_dir = str(self.root / "runs")
            if name == "build_room":
                turn["overridden"] = self._split(args, _BUILD_KEYS)
                plan = self._build_plan(args)
                with self._lease(rec, "sketchup", self.leases.build_mib, self.proofs.build) as slot:
                    self._fence(slot, "opening SketchUp")
                    res = self._engine("build", run_id, lambda: self.engine.build(plan.fixture_path, out_dir, run_id))
                turn["engine"] = res
                turn["verification"] = self._verification(res, "build")
                self._record_artifacts(turn, res, "build")
                self._check_result("build", res)
                self.arbiter.clear_oom("sketchup")
                self._check_versions("build", res)
                skp = self._skp_of(res)
                last = {"plan": plan, "run_id": res.get("run_id", run_id), "skp_rel": self._rel(skp)}
                builds[last["skp_rel"]] = last
                rec["fixture"] = plan.as_dict()
            else:
                turn["overridden"] = self._split(args, _RENDER_KEYS)
                build, cams = self._render_plan(args, builds)
                plan = build["plan"]
                self._check_render_key(plan, cams)
                with self._lease(rec, "vray", self.leases.render_mib, self.proofs.render) as slot:
                    self._fence(slot, "opening V-Ray")
                    lease = slot.lease
                    res = self._engine("render", run_id, lambda: self.engine.render(
                        render_spec=plan.render_spec, skp=build["skp_rel"], out_dir=out_dir, run_id=run_id,
                        cameras=cams, slot=lease_span_id(lease), parent_run_id=build["run_id"],
                        requested_by={"provider": "ollama", "model_id": self.model,
                                      "model_digest": rec["model"]["digest"]}))
                turn["engine"] = res
                turn["verification"] = self._verification(res, "render")
                self._record_artifacts(turn, res, "render")
                self._check_result("render", res)
                self.arbiter.clear_oom("vray")
                self._check_versions("render", res)
            if rec["leases"][-1]["lost"]:
                raise LocalOnlyError("LEASE_LOST", f"the GPU lease was lost during turn {n}")


# ------------------------------------------------------------------------------------------------ CLI
DEFAULT_FIXTURES = (
    FixturePlan("plan_alt_5x3_e3a", "tests/fixtures/furnishing/plan_alt_5x3.e3a.furnishing.json",
                "tests/fixtures/render/plan_alt_5x3.sample.render.json", ("amostra_perspectiva", "amostra_lateral")),
)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    from .local_gate import GPU_ARBITER_ENV, open_arbiter

    ap = argparse.ArgumentParser(description="A local model (Ollama on loopback) drives the engine's build/render "
                                             "tools under GPU leases. LOCAL_ONLY; the record is the outcome.")
    ap.add_argument("--session", required=True)
    ap.add_argument("--prompt", action="append", required=True, help="one per turn; {build.skp} / {build.run_id}")
    ap.add_argument("--engine-root", required=True, type=Path)
    ap.add_argument("--engine-python", help="default: <engine-root>/.venv/Scripts/python.exe")
    ap.add_argument("--record-dir", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--num-ctx", required=True, type=int)
    ap.add_argument("--ollama", default=f"http://127.0.0.1:{DEFAULT_PORT}")
    ap.add_argument("--gpu-arbiter-db", default=os.environ.get(GPU_ARBITER_ENV))
    ap.add_argument("--lease-ollama", required=True, type=float)
    ap.add_argument("--lease-build", required=True, type=float)
    ap.add_argument("--lease-render", required=True, type=float)
    ap.add_argument("--lease-basis", required=True, help="what backs the lease sizes (measured fixture or estimate)")
    ap.add_argument("--tools-sha256", help="refuse if the engine's tool definitions hash differently")
    ap.add_argument("--keys", action="append", default=[], type=Path, help="keys.json of a probe (repeatable)")
    ap.add_argument("--model-key-id", help="the proven key of the model lease")
    ap.add_argument("--build-key-id", help="the proven key of the build lease")
    ap.add_argument("--render-key-id", help="the proven key of the render lease")
    ap.add_argument("--server-log", type=Path,
                    default=Path(os.environ.get("LOCALAPPDATA", ".")) / "Ollama" / "server.log")
    a = ap.parse_args(argv)
    arbiter, why = open_arbiter(a.gpu_arbiter_db)
    if arbiter is None:
        print(json.dumps({"status": "FAILED", "error": {"code": "GPU_ARBITER_UNAVAILABLE", "message": why}}))
        return 2
    try:                                   # a refusal before the session starts is an answer, never a traceback
        if not _ID.match(a.session):
            raise ValueError(f"session id outside [A-Za-z0-9._-]{{1,80}}: {a.session!r}")
        loop = LocalToolLoop(
            arbiter=arbiter, ollama=OllamaHttp(a.ollama), engine=EngineCli(a.engine_root, python=a.engine_python),
            engine_root=a.engine_root, model=a.model, num_ctx=a.num_ctx, fixtures=DEFAULT_FIXTURES,
            leases=LeasePlan(a.lease_ollama, a.lease_build, a.lease_render, a.lease_basis),
            record_dir=a.record_dir, owner=f"local-tool-loop:{a.session}", tools_sha256=a.tools_sha256,
            proofs=load_proofs(a.keys, model=a.model_key_id, build=a.build_key_id, render=a.render_key_id),
            server_log=a.server_log)
    except (LocalOnlyError, ValueError, OSError) as exc:
        error = ({"code": exc.code, "message": exc.message} if isinstance(exc, LocalOnlyError)
                 else {"code": "INVALID_CONFIGURATION", "message": f"{exc.__class__.__name__}: {exc}"})
        print(json.dumps({"status": "FAILED", "error": error}))
        return 2
    rec = loop.run_session(a.session, a.prompt)
    print(json.dumps({"status": rec["status"], "error": rec["error"],
                      "record": str(a.record_dir / a.session / "outcome.json")}))
    return 0 if rec["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
