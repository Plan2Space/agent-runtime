"""``run_attempt`` for local and deterministic executors via the local executor's file/CLI boundary.

Contract (agent-bar@123b8faf, docs/contracts/): the runtime writes a ``p2s.local_job.v1`` file,
runs ``python -m agent_bar.platform.local_job run <job.json> --out <dir>`` and reads
``<dir>/<job_id>/outcome.json`` (``p2s.local_outcome.v1``). No import of agent-bar.

The engine version is pinned by ``sha40`` in every job; the executor refuses (``ENGINE_NOT_PINNED``)
an unpinned, dirty or non-production checkout. Cloud candidates never go through here, and an
outcome that reports any cloud use is rejected: production local is zero cloud by contract.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .event_store import EventStore
from .execution import FAILURE_CLASSES, AttemptOutcome
from .routing import Candidate
from .span import emit_span

_LOG = logging.getLogger(__name__)
_WARNED = False

JOB_SCHEMA = "p2s.local_job.v1"
OUTCOME_SCHEMA = "p2s.local_outcome.v1"
ENGINE_REPO = "Plan2Space/sketchup-mcp-next"
TASK_TYPES = frozenset({"build", "render"})
_JOB_ID = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
_SHA40 = re.compile(r"^[0-9a-f]{40}$")
_OLLAMA_ID = re.compile(r"^ollama:(?P<model>.+)@[0-9a-f]{8}$")


def build_job(task_id: str, task_type: str, candidate: Candidate, inputs: dict, sha40: str, *,
              attempt: int, feedback: dict | None) -> dict:
    job_id = f"{task_id}-a{attempt}"
    if not _JOB_ID.match(job_id):
        raise ValueError(f"job_id outside contract: {job_id!r}")
    if task_type not in TASK_TYPES:
        raise ValueError(f"task_type {task_type!r} not in {sorted(TASK_TYPES)}")
    if not _SHA40.match(sha40 or ""):
        raise ValueError("engine sha40 must be 40 lowercase hex chars")
    if candidate.kind == "local":
        m = _OLLAMA_ID.match(candidate.executor_id)
        if not m:
            raise ValueError(f"local executor_id must be ollama:<model>@<digest8>: {candidate.executor_id!r}")
        executor = {"kind": "local", "model_id": m["model"], "adapter": "ollama", "tier": candidate.tier}
    elif candidate.kind == "deterministic":
        executor = {"kind": "deterministic", "tier": candidate.tier}
    else:
        raise ValueError(f"{candidate.kind} executors do not run through the local job boundary")
    return {"schema": JOB_SCHEMA, "job_id": job_id, "task_type": task_type, "executor": executor,
            "inputs": dict(inputs), "engine_ref": {"repo": ENGINE_REPO, "sha40": sha40},
            "attempt": attempt, "feedback": feedback}


def outcome_from_document(doc: dict) -> AttemptOutcome:
    if doc.get("schema") != OUTCOME_SCHEMA:
        raise ValueError(f"expected {OUTCOME_SCHEMA}, got {doc.get('schema')!r}")
    cloud = doc.get("cloud") or {}
    if cloud.get("tokens") != 0 or cloud.get("providers_called"):
        raise ValueError(f"local outcome reports cloud use: {cloud!r}")
    fc = doc.get("failure_class")
    if fc is not None and fc not in FAILURE_CLASSES:
        raise ValueError(f"unknown failure_class {fc!r}")
    return AttemptOutcome(doc["status"], error=doc.get("error"), tokens_measured=doc.get("tokens_measured"),
                          tokens_estimated=doc.get("tokens_estimated"), failure_class=fc)


def _subprocess_runner(argv: list[str], job_path: Path, out_dir: Path) -> int:
    return subprocess.run(argv, check=False).returncode


def _record_attempt_span(store: EventStore, trace_id: str, job: dict, candidate: Candidate, start: datetime, end: datetime,
                         outcome: AttemptOutcome, session_id: str | None, parent_span_id: str | None) -> None:
    """MC-13: one MEASURED ``span/1.0`` per executor attempt (wall clock around the executor call: model load + inference +
    the executor's own work; the inference alone is not separable at this boundary, so it is never claimed). Never raises."""
    global _WARNED
    try:
        local = candidate.kind == "local"
        emit_span(store, trace_id, f"local_job:{job['job_id']}", "local_job", start, end=end,
                  outcome="OK" if outcome.status == "SUCCEEDED" else "CANCELLED" if outcome.status == "CANCELLED" else "FAILED",
                  category="processing", session_id=session_id, parent_span_id=parent_span_id,
                  executor_id=candidate.executor_id, resource="ollama" if local else "cpu",
                  model=job["executor"].get("model_id"), detail=f"{job['task_type']} attempt {job['attempt']} {outcome.status}")
    except Exception as exc:  # observation must never break the job
        if not _WARNED:
            _WARNED = True
            _LOG.warning("local_job span not recorded: %s", exc.__class__.__name__)


def run_local_job(candidate: Candidate, feedback: dict | None, *, task_id: str, task_type: str, inputs: dict,
                  sha40: str, attempt: int, work_dir: str | Path,
                  runner: Callable[[list[str], Path, Path], int] = _subprocess_runner,
                  python: str = sys.executable, store: EventStore | None = None, trace_id: str | None = None,
                  session_id: str | None = None, parent_span_id: str | None = None,
                  clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                  monotonic: Callable[[], float] = time.monotonic) -> AttemptOutcome:
    """Run one attempt. With ``store`` (and a trace) the attempt is also recorded as a measured span; without, nothing changes.
    The span starts at ``clock()`` and lasts the MONOTONIC elapsed time, so a wall-clock jump cannot invert or drop it."""
    if store is None:
        return _run(candidate, feedback, task_id, task_type, inputs, sha40, attempt, work_dir, runner, python)[0]
    start, t0 = clock(), monotonic()
    outcome, job = _run(candidate, feedback, task_id, task_type, inputs, sha40, attempt, work_dir, runner, python)
    end = start + timedelta(seconds=max(0.0, monotonic() - t0))
    _record_attempt_span(store, trace_id or f"task:{task_id}", job, candidate, start, end, outcome, session_id, parent_span_id)
    return outcome


def _run(candidate: Candidate, feedback: dict | None, task_id: str, task_type: str, inputs: dict, sha40: str, attempt: int,
         work_dir: str | Path, runner: Callable[[list[str], Path, Path], int], python: str) -> tuple[AttemptOutcome, dict]:
    work = Path(work_dir).resolve()
    job = build_job(task_id, task_type, candidate, inputs, sha40, attempt=attempt, feedback=feedback)
    jobs, outs = work / "jobs", work / "out"
    jobs.mkdir(parents=True, exist_ok=True)
    outs.mkdir(parents=True, exist_ok=True)
    job_path = jobs / f"{job['job_id']}.json"
    job_path.write_text(json.dumps(job, sort_keys=True), encoding="utf-8")
    argv = [python, "-m", "agent_bar.platform.local_job", "run", str(job_path), "--out", str(outs)]
    code = runner(argv, job_path, outs)
    out_path = outs / job["job_id"] / "outcome.json"
    if not out_path.is_file():
        return AttemptOutcome("FAILED", error=f"INFRA:NO_OUTCOME exit={code}"), job
    try:
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError(f"outcome is not an object: {type(doc).__name__}")
        return outcome_from_document(doc), job
    except (ValueError, KeyError) as exc:  # JSONDecodeError is a ValueError
        # The executor answered outside the contract (bad JSON, wrong schema, cloud use, unknown class):
        # the executor's protocol failure, recorded like any other failure, never an exception.
        return AttemptOutcome("FAILED", error=f"PROTOCOL:INVALID_OUTCOME {exc}"[:500], failure_class="PROTOCOL"), job
