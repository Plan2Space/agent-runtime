"""Bounded execution with failure recovery over a ``RoutingDecision`` (§6) + EventStore facts (§8).

Walks the decision's candidates in order. Each attempt is recorded; each failure is classified
(PROTOCOL, SCHEMA, CONTEXT, TOOL, CAPABILITY) and handed back to the next attempt as structured
feedback. CAPABILITY moves to the next candidate at once; the other classes retry the same
executor up to ``attempts_per_executor``. ``max_total_attempts`` caps the whole run: no loops.

Cloud is only ever reached because the router put it in the candidate list (strategy, authorization,
budget and auto-escalation already checked); here the budget is enforced again with *measured*
tokens, and moving from a local executor to cloud emits ``EXECUTION_ESCALATED`` with the reason.
Success is attributed to the executor that produced it (``executed_by``), never to the first local
that was tried. Measured and estimated tokens are recorded in separate fields and never summed.

``run_attempt(candidate, feedback) -> AttemptOutcome`` is the seam to the real executor; the
local executor (C8 ``AgentAdapter`` / production queue) plugs in here.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from .event_store import EventStore
from .routing import Candidate, RoutingDecision

FAILURE_CLASSES = ("PROTOCOL", "SCHEMA", "CONTEXT", "TOOL", "CAPABILITY")
_PATTERNS = (
    ("CONTEXT", re.compile(r"context (length|window)|too many tokens|truncat", re.IGNORECASE)),
    ("SCHEMA", re.compile(r"schema|missing field|unexpected field|validation failed", re.IGNORECASE)),
    ("PROTOCOL", re.compile(r"invalid json|malformed|tool call|unparseable|protocol", re.IGNORECASE)),
)


@dataclass(frozen=True)
class AttemptOutcome:
    status: str  # C8 typed result: SUCCEEDED | FAILED | TIMEOUT | TOOL_ERROR | REFUSED | CANCELLED
    error: str | None = None
    tokens_measured: int | None = None
    tokens_estimated: int | None = None
    failure_class: str | None = None  # executor's own classification, when it reports one


@dataclass(frozen=True)
class Recovery:
    attempts_per_executor: int = 2
    max_total_attempts: int = 4  # SPEC P2S-LOCAL-FIRST-EXECUTION-001 §3/§4: 2 per executor, 4 in total


@dataclass(frozen=True)
class ExecutionResult:
    status: str  # SUCCEEDED | FAILED | REFUSED
    executed_by: str | None
    executed_by_kind: str | None
    attempts: int
    cloud_tokens_measured: int


def _is_infra(outcome: AttemptOutcome) -> bool:
    """Engine/machine failure reported by the local executor ("INFRA:<code>"): not the model's fault."""
    return (outcome.error or "").startswith("INFRA:")


def classify_failure(outcome: AttemptOutcome) -> str:
    """Map a failed attempt to one failure class. Order matters: TOOL_ERROR is the adapter's verdict."""
    if _is_infra(outcome):
        return "TOOL"
    if outcome.failure_class in FAILURE_CLASSES:
        return outcome.failure_class
    if outcome.status == "TOOL_ERROR":
        return "TOOL"
    text = outcome.error or ""
    for name, pattern in _PATTERNS:
        if pattern.search(text):
            return name
    return "CAPABILITY"


class _Recorder:
    def __init__(self, store: EventStore, task_id: str, run_id: str):
        self.store, self.task_id, self.run_id, self.seq = store, task_id, run_id, 0

    def __call__(self, event_type: str, payload: dict) -> None:
        self.seq += 1
        self.store.publish(event_type, f"{self.task_id}:{self.run_id}:{self.seq}:{event_type}",
                           self.task_id, payload, correlation_id=self.run_id,
                           aggregate_type="task", producer="router")


def execute_with_recovery(decision: RoutingDecision, run_attempt: Callable[[Candidate, dict | None], AttemptOutcome],
                          *, store: EventStore, recovery: Recovery | None = None,
                          run_id: str | None = None) -> ExecutionResult:
    recovery = recovery or Recovery()
    rec = _Recorder(store, decision.task.task_id, run_id or uuid.uuid4().hex)
    rec("ROUTING_DECIDED", decision.to_dict())
    det_only = decision.policy.strategy == "DETERMINISTIC_ONLY"
    if decision.chosen is None:
        refused = {"rejected": dict(sorted(decision.rejected.items()))}
        if "refusal" in decision.to_dict():  # DETERMINISTIC_ONLY: typed refusal, no fallback
            refused["refusal"] = decision.to_dict()["refusal"]
        rec("ROUTING_REFUSED", refused)
        return ExecutionResult("REFUSED", None, None, 0, 0)
    if det_only and any(c.kind != "deterministic" for c in decision.candidates):
        # defence in depth: a hand-built decision must not smuggle a model into a DETERMINISTIC_ONLY run
        rec("ROUTING_REFUSED", {"rejected": {c.executor_id: "STRATEGY_EXCLUDES_NON_DETERMINISTIC"
                                             for c in decision.candidates if c.kind != "deterministic"},
                                "refusal": {"code": "INCONSISTENT_DECISION", "fallback": "NONE"}})
        return ExecutionResult("REFUSED", None, None, 0, 0)

    budget = decision.policy.cloud_token_budget
    cloud_used = 0
    total = 0
    local_failed = 0
    last: tuple[str, str] | None = None  # (executor_id, failure_class) of the last local failure

    for cand in decision.candidates:
        if cand.kind == "cloud":
            if cloud_used >= budget:
                rec("EXECUTION_ATTEMPT_FAILED", {"executor_id": cand.executor_id, "kind": cand.kind,
                                                 "failure_class": None, "error": "CLOUD_BUDGET_EXHAUSTED"})
                continue
            if last is not None:
                rec("EXECUTION_ESCALATED", {"from": last[0], "to": cand.executor_id,
                                            "reason": f"LOCAL_EXHAUSTED:{last[1]}"})
        feedback: dict | None = None
        for attempt in range(1, recovery.attempts_per_executor + 1):
            if total >= recovery.max_total_attempts:
                break
            if cand.kind == "cloud" and cloud_used >= budget:
                break
            total += 1
            rec("EXECUTION_ATTEMPT_STARTED", {"executor_id": cand.executor_id, "kind": cand.kind,
                                              "tier": cand.tier, "attempt": attempt, "feedback": feedback})
            try:
                out = run_attempt(cand, feedback)
            except Exception as exc:  # the adapter crashed: still a bounded, recorded failure, never a lost task
                out = AttemptOutcome("FAILED", error=f"INFRA:RUN_ATTEMPT_RAISED {type(exc).__name__}: {exc}"[:500])
            bad_tokens = any(v is not None and (type(v) is not int or v < 0)
                             for v in (out.tokens_measured, out.tokens_estimated))
            if bad_tokens and not (cand.kind == "deterministic" and det_only):
                # a negative or non-integer count would refill the cloud budget or hide usage: a failed attempt, any kind
                out = AttemptOutcome("FAILED", error="INFRA:INVALID_TOKEN_COUNT")
            if cand.kind == "deterministic" and det_only:
                # a recipe/tool makes no inference call: zero is recorded, and any reported token is a violation
                used = bool(out.tokens_measured) or bool(out.tokens_estimated)  # negative counts are still "used"
                rec("TOKENS_CONSUMED", {"executor_id": cand.executor_id, "kind": cand.kind,
                                        "measured": out.tokens_measured if used else 0,
                                        "estimated": out.tokens_estimated, "inference_calls": 1 if used else 0})
                if used:
                    out = AttemptOutcome("FAILED", error="INFRA:INFERENCE_IN_DETERMINISTIC_ONLY")
            elif out.tokens_measured is not None or out.tokens_estimated is not None:
                rec("TOKENS_CONSUMED", {"executor_id": cand.executor_id, "kind": cand.kind,
                                        "measured": out.tokens_measured, "estimated": out.tokens_estimated})
            if cand.kind == "cloud":
                # measured when available; otherwise the estimate still counts against the budget
                cloud_used += out.tokens_measured if out.tokens_measured is not None else (out.tokens_estimated or 0)
            if out.status == "SUCCEEDED":
                rec("EXECUTION_COMPLETED", {"executed_by": cand.executor_id, "executed_by_kind": cand.kind,
                                            "tier": cand.tier, "reason": cand.reason, "attempts": total,
                                            "local_attempts_failed": local_failed})
                return ExecutionResult("SUCCEEDED", cand.executor_id, cand.kind, total, cloud_used)
            cls = classify_failure(out)
            rec("EXECUTION_ATTEMPT_FAILED", {"executor_id": cand.executor_id, "kind": cand.kind,
                                             "attempt": attempt, "failure_class": cls,
                                             "status": out.status, "error": (out.error or "")[:500],
                                             "infra": _is_infra(out)})
            if cand.kind == "local" and not _is_infra(out):
                local_failed += 1
                last = (cand.executor_id, cls)
            feedback = {"failure_class": cls, "attempt": attempt, "executor_id": cand.executor_id,
                        "error": out.error}
            if cls == "CAPABILITY":
                break
        if total >= recovery.max_total_attempts:
            break

    rec("EXECUTION_FAILED", {"attempts": total, "local_attempts_failed": local_failed,
                             "last_failure": last[1] if last else None})
    return ExecutionResult("FAILED", None, None, total, cloud_used)
