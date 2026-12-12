"""Local-executor capability proofs + failure records in routing, agent identity under one ownership (Codex retired),
and the measured cloud-token baseline."""
import json

import pytest

from agent_runtime.agent_identity import (
    ACTIVE_AGENTS,
    AGENTS,
    RETIRED_AGENTS,
    AgentIdentity,
    AgentRetired,
    MalformedIdentity,
    OwnershipConflict,
    claim_task,
    current_owner,
    register_session,
)
from agent_runtime.event_store import EventStore
from agent_runtime.proofs import ProofError, load_capability_proofs, load_failures
from agent_runtime.routing import Executor, Policy, Resources, Task, route
from agent_runtime.token_baseline import (
    claude_transcript_usage,
    production_cloud_tokens,
)

BUILD = "build"


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def proofs_doc(items):
    return {"schema": "p2s.local_capability.v1", "items": items}


def item(eid, runs=10, passes=9, fails=1, infra=0, rate=0.9):
    return {"executor_id": eid, "task_type": BUILD, "runs": runs, "passes": passes, "fails": fails,
            "infra_errors": infra, "success_rate": rate, "engine_sha40": ["a" * 40],
            "source": [{"path": "bench/llama/benchmark_run.json", "sha256": "b" * 64}]}


def test_capability_proofs_become_router_proofs(tmp_path):
    p = load_capability_proofs(write(tmp_path / "c.json", proofs_doc([item("ollama:llama3.1:8b@46e0c10c")])))
    proof = p["ollama:llama3.1:8b@46e0c10c"][BUILD]
    assert proof.success_rate == 0.9 and proof.runs == 10
    assert proof.source.startswith("p2s.local_capability.v1:bench/llama/benchmark_run.json")


def test_null_success_rate_is_no_proof(tmp_path):
    p = load_capability_proofs(write(tmp_path / "c.json", proofs_doc([item("m", runs=2, passes=0, fails=0,
                                                                          infra=2, rate=None)])))
    assert p == {}


@pytest.mark.parametrize("doc", [{"schema": "p2s.local_capability.v2", "items": []},
                                 {"items": []}, proofs_doc([{"executor_id": "m"}])])
def test_bad_proof_documents_are_rejected(tmp_path, doc):
    with pytest.raises(ProofError):
        load_capability_proofs(write(tmp_path / "c.json", doc))


def failure(eid, cls="SCHEMA", tool="build_room"):
    return {"schema": "p2s.local_failure.v1", "executor_id": eid, "task_type": BUILD, "tool": tool,
            "failure_class": cls, "invalid_argument": {"name": "cameras", "sent": "\"[1]\"", "expected": "array"},
            "contract_misread": None, "sequence": [], "helpful_example": None,
            "adapter_fix": "strict coercion", "skill_hint": None, "source": "run/1"}


def test_failure_records_are_counted_per_executor_and_task_type(tmp_path):
    f = tmp_path / "f.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [failure("a"), failure("a"), failure("b", "PROTOCOL")]) + "\n",
                 encoding="utf-8")
    assert load_failures(f) == {("a", BUILD): 2, ("b", BUILD): 1}


def test_recurring_failures_demote_a_proven_local(tmp_path):
    from agent_runtime.routing import Proof
    exs = [Executor(e, "local", tools=frozenset({BUILD}), proofs={BUILD: Proof(0.9, 10, "x")}) for e in ("a", "b")]
    t = Task("t", BUILD, 1, frozenset({BUILD}))
    d = route(t, exs, Policy(strategy="LOCAL_ONLY", max_recent_failures=3), Resources(16000),
              recent_failures={("a", BUILD): 3})
    assert d.chosen.executor_id == "b" and d.rejected["a"] == "RECURRING_FAILURE"


# -- one governance; Codex retired (ADR 0005) ----------------------------------------------------
@pytest.fixture
def store(tmp_path):
    return EventStore(tmp_path / "e.db", clock=lambda: 1.0)


def ident(agent, session="s1", task="P2S-E-1"):
    return AgentIdentity(agent=agent, session_id=session, frente="E", worktree="/work/wt-x",
                         task_id=task)


def legacy_codex_fact(store, event_type, session="s2", task="P2S-E-1"):
    """A fact exactly as a Codex session recorded it before the retirement (same shape, producer codex)."""
    payload = {"agent": "codex", "session_id": session, "frente": "E", "worktree": "/work/wt-x", "task_id": task}
    verb = {"AGENT_SESSION_REGISTERED": f"agent:codex:{session}:registered",
            "TASK_OWNERSHIP_CLAIMED": f"agent:{task}:codex:{session}:claimed"}[event_type]
    store.publish(event_type, verb, task, payload, aggregate_type="agent_task", producer="codex")
    return payload


def test_an_active_agent_registers_with_the_identity_shape(store):
    register_session(store, ident("claude-code"))
    ev = [e for e in store.events() if e["event_type"] == "AGENT_SESSION_REGISTERED"]
    assert json.loads(ev[0]["payload"])["agent"] == "claude-code"


def test_codex_is_retired_not_active_and_still_a_known_name():
    assert "codex" not in ACTIVE_AGENTS and "codex" in RETIRED_AGENTS and "codex" in AGENTS
    assert ACTIVE_AGENTS == {"claude-code"}


@pytest.mark.parametrize("start", [register_session, claim_task])
def test_a_new_codex_session_or_claim_is_refused_with_the_reason(store, start):
    with pytest.raises(AgentRetired) as exc:
        start(store, ident("codex", "s2"))
    assert exc.value.agent == "codex" and "retired" in str(exc.value) and "ADR 0005" in exc.value.reason
    assert store.events() == []                                          # refused before anything is recorded


def test_retired_is_a_value_error_so_old_callers_still_fail_closed():
    with pytest.raises(ValueError):
        ident("codex")


def test_unknown_agent_is_rejected():
    with pytest.raises(ValueError) as exc:
        ident("gemini")
    assert not isinstance(exc.value, AgentRetired)


def test_old_codex_facts_still_read_back_unchanged(store):
    reg = legacy_codex_fact(store, "AGENT_SESSION_REGISTERED")
    claim = legacy_codex_fact(store, "TASK_OWNERSHIP_CLAIMED")
    evs = {e["event_type"]: e for e in store.events(job_id="P2S-E-1")}
    assert json.loads(evs["AGENT_SESSION_REGISTERED"]["payload"]) == reg
    assert evs["TASK_OWNERSHIP_CLAIMED"]["producer"] == "codex"
    assert current_owner(store, "P2S-E-1") == claim


def test_an_old_codex_payload_rebuilds_as_an_identity_for_reading(store):
    payload = legacy_codex_fact(store, "AGENT_SESSION_REGISTERED")
    who = AgentIdentity.from_recorded(payload)
    assert who.agent == "codex" and who.session_id == "s2" and who.task_id == "P2S-E-1"


@pytest.mark.parametrize("start", [register_session, claim_task])
def test_a_rebuilt_codex_identity_still_cannot_start_anything(store, start):
    who = AgentIdentity.from_recorded(legacy_codex_fact(store, "AGENT_SESSION_REGISTERED", task="P2S-E-2"))
    before = len(store.events())
    with pytest.raises(AgentRetired):
        start(store, who)
    assert len(store.events()) == before


RECORDED = {"agent": "codex", "session_id": "s", "frente": "E", "worktree": "/w", "task_id": "t"}


def test_rebuilding_rejects_an_unknown_agent():
    with pytest.raises(MalformedIdentity, match="unknown agent"):
        AgentIdentity.from_recorded({**RECORDED, "agent": "gemini"})


@pytest.mark.parametrize("field", ["session_id", "frente", "worktree", "task_id"])
def test_rebuilding_rejects_an_empty_field(field):
    with pytest.raises(MalformedIdentity, match=f"{field} must be non-empty"):
        AgentIdentity.from_recorded({**RECORDED, field: ""})


@pytest.mark.parametrize("field", ["agent", "session_id", "frente", "worktree", "task_id"])
def test_rebuilding_rejects_a_missing_field(field):
    payload = {k: v for k, v in RECORDED.items() if k != field}
    with pytest.raises(MalformedIdentity, match=f"lacks \\['{field}'\\]"):
        AgentIdentity.from_recorded(payload)


@pytest.mark.parametrize("field", ["agent", "session_id", "frente", "worktree", "task_id"])
def test_rebuilding_rejects_a_non_string_field(field):
    with pytest.raises(MalformedIdentity, match=f"must be strings: \\['{field}'\\]"):
        AgentIdentity.from_recorded({**RECORDED, field: 7})


@pytest.mark.parametrize("payload", [None, "codex", ["codex"]])
def test_rebuilding_rejects_a_payload_that_is_not_a_mapping(payload):
    with pytest.raises(MalformedIdentity, match="must be a mapping"):
        AgentIdentity.from_recorded(payload)


def test_a_malformed_identity_is_a_value_error_and_not_a_retirement():
    with pytest.raises(ValueError) as exc:
        AgentIdentity.from_recorded(None)
    assert isinstance(exc.value, MalformedIdentity) and not isinstance(exc.value, AgentRetired)


def test_a_task_an_old_codex_session_owns_keeps_its_single_owner(store):
    legacy_codex_fact(store, "TASK_OWNERSHIP_CLAIMED")
    with pytest.raises(OwnershipConflict, match="codex:s2"):
        claim_task(store, ident("claude-code", "s1"))


def test_reclaim_by_the_same_session_is_idempotent(store):
    claim_task(store, ident("claude-code", "s2"))
    claim_task(store, ident("claude-code", "s2"))
    assert len([e for e in store.events() if e["event_type"] == "TASK_OWNERSHIP_CLAIMED"]) == 1


# -- measured baseline ---------------------------------------------------------------------------
def test_claude_transcript_usage_is_measured_and_deduplicated(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    u = {"input_tokens": 10, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000,
         "output_tokens": 5}
    lines = [
        {"type": "assistant", "timestamp": "2026-11-20T10:00:00Z", "requestId": "r1",
         "message": {"id": "m1", "model": "claude-opus-5-5", "usage": u}},
        {"type": "assistant", "timestamp": "2026-11-20T10:00:00Z", "requestId": "r1",
         "message": {"id": "m1", "model": "claude-opus-5-5", "usage": u}},  # same message, 2nd block
        {"type": "assistant", "timestamp": "2026-12-01T10:00:00Z", "requestId": "r2",
         "message": {"id": "m2", "model": "claude-opus-5-5", "usage": u}},  # outside window
        {"type": "user", "timestamp": "2026-11-20T10:00:00Z"},
    ]
    (proj / "a.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n", encoding="utf-8")
    r = claude_transcript_usage(tmp_path, since="2026-11-01T00:00:00Z", until="2026-11-30T00:00:00Z")
    assert r["kind"] == "measured" and r["scope"] == "engineering"
    assert r["models"]["claude-opus-5-5"] == {"messages": 1, "input": 10, "cache_creation": 100,
                                              "cache_read": 1000, "output": 5}
    assert r["skipped_lines"] == 1


def test_production_cloud_tokens_come_only_from_measured_router_facts(store):
    store.publish("TOKENS_CONSUMED", "k1", "t", {"executor_id": "claude", "kind": "cloud",
                                                 "measured": 700, "estimated": None},
                  aggregate_type="task", producer="router")
    store.publish("TOKENS_CONSUMED", "k2", "t", {"executor_id": "claude", "kind": "cloud",
                                                 "measured": None, "estimated": 300},
                  aggregate_type="task", producer="router")
    store.publish("TOKENS_CONSUMED", "k3", "t", {"executor_id": "llama", "kind": "local",
                                                 "measured": 9000, "estimated": None},
                  aggregate_type="task", producer="router")
    assert production_cloud_tokens(store) == {"scope": "production", "cloud_measured": 700,
                                              "cloud_estimated": 300, "cloud_unmeasured_events": 1}
