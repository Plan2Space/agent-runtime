"""DETERMINISTIC_ONLY strategy and per-request external authorization (P2S-STUDIO-CHAT-FIRST-001 §5.1).

No real model and no network: a ``Provider`` spy stands for every inference backend (Ollama, Claude; Codex is
retired, ADR 0005). The deterministic tests prove it is never called.
"""
import json

import pytest

from agent_runtime.event_store import EventStore
from agent_runtime.execution import AttemptOutcome, execute_with_recovery
from agent_runtime.routing import (
    DETERMINISTIC_UNAVAILABLE,
    PER_REQUEST_FIELDS,
    STRATEGIES,
    Candidate,
    Executor,
    Policy,
    Proof,
    Resources,
    RoutingDecision,
    RoutingError,
    Task,
    resolve_policy,
    resolve_request_policy,
    route,
)

BUILD = "build_room"
RES = Resources(free_vram_mib=16000)
TASK = Task("t1", BUILD, 3, frozenset({BUILD}))
DET_ONLY = Policy(strategy="DETERMINISTIC_ONLY")


class Provider:
    """Spy for any inference backend. ``calls`` must stay 0 in deterministic runs."""

    def __init__(self) -> None:
        self.calls = 0

    def infer(self, *_a, **_k):
        self.calls += 1
        raise AssertionError("an inference provider was called")


def recipe(**kw):
    return Executor("recipe:build_room", "deterministic", recipes=frozenset({BUILD}), **kw)


def local(eid="llama3"):
    return Executor(eid, "local", model=eid, tools=frozenset({BUILD}), proofs={BUILD: Proof(0.99, 50, "bench:C4")})


def cloud():
    return Executor("claude", "cloud", model="claude", tools=frozenset({BUILD}))


@pytest.fixture
def store(tmp_path):
    return EventStore(tmp_path / "events.db", clock=lambda: 1000.0)


def events(store):
    return [(e["event_type"], json.loads(e["payload"])) for e in store.events(job_id="t1")]


# ------------------------------------------------------------------------------------------- routing: positive
def test_strategy_is_registered_and_existing_strategies_are_unchanged():
    assert "DETERMINISTIC_ONLY" in STRATEGIES
    assert {"LOCAL_FIRST", "LOCAL_ONLY", "HYBRID", "CLOUD_FIRST", "MANUAL"} <= STRATEGIES
    assert Policy().strategy == "LOCAL_FIRST"  # the default for production does not change
    assert Policy(strategy="DETERMINISTIC_ONLY").strategy == "DETERMINISTIC_ONLY"


def test_only_the_recipe_is_a_candidate_even_with_proven_locals_and_authorized_cloud():
    p = Policy(strategy="DETERMINISTIC_ONLY", cloud_authorized=True, cloud_token_budget=10**6, auto_escalation=True)
    d = route(TASK, [cloud(), local("a"), local("b"), recipe()], p, RES)
    assert [c.executor_id for c in d.candidates] == ["recipe:build_room"]
    assert d.chosen.tier == "DETERMINISTIC"
    assert d.rejected == {"a": "STRATEGY_EXCLUDES_LOCAL", "b": "STRATEGY_EXCLUDES_LOCAL",
                          "claude": "STRATEGY_EXCLUDES_CLOUD"}
    assert "refusal" not in d.to_dict()


# ------------------------------------------------------------------------------------------- routing: negative
@pytest.mark.parametrize("executors,why", [
    ([], {}),
    ([local(), cloud()], {"llama3": "STRATEGY_EXCLUDES_LOCAL", "claude": "STRATEGY_EXCLUDES_CLOUD"}),
    ([Executor("recipe:other", "deterministic", recipes=frozenset({"render_room"}))],
     {"recipe:other": "NO_RECIPE_FOR_TASK_TYPE"}),
    ([recipe(available=False)], {"recipe:build_room": "UNAVAILABLE"}),
])
def test_without_a_deterministic_capability_the_decision_is_a_typed_refusal_not_a_fallback(executors, why):
    d = route(TASK, executors, DET_ONLY, RES)
    assert d.chosen is None and d.candidates == ()
    assert d.rejected == why
    assert d.to_dict()["refusal"] == {"code": DETERMINISTIC_UNAVAILABLE, "task_type": BUILD, "fallback": "NONE"}


def test_cloud_authorization_never_reopens_models_under_deterministic_only():
    for kw in ({"cloud_authorized": True}, {"cloud_authorized": True, "cloud_token_budget": 99,
                                            "auto_escalation": True}):
        d = route(TASK, [cloud(), local()], Policy(strategy="DETERMINISTIC_ONLY", **kw), RES)
        assert d.chosen is None


def test_compat_other_strategies_keep_their_decision_shape_and_order():
    lf = Policy(strategy="LOCAL_FIRST", cloud_authorized=True, cloud_token_budget=10, auto_escalation=True)
    d = route(TASK, [cloud(), local(), recipe()], lf, RES)
    assert [c.tier for c in d.candidates] == ["DETERMINISTIC", "LOCAL_PROVEN", "CLOUD"]
    assert "refusal" not in d.to_dict()
    assert route(TASK, [local()], Policy(strategy="LOCAL_ONLY"), RES).chosen.executor_id == "llama3"


# ------------------------------------------------------------------------------------------- execution
def test_deterministic_run_calls_no_provider_and_records_executor_reason_and_zero_tokens(store):
    spy = Provider()
    seen = []

    def run_attempt(cand, feedback):
        seen.append(cand.kind)
        return AttemptOutcome("SUCCEEDED")  # a recipe: it never touches ``spy``

    d = route(TASK, [cloud(), local(), recipe()], DET_ONLY, RES)
    r = execute_with_recovery(d, run_attempt, store=store)
    assert r.status == "SUCCEEDED" and r.executed_by == "recipe:build_room" and r.executed_by_kind == "deterministic"
    assert seen == ["deterministic"] and spy.calls == 0 and r.cloud_tokens_measured == 0
    ev = events(store)
    assert [t for t, _ in ev] == ["ROUTING_DECIDED", "EXECUTION_ATTEMPT_STARTED", "TOKENS_CONSUMED",
                                  "EXECUTION_COMPLETED"]
    tokens = dict(ev)["TOKENS_CONSUMED"]
    assert tokens["measured"] == 0 and tokens["inference_calls"] == 0 and tokens["kind"] == "deterministic"
    done = dict(ev)["EXECUTION_COMPLETED"]
    assert done["executed_by_kind"] == "deterministic" and done["reason"] == "recipe automates task type"
    assert dict(ev)["ROUTING_DECIDED"]["policy"]["strategy"] == "DETERMINISTIC_ONLY"


def test_refusal_is_recorded_with_its_code_and_nothing_is_attempted(store):
    calls = []
    d = route(TASK, [local(), cloud()], DET_ONLY, RES)
    r = execute_with_recovery(d, lambda c, fb: calls.append(c) or AttemptOutcome("SUCCEEDED"), store=store)
    assert r.status == "REFUSED" and r.executed_by is None and calls == []
    ev = events(store)
    assert [t for t, _ in ev] == ["ROUTING_DECIDED", "ROUTING_REFUSED"]
    assert dict(ev)["ROUTING_REFUSED"]["refusal"]["code"] == DETERMINISTIC_UNAVAILABLE
    assert "EXECUTION_ESCALATED" not in dict(ev)


def test_a_failing_recipe_fails_closed_without_escalation_to_models(store):
    calls = []

    def run_attempt(cand, fb):
        calls.append(cand.kind)
        return AttemptOutcome("TOOL_ERROR", error="SketchUp not running")

    d = route(TASK, [recipe(), local(), cloud()],
              Policy(strategy="DETERMINISTIC_ONLY", cloud_authorized=True, cloud_token_budget=10**6,
                     auto_escalation=True), RES)
    r = execute_with_recovery(d, run_attempt, store=store)
    assert r.status == "FAILED" and set(calls) == {"deterministic"}
    types = [t for t, _ in events(store)]
    assert types[-1] == "EXECUTION_FAILED" and "EXECUTION_ESCALATED" not in types
    assert "EXECUTION_COMPLETED" not in types


def test_inference_reported_by_a_deterministic_executor_is_a_violation_not_a_success(store):
    d = route(TASK, [recipe()], DET_ONLY, RES)
    r = execute_with_recovery(d, lambda c, fb: AttemptOutcome("SUCCEEDED", tokens_measured=120), store=store)
    assert r.status == "FAILED"
    ev = events(store)
    assert dict(ev)["TOKENS_CONSUMED"]["inference_calls"] == 1
    assert any(p.get("error") == "INFRA:INFERENCE_IN_DETERMINISTIC_ONLY" for t, p in ev
               if t == "EXECUTION_ATTEMPT_FAILED")


def test_hand_built_decision_cannot_smuggle_a_model_into_a_deterministic_only_run(store):
    cands = (Candidate("recipe:build_room", "deterministic", "DETERMINISTIC", "x"),
             Candidate("llama3", "local", "LOCAL_PROVEN", "x"))
    d = RoutingDecision(TASK, DET_ONLY, cands, {})
    calls = []
    r = execute_with_recovery(d, lambda c, fb: calls.append(c) or AttemptOutcome("SUCCEEDED"), store=store)
    assert r.status == "REFUSED" and calls == []
    refused = dict(events(store))["ROUTING_REFUSED"]
    assert refused["refusal"]["code"] == "INCONSISTENT_DECISION"
    assert refused["rejected"] == {"llama3": "STRATEGY_EXCLUDES_NON_DETERMINISTIC"}


def test_manual_strategy_is_not_affected_by_the_new_strategy():
    d = route(TASK, [local("deepseek")], Policy(strategy="MANUAL", manual_executor="deepseek"), RES)
    assert d.chosen.executor_id == "deepseek" and d.chosen.tier == "MANUAL"


# ------------------------------------------------------------------------------------------- authorization
GLOBAL = Policy(strategy="LOCAL_FIRST", cloud_authorized=True, cloud_token_budget=5000, auto_escalation=True)


def test_request_policy_resets_the_global_authorization_and_rejects_it_in_project_settings():
    p = resolve_request_policy(GLOBAL, {"strategy": "LOCAL_ONLY"})
    assert (p.cloud_authorized, p.cloud_token_budget, p.auto_escalation) == (False, 0, False)
    assert p.strategy == "LOCAL_ONLY"  # the rest of the project settings still apply
    for key, val in (("cloud_authorized", True), ("cloud_token_budget", 9999), ("auto_escalation", True)):
        with pytest.raises(RoutingError):  # visible, not silently dropped
            resolve_request_policy(GLOBAL, {key: val})


def test_authorization_given_for_one_request_does_not_reach_the_next():
    first = resolve_request_policy(GLOBAL, None, {"cloud_authorized": True, "cloud_token_budget": 1000,
                                                  "auto_escalation": True})
    d1 = route(TASK, [cloud()], first, RES)
    assert d1.chosen is not None and d1.chosen.kind == "cloud"
    second = resolve_request_policy(GLOBAL, None)  # a later request, no grant
    d2 = route(TASK, [cloud()], second, RES)
    assert d2.chosen is None and d2.rejected == {"claude": "CLOUD_NOT_AUTHORIZED"}


def test_request_grant_needs_all_three_fields_to_open_cloud_under_local_first():
    for grant, why in [({"cloud_authorized": True}, "CLOUD_BUDGET_EXHAUSTED"),
                       ({"cloud_authorized": True, "cloud_token_budget": 10}, "AUTO_ESCALATION_DISABLED"),
                       ({"cloud_token_budget": 10, "auto_escalation": True}, "CLOUD_NOT_AUTHORIZED")]:
        d = route(TASK, [cloud()], resolve_request_policy(GLOBAL, None, grant), RES)
        assert d.chosen is None and d.rejected == {"claude": why}


@pytest.mark.parametrize("bad", [{"strategy": "LOCAL_ONLY"}, {"manual_executor": "x"}, {"unknown": 1}])
def test_request_grant_accepts_only_the_per_request_fields(bad):
    with pytest.raises(RoutingError):
        resolve_request_policy(GLOBAL, None, bad)


def test_unknown_project_keys_and_bad_strategies_are_still_rejected():
    with pytest.raises(RoutingError):
        resolve_request_policy(GLOBAL, {"unknown": 1})
    with pytest.raises(RoutingError):
        resolve_request_policy(GLOBAL, {"strategy": "YOLO"})


def test_legacy_resolve_policy_keeps_its_contract_for_the_settings_screens():
    # LF-07 settings (global/project cloud budget) still use resolve_policy; only request paths use the new function
    assert resolve_policy(GLOBAL, {"strategy": "LOCAL_ONLY"}).cloud_token_budget == 5000
    assert set(PER_REQUEST_FIELDS) == {"cloud_authorized", "cloud_token_budget", "auto_escalation"}


# ------------------------------------------------------------------------------------------- strict types (review 2)
@pytest.mark.parametrize("grant", [
    {"cloud_authorized": "false", "cloud_token_budget": 100},
    {"cloud_authorized": 1, "cloud_token_budget": 100},
    {"cloud_authorized": None, "cloud_token_budget": 100},
    {"cloud_authorized": True, "cloud_token_budget": True},
    {"cloud_authorized": True, "cloud_token_budget": 1.5},
    {"cloud_authorized": True, "cloud_token_budget": -1},
    {"cloud_authorized": True, "cloud_token_budget": 10**12},
    {"cloud_authorized": True, "cloud_token_budget": 10, "auto_escalation": "yes"},
])
def test_a_malformed_grant_is_rejected_never_treated_as_authorized(grant):
    with pytest.raises(RoutingError):
        resolve_request_policy(GLOBAL, None, grant)


@pytest.mark.parametrize("grant", [[("cloud_authorized", True)], "cloud_authorized", 7])
def test_the_grant_must_be_a_dict(grant):
    with pytest.raises(RoutingError):
        resolve_request_policy(GLOBAL, None, grant)


@pytest.mark.parametrize("overrides", [[("strategy", "LOCAL_ONLY")], "x", {"preferred": 5}])
def test_project_overrides_must_be_a_dict_with_well_typed_values(overrides):
    with pytest.raises(RoutingError):
        resolve_request_policy(GLOBAL, overrides)


def test_policy_itself_rejects_non_boolean_flags_and_oversized_budgets():
    for kw in ({"cloud_authorized": "false"}, {"auto_escalation": 1}, {"cloud_token_budget": True},
               {"cloud_token_budget": 10**12}):
        with pytest.raises(RoutingError):
            Policy(**kw)


def test_a_deterministic_run_under_other_strategies_keeps_the_previous_event_shape(store):
    d = route(TASK, [recipe()], Policy(strategy="LOCAL_FIRST"), RES)
    r = execute_with_recovery(d, lambda c, fb: AttemptOutcome("SUCCEEDED"), store=store)
    assert r.status == "SUCCEEDED"
    assert [t for t, _ in events(store)] == ["ROUTING_DECIDED", "EXECUTION_ATTEMPT_STARTED", "EXECUTION_COMPLETED"]


def test_negative_token_counts_do_not_hide_inference_under_deterministic_only(store):
    d = route(TASK, [recipe()], DET_ONLY, RES)
    r = execute_with_recovery(d, lambda c, fb: AttemptOutcome("SUCCEEDED", tokens_measured=-5, tokens_estimated=5),
                              store=store)
    assert r.status == "FAILED"
    assert dict(events(store))["TOKENS_CONSUMED"]["inference_calls"] == 1


# ------------------------------------------------------------------------------------------- review 3
def test_negative_or_non_integer_token_counts_never_refill_the_cloud_budget(store):
    p = Policy(strategy="CLOUD_FIRST", cloud_authorized=True, cloud_token_budget=1000)
    d = route(TASK, [cloud()], p, RES)
    r = execute_with_recovery(d, lambda c, fb: AttemptOutcome("SUCCEEDED", tokens_measured=-10**9), store=store)
    assert r.status == "FAILED" and r.cloud_tokens_measured >= 0
    errors = [p_.get("error") for t, p_ in events(store) if t == "EXECUTION_ATTEMPT_FAILED"]
    assert "INFRA:INVALID_TOKEN_COUNT" in errors
    for bad in (1.5, True, "7"):
        r = execute_with_recovery(d, lambda c, fb, b=bad: AttemptOutcome("SUCCEEDED", tokens_estimated=b),
                                  store=store, run_id=f"bad-{bad}")
        assert r.status == "FAILED"


@pytest.mark.parametrize("kw", [
    {"min_success_rate": True}, {"min_success_rate": "0.5"}, {"max_recent_failures": -1},
    {"max_recent_failures": True}, {"manual_executor": 5}, {"manual_executor": ""}, {"preferred": ["a"]},
    {"preferred": (1,)},
])
def test_policy_validates_every_field_so_a_bad_setting_cannot_deny_service(kw):
    with pytest.raises(RoutingError):
        Policy(**kw)


def test_the_legacy_resolve_policy_is_documented_as_inheriting_authorization():
    assert "LEGACY" in resolve_policy.__doc__ and "resolve_request_policy" in resolve_policy.__doc__
