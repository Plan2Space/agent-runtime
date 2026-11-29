"""design_request/1.x contract: validation, compatibility, idempotency, refinement and the Task Router bridge."""
import copy
import json
from pathlib import Path

import pytest

from agent_runtime.design_request import (
    ALLOWED,
    OPERATIONS,
    OPTIONAL,
    REQUIRED,
    DesignRequest,
    DesignRequestError,
    idempotency_key,
    policy_from_request,
    validate,
)
from agent_runtime.routing import Executor, Policy, Resources, Task, route

SHA = "a" * 64
SCHEMA = json.loads((Path(__file__).parents[1] / "docs" / "contracts" / "design_request.v1.schema.json")
                    .read_text(encoding="utf-8"))
CLOUD = Executor("claude", "cloud", model="claude", tools=frozenset({"build"}))
TASK = Task("t1", "build", 1, frozenset({"build"}))
GLOBAL = Policy(strategy="LOCAL_FIRST", cloud_authorized=True, cloud_token_budget=5000, auto_escalation=True)


def base(**kw):
    doc = {
        "schema": "design_request/1.0", "request_id": "req-001", "created_at": "2026-11-29T10:00:00-03:00",
        "project_id": "proj-living", "floor_plan_id": "plan-74", "room_id": "suite-01", "conversation_id": "conv-1",
        "operation": "GENERATE",
        "requirements": [{"id": "r1", "text": "cama de casal com cabeceira alta", "mandatory": True}],
        "styles": [{"style_profile_id": "industrial-premium", "version": "1.2.0", "precedence": 1}],
        "references": [{"asset_id": "img-1", "sha256": SHA, "purpose": "ENVIRONMENT", "media_type": "image/png"}],
        "constraints": {"preserve_layout": False, "locked_element_ids": ["door_o002"]},
        "materials": [{"material_id": "walnut", "version": "3"}],
        "furniture": [{"furniture_id": "bed-queen", "version": "2"}],
        "policy": {"strategy": "LOCAL_ONLY"}, "validation": {"scope": "BOTH"},
        "provenance": {"origin": "USER_CHAT", "source_artifact": None},
    }
    doc.update(kw)
    return doc


def codes(doc):
    return {e["code"] for e in validate(doc)}


# ------------------------------------------------------------------------------------------------- positive
def test_a_complete_request_is_valid_and_gets_a_stable_key():
    req = DesignRequest.from_dict(base())
    assert req.operation == "GENERATE" and len(req.idempotency_key) == 64 and req.parent_run_id is None


def test_minimal_request_is_valid():
    doc = {k: v for k, v in base().items() if k in REQUIRED}
    assert validate(doc) == []


@pytest.mark.parametrize("op", OPERATIONS)
def test_every_operation_is_accepted_when_its_preconditions_hold(op):
    doc = base(operation=op)
    if op in ("REFINE", "COMPARE"):
        doc["refinement"] = {"parent_run_id": "run-0", "parent_sha256": SHA}
    assert validate(doc) == []


# ------------------------------------------------------------------------------------------------- negative
@pytest.mark.parametrize("key", REQUIRED)
def test_each_required_field_is_enforced(key):
    doc = base()
    del doc[key]
    assert "MISSING_FIELD" in codes(doc)


@pytest.mark.parametrize("mutate,code", [
    (lambda d: d.update(operation="DELETE_EVERYTHING"), "BAD_OPERATION"),
    (lambda d: d.update(created_at="yesterday"), "BAD_TIME"),
    (lambda d: d.update(room_id="../etc/passwd"), "BAD_ID"),
    (lambda d: d.update(surprise=1), "UNKNOWN_FIELD"),
    (lambda d: d["references"][0].update(sha256="xyz"), "BAD_HASH"),
    (lambda d: d["references"][0].update(purpose="VIBES"), "BAD_PURPOSE"),
    (lambda d: d["styles"][0].pop("version"), "MISSING_VERSION"),
    (lambda d: d["styles"][0].update(precedence=0), "BAD_PRECEDENCE"),
    (lambda d: d["materials"][0].pop("version"), "MISSING_VERSION"),
    (lambda d: d["requirements"][0].update(text=" "), "BAD_REQUIREMENT"),
    (lambda d: d["policy"].update(strategy="CLOUD_FIRST"), "BAD_STRATEGY"),
    (lambda d: d["policy"].update(strategy="HYBRID"), "BAD_STRATEGY"),
    (lambda d: d.update(validation={"scope": "VIBES"}), "BAD_VALIDATION"),
    (lambda d: d["provenance"].update(origin="MAGIC"), "BAD_PROVENANCE"),
    (lambda d: d.update(operation="REFINE"), "MISSING_PARENT"),
    (lambda d: d.update(refinement={"parent_run_id": "r"}), "BAD_PARENT"),
    (lambda d: d.update(schema="design_request/2.0"), "INCOMPATIBLE_MAJOR"),
    (lambda d: d.update(schema="design/1.0"), "BAD_SCHEMA"),
])
def test_invalid_requests_are_rejected_with_a_typed_code(mutate, code):
    doc = base()
    mutate(doc)
    assert code in codes(doc)


def test_non_object_input_is_a_typed_error_not_an_exception():
    for bad in (None, [], "x", 3):
        assert validate(bad)[0]["code"] == "BAD_TYPE"
    with pytest.raises(DesignRequestError) as exc:
        DesignRequest.from_dict({})
    assert any(e["code"] == "MISSING_FIELD" for e in exc.value.errors)


def test_two_styles_cannot_share_a_precedence():
    doc = base(styles=[{"style_profile_id": "a", "version": "1", "precedence": 1},
                       {"style_profile_id": "b", "version": "1", "precedence": 1}])
    assert "AMBIGUOUS_PRECEDENCE" in codes(doc)


def test_a_newer_minor_of_the_same_major_is_compatible():
    assert validate(base(schema="design_request/1.7")) == []


# ------------------------------------------------------------------------------------------------- idempotency
def test_same_intent_has_the_same_key_even_with_other_request_id_time_conversation_or_provenance():
    a = base()
    b = base(request_id="req-002", created_at="2026-11-30T09:00:00Z", conversation_id="conv-9",
             provenance={"origin": "COMMAND"}, extensions={"x": 1})
    assert idempotency_key(a) == idempotency_key(b)


def test_different_intent_has_a_different_key():
    other = base(requirements=[{"id": "r1", "text": "outra coisa", "mandatory": True}])
    assert idempotency_key(base()) != idempotency_key(other)


def test_a_wrong_declared_key_is_rejected_and_a_right_one_is_accepted():
    doc = base()
    doc["idempotency_key"] = "0" * 64
    assert "IDEMPOTENCY_MISMATCH" in codes(doc)
    doc["idempotency_key"] = idempotency_key(base())
    assert validate(doc) == []


# ------------------------------------------------------------------------------------------------- refinement
def test_refinement_carries_its_parent_run_and_hash():
    doc = base(operation="REFINE", refinement={"parent_run_id": "run-0007", "parent_sha256": SHA})
    assert DesignRequest.from_dict(doc).parent_run_id == "run-0007"
    assert idempotency_key(doc) != idempotency_key(base())


# ------------------------------------------------------------------------------------------------- authorization
def test_authorization_is_rejected_for_strategies_that_never_reach_a_provider():
    for strategy in ("DETERMINISTIC_ONLY", "LOCAL_ONLY"):
        doc = base(policy={"strategy": strategy, "authorization": {"cloud_authorized": True}})
        assert "AUTHORIZATION_NOT_APPLICABLE" in codes(doc)


def test_authorization_accepts_only_its_three_fields():
    doc = base(policy={"strategy": "LOCAL_FIRST", "authorization": {"cloud_authorized": True, "model": "x"}})
    assert "BAD_AUTHORIZATION" in codes(doc)
    doc = base(policy={"strategy": "LOCAL_FIRST", "authorization": {"cloud_token_budget": -1}})
    assert "BAD_AUTHORIZATION" in codes(doc)


def test_request_authorization_opens_cloud_for_that_request_only():
    granted = DesignRequest.from_dict(base(policy={"strategy": "LOCAL_FIRST", "authorization": {
        "cloud_authorized": True, "cloud_token_budget": 1000, "auto_escalation": True}}))
    p1 = policy_from_request(granted, GLOBAL)
    assert route(TASK, [CLOUD], p1, Resources(0)).chosen.kind == "cloud"
    later = DesignRequest.from_dict(base(policy={"strategy": "LOCAL_FIRST"}, request_id="req-002"))
    p2 = policy_from_request(later, GLOBAL, {"cloud_authorized": True, "cloud_token_budget": 99})
    assert (p2.cloud_authorized, p2.cloud_token_budget, p2.auto_escalation) == (False, 0, False)
    assert route(TASK, [CLOUD], p2, Resources(0)).rejected == {"claude": "CLOUD_NOT_AUTHORIZED"}


def test_the_request_strategy_wins_over_the_project_override():
    req = DesignRequest.from_dict(base(policy={"strategy": "DETERMINISTIC_ONLY"}))
    assert policy_from_request(req, GLOBAL, {"strategy": "HYBRID"}).strategy == "DETERMINISTIC_ONLY"


# ------------------------------------------------------------------------------------------------- schema file
def test_schema_file_and_validator_agree_on_fields():
    assert set(SCHEMA["required"]) == set(REQUIRED)
    assert set(SCHEMA["properties"]) == set(ALLOWED) == set(REQUIRED) | set(OPTIONAL)
    assert set(SCHEMA["properties"]["operation"]["enum"]) == set(OPERATIONS)
    assert SCHEMA["properties"]["policy"]["properties"]["strategy"]["enum"] == [
        "DETERMINISTIC_ONLY", "LOCAL_ONLY", "LOCAL_FIRST"]
    assert SCHEMA["additionalProperties"] is False


def test_from_dict_copies_so_later_mutation_does_not_change_the_request():
    doc = base()
    req = DesignRequest.from_dict(doc)
    snapshot = copy.deepcopy(req.data)
    doc["requirements"].clear()
    assert req.data == snapshot
