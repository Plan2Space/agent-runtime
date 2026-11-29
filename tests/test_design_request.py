"""design_request/1.x contract: validation, compatibility, idempotency, refinement and the Task Router bridge."""
import copy
import json
from pathlib import Path

import pytest

from agent_runtime.design_request import (
    ALLOWED,
    SUB_KEYS,
    OPERATIONS,
    OPTIONAL,
    REQUIRED,
    DesignRequest,
    DesignRequestError,
    idempotency_key,
    policy_from_request,
    validate,
)
from agent_runtime.routing import MAX_CLOUD_TOKEN_BUDGET, Executor, Policy, Resources, RoutingError, Task, route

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
    (lambda d: d.update(refinement={"parent_run_id": "r"}), "BAD_HASH"),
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
    assert "UNKNOWN_FIELD" in codes(doc)
    doc = base(policy={"strategy": "LOCAL_FIRST", "authorization": {"cloud_token_budget": -1}})
    assert "BAD_AUTHORIZATION" in codes(doc)


def test_request_authorization_opens_cloud_for_that_request_only():
    granted = DesignRequest.from_dict(base(policy={"strategy": "LOCAL_FIRST", "authorization": {
        "cloud_authorized": True, "cloud_token_budget": 1000, "auto_escalation": True}}))
    p1 = policy_from_request(granted, GLOBAL)
    assert route(TASK, [CLOUD], p1, Resources(0)).chosen.kind == "cloud"
    later = DesignRequest.from_dict(base(policy={"strategy": "LOCAL_FIRST"}, request_id="req-002"))
    with pytest.raises(RoutingError):  # a grant stored in project settings is refused, not inherited
        policy_from_request(later, GLOBAL, {"cloud_authorized": True, "cloud_token_budget": 99})
    p2 = policy_from_request(later, GLOBAL)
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
    for name in ("policy", "provenance", "refinement", "validation"):
        assert set(SCHEMA["properties"][name]["properties"]) == SUB_KEYS[name], name
        assert SCHEMA["properties"][name]["additionalProperties"] is False, name
    auth = SCHEMA["properties"]["policy"]["properties"]["authorization"]
    assert set(auth["properties"]) == SUB_KEYS["authorization"]
    assert auth["properties"]["cloud_token_budget"]["maximum"] == MAX_CLOUD_TOKEN_BUDGET
    for name, kind in (("requirements", "requirement"), ("styles", "style"), ("references", "reference"),
                       ("materials", "material"), ("furniture", "furniture")):
        item = SCHEMA["properties"][name]["items"]
        assert set(item["properties"]) == SUB_KEYS[kind] and item["additionalProperties"] is False, name
    assert SCHEMA["properties"]["policy"]["properties"]["strategy"]["enum"] == [
        "DETERMINISTIC_ONLY", "LOCAL_ONLY", "LOCAL_FIRST"]
    assert SCHEMA["additionalProperties"] is False


def test_from_dict_copies_so_later_mutation_does_not_change_the_request():
    doc = base()
    req = DesignRequest.from_dict(doc)
    snapshot = copy.deepcopy(req.data)
    doc["requirements"].clear()
    assert req.data == snapshot


# ------------------------------------------------------------------------------------------------- review 2: robustness
HOSTILE = [
    base(styles=[{"style_profile_id": "a", "version": "1", "precedence": [1]},
                 {"style_profile_id": "b", "version": "1", "precedence": 2}]),
    base(preferences={1: "a", "b": 2}),
    base(preferences={"x": {1, 2}}),
    base(preferences={"x": float("nan")}),
    base(preferences={"x": float("inf")}),
    base(requirements=[{"id": "r1", "text": "x" * 10**6, "mandatory": True}]),
    base(requirements=[{"id": f"r{i}", "text": "x", "mandatory": True} for i in range(5000)]),
    base(extensions={"blob": "y" * 8000, "more": ["z" * 8000] * 5}),
    base(constraints={"locked_element_ids": [["nested"]]}),
    base(constraints=[1, 2]),
    base(policy=None), base(policy="LOCAL_ONLY"), base(provenance=[]), base(refinement=7), base(validation="BOTH"),
    base(references=[None, 3, "x"]), base(styles={"a": 1}), base(materials="walnut"),
    {"schema": None}, {1: 2}, None, b"bytes", float("nan"), object(),
]


@pytest.mark.parametrize("doc", HOSTILE, ids=range(len(HOSTILE)))
def test_validate_never_raises_and_always_reports_a_typed_error_for_hostile_input(doc):
    errs = validate(doc)
    assert errs and all({"code", "path", "message"} <= set(e) for e in errs)
    with pytest.raises(DesignRequestError):
        DesignRequest.from_dict(doc)


def test_very_deep_nesting_and_cycles_are_rejected_without_a_recursion_error():
    deep = cur = {}
    for _ in range(5000):
        cur["k"] = {}
        cur = cur["k"]
    assert "TOO_DEEP" in codes(base(preferences=deep))
    cyc = {}
    cyc["self"] = cyc
    assert "TOO_DEEP" in codes(base(preferences=cyc))


@pytest.mark.parametrize("mutate,code", [
    (lambda d: d.update(project_id="abc\n"), "BAD_ID"),
    (lambda d: d["references"][0].update(sha256="a" * 64 + "\n"), "BAD_HASH"),
    (lambda d: d.update(created_at="2026-11-29T10:00:00Z\n"), "BAD_TIME"),
    (lambda d: d.update(room_id="a:b"), "BAD_ID"),
    (lambda d: d.update(room_id="NUL"), "BAD_ID"),
    (lambda d: d.update(room_id="con.txt"), "BAD_ID"),
    (lambda d: d.update(room_id="room."), "BAD_ID"),
    (lambda d: d.update(room_id="a/b"), "BAD_ID"),
    (lambda d: d.update(operation="REFINE", refinement={"parent_run_id": "../../etc/passwd", "parent_sha256": SHA}),
     "BAD_ID"),
    (lambda d: d["provenance"].update(source_artifact={"run_id": "..\\x", "sha256": SHA}), "BAD_ID"),
    (lambda d: d["styles"][0].update(version="x" * 65), "MISSING_VERSION"),
    (lambda d: d["references"][0].update(media_type="not a type"), "BAD_MEDIA_TYPE"),
    (lambda d: d["policy"].update(cloud_authorized=True), "UNKNOWN_FIELD"),
    (lambda d: d["provenance"].update(extra=1), "UNKNOWN_FIELD"),
    (lambda d: d["validation"].update(extra=1), "UNKNOWN_FIELD"),
    (lambda d: d["styles"][0].update(extra=1), "UNKNOWN_FIELD"),
    (lambda d: d["requirements"][0].update(extra=1), "UNKNOWN_FIELD"),
    (lambda d: d["constraints"].update(extra=1), "UNKNOWN_FIELD"),
    (lambda d: d["requirements"].append(dict(d["requirements"][0])), "DUPLICATE_ID"),
    (lambda d: d["materials"].append(dict(d["materials"][0])), "DUPLICATE_ID"),
    (lambda d: d["requirements"][0].update(mandatory=1), "BAD_REQUIREMENT"),
    (lambda d: d["styles"][0].update(precedence=True), "BAD_PRECEDENCE"),
])
def test_identifiers_hashes_and_sub_objects_are_strict(mutate, code):
    doc = base()
    mutate(doc)
    assert code in codes(doc)


@pytest.mark.parametrize("auth", [
    {"cloud_authorized": "false"}, {"cloud_authorized": 1}, {"cloud_authorized": None},
    {"cloud_token_budget": True}, {"cloud_token_budget": 10**12}, {"cloud_token_budget": 1.5},
    {"auto_escalation": "yes"},
])
def test_authorization_types_are_strict_in_the_contract(auth):
    assert "BAD_AUTHORIZATION" in codes(base(policy={"strategy": "LOCAL_FIRST", "authorization": auth}))


def test_idempotency_key_ignores_list_order_number_spelling_and_minor_version():
    a = base(styles=[{"style_profile_id": "a", "version": "1", "precedence": 1},
                     {"style_profile_id": "b", "version": "1", "precedence": 2}], preferences={"w": 1})
    b = base(styles=[{"style_profile_id": "b", "version": "1", "precedence": 2},
                     {"style_profile_id": "a", "version": "1", "precedence": 1}], preferences={"w": 1.0},
             schema="design_request/1.3")
    assert idempotency_key(a) == idempotency_key(b)
    c = copy.deepcopy(a)
    c["styles"][0]["precedence"], c["styles"][1]["precedence"] = 2, 1
    assert idempotency_key(a) != idempotency_key(c)  # precedence is semantic


def test_idempotency_key_includes_the_authorization_and_excludes_the_conversation_by_decision():
    plain = base(policy={"strategy": "LOCAL_FIRST"})
    granted = base(policy={"strategy": "LOCAL_FIRST", "authorization": {
        "cloud_authorized": True, "cloud_token_budget": 10, "auto_escalation": True}})
    assert idempotency_key(plain) != idempotency_key(granted)  # a local run is never reused as an authorized one
    assert idempotency_key(base()) == idempotency_key(base(conversation_id="another-conversation"))


def test_idempotency_key_of_an_unprocessable_document_is_a_typed_error():
    with pytest.raises(DesignRequestError):
        idempotency_key(base(preferences={1: "a", "b": 2}))


def test_the_stored_request_cannot_be_mutated_through_data():
    req = DesignRequest.from_dict(base())
    req.data["policy"]["strategy"] = "LOCAL_FIRST"  # a copy: no effect
    assert req.data["policy"]["strategy"] == "LOCAL_ONLY"


def test_policy_from_request_revalidates_a_tampered_request():
    forged_doc = base(policy={"strategy": "LOCAL_FIRST",
                              "authorization": {"cloud_authorized": "false", "cloud_token_budget": 100}})
    forged = DesignRequest(_raw=json.dumps(forged_doc), idempotency_key="0" * 64)
    with pytest.raises(DesignRequestError):
        policy_from_request(forged, GLOBAL)


# ------------------------------------------------------------------------------------------------- review 3
@pytest.mark.parametrize("field,value,code", [
    ("created_at", "٢٠٢٦-01-01T00:00:00Z", "BAD_TIME"),
    ("created_at", "2026-13-45T99:99:99Z", "BAD_TIME"),
    ("created_at", "2026-02-30T10:00:00Z", "BAD_TIME"),
    ("schema", "design_request/١.٠", "BAD_SCHEMA"),
])
def test_dates_and_versions_are_ascii_and_real(field, value, code):
    assert code in codes(base(**{field: value}))


def test_a_real_timestamp_with_zone_or_z_is_accepted():
    for ts in ("2026-11-29T10:00:00Z", "2026-11-29T10:00:00.123+00:00", "2026-11-29T10:00:00-03:00"):
        assert validate(base(created_at=ts)) == []


def test_node_count_and_key_length_are_bounded_while_walking():
    wide = {f"k{i}": i for i in range(30000)}
    assert "TOO_LARGE" in codes(base(preferences=wide))
    assert "BAD_KEY" in codes(base(preferences={"k" * 200: 1}))


def test_ids_may_not_start_with_underscore_or_dash():
    assert "BAD_ID" in codes(base(room_id="_x"))
    assert "BAD_ID" in codes(base(room_id="-x"))
