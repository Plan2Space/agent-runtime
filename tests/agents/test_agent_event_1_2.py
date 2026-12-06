"""agent_event 1.2 (MISSION-CONTROL-002 MC-R25): optional correlation/progress fields, validated when present."""

import json
from pathlib import Path

import pytest

from agent_runtime.agents.events import (
    ACTIVITY_STATES,
    AGENT_EVENT_SCHEMA,
    RecordError,
    validate_agent_event,
)

SCHEMA = Path(__file__).resolve().parents[2] / "docs" / "contracts" / "agent_event.v1.schema.json"


def _base(**extra):
    e = {"schema": "agent_event/1.2", "event_id": "e", "ts": "2026-12-05T12:00:00Z", "run_id": "r", "task_id": "T-1",
         "agent": "claude", "model": "m", "repo": "o/r", "worktree": "w", "type": "RUN_STARTED", "status": "running",
         "attempt": 0, "max_attempts": 1, "duration_s": None, "head_sha": None, "pr": None, "error": None,
         "tests": None, "evidence": []}
    e.update(extra)
    return e


def test_emitter_version_is_1_2():
    assert AGENT_EVENT_SCHEMA == "agent_event/1.2"


def test_1_0_and_1_1_records_without_new_fields_still_validate():
    for v in ("agent_event/1.0", "agent_event/1.1"):
        validate_agent_event(_base(schema=v))


def test_full_correlation_record_validates():
    validate_agent_event(_base(session_id="P2S-S1-A", parent_run_id="r0", executor_id="vray-gpu", provider="claude",
                               activity_state="RUNNING", current_stage="render", progress_current=5,
                               progress_total=8, progress_unit="cameras", started_at="2026-12-05T11:00:00Z",
                               last_heartbeat_at="2026-12-05T11:59:58+00:00", blocked_reason=None,
                               resource_claims=["gpu.lock"], artifact_refs=["renders/cam5.png"]))


def test_null_new_fields_mean_unknown_and_validate():
    validate_agent_event(_base(session_id=None, activity_state=None, progress_current=None, artifact_refs=None))


@pytest.mark.parametrize("extra", [
    {"activity_state": "BUSY"},
    {"session_id": ""},
    {"executor_id": 3},
    {"progress_current": 1},                                         # no unit: no unitless percentage
    {"progress_current": 9, "progress_total": 8, "progress_unit": "cameras"},
    {"progress_current": -1, "progress_unit": "x"},
    {"progress_total": True, "progress_unit": "x"},
    {"started_at": "2026-12-05T11:00:00-03:00"},
    {"last_heartbeat_at": "yesterday"},
    {"resource_claims": "gpu.lock"},
    {"resource_claims": [""]},
    {"artifact_refs": ["C:/abs.png"]},
    {"artifact_refs": ["../escape.png"]},
])
def test_invalid_new_fields_are_rejected(extra):
    with pytest.raises(RecordError):
        validate_agent_event(_base(**extra))


def test_schema_and_validator_agree_on_activity_states():
    s = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert set(s["properties"]["activity_state"]["enum"]) - {None} == ACTIVITY_STATES
    assert not {"session_id", "activity_state", "progress_unit"} & set(s["required"])
