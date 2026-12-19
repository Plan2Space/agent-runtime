"""Completion Registry: imports the matrix export, answers agents, keeps an append-only history. Synthetic data."""
from __future__ import annotations

import sqlite3

import pytest

from agent_runtime.completion_registry import CompletionRegistry


def req(requirement_id, status="NOT_STARTED", **more):
    base = {"requirement_id": requirement_id, "title": f"titulo {requirement_id}", "program": "hermes", "priority": "P0",
            "owner": "F", "lifecycle_status": status, "evidence_level": "nenhuma", "proven": False,
            "homologated": status == "DONE", "approval_status": None, "paused": False, "partial": False,
            "category": "operacional", "dependencies": [], "current": None, "next_step": None, "tests": None,
            "evidence_refs": None, "related_prs": None, "head_sha": None, "acceptance_criteria": "funciona"}
    return {**base, **more}


def snapshot(*requirements, at="2026-12-19T10:00:00.000Z", commit="a" * 40):
    return {"schema": "p2s.completion-export.v1", "generated_at": at, "source": {"commit": commit},
            "definition_of_done": {"operacional": {"nome": "Operacional", "etapas": ["definido", "testado"]}},
            "requirements": list(requirements)}


LATER = "2026-12-19T11:00:00.000Z"


@pytest.fixture
def registry(tmp_path):
    return CompletionRegistry(tmp_path / "completion.db", clock=lambda: 1000.0)


def test_before_any_import_every_answer_says_unavailable_and_never_zero(registry):
    assert registry.get_completion_status() == {"outcome": "unavailable"}
    assert registry.list_requirements() == {"outcome": "unavailable"}


def test_queries_say_where_and_when_the_answer_comes_from(registry):
    assert registry.import_snapshot(snapshot(req("H-1", "DONE"), req("H-2", "BLOCKED")))["outcome"] == "imported"
    got = registry.list_requirements(status="BLOCKED")
    assert [r["requirement_id"] for r in got["requirements"]] == ["H-2"]
    assert got["as_of"] == {"generated_at": "2026-12-19T10:00:00.000Z", "commit": "a" * 40, "imported_at": 1000.0}
    assert registry.get_requirement("H-1")["requirement"]["homologated"] is True
    assert registry.get_requirement("nope")["outcome"] == "not_found"
    assert registry.get_definition_of_done("H-1")["definition_of_done"]["etapas"] == ["definido", "testado"]
    assert [r["requirement_id"] for r in registry.get_blockers()["requirements"]] == ["H-2"]
    assert registry.get_evidence("H-1")["evidence"]["evidence_level"] == "nenhuma"


def test_counts_keep_proven_and_homologated_apart(registry):
    registry.import_snapshot(snapshot(req("H-1", "DONE", proven=True), req("H-2", "REAL_TESTED", proven=True), req("H-3")))
    got = registry.get_completion_status()
    assert (got["total"], got["proven"], got["homologated"]) == (3, 2, 1)
    assert registry.get_program_summary()["programs"]["hermes"] == {"total": 3, "proven": 2, "homologated": 1}


def test_changes_are_recorded_once_and_a_removal_is_not_silent(registry):
    registry.import_snapshot(snapshot(req("H-1"), req("H-2")))
    second = snapshot(req("H-1", "IMPLEMENTED", head_sha="b" * 40), at=LATER)
    assert registry.import_snapshot(second) == {"outcome": "imported", "changes": 3}
    assert registry.import_snapshot(second) == {"outcome": "unchanged", "changes": 0}
    changes = [(c["requirement_id"], c["field"], c["old"], c["new"]) for c in registry.get_recent_changes()["changes"]]
    assert ("H-2", "removed", "NOT_STARTED", None) in changes
    assert ("H-1", "lifecycle_status", "NOT_STARTED", "IMPLEMENTED") in changes


def test_an_older_snapshot_never_overwrites_a_newer_one(registry):
    registry.import_snapshot(snapshot(req("H-1", "DONE"), at=LATER))
    assert registry.import_snapshot(snapshot(req("H-1")))["outcome"] == "stale"
    assert registry.get_requirement("H-1")["requirement"]["lifecycle_status"] == "DONE"


@pytest.mark.parametrize("bad", [
    {"schema": "other"},
    snapshot(req("H-1"), req("H-1")),
    snapshot(req("H-1", "FEITO")),
    snapshot(req("H-1", homologated=True)),
    snapshot(req("H-1"), at="ontem"),
])
def test_an_invalid_snapshot_is_refused_whole(registry, bad):
    assert registry.import_snapshot(bad)["outcome"] == "invalid"
    assert registry.get_completion_status() == {"outcome": "unavailable"}


def test_a_proposal_is_kept_and_changes_no_state(registry):
    registry.import_snapshot(snapshot(req("H-1")))
    got = registry.propose_status_update("H-1", "DONE", author="claude:haiku", reason="pronto ghp_" + "x" * 30,
                                         evidence_ref="abn#1")
    assert got == {"outcome": "recorded", "applied": False}
    assert registry.get_requirement("H-1")["requirement"]["lifecycle_status"] == "NOT_STARTED"
    proposal = registry.get_recent_changes()["changes"][0]
    assert (proposal["kind"], proposal["new"], proposal["author"]) == ("proposal", "DONE", "claude:haiku")
    assert "ghp_" not in proposal["reason"]
    assert registry.propose_status_update("H-9", "DONE", author="a", reason="b")["outcome"] == "not_found"
    assert registry.propose_status_update("H-1", "PRONTO", author="a", reason="b")["outcome"] == "invalid"


def test_history_cannot_be_rewritten_and_survives_a_new_instance(registry, tmp_path):
    registry.import_snapshot(snapshot(req("H-1")))
    again = CompletionRegistry(tmp_path / "completion.db")
    assert again.get_completion_status()["total"] == 1
    again.import_snapshot(snapshot(req("H-1", "DONE"), at=LATER))
    db = sqlite3.connect(tmp_path / "completion.db")
    for statement in ("DELETE FROM history", "UPDATE history SET new = 'x'"):
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(statement)
    db.close()
