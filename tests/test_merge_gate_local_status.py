"""merge gate: every Plan2Space repo requires the commit status p2s/local-gate at the exact HEAD (Actions is off). Additive: check-runs, review,
approval and the HIGH rule stay as they were."""
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_merge_gate import (CFG, GREEN, H1, H2, HIGH_FILES, MEDIUM_FILES, FakeGitHub, canned, rest,  # noqa: E402
                             review, snap)

from agent_runtime.local_gate import CONTEXT  # noqa: E402
from agent_runtime.merge_gate import GateStatus, local_gate_reasons, run_gate  # noqa: E402

PRIVATE = ["Plan2Space/engineering-specs", "Plan2Space/evidence", "Plan2Space/sketchup-mcp-next"]
BOT = "gate-publisher"
RED = [{"name": "test", "status": "completed", "conclusion": "failure"}]


def st(state="success", sha=H1, login=BOT, context=CONTEXT, at="2026-11-30T00:00:01Z", sid=1):
    return {"state": state, "context": context, "creator": {"login": login}, "created_at": at, "id": sid,
            "url": f"https://api.github.com/repos/o/r/statuses/{sha}"}


def go(statuses, repo=PRIVATE[1], checks=(), publishers=(BOT,), again=None, **kw):
    first = replace(snap(checks=checks, **kw), repo=repo, statuses=list(statuses))
    gh = FakeGitHub(first, *([again(first)] if again else []))
    r = run_gate(gh, None, repo, 7, approvers=CFG, execute=True, local_gate_publishers=publishers)
    return r, gh


@pytest.mark.parametrize("repo", PRIVATE)
def test_success_at_head_passes_without_any_check_run(repo):
    r, gh = go([st()], repo=repo)
    assert r.ci_state == "success"
    if repo == PRIVATE[0]:                                  # specs are always HIGH: certified, never merged here
        assert r.status == GateStatus.HIGH_HUMAN_ONLY and not gh.merges
    else:
        assert r.status == GateStatus.MERGED and gh.merges == [(repo, 7, H1)]


@pytest.mark.parametrize("statuses", [
    [], [st("pending")], [st("failure")], [st("error")], [st("weird")], [st(sha=H2)], [st(login="someone")],
    [st(context="other/ci")], [st(sid=1), st("failure", sid=2)], [st(sid=1), st("success", login="someone", sid=2)],
    [{**st(), "creator": None}], [{**st(), "url": None}]],
    ids=["absent", "pending", "failure", "error", "unknown", "other-sha", "author", "context", "newer-failure",
         "newer-from-other", "no-creator", "no-url"])
@pytest.mark.parametrize("repo", PRIVATE)
@pytest.mark.parametrize("checks", [GREEN, ()], ids=["green-checks", "no-checks"])
def test_anything_else_blocks(repo, checks, statuses):
    r, gh = go(statuses, repo=repo, checks=checks)
    assert r.status == GateStatus.NOT_ELIGIBLE and gh.merges == []
    assert any(CONTEXT in x for x in r.reasons)


def test_order_of_the_list_does_not_matter_the_newest_decides():
    assert go([st("failure", sid=1), st(sid=2)])[0].status == GateStatus.MERGED
    assert go([st(sid=2), st("failure", sid=1)])[0].status == GateStatus.MERGED
    assert go([st("failure", sid=2), st(sid=1)])[0].status == GateStatus.NOT_ELIGIBLE


def test_no_publisher_configured_blocks():
    assert go([st()], publishers=())[0].status == GateStatus.NOT_ELIGIBLE


def test_publisher_login_is_case_insensitive():
    assert go([st(login="Gate-Publisher")])[0].status == GateStatus.MERGED


@pytest.mark.parametrize("checks", [RED, [{"name": "t", "status": "in_progress", "conclusion": None}]])
def test_a_red_or_pending_check_run_still_blocks_a_private_repo(checks):
    r, gh = go([st()], checks=checks)
    assert r.status == GateStatus.NOT_ELIGIBLE and not gh.merges


@pytest.mark.parametrize("repo", ["example-org/agent-bar", "example-org/agent-runtime"])  # outside Plan2Space
def test_repos_outside_plan2space_keep_using_check_runs_only(repo):
    assert go([], repo=repo, checks=GREEN)[0].status == GateStatus.MERGED
    assert go([st()], repo=repo, checks=())[0].status == GateStatus.NOT_ELIGIBLE
    assert go([st()], repo=repo, checks=RED)[0].status == GateStatus.NOT_ELIGIBLE
    assert go([st("failure")], repo=repo, checks=GREEN)[0].status == GateStatus.MERGED


def test_repo_name_case_does_not_escape_the_requirement():
    assert go([], repo="plan2space/Evidence", checks=GREEN)[0].status == GateStatus.NOT_ELIGIBLE


def test_review_approval_and_high_rules_are_unchanged():
    assert go([st()], files=MEDIUM_FILES)[0].status == GateStatus.WAITING_HUMAN
    assert go([st()], files=MEDIUM_FILES, reviews=[review(commit=H2)])[0].status == GateStatus.WAITING_HUMAN
    r, gh = go([st()], files=HIGH_FILES, reviews=[review()])
    assert r.status == GateStatus.HIGH_HUMAN_ONLY and not gh.merges
    assert go([], files=HIGH_FILES)[0].status == GateStatus.NOT_ELIGIBLE
    assert go([st()], draft=True)[0].status == GateStatus.NOT_ELIGIBLE


def test_status_that_turned_red_between_decision_and_merge_blocks():
    r, gh = go([st()], again=lambda s: replace(s, statuses=[st("failure", sid=9), st()]))
    assert r.status == GateStatus.NOT_ELIGIBLE and not gh.merges


def test_the_model_opinion_in_the_description_is_not_read():
    warn = {**st(), "description": "PASS 5/5; IA local DISAGREES"}
    assert local_gate_reasons(replace(snap(), repo=PRIVATE[0], statuses=[warn]), [BOT]) == []


def test_adapter_reads_statuses_only_for_plan2space_repos(monkeypatch):
    api = rest(MEDIUM_FILES)
    assert canned(api).snapshot("example-org/agent-runtime", 7).statuses == []
    private = {k.replace("example-org/agent-runtime", PRIVATE[1]): v for k, v in api.items()}
    private[f"repos/{PRIVATE[1]}/commits/{H1}/statuses"] = [st()]
    assert canned(private).snapshot(PRIVATE[1], 7).statuses == [st()]


# 2026-12-05: GitHub Actions is disabled on every Plan2Space repo (owner decision); no check-run will ever appear again.
EVERY = ["Plan2Space/agent-runtime", "Plan2Space/agent-bar", "Plan2Space/sketchup-mcp",
         "Plan2Space/design-library", "Plan2Space/claude-engineering-skills"]


@pytest.mark.parametrize("repo", EVERY)
def test_actions_off_any_plan2space_repo_is_certified_by_the_local_gate_alone(repo):
    r, _ = go([st()], repo=repo)
    assert r.ci_state == "success", r.reasons


@pytest.mark.parametrize("repo", EVERY)
def test_actions_off_any_plan2space_repo_without_local_gate_blocks(repo):
    r, gh = go([], repo=repo)
    assert r.status == GateStatus.NOT_ELIGIBLE and not gh.merges
    assert any("no status at HEAD" in x for x in r.reasons)


def test_repo_outside_plan2space_keeps_the_check_run_rule():
    r, _ = go([], repo="someone/else", checks=GREEN)
    assert r.ci_state == "success"
