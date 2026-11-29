from __future__ import annotations

import json

import pytest

from agent_runtime import board_reconciler as br
from agent_runtime.board_reconciler import (
    Audit,
    Card,
    Fact,
    Move,
    ProjectClient,
    TransientError,
)

R = "Plan2Space/x"


def fact(n, **kw):
    return Fact(R, n, kw.pop("closed", False), **kw)


def card(n, status, item=None):
    return Card(item or f"I{n}", R, n, status)


def audit(tmp_path):
    return Audit(tmp_path / "audit.jsonl", lambda: "T")


class FakeGraphQL:
    """Transporte falso com estado: status por item, cota, falhas injetadas."""

    def __init__(self, statuses, remaining=5000, fail=None):
        self.status = dict(statuses)
        self.remaining = remaining
        self.fail = list(fail or [])
        self.writes = []

    def __call__(self, query, variables):
        if self.fail:
            raise self.fail.pop(0)
        rl = {"remaining": self.remaining, "resetAt": "2026-11-29T12:00:00Z"}
        if "items(first" in query:
            nodes = [{"id": i, "fieldValueByName": {"name": s} if s else None,
                      "content": {"number": int(i[1:]), "repository": {"nameWithOwner": R}}} for i, s in self.status.items()]
            return {"rateLimit": rl, "node": {"items": {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": nodes}}}
        if "field(name" in query:
            return {"node": {"field": {"id": "F", "options": [{"id": f"o-{n}", "name": n} for n in
                                                              ("Backlog", "Ready", "In Progress", "Review", "Blocked", "Done")]}}}
        if "updateProjectV2ItemFieldValue" in query:
            name = variables["opt"][2:]
            self.status[variables["item"]] = name
            self.writes.append((variables["item"], name))
            return {}
        return {"node": {"fieldValueByName": {"name": self.status[variables["id"]]}}}


def client(fake, tmp_path):
    return ProjectClient(fake, "P", audit(tmp_path), sleep=lambda _s: None)


# ---- plan
def test_done_requires_evidence_and_closed():
    moves, an = br.plan([fact(1, closed=True, has_evidence=False)], [card(1, "Done")])
    assert not moves and an[0].code == "DONE_WITHOUT_EVIDENCE"
    moves, _ = br.plan([fact(2, closed=True, has_evidence=True)], [card(2, "In Progress")])
    assert moves[0].to == "Done"


def test_open_issue_in_done_goes_back():
    moves, an = br.plan([fact(1)], [card(1, "Done")])
    assert moves[0].to == "In Progress" and an[0].code == "DONE_NOT_CLOSED"


def test_closed_needing_review_waits_in_review_until_verified():
    m, _ = br.plan([fact(1, closed=True, has_evidence=True, review_required=True)], [card(1, "In Progress")])
    assert m[0].to == "Review"
    m, _ = br.plan([fact(1, closed=True, has_evidence=True, review_required=True, review_ok=True)], [card(1, "Review")])
    assert m[0].to == "Done"


def test_not_planned_closure_is_not_done():
    assert br.plan([fact(1, closed=True, completed=False)], [card(1, "Backlog")]) == ([], [])


def test_epics_ignored_and_blocked_and_ready():
    moves, _ = br.plan([fact(1, epic=True), fact(2, blocked_cause="license"), fact(3), fact(4, open_hard_deps=1)],
                       [card(2, "In Progress"), card(3, "Backlog"), card(4, "Backlog")])
    assert {(m.key[1], m.to) for m in moves} == {(2, "Blocked"), (3, "Ready")}


def test_pr_and_claim_move_to_in_progress_and_review():
    moves, _ = br.plan([fact(1, pr_open=True), fact(2, claimed=True),
                        fact(3, pr_open=True, pr_ready_green=True, review_required=True)],
                       [card(1, "Ready"), card(2, "Ready"), card(3, "In Progress")])
    assert {(m.key[1], m.to) for m in moves} == {(1, "In Progress"), (2, "In Progress"), (3, "Review")}


def test_changes_requested_returns_to_in_progress():
    m, _ = br.plan([fact(1, pr_open=True, pr_ready_green=True, review_required=True, review_changes_requested=True)],
                   [card(1, "Review")])
    assert m[0].to == "In Progress"


def test_dedup_reports_and_uses_first_card():
    moves, an = br.plan([fact(1)], [card(1, "Backlog", "A"), card(1, "Backlog", "B")])
    assert [a.code for a in an] == ["DUPLICATE_CARD"] and len(moves) == 1


def test_plan_is_idempotent_after_apply(tmp_path):
    fake = FakeGraphQL({"I1": "Backlog", "I2": "In Progress"})
    c = client(fake, tmp_path)
    facts = [fact(1), fact(2, closed=True, has_evidence=True)]
    out = br.reconcile(facts, c, audit(tmp_path), do_apply=True)
    assert len(out["applied"]) == 2 and fake.status == {"I1": "Ready", "I2": "Done"}
    again = br.reconcile(facts, c, audit(tmp_path), do_apply=True)
    assert again["moves"] == [] and len(fake.writes) == 2


# ---- apply: concorrencia, cota, retry, falha
def test_concurrent_change_is_skipped(tmp_path):
    fake = FakeGraphQL({"I1": "Backlog"})
    c = client(fake, tmp_path)
    cards = c.cards()
    fake.status["I1"] = "In Progress"  # alguem mexeu depois da leitura
    res = br.apply([Move((R, 1), "Backlog", "Ready", "x")], cards, c, audit(tmp_path))
    assert res.skipped == [((R, 1), "CONCURRENT_CHANGE")] and not fake.writes


def test_low_rate_limit_defers_without_writing(tmp_path):
    fake = FakeGraphQL({"I1": "Backlog"}, remaining=401)
    c = client(fake, tmp_path)
    cards = c.cards()
    res = br.apply([Move((R, 1), "Backlog", "Ready", "x")], cards, c, audit(tmp_path))
    assert res.deferred and res.retry_after == "2026-11-29T12:00:00Z" and not fake.writes


def test_retry_is_bounded_and_backs_off(tmp_path):
    delays = []
    fake = FakeGraphQL({}, fail=[TransientError("x"), TransientError("x")])
    c = ProjectClient(fake, "P", audit(tmp_path), sleep=delays.append)
    assert c.cards() == [] and delays == [1, 2]
    fake = FakeGraphQL({}, fail=[TransientError("x")] * 10)
    c = ProjectClient(fake, "P", audit(tmp_path), sleep=lambda _s: None)
    with pytest.raises(TransientError):
        c.cards()
    assert len(fake.fail) == 10 - (br.MAX_RETRIES + 1)


def test_retry_after_header_wins(tmp_path):
    delays = []
    fake = FakeGraphQL({}, fail=[TransientError("x", retry_after=7)])
    ProjectClient(fake, "P", sleep=delays.append).cards()
    assert delays == [7]


def test_transient_failure_mid_apply_defers_rest_and_recovers(tmp_path):
    fake = FakeGraphQL({"I1": "Backlog", "I2": "Backlog"})
    c = client(fake, tmp_path)
    facts = [fact(1), fact(2)]
    cards = c.cards()
    moves, _ = br.plan(facts, cards)
    fake.fail = [TransientError("boom")] * 4          # esgota o retry do 2o cartao
    res = br.apply(moves, cards, c, audit(tmp_path))
    assert res.deferred and not res.applied
    fake.fail = []
    out = br.reconcile(facts, c, audit(tmp_path), do_apply=True)   # recuperacao: replaneja do estado real
    assert len(out["applied"]) == 2


def test_one_bad_card_does_not_abort_others(tmp_path):
    fake = FakeGraphQL({"I1": "Backlog", "I2": "Backlog"})
    c = client(fake, tmp_path)
    cards = c.cards()
    res = br.apply([Move((R, 1), "Backlog", "Nonexistent", "x"), Move((R, 2), "Backlog", "Ready", "x")], cards, c, audit(tmp_path))
    assert res.skipped[0][1].startswith("ERROR") and res.applied == [((R, 2), "Backlog", "Ready")]


# ---- credenciais e auditoria
def test_token_bom_stripped_and_never_logged(tmp_path):
    assert br.load_token({"GH_TOKEN": "﻿gho_" + "a" * 30 + "\n"}) == "gho_" + "a" * 30
    assert br.load_token({}) is None
    a = audit(tmp_path)
    a.write("x", note="Bearer " + "z" * 30, tok="ghp_" + "b" * 30, pat="github_pat_" + "c" * 30)
    text = (tmp_path / "audit.jsonl").read_text()
    assert "ghp_" not in text and "zzzz" not in text and "github_pat_" not in text and "[REDACTED]" in text
    assert json.loads(text)["event"] == "x"


def test_audit_records_intent_before_result(tmp_path):
    fake = FakeGraphQL({"I1": "Backlog"})
    br.reconcile([fact(1)], client(fake, tmp_path), audit(tmp_path), do_apply=True)
    events = [json.loads(line)["event"] for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert events == ["plan", "intent", "applied"]


def test_automation_state():
    assert br.automation_state(False, 5000) == "PARTIAL"
    assert br.automation_state(True, None) == "UNKNOWN"
    assert br.automation_state(True, 10) == "DEFERRED"
    assert br.automation_state(True, 5000) == "COMPLETE"
