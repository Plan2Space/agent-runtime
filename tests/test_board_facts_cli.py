from __future__ import annotations

from agent_runtime import board_cli, board_facts

R = "Plan2Space/x"


def issue(n, state="OPEN", labels=(), body="", comments=(), reason=None):
    return {"number": n, "state": state, "stateReason": reason, "body": body,
            "labels": {"nodes": [{"name": x} for x in labels]}, "comments": {"nodes": [{"body": c} for c in comments]}}


def pr(n, state="OPEN", body="", draft=False, decision=None, ci="SUCCESS"):
    return {"number": n, "state": state, "body": body, "isDraft": draft, "reviewDecision": decision,
            "commits": {"nodes": [{"commit": {"statusCheckRollup": {"state": ci} if ci else None}}]}}


def one(issues, prs=(), states=None):
    st = states or {(R, i["number"]): i["state"] == "CLOSED" for i in issues}
    return {f.number: f for f in board_facts.build_facts(R, issues, list(prs), st)}


def test_labels_evidence_and_reason():
    f = one([issue(1, "CLOSED", ["gpt-review-required"], comments=["**Evidência**: ok"]),
             issue(2, "CLOSED", reason="NOT_PLANNED"), issue(3, labels=["epic"]), issue(4, labels=["bloqueio:license", "claimed"])])
    assert f[1].has_evidence and f[1].review_required and f[1].closed
    assert not f[2].completed and f[3].epic
    assert f[4].blocked_cause == "license" and f[4].claimed


def test_dependencies_same_and_cross_repo():
    f = one([issue(1, body="Depends on #2, Plan2Space/y#9"), issue(2)],
            states={(R, 1): False, (R, 2): False, ("Plan2Space/y", 9): True})
    assert f[1].open_hard_deps == 1
    f = one([issue(1, body="Depende de #2"), issue(2, "CLOSED")])
    assert f[1].open_hard_deps == 0


def test_pr_linking_ready_green_and_review():
    f = one([issue(1), issue(2), issue(3, "CLOSED")],
            [pr(10, body="Refs #1"), pr(11, body="Closes #2", draft=True), pr(12, "MERGED", "Refs #3", decision="APPROVED")])
    assert f[1].pr_open and f[1].pr_ready_green
    assert f[2].pr_open and not f[2].pr_ready_green
    assert f[3].review_ok and not f[3].pr_open


def test_pending_ci_is_not_green_and_changes_requested():
    f = one([issue(1)], [pr(10, body="Refs #1", ci="PENDING", decision="CHANGES_REQUESTED")])
    assert not f[1].pr_ready_green and f[1].review_changes_requested
    assert not one([issue(1)], [pr(10, body="Refs #1", ci=None)])[1].pr_ready_green


# ---- CLI de ponta a ponta com transporte falso
class Fake:
    def __init__(self):
        self.status = {"I1": "Backlog", "I2": "In Progress"}
        self.writes = 0

    def __call__(self, query, variables):
        rl = {"remaining": 5000, "resetAt": "Z"}
        if "items(first" in query:
            nodes = [{"id": i, "fieldValueByName": {"name": s},
                      "content": {"number": int(i[1:]), "repository": {"nameWithOwner": R}}} for i, s in self.status.items()]
            return {"rateLimit": rl, "node": {"items": {"pageInfo": {"hasNextPage": False}, "nodes": nodes}}}
        if "issues(first" in query:
            return {"rateLimit": rl, "repository": {"issues": {"pageInfo": {"hasNextPage": False}, "nodes": [
                issue(1), issue(2, "CLOSED", comments=["**Evidência**"])]}}}
        if "pullRequests(" in query:
            return {"rateLimit": rl, "repository": {"pullRequests": {"pageInfo": {"hasNextPage": False}, "nodes": []}}}
        if "field(name" in query:
            return {"node": {"field": {"id": "F", "options": [{"id": f"o-{n}", "name": n} for n in ("Ready", "Done")]}}}
        if "updateProjectV2" in query:
            self.status[variables["item"]] = variables["opt"][2:]
            self.writes += 1
            return {}
        return {"node": {"fieldValueByName": {"name": self.status[variables["id"]]}}}


def test_cli_dry_run_then_apply_then_idempotent(tmp_path, capsys):
    fake = Fake()
    args = ["--project-id", "P", "--repos", R, "--audit", str(tmp_path / "a.jsonl")]
    assert board_cli.main(args, transport=fake) == 0 and fake.writes == 0
    assert board_cli.main([*args, "--apply"], transport=fake) == 0 and fake.status == {"I1": "Ready", "I2": "Done"}
    board_cli.main([*args, "--apply"], transport=fake)
    assert fake.writes == 2
    assert "0 movimento(s)" in capsys.readouterr().out


def test_cli_without_token_is_partial(tmp_path):
    assert board_cli.main(["--project-id", "P", "--repos", R, "--audit", str(tmp_path / "a")], env={}) == 2
