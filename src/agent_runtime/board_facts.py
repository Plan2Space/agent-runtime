"""board_facts.py — monta os `Fact` do reconciliador a partir de Issues e PRs (GraphQL).

`build_facts` e puro (testado sem rede); `fetch_repo` so le. Convencoes (labels/corpo):
  - `epic`                    -> Issue ignorada pelo reconciliador
  - `gpt-review-required`     -> exige revisao independente (rotulo configuravel em `Policy`)
  - `bloqueio:<causa>`        -> bloqueio comprovado (`bloqueio:dependency` = por dependencia aberta)
  - `claimed`                 -> execucao assumida sem PR ainda
  - `Depends on #N` / `Depende de #N` / `Depends on owner/repo#N` no corpo -> dependencias duras
  - comentario que comeca com `**Evidência` -> evidencia
  - PR cita a Issue por `Refs #N` / `Closes #N` / `Relates to #N`
  - revisao independente verificada = PR MERGED que cita a Issue com reviewDecision APPROVED
Limite conhecido: PRs mergeados so da primeira pagina (100 mais recentes por atualizacao).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from agent_runtime.board_reconciler import Fact, ProjectClient

_EVID = re.compile(r"^\s*\*\*Evid[eê]ncia", re.IGNORECASE)
_REFS = re.compile(r"(?<![A-Za-z])(?:refs?|relates to|closes?|fixes?|resolves?)\s*:?\s*#(\d+)", re.IGNORECASE)
_DEPS = re.compile(r"(?:depends on|depende de|bloqueado por)\s*:?\s*((?:[\w.-]+/[\w.-]+)?#\d+(?:\s*,\s*(?:[\w.-]+/[\w.-]+)?#\d+)*)",
                   re.IGNORECASE)
_DEP_ONE = re.compile(r"(?:([\w.-]+/[\w.-]+))?#(\d+)")


@dataclass(frozen=True)
class Policy:
    review_label: str = "gpt-review-required"
    epic_label: str = "epic"
    claim_label: str = "claimed"
    block_prefix: str = "bloqueio:"


def _labels(issue: dict) -> set[str]:
    return {n["name"] for n in (issue.get("labels") or {}).get("nodes", [])}


def _checks_green(pr: dict) -> bool:
    nodes = (pr.get("commits") or {}).get("nodes") or []
    roll = ((nodes[-1] or {}).get("commit") or {}).get("statusCheckRollup") if nodes else None
    return bool(roll) and roll.get("state") == "SUCCESS"


def _deps(body: str, repo: str) -> list[tuple[str, int]]:
    out = []
    for grp in _DEPS.findall(body or ""):
        for r, n in _DEP_ONE.findall(grp):
            out.append((r or repo, int(n)))
    return out


def build_facts(repo: str, issues: list[dict], prs: list[dict], states: dict[tuple[str, int], bool],
                policy: Policy = Policy()) -> list[Fact]:
    """`states[(repo, n)]` = True se a Issue esta FECHADA (inclui outros repos, p/ dependencias). Puro."""
    refs: dict[int, list[dict]] = {}
    for p in prs:
        for n in {int(x) for x in _REFS.findall(p.get("body") or "")}:
            refs.setdefault(n, []).append(p)
    out = []
    for i in issues:
        n = i["number"]
        labels = _labels(i)
        closed = i["state"] == "CLOSED"
        cause = next((lab[len(policy.block_prefix):] for lab in sorted(labels) if lab.startswith(policy.block_prefix)), None)
        open_deps = sum(1 for d in _deps(i.get("body") or "", repo) if not states.get(d, False))
        linked = refs.get(n, [])
        open_prs = [p for p in linked if p["state"] == "OPEN"]
        out.append(Fact(
            repo=repo, number=n, closed=closed,
            completed=(i.get("stateReason") or "COMPLETED") != "NOT_PLANNED",
            epic=policy.epic_label in labels,
            has_evidence=any(_EVID.match(c.get("body") or "") for c in (i.get("comments") or {}).get("nodes", [])),
            review_required=policy.review_label in labels,
            review_ok=any(p["state"] == "MERGED" and p.get("reviewDecision") == "APPROVED" for p in linked),
            review_changes_requested=any(p.get("reviewDecision") == "CHANGES_REQUESTED" for p in open_prs),
            blocked_cause=cause, open_hard_deps=open_deps,
            claimed=policy.claim_label in labels,
            pr_open=bool(open_prs),
            pr_ready_green=any(not p.get("isDraft") and _checks_green(p) for p in open_prs),
        ))
    return out


_ISSUES_Q = """query($o:String!,$r:String!,$after:String){rateLimit{remaining resetAt}repository(owner:$o,name:$r){
 issues(first:50,after:$after){pageInfo{hasNextPage endCursor}nodes{number state stateReason body
  labels(first:30){nodes{name}} comments(last:30){nodes{body}}}}}}"""
_PRS_Q = """query($o:String!,$r:String!,$after:String){rateLimit{remaining resetAt}repository(owner:$o,name:$r){
 pullRequests(states:[OPEN,MERGED],first:50,after:$after,orderBy:{field:UPDATED_AT,direction:DESC}){
  pageInfo{hasNextPage endCursor}nodes{number state body isDraft reviewDecision
   commits(last:1){nodes{commit{statusCheckRollup{state}}}}}}}}"""


def fetch_repo(client: ProjectClient, repo: str, max_pr_pages: int = 2) -> tuple[list[dict], list[dict]]:
    owner, name = repo.split("/")
    issues, after = [], None
    while True:
        page = client._q(_ISSUES_Q, {"o": owner, "r": name, "after": after})["repository"]["issues"]
        issues += page["nodes"]
        if not page["pageInfo"]["hasNextPage"]:
            break
        after = page["pageInfo"]["endCursor"]
    prs, after = [], None
    for _ in range(max_pr_pages):
        page = client._q(_PRS_Q, {"o": owner, "r": name, "after": after})["repository"]["pullRequests"]
        prs += page["nodes"]
        if not page["pageInfo"]["hasNextPage"]:
            break
        after = page["pageInfo"]["endCursor"]
    return issues, prs


def collect(client: ProjectClient, repos: list[str], policy: Policy = Policy()) -> list[Fact]:
    data = {r: fetch_repo(client, r) for r in repos}
    states = {(r, i["number"]): i["state"] == "CLOSED" for r, (iss, _p) in data.items() for i in iss}
    facts: list[Fact] = []
    for r, (iss, prs) in data.items():
        facts += build_facts(r, iss, prs, states, policy)
    return facts
