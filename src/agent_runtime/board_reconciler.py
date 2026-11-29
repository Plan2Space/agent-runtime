"""board_reconciler.py — reconciliador do Project (GitHub Projects v2) via GraphQL.

Portado e evoluido de `tools/validation/backlog_reconcile.py` + `board_sync.py` (sketchup-mcp), que usavam `gh` e um unico repo.
Este e o UNICO reconciliador: nao ha segundo. Sem dependencias externas (urllib).

Principio: as Issues sao canonicas; o Project e a vista. Falha do Project nunca altera o resultado tecnico.

Garantias:
  - plan() e puro e idempotente: rodar de novo sobre o estado ja reconciliado devolve zero movimentos.
  - Deduplicacao por (repo, numero): cartao repetido vira anomalia DUPLICATE_CARD e so o primeiro e tocado.
  - Antes de escrever, o status do cartao e relido; mudou desde o plano => CONCURRENT_CHANGE (pula).
  - Rate limit: reserva minima de cota; abaixo dela adia (DEFERRED) com retry_after. Erro transitorio: retry limitado com backoff.
  - Auditoria: JSONL append-only (intencao antes, resultado depois). Reiniciar apos falha e seguro: o plano e recalculado do
    estado real, entao o que ja foi aplicado nao se repete.
  - Credenciais: token so de env, BOM removido, nunca logado (redact() em tudo que sai).
  - Nenhuma etapa depende de aprovacao pessoal do proprietario: "Done" exige fato verificavel (Issue fechada + evidencia +
    revisao independente verificada, quando a politica exige).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

GRAPHQL_URL = "https://api.github.com/graphql"
RATE_RESERVE = 400
COST_PER_MOVE = 8
MAX_RETRIES = 3
_SECRET = re.compile(r"(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|Bearer\s+[A-Za-z0-9._-]{20,})")


def redact(text: str) -> str:
    return _SECRET.sub("[REDACTED]", text)


def load_token(env: dict[str, str] | None = None) -> str | None:
    """Token so de env; strip de BOM/espacos (um BOM mata o Bearer)."""
    e = os.environ if env is None else env
    for k in ("BACKLOG_PROJECT_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        v = (e.get(k) or "").lstrip("﻿").strip()
        if v:
            return v
    return None


# ----------------------------------------------------------------------------------------------------------------- modelo
@dataclass(frozen=True)
class Card:
    item_id: str
    repo: str            # "owner/name"
    number: int
    status: str | None

    @property
    def key(self) -> tuple[str, int]:
        return (self.repo, self.number)


@dataclass(frozen=True)
class Fact:
    """Fatos ja verificados de uma Issue (quem monta consulta Issues/PRs; o planner e puro)."""
    repo: str
    number: int
    closed: bool
    completed: bool = True          # fechada como concluida (nao 'not planned')
    epic: bool = False
    has_evidence: bool = False
    review_required: bool = False
    review_ok: bool = False
    review_changes_requested: bool = False
    blocked_cause: str | None = None  # causa comprovada; None = sem bloqueio
    open_hard_deps: int = 0
    claimed: bool = False
    pr_open: bool = False
    pr_ready_green: bool = False

    @property
    def key(self) -> tuple[str, int]:
        return (self.repo, self.number)


@dataclass(frozen=True)
class Move:
    key: tuple[str, int]
    frm: str | None
    to: str
    reason: str


@dataclass(frozen=True)
class Anomaly:
    code: str
    key: tuple[str, int]
    detail: str


def plan(facts: list[Fact], cards: list[Card]) -> tuple[list[Move], list[Anomaly]]:
    anomalies: list[Anomaly] = []
    seen: dict[tuple[str, int], Card] = {}
    for c in cards:
        if c.key in seen:
            anomalies.append(Anomaly("DUPLICATE_CARD", c.key, "mais de um cartao para a mesma Issue"))
            continue
        seen[c.key] = c
    moves: list[Move] = []
    for f in sorted(facts, key=lambda x: x.key):
        if f.epic:
            continue
        card = seen.get(f.key)
        cur = card.status if card else None
        target, why = None, ""
        if f.closed:
            if not f.completed:
                continue
            if not f.has_evidence:
                anomalies.append(Anomaly("DONE_WITHOUT_EVIDENCE" if cur == "Done" else "CLOSED_WITHOUT_EVIDENCE", f.key,
                                         "fechada sem comentario `**Evidência`: nao vai para Done"))
                continue
            if f.review_required and not f.review_ok:
                target, why = "Review", "fechada com evidencia; aguarda revisao independente verificada"
            else:
                target, why = "Done", "fechada com evidencia" + ("; revisao independente verificada" if f.review_required else "")
        elif cur == "Done":
            anomalies.append(Anomaly("DONE_NOT_CLOSED", f.key, "cartao em Done com a Issue aberta"))
            target, why = "In Progress", "Issue aberta nao pode estar em Done"
        elif f.blocked_cause and f.blocked_cause != "dependency":
            target, why = "Blocked", f"bloqueio {f.blocked_cause} comprovado"
        elif f.blocked_cause == "dependency" and f.open_hard_deps:
            target, why = "Blocked", f"{f.open_hard_deps} dependencia(s) aberta(s)"
        elif f.pr_open and f.pr_ready_green and f.review_required:
            if cur == "Review" and f.review_changes_requested:
                target, why = "In Progress", "revisao pediu correcoes"
            else:
                target, why = "Review", "PR pronto e verde; revisao independente exigida"
        elif f.pr_open or f.claimed:
            target, why = "In Progress", "execucao assumida (claim ativo ou PR aberto)"
        elif cur == "Blocked" and not f.open_hard_deps:
            target, why = "Ready", "causa do bloqueio resolvida"
        elif cur in (None, "Backlog") and not f.open_hard_deps:
            target, why = "Ready", "sem dependencias abertas"
        if target and target != cur:
            moves.append(Move(f.key, cur, target, why))
    return moves, anomalies


# ----------------------------------------------------------------------------------------------------------------- auditoria
class Audit:
    """JSONL append-only; cada linha redigida. `clock` injetado (determinismo)."""

    def __init__(self, path: Path, clock: Callable[[], str]):
        self.path, self.clock = Path(path), clock
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **data) -> None:
        line = redact(json.dumps({"ts": self.clock(), "event": event, **data}, ensure_ascii=False, sort_keys=True, default=str))
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())


# ----------------------------------------------------------------------------------------------------------------- GraphQL
class Transport(Protocol):
    def __call__(self, query: str, variables: dict) -> dict: ...


class TransientError(RuntimeError):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


class RateLimited(RuntimeError):
    def __init__(self, reset_at: str, remaining: int):
        super().__init__(f"GraphQL: restam {remaining}; tentar de novo apos {reset_at}")
        self.reset_at, self.remaining = reset_at, remaining


def http_transport(token: str, url: str = GRAPHQL_URL, timeout: float = 30.0) -> Transport:
    def call(query: str, variables: dict) -> dict:
        req = urllib.request.Request(url, data=json.dumps({"query": query, "variables": variables}).encode(),
                                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                                              "User-Agent": "p2s-board-reconciler"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 429, 500, 502, 503, 504):
                ra = exc.headers.get("Retry-After") if exc.headers else None
                raise TransientError(f"HTTP {exc.code}", float(ra) if ra and ra.isdigit() else None) from None
            raise RuntimeError(f"HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError) as exc:
            raise TransientError(type(exc).__name__) from None
        if body.get("errors"):
            if any(e.get("type") == "RATE_LIMITED" for e in body["errors"]):
                raise TransientError("RATE_LIMITED")
            raise RuntimeError(redact(json.dumps(body["errors"])[:300]))
        return body["data"]
    return call


def with_retry(fn: Callable[[], dict], audit: Audit | None = None, sleep: Callable[[float], None] = time.sleep,
               max_retries: int = MAX_RETRIES) -> dict:
    """Retry LIMITADO com backoff exponencial (respeita Retry-After); esgotado => propaga TransientError."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except TransientError as exc:
            if attempt == max_retries:
                raise
            delay = exc.retry_after if exc.retry_after is not None else 2 ** attempt
            if audit:
                audit.write("retry", attempt=attempt + 1, delay=delay, error=str(exc))
            sleep(delay)
    raise AssertionError("unreachable")


_ITEMS_Q = """query($project:ID!,$after:String){rateLimit{remaining resetAt}
 node(id:$project){... on ProjectV2{items(first:100,after:$after){pageInfo{hasNextPage endCursor}
  nodes{id fieldValueByName(name:"Status"){... on ProjectV2ItemFieldSingleSelectValue{name}}
   content{... on Issue{number repository{nameWithOwner}} ... on PullRequest{number repository{nameWithOwner}}}}}}}}"""
_ITEM_Q = """query($id:ID!){node(id:$id){... on ProjectV2Item{fieldValueByName(name:"Status"){... on ProjectV2ItemFieldSingleSelectValue{name}}}}}"""
_FIELD_Q = """query($project:ID!){node(id:$project){... on ProjectV2{field(name:"Status"){... on ProjectV2SingleSelectField{id options{id name}}}}}}"""
_SET_M = """mutation($project:ID!,$item:ID!,$field:ID!,$opt:String!){updateProjectV2ItemFieldValue(input:{projectId:$project,itemId:$item,
 fieldId:$field,value:{singleSelectOptionId:$opt}}){projectV2Item{id}}}"""


class ProjectClient:
    def __init__(self, transport: Transport, project_id: str, audit: Audit | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.t, self.project_id, self.audit, self.sleep = transport, project_id, audit, sleep
        self.remaining: int | None = None
        self.reset_at: str | None = None
        self._field: dict | None = None

    def _q(self, query: str, variables: dict) -> dict:
        data = with_retry(lambda: self.t(query, variables), self.audit, self.sleep)
        rl = data.get("rateLimit")
        if rl:
            self.remaining, self.reset_at = rl["remaining"], rl["resetAt"]
        return data

    def cards(self) -> list[Card]:
        out, after = [], None
        while True:
            node = self._q(_ITEMS_Q, {"project": self.project_id, "after": after})["node"]["items"]
            for n in node["nodes"]:
                c = n.get("content") or {}
                if not c.get("number"):
                    continue
                st = (n.get("fieldValueByName") or {}).get("name")
                out.append(Card(n["id"], c["repository"]["nameWithOwner"], c["number"], st))
            if not node["pageInfo"]["hasNextPage"]:
                return out
            after = node["pageInfo"]["endCursor"]

    def current_status(self, item_id: str) -> str | None:
        return ((self._q(_ITEM_Q, {"id": item_id})["node"] or {}).get("fieldValueByName") or {}).get("name")

    def _status_field(self) -> dict:
        if self._field is None:
            self._field = self._q(_FIELD_Q, {"project": self.project_id})["node"]["field"]
        return self._field

    def set_status(self, item_id: str, status: str) -> None:
        f = self._status_field()
        opt = next((o["id"] for o in f["options"] if o["name"] == status), None)
        if opt is None:
            raise ValueError(f"opcao de Status inexistente: {status}")
        self._q(_SET_M, {"project": self.project_id, "item": item_id, "field": f["id"], "opt": opt})


# ----------------------------------------------------------------------------------------------------------------- aplicacao
def automation_state(has_token: bool, remaining: int | None) -> str:
    if not has_token:
        return "PARTIAL"
    if remaining is None:
        return "UNKNOWN"
    return "DEFERRED" if remaining < RATE_RESERVE else "COMPLETE"


@dataclass
class Result:
    applied: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    deferred: bool = False
    retry_after: str | None = None


def apply(moves: list[Move], cards: list[Card], client: ProjectClient, audit: Audit) -> Result:
    """Aplica os movimentos. Um cartao com erro nao aborta os demais; falha transitoria esgotada adia o restante."""
    res = Result()
    by_key: dict[tuple[str, int], Card] = {}
    for c in cards:
        by_key.setdefault(c.key, c)
    if client.remaining is not None and client.remaining - len(moves) * COST_PER_MOVE < RATE_RESERVE:
        res.deferred, res.retry_after = True, client.reset_at
        audit.write("deferred", remaining=client.remaining, retry_after=client.reset_at, pending=len(moves))
        return res
    for i, m in enumerate(moves):
        card = by_key.get(m.key)
        if card is None:
            res.skipped.append((m.key, "NO_CARD"))
            continue
        audit.write("intent", key=list(m.key), frm=m.frm, to=m.to, reason=m.reason)
        try:
            if client.current_status(card.item_id) != m.frm:
                res.skipped.append((m.key, "CONCURRENT_CHANGE"))
                audit.write("skipped", key=list(m.key), why="CONCURRENT_CHANGE")
                continue
            client.set_status(card.item_id, m.to)
        except TransientError as exc:
            res.deferred, res.retry_after = True, client.reset_at
            audit.write("deferred", key=list(m.key), error=str(exc), pending=len(moves) - i)
            return res
        except Exception as exc:  # noqa: BLE001 — um cartao com erro nao aborta os demais
            res.skipped.append((m.key, f"ERROR {type(exc).__name__}"))
            audit.write("error", key=list(m.key), error=f"{type(exc).__name__}: {exc}"[:200])
            continue
        res.applied.append((m.key, m.frm, m.to))
        audit.write("applied", key=list(m.key), frm=m.frm, to=m.to)
    return res


def reconcile(facts: list[Fact], client: ProjectClient, audit: Audit, do_apply: bool = False) -> dict:
    cards = client.cards()
    moves, anomalies = plan(facts, cards)
    audit.write("plan", moves=len(moves), anomalies=[f"{a.code}:{a.key[0]}#{a.key[1]}" for a in anomalies])
    res = apply(moves, cards, client, audit) if do_apply and moves else Result()
    return {"state": automation_state(True, client.remaining), "moves": moves, "anomalies": anomalies,
            "applied": res.applied, "skipped": res.skipped, "deferred": res.deferred, "retry_after": res.retry_after}
