"""knowledge_recall.py — recall read-only de conhecimento compartilhado entre agentes.

Proposta P2S-RUNTIME-HERMES-SHARED-INTELLIGENCE-001 (engineering-specs#165). Aqui fica o PORT e as regras que valem para
qualquer fonte: isolamento por projeto, integridade, invalidacao, local/nuvem, segredos, orcamento, tempo limite e o
evento verificavel. NAO existe ainda adapter do Hermes: sem fonte configurada o resultado e `unavailable`.

Superficie interna: nao faz parte do contrato publico versionado. Nao ha operacao de escrita nem de remocao.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

_SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}"
    r"|eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"
    r"|(?i:\b(?:bearer|basic)\s+(?=[A-Za-z._~+/=-]{0,200}[0-9])[A-Za-z0-9._~+/=-]{12,})"
    r"|(?i:[A-Za-z0-9_-]{0,40}(?:api[_-]?key|secret|passw(?:or)?d|token|access[_-]?key)[A-Za-z0-9_-]{0,40}"
    r"[\"']?\s*[:=]\s*(?:\"[^\"\n]{4,}\"|'[^'\n]{4,}'|[^\s\"',;]{6,}))")


@dataclass(frozen=True)
class KnowledgeItem:
    record_id: str
    source: str
    author: str
    text: str
    sha256: str                       # do texto ORIGINAL, como a fonte o guarda
    project_id: str
    locality: str                     # "local" | "cloud"
    superseded_by: str | None = None


class KnowledgeSource(Protocol):
    def search(self, query: str, project_id: str) -> Sequence[KnowledgeItem]: ...


@dataclass(frozen=True)
class RecallResult:
    outcome: str                      # ok | disabled | unavailable | timeout
    items: tuple[KnowledgeItem, ...] = ()
    omitted: dict[str, int] = field(default_factory=dict)


class Recall:
    def __init__(self, source: KnowledgeSource | None, events: Path, *, enabled: bool = True, timeout_s: float = 5.0,
                 clock: Callable[[], float] = time.time):
        self._source, self._events, self._enabled = source, Path(events), enabled
        self._timeout_s, self._clock = timeout_s, clock
        self._lock = threading.Lock()

    def recall(self, *, conversation_id: str, project_id: str, query: str, budget_chars: int, target_locality: str,
               allow_local_to_cloud: bool = False) -> RecallResult:
        """Nunca levanta por falha da fonte: o envio de quem chamou segue sem o conhecimento."""
        if not self._enabled:
            return RecallResult("disabled")                      # nada lido, nada gravado
        started = time.monotonic()
        outcome, found = self._search(query, project_id)
        items: list[KnowledgeItem] = []
        omitted: dict[str, int] = {}
        used = 0
        for item in found:
            text = _SECRET.sub("[segredo removido]", item.text)
            if item.project_id != project_id:
                reason = "other_project"
            elif item.superseded_by:
                reason = "superseded"
            elif hashlib.sha256(item.text.encode("utf-8")).hexdigest() != item.sha256:
                reason = "integrity"
            elif item.locality != "cloud" and target_locality != "local" and not allow_local_to_cloud:
                reason = "local_only"                            # localidade desconhecida conta como local
            elif used + len(text) > budget_chars:
                reason = "budget"
            else:
                used += len(text)
                items.append(replace(item, text=text))
                continue
            omitted[reason] = omitted.get(reason, 0) + 1
        self._record({"at": self._clock(), "op": "recall", "conversationId": conversation_id, "projectId": project_id,
                      "targetLocality": target_locality, "outcome": outcome,
                      "recordIds": [i.record_id for i in items], "sha256": [i.sha256 for i in items],
                      "bytes": sum(len(i.text.encode("utf-8")) for i in items), "omitted": omitted,
                      "latencyMs": round((time.monotonic() - started) * 1000)})
        return RecallResult(outcome, tuple(items), omitted)

    def _search(self, query: str, project_id: str) -> tuple[str, Sequence[KnowledgeItem]]:
        if self._source is None:
            return "unavailable", ()
        box: list = []

        def run() -> None:
            try:
                box.append(("ok", tuple(self._source.search(query, project_id))))
            except Exception:  # noqa: BLE001 - fonte de terceiro: qualquer falha e indisponibilidade
                box.append(("unavailable", ()))

        thread = threading.Thread(target=run, daemon=True)       # daemon: fonte travada nao segura o processo
        thread.start()
        thread.join(self._timeout_s)
        return box[0] if box else ("timeout", ())

    def _record(self, event: dict) -> None:
        with self._lock:
            self._events.parent.mkdir(parents=True, exist_ok=True)
            with open(self._events, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
