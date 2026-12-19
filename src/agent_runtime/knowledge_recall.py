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
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .file_lock import locked

# DETECCAO, nao substituicao: item com cara de segredo e omitido INTEIRO, entao nao existe vazamento parcial.
# Quantificadores limitados e tamanho do item limitado antes daqui (MAX_ITEM_CHARS).
_SECRET = re.compile(
    r"\b(?:(?:glpat-|hf_|npm_|xapp-)[A-Za-z0-9_-]{16}|sk-[A-Za-z0-9_-]{16}|(?:sk|rk)_live_[A-Za-z0-9]{10}|gh[pousr]_[A-Za-z0-9]{20}|github_pat_[A-Za-z0-9_]{20}"
    r"|A[KS]IA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30}|xox[abeoprs]-[A-Za-z0-9-]{10}|eyJ[A-Za-z0-9_-]{15,200}\.)"
    r"|-----BEGIN [A-Z ]{0,40}PRIVATE KEY"
    r"|(?i:\b(?:bearer|basic)\s{1,8}[A-Za-z0-9._~+/=-]{12})"
    r"|[A-Za-z][A-Za-z0-9+.-]{0,30}://[^\s/:@]{0,100}:[^\s/@]{1,200}@"
    r"|(?i:(?:api[_-]?key|secret|passw(?:or)?d|senha|pwd|token|access[_-]?key)[A-Za-z0-9_-]{0,40}[\"'`]?\s{0,8}[:=]\s{0,8}\S{4})"
    r"|(?i:--(?:password|senha|token|secret|api-key)[ =]{1,8}\S{4})"
    r"|[A-Za-z][A-Za-z0-9+.-]{0,30}://[^\s/@:]{16,200}@"
    r"|(?i:\s-u\s{1,4}[^\s:]{1,64}:\S{4})|(?i:accountkey\s{0,4}=\s{0,4}\S{8})|(?i:cookie:\s{0,4}\S{1,64}=\S{8})"
    r"|(?i:\b(?:senha|password|passphrase|passwd)\b[^\n]{0,40}?(?:(?:\s(?:e|eh|is|era|ficou|fica|sera|foi|virou|was)\s)|['\u2019]s\s|[:=])\s{0,4}\S{4})"
    r"|(?i:\bSSHPASS\s{0,4}=\s{0,4}\S{3})|(?i:api\.telegram\.org/bot[0-9]{5,}:\S{20})"
    r"|(?i:\bsshpass\s{1,4}-p\s{0,4}\S{3})|\b[0-9]{8,10}:[A-Za-z0-9_-]{35}"
    r"|(?i:discord(?:app)?\.com/api/(?:v[0-9]{1,2}/)?webhooks/[0-9]{5,}/\S{20})|(?i:hooks\.slack\.com/(?:services|triggers)/\S{10})")
_ID = re.compile(r"[A-Za-z0-9._:#/-]{1,128}")
MAX_ITEM_CHARS = 20_000


def looks_secret(value: str) -> bool:
    """Busca tambem sem acento e sem caracter invisivel: "é" composto, decomposto ou "e" valem o mesmo."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", value) if unicodedata.category(c) not in ("Mn", "Cf"))
    return bool(_SECRET.search(value) or _SECRET.search(plain))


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
        self._hung: set[threading.Thread] = set()

    def recall(self, *, conversation_id: str, project_id: str, query: str, budget_chars: int, target_locality: str,
               allow_local_to_cloud: bool = False, turn_id: str | None = None, provider: str | None = None,
               model: str | None = None) -> RecallResult:
        """Nunca levanta por falha da fonte: o envio de quem chamou segue sem o conhecimento."""
        if not self._enabled:
            return RecallResult("disabled")                      # nada lido, nada gravado
        started = time.monotonic()
        if not isinstance(budget_chars, int):
            budget_chars = 0
        outcome, found = self._search(query, project_id)
        items: list[KnowledgeItem] = []
        omitted: dict[str, int] = {}
        used = 0
        for item in found:
            reason = self._reject(item, project_id, target_locality, allow_local_to_cloud)
            if reason is None and used + len(item.text) > budget_chars:
                reason = "budget"
            if reason is None:
                used += len(item.text)
                items.append(item)
            else:
                omitted[reason] = omitted.get(reason, 0) + 1
        event = {"at": self._clock(), "op": "recall", "conversationId": conversation_id, "projectId": project_id,
                 "targetLocality": target_locality, "outcome": outcome,
                 "recordIds": [i.record_id for i in items], "sha256": [i.sha256 for i in items],
                 "bytes": sum(len(i.text.encode("utf-8")) for i in items), "omitted": omitted,
                 "latencyMs": round((time.monotonic() - started) * 1000)}
        # So identificadores: nada de texto livre no evento. Quem nao sabe, nao manda, e o campo nao existe.
        asked = {"turnId": turn_id, "provider": provider, "model": model}
        event.update({k: v for k, v in asked.items() if isinstance(v, str) and _ID.fullmatch(v)})
        try:
            self._record(event)
        except (OSError, TypeError, ValueError):
            return RecallResult("unavailable")                   # sem evento verificavel, nada e entregue
        return RecallResult(outcome, tuple(items), omitted)

    @staticmethod
    def _reject(item: object, project_id: str, target_locality: str, allow_local_to_cloud: bool) -> str | None:
        """O projeto vem antes de qualquer leitura do texto."""
        if not isinstance(item, KnowledgeItem):
            return "malformed"
        if item.project_id != project_id:
            return "other_project"
        if item.superseded_by:
            return "superseded"
        fields = (item.record_id, item.source, item.author, item.text, item.sha256, item.locality)
        if not all(isinstance(value, str) for value in fields) or not _ID.fullmatch(item.record_id):
            return "malformed"
        if len(item.text) > MAX_ITEM_CHARS or len(item.source) > 200 or len(item.author) > 200:
            return "too_large"
        try:
            digest = hashlib.sha256(item.text.encode("utf-8")).hexdigest()
        except UnicodeEncodeError:
            return "malformed"
        if digest != item.sha256:
            return "integrity"
        if item.locality != "cloud" and target_locality != "local" and not allow_local_to_cloud:
            return "local_only"                                  # localidade desconhecida conta como local
        if any(looks_secret(value) for value in (item.text, item.source, item.author, item.record_id)):
            return "secret"
        return None

    def _search(self, query: str, project_id: str) -> tuple[str, Sequence[KnowledgeItem]]:
        if self._source is None:
            return "unavailable", ()
        with self._lock:
            self._hung = {t for t in self._hung if t.is_alive()}
            if self._hung:
                return "timeout", ()                             # fonte travada: nao acumular threads
        box: list = []

        def run() -> None:
            try:
                box.append(("ok", tuple(self._source.search(query, project_id))))
            except Exception:  # noqa: BLE001 - fonte de terceiro: qualquer falha e indisponibilidade
                box.append(("unavailable", ()))

        thread = threading.Thread(target=run, name="p2s-recall", daemon=True)       # daemon: fonte travada nao segura o processo
        thread.start()
        thread.join(self._timeout_s)
        if thread.is_alive():      # desistimos dela: e travada por definicao, sem comparar relogio (resolucao de ~16 ms no Windows)
            with self._lock:
                self._hung.add(thread)
        return box[0] if box else ("timeout", ())

    def _record(self, event: dict) -> None:
        self._events.parent.mkdir(parents=True, exist_ok=True)
        lock = self._events.with_name(self._events.name + ".lock")
        with locked(lock, self._timeout_s), open(self._events, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
