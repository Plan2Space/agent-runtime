"""knowledge_recall.py — a porta unica de leitura da memoria compartilhada (P2S-RUNTIME-HERMES-SHARED-INTELLIGENCE-001).

`recall` e `open` sobre fontes SO LEITURA (`knowledge_sources.py`). Aqui ficam as regras que valem para qualquer fonte:
projeto antes do texto, LOCAL_ONLY, marcacao local, autorizacao de nuvem, segredo omite o item inteiro, orcamento,
tempo limite e o evento verificavel sem texto. Nao ha operacao de escrita nem de remocao sobre as fontes.
Contrato: docs/contracts/knowledge-recall.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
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
MAX_RECORD_CHARS = 400_000      # acima disto o registro nao e examinado nem entregue
MAX_EXCERPT_CHARS = 2_000       # por item no `recall`; o resto se le com `open` e `offset`
MIN_EXCERPT_CHARS = 200
MAX_ITEMS = 8
MAX_QUERY_CHARS = 2_000
MAX_BUDGET_CHARS = 200_000

_WORD = re.compile(r"[^\W_]{2,}")
_STOPWORDS = frozenset({
    "que", "qual", "quais", "como", "para", "por", "com", "uma", "uns", "umas", "dos", "das",
    "nos", "nas", "aos", "esta", "este", "essa", "esse", "isso", "isto", "sao", "ser", "tem",
    "mas", "sobre", "quando", "onde", "de", "da", "do", "em", "no", "na", "os", "as",
    "um", "se", "ou", "ao", "eu", "the", "and", "for", "with", "what", "which", "this",
    "that", "are", "was", "of", "to", "in", "on", "is", "it"})


def looks_secret(value: str) -> bool:
    """Busca tambem sem acento e sem caracter invisivel: "é" composto, decomposto ou "e" valem o mesmo."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", value) if unicodedata.category(c) not in ("Mn", "Cf"))
    return bool(_SECRET.search(value) or _SECRET.search(plain))


def fold(text: str) -> str:
    """Minusculas sem acento, um caractere por caractere: a posicao achada vale no texto original."""
    return "".join(unicodedata.normalize("NFD", c)[0].lower()[0] for c in text)


def words(text: str) -> set[str]:
    """Palavras sem acento, com o singular provavel ("banheiros" acha "banheiro"; "portoes" acha "portao")."""
    forms: set[str] = set()
    for word in _WORD.findall(fold(unicodedata.normalize("NFC", text))):
        if word in _STOPWORDS:
            continue
        forms.add(word)
        if word.endswith(("oes", "aes")):
            forms.add(word[:-3] + "ao")
        if len(word) > 3 and word.endswith("s"):
            forms.add(word[:-1])
        if len(word) > 4 and word.endswith("es"):
            forms.add(word[:-2])
    return forms


@dataclass(frozen=True)
class Record:
    """O que uma fonte le. `conversation_id` so em registro de conversa."""
    record_id: str
    source: str
    author: str
    title: str
    text: str
    at: int                                   # ms desde 1970; 0 = desconhecido
    project_id: str | None
    locality: str = "local"                   # "cloud" so com marcacao conhecida
    conversation_id: str | None = None
    local_only: bool = False
    local_model_answer: bool = False


@dataclass(frozen=True)
class Scope:
    """Fixado pelo app, nunca pelo modelo."""
    conversation_id: str
    project_id: str | None


class Source(Protocol):
    name: str

    def records(self, scope: Scope) -> Iterable[Record]: ...


@dataclass(frozen=True)
class Item:
    record_id: str
    source: str
    author: str
    title: str
    at: int
    text: str                                 # trecho do proprio registro, nunca resumo
    sha256: str                               # do registro INTEIRO
    offset: int
    total_chars: int
    local: bool


@dataclass(frozen=True)
class Result:
    outcome: str                              # ok | disabled | unavailable | timeout | local_only | not_found
    items: tuple[Item, ...] = ()
    omitted: dict[str, int] = field(default_factory=dict)
    failed_sources: tuple[str, ...] = ()


class Recall:
    def __init__(self, sources: Sequence[Source], events: Path, *, enabled: bool = True,
                 disabled_conversations: Iterable[str] = (), cloud_projects: Iterable[str] = (),
                 local_only_profile: Callable[[], bool] = lambda: False,
                 local_only_conversation: Callable[[str], bool] = lambda _: False, timeout_s: float = 5.0,
                 clock: Callable[[], float] = time.time):
        self._sources, self._events, self._enabled = tuple(sources), Path(events), enabled
        self._off, self._cloud = frozenset(disabled_conversations), frozenset(cloud_projects)
        self._local_only_profile, self._timeout_s, self._clock = local_only_profile, timeout_s, clock
        self._local_only_conversation = local_only_conversation
        self._lock = threading.Lock()
        self._hung: set[threading.Thread] = set()

    def recall(self, *, conversation_id: str, project_id: str | None, query: str, budget_chars: int,
               target_locality: str, allow_local_to_cloud: bool = False, local_model: str | None = None,
               device: str | None = None) -> Result:
        """Nunca levanta por falha de fonte: o envio de quem chamou segue sem o conhecimento."""
        if not self._enabled or conversation_id in self._off:
            return Result("disabled")                               # nada lido, nada gravado
        started = time.monotonic()
        query = query[:MAX_QUERY_CHARS] if isinstance(query, str) else ""
        budget = _bounded(budget_chars)
        cloud = target_locality != "local"
        outcome, records, failed = "ok", (), ()
        if cloud and self._stays_local(conversation_id):
            outcome = "local_only"                                  # nem chega a ler
        else:
            outcome, records, failed = self._load(Scope(conversation_id, project_id))
            if cloud and _marked_local_only(records, conversation_id):
                outcome, records = "local_only", ()
        omitted: dict[str, int] = {}
        items: list[Item] = []
        try:
            wanted = words(query)
            visible = []
            for record in records:
                if not _visible(record, conversation_id, project_id):
                    continue                                        # o projeto vem antes de qualquer leitura do texto
                if len(record.text) > MAX_RECORD_CHARS:
                    omitted["too_large"] = omitted.get("too_large", 0) + 1
                    continue
                visible.append(record)
            used = 0
            for record in _ranked(visible, wanted):
                reason = self._forbidden(record, conversation_id, project_id, cloud, allow_local_to_cloud,
                                         scan=False)
                room = min(MAX_EXCERPT_CHARS, budget - used)
                if reason is None and (len(items) >= MAX_ITEMS or room < min(MIN_EXCERPT_CHARS, len(record.text))):
                    reason = "budget"
                reason = reason or self._forbidden(record, conversation_id, project_id, cloud, allow_local_to_cloud)
                if reason:
                    omitted[reason] = omitted.get(reason, 0) + 1
                    continue
                start = _window(record.text, wanted, room)
                items.append(_item(record, start, room))
                used += len(items[-1].text)
        except Exception:  # noqa: BLE001 - registro malformado de uma fonte nao derruba o envio
            outcome, items, omitted = "unavailable", [], {}
        items.sort(key=lambda i: i.at)                              # em ordem: o mais novo por ultimo
        result = Result(outcome, tuple(items), omitted, failed)
        return self._logged("recall", result, conversation_id, project_id, target_locality, query, started,
                            local_model, device, {})

    def open(self, *, conversation_id: str, project_id: str | None, record_id: str, budget_chars: int,
             target_locality: str, offset: int = 0, query: str = "", allow_local_to_cloud: bool = False,
             local_model: str | None = None, device: str | None = None) -> Result:
        """Mesmas regras do `recall`. Outro projeto, proibido ou inexistente: a mesma resposta `not_found`."""
        if not self._enabled or conversation_id in self._off:
            return Result("disabled")
        started = time.monotonic()
        budget = _bounded(budget_chars)
        cloud = target_locality != "local"
        refusal, outcome, records, failed = "not_found", "ok", (), ()
        if cloud and self._stays_local(conversation_id):
            refusal = "local_only"
        else:
            outcome, records, failed = self._load(Scope(conversation_id, project_id))
            if cloud and _marked_local_only(records, conversation_id):
                refusal, records = "local_only", ()
        items: tuple[Item, ...] = ()
        try:
            record = next((r for r in records if r.record_id == record_id), None)
            if record is not None:
                if not _visible(record, conversation_id, project_id):
                    refusal = "other_project"
                elif len(record.text) > MAX_RECORD_CHARS:
                    refusal = "too_large"
                else:
                    refusal = self._forbidden(record, conversation_id, project_id, cloud, allow_local_to_cloud)
                    start = offset if isinstance(offset, int) and offset > 0 else 0
                    if refusal is None and (budget <= 0 or start >= len(record.text) > 0):
                        refusal = "budget" if budget <= 0 else "offset"
                    if refusal is None:
                        items = (_item(record, start, budget),)
        except Exception:  # noqa: BLE001
            outcome, refusal, items = "unavailable", "malformed", ()
        if outcome == "ok" and not items:
            outcome = "not_found"
        asked = record_id if isinstance(record_id, str) and _ID.fullmatch(record_id) and not looks_secret(record_id) \
            else _digest(str(record_id))
        extra = {"requested": asked} if items else {"requested": asked, "refusal": refusal}
        return self._logged("open", Result(outcome, items, {}, failed), conversation_id, project_id, target_locality,
                            query, started, local_model, device, extra)

    def _forbidden(self, record: Record, conversation_id: str, project_id: str | None, cloud: bool,
                   allow_local_to_cloud: bool, *, scan: bool = True) -> str | None:
        """`scan=False`: so as regras baratas; a busca de segredo fica para o que vai mesmo ser entregue."""
        if cloud:
            own = record.conversation_id == conversation_id
            if record.local_only:
                return "local_only"                                 # nenhuma autorizacao libera
            # A autorizacao de local para nuvem vale so para resposta de modelo local da propria conversa.
            if record.locality != "cloud" and not (own and record.local_model_answer and allow_local_to_cloud):
                return "local"
            if not own and project_id not in self._cloud:
                return "no_cloud_authorization"
        if not scan:
            return None
        if any(looks_secret(v) for v in (record.text, record.title, record.source, record.author, record.record_id)):
            return "secret"
        return None if _ID.fullmatch(record.record_id) else "malformed"

    def _stays_local(self, conversation_id: str) -> bool:
        try:
            return bool(self._local_only_profile() or self._local_only_conversation(conversation_id))
        except Exception:  # noqa: BLE001 - na duvida, nada sai
            return True

    def _load(self, scope: Scope) -> tuple[str, Sequence[Record], tuple[str, ...]]:
        with self._lock:
            self._hung = {t for t in self._hung if t.is_alive()}
            if self._hung:
                return "timeout", (), ()                            # fonte travada: nao acumular threads
        box: list = []

        def run() -> None:
            records: list[Record] = []
            failed: list[str] = []
            for source in self._sources:
                try:
                    records.extend(tuple(source.records(scope)))
                except Exception:  # noqa: BLE001 - qualquer falha e indisponibilidade daquela fonte
                    failed.append(source.name)
            usable = len(failed) < len(self._sources) or bool(records)
            box.append(("ok" if usable else "unavailable", records, tuple(failed)))

        thread = threading.Thread(target=run, name="p2s-recall", daemon=True)       # fonte travada nao segura o processo
        thread.start()
        thread.join(self._timeout_s)
        if thread.is_alive():      # desistimos dela: e travada por definicao, sem comparar relogio (~16 ms no Windows)
            with self._lock:
                self._hung.add(thread)
        return box[0] if box else ("timeout", (), ())

    def _logged(self, op: str, result: Result, conversation_id: str, project_id: str | None, target: str, query: str,
                started: float, local_model: str | None, device: str | None, extra: dict) -> Result:
        event = {"at": self._clock(), "op": op, "conversationId": conversation_id, "projectId": project_id,
                 "targetLocality": target, "queryHash": _digest(str(query)), "outcome": result.outcome,
                 "recordIds": [i.record_id for i in result.items], "sha256": [i.sha256 for i in result.items],
                 "bytes": sum(len(i.text.encode("utf-8", "replace")) for i in result.items),
                 "omitted": result.omitted, "failedSources": list(result.failed_sources),
                 "latencyMs": round((time.monotonic() - started) * 1000), "localModel": local_model,
                 "device": device, **extra}
        try:
            self._events.parent.mkdir(parents=True, exist_ok=True)
            lock = self._events.with_name(self._events.name + ".lock")
            with locked(lock, self._timeout_s), open(self._events, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
        except (OSError, TypeError, ValueError):
            return Result("unavailable")                            # sem evento verificavel, nada e entregue
        return result


def _bounded(budget: object) -> int:
    return min(max(budget, 0), MAX_BUDGET_CHARS) if isinstance(budget, int) else 0


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _marked_local_only(records: Sequence[Record], conversation_id: str) -> bool:
    """Conversa marcada LOCAL_ONLY nao pede nada para a nuvem, nem conteudo de outra conversa (SEC-01)."""
    return any(r.local_only and r.conversation_id == conversation_id for r in records)


def _visible(record: Record, conversation_id: str, project_id: str | None) -> bool:
    if record.conversation_id is not None and record.conversation_id == conversation_id:
        return True
    return project_id is not None and record.project_id == project_id


def _ranked(records: list[Record], wanted: set[str]) -> list[Record]:
    """Busca por palavras: a rara pesa mais que a comum, o titulo conta de novo e registro longo nao ganha por tamanho.
    Empate: o mais novo."""
    found = [(record, words(record.title), words(record.text)) for record in records]
    seen = Counter(word for _, title, body in found for word in wanted & (title | body))
    average = sum(len(body) for _, _, body in found) / len(found) if found else 0
    scored = []
    for record, title, body in found:
        weight = {word: math.log(1 + len(found) / seen[word]) for word in wanted & (title | body)}
        if weight:
            length = 0.5 + 0.5 * len(body) / (average or 1)
            score = sum(weight.values()) / length + sum(weight[w] for w in wanted & title)
            scored.append((score, record.at, record))
    scored.sort(key=lambda s: s[:2], reverse=True)
    return [record for _, _, record in scored]


def _window(text: str, wanted: set[str], room: int) -> int:
    if len(text) <= room:
        return 0
    flat = fold(text)
    found = [at for at in (flat.find(word) for word in wanted) if at >= 0]
    return max(0, min(min(found, default=0) - room // 10, len(text) - room))


def _item(record: Record, start: int, room: int) -> Item:
    return Item(record.record_id, record.source, record.author, record.title, record.at,
                record.text[start:start + room], _digest(record.text), start, len(record.text),
                record.locality != "cloud" or record.local_only)
