"""hermes_memory.py — fonte read-only sobre a memoria curada do Hermes (`<HERMES_HOME>/memories/MEMORY.md`).

Le o arquivo, nao importa nem executa o Hermes. Formato do Hermes (conferido em HEAD 048096d): entradas UTF-8 separadas
por "\\n§\\n", sem metadados. A proveniencia vem de um cabecalho NOSSO na primeira linha de cada entrada:

    [p2s id=<id> project=<projeto> author=<provedor:modelo> locality=<local|cloud> supersedes=<id> mac=<hmac>]
    <texto>

So e entregue a entrada com HMAC valido (chave fora do HERMES_HOME): qualquer outro escritor do arquivo, inclusive um
agente Hermes, conseguiria forjar projeto, autor, localidade e `supersedes`. O que o Hermes grava sozinho NAO chega aos
agentes. Quem le o disco inteiro (e portanto a chave) esta fora deste modelo de ameaca.
"""
from __future__ import annotations

import hashlib
import hmac
import re
from pathlib import Path

from .knowledge_recall import KnowledgeItem

DELIMITER = "\n§\n"
MAX_FILE_BYTES = 1_000_000
_HEADER = re.compile(r"\[p2s id=([A-Za-z0-9._:-]{1,64}) project=([A-Za-z0-9._:-]{1,64}) author=([A-Za-z0-9._:-]{1,100})"
                     r" locality=(local|cloud)(?: supersedes=([A-Za-z0-9._:-]{1,64}))? mac=([0-9a-f]{64})\]")
_WORD = re.compile(r"\w{3,}")


def _mac(key: bytes, fields: str, body: str) -> str:
    return hmac.new(key, f"{fields}\n{body}".encode(), hashlib.sha256).hexdigest()


def signed_entry(key: bytes, *, record_id: str, project_id: str, author: str, locality: str, body: str,
                 supersedes: str | None = None) -> str:
    fields = f"id={record_id} project={project_id} author={author} locality={locality}"
    fields += f" supersedes={supersedes}" if supersedes else ""
    return f"[p2s {fields} mac={_mac(key, fields, body)}]\n{body}"


def parse_entry(key: bytes, entry: str) -> tuple | None:
    """(id, projeto, autor, localidade, supersedes, corpo) somente se o HMAC confere."""
    head, _, body = entry.strip().partition("\n")
    match = _HEADER.fullmatch(head.strip())
    body = body.strip()
    if not match or not body:
        return None
    fields = head.strip()[len("[p2s "):head.strip().rindex(" mac=")]
    try:
        valid = hmac.compare_digest(_mac(key, fields, body), match.group(6))
    except UnicodeEncodeError:
        return None
    return (*match.groups()[:5], body) if valid else None


class HermesMemorySource:
    def __init__(self, home: Path, key: bytes):
        if len(key) < 16:
            raise ValueError("chave curta")
        self._key = key
        self._home = Path(home)                       # sempre explicito: nunca o home padrao da pessoa

    def search(self, query: str, project_id: str) -> list[KnowledgeItem]:
        if not self._home.is_dir():
            raise FileNotFoundError("HERMES_HOME configurado nao existe")
        path = self._home / "memories" / "MEMORY.md"
        if not path.exists():
            return []
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("MEMORY.md maior que o limite")
        entries = [e.strip() for e in path.read_text(encoding="utf-8-sig").split(DELIMITER)]
        parsed = [fields for fields in (parse_entry(self._key, entry) for entry in entries) if fields]
        # So o mesmo projeto invalida: outro projeto nao apaga decisao deste.
        superseded = {(project, old): new for new, project, _, _, old, _ in parsed if old}
        wanted = {w.lower() for w in _WORD.findall(query)}
        found = []
        for record_id, project, author, locality, _, body in parsed:
            if project != project_id or not wanted & {w.lower() for w in _WORD.findall(body)}:
                continue
            found.append(KnowledgeItem(record_id=record_id, source="hermes:memory", author=author, text=body,
                                       sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(), project_id=project,
                                       locality=locality, superseded_by=superseded.get((project, record_id))))
        return found
