"""hermes_memory.py — fonte read-only sobre a memoria curada do Hermes (`<HERMES_HOME>/memories/MEMORY.md`).

Le o arquivo, nao importa nem executa o Hermes. Formato do Hermes (conferido em HEAD 048096d): entradas UTF-8 separadas
por "\\n§\\n", sem metadados. A proveniencia vem de um cabecalho NOSSO na primeira linha de cada entrada:

    [p2s id=<id> project=<projeto> author=<provedor:modelo> locality=<local|cloud> supersedes=<id>]
    <texto>

Entrada sem cabecalho completo nao e entregue: sem projeto nao ha isolamento. O `sha256` e o do corpo como lido agora;
ele amarra a entrega ao evento, nao prova que ninguem editou o arquivo.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .knowledge_recall import KnowledgeItem

DELIMITER = "\n§\n"
MAX_FILE_BYTES = 1_000_000
_HEADER = re.compile(r"\[p2s id=([A-Za-z0-9._:-]{1,64}) project=([A-Za-z0-9._:-]{1,64}) author=([A-Za-z0-9._:-]{1,100})"
                     r" locality=(local|cloud)(?: supersedes=([A-Za-z0-9._:-]{1,64}))?\]")
_WORD = re.compile(r"\w{3,}")


class HermesMemorySource:
    def __init__(self, home: Path):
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
        parsed = []
        for entry in entries:
            head, _, body = entry.partition("\n")
            match = _HEADER.fullmatch(head.strip())
            if match and body.strip():
                parsed.append((*match.groups(), body.strip()))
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
