"""hermes_memory_write.py — gravacao CONTROLADA na memoria curada do Hermes. DECISAO PENDENTE DO OWNER.

A SPEC P2S-RUNTIME-HERMES-SHARED-INTELLIGENCE-001 (proposta) e somente leitura. Este modulo so entra com a SPEC de
gravacao aprovada. Regras: so por comando confirmado da pessoa (`confirmed is True`); proveniencia assinada; versao por
`supersedes` sem bifurcacao; sem segredo; o texto nao pode forjar cabecalho nem separador; limite do Hermes respeitado.

`locality=local` e RECUSADA: o Hermes poe o MEMORY.md inteiro no prompt do modelo dele, sem olhar cabecalho nem
projeto. Pelo mesmo motivo o isolamento por projeto vale para o NOSSO recall, nao para um agente Hermes.

Protocolo do Hermes (HEAD 048096d): trava no byte 0 de `MEMORY.md.lock`, releitura dentro da trava, escrita atomica.
O Hermes real tambem varre ameacas na escrita dele; esta gravacao NAO faz essa varredura.
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from .durable_file import write_durable
from .file_lock import LockTimeout, locked
from .hermes_memory import _HEADER, DELIMITER, parse_entry, project_home, signed_entry
from .knowledge_recall import looks_secret

CHAR_LIMIT = 2200                                    # padrao do Hermes para MEMORY.md
_NAME = re.compile(r"[A-Za-z0-9._:-]{1,64}")


class WriteRefused(ValueError):
    """O motivo e um codigo curto, sem o texto."""


def _entries(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [e.strip() for e in path.read_text(encoding="utf-8-sig").split(DELIMITER) if e.strip()]


def _memory(root: Path, project_id: str) -> Path:
    if not Path(root).is_dir():
        raise WriteRefused("no_home")
    try:
        path = project_home(root, project_id) / "memories" / "MEMORY.md"
    except ValueError as exc:
        raise WriteRefused("invalid") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _lock(path: Path):
    return locked(path.with_name(path.name + ".lock"))


def record(root: Path, key: bytes, *, text: str, project_id: str, author: str, locality: str, confirmed: bool,
           supersedes: str | None = None, char_limit: int = CHAR_LIMIT) -> str:
    """Devolve o id da entrada. `confirmed` e o comando da pessoa: nada e gravado sozinho. A versao substituida SAI do
    arquivo: se ficasse, remover a nova (o Hermes pode) faria a invalidada voltar a valer. `char_limit` acompanha o
    `memory.memory_char_limit` do home."""
    if confirmed is not True:
        raise WriteRefused("not_confirmed")
    body = text.strip()
    if locality == "local":
        raise WriteRefused("local_not_allowed")
    names = (project_id, author, supersedes or "x")
    if not body or locality != "cloud" or len(key) < 16 or not all(_NAME.fullmatch(v) for v in names):
        raise WriteRefused("invalid")
    if "§" in body or "[p2s " in body or "\r" in body:
        raise WriteRefused("forged_structure")
    try:
        body.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise WriteRefused("invalid") from exc
    if any(looks_secret(value) for value in (body, *names)):
        raise WriteRefused("secret")
    path = _memory(root, project_id)
    record_id = uuid.uuid4().hex[:12]
    entry = signed_entry(key, record_id=record_id, project_id=project_id, author=author, locality=locality,
                         body=body, supersedes=supersedes)
    try:
        with _lock(path):
            entries = _entries(path)
            if supersedes:
                mine = [p for p in (parse_entry(key, e) for e in entries) if p and p[1] == project_id]
                if not any(p[0] == supersedes for p in mine):
                    raise WriteRefused("unknown_superseded")      # so se invalida o que existe NESTE projeto
                entries = [e for e in entries if (parse_entry(key, e) or (None, None))[:2] != (supersedes, project_id)]
            text_out = DELIMITER.join([*entries, entry])
            if len(text_out) > char_limit:
                raise WriteRefused("memory_full")
            write_durable(path, text_out)
    except (LockTimeout, PermissionError) as exc:                # leitor segurando o arquivo no Windows
        raise WriteRefused("busy") from exc
    return record_id


def forget(root: Path, key: bytes, *, record_id: str, project_id: str, confirmed: bool) -> bool:
    """Apaga a entrada e as ligadas a ela por `supersedes` que ainda estejam no arquivo."""
    if confirmed is not True:
        raise WriteRefused("not_confirmed")
    path = _memory(root, project_id)
    try:
        with _lock(path):
            entries = _entries(path)
            # Grafo pelos cabecalhos, inclusive os que nao conferem: a cadeia inteira sai, nos dois sentidos.
            claims = []
            for index, entry in enumerate(entries):
                match = _HEADER.fullmatch(entry.partition("\n")[0].strip())
                if match and match.group(2) == project_id:
                    claims.append((index, match.group(1), match.group(5), parse_entry(key, entry) is not None))
            chain, grew = {record_id}, True
            while grew:
                before = len(chain)
                for _, own, older, _ in claims:
                    if older and (own in chain or older in chain):
                        chain |= {own, older}
                grew = len(chain) > before
            members = [claim for claim in claims if claim[1] in chain]
            if not members:
                return False
            if not all(claim[3] for claim in members):
                raise WriteRefused("modified_entry")             # alguem escreveu nela: nao apagar as cegas
            drop = {claim[0] for claim in members}
            write_durable(path, DELIMITER.join(e for i, e in enumerate(entries) if i not in drop))
    except (LockTimeout, PermissionError) as exc:                # leitor segurando o arquivo no Windows
        raise WriteRefused("busy") from exc
    return True
