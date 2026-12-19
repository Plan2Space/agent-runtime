"""hermes_memory_write.py — gravacao CONTROLADA na memoria curada do Hermes. DECISAO PENDENTE DO OWNER.

A SPEC P2S-RUNTIME-HERMES-SHARED-INTELLIGENCE-001 (proposta) e somente leitura. Este modulo so entra com a SPEC de
gravacao aprovada. Regras: so por comando confirmado da pessoa; proveniencia obrigatoria; versao por `supersedes`
(a entrada antiga fica); sem segredo; o texto nao pode forjar cabecalho nem separador; limite do Hermes respeitado.

Protocolo do Hermes (HEAD 048096d): trava no byte 0 de `MEMORY.md.lock`, releitura dentro da trava, escrita atomica.
O Hermes real tambem varre ameacas na escrita dele; esta gravacao NAO faz essa varredura.
"""
from __future__ import annotations

import contextlib
import os
import re
import uuid
from collections.abc import Iterator
from pathlib import Path

from .durable_file import write_durable
from .hermes_memory import DELIMITER
from .knowledge_recall import _SECRET

CHAR_LIMIT = 2200                                    # padrao do Hermes para MEMORY.md
_NAME = re.compile(r"[A-Za-z0-9._:-]{1,64}")


class WriteRefused(ValueError):
    """O motivo e um codigo curto, sem o texto."""


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    with open(path.with_name(path.name + ".lock"), "a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield


def _entries(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [e.strip() for e in path.read_text(encoding="utf-8-sig").split(DELIMITER) if e.strip()]


def _save(path: Path, entries: list[str]) -> None:
    text = DELIMITER.join(entries)
    if len(text) > CHAR_LIMIT:
        raise WriteRefused("memory_full")
    write_durable(path, text)


def _memory(home: Path) -> Path:
    if not Path(home).is_dir():
        raise WriteRefused("no_home")
    path = Path(home) / "memories" / "MEMORY.md"
    path.parent.mkdir(exist_ok=True)
    return path


def record(home: Path, *, text: str, project_id: str, author: str, locality: str, confirmed: bool,
           supersedes: str | None = None) -> str:
    """Devolve o id da entrada. `confirmed` e o comando da pessoa: nada e gravado sozinho."""
    if not confirmed:
        raise WriteRefused("not_confirmed")
    body = text.strip()
    if not body or locality not in ("local", "cloud"):
        raise WriteRefused("invalid")
    if not all(_NAME.fullmatch(v) for v in (project_id, author[:64], supersedes or "x")) or len(author) > 64:
        raise WriteRefused("invalid")
    if "§" in body or "[p2s " in body or "\r" in body:
        raise WriteRefused("forged_structure")
    if _SECRET.search(body):
        raise WriteRefused("secret")
    path = _memory(home)
    record_id = uuid.uuid4().hex[:12]
    tail = f" supersedes={supersedes}" if supersedes else ""
    entry = f"[p2s id={record_id} project={project_id} author={author} locality={locality}{tail}]\n{body}"
    with _locked(path):
        entries = _entries(path)
        if supersedes and not any(e.startswith(f"[p2s id={supersedes} project={project_id} ") for e in entries):
            raise WriteRefused("unknown_superseded")      # so se invalida o que existe NESTE projeto
        _save(path, [*entries, entry])
    return record_id


def forget(home: Path, *, record_id: str, project_id: str, confirmed: bool) -> bool:
    """Apaga uma entrada do projeto. Devolve False se nao existe."""
    if not confirmed:
        raise WriteRefused("not_confirmed")
    path = _memory(home)
    prefix = f"[p2s id={record_id} project={project_id} "
    with _locked(path):
        entries = _entries(path)
        kept = [e for e in entries if not e.startswith(prefix)]
        if len(kept) == len(entries):
            return False
        write_durable(path, DELIMITER.join(kept))
    return True
