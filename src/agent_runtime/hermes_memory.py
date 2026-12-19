"""hermes_memory.py — fonte read-only sobre a memoria curada do Hermes (`<raiz>/<projeto>/memories/MEMORY.md`).

UM HERMES_HOME por projeto: o agente do Hermes le o MEMORY.md inteiro do seu home, sem olhar cabecalho.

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
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .knowledge_recall import KnowledgeItem, looks_secret

DELIMITER = "\n§\n"
MAX_FILE_BYTES = 1_000_000
_HEADER = re.compile(r"\[p2s id=([A-Za-z0-9._:-]{1,64}) project=([A-Za-z0-9._:-]{1,64}) author=([A-Za-z0-9._:-]{1,100})"
                     r" locality=(local|cloud)(?: supersedes=([A-Za-z0-9._:-]{1,64}))? mac=([0-9a-f]{64})\]")
_WORD = re.compile(r"\w{3,}")


# So minusculas: no Windows `planta` e `Planta` seriam a mesma pasta, e um agente Hermes veria os dois projetos.
_PROJECT = re.compile(r"[a-z0-9_-][a-z0-9._-]{0,63}")
_RESERVED = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\..*)?")
_EMPTY = ("que qual quais como para por com uma uns umas dos das nos nas aos esta este essa esse isso isto "
          "sao ser tem mas sobre quando onde the and for with what which this that are was")
_STOPWORDS = frozenset(_EMPTY.split())


def project_home(root: Path, project_id: str) -> Path:
    """`project_id` vira nome de pasta: sem separador, sem `:` e sem comecar por ponto."""
    if not _PROJECT.fullmatch(project_id) or project_id.endswith(".") or _RESERVED.fullmatch(project_id):
        raise ValueError("projeto invalido")
    return Path(root) / project_id


def _forms(text: str) -> set[str]:
    """Palavras sem acento, com o singular provavel ("banheiros" acha "banheiro"; "portoes" acha "portao")."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    forms: set[str] = set()
    for word in _WORD.findall(plain):
        if word in _STOPWORDS:
            continue
        forms.add(word)
        if word.endswith(("oes", "aes")):
            forms.add(word[:-3] + "ao")
        if word.endswith("s"):
            forms.add(word[:-1])
        if word.endswith("es"):
            forms.add(word[:-2])
    return forms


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
    def __init__(self, root: Path, key: bytes):
        if len(key) < 16:
            raise ValueError("chave curta")
        self._key = key
        self._root = Path(root)                       # sempre explicito: nunca o home padrao da pessoa

    def search(self, query: str, project_id: str) -> list[KnowledgeItem]:
        if not self._root.is_dir():
            raise FileNotFoundError("raiz configurada do Hermes nao existe")
        path = project_home(self._root, project_id) / "memories" / "MEMORY.md"
        if not path.exists():
            return []
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("MEMORY.md maior que o limite")
        entries = [e.strip() for e in path.read_text(encoding="utf-8-sig").split(DELIMITER)]
        parsed = [fields for fields in (parse_entry(self._key, entry) for entry in entries) if fields]
        # So o mesmo projeto invalida: outro projeto nao apaga decisao deste.
        superseded = {(project, old): new for new, project, _, _, old, _ in parsed if old}
        wanted = _forms(query)
        found = []
        for record_id, project, author, locality, _, body in parsed:
            if project != project_id or not wanted & _forms(body):
                continue
            found.append(KnowledgeItem(record_id=record_id, source="hermes:memory", author=author, text=body,
                                       sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(), project_id=project,
                                       locality=locality, superseded_by=superseded.get((project, record_id))))
        return found


@dataclass(frozen=True)
class ListedEntry:
    record_id: str
    author: str
    locality: str
    supersedes: str | None
    text: str
    sha256: str


@dataclass(frozen=True)
class Listing:
    entries: tuple[ListedEntry, ...] = ()
    omitted: dict[str, int] = field(default_factory=dict)      # unsigned | other_project | secret
    used_chars: int = 0                                        # do arquivo inteiro, o que conta no limite do Hermes


def list_entries(root: Path, key: bytes, project_id: str) -> Listing:
    """Para a pessoa ver o que esta guardado: as entradas assinadas do projeto; o resto so e contado, sem texto."""
    if len(key) < 16:
        raise ValueError("chave curta")
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError("raiz configurada do Hermes nao existe")
    path = project_home(root, project_id) / "memories" / "MEMORY.md"
    if not path.exists():
        return Listing()
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("MEMORY.md maior que o limite")
    content = path.read_text(encoding="utf-8-sig")
    entries: list[ListedEntry] = []
    omitted: dict[str, int] = {}
    for raw in filter(None, (e.strip() for e in content.split(DELIMITER))):
        parsed = parse_entry(key, raw)
        if parsed is None:
            reason = "unsigned"
        elif parsed[1] != project_id:
            reason = "other_project"
        elif looks_secret(parsed[5]):
            reason = "secret"
        else:
            record_id, _, author, locality, supersedes, body = parsed
            entries.append(ListedEntry(record_id, author, locality, supersedes, body,
                                       hashlib.sha256(body.encode("utf-8")).hexdigest()))
            continue
        omitted[reason] = omitted.get(reason, 0) + 1
    return Listing(tuple(entries), omitted, len(content))
