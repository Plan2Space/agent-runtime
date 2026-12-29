"""knowledge_sources.py — as fontes oficiais, SO LEITURA: conversas do Agent Bar Next, apelidos e estrelas, SPECs no Git
e catalogo de execucoes do motor. Nada e copiado, indexado em disco, renomeado nem reescrito (R-01, R-02).

O projeto de cada registro e decidido aqui, pela regra do app (SPEC 3.1). Registro sem projeto determinavel nao sai.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path

from .knowledge_recall import Record, Scope, looks_secret

READER_VERSION = 1                               # versao do arquivo de conversa que este leitor entende
_FILE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")   # o mesmo do `conversation-store.js`
_TURN = re.compile(r"[A-Za-z0-9_-]{1,64}")
_TERMINAL = frozenset({"done", "error", "cancelled"})
_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,200}")
MAX_FILE_BYTES = 20_000_000
MAX_TITLE = 120
NEUTRAL_TITLE = "Conversa"


def _json(path: Path) -> object:
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("arquivo maior que o limite")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _optional(path: Path) -> dict:
    """{} quando nao existe; levanta quando existe e nao se le."""
    try:
        value = _json(path)
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"formato desconhecido: {path.name}")  # noqa: TRY004
    return value


def _folder(value: object) -> str | None:
    """A pasta normalizada, como o `path.resolve` do app (minusculas no Windows)."""
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        return None
    folder = os.path.abspath(value.strip())
    return folder.lower() if os.name == "nt" else folder


def folder_project(folder: str) -> str:
    return "ws-" + hashlib.sha256(_folder(folder).encode("utf-8")).hexdigest()[:32]


class Projects:
    """Pasta -> projeto. `links` sao as pastas que a PESSOA ligou pela tela; nenhum modelo escreve isto."""

    def __init__(self, data_dir: Path, links: Mapping[str, str] | None = None):
        self._preferences = Path(data_dir) / "preferences.json"
        self._links = {_folder(k): v for k, v in (links or {}).items()}

    def local_only_profile(self) -> bool:
        policy = _optional(self._preferences).get("modelPolicy")
        return isinstance(policy, dict) and policy.get("profile") in ("LOCAL_ONLY", "TEST")

    def profiles(self) -> dict[str, str]:
        stored = _optional(self._preferences).get("projectProfiles")
        return {p["id"]: _folder(p.get("workspace")) for p in stored or []
                if isinstance(p, dict) and isinstance(p.get("id"), str)}

    def of_conversation(self, workspace: object, profile_id: object, profiles: Mapping[str, str]) -> str | None:
        folder = _folder(workspace)
        if folder is None:
            return None
        if folder in self._links:
            return self._links[folder]
        if isinstance(profile_id, str) and profiles.get(profile_id) == folder:
            return profile_id                    # o perfil so vale enquanto a pasta for a dele
        return folder_project(folder)

    def of_folders(self, folders: Iterable[object], project_id: str | None) -> str | None:
        """O `project_id` pedido quando alguma das pastas e dele; senao um outro projeto (ou None, sem pasta)."""
        profiles, other = self.profiles(), None
        for folder in filter(None, map(_folder, folders)):
            if folder in self._links:
                ids = {self._links[folder]}
            else:
                ids = {folder_project(folder), *(i for i, f in profiles.items() if f == folder)}
            if project_id in ids:
                return project_id
            other = other or self._links.get(folder) or folder_project(folder)
        return other


def _ms(value: object) -> int:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        try:
            return int(datetime.fromisoformat(value).timestamp() * 1000)
        except ValueError:
            return 0
    return 0


def _title(text: object) -> str:
    return " ".join(str(text or "").split())[:MAX_TITLE]


def _shared_title(stored: object, messages: list[dict]) -> str:
    """O titulo vai junto de TODO registro da conversa e o app o tira da primeira mensagem: so vale quando essa mensagem
    pode sair (nuvem) e nao tem segredo no texto INTEIRO (um token cortado deixa de ser reconhecido)."""
    at = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
    if at is None:
        return NEUTRAL_TITLE
    answer = messages[at + 1] if at + 1 < len(messages) else {}
    routing = answer.get("routing")
    first = str(messages[at].get("text") or "")
    if not (isinstance(routing, dict) and routing.get("locality") == "cloud") or looks_secret(first) \
            or looks_secret(str(stored or "")):
        return NEUTRAL_TITLE
    return _title(stored or first) or NEUTRAL_TITLE


class Conversations:
    """`<dados>/conversations/<id>.json`. So texto de mensagem: ferramenta, pensamento e anexo nao entram."""
    name = "conversations"

    def __init__(self, data_dir: Path, projects: Projects):
        self._folder, self._projects = Path(data_dir) / "conversations", projects

    def records(self, scope: Scope) -> list[Record]:
        if not self._folder.is_dir():
            raise FileNotFoundError("pasta de conversas nao existe")
        profiles = self._projects.profiles()
        found: list[Record] = []
        unknown = read = 0
        for path in sorted(self._folder.glob("*.json")):
            if not _FILE_ID.fullmatch(path.stem):
                continue
            try:
                value = _json(path)
                if not (isinstance(value, dict) and value.get("version") == READER_VERSION and value.get("id") == path.stem
                        and isinstance(value.get("messages"), list)):
                    raise ValueError("formato desconhecido")
                found.extend(self._read(value, scope, profiles))
                read += 1
            except (OSError, ValueError, TypeError, AttributeError):
                unknown += 1                     # arquivo danificado fica como esta: o app e quem decide
        if unknown and not read:
            raise ValueError("nenhuma conversa legivel")
        return found

    def marked_local_only(self, conversation_id: str) -> bool:
        """A marca vem do arquivo, mesmo sem nenhuma troca concluida. Ainda nao gravada: nao; ilegivel: levanta."""
        if not _FILE_ID.fullmatch(conversation_id):
            return False
        share = _optional(self._folder / f"{conversation_id}.json").get("contextShare")
        return isinstance(share, dict) and share.get("localOnly") is True

    def _read(self, value: dict, scope: Scope, profiles: Mapping[str, str]) -> Iterable[Record]:
        cid = value["id"]
        project = self._projects.of_conversation(value.get("workspace"), value.get("projectProfileId"), profiles)
        if cid != scope.conversation_id and (project is None or project != scope.project_id):
            return                               # outro projeto: o texto nem e montado
        share = value.get("contextShare")
        local_only = isinstance(share, dict) and share.get("localOnly") is True
        messages = [m for m in value["messages"] if isinstance(m, dict)]
        title = _shared_title(value.get("title"), messages)
        common = {"source": "conversation", "title": title, "project_id": project, "conversation_id": cid,
                  "local_only": local_only}
        for index, message in enumerate(messages):
            if message.get("role") != "user":
                continue
            answer = messages[index + 1] if index + 1 < len(messages) else {}
            if answer.get("role") != "assistant" or answer.get("turnId") != message.get("turnId"):
                answer = {}
            # A pergunta em andamento (a que motivou esta busca) nao e conhecimento.
            if (answer and answer.get("state") not in _TERMINAL) or (not answer and index == len(messages) - 1):
                continue
            turn = message.get("turnId")
            key = turn if isinstance(turn, str) and _TURN.fullmatch(turn) else str(index)
            routing = answer.get("routing") if isinstance(answer.get("routing"), dict) else {}
            envelope = message.get("envelope") if isinstance(message.get("envelope"), dict) else {}
            # A mensagem nao guarda hora propria: sem envelope, vale a ultima alteracao da conversa.
            at = _ms(envelope.get("at")) or _ms(value.get("updatedAt"))
            locality = "cloud" if routing.get("locality") == "cloud" else "local"
            text = message.get("text")
            if isinstance(text, str) and text.strip():
                yield Record(f"conv:{cid}:{key}:q", author="usuário", text=text, at=at, locality=locality, **common)
            if answer.get("state") != "done":
                continue
            said = "\n\n".join(p["text"] for p in answer.get("parts") or []
                               if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str))
            if said.strip():
                author = f"{routing.get('provider') or 'desconhecido'}:{routing.get('model') or 'desconhecido'}"
                yield Record(f"conv:{cid}:{key}:a", author=author, text=said, at=at, locality=locality,
                             local_model_answer=routing.get("locality") == "local", **common)


def _engine(data_dir: Path) -> str | None:
    """A raiz do motor, como o app a le (`bridge.json`)."""
    return _optional(Path(data_dir) / "bridge.json").get("engine")


class PlantNotes:
    """Apelidos, estrelas e motivos (`plant-notes.json`), do projeto cuja pasta e a raiz do motor."""
    name = "plant-notes"

    def __init__(self, data_dir: Path, projects: Projects):
        self._data, self._projects = Path(data_dir), projects

    def records(self, scope: Scope) -> list[Record]:
        saved = _optional(self._data / "plant-notes.json")
        if not saved:
            return []
        if saved.get("version") != 1 or not isinstance(saved.get("notes"), list):
            raise ValueError("arquivo de notas desconhecido")
        project = self._projects.of_folders([_engine(self._data)], scope.project_id)
        if project is None or project != scope.project_id:
            return []
        found = []
        for note in saved["notes"]:
            if not (isinstance(note, dict) and isinstance(note.get("room"), str) and isinstance(note.get("key"), str)):
                continue
            stars = note.get("stars")
            lines = [f"Cômodo {note['room']}, versão {note['key']}.",
                     f"Apelido: {note['nickname']}." if note.get("nickname") else "",
                     f"Estrelas: {stars} de 5." if isinstance(stars, int) else "",
                     f"Motivo: {note['reason']}" if note.get("reason") else ""]
            found.append(Record(f"note:{note['room']}:{note['key']}", "plant-note", str(note.get("by") or "owner"),
                                _title(note.get("nickname") or note["key"]), "\n".join(filter(None, lines)),
                                _ms(note.get("at")), project, locality="cloud"))     # so sai com o projeto autorizado
        return found


class RunCatalog:
    """`<galeria>/catalog/engine.jsonl` (`p2s.artifact.v1`): um registro por execucao, sem caminho de arquivo."""
    name = "run-catalog"

    def __init__(self, gallery_root: Path, data_dir: Path, projects: Projects):
        self._path = Path(gallery_root) / "catalog" / "engine.jsonl"
        self._data, self._projects = Path(data_dir), projects

    def records(self, scope: Scope) -> list[Record]:
        project = self._projects.of_folders([_engine(self._data)], scope.project_id)
        if project is None or project != scope.project_id:
            return []
        if not self._path.is_file() or self._path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("catalogo indisponivel")
        runs: dict[tuple[str, str], dict] = {}
        for line in self._path.read_bytes().split(b"\n"):
            try:
                value = json.loads(line.decode("utf-8"))
                if value.get("schema") == "p2s.artifact.v1":
                    runs.setdefault((str(value["kind"]), str(value["run_id"])), value)
            except (ValueError, KeyError, AttributeError):
                continue                         # linha cortada por escrita interrompida
        found = []
        for (kind, run_id), run in runs.items():
            room = f"{run.get('project')}/{run.get('environment')}"
            text = (f"Execução {kind} {run_id}, {room}. Status {run.get('status')}, veredito {run.get('verdict')}, "
                    f"motor {str(run.get('engineSha') or '?')[:7]}{' com alterações locais' if run.get('engineDirty') else ''}, "
                    f"terminada em {run.get('at')}."
                    + (" Render parcial." if run.get("partial") else "")
                    + (" Com materiais trocados no pedido." if run.get("materialOverrides") else ""))
            found.append(Record(f"run:{kind}:{run_id}", "run-catalog", "motor", f"{kind} {room}", text,
                                _ms(run.get("at")), project, locality="cloud"))
        return found


DEFAULT_PRODUCTS = Path(__file__).with_name("knowledge_products.json")


class GitSpecs:
    """SPECs de um ref local (nunca faz fetch), uma secao `## ` por registro. O mapa produto -> pasta e versionado."""
    name = "specs"

    def __init__(self, repo: Path, projects: Projects, *, ref: str = "origin/develop",
                 products: Path = DEFAULT_PRODUCTS):
        if not _REF.fullmatch(ref):
            raise ValueError("ref invalido")
        self._repo, self._ref, self._projects, self._products = Path(repo), ref, projects, Path(products)

    def _git(self, *args: str, stdin: bytes | None = None) -> bytes:
        env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"}
        return subprocess.run(["git", "-C", str(self._repo), *args], input=stdin, capture_output=True, check=True,
                              timeout=10, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout

    def records(self, scope: Scope) -> list[Record]:
        mapped = _json(self._products)["products"]
        # O projeto decide quais produtos sao lidos, antes de qualquer texto.
        wanted = [name for name, folders in mapped.items() if scope.project_id is not None
                  and self._projects.of_folders(folders, scope.project_id) == scope.project_id]
        if not wanted:
            return []
        blobs: dict[str, str] = {}
        for entry in self._git("ls-tree", "-r", "-z", self._ref, "--", *wanted).split(b"\0"):
            meta, _, path = entry.partition(b"\t")
            if path.endswith(b".md") and meta.split()[1] == b"blob":
                blobs[path.decode("utf-8")] = meta.split()[2].decode("ascii")
        if not blobs:
            return []
        dates = self._dates(wanted)
        out = self._git("cat-file", "--batch", stdin="".join(f"{sha}\n" for sha in blobs.values()).encode("ascii"))
        found, at = [], 0
        for path in blobs:
            end = out.index(b"\n", at)
            size = int(out[at:end].split()[2])
            text = out[end + 1:end + 1 + size].decode("utf-8", "replace")
            at = end + size + 2
            heading = re.search(r"^# (.+)$", text, re.MULTILINE)
            name = heading.group(1).strip() if heading else Path(path).stem
            for number, section in enumerate(s for s in re.split(r"(?m)^(?=## )", text) if s.strip()):
                first = section.split("\n", 1)[0]
                title = f"{name} · {first[3:].strip()}" if first.startswith("## ") else name
                found.append(Record(f"spec:{path}#{number}", "spec", "engineering-specs", _title(title), section.strip(),
                                    dates.get(path, 0), scope.project_id, locality="cloud"))
        return found

    def _dates(self, products: list[str]) -> dict[str, int]:
        """A data do ultimo commit de cada arquivo."""
        out = self._git("-c", "core.quotePath=false", "log", "--format=%x01%ct", "--name-only", self._ref, "--",
                        *products).decode("utf-8", "replace")
        dates: dict[str, int] = {}
        when = 0
        for line in out.splitlines():
            if line.startswith("\x01"):
                when = int(line[1:]) * 1000
            elif line:
                dates.setdefault(line, when)
        return dates
