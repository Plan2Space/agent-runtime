"""knowledge_cli.py — `recall` e `open` por linha de comando.

    python -m agent_runtime.knowledge_cli recall --config host.json < pedido.json

`host.json` e do APP (dados, autorizacoes, interruptor). O pedido no stdin traz so os campos do contrato. A resposta
e um JSON no stdout. Saida 2 = pedido ou configuracao invalidos (a resposta diz `unavailable`, nada foi lido).
Contrato: docs/contracts/knowledge-recall.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .knowledge_recall import Recall, Result
from .knowledge_sources import (
    DEFAULT_PRODUCTS,
    Conversations,
    GitSpecs,
    PlantNotes,
    Projects,
    RunCatalog,
)

_HOST = {"dataDir", "events", "enabled", "disabledConversations", "cloudProjects", "links", "specs", "galleryRoot"}
_COMMON = {"conversationId": "conversation_id", "projectId": "project_id", "query": "query",
           "budgetChars": "budget_chars", "targetLocality": "target_locality",
           "allowLocalToCloud": "allow_local_to_cloud", "localModel": "local_model", "device": "device"}
_FIELDS = {"recall": _COMMON, "open": {**_COMMON, "recordId": "record_id", "offset": "offset"}}
_REQUIRED = {"recall": {"conversationId", "projectId", "query", "budgetChars", "targetLocality"},
             "open": {"conversationId", "projectId", "recordId", "budgetChars", "targetLocality"}}


def build(host: dict) -> Recall:
    unknown = set(host) - _HOST
    if unknown:
        raise ValueError(f"configuracao desconhecida: {sorted(unknown)}")
    if not (isinstance(host.get("cloudProjects", []), list) and isinstance(host.get("disabledConversations", []), list)):
        raise ValueError("listas invalidas")  # noqa: TRY004 - um erro so para a CLI
    data = Path(host["dataDir"])
    projects = Projects(data, host.get("links"))
    conversations = Conversations(data, projects)
    sources = [conversations, PlantNotes(data, projects)]
    if host.get("specs"):
        specs = host["specs"]
        sources.append(GitSpecs(specs["repo"], projects, ref=specs.get("ref", "origin/develop"),
                                products=specs.get("products", DEFAULT_PRODUCTS)))
    if host.get("galleryRoot"):
        sources.append(RunCatalog(host["galleryRoot"], data, projects))
    return Recall(sources, Path(host["events"]), enabled=host.get("enabled", True) is True,
                  disabled_conversations=host.get("disabledConversations", []),
                  cloud_projects=host.get("cloudProjects", []), local_only_profile=projects.local_only_profile,
                  local_only_conversation=conversations.marked_local_only)


def call(recall: Recall, op: str, request: dict) -> Result:
    fields = _FIELDS[op]
    if not isinstance(request, dict) or set(request) - set(fields) or _REQUIRED[op] - set(request):
        raise ValueError("pedido fora do contrato")
    if not isinstance(request["conversationId"], str) or not isinstance(request["projectId"], (str, type(None))) \
            or not isinstance(request.get("allowLocalToCloud", False), bool):
        raise ValueError("pedido fora do contrato")  # noqa: TRY004
    return getattr(recall, op)(**{fields[name]: value for name, value in request.items()})


def as_json(result: Result) -> dict:
    return {"outcome": result.outcome, "omitted": result.omitted, "failedSources": list(result.failed_sources),
            "items": [{"recordId": i.record_id, "source": i.source, "author": i.author, "title": i.title, "at": i.at,
                       "text": i.text, "sha256": i.sha256, "offset": i.offset, "totalChars": i.total_chars,
                       "local": i.local} for i in result.items]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent_runtime.knowledge_cli")
    parser.add_argument("op", choices=sorted(_FIELDS))
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    code = 0
    try:
        host = json.loads(args.config.read_text(encoding="utf-8-sig"))
        request = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
        answer = as_json(call(build(host), args.op, request))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        answer, code = as_json(Result("unavailable")), 2
        print(f"knowledge_cli: {type(error).__name__}: {error}", file=sys.stderr)
    sys.stdout.buffer.write((json.dumps(answer, ensure_ascii=False) + "\n").encode("utf-8", "replace"))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
