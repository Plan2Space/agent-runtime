"""board_cli.py — `python -m agent_runtime.board_cli --project-id PVT_... --repos o/a,o/b [--apply] [--audit caminho.jsonl]`

Sem `--apply` so imprime o plano. Token so de env (BACKLOG_PROJECT_TOKEN / GH_TOKEN / GITHUB_TOKEN). Sem token: estado PARTIAL, exit 2.
Exit 0 = ok; 1 = anomalia que exige atencao (DONE_NOT_CLOSED, DUPLICATE_CARD, DONE_WITHOUT_EVIDENCE); 2 = sem token; 3 = adiado (cota/falha).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from agent_runtime import board_facts
from agent_runtime import board_reconciler as br

FATAL = {"DONE_NOT_CLOSED", "DUPLICATE_CARD", "DONE_WITHOUT_EVIDENCE"}


def main(argv: list[str] | None = None, env: dict[str, str] | None = None, transport=None) -> int:
    ap = argparse.ArgumentParser(prog="board_cli")
    ap.add_argument("--project-id", required=True)
    ap.add_argument("--repos", required=True, help="owner/name separados por virgula")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--audit", default="runs/board-reconciler-audit.jsonl")
    a = ap.parse_args(argv)
    token = br.load_token(env)
    if transport is None:
        if not token:
            print("automacao do Project: PARTIAL (sem token); nada foi lido nem escrito")
            return 2
        transport = br.http_transport(token)
    audit = br.Audit(Path(a.audit), lambda: dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    client = br.ProjectClient(transport, a.project_id, audit)
    try:
        facts = board_facts.collect(client, [r.strip() for r in a.repos.split(",") if r.strip()])
        out = br.reconcile(facts, client, audit, do_apply=a.apply)
    except br.TransientError as exc:
        audit.write("deferred", error=str(exc))
        print(f"automacao do Project: DEFERRED ({br.redact(str(exc))})")
        return 3
    print(f"automacao do Project: {out['state']} (cota restante {client.remaining})")
    for m in out["moves"]:
        print(f"{m.key[0]}#{m.key[1]}: {m.frm} -> {m.to}  [{m.reason}]")
    for an in out["anomalies"]:
        print(f"{an.key[0]}#{an.key[1]} {an.code}: {an.detail}")
    print(f"board_cli: {len(out['moves'])} movimento(s), {len(out['anomalies'])} anomalia(s), "
          f"{len(out['applied'])} aplicado(s), {len(out['skipped'])} pulado(s)")
    if out["deferred"]:
        print(f"adiado; tentar de novo apos {out['retry_after']}")
        return 3
    return 1 if any(x.code in FATAL for x in out["anomalies"]) else 0


if __name__ == "__main__":
    sys.exit(main())
