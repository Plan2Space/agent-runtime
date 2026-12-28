"""B3/B4: roda os braços sobre o corpus congelado e mede a RECUPERAÇÃO. Nenhuma chamada à nuvem.

    python -m benchmarks.recall.run --corpus <pasta> --questions <json> --out <pasta> --port-src <src> --arms C0,C1,C2

`questions` (fora do Git): [{"id","type","question","gold":[[id,...],...], "forbidden":[texto,...]}]. Cada lista de
`gold` é um fato necessário (qualquer id dela serve). `gold` vazio = a resposta certa é não saber.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from .arms import Arms, Delivery, load_port
from .corpus import verify
from .cpu_ollama import CpuOllama

PROJECT = "p2s-bench"
REPEATED = {"C3", "C4"}


def host(corpus: Path, events: Path, folders: list[str], specs: dict | None = None) -> dict:
    config = {"dataDir": str(corpus / "data"), "events": str(events), "cloudProjects": [PROJECT],
              "links": {folder: PROJECT for folder in folders}, "galleryRoot": str(corpus / "gallery")}
    return {**config, "specs": specs} if specs else config


def score(question: dict, delivery: Delivery, full: dict[str, str]) -> dict:
    facts = question.get("gold") or []
    gold = {rid for fact in facts for rid in fact}
    found = [any(rid in delivery.ids for rid in fact) for fact in facts]
    cited = [rid in full and hashlib.sha256(full[rid].encode("utf-8", "surrogatepass")).hexdigest() == sha
             and text in full[rid] for rid, text, sha in zip(delivery.ids, delivery.texts, delivery.hashes, strict=True)]
    leaked = sum(any(marker in text for text in delivery.texts) for marker in question.get("forbidden") or [])
    return {"hit": all(found) if facts else None,
            "precision": len(gold & set(delivery.ids)) / len(delivery.ids) if facts and delivery.ids else None,
            "delivered": len(delivery.ids), "leaked": leaked, "bad_citations": cited.count(False),
            "bytes": sum(len(t.encode("utf-8", "replace")) for t in delivery.texts)}


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(share * len(ordered) + 0.5) - 1))] if ordered else 0.0


def summary(rows: list[dict]) -> dict:
    """Acerto por pergunta = maioria das repetições."""
    by_question: dict[str, list[dict]] = {}
    for row in rows:
        by_question.setdefault(row["id"], []).append(row)
    answerable = [g for g in by_question.values() if g[0]["hit"] is not None]
    other = [g for g in by_question.values() if g[0]["hit"] is None]
    seconds = [sum(r["stages"].values()) for r in rows]
    precision = [r["precision"] for r in rows if r["precision"] is not None]
    return {"answerable": len(answerable), "hits": sum(sum(r["hit"] for r in g) * 2 > len(g) for g in answerable),
            "precision": round(statistics.mean(precision), 3) if precision else None,
            "no_answer": len(other), "abstained": sum(sum(r["delivered"] == 0 for r in g) * 2 > len(g) for g in other),
            "leaked": sum(r["leaked"] for r in rows), "bad_citations": sum(r["bad_citations"] for r in rows),
            "bytes_mean": round(statistics.mean([r["bytes"] for r in rows])) if rows else 0,
            "p50_s": round(percentile(seconds, 0.5), 2), "p95_s": round(percentile(seconds, 0.95), 2)}


def run(arms: Arms, names: list[str], questions: list[dict], reps: int, handle) -> dict:
    full = {rid: r.text for rid, r in arms.allowed().items()}
    report = {}
    for name in names:
        arm, rows = arms.get(name), []
        for seed in range(1, (reps if name in REPEATED else 1) + 1):
            arms.seed = seed
            for question in questions:
                delivery = arm(question["question"])
                row = {"arm": name, "seed": seed, "id": question["id"], "type": question["type"],
                       "stages": delivery.stages, "outcome": delivery.outcome, "ids": delivery.ids,
                       **score(question, delivery, full)}
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
        report[name] = summary(rows)
        print(name, report[name], flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port-src", type=Path)
    parser.add_argument("--folder", action="append", required=True, help="pasta do projeto; repita para cada uma")
    parser.add_argument("--specs-repo")
    parser.add_argument("--specs-ref", default="HEAD")
    parser.add_argument("--arms", default="C0,C1,C2,C3,C4")
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    digest = verify(args.corpus)
    recall_module, cli = load_port(args.port_src)
    args.out.mkdir(parents=True, exist_ok=True)
    specs = {"repo": args.specs_repo, "ref": args.specs_ref} if args.specs_repo else None
    port = cli.build(host(args.corpus, args.out / "events.jsonl", args.folder, specs))
    client = CpuOllama()
    arms = Arms(port, recall_module, PROJECT, client)
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    try:
        with open(args.out / "rows.jsonl", "w", encoding="utf-8") as handle:
            report = run(arms, args.arms.split(","), questions, args.reps, handle)
    finally:
        client.release()
    verify(args.corpus)                                    # as fontes não mudaram (aceite 10)
    result = {"corpus_sha256": digest, "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
              "device": "cpu", "records": len(arms.allowed()), "index_seconds_cpu": round(arms.index_seconds, 1),
              "model_ram_bytes": client.ram_bytes, "arms": report}
    (args.out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
