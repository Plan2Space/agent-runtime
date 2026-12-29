"""B2: congela o corpus do benchmark FORA do Git e confere o hash.

    python -m benchmarks.recall.corpus freeze --data <dados do app> --gallery <galeria> --out <pasta> --plants <json>
    python -m benchmarks.recall.corpus verify --out <pasta>

Leva só o texto de pergunta e de resposta (sem ferramenta, pensamento, anexo ou rascunho). Mensagem com cara de
segredo (detector da porta) é trocada por um aviso. Conversa sem pasta é ligada à pasta do projeto NA CÓPIA; sem isso
ela só veria a si mesma. Os originais só são lidos.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

REMOVED = "[REMOVIDO: segredo]"


def clean_conversation(value: dict, secret: Callable[[str], bool], folder: str, counts: dict) -> dict:
    def safe(text: object) -> str | None:
        if not isinstance(text, str):
            return None
        if secret(text):
            counts["redacted"] = counts.get("redacted", 0) + 1
            return REMOVED
        return text

    messages = []
    for message in value.get("messages") or []:
        kept = {k: message[k] for k in ("role", "turnId", "state") if k in message}
        if isinstance(message.get("routing"), dict):
            kept["routing"] = {k: message["routing"].get(k) for k in ("provider", "model", "locality")}
        if isinstance(message.get("envelope"), dict):
            kept["envelope"] = {"at": message["envelope"].get("at")}
        if "text" in message:
            kept["text"] = safe(message["text"])
        if "parts" in message:
            kept["parts"] = [{"type": "text", "text": safe(p.get("text"))} for p in message["parts"] or []
                             if isinstance(p, dict) and p.get("type") == "text"]
        messages.append(kept)
    out = {k: value[k] for k in ("version", "id", "createdAt", "updatedAt", "contextShare") if k in value}
    if value.get("title"):
        out["title"] = safe(value["title"])
    if not value.get("workspace"):
        counts["linked"] = counts.get("linked", 0) + 1
    out["workspace"] = value.get("workspace") or folder
    out["messages"] = messages
    return out


def manifest(out: Path) -> dict:
    files = {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    return {"files": files, "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def verify(out: Path) -> str:
    saved = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    now = manifest(out)
    if now["sha256"] != saved["sha256"]:
        changed = sorted(k for k in {*now["files"], *saved["files"]} if now["files"].get(k) != saved["files"].get(k))
        raise ValueError(f"corpus mudou: {changed[:5]}")
    return now["sha256"]


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def freeze(data: Path, gallery: Path, out: Path, plants: list[dict], secret: Callable[[str], bool],
           folder: str) -> dict:
    if out.exists() and any(out.iterdir()):
        raise ValueError("a pasta do corpus já tem conteúdo: corpus congelado não é reescrito")
    if (out / ".git").exists() or any((p / ".git").exists() for p in out.resolve().parents):
        raise ValueError("o corpus não pode ficar dentro de um repositório Git")
    counts: dict[str, int] = {}
    for path in sorted((data / "conversations").glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        _write(out / "data" / "conversations" / path.name, clean_conversation(value, secret, folder, counts))
        counts["conversations"] = counts.get("conversations", 0) + 1
    for plant in plants:                                   # sintéticas: entram como estão, com o segredo falso
        _write(out / "data" / "conversations" / f"{plant['id']}.json", {**plant, "workspace": folder})
    preferences = json.loads((data / "preferences.json").read_text(encoding="utf-8-sig"))
    _write(out / "data" / "preferences.json",
           {k: preferences[k] for k in ("modelPolicy", "projectProfiles") if k in preferences})
    for name in ("plant-notes.json", "bridge.json"):
        if (data / name).is_file():
            _write(out / "data" / name, json.loads((data / name).read_text(encoding="utf-8-sig")))
    catalog = gallery / "catalog" / "engine.jsonl"
    if catalog.is_file():
        target = out / "gallery" / "catalog" / "engine.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(catalog.read_bytes())
    saved = {**manifest(out), "counts": counts}
    _write(out / "manifest.json", saved)
    return saved


def main() -> None:
    from .arms import load_port
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=("freeze", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--gallery", type=Path)
    parser.add_argument("--plants", type=Path)
    parser.add_argument("--folder", help="pasta do projeto, ligada na cópia às conversas sem pasta")
    parser.add_argument("--port-src", type=Path, help="src/ com a porta da frente A (o detector de segredo)")
    args = parser.parse_args()
    if args.op == "verify":
        print(verify(args.out))
        return
    if not args.folder:
        parser.error("freeze precisa de --folder")
    recall_module, _ = load_port(args.port_src)
    plants = json.loads(args.plants.read_text(encoding="utf-8")) if args.plants else []
    saved = freeze(args.data, args.gallery, args.out, plants, recall_module.looks_secret, args.folder)
    print(saved["sha256"], saved["counts"])


if __name__ == "__main__":
    main()
