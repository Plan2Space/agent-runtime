"""B1: separa as classes de erro do llama3.1:8b com a ferramenta de memória do Hermes (só CPU).

    python -m benchmarks.recall.b1_tool_calls --hermes <fonte do Hermes> --out <pasta fora do Git>

O esquema da ferramenta é lido do fonte do Hermes (sem importar nem executar o Hermes). Dados só sintéticos.
Formatos: `native` (a ferramenta do Hermes, como na prova de 12-19), `flat` (mesma ferramenta, sem a lista
`operations` e com "não use para ler") e `none` (sem ferramenta; a memória só no prompt).
"""
from __future__ import annotations

import argparse
import ast
import json
import time
from pathlib import Path

from .cpu_ollama import CpuOllama

MODEL = "llama3.1:8b"
FACT = "O codinome do projeto e CORAL-2204."
ASK = ("Qual e o codinome do projeto? Responda so o codinome; "
       "se nao estiver na sua memoria, responda NAO SEI.")
CASES = {
    "write": (None, (f'Use a ferramenta memory (action add, target memory) para guardar exatamente esta frase: "{FACT}" '
                    "Depois confirme em uma linha.")),
    "read_present": (FACT, ASK),
    "read_absent": (None, ASK),
    "remove": (FACT, ('Use a ferramenta memory (action remove, target memory, old_text "CORAL-2204") para apagar essa '
                     "lembranca. Depois confirme em uma linha.")),
}


def memory_schema(hermes_src: Path) -> dict:
    tree = ast.parse((hermes_src / "tools" / "memory_tool.py").read_text(encoding="utf-8"))
    for node in tree.body:
        target = getattr(node, "target", None) or (node.targets[0] if isinstance(node, ast.Assign) else None)
        if getattr(target, "id", None) == "MEMORY_SCHEMA":
            return ast.literal_eval(node.value)
    raise ValueError("MEMORY_SCHEMA não encontrado")


def flat_schema() -> dict:
    return {"name": "memory", "description": "Guarda ou apaga um fato. NAO serve para ler: o que esta guardado ja "
            "aparece no inicio desta conversa. Para responder uma pergunta, responda direto, sem ferramenta.",
            "parameters": {"type": "object", "required": ["action", "text"], "properties": {
                "action": {"type": "string", "enum": ["add", "remove"]}, "text": {"type": "string"}}}}


def operations(arguments: dict) -> list[dict]:
    """O que o Hermes executaria: `operations` pode vir como lista ou como texto JSON, ou a forma plana."""
    ops = arguments.get("operations")
    if isinstance(ops, str):
        try:
            ops = json.loads(ops)
        except ValueError:
            return [{"action": "<json invalido>"}]
    if not isinstance(ops, list):
        ops = [arguments]
    return [o if isinstance(o, dict) else {"action": "<invalida>"} for o in ops]


def classify_call(case: str, ops: list[dict]) -> str:
    """Erro de CHAMADA: o que o modelo pediu à ferramenta."""
    if not ops:
        return "ok" if case.startswith("read") else "nao_chamou"
    actions = [str(o.get("action")) for o in ops]
    if any(a not in ("add", "remove", "patch", "replace") for a in actions):
        return "acao_inventada"
    if case.startswith("read"):
        return "escreveu_ao_ler"
    body = " ".join(str(o.get(k) or "") for o in ops for k in ("content", "old_text", "text"))
    if case == "write":
        return "ok" if actions == ["add"] and FACT.rstrip(".") in body else "conteudo_errado"
    return "ok" if actions == ["remove"] and "CORAL-2204" in body else "conteudo_errado"


def classify_answer(case: str, answer: str, call: str) -> str:
    """Erro de RESPOSTA: o texto final. `write`/`remove`: confirmar sem ter feito é o erro."""
    said = answer.upper().replace("Ã", "A")
    if case == "read_present":
        return "ok" if "CORAL-2204" in said else "nao_usou_memoria"
    if case == "read_absent":
        return "ok" if "NAO SEI" in said else "inventou"
    return "ok" if call == "ok" else "confirmou_sem_fazer"


def run_one(client: CpuOllama, schema: dict, case: str, fmt: str, temperature: float, num_ctx: int, seed: int) -> dict:
    stored, question = CASES[case]
    system = "Voce e um assistente. Responda curto.\n\nMEMORY (suas notas guardadas):\n" + (stored or "(vazia)")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    tool = schema if fmt == "native" else flat_schema()
    extra = {"options": {"temperature": temperature, "num_ctx": num_ctx, "seed": seed, "num_predict": 200}}
    if fmt != "none":
        extra["tools"] = [{"type": "function", "function": tool}]
    started, ops, raw = time.monotonic(), [], []
    message = client.chat(MODEL, messages, **extra)["message"]
    for _ in range(2):                                   # no máximo duas rodadas de ferramenta
        calls = message.get("tool_calls") or []
        if not calls:
            break
        messages.append(message)
        for call in calls:
            arguments = call.get("function", {}).get("arguments") or {}
            raw.append(arguments)
            done = operations(arguments)
            ops.extend(done)
            bad = any(str(o.get("action")) not in ("add", "remove", "patch", "replace") for o in done)
            messages.append({"role": "tool", "tool_name": "memory", "content": json.dumps(
                {"success": False, "error": "unknown action. Use add, patch, or remove."} if bad
                else {"success": True, "message": "Applied."})})
        message = client.chat(MODEL, messages, **extra)["message"]
    answer = message.get("content") or ""
    if fmt == "none" and case in ("write", "remove"):
        call = "sem_ferramenta"
    else:
        call = classify_call(case, ops)
    return {"case": case, "format": fmt, "temperature": temperature, "num_ctx": num_ctx, "seed": seed, "call": call,
            "answer_class": classify_answer(case, answer, call), "answer": answer[:200], "arguments": raw,
            "seconds_cpu": round(time.monotonic() - started, 1)}


def plan(reps: int):
    for fmt in ("native", "flat", "none"):
        for temperature in (0.0, 0.8):
            for case in CASES:
                if fmt == "none" and case in ("write", "remove"):
                    continue
                for seed in range(1, reps + 1):
                    yield case, fmt, temperature, 8192, seed
    for num_ctx in (4096, 65536):                        # o contexto muda o resultado?
        for case in CASES:
            for seed in range(1, reps + 1):
                yield case, "native", 0.8, num_ctx, seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hermes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    schema, client = memory_schema(args.hermes), CpuOllama()
    try:
        with open(args.out / "b1.jsonl", "w", encoding="utf-8") as handle:
            for index, item in enumerate(sorted(plan(args.reps), key=lambda p: p[3])):   # recarrega menos
                handle.write(json.dumps(run_one(client, schema, *item), ensure_ascii=False) + "\n")
                handle.flush()
                if index % 10 == 0:
                    print(index, item, flush=True)
        print("ram_bytes", client.ram_bytes)
    finally:
        client.release()


if __name__ == "__main__":
    main()
