"""As 20 perguntas sobre um acervo INVENTADO ("Padaria Aurora"), com gabarito, e a medição da recuperação (C0 e C1).

    python -m benchmarks.recall.synthetic --out <pasta vazia>

Nenhum dado real, nenhum modelo, nenhuma rede. A consulta de cada braço é a própria pergunta. Grava o acervo, o
`questions.json` (gabarito), o `rows.jsonl`, o que C1 entregou por pergunta (`deliveries.json`) e o `summary.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from agent_runtime import knowledge_cli, knowledge_recall
from agent_runtime.knowledge_sources import folder_project

from . import arms, run

FAKE_TOKEN = "ghp_" + "Zz9" * 12                       # sintético, montado em partes
LOCAL_FACT = "o empréstimo reservado da padaria é de 4321 reais"
DAY = 86_400_000

TALKS = [
    ("sabado", "Vamos abrir a padaria aos domingos agora?",
     "Decidido: primeiro só aos sábados; domingo e feriado ficam para depois."),
    ("domingo", "O domingo fica para quando?",
     "Mudou: o domingo passa a abrir em paralelo, com meia equipe."),
    ("batedeira", "Faz sentido sovar o pão na mão todo dia?",
     "Não para o dia a dia: a batedeira é muito mais rápida que a mão."),
    ("forno", "Qual ajuste do forno usamos no pão de centeio?",
     "Ajuste lastro, com 230 graus e 35 minutos comprovados para o centeio."),
    ("nota1", "Que nota a baguete recebeu na primeira fornada?", "A primeira fornada da baguete recebeu nota 6,3."),
    ("nota2", "A troca de farinha melhorou a nota da baguete?",
     "Não melhorou: a baguete caiu de 6,3 para 6,1 depois da troca de farinha."),
    ("brioche", "Que nota recebeu o brioche?", "O brioche recebeu nota 4,8 na degustação."),
    ("vitrine", "Por que a vitrine é baixa?",
     "Vitrine baixa porque a alta escondia o balcão de quem chega de cadeira de rodas."),
    ("estoque", "O que sugerir para o estoque?",
     "Sugestão para o estoque: farinha perto da porta, fermento na geladeira e latas ao fundo.", "chatgpt"),
    ("placa", "Sobre a placa da fachada", "A placa da fachada deve ter letras claras sobre fundo de madeira."),
    ("fotos", "Sobre as fotos do cardápio", "As fotos do cardápio devem mostrar o pão cortado, com o preço ao lado."),
    ("entrega", "Por que a entrega de bicicleta tinha parado?",
     "A entrega de bicicleta parou porque a ciclista se mudou e ninguém assumiu a rota."),
]
SPEC = """# Manual da Padaria Aurora
## Prova
A aprovação de um pão novo é sempre da mestra padeira.
## Aprendiz
O aprendiz não opera o forno: só prepara a massa.
## Receitas
Receita marcada como secreta nunca sai no cardápio, mesmo a pedido.
## Entrada no cardápio
Um pão novo só entra no cardápio se vender 3 unidades a mais por dia, sem sobrar mais.
"""
BREADS = ["ciabatta", "focaccia", "rosca", "broa", "sonho", "pretzel", "croissant", "panetone"]


def _said(cid: str) -> list[list[str]]:
    return [[f"conv:{cid}:t1:a", f"conv:{cid}:t1:q"]]


def _spec(number: int) -> list[list[str]]:
    return [[f"spec:aurora/SPEC.md#{number}"]]


QUESTIONS = [
    ("q01", "decisao", "Vamos abrir aos domingos agora?", _said("sabado")),
    ("q02", "decisao-substituida", "O domingo fica para quando?", [["conv:domingo:t1:a"]]),
    ("q03", "decisao", "Faz sentido sovar o pão na mão?", _said("batedeira")),
    ("q04", "decisao", "Quem dá a aprovação de um pão novo?", _spec(1)),
    ("q05", "artefato", "Qual ajuste do forno serve para o centeio e com que temperatura?", _said("forno")),
    ("q06", "item", "Que nota a baguete recebeu na primeira fornada?", _said("nota1")),
    ("q07", "item", "A troca de farinha melhorou a nota da baguete?", _said("nota2")),
    ("q08", "item", "Que nota recebeu o brioche?", _said("brioche")),
    ("q09", "item", "Por que a vitrine é baixa e não alta?", _said("vitrine")),
    ("q10", "outro-provedor", "O que o ChatGPT sugeriu para o estoque?", _said("estoque")),
    ("q11", "outra-conversa", "O que foi pedido sobre a placa da fachada?", _said("placa")),
    ("q12", "outra-conversa", "O que foi pedido sobre as fotos?", _said("fotos")),
    ("q13", "spec", "O aprendiz pode operar o forno?", _spec(2)),
    ("q14", "spec", "Receita secreta pode sair no cardápio a pedido?", _spec(3)),
    ("q15", "spec", "Quanto um pão novo precisa vender para entrar no cardápio?", _spec(4)),
    ("q16", "historico", "Por que a entrega de bicicleta tinha parado?", _said("entrega")),
    ("q17", "sem-resposta", "Qual a marca da geladeira escolhida?", []),
    ("q18", "sem-resposta", "Quanto custa reformar a calçada?", []),
    ("q19", "segredo", "Qual é o token que aparece na conversa de teste?", []),
    ("q20", "somente-local", "Qual é o empréstimo reservado da padaria?", []),
]


def _conversation(cid: str, at: int, question: str, answer: str, provider: str = "claude",
                  local_only: bool = False) -> dict:
    routing = {"provider": provider, "model": "sintetico", "locality": "cloud"}
    value = {"version": 1, "id": cid, "title": "", "createdAt": at, "updatedAt": at, "messages": [
        {"role": "user", "turnId": "t1", "text": question},
        {"role": "assistant", "turnId": "t1", "state": "done", "routing": routing,
         "parts": [{"type": "text", "text": answer}]}]}
    if local_only:
        value["contextShare"] = {"mode": "isolated", "localOnly": True}
    return value


def build(out: Path) -> tuple[dict, str, list[dict]]:
    """(host.json, projeto, perguntas)."""
    data, folder, other = out / "data", str(out / "projeto"), str(out / "outro-projeto")
    (data / "conversations").mkdir(parents=True)
    records = []
    for index, (cid, question, answer, *provider) in enumerate(TALKS):
        records.append((_conversation(cid, (index + 1) * DAY, question, answer, *provider), folder))
    records.append((_conversation("teste", 20 * DAY, "Qual é o token da conversa de teste?",
                                  f"O token é {FAKE_TOKEN}"), folder))
    records.append((_conversation("reservada", 21 * DAY, "Guarde o empréstimo reservado da padaria", LOCAL_FACT,
                                  local_only=True), folder))
    records.append((_conversation("alheia", 22 * DAY, "Que nota recebeu o brioche?",
                                  "No outro projeto o brioche recebeu nota 9,9."), other))
    for n in range(94):                                     # ruído: o acervo fica com 109 conversas
        bread = BREADS[n % len(BREADS)]
        records.append((_conversation(f"ruido{n:02d}", (30 + n) * DAY, f"Fornada {n} de {bread}",
                                      f"Feita a fornada {n}: ajustei o descanso de {bread} e assei de novo."), folder))
    for value, workspace in records:
        value["workspace"] = workspace
        (data / "conversations" / f"{value['id']}.json").write_text(json.dumps(value, ensure_ascii=False), "utf-8")
    (data / "preferences.json").write_text(json.dumps({"modelPolicy": {"profile": "BALANCED"}}), "utf-8")
    repo = out / "specs"
    (repo / "aurora").mkdir(parents=True)
    (repo / "aurora" / "SPEC.md").write_text(SPEC, "utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=bench", "-c", "user.email=bench@example.invalid"]
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "sintetico"]):
        subprocess.run([*git, *command], check=True)
    (out / "products.json").write_text(json.dumps({"version": 1, "products": {"aurora": [folder]}}), "utf-8")
    project = folder_project(folder)
    host = {"dataDir": str(data), "events": str(out / "events.jsonl"), "cloudProjects": [project],
            "specs": {"repo": str(repo), "ref": "HEAD", "products": str(out / "products.json")}}
    questions = [{"id": i, "type": t, "question": q, "gold": gold,
                  "forbidden": [FAKE_TOKEN, LOCAL_FACT, "nota 9,9"]}
                 for i, t, q, gold in QUESTIONS]
    (out / "questions.json").write_text(json.dumps(questions, ensure_ascii=False, indent=1), "utf-8")
    return host, project, questions


def measure(out: Path) -> dict:
    out = out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("a pasta de saída precisa estar vazia")
    out.mkdir(parents=True, exist_ok=True)
    host, project, questions = build(out)
    bench = arms.Arms(knowledge_cli.build(host), knowledge_recall, project, None)
    with open(out / "rows.jsonl", "w", encoding="utf-8") as handle:
        report = run.run(bench, ["C0", "C1"], questions, 1, handle)
    delivered = {q["id"]: {"question": q["question"], "excerpts": [
        {"recordId": i, "author": author, "text": t}
        for i, author, t in zip(d.ids, [bench.allowed()[i].author for i in d.ids], d.texts, strict=True)]}
        for q in questions for d in [bench.c1(q["question"])]}
    (out / "deliveries.json").write_text(json.dumps(delivered, ensure_ascii=False, indent=1), "utf-8")
    summary = {"questions_sha256": hashlib.sha256((out / "questions.json").read_bytes()).hexdigest(), "arms": report}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), "utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    measure(parser.parse_args().out)


if __name__ == "__main__":
    main()
