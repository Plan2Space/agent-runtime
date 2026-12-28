# ADR-ABNU-2026-12-28-bateria-20-perguntas — medir a recuperação com perguntas sintéticas

| Campo | Valor |
|---|---|
| PR | Plan2Space/agent-runtime (PR deste arquivo) |
| Fase / microtarefa | 2 / conjunto de 20 perguntas com gabarito e medição (§12.1) |
| Risco | LOW |
| Data | 2026-12-28 |

## O que foi feito

O harness de recuperação (braços atrás do mesmo contrato) entrou na `main`, mais `benchmarks/recall/synthetic.py`: um
acervo inventado, 20 perguntas com gabarito e a medição de C0 (sem memória) e C1 (busca por texto), sem modelo e sem rede.

Resultado em 28/12: C1 achou a fonte nas 16 perguntas respondíveis (C0: 0), sem item proibido nem citação errada,
precisão 0,45, p95 0,28 s com 109 conversas curtas. Nas 4 sem resposta, só em 1 não entregou nada: a abstenção fica
por conta do modelo que responde.

Passe de resposta (um modelo de nuvem lendo só os trechos entregues, fora do app): 16 certas com a fonte e 4 "não sei"
onde não havia resposta. Na q01 ele respondeu pela decisão mais nova, que substitui a do gabarito, e citou as duas.

## Por que foi aprovada

Aprovação antecipada do programa (owner, 28/12/2026). O owner **não** revisou esta PR individualmente.

- Gate: `p2s/local-gate`; SHA e resultado no comentário da PR.
- Revisão independente: registrada no comentário da PR.
- Não executado: braços C2 a C5, repetições, resposta por provedor pelo app.

## Exceções que exigem pergunta prévia

| Exceção | Sim/Não |
|---|---|
| Dado real para nuvem ou repo público | Não (tudo inventado) |
| Apagar ou converter conversas reais | Não |
| Dinheiro, login ou afrouxar trava | Não |
| Carga nova de GPU sem medição | Não |

## O que o Claude deve revisar no futuro

| Ponto | Quando revisar (gatilho) | Como verificar |
|---|---|---|
| O número é otimista: quem escreveu as perguntas escreveu as respostas, e a consulta é a própria pergunta | antes de comparar braços | 20 perguntas novas, escritas por outra pessoa ou sessão |
| Conversas curtas não representam o tempo sobre o acervo real | PERF-01 | medir com textos longos e 10x |

## Como desfazer

`git revert` do merge.
