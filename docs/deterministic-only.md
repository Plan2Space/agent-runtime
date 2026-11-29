# `DETERMINISTIC_ONLY` e autorização externa por pedido

Origem: proposta P2S-STUDIO-CHAT-FIRST-001 §5.1 (decisões do mantenedor de 2026-11-28). Estende
P2S-LOCAL-FIRST-EXECUTION-001; complementa [local-first-routing.md](local-first-routing.md). Decisão registrada na
[ADR 0002](adr/0002-deterministic-only-strategy.md). Nada aqui cria um segundo roteador: é um valor novo de
`Policy.strategy` e uma função de política, ambos em `routing.py`.

## O que mudou

- **`DETERMINISTIC_ONLY`** (`STRATEGIES`): só executores `kind="deterministic"` com receita para o tipo de tarefa e
  disponíveis entram como candidatos. Locais viram `STRATEGY_EXCLUDES_LOCAL`, nuvem vira `STRATEGY_EXCLUDES_CLOUD`,
  receita ausente vira `NO_RECIPE_FOR_TASK_TYPE`, receita indisponível vira `UNAVAILABLE`. `cloud_authorized`,
  `cloud_token_budget` e `auto_escalation` são ignorados.
- **Recusa tipada, sem fallback:** sem candidato, `RoutingDecision.to_dict()` ganha `refusal =
  {code: DETERMINISTIC_CAPABILITY_UNAVAILABLE, task_type, fallback: "NONE"}` (campo aditivo, só nesta estratégia) e
  `execute_with_recovery` grava `ROUTING_REFUSED` com esse `refusal` e devolve `REFUSED`. Nenhuma tentativa ocorre.
- **Zero inferência no registro (só em `DETERMINISTIC_ONLY`):** para candidato determinístico a execução grava
  `TOKENS_CONSUMED` com `measured=0` e `inference_calls=0`. Se o executor reportar qualquer contagem de tokens (inclusive
  negativa), é violação: `inference_calls=1` e a tentativa vira `FAILED` com `INFRA:INFERENCE_IN_DETERMINISTIC_ONLY`.
  Nas outras estratégias o registro não muda.
- **Contagem de tokens inválida (qualquer executor):** negativa, não inteira ou booleana vira tentativa `FAILED` com
  `INFRA:INVALID_TOKEN_COUNT`; isso impede que um executor reabasteça o orçamento cloud ou esconda uso. `Policy` valida todos os
  campos (`min_success_rate`, `max_recent_failures`, `manual_executor`, `preferred`), então uma configuração ruim não nega serviço.
- **`resolve_policy` é legado:** continua herdando autorização do global e do projeto e serve só às telas de configuração.
- **Defesa em profundidade:** uma `RoutingDecision` montada à mão com candidato não determinístico é recusada
  (`ROUTING_REFUSED`, `INCONSISTENT_DECISION`) antes de qualquer tentativa.
- **Rastreabilidade:** `ROUTING_DECIDED` guarda política e candidatos com o motivo; `EXECUTION_COMPLETED` ganhou o
  campo aditivo `reason`; o executor efetivo continua em `executed_by` e `executed_by_kind`.
- **`resolve_request_policy(global, project_overrides, request_authorization)`:** `cloud_authorized`,
  `cloud_token_budget` e `auto_escalation` (`PER_REQUEST_FIELDS`) são zerados no global; **override de projeto que os traga
  é rejeitado** (`RoutingError`, não descartado em silêncio); só entram pelo terceiro argumento. A concessão é validada
  com rigor: dict, booleanos reais, orçamento inteiro em `[0, MAX_CLOUD_TOKEN_BUDGET]` (10^9). `"false"`, `1`, `None`,
  `True` como orçamento e iteráveis de pares são recusados. `Policy` também recusa flags não booleanas e orçamento fora da faixa.
  Um pedido seguinte sem concessão não herda autorização. `resolve_policy` segue como
  estava, para as telas de configuração (LF-07); caminhos de pedido (Chat, `design_request`) usam a função nova.

## Compatibilidade

As cinco estratégias anteriores, a ordem dos candidatos, os códigos de rejeição e os tipos de fato do EventStore não mudam.
Acréscimos aditivos: um valor de estratégia, o campo opcional `refusal` (só em `DETERMINISTIC_ONLY`), o campo `reason` em
`EXECUTION_COMPLETED` (em todas as estratégias) e o fato `TOKENS_CONSUMED` com `inference_calls` para candidato determinístico
(só em `DETERMINISTIC_ONLY`). Endurecimento: `Policy` agora recusa flags não booleanas e `cloud_token_budget` acima de 10^9;
quem passava `1` em vez de `True` precisa corrigir.

## AS-IS

```mermaid
flowchart LR
  T["Task"] --> R["route: 5 estratégias"]
  R -->|"determinístico primeiro, em todas"| D["recipe"]
  R --> L["local com prova"]
  R --> C["cloud: estratégia, autorização, orçamento e auto_escalation"]
  P["resolve_policy: global e projeto podem guardar cloud_authorized"] --> R
```

## TO-BE

```mermaid
flowchart LR
  T["Task"] --> R["route: 6 estratégias"]
  RP["resolve_request_policy: autorização só do pedido"] --> R
  R -->|"DETERMINISTIC_ONLY"| D["só recipe"]
  R -->|"LOCAL_ONLY e LOCAL_FIRST"| DL["recipe, depois local com prova"]
  R -->|"HYBRID e CLOUD_FIRST"| DC["recipe, local e cloud autorizada"]
  D -->|"sem recipe"| X["ROUTING_REFUSED com refusal tipado"]
```

## Sequência

```mermaid
sequenceDiagram
  participant Q as Chamador
  participant R as route
  participant E as execute_with_recovery
  participant S as EventStore
  participant X as run_attempt determinístico
  Q->>R: task, executores, Policy DETERMINISTIC_ONLY
  R-->>Q: decisão só com candidatos determinísticos, ou refusal
  Q->>E: decisão
  E->>S: ROUTING_DECIDED
  alt sem candidato
    E->>S: ROUTING_REFUSED com refusal
    E-->>Q: REFUSED, nenhuma tentativa
  else com candidato
    E->>S: EXECUTION_ATTEMPT_STARTED
    E->>X: tentativa
    X-->>E: resultado
    E->>S: TOKENS_CONSUMED measured 0, inference_calls 0
    E->>S: EXECUTION_COMPLETED com executed_by e reason
  end
```

## Testes e evidência

`tests/test_deterministic_only.py`: positivos, negativos, regressão de compatibilidade, integração com o EventStore real
em SQLite e autorização por pedido. Um espião de provedor prova zero chamadas de inferência nas execuções
determinísticas. Os resultados estão na descrição do PR.

## Rollback

Reverter o commit remove o valor `DETERMINISTIC_ONLY`, `resolve_request_policy` e os campos aditivos. Nada persiste fora
do código e dos fatos já gravados; fatos antigos continuam válidos e leitores ignoram campos desconhecidos.

## Limitações conhecidas

- O mapa tarefa→receita do motor ainda é montado pelo chamador (LF-14).
- `inference_calls` é declarado pelo executor; o runtime não instrumenta rede. A prova de "zero provedor" vale para o
  código sob teste e depende de o chamador não usar um cliente de inferência por fora do `run_attempt`.
- `HYBRID`, `CLOUD_FIRST` e `MANUAL` continuam existindo; não oferecê-las no Chat é decisão do produto, não do roteador.
- O degrau "agentes locais" não existe neste roteador.
