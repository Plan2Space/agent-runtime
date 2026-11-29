# `design_request`: o pedido estruturado de design

Origem: P2S-STUDIO-CHAT-FIRST-001 R-CF-9 (decisão do mantenedor de 2026-11-28: dono operacional no agent-runtime; o texto
normativo é reconciliado na SPEC do produto). Contrato: [design_request.v1.schema.json](contracts/design_request.v1.schema.json).
Código: `agent_runtime.design_request`. Estende, sem substituir, o Task Router ([deterministic-only.md](deterministic-only.md)).

## O que é e o que não é

É a **única** entrada que o Chat, os comandos (`/gerar`, `/refinar`...) e uma LLM usam para iniciar uma operação de design.
Compõe por referência os schemas do motor (`room_spec`, `furnishing_spec`, `render_spec`, `run_manifest`): não os copia e não
os substitui. Não roteia, não executa e não persiste nada: valida, calcula a chave de idempotência e entrega a política ao
roteador existente (`policy_from_request` → `resolve_request_policy`). Não há segunda política.

## Campos

| Grupo | Campos | Regra |
|---|---|---|
| Identidade | `request_id`, `created_at`, `project_id`, `floor_plan_id`, `room_id`, `conversation_id` | ids estáveis (`[A-Za-z0-9._:-]`, sem barras: nada de caminho), hora RFC 3339 com fuso |
| Operação | `operation` | `GENERATE`, `RENDER`, `VALIDATE`, `COMPARE`, `REFINE`, `OPTIMIZE`, `EXPORT` |
| Intenção | `requirements`, `preferences`, `styles`, `materials`, `furniture` | entidades resolvidas **com versão**; estilos combinados exigem `precedence` única |
| Referências visuais | `references` | `asset_id`, `sha256` (integridade), `purpose` |
| Restrições | `constraints` | geometria arquitetônica autoritativa nunca é substituída (`locked_element_ids`, `preserve_layout`) |
| Política | `policy.strategy`, `policy.authorization` | `DETERMINISTIC_ONLY`, `LOCAL_ONLY` ou `LOCAL_FIRST`; autorização só com `LOCAL_FIRST` e só para este pedido |
| Validação | `validation.scope` | `GEOMETRIC`, `FUNCTIONAL`, `BOTH` |
| Refinamento | `refinement.parent_run_id`, `parent_sha256` | obrigatório em `REFINE` e `COMPARE` |
| Proveniência | `provenance.origin`, `source_artifact` | `USER_CHAT`, `COMMAND`, `API`; artefato de origem com `run_id` e `sha256` |
| Idempotência | `idempotency_key` | opcional; se vier, tem de bater com o conteúdo canônico |

## Versionamento e compatibilidade

- `schema = design_request/MAJOR.MINOR`. O leitor aceita o mesmo MAJOR (qualquer MINOR) e recusa outro MAJOR (`INCOMPATIBLE_MAJOR`).
- Campo desconhecido é erro (`UNKNOWN_FIELD`) no topo **e em todos os sub-objetos** (política, proveniência, refinamento,
  validação, itens), como no JSON Schema. Dados que um leitor não conhece vão em `extensions` (até 16 KiB), que a validação e a
  chave ignoram.
- Mudança que quebra campo existente é MAJOR; campo opcional novo é MINOR. **Um leitor 1.0 recusa um documento 1.1 que use
  campo novo no topo ou em sub-objeto** (`UNKNOWN_FIELD`): campo novo de MINOR só é seguro quando o leitor foi atualizado; até
  lá, o emissor usa `extensions`.

## Validação e erros

`validate(doc)` devolve lista de erros tipados `{code, path, message}` e **nunca levanta**, seja qual for a entrada. O documento é
dado não confiável: só JSON simples (chaves string, sem NaN/Infinity), no máximo 256 KiB, profundidade 12, 200 itens por lista,
strings até 8192 (texto de requisito até 4000), `extensions` até 16 KiB. Ids são tokens estritos (letras, dígitos, `.`, `_`, `-`;
sem `/`, `\`, `:`, ponto final nem nomes reservados do Windows como `CON` e `NUL`); `sha256` e hora são casados por inteiro
(sem quebra de linha no fim); `version` é um token de até 64 caracteres; `cloud_token_budget` vai de 0 a 10^9. Os ids de execução
(`parent_run_id`, `source_artifact.run_id`) seguem a mesma regra: nada que pareça caminho. Um id começa com letra ou dígito
(`_x` e `-x` são recusados de propósito) e só ASCII é aceito. `created_at` precisa ser uma data real (`2026-02-30` é recusada), e o
documento é percorrido com teto de 20 000 valores e chaves de até 128 caracteres.
`DesignRequest.from_dict` levanta `DesignRequestError` com essa lista. Códigos: `BAD_TYPE`, `BAD_SCHEMA`,
`INCOMPATIBLE_MAJOR`, `MISSING_FIELD`, `UNKNOWN_FIELD`, `BAD_ID`, `BAD_TIME`, `BAD_OPERATION`, `BAD_STRATEGY`,
`BAD_AUTHORIZATION`, `AUTHORIZATION_NOT_APPLICABLE`, `BAD_PROVENANCE`, `BAD_REQUIREMENT`, `BAD_HASH`, `BAD_PURPOSE`,
`BAD_MEDIA_TYPE`, `MISSING_VERSION`, `BAD_PRECEDENCE`, `AMBIGUOUS_PRECEDENCE`, `DUPLICATE_ID`, `BAD_VALIDATION`,
`MISSING_PARENT`, `BAD_KEY`, `BAD_NUMBER`, `TOO_DEEP`, `TOO_LARGE`, `BAD_PAYLOAD`, `IDEMPOTENCY_MISMATCH`.

## Idempotência

`idempotency_key` = sha256 do conteúdo canônico. **Fora da chave** (não são a intenção): `request_id`, hora, `conversation_id`,
proveniência, `extensions` e a versão MINOR de `schema`. **Normalizações:** listas sem ordem significativa (requisitos,
estilos, referências, materiais, móveis, `locked_element_ids`) são ordenadas por id; `1` e `1.0` são o mesmo número; a
precedência de estilos **é** semântica e muda a chave. **Dentro da chave, de propósito:** `policy.authorization`, para que um run
sem autorização externa nunca seja reaproveitado como se tivesse sido feito com ela. **Decisão de produto registrada:** a mesma
intenção em duas conversas é um run só (`conversation_id` fora da chave); mudar isso é decisão do produto. A mesma intenção
enviada duas vezes (retentativa, Agent Bar reaberto) gera a mesma chave; o consumidor usa a chave para não criar duas execuções.

## Contexto persistente e autorização

O contexto do projeto (ids, estilos, referências, artefatos aprovados, `current_run_id`) é guardado pelo produto
**fora** deste módulo e fora da janela da LLM. Este contrato só carrega o que um pedido precisa. **Não persistem entre
pedidos:** `cloud_authorized`, `cloud_token_budget` e `auto_escalation`; a estratégia pode persistir como preferência do
projeto, mas o pedido sempre a declara.

## Refinamento versionado

Cada refinamento é um pedido novo com `operation=REFINE`, `parent_run_id` e `parent_sha256`. O run anterior não é alterado;
a cadeia de runs fica no EventStore e nos artefatos publicados pelo produto.

## AS-IS

```mermaid
flowchart LR
  CH["Chat e LLM: texto livre ou tool_calls ad hoc"] --> X["sem contrato único de pedido"]
  X --> M["motor: schemas room, furnishing, render"]
  RT["Task Router: Policy"] -. "autorização podia vir de configuração" .-> M
```

## TO-BE

```mermaid
flowchart LR
  CH["Chat, comandos, LLM"] --> DR["design_request v1: validate e idempotency_key"]
  DR -->|"policy_from_request"| RR["Task Router existente"]
  RR --> ENG["motor"]
  DR -. "referencia por id, versão e sha256" .-> LIB["design-library e evidence"]
  ENG --> ART["run e artefatos"]
  ART -->|"parent_run_id e parent_sha256"| DR
```

## Sequência: pedido e refinamento

```mermaid
sequenceDiagram
  participant C as Chat
  participant V as design_request
  participant R as Task Router
  participant S as EventStore
  participant M as Motor
  C->>V: documento do pedido
  V-->>C: erros tipados, ou DesignRequest com idempotency_key
  C->>V: policy_from_request com global e projeto
  V->>R: Policy, autorização só do pedido
  R-->>C: decisão, ou recusa tipada
  C->>S: execução com a chave de idempotência
  S->>M: operação
  M-->>S: run e artefatos com sha256
  C->>V: REFINE com parent_run_id e parent_sha256
```

## Testes e evidência

`tests/test_design_request.py` (109 casos, incluindo entradas hostis): válidos, cada campo obrigatório, rejeições tipadas, entradas hostis (precedência não hashável, chaves mistas, NaN, listas e
textos enormes, aninhamento e ciclos, ids com caminho, quebra de linha no fim, nomes reservados), compatibilidade de versão,
idempotência (ordem, números, MINOR, autorização), refinamento, autorização por pedido contra o roteador real e consistência
entre o JSON Schema e o validador.

## Rollback

Reverter o commit. Nenhum dado migra; o módulo não é importado por código existente.

## Limitações conhecidas

- A existência dos ids (estilo, material, móvel, ativo) **não** é checada aqui; quem resolve entidades (produto,
  design-library, evidence) valida a existência e a versão. Um id sintaticamente válido pode não existir.
- Não há validação de tipo real do arquivo de referência nem de tamanho: isso é do módulo de anexos do produto (SPEC R-CF-2).
- **O validador Python é a autoridade.** Os `pattern` do JSON Schema terminam em `$`, que em alguns validadores genéricos aceita um
  `
` final; o `validate` usa casamento total. Use o arquivo de schema para documentação e para ferramentas, não para decidir validade.
- `resolve_policy` (legado) continua herdando autorização; este contrato usa só `resolve_request_policy`.
- O arquivo JSON Schema descreve a estrutura e a proibição de campo extra; as regras entre campos (autorização × estratégia,
  pai do refinamento, precedência e ids únicos, chave de idempotência, limites de tamanho e profundidade, nomes reservados do
  Windows) estão no validador Python.
- O contrato de persistência do contexto do projeto ainda não existe como esquema; está proposto na SPEC do produto.
