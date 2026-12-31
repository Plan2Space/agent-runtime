# Contrato público do agent-runtime

Versão do documento: 0.1.0 (alinhada ao pacote). Este é o único contrato que consumidores podem usar. Qualquer outro módulo ou função é interno e pode mudar sem aviso.

## Política de versão

- Versionamento semântico. Tags imutáveis no formato `vMAJOR.MINOR.PATCH`. Uma tag nunca é movida ou reutilizada.
- **MAJOR:** quebra de contrato ou de schema do banco. Exige migração documentada.
- **MINOR:** função, campo ou método novo, sem quebrar o existente.
- **PATCH:** correção sem mudança de API.
- Consumidores fixam a versão por tag ou SHA. Nunca consomem `main`.

## Superfície pública (v0.1.x)

### `agent_runtime.contracts`

- `JobEnvelope.from_dict(data) -> JobEnvelope`: valida `schema_version`, `job_id`, `kind`, `idempotency_key` e `payload`. Levanta `ContractError`.
- `CONTRACT_VERSION = "1.0.0"`, `SUPPORTED_MAJOR = 1`, `ALLOWED_KINDS`.

### `agent_runtime.event_store`

- `EventStore(path, *, clock=time.time, busy_timeout_ms=15000)`.
- Métodos públicos: `publish`, `claim`, `claim_by_id`, `renew`, `complete`, `fail`, `supersede`, `run_started`, `run_finished`, `claim_outbox`, `renew_outbox`, `complete_outbox`, `fail_outbox`, `pending_outbox`, `outbox_entries`, `events`, `get`, `transitions`, `runs`, `job_terminal`, `stats`.
- `LeaseLost`: exceção pública quando o dono do lease perdeu a posse.
- Constantes: `SCHEMA_VERSION = 1`, `EVENT_TYPES`, `CONSUMABLE`.

**Schema do banco (versão 1):** tabelas `meta`, `events`, `transitions`, `subprocess_runs`, `outbox`. Leitores externos (ex.: agent-bar) dependem apenas de `events`, `transitions` e `outbox`, com as colunas usadas por eles. Mudança nessas colunas é MAJOR.

### `agent_runtime.outbox_publisher`

- `publish_one(store, targets, owner, *, lease_seconds=60.0, target=None, retry_delay=1.0, after_send=None) -> dict`.
- `drain(store, targets, owner, *, limit=20, **options) -> list[dict]`.
- `Target` (protocolo): `find(entry) -> str | None`, `send(entry) -> str`, `send_timeout_s` opcional.
- `LedgerTarget(path)`: alvo de arquivo local, usado em testes e laboratório.
- `TargetError`.

Garantias: reconciliação pela chave antes de todo envio; ACK só do dono do lease; sem reconciliação não há envio. **Não há exactly-once** sem alvo com idempotência atômica.

### `agent_runtime.durable_file`

- `write_durable(path, text)`: temporário, fsync e troca atômica.
- `fsync_dir(directory)`.
- `replace_retry(src, dst, tries=100, pause=0.02)`.

### `agent_runtime.design_request` (contrato `design_request/1.x`)

- `validate(doc) -> list[{code, path, message}]`, `DesignRequest.from_dict(doc)` (levanta `DesignRequestError`), `idempotency_key(doc)`, `policy_from_request(req, global_policy, project_overrides)`.
- Schema: `design_request.v1.schema.json`. Detalhes, compatibilidade e limitações: [../design-request.md](../design-request.md).
- `policy_from_request` usa `routing.resolve_request_policy`: `cloud_authorized`, `cloud_token_budget` e `auto_escalation` valem só para o pedido.

## Registros de agente (formato de arquivo, não API Python)

O harness de agentes (`agent_runtime.agents`, S00-05/S00-06) grava dois registros versionados que consumidores leem
como arquivo, sem importar o pacote:

- `agent_event` v1 — `docs/contracts/agent_event.v1.schema.json`, um por linha em `<run_dir>/events.jsonl`.
- `benchmark_result` v1 — `docs/contracts/benchmark_result.v1.schema.json`, `<run_dir>/result.json`.

Texto normativo: `Plan2Space/engineering-specs` `plan2space/S00-05_agent_records_and_adapter.md` (citar por SHA).
Leitor rejeita major diferente de 1 e ignora campo desconhecido. O módulo Python `agent_runtime.agents` e
`agent_runtime.approval` ainda são internos (fora da prova de rollback) até a próxima versão MINOR do pacote.

## Merge gate (S00-14) — fatos no EventStore

`EVENT_TYPES` ganha `MERGE_DECISION` (adição MINOR; não consumível, status `RECORDED`). Uma linha por execução de
`scripts/merge_gate.py` / `agent_runtime.merge_gate.run_gate`, `job_id` = `owner/repo#n`. Payload:
`pr`, `url`, `author`, `head_sha`, `base`, `status` (`DRY_RUN_WOULD_MERGE`, `MERGED`, `WAITING_HUMAN`,
`HIGH_HUMAN_ONLY`, `NOT_ELIGIBLE`, `HEAD_CHANGED`, `BLOCKED`, `NOT_OPEN`), `risk`, `risk_reasons`, `ci_state`,
`checks`, `reasons`, `reason` (motivo do GitHub quando `BLOCKED`), `needs` (o que falta, ou null), `dry_run`,
`approvers` (configuração por nível), `approval` (`approver`, `kind`, `risk`, `head_sha`, `source`, ou null),
`decided_at`, `policy`. Um merge real grava também `PR_MERGED` (`pr`, `head_sha`, `merge_commit`, `risk`,
`merged_by`, `approval_source`, `merged_at`).

Política (decisão do mantenedor, 2026-11-21): LOW + CI verde + evidência → merge pelo runtime; MEDIUM idem **e** review do GitHub
`APPROVED` no HEAD exato por um login configurado como aprovador MEDIUM, que não seja o autor do PR e cujo review mais
recente seja essa aprovação; HIGH → nunca pelo runtime (`HIGH_HUMAN_ONLY`), mesmo com review. Comentários não disparam
merge. Sempre `--match-head-commit`, nunca `--admin`; dry-run por padrão. Nenhum fato contém texto de aprovação (R16).

## Fora do contrato

- Módulos `_`-prefixados e qualquer caminho não listado acima.
- Caminhos de banco por variável de ambiente: a configuração ainda não tem contrato (ver issue de configuração).
- Nenhum módulo de UI, de GitHub ou de SketchUp. O runtime não importa `sketchup-mcp` nem `agent-bar`.

## Consumidores

| Consumidor | O que usa | Versão |
|---|---|---|
| sketchup-mcp | (a integrar) `agent_runtime.event_store`, `durable_file` | a fixar por tag |
| agent-bar | leitura do schema v1 por SQL, sem import do pacote | schema 1 |

## Como verificar

Ambiente de verificação: dependências **fixas** em `scripts/verify-requirements.txt` (pytest 8.4.2 e dependências exatas). Nenhuma faixa de versão.

```
python -m venv venv
venv/bin/python -m pip install -r scripts/verify-requirements.txt   # Windows: use venv\Scripts\python.exe
python -m pip wheel . --no-deps -w dist
python scripts/verify_install.py --wheel dist/agent_runtime-0.1.0-py3-none-any.whl --expect-version 0.1.0
```

O que a verificação prova:
- o wheel é instalado num ambiente novo, sem o código-fonte;
- as chamadas usam modo isolado (`-I`): PYTHONPATH herdado, site do usuário e a pasta atual não entram;
- o módulo importado vem do ambiente instalado, não do checkout (falha se vier do repositório);
- a versão instalada é exatamente a esperada, e a major do contrato é a suportada;
- a suíte de contrato, em `tests/contract/`, roda contra o pacote instalado, fora do repositório.

Os testes da própria verificação (`tests/install/`) cobrem os casos negativos: versão divergente, wheel corrompido, wheel ausente, rollback com a mesma versão e PYTHONPATH vazado. Rodam no job `install-check`.

## Rollback: estado

**Pendente.** A prova de rollback (`--rollback-wheel`) exige duas versões publicadas de verdade. Hoje existe uma (0.1.0, ainda não tagueada). Até a segunda existir, a opção só aceita versões diferentes e não há resultado de rollback registrado.

Regra de testes: `tests/contract/` usa somente a superfície listada acima. Ele é o único conjunto que a prova de rollback roda. Recursos de uma versão específica ficam em `tests/` e nunca entram na prova de rollback.

## Heartbeat de sessão (MISSION-CONTROL-002 MC-R26) — fatos no EventStore

`EVENT_TYPES` ganha `SESSION_HEARTBEAT` (adição MINOR; não consumível, status `RECORDED`). Payload `session_heartbeat/1.0`
(`docs/contracts/session_heartbeat.v1.schema.json`), `job_id` = `session:<id>`. A sessão escreve; a Agent Bar só lê.
Campo ausente = desconhecido (nunca preenchido por palpite); heartbeat velho é STALE no consumidor. Textos livres e
`links` são sempre texto puro. Validação em `agent_runtime.session_heartbeat`; leitura do mais novo por sessão em
`latest_heartbeats` (compara por instante, não por texto).
Limites: payload até 8 KiB, textos 1024 caracteres, listas 64 itens. Retenção/compactação de heartbeats antigos ainda não existe
(seguimento conhecido: `latest_heartbeats` lê todos os heartbeats por tipo).

## Span (MISSION-CONTROL-002 MC-R28/R29/R31/R34) — fatos no EventStore

`EVENT_TYPES` ganha `SPAN` (adição MINOR; `RECORDED`). Payload `span/1.0` (`docs/contracts/span.v1.schema.json`), `job_id` =
`trace:<id>`. Span aberto não tem `end`; o span concluído é um evento posterior com o mesmo `span_id` e prevalece. Ausente =
desconhecido (nunca 0); `vray_mode` nunca é adivinhado. `agent_runtime.span.trace_summary` calcula total, processamento, espera em
fila e espera por lock como UNIÃO de intervalos (tempo simultâneo não é somado) e o caminho crítico (cadeia mais pesada de spans
sem sobreposição); spans abertos ficam de fora dos números. Limites: 4 KiB, textos 512 caracteres.
Entre duas versões concluídas do mesmo `span_id` vale a mais recente (id do evento). `parent_span_id` é informativo: o resumo não
o usa e o validador só recusa o span que é pai de si mesmo (ciclos maiores não são detectados). Categoria sem nenhum span concluído
é `null` no resumo, nunca 0.

### Fila da GPU: `peek()` e span `gpu_queue_wait` (MC-15, produtor do árbitro)

`GpuArbiter.peek()` é SOMENTE LEITURA: abre o arquivo do árbitro com `mode=ro`, sem trava de escrita, sem `_enter`, sem leitura de
telemetria e sem tocar política; devolve `{available, gpu_uuid, lease, hold, waiters[{owner, workload, reason, queued_s}],
oom_cool_off}`. A garantia de não criar arquivo vale no modo de diário de rollback que o árbitro usa (ele nunca liga WAL). Arquivo ilegível = `available: false` com o motivo (nunca fila vazia por omissão); carimbo do futuro = `queued_s: null`.
`lease` é `null` ou `{owner, workload, vram_mib, pid, token, held_s, expires_in_s, expired}` (os dois últimos são adição MINOR).
`expires_in_s` é o tempo que falta pelo relógio do árbitro, o mesmo número de `status()`, e fica NEGATIVO depois do prazo (há
quanto tempo venceu). `expired` é o teste do próprio árbitro (`agora >= expires_ns`, o de `validate` e `request`): quem exibe não
refaz a conta. Lease vencida NÃO é GPU livre: o `peek()` não limpa nada, a linha continua no arquivo, e o árbitro não reaproveita a
GPU por expiração (GPU-R14); só uma chamada que escreve reconcilia o dono. Limite conhecido: o `peek()` não confere a identidade de
boot, então carimbos gravados antes de um reboot são comparados com um relógio que recomeçou e não são confiáveis.
Leitura sem construir o árbitro (adição MINOR, agent-bar #312): `agent_runtime.gpu.arbiter.peek_file(db_path,
clock_ns=time.monotonic_ns)` devolve o mesmo resultado, campo a campo, e é a única implementação das consultas: `GpuArbiter.peek()`
é `peek_file` no arquivo e no relógio do próprio árbitro. Existe porque construir um `GpuArbiter` ESCREVE (cria a pasta e o schema),
e um consumidor somente leitura, como a Agent Bar, não pode fazer isso. Não pede `TelemetrySource`, não lê a GPU e não cria nada:
arquivo ausente, ou pasta ausente, é `available: false` com o motivo, e os dois continuam ausentes. Caminho que não nomeia arquivo
(um NUL no texto, ou um caminho que não é texto/PathLike) também é `available: false` com o motivo. Coluna com o
tipo errado (texto onde vai carimbo/contagem, número não finito) idem: `available: false` nomeando a coluna
(`gpu_lease.expires_ns is str, not int`), nunca coerção silenciosa nem `TypeError` para o consumidor somente
leitura (#113). A conexão do peek roda com `PRAGMA query_only=ON`, protegido por teste. `clock_ns` tem de ser o relógio com que o árbitro grava
(`time.monotonic_ns`, o padrão dos dois): com outro relógio as idades não significam nada. Importar `agent_runtime.gpu.arbiter`
carrega, além da biblioteca padrão, só o pacote `agent_runtime.gpu` com `arbiter`, `policy`, `procs`, `slot` e `telemetry`: nem
`nvml`, nem `ctypes`, nem o EventStore.
Quando quem esperava finalmente recebe a GPU, o árbitro emite `GPU_QUEUE_WAIT_ENDED {owner, workload, waited_s}` (espera MEDIDA no
relógio monotônico do árbitro). `agent_runtime.gpu.queue_spans.QueueSpanSink` grava um `span/1.0` concluído (`category: queue_wait`,
`resource: gpu`, `name: gpu_queue_wait`, `session_id` = dono, trace `gpu:<dono>` por padrão, `span_id` único
`gpu_queue_wait:<gpu_uuid>:<token de fencing>`, par do span `gpu_lease:<gpu_uuid>:<token>` do mesmo grant) no EventStore existente. Falha ao gravar
nunca quebra a admissão: engole e avisa uma vez. Nada disso muda admissão, exclusão mútua, temperatura ou memória.

### Span de tentativa local (`local_job`, MC-13, produtor `run_local_job`)

`run_local_job(..., store=, trace_id=, session_id=, parent_span_id=)` grava UM `span/1.0` concluído por tentativa de executor local:
`name: local_job`, `span_id: local_job:<task_id>-a<n>` (único por tentativa), `category: processing`, `resource` (ver abaixo), `model`, `executor_id`, `session_id`, `trace_id` (padrão `task:<task_id>`), `outcome` OK (SUCCEEDED) / CANCELLED / FAILED (qualquer outro status: TIMEOUT, TOOL_ERROR, REFUSED; o status original fica em `detail`). Início = relógio de parede; duração = delta MONOTÔNICO (um salto do relógio não inverte nem derruba o span). A duração é
RELÓGIO DE PAREDE em volta da chamada do executor (carga do modelo + inferência + trabalho do executor): a inferência isolada não é
separável nesta fronteira e nunca é afirmada; quando o contrato `p2s.local_outcome` expuser o tempo de inferência, vira span filho.
Sem `store` nada muda. Falha ao gravar nunca quebra o job: engole e avisa uma vez.

`resource` vem do documento do job que o executor recebeu, nunca do tipo do candidato: para executor `local` é o `adapter` do job
(`ollama`, o único do `p2s.local_job.v1`); para `deterministic` é `cpu`. Job local sem `adapter` = span sem `resource` (ausente =
desconhecido). É o recurso que o job nomeia: o que o executor de fato usou durante a tentativa (uma tentativa REFUSED pode nem ter
carregado o modelo) o `p2s.local_outcome.v1` não informa, e o span não afirma.

Chamada que lança exceção em vez de responder também deixa o span (agent-runtime #109): `outcome` FAILED e `detail`
`<task_type> attempt <n> RAISED <Classe>` (só o nome da classe, nunca a mensagem). Interrupção (`KeyboardInterrupt`, `SystemExit`)
sai CANCELLED, com `INTERRUPTED <Classe>`. A duração vai até o instante da exceção, e a exceção segue para o chamador sem mudança.
Job recusado antes de chamar o executor (`build_job` com `ValueError`) não é tentativa e não deixa span. Mudança compatível: nenhum
campo novo; a diferença observável é o span que antes não existia quando a chamada lançava exceção.

### Executor com lease da GPU e span `gpu_lease` (MC-14, `agent_runtime.gpu_job`)

`run_local_job_gated(arbiter, candidate, feedback, owner=, vram_mib=, task_id=, ..., store=, trace_id=, session_id=, workflow_id=, run_id=)`
executa a tentativa LOCAL dentro de `gpu_slot` (o árbitro decide; este módulo só ENVOLVE: nenhuma regra de admissão, exclusão
mútua, temperatura ou memória muda, nenhum monitor novo). Recusa (`GpuRefused`) sobe ao chamador, que mantém o job em espera: sem
retry, sem trocar de provedor. Candidato determinístico/nuvem roda sem a GPU. Com `store`, grava um `span/1.0` concluído
`name: gpu_lease`, `resource: gpu`, `span_id: gpu_lease:<gpu_uuid>:<token>` (o token de fencing só cresce por GPU: id único por
concessão, dentro de um mesmo arquivo do árbitro; recriar o arquivo reinicia o token), duração = delta MONOTÔNICO, e o `local_job` da tentativa fica como filho (`parent_span_id`). `span/1.0` ganhou os campos
opcionais `workflow_id` e `run_id` (aditivo): todo span do lease e do job carrega workflow, run e sessão, para correlação. Exceção do job grava o span do lease (FAILED; CANCELLED em interrupção) e sobe inalterada; o span é gravado DEPOIS da liberação do
lease. Perda do lease no meio do job = `FAILED`. Falha ao gravar nunca quebra o job nem a liberação: engole e avisa uma vez.

### Emissor de heartbeat (sessão → EventStore): `python -m agent_runtime.heartbeat`

Uma chamada = um heartbeat no EventStore existente (`EVENT_STORE_DB_PATH` ou `--db`); sem daemon, sem segundo banco. Briefs de
sessão devem incluir as chamadas de início, por etapa e fim:

```
python -m agent_runtime.heartbeat --session P2S-S1-A-RENDER --state running --task "render 3 câmeras" --stage export
python -m agent_runtime.heartbeat --session P2S-S1-A-RENDER --state running --progress 2/3 --unit câmeras
python -m agent_runtime.heartbeat --session P2S-S1-A-RENDER --state done
```

`--state`: `running`, `waiting` (dependência), `resource` (recurso), `done` (IDLE), `failed`. Só os campos passados são escritos
(ausente = desconhecido); `--progress n/N` exige `--unit`; `started_at` é do primeiro heartbeat da execução e é mantido até
`done`/`failed`; heartbeat idêntico dentro de `--throttle-s` (padrão 10 s) é descartado, mudança de estado nunca. Saída: 0
escrito/descartado, 2 argumentos ou banco ausente, 3 contrato recusou. Hooks do Claude Code poderiam automatizar as chamadas,
mas isso é configuração persistente do Felipe e não faz parte deste emissor.

O emissor recusa (exit 2) um EventStore inexistente — a primeira criação exige `--create-db`; uma batida anterior com mais de 6 h (`--stale-s`) ou `UNKNOWN` não doa o `started_at`; `--progress` inválido sai com 2.
