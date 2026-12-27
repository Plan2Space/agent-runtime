# Árbitro de GPU (M2)

Decisão em [ADR 0004](adr/0004-gpu-arbiter.md); depende da [telemetria e política térmica](gpu-telemetry.md) (M1).
**Estado:** biblioteca e testes. **Nenhum executor, fila ou provider a chama ainda** (M3). O monitor (`gpu/monitor.py`) precisa estar batendo: sem batida há mais de 10 s o árbitro recusa tudo.

## Fluxo de admissão

```mermaid
flowchart TD
  R[request: dono, carga, VRAM, pid] --> P{perfil admite?}
  P -->|GAMING| W[GPU_WAIT]
  P -->|sim| MW{monitor batendo ha menos de 10 s?}
  MW -->|nao| X
  MW -->|sim| T{telemetria e termica ok?}
  T -->|nao| X[GPU_TELEMETRY_UNAVAILABLE ou GPU_THERMAL_HOLD]
  T -->|sim| L{lease existente?}
  L -->|vivo| W
  L -->|expirado, dono vivo| LL[GPU_LEASE_LOST e GPU_WAIT]
  L -->|dono morto| C[reclama o lease]
  L -->|nenhum| O
  C --> O{OOM em resfriamento?}
  O -->|sim| W
  O -->|nao| E{carga externa acima do limite?}
  E -->|sim| EB[GPU_EXTERNAL_BUSY]
  E -->|nao| V{pico provado e cabe com reserva e margem?}
  V -->|nao| M[GPU_MEMORY_PRESSURE]
  V -->|sim| G[GRANT: token de fencing + 1]
```

## Ciclo do trabalho

```mermaid
sequenceDiagram
  participant Q as fila do executor
  participant S as gpu_slot
  participant A as GpuArbiter
  participant J as trabalho (Ollama ou V-Ray)
  Q->>S: with gpu_slot(...)
  S->>A: request
  A-->>S: lease (token N) ou recusa
  Note over Q,S: recusa = GpuRefused, o job continua esperando na fila
  S->>J: corpo roda
  loop heartbeat
    S->>A: heartbeat
  end
  J->>S: ponto seguro: advice() pede reduzir ou parar?
  J->>S: termina
  S->>A: release (confere se a VRAM voltou)
```

## Contratos

- `Admission(granted, lease, reasons, detail, retry_after_s)`; `Lease(gpu_uuid, owner, token, workload, vram_mib, pid, ...)`.
- `validate(lease)` antes de um passo irreversível; `heartbeat`, `release`, `reconcile` (no restart), `advise`, `report_oom`, `set_profile`, `reset_thermal_latch`, `status()` (tudo que a UI mostra) e `routing_free_vram_mib()`.
- O árbitro nunca encerra processo; `gpu/procs.py` só consulta (no Windows, `OpenProcess`, nunca `os.kill`).

## Rastreabilidade

| Requisito | Símbolo | Teste |
|---|---|---|
| R01 atomicidade entre processos | `GpuArbiter._tx` (`BEGIN IMMEDIATE`) | `test_racing_requests_grant_exactly_one` |
| R14 fencing | `gpu_fence`, `validate`, `heartbeat` | `test_a_stale_worker_is_fenced_out_after_its_lease_is_reclaimed`, `test_idle_gpu_grants_and_tokens_only_grow` |
| R14 sem reuso por expiração | `_decide` | `test_an_expired_lease_with_a_live_holder_is_not_reused`, `test_a_holder_that_exits_early_frees_the_gpu`, `test_reconcile_drops_only_dead_holders` |
| R14 restart | `ThermalPolicy.export_state/import_state` | `test_heat_blocks_and_the_latch_survives_a_restart` |
| R03/R04 falha fechada | `_thermal` | `test_telemetry_failures_close_the_gate` |
| R03 monitor e watchdog | `tick`, `GpuMonitor`, `_decide` | `test_a_missing_monitor_closes_the_gate`, `test_a_monitor_that_goes_quiet_closes_the_gate_again`, `test_a_clock_that_went_backwards_is_not_a_fresh_monitor`, `test_requests_alone_never_count_as_a_continuous_cool_down`, `test_a_stopped_monitor_closes_the_gate_after_the_stale_limit` |
| R03 leitura lenta é velha | `_read` | `test_a_slow_read_is_judged_by_its_start_not_its_end` |
| R06 reserva e pico | `_decide` | `test_vram_budget_keeps_the_desktop_reserve`, `test_unproven_peak_is_refused_unless_it_is_an_isolated_benchmark` |
| R06 OOM sem retry storm | `report_oom`, `clear_oom` | `test_oom_cools_off_and_doubles_without_a_retry_storm` |
| R07 uma carga; VRAM recuperada | `release` | `test_second_request_waits_while_the_lease_is_live`, `test_release_checks_that_vram_came_back` |
| R08 não mata processo | `advise`, `procs.pid_alive` | `test_the_arbiter_never_signals_or_ends_a_process`, `test_pid_alive_probes_without_ending_anything` |
| R09 perfis e Gaming | `Profile`, `_RULES` | `test_gaming_refuses_new_work_and_asks_the_holder_to_wind_down_without_killing`, `test_external_load_is_respected_per_profile`, `test_profile_changes_the_margin_never_the_thermal_limits` |
| R07/R14 a GPU não é livre só porque o lease acabou | `gpu_hold`, `release`, `_decide`, `reconcile` | `test_release_with_vram_still_taken_keeps_the_gpu_on_hold`, `test_a_release_that_cannot_measure_keeps_the_hold_until_it_can`, `test_a_dead_wrapper_whose_server_kept_the_vram_does_not_free_the_gpu`, `test_reconcile_also_leaves_a_hold_not_a_free_gpu`, `test_the_owner_can_clear_a_hold_explicitly` |
| R14 fencing por token e dono | `_current`, `release` | `test_the_same_owner_with_an_old_token_is_fenced_out`, `test_a_lease_copy_with_another_owner_is_refused` |
| R14 reboot | `_enter`, `boot_epoch_s`, `import_state(same_boot)` | `test_a_reboot_drops_the_leases_of_the_previous_boot`, `test_a_reboot_with_a_larger_uptime_still_restarts_the_cool_down`, `test_a_reboot_keeps_the_latch`, `test_the_oom_cool_off_is_capped_after_a_reboot` |
| R01 uma GPU por arquivo | `_bind`, `__init__` | `test_a_sample_from_another_gpu_is_refused`, `test_an_arbiter_file_refuses_to_be_opened_for_another_gpu`, `test_two_gpus_do_not_share_a_thermal_state` |
| R05/R14 estado ilegível fecha | `ThermalPolicy.valid_state`, `fail_closed` | `test_unreadable_thermal_state_closes_the_gate_until_the_owner_resets`, `test_the_thermal_latch_survives_a_restart`, `test_resetting_a_latch_then_cooling_reopens_and_a_no_op_reset_would_not` |
| R06 entradas | `request`, `__init__` | `test_unknown_utilisation_is_not_an_idle_gpu`, `test_unsafe_arbiter_settings_are_rejected`, `test_a_vram_request_must_be_a_finite_positive_number`, `test_a_pid_must_be_a_real_one`, `test_an_isolated_benchmark_has_a_ceiling` |
| R03 a leitura lenta não segura o banco | `_read` fora da transação | `test_a_hung_driver_read_does_not_hold_the_database` |
| R01 corrida entre processos reais | `BEGIN IMMEDIATE` | `test_processes_racing_for_the_gpu_grant_exactly_one` (6 processos, 2 rodadas) |
| R08 `pid_alive` falha para o lado seguro | `procs._alive_windows` | `tests/test_gpu_procs.py` (direito 0x1000, só erro 87 é "morto", pid fora da faixa) |
| Heartbeat | `SlotHandle._beat` | `test_a_heartbeat_that_cannot_reach_the_arbiter_is_not_silent`, `test_the_renewed_lease_is_the_one_the_work_holds`, `test_a_release_that_fails_never_hides_the_error_of_the_work` |
| R11 sem escalada implícita | `GpuRefused`, `gpu_slot` | `test_a_refusal_raises_and_the_body_never_runs` |
| R12 a UI não tem política própria | `status()` | `test_status_carries_what_the_ui_shows` |

Verificação por mutação (`E:\Claude\data\runs\p2s-gpu-safety\mutate.py`, telemetria, política, árbitro, slot e `procs`): cada defeito é injetado um de cada vez e o conjunto de testes precisa falhar. O resultado fica no relatório do PR.

## Gerar a chave da sonda

`python -m agent_runtime.gpu_probe_keys --out <dir> --model llama3.1:8b --num-ctx 8192` escreve, na própria máquina, `keys.json` e o workload "conversa" que `gpu_probe` lê. Não grava aprovação, não abre o árbitro e não carrega modelo. `flash_attn`, `kv_cache_type`, `num_parallel` e `num_batch` não vêm de API: saem do último load deste modelo, neste `num_ctx`, inteiro na GPU, no `server.log` (`server_source: server.log`); (só com uma sequência paralela e sem outra tag usando os mesmos pesos) — sem esse load, os quatro são declarados por `--flash-attn`, `--kv-cache-type`, `--num-parallel` e `--num-batch` (`server_source: declared`). Valor declarado errado vira `INVALID` na sonda: gasta uma tentativa aprovada, não cria prova. Arquivo existente com outro conteúdo nunca é sobrescrito: uma pasta por chave.

Para o modo com ferramentas, `--workload ferramentas --engine-root <motor>` escreve o segundo workload: o system prompt do laço local, um pedido de build e as definições de ferramentas do próprio motor (`p2s_engine.tool_definitions`; nenhuma ferramenta é executada). É outra chave, com outra prova.

## Sonda: quanto a placa pode estar ocupada antes

A sonda só começa se a VRAM em uso for no máximo `reserva + folga`. Folga padrão `PROBE_IDLE_SLACK_MIB` = 2048 MiB (limite 4096 MiB com a reserva padrão). Vale para uma sonda: `gpu_probe --idle-slack-mib <n>` (ou `idle_slack_mib=` em `request`/`gpu_slot`), de 0 até `PROBE_IDLE_SLACK_MAX_MIB` = 3072 MiB; fora disso, ou não finito, é recusado antes de qualquer carga. A folga usada aparece na recusa e fica em `gpu_probe_attempt.idle_slack_mib` e `gpu_peak_record.idle_slack_mib` (vazio nos registros antigos). Não entra na chave: provas já gravadas continuam valendo. `gpu_engine_probe` usa a padrão.

Teto de 3072 (limite 5120 MiB): o desktop medido ocupava 3040 a 3400 MiB, então sobra margem; um modelo de 5 GB ou mais esquecido na placa, somado ao desktop, continua acima. Um modelo menor que isso pode passar por desktop neste filtro; para o Ollama, `gpu_probe` recusa antes se `/api/ps` mostrar algo carregado.

O que protege a medida com uma linha de base maior ou oscilante (`gpu/peak.py`): base antes e depois com variação máxima de 256 MiB (senão `INVALID`); o delta usa a menor leitura (antes, depois ou durante); queda de mais de 512 MiB abaixo da base aborta; a base tem de voltar em até 512 MiB; o delta precisa ser ao menos 75 % do tamanho que o `/api/ps` informa; vale o maior de 3 provas, e a lease pede mais 10 % (mínimo 512 MiB). Limite que fica: se outro programa **liberar** VRAM enquanto o modelo está carregado e retomar antes do fim, o delta sai menor e nenhuma regra acima garante que isso seja visto. Com mais programas abertos há mais memória que pode fazer esse vai e vem.

**Atenção:** um registro `INVALID`, `OOM` ou `ABORTED_OVER_CEILING` invalida todas as provas `PROVEN` anteriores da mesma chave. Uma base instável grava `INVALID`. Antes de sondar uma chave que já tem provas, feche o que usa a placa e confira que a VRAM em uso está parada.

## Laço local com prova

`python -m agent_runtime.local_tool_loop … --keys keys.json --model-key-id <id> --build-key-id <id> --render-key-id <id>` pede cada lease com `proof=`. Os ids saem dos `keys.json` das sondas; nenhum pico é declarado. Os tamanhos continuam vindo de `--lease-*` e o árbitro recusa o que for menor que o pico provado mais a margem (o maior entre 10 % e 512 MiB). Antes de qualquer lease o laço compara as chaves com a máquina (modelo, digest, `num_ctx`, sha256 do workload `ferramentas` refeito com o system prompt e as ferramentas do motor, Ollama, driver) e a chave de render com o `engine` do render_spec e com a resolução de cada câmera pedida (a `image` da câmera vale sobre a da spec); depois do trabalho, com as quatro opções do servidor no `server.log` e com as versões de SketchUp/V-Ray do manifest. Diferença: `PROOF_MISMATCH`. Falta de memória (resposta do Ollama, saída do motor ou log do V-Ray): `report_oom`, que esfria o workload e revoga a prova, e a sessão termina em `GPU_OOM`. Um modelo que não estava carregado precisa aparecer como um load no `server.log`, pela mesma regra da sonda. Não são conferidos: a `scene_class` da chave do motor e as opções de um modelo que já estava carregado. Quem pede `proof=` fora do laço (o app) responde por essas comparações; o árbitro não vê o pedido.

## Limites conhecidos

- Sem consumidor: o executor local e a fila do agent-bar precisam usar `gpu_slot` (M3). Sem isso, nada é protegido.
- O monitor precisa ser iniciado por quem sobe o executor (thread ou processo). Sem ele o árbitro recusa tudo, de propósito.
- Um `hold` sem monitor vivo é medido por quem usa `gpu_slot` (`sample_while_held`, ao liberar e ao ser recusado): assenta pela mesma regra de VRAM estável, sem `clear_hold` (#126). O sampler não conta como monitor: a admissão continua exigindo o monitor batendo. É uma thread daemon: num processo curto ela morre junto, e o hold espera o próximo que pedir. Quem chama `request`/`release` direto não ganha isso.
- O `hold` por VRAM não devolvida pode prender a GPU se outro programa (um jogo) passar a usar a VRAM depois do fim do trabalho: a saída é `clear_hold()`, pedida pelo dono, e o painel mostra o hold.
- O pid reutilizado por outro programa mantém o lease vivo; a hora de criação do processo não é guardada ainda.
- Dois arquivos de árbitro para a mesma GPU desfazem o "um só": o caminho precisa ser fixo (M3).
- Chamadas diretas ao Ollama ou V-Ray fora do runtime só são notadas pela carga externa e pela VRAM.
- Acima do teto isolado, uma lease só é admitida por **prova gravada**: `request(..., proof=chave)` com `proven_peak()` da
  chave nesta GPU (3 sondas PROVEN, 30 dias, revogada por OOM ou INVALID posterior), pedindo pelo menos esse pico mais 10 % (mínimo 512 MiB).
  `peak_proven` é aceito e **ignorado**. Sem prova, só benchmark isolado até o teto.
- Chaves: `ProbeKey` (modelo) e `EngineKey` (build SketchUp ou render V-Ray: versões, classe de cena, resolução, device de
  render, preset, GPU e driver; sem commit do motor nem fixture). O árbitro não confere se o chamador vai rodar o que a
  chave descreve.
- A prova cai: sonda posterior `OOM`, `INVALID` ou `ABORTED_OVER_CEILING`; `report_oom(workload)` sobre a última lease
  daquele workload; e, a cada `tick()`, lease que usa mais que o pedido + 512 MiB (delta da placa inteira, então memória
  de outro programa também revoga). Revogações são append-only (`gpu_peak_revocation`); só sondas novas provam de novo.
- Modelo com `size_vram != size` no `/api/ps` nunca vira prova.
- Eventos saem por callback; ligar ao EventStore é uma mudança aditiva de contrato (M3).
- Windows nativo; WSL2 não validado.

## Rollback

Parar de chamar `gpu_slot`; remover `src/agent_runtime/gpu/{arbiter,slot,procs}.py` e `tests/test_gpu_{arbiter,slot}.py`.
