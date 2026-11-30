# Árbitro de GPU (M2)

Decisão em [ADR 0004](adr/0004-gpu-arbiter.md); depende da [telemetria e política térmica](gpu-telemetry.md) (M1).
**Estado:** biblioteca e testes. **Nenhum executor, fila ou provider a chama ainda** (M3).

## Fluxo de admissão

```mermaid
flowchart TD
  R[request: dono, carga, VRAM, pid] --> P{perfil admite?}
  P -->|GAMING| W[GPU_WAIT]
  P -->|sim| T{telemetria e termica ok?}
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
| R06 reserva e pico | `_decide` | `test_vram_budget_keeps_the_desktop_reserve`, `test_unproven_peak_is_refused_unless_it_is_an_isolated_benchmark` |
| R06 OOM sem retry storm | `report_oom`, `clear_oom` | `test_oom_cools_off_and_doubles_without_a_retry_storm` |
| R07 uma carga; VRAM recuperada | `release` | `test_second_request_waits_while_the_lease_is_live`, `test_release_checks_that_vram_came_back` |
| R08 não mata processo | `advise`, `procs.pid_alive` | `test_the_arbiter_never_signals_or_ends_a_process`, `test_pid_alive_probes_without_ending_anything` |
| R09 perfis e Gaming | `Profile`, `_RULES` | `test_gaming_refuses_new_work_and_asks_the_holder_to_wind_down_without_killing`, `test_external_load_is_respected_per_profile`, `test_profile_changes_the_margin_never_the_thermal_limits` |
| R11 sem escalada implícita | `GpuRefused`, `gpu_slot` | `test_a_refusal_raises_and_the_body_never_runs` |
| R12 a UI não tem política própria | `status()` | `test_status_carries_what_the_ui_shows` |

Verificação por mutação (cada defeito derruba o teste certo): reaproveitar lease vencido com dono vivo; token que não cresce; estado térmico não restaurado; sem reserva de VRAM; OOM ignorado.

## Limites conhecidos

- Sem consumidor: o executor local e a fila do agent-bar precisam usar `gpu_slot` (M3). Sem isso, nada é protegido.
- Chamadas diretas ao Ollama ou V-Ray fora do runtime só são notadas pela carga externa e pela VRAM.
- Pico de VRAM por modelo não medido: sem `peak_proven`, só como benchmark isolado.
- Eventos saem por callback; ligar ao EventStore é uma mudança aditiva de contrato (M3).
- Windows nativo; WSL2 não validado.

## Rollback

Parar de chamar `gpu_slot`; remover `src/agent_runtime/gpu/{arbiter,slot,procs}.py` e `tests/test_gpu_{arbiter,slot}.py`.
