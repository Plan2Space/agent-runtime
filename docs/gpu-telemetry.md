# Telemetria de GPU e política térmica (M1)

Entrega M1 de P2S-GPU-RESOURCE-SAFETY-001 (GPU-R02 a GPU-R05). Decisão em [ADR 0003](adr/0003-gpu-telemetry-and-thermal-policy.md).
**Estado:** biblioteca e testes. Nada aqui é chamado por executor, fila ou provider; ver "Limites".

## AS-IS e TO-BE

```mermaid
flowchart LR
  subgraph AS_IS[AS-IS]
    R[resources.py e local_gate.py] -->|nvidia-smi: VRAM e uso| X[sem temperatura, UUID ou idade]
  end
  subgraph TO_BE[TO-BE desta mudanca]
    D[nvml.dll] --> N[NvmlSource.read]
    N --> S[GpuSample: UUID, idade, qualidade]
    S --> P[ThermalPolicy.evaluate]
    C[relogio no argumento] --> P
    P --> Dc[Decision: admit, reduce, stop, motivos]
  end
  Dc -.->|futuro, GS-04| A[Arbitro de GPU]
```

## Sequência de uma leitura

```mermaid
sequenceDiagram
  participant Q as chamador
  participant S as NvmlSource
  participant L as nvml.dll
  participant P as ThermalPolicy
  Q->>S: read(now_ns)
  S->>L: nvmlInit_v2, GetUUID, GetTemperature, GetMemoryInfo
  L-->>S: valores ou status de erro
  S-->>Q: GpuSample (INVALID se algo essencial falhou)
  Q->>P: evaluate(sample, now_ns)
  P-->>Q: Decision (fail-closed se amostra ausente, velha ou de outra GPU)
```

## Estados da política

```mermaid
stateDiagram-v2
  [*] --> NORMAL
  NORMAL --> ALERT: >= 75 C
  ALERT --> NO_INCREASE: >= 78 C
  NORMAL --> NO_INCREASE: >= 78 C
  NO_INCREASE --> BLOCKED: >= 82 C
  NO_INCREASE --> RECOVERING: < 78 C
  BLOCKED --> RECOVERING: < 82 C
  RECOVERING --> NORMAL: <= 70 C por 120 s continuos
  BLOCKED --> LATCHED: segundo bloqueio
  LATCHED --> NORMAL: reset() explicito
  NORMAL --> TELEMETRY_BLOCKED: amostra ausente, velha ou invalida
  TELEMETRY_BLOCKED --> NORMAL: amostra valida e sem incidente
```

## Contratos

- `GpuSample` imutável: `uuid`, `taken_ns` (relógio monotônico), `source`, `quality`, e métricas opcionais. `None` = indisponível.
- `Decision`: `state`, `admit_new_heavy`, `request_reduce`, `request_stop`, `reasons` (`GPU_THERMAL_HOLD`, `GPU_TELEMETRY_UNAVAILABLE`) e `detail`.
- `NvmlSource.read` não levanta exceção: falha vira amostra `INVALID` com o motivo.

## Rastreabilidade

| Requisito | Símbolo | Teste |
|---|---|---|
| GPU-R02 métrica ausente não é zero; UUID | `GpuSample`, `NvmlSource._sample`, `grade` | `test_unsupported_optional_metrics_are_none_never_zero`, `test_implausible_temperatures_are_invalid`, `test_inconsistent_vram_is_invalid` |
| GPU-R02 identidade por UUID | `NvmlSource._pick` | `test_picks_the_expected_gpu_among_several_by_uuid_not_by_index`, `test_several_gpus_without_an_expected_uuid_is_ambiguous`, `test_wrong_uuid_is_not_found_and_blocks` |
| GPU-R03 stale 6 s, fail-closed | `ThermalPolicy._telemetry_problem` | `test_stale_sample_blocks_even_when_cool`, `test_missing_sample_blocks`, `test_invalid_sample_blocks`, `test_nan_temperature_blocks`, `test_swapped_uuid_blocks` |
| GPU-R04 75/78/82 | `ThermalPolicy.evaluate` | `test_thresholds_are_applied_exactly`, `test_78_stops_new_work_and_asks_to_reduce`, `test_82_blocks_and_asks_for_a_safe_stop` |
| GPU-R05 retomada 70 C por 120 s, sem loop | `ThermalPolicy._cooling`, `reset` | `test_resume_needs_120_continuous_seconds_at_or_below_70`, `test_a_bump_above_70_restarts_the_cool_count`, `test_telemetry_gap_during_cooldown_restarts_the_count`, `test_repeated_blocking_latches_until_explicit_reset` |
| GPU-R16 sem escrita no hardware | módulo `nvml.py` | `test_the_nvml_module_never_writes_to_the_hardware` |
| Host real, só leitura | `NvmlSource`, `NvmlLibrary` | `test_real_driver_read_is_read_only_and_sane` (somente Windows) |

Verificação adicional (mutação): remover a checagem de amostra velha derruba `test_stale_sample_blocks_even_when_cool`; remover o travamento derruba `test_repeated_blocking_latches_until_explicit_reset`.

## Evidência de uma leitura real (30/11, somente leitura)

`NVIDIA GeForce RTX 5080`, UUID `GPU-5cc36d95-d8ae-f49b-631a-67fe4ee8392b`, 56 °C, 127,6 W de 360 W, ventoinha 35 %, VRAM 10317 de 16303 MiB, qualidade `VALID`; hotspot e temperatura da memória `null`. Política: `NORMAL`, admissão aberta. Medida do host, não prova de segurança.

## Limites conhecidos

- **Sem consumidor.** Não há árbitro, lease, fencing, watchdog nem perfil Eco/Gaming (GS-04, M2).
- Hotspot, temperatura da memória e processos por GPU não são lidos (ver ADR 0003).
- Windows nativo. WSL2 e a identidade da GPU dentro do WSL2 não foram validados (GS-01).
- Os limites térmicos são os iniciais da SPEC e ainda não foram calibrados com medição em carga.

## Rollback

Apagar `src/agent_runtime/gpu/` e `tests/test_gpu_*.py`. Nenhum outro módulo os importa.
