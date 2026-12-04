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
  BLOCKED --> LATCHED: segundo bloqueio em 1 h
  LATCHED --> RECOVERING: reset() explicito
  RECOVERING --> NORMAL: 120 s continuos servidos
  NORMAL --> TELEMETRY_BLOCKED: amostra ausente, velha ou invalida
  TELEMETRY_BLOCKED --> NORMAL: amostra valida e sem incidente
```

## Contratos

- `GpuSample` imutável: `uuid`, `taken_ns` (relógio monotônico), `source`, `quality`, e métricas opcionais. `None` = indisponível.
- `Decision`: `state`, `admit_new_heavy`, `request_reduce`, `request_stop`, `reasons` (`GPU_THERMAL_HOLD`, `GPU_TELEMETRY_UNAVAILABLE`) e `detail`.
- `NvmlSource.read` não levanta exceção: falha vira amostra `INVALID` com o motivo.
- `quality`: `PARTIAL` (falta só utilização, potência, limite ou ventoinha) **admite**, porque a decisão repousa em identidade, temperatura e memória; `INVALID` bloqueia. A política **não confia no rótulo**: confere a temperatura sozinha (finita, entre 0 e 125 °C).
- Continuidade: os 120 s de resfriamento exigem amostras com no máximo 6 s entre uma e outra; qualquer buraco maior reinicia a contagem.
- Perder o sensor **não retira** um pedido que já estava de pé: se a última leitura boa pedia reduzir ou parar, as decisões seguintes continuam pedindo até uma leitura boa dizer o contrário.
- O pedido de parada tem histerese (liga em 82 °C, só desliga abaixo de 80 °C), e uma amostra perdida ou uma oscilação dentro do mesmo incidente não conta como segundo incidente. Dois bloqueios dentro de 1 h travam até `reset()`; o `reset()` **não** pula o resfriamento de 120 s.
- A biblioteca é carregada por **caminho absoluto** (`System32
vml.dll` ou NVSMI), nunca por nome; sem a DLL num desses lugares, a fonte fica indisponível.

## Rastreabilidade

| Requisito | Símbolo | Teste |
|---|---|---|
| GPU-R02 métrica ausente não é zero; UUID | `GpuSample`, `NvmlSource._sample`, `grade` | `test_unsupported_optional_metrics_are_none_never_zero`, `test_implausible_temperatures_are_invalid`, `test_inconsistent_vram_is_invalid` |
| GPU-R02 identidade por UUID | `NvmlSource._pick` | `test_picks_the_expected_gpu_among_several_by_uuid_not_by_index`, `test_several_gpus_without_an_expected_uuid_is_ambiguous`, `test_wrong_uuid_is_not_found_and_blocks` |
| GPU-R03 stale 6 s, fail-closed | `ThermalPolicy._telemetry_problem` | `test_stale_sample_blocks_even_when_cool`, `test_missing_sample_blocks`, `test_invalid_sample_blocks`, `test_nan_temperature_blocks`, `test_swapped_uuid_blocks` |
| GPU-R04 75/78/82 | `ThermalPolicy.evaluate` | `test_thresholds_are_applied_exactly`, `test_78_stops_new_work_and_asks_to_reduce`, `test_82_blocks_and_asks_for_a_safe_stop` |
| GPU-R05 retomada 70 C por 120 s, sem loop | `ThermalPolicy._cooling`, `reset` | `test_resume_needs_120_continuous_seconds_at_or_below_70`, `test_a_bump_above_70_restarts_the_cool_count`, `test_telemetry_gap_during_cooldown_restarts_the_count`, `test_repeated_blocking_latches_until_explicit_reset` |
| GPU-R16 sem escrita no hardware | `ALLOWED_FUNCTIONS`, `NvmlLibrary._call` | `test_the_allowlist_holds_only_read_functions`, `test_no_nvml_name_in_the_module_source_escapes_the_allowlist` (varre a árvore sintática), `test_call_refuses_any_function_off_the_allowlist` |
| Conversões do ctypes | `NvmlLibrary` | `test_the_ctypes_layer_converts_every_unit_and_field_correctly`, `test_every_nonzero_nvml_status_is_an_error_not_swallowed`, `test_a_driver_reset_makes_the_next_read_start_a_new_session` |
| Revisão do #94 (5 MUSTs) | `ThermalPolicy` | `test_two_fresh_samples_120_s_apart_with_nothing_between_do_not_reopen`, `test_losing_the_sensor_keeps_the_standing_request`, `test_partial_quality_is_enough_to_admit_because_the_decision_rests_on_temperature_and_memory`, `test_the_quality_label_is_not_trusted_for_the_temperature`, `test_reset_does_not_open_the_gate_before_the_cool_down_is_served` |
| Host real, só leitura | `NvmlSource`, `NvmlLibrary` | `test_real_driver_read_is_read_only_and_sane` (somente Windows) |

Verificação por mutação (`E:\Claude\datauns\p2s-gpu-safety\mutate.py`): **34 de 35** mutantes mortos. O que sobrevive é equivalente: tirar `isfinite` da checagem de temperatura não muda nada, porque NaN e infinito já falham no intervalo 0 a 125 °C.

## Evidência de uma leitura real (30/11, somente leitura)

`NVIDIA GeForce RTX 5080`, UUID `GPU-5cc3…` (truncado: o repositório é público), 56 °C, 127,6 W de 360 W, ventoinha 35 %, VRAM 10317 de 16303 MiB, qualidade `VALID`; hotspot e temperatura da memória `null`. Política: `NORMAL`, admissão aberta. Medida do host, não prova de segurança.

## Limites conhecidos

- **Sem consumidor.** Não há árbitro, lease, fencing, watchdog nem perfil Eco/Gaming (GS-04, M2).
- Hotspot, temperatura da memória e processos por GPU não são lidos (ver ADR 0003).
- Windows nativo. WSL2 e a identidade da GPU dentro do WSL2 não foram validados (GS-01).
- Os limites térmicos são os iniciais da SPEC e ainda não foram calibrados com medição em carga.

## Rollback

Apagar `src/agent_runtime/gpu/` e `tests/test_gpu_*.py`. Nenhum outro módulo os importa.
