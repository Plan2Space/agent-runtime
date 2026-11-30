# ADR 0004: Árbitro único de GPU com lease, fencing e falha fechada

**Status:** proposta (2026-11-30), risco **HIGH**: é a peça que decide se um trabalho pesado começa. Depende de [ADR 0003](0003-gpu-telemetry-and-thermal-policy.md) (PR agent-runtime#94). Não é mergeada sem revisão independente no HEAD exato.
**Origem:** P2S-GPU-RESOURCE-SAFETY-001 (engineering-specs `bfae6d10fcbe5439ff486c92850b0ddecc5a074b`, PROPOSED / HIGH), GPU-R01, R03 a R09, R11, R14. A SPEC prevê esta ADR na fase 3 (GS-03); ela é antecipada por pedido expresso do proprietário e fica marcada como proposta até a fase aprovar.

## Contexto

Ollama, um futuro provider NVIDIA NIM e o V-Ray GPU disputam VRAM e energia sem coordenação. A única proteção hoje é `MIN_FREE_VRAM_MIB` no gate local. A SPEC rejeita limites independentes em cada app (corrida) e um controlador externo novo (duplica o dono), e pede um árbitro no runtime.

## Decisão

1. `GpuArbiter` em `agent_runtime.gpu.arbiter`, **um por GPU física, identificada por UUID**. Estado num arquivo SQLite próprio; cada decisão roda em `BEGIN IMMEDIATE`, então é atômica entre processos.
2. Uma carga pesada por GPU. Admissão exige, na ordem: perfil que admite → telemetria válida e fresca e política térmica aberta (ADR 0003) → sem lease vivo → sem OOM em resfriamento → sem carga externa acima do limite do perfil → pico de VRAM **provado** (ou benchmark isolado) → cabe depois de 2 GiB de reserva e da margem do perfil. Qualquer falha é recusa tipada com motivo versionado: `GPU_WAIT`, `GPU_THERMAL_HOLD`, `GPU_TELEMETRY_UNAVAILABLE`, `GPU_MEMORY_PRESSURE`, `GPU_EXTERNAL_BUSY`, `GPU_LEASE_LOST`.
3. **Lease com fencing token que só cresce** (guardado numa tabela à parte, sobrevive a release e a expiração). `validate` é a checagem que o trabalhador faz antes de carregar modelo ou abrir render; um trabalhador com token velho é recusado.
4. **Lease expirado não é reutilizado por expirar.** Se o processo dono ainda está vivo, a GPU continua bloqueada (`GPU_LEASE_LOST` para o dono antigo). Se o processo morreu, o lease é recuperado. A checagem de processo vivo **nunca** sinaliza o processo: no Windows `os.kill(pid, 0)` mataria o processo, então usa-se `OpenProcess` com direito de consulta (`gpu/procs.py`).
5. As travas da política térmica (ADR 0003) ficam **persistidas** junto do lease: um segundo processo ou um restart parte do mesmo estado. Relógio que anda para trás (reboot) mantém a restrição e reinicia a contagem de resfriamento.
6. Perfis ECO (padrão), BALANCED, PERFORMANCE e GAMING mudam **margem de VRAM e o limite de carga externa**, nunca um limite térmico. GAMING recusa tudo e `advise` pede ao dono do lease que termine ou pare num ponto seguro. Um perfil ilegível vira GAMING (fecha).
7. OOM: `report_oom` abre um resfriamento de 30 s, dobrando até 30 min, por carga de trabalho; sem retry storm. Uma execução bem-sucedida chama `clear_oom`.
8. `advise(lease)` devolve o que o trabalho deve fazer agora (reduzir, parar, ou "lease perdido"). **O árbitro não encerra, suspende nem sinaliza processo algum**; o dono honra o pedido no próximo ponto seguro.
9. `release` confere se a VRAM voltou (`vram_recovered` verdadeiro, falso ou `None` se não mediu); nunca presume.
10. `gpu_slot` (`gpu/slot.py`) é o uso previsto: pede, mantém o heartbeat, solta sempre. A recusa vira exceção e o chamador **mantém o job esperando na fila que já existe**; nada aqui escala para outro provider (GPU-R11).
11. `routing_free_vram_mib()` alimenta `Resources.free_vram_mib` do Task Router: zero quando a telemetria falha, o perfil é GAMING, há lease ou a carga externa está alta.
12. Eventos saem por um callback (`GPU_LEASE_GRANTED`, `GPU_ADMISSION_REFUSED`, `GPU_LEASE_RECLAIMED`, `GPU_LEASE_RELEASED`, `GPU_LEASE_LOST`, `GPU_OOM_RECORDED`, `GPU_PROFILE_CHANGED`, `GPU_THERMAL_LATCH_RESET`). Ligá-los ao EventStore é uma mudança aditiva de contrato e fica para o PR de integração (M3).

## Alternativas descartadas

- Lease no EventStore (`events.lease_*`): é fila de jobs; misturar com posse de hardware cria acoplamento e não dá fencing por GPU.
- Árbitro como serviço novo: segundo runtime e segunda fila, vetado pela SPEC.
- Matar o processo ao estourar a temperatura: pode corromper um SKP e atingir processo de terceiros; a SPEC exige cancelamento cooperativo.
- Reaproveitar o lease expirado "para não travar": é exatamente o risco de duas cargas na mesma GPU.

## Consequências

- ✅ Zero admissões simultâneas conflitantes sob corrida (teste com 8 threads); trabalhador obsoleto recusado; restart não reabre a GPU quente.
- ⚠️ **Sem consumidor ainda.** O executor local e a fila do agent-bar precisam chamar `gpu_slot` (M3); até lá, nada é protegido.
- ⚠️ Não vê chamadas diretas ao Ollama ou ao V-Ray feitas fora do runtime; a detecção é só pela carga externa e pela VRAM, nunca prova de proteção.
- ⚠️ Pico de VRAM por modelo ainda não foi medido: sem `peak_proven`, só entra como benchmark isolado.
- ⚠️ Mitigação operacional, não garantia contra defeito físico.

## Rollback

Parar de chamar `gpu_slot` no executor (M3) devolve o comportamento anterior; o pacote pode ser removido sem tocar outro módulo. Nunca voltar a executar sem controle: desligar a admissão e manter o monitoramento.
