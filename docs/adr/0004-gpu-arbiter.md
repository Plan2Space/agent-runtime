# ADR 0004: Árbitro único de GPU com lease, fencing e falha fechada

**Status:** proposta (2026-11-30), risco **HIGH**: é a peça que decide se um trabalho pesado começa. Depende de [ADR 0003](0003-gpu-telemetry-and-thermal-policy.md) (PR agent-runtime#94, já corrigido após a revisão independente). Não é mergeada sem revisão independente no HEAD exato.
**Origem:** P2S-GPU-RESOURCE-SAFETY-001 (engineering-specs `bfae6d10fcbe5439ff486c92850b0ddecc5a074b`, PROPOSED / HIGH), GPU-R01, R03 a R09, R11, R14. A SPEC prevê esta ADR na fase 3 (GS-03); ela é antecipada por pedido expresso do proprietário e fica marcada como proposta até a fase aprovar.

## Contexto

Ollama, um futuro provider NVIDIA NIM e o V-Ray GPU disputam VRAM e energia sem coordenação. A única proteção hoje é `MIN_FREE_VRAM_MIB` no gate local. A SPEC rejeita limites independentes em cada app (corrida) e um controlador externo novo (duplica o dono), e pede um árbitro no runtime.

## Decisão

1. `GpuArbiter` em `agent_runtime.gpu.arbiter`, **um por GPU física, identificada por UUID**. Estado num arquivo SQLite próprio; cada decisão roda em `BEGIN IMMEDIATE`, então é atômica entre processos.
2. Uma carga pesada por GPU. Admissão exige, na ordem: perfil que admite → telemetria válida e fresca e política térmica aberta (ADR 0003) → sem lease vivo → sem OOM em resfriamento → sem carga externa acima do limite do perfil → pico de VRAM **provado** (ou benchmark isolado) → cabe depois de 2 GiB de reserva e da margem do perfil. Qualquer falha é recusa tipada com motivo versionado: `GPU_WAIT`, `GPU_THERMAL_HOLD`, `GPU_TELEMETRY_UNAVAILABLE`, `GPU_MEMORY_PRESSURE`, `GPU_EXTERNAL_BUSY`, `GPU_LEASE_LOST`.
3. **Monitor e watchdog (GPU-R03).** O resfriamento só conta como contínuo com amostras a no máximo 6 s uma da outra, e pedidos isolados não chegam nessa cadência. Por isso existe `GpuMonitor` (`gpu/monitor.py`): bate `tick()` a cada 2 s, em thread ao lado do executor ou em processo próprio (`python -m agent_runtime.gpu.monitor --db ...`), e cada batida lê a GPU, avalia a política térmica, persiste as travas e carimba o relógio do watchdog. **Sem batida há mais de 10 s o árbitro recusa trabalho novo** (`GPU_TELEMETRY_UNAVAILABLE`): um monitor morto fecha o portão, nunca o deixa aberto. Um relógio que voltou (reboot) também não conta como batida fresca.
3b. **Lease com fencing token que só cresce** (guardado numa tabela à parte, sobrevive a release e a expiração). `validate` é a checagem que o trabalhador faz antes de carregar modelo ou abrir render; um trabalhador com token velho é recusado.
4. **Lease expirado não é reutilizado por expirar.** Se o processo dono ainda está vivo, a GPU continua bloqueada (`GPU_LEASE_LOST` para o dono antigo). Se o processo morreu, o lease é recuperado. A checagem de processo vivo **nunca** sinaliza o processo: no Windows `os.kill(pid, 0)` mataria o processo, então usa-se `OpenProcess` com direito de consulta (`gpu/procs.py`).
5. O relógio é lido **depois** da amostra: uma leitura do driver que trava 10 s chega com 10 s de idade, não com idade zero. As travas da política térmica (ADR 0003) ficam **persistidas** junto do lease: um segundo processo ou um restart parte do mesmo estado. Relógio que anda para trás (reboot) mantém a restrição e reinicia a contagem de resfriamento.
5b. **Lease que termina não libera a GPU: ela fica em HOLD.** O pid do lease é o do invólucro; quem ocupa a GPU é o Ollama ou o SketchUp, que podem continuar rodando. Por isso, ao soltar o lease (`release`) ou ao recuperar o de um dono morto (`_decide`, `reconcile`), a GPU entra em `gpu_hold` com a VRAM de antes do trabalho. Enquanto a VRAM em uso não voltar a esse valor (mais 512 MiB), todo pedido é recusado com `GPU_MEMORY_PRESSURE`. Uma medição que falha mantém o hold. Saída explícita do dono: `clear_hold()`.
5c. **Um arquivo, uma GPU.** O arquivo do árbitro grava o UUID da GPU na primeira leitura válida; amostra de outra GPU é recusada (`identity mismatch`) e abrir o arquivo para outro UUID é erro. O estado térmico, portanto, é por GPU: uma GPU B fria não destranca a GPU A quente.
5d. **Estado ilegível fecha.** Só a **ausência** do registro térmico num arquivo novo vale como limpo. JSON inválido, `{}`, `null`, campo faltando ou tipo errado travam a política (`fail_closed`) até `reset_thermal_latch()` e os 120 s de resfriamento.
5e. **Identidade de boot.** O registro térmico e os leases guardam a hora de boot (derivada de `GetTickCount64`, ou `/proc/stat` no Linux). Outro boot: os leases e holds do boot anterior são descartados (o token de fencing continua crescendo), o OOM é limitado a 30 min, e a contagem de resfriamento recomeça, **qualquer que seja o uptime novo**. A contagem também só vale se o estado foi salvo há no máximo 6 s.
5f. **Entradas que não admitem por omissão.** Utilização da GPU desconhecida recusa (`GPU_EXTERNAL_BUSY`), `reserve_mib`, `lease_s` e afins precisam ser finitos, `vram_mib` finito e positivo, `pid` entre 1 e 2**32-1. `isolated_benchmark` só dispensa a prova de pico até 4 GiB.
5g. **A leitura da NVML nunca acontece dentro da transação.** Um driver travado não segura o banco; a amostra mantém a hora em que a leitura COMEÇOU.
5h. **`pid_alive` falha para o lado seguro**: só "pid inexistente" (erro 87) vale como morto; falta de memória ou de recursos lê como vivo. Pids fora de 1 a 2**32-1 são mortos.
6. Perfis ECO (padrão), BALANCED, PERFORMANCE e GAMING mudam **margem de VRAM e o limite de carga externa**, nunca um limite térmico. GAMING recusa tudo e `advise` pede ao dono do lease que termine ou pare num ponto seguro. Um perfil ilegível vira GAMING (fecha).
7. OOM: `report_oom` abre um resfriamento de 30 s, dobrando até 30 min, por carga de trabalho; sem retry storm. Uma execução bem-sucedida chama `clear_oom`.
8. `advise(lease)` devolve o que o trabalho deve fazer agora (reduzir, parar, ou "lease perdido"). **O árbitro não encerra, suspende nem sinaliza processo algum**; o dono honra o pedido no próximo ponto seguro.
9. `release` confere se a VRAM voltou (`vram_recovered` verdadeiro, falso ou `None` se não mediu); nunca presume.
10. `gpu_slot` (`gpu/slot.py`) é o uso previsto: pede, mantém o heartbeat, solta sempre. A recusa vira exceção e o chamador **mantém o job esperando na fila que já existe**; nada aqui escala para outro provider (GPU-R11).
11. `routing_free_vram_mib()` alimenta `Resources.free_vram_mib` do Task Router: zero quando a telemetria falha, o perfil é GAMING, há lease ou a carga externa está alta.
12. Eventos saem por um callback (`GPU_LEASE_GRANTED`, `GPU_ADMISSION_REFUSED`, `GPU_LEASE_RECLAIMED`, `GPU_LEASE_RELEASED`, `GPU_LEASE_LOST`, `GPU_OOM_RECORDED`, `GPU_PROFILE_CHANGED`, `GPU_THERMAL_LATCH_RESET`). Ligá-los ao EventStore é uma mudança aditiva de contrato e fica para o PR de integração (M3).

12b. **Observação da fila (aditivo, só leitura).** `peek()` abre o arquivo `mode=ro` e nunca lê a GPU nem escreve; o evento `GPU_QUEUE_WAIT_ENDED` carrega a espera medida e o `QueueSpanSink` a grava como `span/1.0` (`queue_wait`). Nenhuma decisão de admissão depende disso.
12c. **Vencimento da lease no `peek()` (aditivo).** A lease lida traz `expires_in_s` (negativo depois do prazo) e `expired` (`agora >= expires_ns`, o mesmo teste do árbitro). Sem isso, uma lease cujo dono parou de renovar aparecia como ocupação atual até a próxima chamada que escreve. Vencida não quer dizer livre (decisão 4: lease expirado não é reutilizado por expirar), e o `peek()` continua sem limpar nem reconciliar.
12d. **Leitura sem construir o árbitro (aditivo, agent-bar#312).** `peek_file(caminho, relógio)` é função de módulo em `agent_runtime.gpu.arbiter` e passa a ser a única implementação das consultas; `peek()` delega a ela. O construtor do `GpuArbiter` cria a pasta e grava o schema, então um consumidor somente leitura (a Agent Bar) não pode construí-lo só para olhar, e vinha mantendo uma cópia das consultas. A função fica no módulo do schema porque as consultas mudam junto com ele, e um módulo à parte não deixaria o import mais leve: o `__init__` do pacote já importa `arbiter`. Esse import não carrega `nvml`, `ctypes` nem o EventStore. Arquivo ou pasta ausente é `available: false` com o motivo, e nada é criado.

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
- ⚠️ O pid reutilizado por outro programa mantém o lease vivo até o dono soltar ou o hold ser limpo; guardar a hora de criação do processo fica para o M3.
- ⚠️ Dois arquivos de árbitro para a mesma GPU desfazem o "um só": o caminho do arquivo precisa ser fixo, e quem chama (M3) é responsável por isso.
- ⚠️ Mitigação operacional, não garantia contra defeito físico.

## Rollback

Parar de chamar `gpu_slot` no executor (M3) devolve o comportamento anterior; o pacote pode ser removido sem tocar outro módulo. Nunca voltar a executar sem controle: desligar a admissão e manter o monitoramento.
