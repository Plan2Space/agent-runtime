# ADR 0003: Telemetria NVML somente leitura e política térmica pura

**Status:** proposta (2026-11-30). Não decide admissão nem muda contrato de execução; o risco é o de código novo sem consumidor, mas o pacote toca a segurança da GPU, então segue a política de risco do repositório e a revisão independente.
**Origem:** P2S-GPU-RESOURCE-SAFETY-001 (engineering-specs `bfae6d10fcbe5439ff486c92850b0ddecc5a074b`, PROPOSED / HIGH), GPU-R02 a GPU-R05 e GPU-R16. **Não substitui** a ADR do árbitro (GS-03, fase 3), que ainda não existe.

## Contexto

Hoje o runtime lê a GPU por `nvidia-smi` (`agents/resources.py`, `local_gate.py`): só VRAM usada e utilização, sem temperatura, sem UUID e sem noção de amostra velha. A única proteção de VRAM é `MIN_FREE_VRAM_MIB` no gate local. A SPEC pede telemetria confiável e uma política térmica que falhe fechada, antes de qualquer árbitro.

## Decisão

1. Pacote `agent_runtime.gpu` com três peças separadas: **modelo da amostra** (`telemetry.py`), **leitor NVML** (`nvml.py`) e **política térmica pura** (`policy.py`), mais uma fonte roteirizada para testes (`fake.py`).
2. NVML por `ctypes` sobre `nvml.dll`, sem `pynvml`: o runtime tem `dependencies = []`. A DLL é carregada por **caminho absoluto**. O `_call` só aceita as 11 funções de uma allowlist de leitura (`nvmlInit_v2`, `nvmlDeviceGet*`); um teste percorre a árvore sintática do módulo e falha se qualquer string, atributo ou `getattr` nomear uma função fora dela.
3. A GPU é identificada por **UUID** (o ADR e a doc não publicam o UUID do host: o repositório é público). Sem UUID esperado, só se aceita um único dispositivo; com vários, a identidade é ambígua e a amostra é inválida.
4. Métrica que não pôde ser lida é `None`, nunca zero. `quality` é `VALID`, `PARTIAL` (só falta utilização, potência, limite ou ventoinha: **admite**, porque a decisão repousa em identidade, temperatura e memória) ou `INVALID` (falta identidade, temperatura ou VRAM, ou valor implausível). A política não confia no rótulo e confere a temperatura sozinha.
5. `ThermalPolicy.evaluate(amostra, now_ns)` é função do tempo recebido por argumento: replay de 74/75/78/82 °C sem GPU e sem `sleep`. Falha fechada para amostra ausente, inválida, velha (> 6 s) ou de outra GPU.
6. Limites iniciais da SPEC: alerta 75 °C, sem aumento 78 °C, bloqueio 82 °C, retomada com ≤ 70 °C por 120 s **contínuos** (nenhum buraco maior que 6 s entre amostras; falha de telemetria reinicia a contagem). Perder o sensor não retira um pedido de reduzir ou parar que já estava de pé. O pedido de parada tem histerese de 2 °C, e uma amostra perdida ou oscilação no mesmo incidente não conta como outro. Dois bloqueios em 1 h travam até `reset()` explícito, e o `reset()` não pula o resfriamento.
7. **Nada nesta mudança está ligado a executor, fila, Ollama ou V-Ray.** O árbitro (GS-04) é quem vai consumir `Decision`.

## Alternativas descartadas

- `pynvml`/`nvidia-ml-py`: dependência nova num runtime sem dependências.
- Estender `resources.py` (`nvidia-smi`): sem UUID, sem temperatura, processo filho a cada amostra, sem qualidade da leitura.
- Política dentro do leitor: não permite replay nem teste sem hardware.
- Estimar temperatura quando falta leitura: contraria GPU-R02.

## Consequências

- ✅ Replay determinístico dos limites; leitura real do host em um teste que só roda no Windows e é somente leitura.
- ✅ Nenhuma carga, rede ou processo novo.
- ⚠️ Hotspot, temperatura da memória e lista de processos **não** são lidos: o NVML do driver de consumidor não os expõe pela API básica, e a memória por processo vem `N/A` sob WDDM. Ficam `None` até haver prova de suporte no host (GS-01).
- ⚠️ Os limites são conservadores e configuráveis, não limites do fabricante, e não provam ausência de falha física. Resultado simulado não conta como prova de segurança física (SPEC §5).
- ⚠️ Sem consumidor, a política ainda não protege nada: a proteção só passa a existir quando o árbitro a usar.

## Rollback

Remover o pacote `agent_runtime/gpu/` e os dois arquivos de teste. Nenhum outro módulo o importa.
