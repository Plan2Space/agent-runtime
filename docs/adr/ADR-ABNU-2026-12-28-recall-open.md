# ADR-ABNU-2026-12-28-recall-open — porta de leitura da memória compartilhada

| Campo | Valor |
|---|---|
| PR | Plan2Space/agent-runtime#148 |
| Fase / microtarefa | 2 / porta `recall`/`open` só leitura (REC-01) |
| Risco | HIGH |
| Data | 2026-12-28 |

## O que foi feito

`recall` e `open` só leitura sobre conversas do app, notas de planta, SPECs em um ref local e catálogo de execuções.
Nada é copiado nem gravado nas fontes. O app ainda não chama a porta: nenhum comportamento muda para o usuário.
Regras: isolamento por projeto, `LOCAL_ONLY`/`TEST` sem nuvem, item com cara de segredo omitido inteiro, autorização de
nuvem por projeto (vazia por padrão). Contrato: `docs/contracts/knowledge-recall.md`.

## Por que foi aprovada

Aprovação antecipada do programa (owner, 28/12/2026). O owner **não** revisou esta PR individualmente.

- Motivo da mudança: GAP-01 (conversa nova não recupera o que já foi decidido).
- Gate: `p2s/local-gate`; SHA e resultado no comentário da PR.
- Revisão independente: agente separado, sem acesso a dado real. Um bloqueio no título dos registros, corrigido aqui
  com teste; entraram junto o perfil `TEST` e a conversa marcada somente local.
- Não executado: A/B da §12, uso pelo app instalado, medição de tempo sobre dados reais.

## Exceções que exigem pergunta prévia

| Exceção | Sim/Não |
|---|---|
| Dado real para nuvem ou repo público | Não |
| Apagar ou converter conversas reais | Não |
| Dinheiro, login ou afrouxar trava | Não |
| Carga nova de GPU sem medição | Não |

## O que o Claude deve revisar no futuro

| Ponto | Quando revisar (gatilho) | Como verificar |
|---|---|---|
| Tempo de busca (PERF-01, p95 <= 2 s): leitura e ordenação refeitas a cada chamada; com corpus sintético grande passa da meta | antes de ligar a busca automática no envio | medir 106 conversas e 10x; índice incremental se estourar |
| Resposta de nuvem que recebeu contexto local autorizado conta como nuvem (SEC-02, derivados) | antes da curadoria e das notas de continuidade | marcar derivado com a restrição da fonte |
| Autorização é por projeto; a SPEC pede projeto e provedor | ao criar a tela de autorização | o app monta `host.json` por provedor |
| Mesma pasta com e sem perfil vira dois projetos (isola a mais, não vaza) | ao mapear projetos e worktrees (MIG-02) | contagem do inventário do app |

## Como desfazer

`git revert` do merge. Não há migração nem dado gravado nas fontes; o registro de eventos pode ser apagado.
