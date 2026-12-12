# ADR 0005: Codex aposentado do escopo operacional

**Status:** aceita (2026-12-11).
**Origem:** decisão do proprietário de 2026-12-11 (Plan2Space Fase 1, §2 "Retirada do Codex"). Par no agent-bar:
ADR 0015 do `Plan2Space/agent-bar`.

## Contexto

`agent_identity.py` tratava Claude Code e Codex como os dois agentes de engenharia, com a mesma identidade e os
mesmos fatos no EventStore (`AGENT_SESSION_REGISTERED`, `TASK_OWNERSHIP_CLAIMED`). A Fase 1 tira o Codex do
escopo operacional: nenhuma sessão nova, fora da seleção e do roteamento. O roteador Local First
(`routing.py`) nunca teve executor Codex; não há o que tirar dele.

## Decisão

1. **Aposentado, não apagado.** `agent_identity` separa `ACTIVE_AGENTS` (`claude-code`) de `RETIRED_AGENTS`
   (`codex` → motivo). `AGENTS` continua sendo o conjunto de nomes que um fato gravado pode carregar.
2. **Sessão ou claim novos recusam com o motivo.** `AgentIdentity(agent="codex", ...)` levanta `AgentRetired`
   (subclasse de `ValueError`, então quem já tratava agente inválido continua fechando) com o motivo; nada é
   gravado. Nada é remapeado em silêncio para outro agente.
3. **Histórico preservado.** Os fatos que o Codex gravou continuam legíveis sem mudança de schema
   (`EVENT_TYPES` igual, `SCHEMA_VERSION` igual). `current_owner` lê um claim antigo do Codex como antes, e a
   tarefa mantém um dono só.
4. **Genérico.** Aposentar outro provedor é uma linha em `RETIRED_AGENTS`; não há ramo `if codex`.

## Consequências

- Uma tarefa cujo último fato é um claim antigo do Codex continua com esse dono: outra sessão recebe
  `OwnershipConflict`. Liberar exige um `TASK_OWNERSHIP_RELEASED` explícito (não há função de release hoje;
  fica como pendência se aparecer um caso real).
- `token_baseline` continua dizendo "Codex desconhecido, nunca zero" para o período antes da aposentadoria.
- Docs históricos (inventário S00-04, matriz de PRs, ADR 0001) não mudam: registram o que era verdade então.

## Adendo (2026-12-12): ler identidade de um fato antigo

O construtor de `AgentIdentity` recusa agente aposentado, então quem remontasse a identidade de um payload antigo
do Codex recebia `AgentRetired` ao **ler**. `AgentIdentity.from_recorded(payload)` remonta a identidade de um fato
gravado aceitando qualquer nome de `AGENTS` (aposentados incluídos); payload que não é mapa, campo faltando, campo
que não é texto ou vazio e nome desconhecido levantam `MalformedIdentity` (subclasse de `ValueError`).
É só para leitura: `register_session` e `claim_task` checam de novo o agente e recusam a identidade remontada de
um aposentado com `AgentRetired`, sem gravar nada.
