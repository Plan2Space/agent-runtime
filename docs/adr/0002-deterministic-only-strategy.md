# ADR 0002: Estratégia `DETERMINISTIC_ONLY` e autorização externa por pedido

**Status:** proposta (2026-11-29). Muda contrato de roteamento: segue a política de risco do repositório e não é mergeada sem a aprovação aplicável.
**Origem:** P2S-STUDIO-CHAT-FIRST-001 §5.1, decisões do mantenedor de 2026-11-28. **Estende:** P2S-LOCAL-FIRST-EXECUTION-001.

## Contexto

O Task Router já põe o executor determinístico à frente em todas as estratégias, mas nenhuma estratégia garante que
**nenhum** modelo seja iniciado. O Chat do produto precisa pedir operações do motor sem LLM e provar isso. Além disso,
`cloud_authorized`, orçamento e `auto_escalation` podiam ficar guardados em configuração global ou de projeto.

## Decisão

1. Novo valor `DETERMINISTIC_ONLY` em `Policy.strategy`. Só receita disponível para o tipo de tarefa é candidata.
   Sem receita: recusa tipada (`DETERMINISTIC_CAPABILITY_UNAVAILABLE`), sem fallback para local nem nuvem.
2. `EXTERNAL_ALLOWED` **não** vira estratégia: é a autorização `cloud_authorized` + `cloud_token_budget` + (sob
   `LOCAL_FIRST`) `auto_escalation`, e não equivale a `CLOUD_FIRST`.
3. `resolve_request_policy` faz esses três campos valerem **por pedido**; global e projeto nunca os fornecem.
4. Mesmo roteador e mesmos fatos do EventStore; acréscimos só aditivos (`refusal`, `reason`, `TOKENS_CONSUMED` com
   `inference_calls`).

## Alternativas descartadas

- Segundo roteador ou "modo" fora do `routing.py`: duplica a política.
- Reaproveitar `LOCAL_ONLY` com lista vazia de modelos: não impede candidato local e não dá recusa tipada.
- Persistir a autorização no projeto: contradiz o opt-in por pedido.

## Consequências

- ✅ Prova de zero inferência no registro e nos testes; a falha fecha, não escala.
- ⚠️ `inference_calls` é declarado pelo executor; não há instrumentação de rede (ver limitações em
  [deterministic-only.md](../deterministic-only.md)).
- ⚠️ Chamadores que guardam autorização em configuração devem migrar para `resolve_request_policy` nos caminhos de pedido.

## Rollback

Reverter o commit; nenhum dado migra.
