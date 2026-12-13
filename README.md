# agent-runtime

> **Conhecimento compartilhado:** skills reutilizáveis e contratos entre repositórios ficam em
> `Plan2Space/claude-engineering-skills`; SPECs e contratos internos do runtime permanecem aqui.
> Ver `CLAUDE.md` e `AGENTS.md` para a referência versionada e os próximos passos.

Runtime durável de agentes do Plan2Space: EventStore, outbox transacional, workers,
adapters de CLI (Claude Code; Codex aposentado em 2026-12-11, ADR 0005), supervisor,
integração com GitHub, agendamento, idempotência e recuperação.

## Fronteiras

- Não depende de `sketchup-mcp` (geometria, SketchUp, móveis) nem de `agent-bar` (UI).
- Os consumidores falam com o runtime por **contratos versionados** (`src/agent_runtime/contracts.py`).
- Um único armazenamento autoritativo por fila. Nada de duas fontes de verdade em paralelo.

## Origem

Extraído na reorganização FP-062:

- SPEC: https://github.com/Plan2Space/sketchup-mcp/issues/676
- Epic: https://github.com/Plan2Space/sketchup-mcp/issues/675
- Matriz PR → issue: [docs/migration/pr-issue-matrix.md](docs/migration/pr-issue-matrix.md)
- Decisão de estratégia: [docs/adr/0001-extraction-strategy.md](docs/adr/0001-extraction-strategy.md)
- Pedido de design estruturado (`design_request/1.x`): [docs/design-request.md](docs/design-request.md)
- Roteamento Local First: [docs/local-first-routing.md](docs/local-first-routing.md); estratégia `DETERMINISTIC_ONLY` e autorização por pedido: [docs/deterministic-only.md](docs/deterministic-only.md) e [ADR 0002](docs/adr/0002-deterministic-only-strategy.md)

## Desenvolvimento

```powershell
python -m pip install -e ".[dev]"
python -m pytest
```

GitHub Actions está desligado (2026-12-05). Validação = testes locais no SHA exato (Python 3.11 e 3.12) via `scripts/local_gate.py` (publica `p2s/local-gate` no SHA) + revisão independente antes do merge; `.github/workflows/ci.yml` fica só como receita.
