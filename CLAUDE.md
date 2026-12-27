# agent-runtime — instruções para agentes

Runtime durável de agentes do Plan2Space (EventStore, outbox, workers, adapters de CLI, árbitro de GPU, `local_gate`). Visão geral em `README.md`.

## Comandos (venv do próprio checkout; ver `CONTRIBUTING.md`)
```
uv venv --seed .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"     # Linux/macOS: .venv/bin/python
.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider
```
Uma suíte por vez (os testes de instalação levam uns 13 min). Em worktree, cada uma tem seu venv: um `-e` de outro checkout faz os testes exercitarem código velho.

## Regras
- Não depende de `sketchup-mcp` (geometria) nem de `agent-bar` (UI).
- Consumidores falam com o runtime por contratos versionados (`src/agent_runtime/contracts.py`, `docs/contracts/`).
- Um único armazenamento autoritativo por fila.
- Risco por arquivo está em `src/agent_runtime/approval.py`: contratos, EventStore, gates e permissões são HIGH.
- GPU: segue a SPEC `P2S-GPU-RESOURCE-SAFETY-001` (engineering-specs); teste não carrega modelo.
- Não altere permissões, proteção de branch ou política de aprovação sem autorização.

## Validação e fluxo
- GitHub Actions desligado: testes no SHA exato, `p2s/local-gate` (`scripts/local_gate.py`) e revisão independente antes do merge.
- Branch curta a partir de `main` e PR. HIGH só com `APROVADO HIGH <sha40>` do dono.
- SPECs em `Plan2Space/engineering-specs`, citadas por SHA.
- Skills: `Plan2Space/claude-engineering-skills` `v0.9.3` (`3f93ccb001d4609527587ddfa1a716ca5a09b38c`); registre skill e SHA na evidência.
