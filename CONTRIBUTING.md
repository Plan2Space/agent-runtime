# Contribuindo

## Rodar a suíte (obrigatório: venv do PRÓPRIO checkout)

O `pythonpath = ["src"]` do pytest vale só para o processo do pytest. Testes que abrem subprocessos
(servidor MCP, instalação por wheel) usam o `agent_runtime` que o interpretador enxerga. Um venv com
editable install de OUTRO checkout (comum com `git worktree`) faz esses testes exercitarem código velho:
foi a causa das 8 falhas/erros (`agent_runtime.agents` ausente, `No module named pip`) vistas em 2026-12-06,
idênticas na base.

Em cada checkout/worktree:

```
uv venv --seed .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider
```

`--seed` instala o `pip` (o teste de instalação monta uma wheel com `python -m pip wheel`).
`tests/conftest.py` aborta a sessão (código 4) se um subprocesso limpo não importar `agent_runtime`
deste checkout; não corrija com `PYTHONPATH` manual. Em worktrees, aponte `TMP`/`TEMP` para o disco E:.
Uma suíte por vez (os testes de instalação levam ~13 min).

A instalação precisa ser **editável** (`-e`): uma wheel em site-packages também é recusada pela guarda, porque os
subprocessos testariam o pacote instalado e não o checkout. Se `agent_runtime` não estiver instalado (passo
`tests/install` do CI), a guarda não aborta.

No Linux/macOS use `.venv/bin/python` no lugar de `.venv/Scripts/python.exe`.
