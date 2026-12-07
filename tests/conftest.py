"""Guarda de isolamento do ambiente de testes.

Vários testes (servidor MCP, instalação) importam `agent_runtime` em SUBPROCESSOS, que não herdam o
`pythonpath = ["src"]` do pytest. Se o interpretador tiver um editable install apontando para OUTRO
checkout (típico de worktrees), esses subprocessos testam código velho e falham de forma enganosa.
Em vez de depender de PYTHONPATH manual, a sessão aborta cedo, dizendo como corrigir.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = (REPO / "src").resolve()


def subprocess_runtime_file(python: str = sys.executable) -> Path:
    """Onde um subprocesso LIMPO (sem PYTHONPATH) acha `agent_runtime`."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([python, "-c", "import agent_runtime;print(agent_runtime.__file__)"],
                         cwd=REPO, env=env, capture_output=True, text=True, check=True)
    return Path(out.stdout.strip()).resolve()


def pytest_configure(config: pytest.Config) -> None:
    found = subprocess_runtime_file()
    if SRC not in found.parents:
        pytest.exit(
            f"Ambiente de testes NÃO isolado: um subprocesso importa agent_runtime de {found}, "
            f"não de {SRC}.\nCrie o venv deste checkout:  uv venv --seed .venv && "
            f"uv pip install --python .venv/Scripts/python.exe -e \".[dev]\"  (ver CONTRIBUTING.md).",
            returncode=4,
        )
