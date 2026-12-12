"""Guarda de isolamento do ambiente de testes.

Varios testes (servidor MCP, instalacao) importam `agent_runtime` em SUBPROCESSOS, que nao herdam o
`pythonpath = ["src"]` do pytest. Se o interpretador tiver `agent_runtime` instalado a partir de OUTRO checkout
(tipico de worktrees), esses subprocessos testam codigo velho e falham de forma enganosa. Em vez de depender de
PYTHONPATH manual, a sessao aborta cedo e diz como corrigir.

Nao instalado = permitido (o passo `tests/install` do CI roda num venv so com as dependencias de verificacao).
So aborta quando o pacote E ACHADO fora deste checkout.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = (REPO / "src").resolve()


def subprocess_runtime_file(python: str = sys.executable) -> Path | None:
    """Onde um subprocesso LIMPO (sem PYTHONPATH) acha `agent_runtime`; None se nao estiver instalado."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([python, "-c", "import agent_runtime;print(agent_runtime.__file__)"],
                         cwd=REPO, env=env, capture_output=True, text=True, check=False)
    return Path(out.stdout.strip()).resolve() if out.returncode == 0 and out.stdout.strip() else None


def foreign_checkout(found: Path | None) -> bool:
    return found is not None and SRC not in found.parents


def pytest_configure(config: pytest.Config) -> None:
    found = subprocess_runtime_file()
    if foreign_checkout(found):
        pytest.exit(
            f"Ambiente de testes NAO isolado: um subprocesso importa agent_runtime de {found}, nao de {SRC}.\n"
            "Crie um venv deste checkout com instalacao EDITAVEL: uv venv --seed .venv ; "
            "uv pip install --python <venv>/python -e .[dev]  (ver CONTRIBUTING.md).",
            returncode=4,
        )


@pytest.fixture
def declared_peaks_count(monkeypatch):
    """For tests of OTHER arbiter rules, which need a lease above the isolated cap without running three probes:
    ``peak_proven=True`` stands in for a recorded proof. The admission rule itself is tested without this, in
    test_gpu_proof_admission.py."""
    from agent_runtime.gpu import GpuArbiter
    monkeypatch.setattr(GpuArbiter, "_covered", staticmethod(lambda known, declared: known is not None or declared))
