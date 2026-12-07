from __future__ import annotations

from pathlib import Path

from conftest import SRC, foreign_checkout


def test_a_runtime_found_in_another_checkout_is_foreign():
    assert foreign_checkout(Path("E:/outro/checkout/src/agent_runtime/__init__.py").resolve())


def test_a_runtime_found_in_this_checkout_is_not_foreign():
    assert not foreign_checkout(SRC / "agent_runtime" / "__init__.py")


def test_a_runtime_that_is_not_installed_is_allowed():
    assert not foreign_checkout(None)                 # the install-check CI step has no agent_runtime installed
