from __future__ import annotations

from conftest import REPO, SRC, subprocess_runtime_file


def test_a_clean_subprocess_imports_the_runtime_of_this_checkout():
    found = subprocess_runtime_file()
    assert SRC in found.parents, found
    assert REPO in found.parents
