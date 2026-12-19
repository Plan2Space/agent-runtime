"""Read-only source over the Hermes curated memory file. Synthetic files, no Hermes code runs."""
from __future__ import annotations

import json

import pytest

from agent_runtime.hermes_memory import DELIMITER, HermesMemorySource
from agent_runtime.knowledge_recall import Recall


def home(tmp_path, *entries):
    (tmp_path / "memories").mkdir(exist_ok=True)
    (tmp_path / "memories" / "MEMORY.md").write_text(DELIMITER.join(entries), encoding="utf-8")
    return tmp_path


def entry(record_id, body, project="p1", supersedes=""):
    tail = f" supersedes={supersedes}" if supersedes else ""
    return f"[p2s id={record_id} project={project} author=claude:haiku locality=cloud{tail}]\n{body}"


def ids(tmp_path, query="portão", project="p1"):
    return [(i.record_id, i.superseded_by) for i in HermesMemorySource(tmp_path).search(query, project)]


def test_reads_only_entries_of_the_project_that_match_the_query(tmp_path):
    home(tmp_path, entry("a", "o portão abre com ZX81"), entry("b", "o portão azul", project="p2"),
         entry("c", "nada a ver"), "portão sem cabeçalho")
    assert ids(tmp_path) == [("a", None)]


def test_a_newer_entry_of_the_same_project_supersedes_and_another_project_cannot(tmp_path):
    home(tmp_path, entry("a", "portão velho"), entry("b", "portão novo", supersedes="a"),
         entry("x", "portão", project="p2", supersedes="b"))
    assert ids(tmp_path) == [("a", "b"), ("b", None)]


def test_on_and_off_through_the_recall_port(tmp_path):
    source = HermesMemorySource(home(tmp_path, entry("a", "o portão abre com ZX81")))
    events = tmp_path / "events.jsonl"
    ask = {"conversation_id": "c", "project_id": "p1", "query": "portão", "budget_chars": 500, "target_locality": "cloud"}
    assert Recall(source, events, enabled=False).recall(**ask).items == ()
    assert not events.exists()
    got = Recall(source, events).recall(**ask)
    assert got.items[0].text == "o portão abre com ZX81"
    assert json.loads(events.read_text(encoding="utf-8"))["recordIds"] == ["a"]


def test_missing_home_is_unavailable_and_missing_file_is_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        HermesMemorySource(tmp_path / "nope").search("portão", "p1")
    assert HermesMemorySource(tmp_path).search("portão", "p1") == []


def test_the_source_never_writes(tmp_path):
    path = home(tmp_path, entry("a", "portão")) / "memories" / "MEMORY.md"
    before = (path.read_bytes(), sorted(p.name for p in path.parent.iterdir()))
    HermesMemorySource(tmp_path).search("portão", "p1")
    assert (path.read_bytes(), sorted(p.name for p in path.parent.iterdir())) == before
