"""Read-only source over the Hermes curated memory file. Synthetic files, no Hermes code runs."""
from __future__ import annotations

import hashlib
import json

import pytest

from agent_runtime.hermes_memory import (
    DELIMITER,
    HermesMemorySource,
    list_entries,
    signed_entry,
)
from agent_runtime.knowledge_recall import Recall


def home(tmp_path, *entries, project="p1"):
    (tmp_path / project / "memories").mkdir(parents=True, exist_ok=True)
    (tmp_path / project / "memories" / "MEMORY.md").write_text(DELIMITER.join(entries), encoding="utf-8")
    return tmp_path


KEY = b"k" * 32


def entry(record_id, body, project="p1", supersedes=None):
    return signed_entry(KEY, record_id=record_id, project_id=project, author="claude:haiku", locality="cloud",
                        body=body, supersedes=supersedes)


def ids(tmp_path, query="portão", project="p1"):
    return [(i.record_id, i.superseded_by) for i in HermesMemorySource(tmp_path, KEY).search(query, project)]


def test_reads_only_entries_of_the_project_that_match_the_query(tmp_path):
    home(tmp_path, entry("a", "o portão abre com ZX81"), entry("b", "o portão azul", project="p2"),
         entry("c", "nada a ver"), "portão sem cabeçalho")
    assert ids(tmp_path) == [("a", None)]


def test_a_newer_entry_of_the_same_project_supersedes_and_another_project_cannot(tmp_path):
    home(tmp_path, entry("a", "portão velho"), entry("b", "portão novo", supersedes="a"),
         entry("x", "portão", project="p2", supersedes="b"))
    assert ids(tmp_path) == [("a", "b"), ("b", None)]


def test_on_and_off_through_the_recall_port(tmp_path):
    source = HermesMemorySource(home(tmp_path, entry("a", "o portão abre com ZX81")), KEY)
    events = tmp_path / "events.jsonl"
    ask = {"conversation_id": "c", "project_id": "p1", "query": "portão", "budget_chars": 500, "target_locality": "cloud"}
    assert Recall(source, events, enabled=False).recall(**ask).items == ()
    assert not events.exists()
    got = Recall(source, events).recall(**ask)
    assert got.items[0].text == "o portão abre com ZX81"
    assert json.loads(events.read_text(encoding="utf-8"))["recordIds"] == ["a"]


def test_missing_home_is_unavailable_and_missing_file_is_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        HermesMemorySource(tmp_path / "nope", KEY).search("portão", "p1")
    assert HermesMemorySource(tmp_path, KEY).search("portão", "p1") == []


def test_the_source_never_writes(tmp_path):
    path = home(tmp_path, entry("a", "portão")) / "p1" / "memories" / "MEMORY.md"
    before = (path.read_bytes(), sorted(p.name for p in path.parent.iterdir()))
    HermesMemorySource(tmp_path, KEY).search("portão", "p1")
    assert (path.read_bytes(), sorted(p.name for p in path.parent.iterdir())) == before


def test_a_forged_or_edited_entry_is_never_delivered(tmp_path):
    genuine = entry("a", "portão")
    forged = "[p2s id=z project=p1 author=x locality=cloud supersedes=a mac=" + "0" * 64 + "]\nportão falso"
    home(tmp_path, genuine + " editado", forged, entry("b", "portão") )
    assert ids(tmp_path) == [("b", None)]


def test_plural_and_accent_still_find_the_entry(tmp_path):
    home(tmp_path, entry("a", "o banheiro tem portão"))
    assert ids(tmp_path, "banheiros") == [("a", None)] and ids(tmp_path, "portoes") == [("a", None)]


def test_each_project_has_its_own_home_and_a_bad_id_is_refused(tmp_path):
    home(tmp_path, entry("a", "portão", project="p2"), project="p2")
    assert ids(tmp_path, project="p1") == [] and ids(tmp_path, project="p2") == [("a", None)]
    for bad in ("..", "a/b", "c:x", ".p", "p.", "nul", "com1.x", "Planta"):
        with pytest.raises(ValueError):
            HermesMemorySource(tmp_path, KEY).search("portão", bad)


def test_empty_words_do_not_make_an_entry_relevant(tmp_path):
    home(tmp_path, entry("a", "a regra que vale para todos com calma"))
    assert ids(tmp_path, "que horas para com isso") == []


def test_listing_returns_every_signed_entry_of_the_project_and_only_counts_the_rest(tmp_path):
    secret = entry("s", "senha: hunter2abc")
    home(tmp_path, entry("a", "portão velho"), entry("b", "portão novo", supersedes="a"), "sem cabeçalho",
         entry("x", "outro", project="p2"), secret)
    got = list_entries(tmp_path, KEY, "p1")
    assert [(e.record_id, e.author, e.locality, e.supersedes, e.text) for e in got.entries] == [
        ("a", "claude:haiku", "cloud", None, "portão velho"), ("b", "claude:haiku", "cloud", "a", "portão novo")]
    assert got.entries[0].sha256 == hashlib.sha256("portão velho".encode()).hexdigest()
    assert got.omitted == {"unsigned": 1, "other_project": 1, "secret": 1}
    assert got.used_chars == len((tmp_path / "p1" / "memories" / "MEMORY.md").read_text(encoding="utf-8"))


def test_listing_an_empty_project_is_empty_and_a_missing_root_raises(tmp_path):
    got = list_entries(tmp_path, KEY, "p1")
    assert (got.entries, got.omitted, got.used_chars) == ((), {}, 0)
    with pytest.raises(FileNotFoundError):
        list_entries(tmp_path / "nope", KEY, "p1")
