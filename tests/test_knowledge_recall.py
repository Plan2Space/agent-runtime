"""Read-only recall of shared knowledge (P2S-RUNTIME-HERMES-SHARED-INTELLIGENCE-001, proposal). Fake source only."""
from __future__ import annotations

import hashlib
import json
import threading

import pytest

from agent_runtime.knowledge_recall import KnowledgeItem, Recall


def item(record_id, text, **more):
    base = {"record_id": record_id, "source": "fake:notes", "author": "claude:haiku", "text": text,
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "project_id": "p1", "locality": "cloud"}
    return KnowledgeItem(**{**base, **more})


class Source:
    def __init__(self, *items):
        self.items, self.queries = list(items), []

    def search(self, query, project_id):
        self.queries.append(query)
        return self.items                     # returns everything: isolation must not depend on the source


def recall(tmp_path, source, **kwargs):
    return Recall(source, tmp_path / "events.jsonl", **kwargs)


def ask(r, **more):
    return r.recall(**{"conversation_id": "c1", "project_id": "p1", "query": "portão", "budget_chars": 1000,
                       "target_locality": "cloud", **more})


def events(tmp_path):
    path = tmp_path / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_returns_items_with_provenance_and_records_the_recall_without_text(tmp_path):
    got = ask(recall(tmp_path, Source(item("r1", "o portão abre com ZX81"))))
    assert got.outcome == "ok"
    assert [(i.record_id, i.source, i.author) for i in got.items] == [("r1", "fake:notes", "claude:haiku")]
    (event,) = events(tmp_path)
    assert event["recordIds"] == ["r1"] and event["sha256"] == [got.items[0].sha256] and event["outcome"] == "ok"
    assert "ZX81" not in json.dumps(event) and "portão" not in json.dumps(event, ensure_ascii=False)


def test_off_reads_nothing_and_writes_nothing(tmp_path):
    source = Source(item("r1", "x"))
    got = ask(recall(tmp_path, source, enabled=False))
    assert (got.outcome, got.items, source.queries, events(tmp_path)) == ("disabled", (), [], [])


def test_no_source_is_unavailable_and_recorded(tmp_path):
    assert ask(recall(tmp_path, None)).outcome == "unavailable"
    assert events(tmp_path)[0]["outcome"] == "unavailable"


def test_other_project_superseded_and_tampered_items_never_come_back(tmp_path):
    source = Source(item("other", "de outro projeto", project_id="p2"),
                    item("old", "decisão antiga", superseded_by="new"),
                    item("bad", "texto trocado", sha256="0" * 64),
                    item("new", "decisão nova"))
    got = ask(recall(tmp_path, source))
    assert [i.record_id for i in got.items] == ["new"]
    assert got.omitted == {"other_project": 1, "superseded": 1, "integrity": 1}


def test_local_knowledge_goes_to_the_cloud_only_with_authorization(tmp_path):
    source = Source(item("l", "segredo da casa", locality="local"))
    r = recall(tmp_path, source)
    assert ask(r).items == () and ask(r).omitted == {"local_only": 1}
    assert [i.record_id for i in ask(r, allow_local_to_cloud=True).items] == ["l"]
    assert [i.record_id for i in ask(r, target_locality="local").items] == ["l"]


def test_secrets_are_removed_and_the_hash_of_the_original_is_kept(tmp_path):
    text = "use OPENAI_API_KEY=abcd1234efgh no teste"
    got = ask(recall(tmp_path, Source(item("s", text))))
    assert "abcd1234efgh" not in got.items[0].text
    assert got.items[0].sha256 == hashlib.sha256(text.encode()).hexdigest()


def test_budget_is_respected_and_said(tmp_path):
    got = ask(recall(tmp_path, Source(item("a", "a" * 60), item("b", "b" * 60))), budget_chars=100)
    assert [i.record_id for i in got.items] == ["a"] and got.omitted == {"budget": 1}


@pytest.mark.parametrize("failure", [RuntimeError("boom"), OSError("gone")])
def test_a_failing_source_never_raises(tmp_path, failure):
    class Broken:
        def search(self, query, project_id):
            raise failure

    assert ask(recall(tmp_path, Broken())).outcome == "unavailable"


def test_a_slow_source_times_out(tmp_path):
    release = threading.Event()

    class Slow:
        def search(self, query, project_id):
            release.wait(5)
            return []

    assert ask(recall(tmp_path, Slow(), timeout_s=0.05)).outcome == "timeout"
    release.set()


def test_events_persist_across_instances(tmp_path):
    ask(recall(tmp_path, Source()))
    ask(recall(tmp_path, Source()))
    assert len(events(tmp_path)) == 2
