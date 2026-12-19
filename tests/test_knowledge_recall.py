"""Read-only recall of shared knowledge (P2S-RUNTIME-HERMES-SHARED-INTELLIGENCE-001, proposal). Fake source only."""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import replace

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


@pytest.mark.parametrize("text", [
    "use OPENAI_API_KEY=abcd1234efgh no teste", "postgres://admin:S3nhaForte99@db:5432/x", "senha=Sup3rS3gredo!",
    "Authorization: Bearer abcdefghijklmnop", "xoxb-1234567890-abcdef", "AIza" + "a" * 35, "sk_live_abcdefgh123456",
    "ASIAABCDEFGHIJKLMNOP", "--password hunter2222", "-----BEGIN PGP PRIVATE KEY BLOCK-----", "A password: `Zx81 tail99`",
    "password=abc,SECRETTAIL99", 'password="abc\\"defTAIL"'])
def test_an_item_that_looks_like_a_secret_is_omitted_whole(tmp_path, text):
    got = ask(recall(tmp_path, Source(item("s", text))))
    assert (got.items, got.omitted) == ((), {"secret": 1})


def test_malformed_items_are_omitted_and_never_raise(tmp_path):
    source = Source(None, {"record_id": "d"}, replace(item("a", "x"), text=None), replace(item("b", "x"), text="a\ud800"),
                    item(7, "x"), item("token=abcd1234efgh", "x"), replace(item("p", "x", project_id="p2"), text=None),
                    item("big", "y" * 30_000), item("ok", "fica"))
    got = ask(recall(tmp_path, source), budget_chars=10**6)
    assert [i.record_id for i in got.items] == ["ok"]
    assert got.omitted == {"malformed": 6, "other_project": 1, "too_large": 1}


def test_an_event_that_cannot_be_written_delivers_nothing_and_does_not_raise(tmp_path):
    (tmp_path / "events.jsonl").mkdir()
    got = ask(recall(tmp_path, Source(item("r1", "x"))))
    assert (got.outcome, got.items) == ("unavailable", ())


def test_a_hung_source_does_not_pile_up_threads(tmp_path):
    release = threading.Event()
    source = Source()
    source.search = lambda query, project_id: release.wait(5) and []
    r = recall(tmp_path, source, timeout_s=0.02)
    before = set(threading.enumerate())     # so as threads da busca: a suite inteira deixa outras vivas
    assert [ask(r).outcome for _ in range(5)] == ["timeout"] * 5
    started = [t for t in set(threading.enumerate()) - before if t.name == "p2s-recall"]
    assert len(started) == 1
    release.set()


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


@pytest.mark.parametrize("text", ["glpat-abcdefghij1234567890", "https://abcdefghij1234567890@github.com/x",
                                  "curl -u admin:s3nha123", "a senha é Zx81tail",
                                  "a senha e Zx81tail", "a senha e\u0301 Zx81tail", "a senha ficou Zx81tail",
                                  "the password's Zx81tail", "SSHPASS=s3nha sshpass -e ssh x",
                                  "https://ptb.discord.com/api/v10/webhooks/123456789/abcdefghijklmnopqrstuvwx",
                                  "https://api.telegram.org/bot123456789:abcdefghijklmnopqrstuvwxyz/getMe", "my password is hunter2222",
                                  "sshpass -p s3nha ssh x", "123456789:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
                                  "https://discord.com/api/webhooks/123456789/abcdefghijklmnopqrstuvwx",
                                  "https://hooks.slack.com/services/T000/B000/abcdefgh", "AccountKey=abcdefgh1234", "Cookie: session=abcdefgh1234"])
def test_more_secret_shapes_are_omitted(tmp_path, text):
    assert ask(recall(tmp_path, Source(item("s", text)))).omitted == {"secret": 1}


def test_parallel_recalls_of_a_healthy_source_are_not_reported_as_timeouts(tmp_path):
    class Healthy:
        def search(self, query, project_id):
            threading.Event().wait(0.1)
            return []

    r, outcomes = recall(tmp_path, Healthy()), []
    threads = [threading.Thread(target=lambda: outcomes.append(ask(r).outcome)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes == ["ok"] * 4 and len(events(tmp_path)) == 4


def test_events_persist_across_instances(tmp_path):
    ask(recall(tmp_path, Source()))
    ask(recall(tmp_path, Source()))
    assert len(events(tmp_path)) == 2


def test_the_event_says_which_turn_and_model_asked_when_the_caller_knows(tmp_path):
    r = recall(tmp_path, Source(item("a", "x")))
    ask(r)
    ask(r, turn_id="t-1", provider="ollama", model="llama3.1:8b")
    ask(r, turn_id="texto livre com espaço", provider=None, model=7)
    first, second, third = events(tmp_path)
    assert not {"turnId", "provider", "model"} & (first.keys() | third.keys())
    assert (second["turnId"], second["provider"], second["model"]) == ("t-1", "ollama", "llama3.1:8b")
