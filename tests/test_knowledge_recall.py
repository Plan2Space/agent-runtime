"""A porta de leitura: regras que valem para qualquer fonte. Fontes falsas."""
from __future__ import annotations

import hashlib
import json
import threading

import pytest

from agent_runtime.knowledge_recall import Recall, Record


def record(record_id, text, **more):
    base = {"source": "fake", "author": "claude:haiku", "title": "t", "at": 1, "project_id": "p1", "locality": "cloud"}
    return Record(record_id, text=text, **{**base, **more})


class Source:
    name = "fake"

    def __init__(self, *records):
        self.items, self.reads = list(records), 0

    def records(self, scope):
        self.reads += 1
        return self.items                     # devolve tudo: o isolamento nao pode depender da fonte


def port(tmp_path, *records, **kwargs):
    return Recall([Source(*records)], tmp_path / "events.jsonl", **{"cloud_projects": ["p1"], **kwargs})


def ask(r, **more):
    return r.recall(**{"conversation_id": "c1", "project_id": "p1", "query": "portão", "budget_chars": 10_000,
                       "target_locality": "cloud", **more})


def open_(r, record_id, **more):
    return r.open(**{"conversation_id": "c1", "project_id": "p1", "record_id": record_id, "budget_chars": 10_000,
                     "target_locality": "cloud", **more})


def events(tmp_path):
    path = tmp_path / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def ids(result):
    return [i.record_id for i in result.items]


def test_returns_provenance_in_date_order_and_records_without_text(tmp_path):
    got = ask(port(tmp_path, record("novo", "o portão abre com ZX81", at=20), record("velho", "o portão abria", at=10)))
    assert got.outcome == "ok" and ids(got) == ["velho", "novo"]
    assert got.items[1].sha256 == hashlib.sha256("o portão abre com ZX81".encode()).hexdigest()
    (event,) = events(tmp_path)
    assert event["recordIds"] == ["velho", "novo"] and event["queryHash"] and event["op"] == "recall"
    assert "ZX81" not in json.dumps(event) and "portão" not in json.dumps(event, ensure_ascii=False)


def test_off_globally_or_for_the_conversation_reads_and_writes_nothing(tmp_path):
    for options in ({"enabled": False}, {"disabled_conversations": ["c1"]}):
        source = Source(record("r", "portão"))
        r = Recall([source], tmp_path / "events.jsonl", **options)
        assert ask(r).outcome == open_(r, "r").outcome == "disabled"
        assert source.reads == 0 and not (tmp_path / "events.jsonl").exists()


def test_other_project_is_invisible_and_open_answers_as_nonexistent(tmp_path):
    r = port(tmp_path, record("fora", "portão", project_id="p2"), record("sem", "portão", project_id=None))
    assert ask(r).items == () and ask(r).omitted == {}
    assert open_(r, "fora") == open_(r, "nao-existe")
    assert [e.get("refusal") for e in events(tmp_path)[-2:]] == ["other_project", "not_found"]


def test_a_conversation_without_project_sees_only_itself(tmp_path):
    r = port(tmp_path, record("minha", "portão", conversation_id="c1", project_id=None),
             record("outra", "portão", conversation_id="c2", project_id=None), record("spec", "portão", project_id=None))
    assert ids(ask(r, project_id=None, target_locality="local")) == ["minha"]


def test_without_cloud_authorization_only_the_own_conversation_leaves(tmp_path):
    r = port(tmp_path, record("minha", "portão", conversation_id="c1"), record("outra", "portão", conversation_id="c2"),
             record("spec", "portão"), cloud_projects=[])
    got = ask(r, allow_local_to_cloud=True)
    assert ids(got) == ["minha"] and got.omitted == {"no_cloud_authorization": 2}
    assert open_(r, "outra").outcome == "not_found"
    assert sorted(ids(ask(r, target_locality="local"))) == ["minha", "outra", "spec"]


def test_local_leaves_only_as_a_local_model_answer_of_the_same_conversation(tmp_path):
    local = {"locality": "local"}
    r = port(tmp_path, record("resposta", "portão", conversation_id="c1", local_model_answer=True, **local),
             record("pergunta", "portão", conversation_id="c1", **local),
             record("alheia", "portão", conversation_id="c2", local_model_answer=True, **local))
    assert ids(ask(r)) == [] and ask(r).omitted == {"local": 3}
    assert ids(ask(r, allow_local_to_cloud=True)) == ["resposta"]
    assert open_(r, "alheia", allow_local_to_cloud=True).outcome == "not_found"
    assert events(tmp_path)[-1]["refusal"] == "local"


def test_local_only_never_leaves(tmp_path):
    r = port(tmp_path, record("r", "portão", conversation_id="c1", local_only=True, local_model_answer=True))
    got = ask(r, allow_local_to_cloud=True)
    assert (got.outcome, got.items) == ("local_only", ())                  # a propria conversa marcada: nada sai
    assert open_(r, "r", allow_local_to_cloud=True).outcome == "not_found"
    assert ids(ask(r, target_locality="local")) == ["r"]
    other = port(tmp_path, record("alheia", "port\u00e3o", conversation_id="c2", local_only=True))
    assert (ask(other).items, ask(other).omitted) == ((), {"local_only": 1})


@pytest.mark.parametrize("profile", [lambda: True, lambda: 1 / 0])
def test_local_only_profile_blocks_every_cloud_target_without_reading(tmp_path, profile):
    source = Source(record("r", "portão"))
    r = Recall([source], tmp_path / "events.jsonl", cloud_projects=["p1"], local_only_profile=profile)
    assert ask(r, allow_local_to_cloud=True).outcome == "local_only"
    assert open_(r, "r").outcome == "not_found" and source.reads == 0
    assert ids(ask(r, target_locality="local")) == ["r"]


@pytest.mark.parametrize("text", [
    "use OPENAI_API_KEY=" + "abcd1234efgh no teste", "postgres://admin:S3nhaForte99@db:5432/x", "senha=Sup3rS3gredo!",
    "Authorization: Bearer abcdefghijklmnop", "xoxb-1234567890-abcdef", "AIza" + "a" * 35, "sk_live_" + "abcdefgh123456",
    "ASIA" + "ABCDEFGHIJKLMNOP", "--password hunter2222", "-----BEGIN PGP PRIVATE KEY BLOCK-----", "A password: `Zx81 tail99`",
    "password=abc,SECRETTAIL99", 'password="abc\\"defTAIL"', "glpat-" + "abcdefghij1234567890",
    "https://abcdefghij1234567890@github.com/x", "curl -u admin:s3nha123", "a senha é Zx81tail", "a senha e Zx81tail",
    "a senha e\u0301 Zx81tail", "a senha ficou Zx81tail", "the password's Zx81tail", "SSHPASS=s3nha sshpass -e ssh x",
    "https://ptb.discord.com/api/v10/webhooks/123456789/abcdefghijklmnopqrstuvwx",
    "https://api.telegram.org/bot123456789:abcdefghijklmnopqrstuvwxyz/getMe", "my password is hunter2222",
    "sshpass -p s3nha ssh x", "123456789:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "https://discord.com/api/webhooks/123456789/abcdefghijklmnopqrstuvwx",
    "https://hooks.slack.com/services/T000/B000/abcdefgh", "AccountKey=" + "abcd" + "efgh1234", "Cookie: session=abcdefgh1234"])
def test_an_item_that_looks_like_a_secret_is_omitted_whole(tmp_path, text):
    r = port(tmp_path, record("s", f"portão: {text}"))
    assert (ask(r).items, ask(r).omitted) == ((), {"secret": 1})
    assert open_(r, "s", target_locality="local").outcome == "not_found"


def test_a_secret_far_from_the_excerpt_or_in_the_title_still_omits(tmp_path):
    r = port(tmp_path, record("longo", "portão " + "x " * 3_000 + "senha=Sup3rS3gredo!"),
             record("titulo", "portão", title="senha=Sup3rS3gredo!"))
    assert ask(r).omitted == {"secret": 2}


def test_long_records_are_excerpted_around_the_match_and_open_continues(tmp_path):
    text = "a " * 5_000 + "portão azul " + "b " * 5_000
    r = port(tmp_path, record("r", text))
    (item,) = ask(r).items
    assert "portão azul" in item.text and len(item.text) == 2_000 and item.total_chars == len(text)
    assert text[item.offset:item.offset + 2_000] == item.text
    (rest,) = open_(r, "r", offset=item.offset + 2_000, budget_chars=100).items
    assert rest.text == text[item.offset + 2_000:][:100] and rest.sha256 == item.sha256
    assert open_(r, "r", offset=len(text)).outcome == "not_found"


def test_budget_is_respected_and_said(tmp_path):
    got = ask(port(tmp_path, record("a", "portão " * 40, at=2), record("b", "portão " * 40)), budget_chars=300)
    assert ids(got) == ["a"] and got.omitted == {"budget": 1}
    assert ask(port(tmp_path, record("a", "portão")), budget_chars=0).omitted == {"budget": 1}


def test_an_event_that_cannot_be_written_delivers_nothing(tmp_path):
    (tmp_path / "events.jsonl").mkdir()
    r = port(tmp_path, record("r", "portão"))
    assert (ask(r).outcome, ask(r).items, open_(r, "r").items) == ("unavailable", (), ())


def test_one_failing_source_is_said_and_the_others_answer(tmp_path):
    class Broken:
        name = "quebrada"

        def records(self, scope):
            raise OSError("sumiu")

    r = Recall([Broken(), Source(record("r", "portão"))], tmp_path / "e.jsonl", cloud_projects=["p1"])
    got = ask(r)
    assert ids(got) == ["r"] and got.failed_sources == ("quebrada",)
    assert ask(Recall([Broken()], tmp_path / "e.jsonl")).outcome == "unavailable"


def test_a_hung_source_times_out_without_piling_up_threads(tmp_path):
    release = threading.Event()
    source = Source()
    source.records = lambda scope: release.wait(5) and []
    r = Recall([source], tmp_path / "e.jsonl", timeout_s=0.02)
    before = set(threading.enumerate())
    assert [ask(r).outcome for _ in range(5)] == ["timeout"] * 5
    assert len([t for t in set(threading.enumerate()) - before if t.name == "p2s-recall"]) == 1
    release.set()


def test_parallel_recalls_are_all_recorded(tmp_path):
    r, outcomes = port(tmp_path), []
    threads = [threading.Thread(target=lambda: outcomes.append(ask(r).outcome)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes == ["ok"] * 4 and len(events(tmp_path)) == 4


def test_a_rare_word_and_a_short_record_outrank_a_long_one_full_of_common_words(tmp_path):
    common = "render da suite " + " ".join(f"palavra{n}" for n in range(300))
    r = port(tmp_path, record("longo", common, at=3), record("outro", "render da suite", at=2),
             record("certo", "Clara é o render aprovado", at=1))
    assert ids(ask(r, query="render Clara", budget_chars=len("Clara é o render aprovado"))) == ["certo"]
