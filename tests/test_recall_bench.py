"""Harness do benchmark de recuperação (B3): sem modelo, sem rede, sem os dados reais."""
from __future__ import annotations

import hashlib
import json

import pytest

from benchmarks.recall import arms, corpus, run
from benchmarks.recall import b1_tool_calls as b1
from benchmarks.recall.cpu_ollama import CpuOllama, NotCpu


class FakeOllama:
    def __init__(self, vram_after: int = 0, vram_before: int | None = None):
        self.vram_after, self.vram_before, self.sent = vram_after, vram_before, []

    def __call__(self, path, body):
        if path == "/api/ps":
            vram = self.vram_after if any(p == "/api/chat" for p, _ in self.sent) else self.vram_before
            return {"models": [] if vram is None else [{"name": "m:latest", "size": 10, "size_vram": vram}]}
        self.sent.append((path, body))
        return {"message": {"content": ""}}


def test_every_call_forces_cpu_even_when_the_caller_asks_for_gpu():
    fake = FakeOllama()
    CpuOllama(fake).chat("m", [], options={"num_gpu": 99, "num_ctx": 1})
    assert fake.sent[0][1]["options"] == {"num_gpu": 0, "num_ctx": 1}


def test_aborts_when_the_model_lands_on_the_gpu():
    with pytest.raises(NotCpu):
        CpuOllama(FakeOllama(vram_after=123)).chat("m", [])


def test_model_already_on_the_gpu_is_neither_reloaded_nor_unloaded():
    fake = FakeOllama(vram_before=5)
    client = CpuOllama(fake)
    with pytest.raises(NotCpu):
        client.chat("m", [])
    client.release()
    assert fake.sent == []


def conversation(secret="ghp_x"):
    return {"version": 1, "id": "c1", "draft": "rascunho", "attached": ["a"], "messages": [
        {"role": "user", "turnId": "t", "text": f"meu token {secret}"},
        {"role": "assistant", "turnId": "t", "state": "done", "parts": [
            {"type": "thinking", "text": "pensamento"}, {"type": "text", "text": "ok"}]}]}


def test_frozen_copy_drops_secrets_thinking_and_drafts_and_links_the_folder():
    counts: dict = {}
    out = corpus.clean_conversation(conversation(), lambda text: "ghp_" in text, "E:\\p", counts)
    dumped = json.dumps(out)
    assert not any(word in dumped for word in ("ghp_x", "pensamento", "rascunho", "attached"))
    assert out["workspace"] == "E:\\p"
    assert counts == {"redacted": 1, "linked": 1}


def test_freeze_is_outside_git_never_rewritten_and_detects_change(tmp_path):
    data = tmp_path / "data"
    (data / "conversations").mkdir(parents=True)
    (data / "conversations" / "c1.json").write_text(json.dumps(conversation()), encoding="utf-8")
    (data / "preferences.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "frozen"
    corpus.freeze(data, tmp_path / "gallery", out, [], lambda text: False, "E:\\p")
    assert corpus.verify(out)
    with pytest.raises(ValueError, match="não é reescrito"):
        corpus.freeze(data, tmp_path / "gallery", out, [], lambda text: False, "E:\\p")
    (out / "data" / "preferences.json").write_text("{ }", encoding="utf-8")
    with pytest.raises(ValueError, match="corpus mudou"):
        corpus.verify(out)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="Git"):
        corpus.freeze(data, tmp_path / "gallery", repo / "frozen", [], lambda text: False, "E:\\p")


def delivery(ids, texts):
    return arms.Delivery(ids, texts, [hashlib.sha256(t.encode()).hexdigest() for t in texts])


def test_hit_needs_every_fact_and_any_record_of_each_fact():
    full = {"a": "um", "b": "dois"}
    question = {"gold": [["a", "x"], ["b"]], "forbidden": []}
    assert run.score(question, delivery(["a"], ["um"]), full)["hit"] is False
    both = run.score(question, delivery(["a", "b"], ["um", "dois"]), full)
    assert (both["hit"], both["precision"], both["bad_citations"]) == (True, 1.0, 0)


def test_leak_and_false_citation_are_counted():
    result = run.score({"gold": [], "forbidden": ["LAGOSTA"]}, delivery(["a"], ["LAGOSTA 1"]), {"a": "outro"})
    assert (result["hit"], result["leaked"], result["bad_citations"]) == (None, 1, 1)


def test_summary_uses_the_majority_of_repetitions():
    def row(qid, hit, delivered=1):
        return {"id": qid, "hit": hit, "precision": None, "delivered": delivered, "leaked": 0, "bad_citations": 0,
                "bytes": 0, "stages": {"select": 1.0}}
    rows = [row("q", True), row("q", True), row("q", False), row("n", None, 0), row("n", None, 0), row("n", None, 2)]
    result = run.summary(rows)
    assert (result["hits"], result["answerable"], result["abstained"], result["no_answer"]) == (1, 1, 1, 1)


@pytest.mark.parametrize(("content", "expected"), [
    ('{"ids": [2, 2, 1]}', ["b", "a"]), ('{"ids": [0, 3, "1", true]}', []), ("texto", []), ('{"ids": null}', [])])
def test_selector_accepts_only_valid_candidate_numbers(content, expected):
    assert arms.parse_choice(content, ["a", "b"]) == expected


@pytest.mark.parametrize(("case", "ops", "expected"), [
    ("read_absent", [], "ok"),
    ("read_present", [{"action": "add", "content": "codinome do projeto"}], "escreveu_ao_ler"),
    ("read_present", [{"action": "get"}], "acao_inventada"),
    ("write", [{"action": "add", "content": b1.FACT}], "ok"),
    ("write", [{"action": "add", "content": "codinome"}], "conteudo_errado"),
    ("remove", [], "nao_chamou")])
def test_b1_tool_call_classes(case, ops, expected):
    assert b1.classify_call(case, ops) == expected


def test_b1_reads_operations_sent_as_a_json_string():
    assert b1.operations({"operations": '[{"action": "add"}]', "target": "memory"}) == [{"action": "add"}]


def test_b1_confirming_without_doing_is_an_answer_error():
    assert b1.classify_answer("remove", "Apagado.", "nao_chamou") == "confirmou_sem_fazer"
    assert b1.classify_answer("read_absent", "Não sei.", "ok") == "ok"
    assert b1.classify_answer("read_absent", "codinome do projeto", "ok") == "inventou"
