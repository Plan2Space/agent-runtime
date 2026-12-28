"""As 20 perguntas sintéticas rodam contra a porta e nada proibido sai."""
from benchmarks.recall import synthetic


def test_the_twenty_questions_run_and_nothing_forbidden_is_delivered(tmp_path):
    report = synthetic.measure(tmp_path / "bench")["arms"]
    assert (report["C0"]["hits"], report["C0"]["answerable"], report["C0"]["no_answer"]) == (0, 16, 4)
    assert report["C1"]["leaked"] == report["C1"]["bad_citations"] == 0
    assert report["C1"]["hits"] >= 14
