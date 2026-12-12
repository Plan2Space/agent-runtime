"""ELC-02 (P2S-ENGINE-LLM-CONTRACT-001 §2.2, engineering-specs ae964a7): the loop counts "N of M" from the reports the
engine writes. One report of each type, a soft failure, a construction WARN, and every "sem verificação" case."""
from __future__ import annotations

import json

import pytest

from agent_runtime.run_counts import verification


def check(ok, enforcement=None):
    c = {"id": "c", "pass": ok}
    if enforcement:
        c["enforcement"] = enforcement
    return c


def write(run_dir, name, doc, *, roles=("validation_report",)):
    run_dir.mkdir(exist_ok=True)
    (run_dir / name).write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    manifest = run_dir / "run_manifest.json"
    manifest.write_text(json.dumps({"artifacts": [{"role": r, "path": f"{r}.json"} for r in roles]}), encoding="utf-8")
    return manifest


def one(entries, report):
    hits = [e for e in entries if e["report"] == report]
    assert len(hits) == 1, entries
    return hits[0]


def test_validation_counts_checks_that_passed(tmp_path):
    m = write(tmp_path, "validation_report.json", {"verdict": "FAIL", "checks": [check(True), check(False), check(True)]})
    assert verification(m, "build") == [{"report": "validation_report.json", "verdict": "FAIL", "n": 2, "m": 3,
                                         "warnings": 0}]


def test_functional_counts_a_soft_failure_as_a_warning(tmp_path):
    doc = {"verdict": "PASS", "checks": [check(True, "hard"), check(False, "soft"), check(False, "hard")]}
    m = write(tmp_path, "functional_report.json", doc, roles=("validation_report", "functional_report"))
    assert one(verification(m, "build"), "functional_report.json") == {
        "report": "functional_report.json", "verdict": "PASS", "n": 1, "m": 3, "warnings": 1}


def test_construction_sums_the_checks_of_every_component(tmp_path):
    doc = {"verdict": "PASS", "components": {
        "bed": {"checks": [{"status": "PASS"}, {"status": "WARN"}]},
        "desk": {"checks": [{"status": "PASS"}, {"status": "FAIL"}]}}}
    m = write(tmp_path, "construction_report.json", doc, roles=("construction_report",))
    assert one(verification(m, "build"), "construction_report.json") == {
        "report": "construction_report.json", "verdict": "PASS", "n": 2, "m": 4, "warnings": 1}


def test_render_report_counts(tmp_path):
    m = write(tmp_path, "render_report.json", {"verdict": "PASS", "checks": [check(True)] * 11}, roles=("render_report",))
    assert verification(m, "render") == [{"report": "render_report.json", "verdict": "PASS", "n": 11, "m": 11,
                                          "warnings": 0}]


def test_the_precheck_of_a_layout_is_counted_like_the_functional_report(tmp_path):
    doc = {"verdict": "PASS", "checks": [check(True, "hard"), check(False, "soft")]}
    m = write(tmp_path, "functional_precheck.json", doc, roles=("functional_precheck",))
    assert one(verification(m, "build"), "functional_precheck.json")["warnings"] == 1


UNVERIFIED = {"n": None, "m": None, "warnings": None}


@pytest.mark.parametrize("name, doc, verdict", [
    ("validation_report.json", {"verdict": "NOT_MEASURED", "checks": [check(True)]}, "NOT_MEASURED"),
    ("validation_report.json", {"verdict": "BLOCKED", "checks": [check(True)]}, "BLOCKED"),
    ("validation_report.json", {"verdict": "PASS", "checks": []}, "PASS"),              # never "0 de 0"
    ("validation_report.json", {"verdict": "PASS"}, "PASS"),
    ("validation_report.json", {"verdict": "PASS", "checks": [{"id": "x"}]}, "PASS"),   # a check without pass
    ("validation_report.json", "{not json", None),
    ("validation_report.json", ["a list"], None),
    ("construction_report.json", {"verdict": "NOT_MEASURED", "components": {}}, "NOT_MEASURED"),
    ("construction_report.json", {"verdict": "PASS", "components": {"a": {"checks": [{"status": "??"}]}}}, "PASS"),
])
def test_what_cannot_be_counted_is_unverified_never_a_count(tmp_path, name, doc, verdict):
    m = write(tmp_path, name, doc, roles=("construction_report",) if "construction" in name else ("validation_report",))
    assert one(verification(m, "build"), name) == {"report": name, "verdict": verdict, **UNVERIFIED}


def test_a_report_the_manifest_lists_but_is_missing_is_unverified(tmp_path):
    m = write(tmp_path, "validation_report.json", {"verdict": "PASS", "checks": [check(True)]},
              roles=("validation_report", "functional_report"))
    assert one(verification(m, "build"), "functional_report.json") == {
        "report": "functional_report.json", "verdict": None, **UNVERIFIED}


def test_the_report_a_run_must_have_is_listed_even_without_a_readable_manifest(tmp_path):
    assert verification(tmp_path / "gone.json", "render") == [
        {"report": "render_report.json", "verdict": None, **UNVERIFIED}]
    assert [e["report"] for e in verification(None, "build")] == ["validation_report.json"]


def test_a_manifest_path_never_leaves_its_directory(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "secret.json").write_text(json.dumps({"verdict": "PASS", "checks": [check(True)]}), encoding="utf-8")
    m = tmp_path / "run" / "run_manifest.json"
    m.write_text(json.dumps({"artifacts": [{"role": "validation_report", "path": "../secret.json"}]}), encoding="utf-8")
    assert verification(m, "build") == [{"report": "validation_report.json", "verdict": None, **UNVERIFIED}]
