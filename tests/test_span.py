"""MC-10: spans are validated, idempotent RECORDED facts; summaries never sum concurrent time and never invent a zero."""
from datetime import datetime, timedelta, timezone

import pytest

from agent_runtime.agents.events import RecordError
from agent_runtime.event_store import EventStore
from agent_runtime.span import SPAN_SCHEMA, emit_span, spans_for_trace, trace_summary, validate_span

T0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)


def at(s: float) -> datetime:
    return T0 + timedelta(seconds=s)


def _rec(**kw):
    base = {"schema": SPAN_SCHEMA, "trace_id": "t1", "span_id": "s1", "name": "build", "start": "2026-12-06T12:00:00Z"}
    base.update(kw)
    return base


def _done(span_id, a, b, **kw):
    return {"schema": SPAN_SCHEMA, "trace_id": "t1", "span_id": span_id, "name": span_id, "start": at(a).isoformat().replace("+00:00", "Z"),
            "end": at(b).isoformat().replace("+00:00", "Z"), "outcome": "OK", **kw}


@pytest.mark.parametrize("bad", [
    _rec(schema="span/2.0"), _rec(span_id=" "), _rec(start="2026-12-06T12:00:00+03:00"),
    _rec(end="2026-12-06T11:59:59Z", outcome="OK"), _rec(end="2026-12-06T12:00:05Z"),          # end without outcome
    _rec(outcome="OK"),                                                                       # outcome without end
    _rec(category="cpu"), _rec(vray_mode="CUDA"), _rec(parent_span_id="s1"), _rec(camera=""),
])
def test_invalid_spans_are_rejected(bad):
    with pytest.raises(RecordError):
        validate_span(bad)


def test_open_then_closed_span_is_one_span_and_idempotent(tmp_path):
    st = EventStore(tmp_path / "e.db")
    emit_span(st, "t1", "s1", "render", at(0), vray_mode="gpu", camera="cam1")
    assert emit_span(st, "t1", "s1", "render", at(0), vray_mode="gpu", camera="cam1")[1] is False      # same content twice = one event
    assert [s.get("end") for s in spans_for_trace(st, "t1")] == [None]
    emit_span(st, "t1", "s1", "render", at(0), end=at(30), outcome="OK", vray_mode="gpu", camera="cam1")
    spans = spans_for_trace(st, "t1")
    assert len(spans) == 1 and spans[0]["end"] is not None and spans[0]["vray_mode"] == "gpu"
    assert spans_for_trace(st, "other") == []


def test_garbage_event_payload_is_skipped_not_repaired(tmp_path):
    st = EventStore(tmp_path / "e.db")
    st.publish("SPAN", "junk", "trace:t1", {"schema": SPAN_SCHEMA, "trace_id": "t1"}, aggregate_type="trace", producer="x")
    emit_span(st, "t1", "s1", "build", at(0), end=at(5), outcome="OK")
    assert [s["span_id"] for s in spans_for_trace(st, "t1")] == ["s1"]


def test_concurrent_time_is_not_summed_and_critical_path_is_the_heaviest_chain():
    spans = [_done("build", 0, 10), _done("renderA", 10, 40, vray_mode="gpu"), _done("renderB", 12, 30, vray_mode="cpu"),
             _done("export", 40, 45), _done("wait", 5, 12, category="queue_wait"), _done("lock", 8, 10, category="lock_wait")]
    s = trace_summary(spans)
    assert s["total_s"] == 45 and s["processing_s"] == 45 and s["queue_wait_s"] == 7 and s["lock_wait_s"] == 2
    assert s["critical_path"] == ["build", "renderA", "export"] and s["critical_path_s"] == 45


def test_overlapping_same_category_counts_once():
    s = trace_summary([_done("a", 0, 10), _done("b", 5, 15)])
    assert s["processing_s"] == 15 and s["critical_path_s"] == 10


def test_nothing_finished_is_unknown_not_zero():
    s = trace_summary([_rec()])
    assert s["total_s"] is None and s["processing_s"] is None and s["critical_path_s"] is None and s["open_spans"] == ["s1"]
    assert trace_summary([])["total_s"] is None


def test_open_spans_are_listed_and_excluded_from_the_numbers():
    s = trace_summary([_done("a", 0, 10), _rec(span_id="live", start="2026-12-06T12:00:20Z")])
    assert s["total_s"] == 10 and s["open_spans"] == ["live"]


def test_category_with_no_spans_is_unknown_not_zero():
    s = trace_summary([_done("a", 0, 10)])
    assert s["processing_s"] == 10 and s["queue_wait_s"] is None and s["lock_wait_s"] is None
    assert trace_summary([_done("w", 0, 4, category="queue_wait")])["processing_s"] is None


def test_latest_closed_version_wins_and_bad_emits_are_refused(tmp_path):
    st = EventStore(tmp_path / "e.db")
    emit_span(st, "t1", "s1", "r", at(0), end=at(5), outcome="FAILED")
    emit_span(st, "t1", "s1", "r", at(0), end=at(8), outcome="OK")
    assert spans_for_trace(st, "t1")[0]["outcome"] == "OK"
    with pytest.raises(RecordError):
        emit_span(st, "t1", "s2", "r", datetime(2026, 12, 6, 12, 0, 0))              # naive time
    with pytest.raises(RecordError):
        emit_span(st, "t1", "s3", "r", at(0), outcome="OK")                           # outcome without end
