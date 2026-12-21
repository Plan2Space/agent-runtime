"""Completion Registry: the state of the program's requirements, for the app and every agent.

The traceability matrix stays the source: its `p2s.completion-export.v1` snapshot is imported here, whole or not at all.
An older snapshot never replaces a newer one, every change goes to an append-only history, and an agent can only
PROPOSE a status: nothing but a snapshot changes state. Without an import every answer is `unavailable`, never zero.

Not yet connected to the EventStore, to gates or to GitHub.
"""
from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .board_reconciler import redact

SCHEMA_ID = "p2s.completion-export.v1"
STATUSES = frozenset({"NOT_STARTED", "IN_PROGRESS", "BLOCKED", "FAILED", "WAITING_REQUIRED_APPROVAL", "IMPLEMENTED",
                      "MOCK_TESTED", "REAL_TESTED", "INSTALLED_APP_TESTED", "END_TO_END_VALIDATED", "DONE"})
TRACKED = ("lifecycle_status", "evidence_level", "approval_status", "paused", "partial", "head_sha")
MAX_TEXT = 500

_TABLES = """
CREATE TABLE IF NOT EXISTS snapshot (one INTEGER PRIMARY KEY CHECK (one = 1), body TEXT NOT NULL, imported_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS history (seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, kind TEXT NOT NULL,
    requirement_id TEXT NOT NULL, field TEXT NOT NULL, old TEXT, new TEXT, author TEXT, reason TEXT, evidence_ref TEXT,
    source_commit TEXT);
CREATE TRIGGER IF NOT EXISTS history_no_update BEFORE UPDATE ON history BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS history_no_delete BEFORE DELETE ON history BEGIN SELECT RAISE(ABORT, 'append-only'); END;
"""


def _when(value: object) -> datetime:
    moment = datetime.fromisoformat(str(value))
    if moment.tzinfo is None:
        raise ValueError("sem fuso")
    return moment


def _problem(export: object) -> str | None:
    if not isinstance(export, dict) or export.get("schema") != SCHEMA_ID:
        return "schema"
    try:
        _when(export.get("generated_at"))
    except ValueError:
        return "generated_at"
    requirements = export.get("requirements")
    if not isinstance(requirements, list) or not isinstance(export.get("definition_of_done"), dict) \
            or not isinstance(export.get("source"), dict):
        return "shape"
    seen: set[str] = set()
    for item in requirements:
        identifier = item.get("requirement_id") if isinstance(item, dict) else None
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            return "requirement_id"
        seen.add(identifier)
        if item.get("lifecycle_status") not in STATUSES:
            return f"lifecycle_status: {identifier}"
        if bool(item.get("homologated")) != (item["lifecycle_status"] == "DONE"):
            return f"homologated: {identifier}"
    return None


class CompletionRegistry:
    def __init__(self, path: str | Path, *, clock: Callable[[], float] = time.time):
        self._path, self._clock = Path(path), clock
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.executescript(_TABLES)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=15, isolation_level=None)

    def import_snapshot(self, export: dict) -> dict:
        problem = _problem(export)
        if problem:
            return {"outcome": "invalid", "reason": problem}
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                result = self._import(db, export)
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return result

    def _import(self, db: sqlite3.Connection, export: dict) -> dict:
        row = db.execute("SELECT body FROM snapshot").fetchone()
        previous = json.loads(row[0]) if row else None
        if previous and _when(export["generated_at"]) < _when(previous["generated_at"]):
            return {"outcome": "stale", "changes": 0}
        before = {r["requirement_id"]: r for r in previous["requirements"]} if previous else {}
        after = {r["requirement_id"]: r for r in export["requirements"]}
        if previous and before == after and previous["definition_of_done"] == export["definition_of_done"]:
            return {"outcome": "unchanged", "changes": 0}
        changes: list[tuple] = []
        for identifier, item in after.items():
            old = before.get(identifier)
            if old is None:
                changes.append((identifier, "added", None, item["lifecycle_status"]))
                continue
            changes += [(identifier, name, old.get(name), item.get(name))
                        for name in TRACKED if old.get(name) != item.get(name)]
        changes += [(i, "removed", old["lifecycle_status"], None) for i, old in before.items() if i not in after]
        now = self._clock()
        commit = export["source"].get("commit")
        db.executemany(
            "INSERT INTO history (at, kind, requirement_id, field, old, new, source_commit) VALUES (?,?,?,?,?,?,?)",
            [(now, "change", i, name, None if old is None else str(old), None if new is None else str(new), commit)
             for i, name, old, new in changes])
        db.execute("INSERT OR REPLACE INTO snapshot (one, body, imported_at) VALUES (1, ?, ?)",
                   (json.dumps(export, ensure_ascii=False), now))
        return {"outcome": "imported", "changes": len(changes)}

    def _current(self) -> tuple[dict, dict] | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT body, imported_at FROM snapshot").fetchone()
        if not row:
            return None
        export = json.loads(row[0])
        return export, {"generated_at": export["generated_at"], "commit": export["source"].get("commit"),
                        "imported_at": row[1]}

    def _answer(self, build: Callable[[dict], dict]) -> dict:
        current = self._current()
        if current is None:
            return {"outcome": "unavailable"}
        return {"outcome": "ok", "as_of": current[1], **build(current[0])}

    def _one(self, requirement_id: str, build: Callable[[dict, dict], dict]) -> dict:
        def find(export: dict) -> dict:
            for item in export["requirements"]:
                if item["requirement_id"] == requirement_id:
                    return build(export, item)
            return {"outcome": "not_found"}

        return self._answer(find)

    def list_requirements(self, *, program: str | None = None, status: str | None = None,
                          priority: str | None = None) -> dict:
        wanted = {"program": program, "lifecycle_status": status, "priority": priority}
        return self._answer(lambda export: {"requirements": [
            r for r in export["requirements"] if all(v is None or r.get(k) == v for k, v in wanted.items())]})

    def get_requirement(self, requirement_id: str) -> dict:
        return self._one(requirement_id, lambda _, item: {"requirement": item})

    def get_definition_of_done(self, requirement_id: str) -> dict:
        return self._one(requirement_id, lambda export, item: {
            "acceptance_criteria": item.get("acceptance_criteria"),
            "definition_of_done": export["definition_of_done"].get(item.get("category"))})

    def get_evidence(self, requirement_id: str) -> dict:
        names = ("evidence_level", "evidence_refs", "tests", "related_prs", "head_sha", "proven", "homologated")
        return self._one(requirement_id, lambda _, item: {"evidence": {n: item.get(n) for n in names}})

    def get_blockers(self) -> dict:
        return self._answer(lambda export: {"requirements": [
            r for r in export["requirements"]
            if r["lifecycle_status"] in ("BLOCKED", "FAILED", "WAITING_REQUIRED_APPROVAL") or r.get("paused")]})

    @staticmethod
    def _counts(requirements: list[dict]) -> dict:
        return {"total": len(requirements), "proven": sum(bool(r.get("proven")) for r in requirements),
                "homologated": sum(bool(r.get("homologated")) for r in requirements)}

    def get_completion_status(self) -> dict:
        def build(export: dict) -> dict:
            by_status: dict[str, int] = {}
            for item in export["requirements"]:
                by_status[item["lifecycle_status"]] = by_status.get(item["lifecycle_status"], 0) + 1
            return {**self._counts(export["requirements"]), "by_status": by_status}

        return self._answer(build)

    def get_program_summary(self) -> dict:
        def build(export: dict) -> dict:
            programs: dict[str, list[dict]] = {}
            for item in export["requirements"]:
                programs.setdefault(str(item.get("program")), []).append(item)
            return {"programs": {name: self._counts(items) for name, items in programs.items()}}

        return self._answer(build)

    def get_recent_changes(self, limit: int = 50) -> dict:
        def build(_: dict) -> dict:
            with closing(self._connect()) as db:
                db.row_factory = sqlite3.Row
                rows = db.execute("SELECT * FROM history ORDER BY seq DESC LIMIT ?", (max(0, min(limit, 500)),))
                return {"changes": [dict(row) for row in rows.fetchall()]}

        return self._answer(build)

    def propose_status_update(self, requirement_id: str, proposed_status: str, *, author: str, reason: str,
                              evidence_ref: str | None = None) -> dict:
        """Kept for a person or the matrix owner to judge. It never changes state, whatever it says."""
        if proposed_status not in STATUSES or not author or not reason:
            return {"outcome": "invalid"}
        found = self.get_requirement(requirement_id)
        if found["outcome"] != "ok":
            return {"outcome": found["outcome"]}
        text = [redact(value)[:MAX_TEXT] if value else None for value in (author, reason, evidence_ref)]
        with closing(self._connect()) as db:
            db.execute("INSERT INTO history (at, kind, requirement_id, field, old, new, author, reason, evidence_ref,"
                       " source_commit) VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (self._clock(), "proposal", requirement_id, "lifecycle_status",
                        found["requirement"]["lifecycle_status"], proposed_status, *text, found["as_of"]["commit"]))
        return {"outcome": "recorded", "applied": False}
