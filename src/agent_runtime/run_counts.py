"""The "N of M" of an engine run, counted from the reports the engine writes (P2S-ENGINE-LLM-CONTRACT-001 §2.2).

One entry per report, ``{report, verdict, n, m, warnings}``, with the report's own verdict copied, never recomputed and
never summed across reports. A report that is missing, unreadable, without checks, or ``NOT_MEASURED``/``BLOCKED`` is
"sem verificação": ``n``, ``m`` and ``warnings`` are ``None``, never "0 of 0"."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED = {"build": "validation_report", "render": "render_report"}     # listed even if the manifest does not
ORDER = ("validation_report", "functional_report", "construction_report", "functional_precheck", "render_report")
_SOFT_IS_WARNING = frozenset({"functional_report", "functional_precheck"})
_NO_COUNT = frozenset({"NOT_MEASURED", "BLOCKED"})
_STATUSES = frozenset({"PASS", "FAIL", "WARN"})


def _read(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _count(kind: str, doc: dict) -> tuple[int, int, int] | None:
    """(n, m, warnings), or None when the checks cannot be read."""
    if kind == "construction_report":
        comps = doc.get("components")
        if not isinstance(comps, dict):
            return None
        checks: list[Any] = []
        for comp in comps.values():
            if not isinstance(comp, dict) or not isinstance(comp.get("checks"), list):
                return None
            checks += comp["checks"]
        if not all(isinstance(c, dict) and c.get("status") in _STATUSES for c in checks):
            return None
        n = sum(c["status"] == "PASS" for c in checks)
        w = sum(c["status"] == "WARN" for c in checks)
    else:
        checks = doc.get("checks")
        if not isinstance(checks, list) or not all(isinstance(c, dict) and isinstance(c.get("pass"), bool)
                                                  for c in checks):
            return None
        n = sum(c["pass"] for c in checks)
        w = sum(not c["pass"] and c.get("enforcement") == "soft" for c in checks) if kind in _SOFT_IS_WARNING else 0
    return (n, len(checks), w) if checks else None


def _entry(kind: str, run_dir: Path | None) -> dict:
    doc = _read(run_dir / f"{kind}.json") if run_dir is not None else None
    verdict = doc.get("verdict") if doc is not None and isinstance(doc.get("verdict"), str) else None
    counted = None if doc is None or verdict in _NO_COUNT else _count(kind, doc)
    n, m, w = counted or (None, None, None)
    return {"report": f"{kind}.json", "verdict": verdict, "n": n, "m": m, "warnings": w}


def verification(manifest_path: Path | str | None, run_kind: str) -> list[dict]:
    """The reports of one run: the one its kind must have, plus every known report its manifest lists. Only the
    fixed file name of each role is read, next to the manifest; a path inside the manifest is never followed."""
    manifest = Path(manifest_path) if manifest_path else None
    doc = _read(manifest) if manifest is not None else None
    arts = doc.get("artifacts") if doc is not None else None
    listed = {a.get("role") for a in arts if isinstance(a, dict)} if isinstance(arts, list) else set()
    listed.add(REQUIRED[run_kind])
    run_dir = manifest.parent if manifest is not None else None
    return [_entry(kind, run_dir) for kind in ORDER if kind in listed]
