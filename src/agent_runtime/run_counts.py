"""The "N of M" of an engine run, counted from the reports the engine writes (P2S-ENGINE-LLM-CONTRACT-001 §2.2).

One entry per report, ``{report, verdict, n, m, warnings}``, with the report's own verdict copied, never recomputed and
never summed across reports. A report that is missing, unreadable, without checks, or ``NOT_MEASURED``/``BLOCKED`` is
"sem verificação": ``n``, ``m`` and ``warnings`` are ``None``, never "0 of 0".

A run folder can be reused, so only what THIS run's manifest vouches for is read: a build report listed with the
sha256 the file still has (``artifacts``, and ``functional_precheck``); a render report when the render manifest has a
verdict (the engine writes the report right before it) and both name the same run and verdict."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REQUIRED = {"build": "validation_report", "render": "render_report"}     # listed even if the manifest does not
MANIFEST = {"build": "run_manifest.json", "render": "render_manifest.json"}
ORDER = ("validation_report", "functional_report", "construction_report", "functional_precheck", "render_report")
_SOFT_IS_WARNING = frozenset({"functional_report", "functional_precheck"})
_NO_COUNT = frozenset({"NOT_MEASURED", "BLOCKED"})
_STATUSES = frozenset({"PASS", "FAIL", "WARN"})


def _read(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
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
        if not all(isinstance(c, dict) and isinstance(c.get("status"), str) and c["status"] in _STATUSES for c in checks):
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


def _entry(kind: str, doc: dict | None) -> dict:
    verdict = doc.get("verdict") if doc is not None and isinstance(doc.get("verdict"), str) else None
    counted = None if doc is None or verdict in _NO_COUNT else _count(kind, doc)
    n, m, w = counted or (None, None, None)
    return {"report": f"{kind}.json", "verdict": verdict, "n": n, "m": m, "warnings": w}


def _listed(manifest: dict) -> dict[str, Any]:
    """{role: sha256} of what a build manifest says this run wrote."""
    arts = manifest.get("artifacts")
    out = {a["role"]: a.get("sha256") for a in (arts if isinstance(arts, list) else [])
           if isinstance(a, dict) and isinstance(a.get("role"), str)}
    pre = manifest.get("functional_precheck")
    if isinstance(pre, dict):
        out["functional_precheck"] = pre.get("sha256")
    return out


def _unchanged(path: Path, sha256: Any) -> dict | None:
    try:
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            return None
    except OSError:
        return None
    return _read(path)


def verification(manifest_path: Path | str | None, run_kind: str) -> list[dict]:
    """The reports of one run. Only the fixed file name of each role is read, next to the manifest; a path inside the
    manifest is never followed."""
    path = Path(manifest_path) if manifest_path else None
    manifest = _read(path) if path is not None else None
    if manifest is None:
        return [_entry(REQUIRED[run_kind], None)]
    run_dir = path.parent
    if run_kind == "render":
        report = _read(run_dir / "render_report.json") if isinstance(manifest.get("verdict"), str) else None
        if report is not None and (report.get("run_id") != manifest.get("run_id")
                                   or report.get("verdict") != manifest["verdict"]):
            report = None
        return [_entry("render_report", report)]
    listed = _listed(manifest)
    kinds = [k for k in ORDER if k in listed or k == REQUIRED[run_kind]]
    return [_entry(k, _unchanged(run_dir / f"{k}.json", listed.get(k))) for k in kinds]
