"""Run the local CI gate on one PR.

    python scripts/local_gate.py --root E:/Claude --repo Plan2Space/evidence --pr 54 [--publish] [--gpu-arbiter-db FILE]

The local model opinion runs only under a lease of the GPU arbiter (--gpu-arbiter-db, default $P2S_GPU_ARBITER_DB);
without one it is SKIPPED_OFFLINE, and without a lease in a short wait SKIPPED_BUSY. It never changes the verdict.

The clone is <root>/apps/<repo> or, when that does not exist, <root>/<repo> (clones side by side).

Writes report.json, report.md, diff.patch and logs under <root>/data/runs/p2s-local-gate/<repo>/<sha>-<time>/.
Exit code: 0 PASS, 1 FAIL, 2 INCOMPLETE (missing tool, tree changed), 3 --publish asked and the status was not published.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_runtime import local_gate as lg  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="workspace with apps/, worktrees/ and data/")
    ap.add_argument("--repo")
    ap.add_argument("--ai-only", type=Path, metavar="DIR", help="redo only the local model opinion of a finished run")
    ap.add_argument("--pr", type=int)
    ap.add_argument("--tools", type=Path, help="folder with gitleaks and ruby (default: data/runs/p2s-local-gate/tools)")
    ap.add_argument("--model", default=lg.MODEL)
    ap.add_argument("--publish", action="store_true", help=f"post the commit status {lg.CONTEXT}")
    ap.add_argument("--gpu-arbiter-db", default=os.environ.get(lg.GPU_ARBITER_ENV) or None,
                    help=f"GPU arbiter SQLite file; the local model runs only under its lease (default: ${lg.GPU_ARBITER_ENV})")
    a = ap.parse_args()
    tmp = a.root / "data" / "runs" / "p2s-local-gate" / "t"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp))
    tempfile.tempdir = str(tmp)
    if a.ai_only:
        rep = json.loads((a.ai_only / "report.json").read_text(encoding="utf-8"))
        rep.setdefault("previous_opinions", []).append(rep.pop("local_model"))
    else:
        if not a.repo or not a.pr:
            ap.error("--repo and --pr are required without --ai-only")
        pr = lg.fetch_pr(a.repo, a.pr)
        if pr["state"] != "OPEN":
            print(f"PR is {pr['state']}: nothing to gate")
            return 2
        rep = lg.run_gate(pr, a.root, a.tools, token=lambda: lg.gh(["auth", "token"]).stdout.strip())
    diff = (Path(rep["dir"]) / "diff.patch").read_text(encoding="utf-8")
    arbiter, why = lg.open_arbiter(a.gpu_arbiter_db)
    ai = lg.double_check(rep, diff, a.model, arbiter=arbiter, offline_reason=why)
    rep["status"] = lg.commit_status(rep, ai)
    rep["publish"] = {"published": False, "error": "not requested"}
    if a.publish:
        # the status is bound to the tested sha: a push meanwhile leaves the new HEAD without one
        rep["publish"] = lg.publish(rep["repo"], rep["sha"], rep["status"])
    lg.write_reports(rep, ai)
    print(json.dumps({"verdict": rep["verdict"], "sha": rep["sha"], "status": rep["status"], "publish": rep["publish"],
                      "ai": ai["status"], "dir": rep["dir"]}, ensure_ascii=False))
    if a.publish and not rep["publish"]["published"]:
        return 3
    return {"PASS": 0, "FAIL": 1}.get(rep["verdict"], 2)


if __name__ == "__main__":
    sys.exit(main())
