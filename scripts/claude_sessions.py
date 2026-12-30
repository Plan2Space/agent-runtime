"""Turn the Claude Code session signal on or off for this user.

    python scripts/claude_sessions.py install     # copy the hook, back up settings.json, add the hooks
    python scripts/claude_sessions.py remove      # take only those hooks out (backup first)
    python scripts/claude_sessions.py status

The hook runs from a copy under ``~/.p2s/session-hook``, so no checkout or branch change breaks it. Every entry is
``async``: Claude Code does not wait for it. ``install`` again to update the copy.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "agent_runtime"
EVENTS = ("SessionStart", "UserPromptSubmit", "PostToolUse", "PermissionRequest", "Notification", "Stop", "StopFailure",
          "Interrupt", "SessionEnd")
# Claude Code waits for these two (a fraction of a second): it ignores async on the first, and could kill the second.
WAITED = ("Interrupt", "SessionEnd")
ENTRY = "run_hook.py"
RUNNER = """import os, sys
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from agent_runtime.claude_hook import main
    main()
except BaseException:
    pass
sys.exit(0)
"""


def hook_home(home: Path) -> Path:
    return home / ".p2s" / "session-hook"


def _ours(handler: object, runner: Path) -> bool:
    return isinstance(handler, dict) and str(runner) in (handler.get("args") or [])


def _without_ours(hooks: dict, runner: Path) -> dict:
    kept: dict = {}
    for event, groups in hooks.items():
        left = []
        for group in groups:
            handlers = [h for h in group.get("hooks", []) if not _ours(h, runner)]
            if handlers or not group.get("hooks"):
                left.append({**group, "hooks": handlers})
        if left:
            kept[event] = left
    return kept


def _load(settings: Path) -> dict:
    if not settings.exists():
        return {}
    data = json.loads(settings.read_text(encoding="utf-8-sig"))   # invalid JSON aborts before anything is written
    if not isinstance(data, dict) or not isinstance(data.get("hooks", {}), dict):
        raise TypeError(f"{settings} is not a settings object")
    return data


def _save(settings: Path, data: dict) -> Path | None:
    settings = settings.resolve()          # a linked settings file stays a link
    backup = None
    if settings.exists():
        backup = settings.with_name(f"{settings.name}.bak-p2s-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**6:06d}")
        shutil.copy2(settings, backup)
    settings.parent.mkdir(parents=True, exist_ok=True)
    tmp = settings.with_name(settings.name + ".tmp-p2s")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(settings)
    return backup


def install(home: Path, python: str) -> Path | None:
    if sys.version_info < (3, 11):  # noqa: UP036 - this script may be run by any Python
        raise ValueError("the hook needs Python 3.11 or newer; run this with one")
    settings = home / ".claude" / "settings.json"
    data = _load(settings)
    target = hook_home(home)
    shutil.rmtree(target / "agent_runtime", ignore_errors=True)
    shutil.copytree(SOURCE, target / "agent_runtime", ignore=shutil.ignore_patterns("__pycache__"))
    runner = target / ENTRY
    runner.write_text(RUNNER, encoding="utf-8")
    hooks = _without_ours(data.get("hooks", {}), runner)
    handler = {"type": "command", "command": python, "args": [str(runner)], "timeout": 10}
    for event in EVENTS:
        waits = {"timeout": 5} if event in WAITED else {"async": True}
        hooks.setdefault(event, []).append({"hooks": [{**handler, **waits}]})
    return _save(settings, {**data, "hooks": hooks})


def remove(home: Path) -> Path | None:
    settings = home / ".claude" / "settings.json"
    data = _load(settings)
    before = data.get("hooks", {})
    hooks = _without_ours(before, hook_home(home) / ENTRY)
    if hooks == before:
        return None
    after = {**data, "hooks": hooks}
    if not hooks:
        del after["hooks"]
    return _save(settings, after)


def installed(home: Path) -> list[str]:
    runner = hook_home(home) / ENTRY
    hooks = _load(home / ".claude" / "settings.json").get("hooks", {})
    return [e for e, groups in hooks.items() if any(_ours(h, runner) for g in groups for h in g.get("hooks", []))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("install", "remove", "status"))
    ap.add_argument("--home", type=Path, default=Path.home(), help="user folder (tests)")
    args = ap.parse_args(argv)
    try:
        if args.action == "install":
            backup = install(args.home, getattr(sys, "_base_executable", sys.executable))
            print(f"on. backup of the previous settings: {backup or 'there was no settings file'}")
        elif args.action == "remove":
            backup = remove(args.home)
            print(f"off. backup: {backup}" if backup else "it was not on; nothing changed")
        else:
            events = installed(args.home)
            print("on: " + ", ".join(events) if events else "off")
    except (OSError, TypeError, ValueError) as exc:
        print(f"nothing changed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
