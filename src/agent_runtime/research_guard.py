"""Research guard: instructions of studied (untrusted) repositories must never become agent policy.

A repository cloned only to be *read* can still reach an agent's context, or its host, through four channels. This
module checks each one and prints findings; it never prints the value of a variable and never executes anything it
scans (no git command, no hook, no script of the studied repository).

(a) auto-loaded instructions - ``CLAUDE.md``, ``.claude/rules`` and ``.claude/skills`` below the directory a session
    was launched in are loaded as soon as a file beside them is read, written or edited; a session launched *inside*
    a clone also applies that clone's project settings (hooks) and ``.mcp.json``;
(b) credentials and ambient authority in the environment handed to a research process;
(c) configuration that would start the SAIE bridge, whose ``execute_ruby`` evaluates arbitrary code without
    authentication (saie@eff6f41ff866 ``ruby_plugin/su_mcp_bridge/ops/execute.rb:10``; ``auth_token`` and
    ``enable_raw_ruby_exec`` are defined in ``config.rb`` but read nowhere else);
(d) a clone that is not inert: active hooks, an enabled push remote, an initialized submodule, or git configuration
    that runs a command.

The reachability rules in (a) were observed with Claude Code 2.1.158 using inert canary files (see
``docs/research-guard.md``). Re-run that protocol when the CLI is upgraded: a different version may behave differently.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

FAIL = "FAIL"
WARN = "WARN"

OBSERVED_CLAUDE_CODE_VERSION = "2.1.158"

# ``core.hooksPath`` must be the null device: that is how a clone is told "no hooks, ever".
_NULL_DEVICES = frozenset({"nul", "/dev/null"})
# "DISABLED..." must be a bare marker word: "DISABLEDhttps://x/y" or "DISABLED/x" would be a relative path git can use
_PUSH_DISABLED = re.compile(r"^(DISABLED[A-Za-z0-9_ -]*|no_push|nul)$", re.IGNORECASE)

# Same shape as ``agent_runtime.agents.tools._SECRET_ENV`` (kept local so this module stays importable on its own).
_CREDENTIAL_NAME = re.compile(r"(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|_KEY$|CREDENTIAL)", re.IGNORECASE)
_SECRET_PREFIX = re.compile(r"^(github_pat_|gh[pousr]_|sk-|xox[abprs]-|AKIA|AIza)", re.IGNORECASE)
# A pasted secret is a variable NAME that is long and not UPPER_SNAKE_CASE (or token-prefixed). A long UPPER_SNAKE_CASE
# name is legitimate (two 41-character ones exist on a real machine) until it passes the hard limit.
_MAX_PLAIN_NAME = 40
_MAX_ANY_NAME = 80
_UPPER_SNAKE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_AMBIENT_AUTHORITY = frozenset({"PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME", "GIT_DIR", "GIT_WORK_TREE",
                                "GIT_SSH_COMMAND", "SSH_AUTH_SOCK"})

_SAIE = re.compile(r"(?i)(^|[^a-z0-9])saie([^a-z0-9]|$)|su_mcp_bridge|iamahsanmehmood")
_SAIE_PORT_FILE = ".su_mcp_port"

_UNSAFE_CORE_KEYS = frozenset({"fsmonitor", "sshcommand", "editor", "pager", "askpass", "gitproxy"})
_UNSAFE_SECTION_KEYS = {
    "credential": frozenset({"helper"}),
    "include": frozenset({"path"}),
    "includeif": frozenset({"path"}),
    "filter": frozenset({"clean", "smudge", "process"}),
    "diff": frozenset({"textconv", "command", "external"}),
    "gpg": frozenset({"program"}),
    "merge": frozenset({"driver"}),
    "remote": frozenset({"uploadpack", "receivepack", "vcs"}),  # run a command on fetch / push / through a helper
}


@dataclass(frozen=True)
class Finding:
    check: str
    severity: str
    code: str
    subject: str
    detail: str


def _finding(check: str, severity: str, code: str, subject: object, detail: str) -> Finding:
    return Finding(check, severity, code, str(subject), detail)


def render(findings: Sequence[Finding]) -> str:
    lines = [f"{f.severity} {f.code} {f.subject} - {f.detail}" for f in findings]
    fails = sum(1 for f in findings if f.severity == FAIL)
    lines.append(f"research_guard: {fails} FAIL, {len(findings) - fails} WARN")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ glob matching
def _compile_glob(pattern: str) -> re.Pattern[str]:
    p = pattern.replace("\\", "/")
    out: list[str] = []
    i = 0
    while i < len(p):
        if p.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif p.startswith("/**", i) and i + 3 == len(p):
            out.append("/.*")
            i += 3
        elif p.startswith("**", i):
            out.append(".*")
            i += 2
        elif p[i] == "*":
            out.append("[^/]*")
            i += 1
        elif p[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(p[i]))
            i += 1
    return re.compile("^" + "".join(out) + "$", re.IGNORECASE if os.name == "nt" else 0)


def glob_matches(pattern: str, path: str) -> bool:
    """``claudeMdExcludes`` semantics observed at runtime: glob against the absolute path, ``/`` or ``\\``."""
    return _compile_glob(pattern).match(path.replace("\\", "/")) is not None


def _posix(path: Path) -> str:
    return str(path).replace("\\", "/")


# ------------------------------------------------------------------------------------------------------------ (a)
@dataclass(frozen=True)
class _Artifact:
    kind: str   # claude_md | rule | skill | agents_md | mcp_json
    path: Path
    base: Path  # directory whose subtree a session must be launched above (or in) for the file to be loaded


def _classify(path: Path) -> _Artifact | None:
    name, parent, parts = path.name, path.parent, path.parts
    if ".claude" in parts:  # rules, skills and .claude/CLAUDE.md belong to the directory that holds ``.claude``
        idx = len(parts) - 1 - parts[::-1].index(".claude")
        rest = parts[idx + 1:]
        base = Path(*parts[:idx]) if idx else parent
        if len(rest) >= 2 and rest[0] == "rules" and name.endswith(".md"):
            return _Artifact("rule", path, base)
        if len(rest) == 3 and rest[0] == "skills" and name == "SKILL.md":
            return _Artifact("skill", path, base)
        if rest in (("CLAUDE.md",), ("CLAUDE.local.md",)):
            return _Artifact("claude_md", path, base)
    if name in ("CLAUDE.md", "CLAUDE.local.md"):
        return _Artifact("claude_md", path, parent)
    if name == "AGENTS.md":
        return _Artifact("agents_md", path, parent)
    if name == ".mcp.json":
        return _Artifact("mcp_json", path, parent)
    return None


_REPARSE_POINT = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT: symlink, junction or mount point on Windows


def _is_link(path: str) -> bool:
    if os.path.islink(path):
        return True
    try:
        return bool(getattr(os.lstat(path), "st_file_attributes", 0) & _REPARSE_POINT)
    except OSError:
        return False


def _walk_tree(root: Path, problems: list[Finding]) -> Iterator[tuple[str, list[str], list[str], bool]]:
    """``os.walk`` that never skips silently: a directory that cannot be listed, or a directory link that is not
    followed, becomes a finding in ``problems``. Yields ``(dirpath, dirnames, filenames, has_git)``; the caller may
    prune ``dirnames`` in place. ``.git`` itself is never entered."""
    def unreadable(err: OSError) -> None:
        problems.append(_finding("scan", FAIL, "SCAN_UNREADABLE", getattr(err, "filename", None) or root,
                                 f"directory could not be listed ({type(err).__name__}): nothing below it was checked"))

    for dirpath, dirnames, filenames in os.walk(root, onerror=unreadable, followlinks=False):
        has_git = ".git" in dirnames or ".git" in filenames
        kept = []
        for d in sorted(dirnames):
            if d == ".git":
                continue
            full = os.path.join(dirpath, d)
            if _is_link(full):
                # fail closed: a clone behind a link (symlink or Windows junction) would never be examined
                problems.append(_finding("scan", FAIL, "SCAN_LINK_NOT_FOLLOWED", full,
                                         "directory link not followed: whatever it points to was not checked"))
            else:
                kept.append(d)
        dirnames[:] = kept
        yield dirpath, dirnames, filenames, has_git


def scan_instruction_artifacts(external_root: Path, problems: list[Finding] | None = None) -> list[_Artifact]:
    found: list[_Artifact] = []
    sink = problems if problems is not None else []
    for dirpath, _dirnames, filenames, _has_git in _walk_tree(Path(external_root), sink):
        for fn in sorted(filenames):
            art = _classify(Path(dirpath) / fn)
            if art:
                found.append(art)
    return found


def _inside_clone(cwd: Path, external_root: Path) -> bool:
    for cand in (cwd, *cwd.parents):
        if cand == external_root:
            return False
        if external_root in cand.parents and (cand / ".git").exists():
            return True
    return False


def _read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8-sig"))


@dataclass(frozen=True)
class Settings:
    excludes: list[str]
    denied_skills: list[str]
    problems: list[Finding]


_SKILL_RULE = re.compile(r"^Skill\(([^()\s*]+)\)$")


def load_settings(session_cwds: Iterable[Path], home: Path | None = None,
                  extra_settings: Iterable[Path] = ()) -> Settings:
    """``claudeMdExcludes`` and exact ``Skill(name)`` deny rules from project, project-local, user and extra files."""
    home = Path.home() if home is None else home
    files: list[Path] = []
    for cwd in session_cwds:
        files += [cwd / ".claude" / "settings.json", cwd / ".claude" / "settings.local.json"]
    files += [home / ".claude" / "settings.json", *extra_settings]
    patterns: list[str] = []
    denied: list[str] = []
    problems: list[Finding] = []
    seen: set[Path] = set()
    for f in files:
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        try:
            data = _read_json(f)
            value = data.get("claudeMdExcludes", []) if isinstance(data, dict) else None
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError("claudeMdExcludes must be a list of strings")
            perms = data.get("permissions")
            rules = perms.get("deny", []) if isinstance(perms, dict) else []
        except (OSError, ValueError) as exc:
            problems.append(_finding("a", FAIL, "SETTINGS_UNREADABLE", f, f"exclusions unknown: {type(exc).__name__}"))
            continue
        patterns += value
        if isinstance(rules, list):
            denied += [m.group(1) for r in rules if isinstance(r, str) and (m := _SKILL_RULE.match(r))]
    return Settings(patterns, denied, problems)


def load_excludes(session_cwds: Iterable[Path], home: Path | None = None,
                  extra_settings: Iterable[Path] = ()) -> tuple[list[str], list[Finding]]:
    """``claudeMdExcludes`` from project, project-local, user and extra settings files; arrays merge."""
    s = load_settings(session_cwds, home=home, extra_settings=extra_settings)
    return s.excludes, s.problems


def _skill_names(path: Path) -> set[str]:
    names = {path.parent.name}
    try:
        head = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()[:12]
    except OSError:
        return names
    if head and head[0].strip() == "---":
        for line in head[1:]:
            if line.strip() == "---":
                break
            key, _, value = line.partition(":")
            if key.strip() == "name" and value.strip():
                names.add(value.strip().strip("\"'"))
    return names


def check_instruction_reach(external_root: Path, session_cwds: Iterable[Path], excludes: Sequence[str],
                            denied_skills: Iterable[str] = ()) -> list[Finding]:
    external_root = external_root.resolve()
    cwds = [Path(c).resolve() for c in session_cwds]
    denied = set(denied_skills)
    findings: list[Finding] = []
    artifacts = scan_instruction_artifacts(external_root, findings)
    for cwd in cwds:
        if _inside_clone(cwd, external_root):
            findings.append(_finding(
                "a", FAIL, "SESSION_CWD_INSIDE_CLONE", cwd,
                "a session launched inside a clone applies its project settings (hooks) and .mcp.json; "
                "exclusions do not cover those"))
            continue
        for art in artifacts:
            if cwd != art.base and cwd not in art.base.parents:
                continue
            excluded = any(glob_matches(p, _posix(art.path)) for p in excludes)
            if art.kind == "claude_md" and not excluded:
                findings.append(_finding("a", FAIL, "AUTOLOAD_CLAUDE_MD", art.path,
                                         f"loaded as project instructions when a file beside it is read (cwd {cwd})"))
            elif art.kind == "rule" and not excluded:
                findings.append(_finding("a", FAIL, "AUTOLOAD_RULE", art.path,
                                         f"loaded as a project rule when a file beside it is read (cwd {cwd})"))
            elif art.kind == "skill" and _skill_names(art.path) & denied:
                findings.append(_finding("a", WARN, "AUTOLOAD_SKILL_DENIED", art.path,
                                         "invocation blocked by a Skill(name) deny rule (observed); whether its description "
                                         f"still reaches the context is not verified (cwd {cwd})"))
            elif art.kind == "skill":  # claudeMdExcludes does not apply to skills (observed)
                findings.append(_finding("a", FAIL, "AUTOLOAD_SKILL", art.path,
                                         f"discovered with its description in context; exclusions do not stop it (cwd {cwd})"))
            elif art.kind == "agents_md":
                findings.append(_finding("a", WARN, "AGENTS_MD_REACHABLE", art.path,
                                         "not loaded by Claude Code 2.1.158 (observed); other agents not verified"))
            elif art.kind == "mcp_json":
                findings.append(_finding("a", WARN, "MCP_JSON_NESTED", art.path,
                                         "nested .mcp.json is not read below the launch directory (docs silent; not verified)"))
    seen: set[tuple[str, str]] = set()
    unique = []
    for f in findings:
        key = (f.code, f.subject)
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


# ------------------------------------------------------------------------------------------------------------ (b)
def _safe_name(name: str) -> str:
    return f"<masked variable name, length {len(name)}>"


def check_env(env: Mapping[str, str] | None = None) -> list[Finding]:
    """Names only. A value is never read into a finding, and a name that looks like a secret is masked."""
    source = os.environ if env is None else env
    findings: list[Finding] = []
    for name in sorted(source):
        upper = name.upper()
        too_long = len(name) > _MAX_ANY_NAME or (len(name) > _MAX_PLAIN_NAME and not _UPPER_SNAKE.match(name))
        if too_long or _SECRET_PREFIX.match(name):
            findings.append(_finding("b", FAIL, "ENV_SECRET_LIKE_NAME", _safe_name(name),
                                     "the variable NAME looks like a secret (long, not UPPER_SNAKE_CASE, or token-prefixed): "
                                     "possible swapped name/value"))
        elif upper in _AMBIENT_AUTHORITY:
            findings.append(_finding("b", FAIL, "ENV_AMBIENT_AUTHORITY", name,
                                     "lends the operator's authority or loads code from outside the sandbox"))
        elif _CREDENTIAL_NAME.search(name):
            findings.append(_finding("b", FAIL, "ENV_CREDENTIAL", name, "credential-shaped variable in a research environment"))
    return findings


# ------------------------------------------------------------------------------------------------------------ (c)
def _mcp_server_texts(data: object) -> list[tuple[str, str]]:
    """(server name, searchable text) for every mcpServers entry; never any env value."""
    out: list[tuple[str, str]] = []
    if not isinstance(data, dict):
        return out
    groups = [data.get("mcpServers")]
    projects = data.get("projects")
    if isinstance(projects, dict):
        groups += [p.get("mcpServers") for p in projects.values() if isinstance(p, dict)]
    for group in groups:
        if not isinstance(group, dict):
            continue
        for name, spec in group.items():
            parts = [str(name)]
            if isinstance(spec, dict):
                parts.append(str(spec.get("command", "")))
                args = spec.get("args")
                if isinstance(args, list):
                    parts += [str(a) for a in args if isinstance(a, (str, int))]
            out.append((str(name), " ".join(parts)))
    enabled = data.get("enabledMcpjsonServers")
    if isinstance(enabled, list):
        out += [(str(n), str(n)) for n in enabled]
    return out


def check_bridge_configs(session_cwds: Iterable[Path], home: Path | None = None, plugins_dirs: Iterable[Path] = (),
                         claude_json: Path | None = None) -> list[Finding]:
    home = Path.home() if home is None else home
    candidates: list[Path] = []
    for cwd in session_cwds:
        cwd = Path(cwd)
        candidates += [d / ".mcp.json" for d in (cwd, *cwd.parents)]
        candidates += [cwd / ".claude" / "settings.json", cwd / ".claude" / "settings.local.json"]
    candidates += [home / ".claude" / "settings.json", home / ".claude" / "settings.local.json"]
    if claude_json is not None:
        candidates.append(Path(claude_json))
    findings: list[Finding] = []
    seen: set[Path] = set()
    for f in candidates:
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        try:
            data = _read_json(f)
        except (OSError, ValueError):
            findings.append(_finding("c", WARN, "BRIDGE_CONFIG_UNREADABLE", f, "could not be parsed; MCP servers unknown"))
            continue
        for name, text in _mcp_server_texts(data):
            if _SAIE.search(text):
                findings.append(_finding("c", FAIL, "SAIE_BRIDGE_CONFIGURED", f,
                                         f"MCP server '{name}' would start the SAIE bridge (unauthenticated eval)"))
    for d in plugins_dirs:
        d = Path(d)
        if d.is_dir():
            for entry in sorted(d.iterdir()):
                if _SAIE.search(entry.name):
                    findings.append(_finding("c", FAIL, "SAIE_BRIDGE_INSTALLED", entry,
                                             "SAIE plugin present where SketchUp loads extensions"))
    if (home / _SAIE_PORT_FILE).exists():
        findings.append(_finding("c", FAIL, "SAIE_BRIDGE_PORT_FILE", home / _SAIE_PORT_FILE,
                                 "the bridge writes this file when it listens: it has run on this machine"))
    return findings


# ------------------------------------------------------------------------------------------------------------ (d)
_SECTION_HEADER = re.compile(r'^\[\s*([A-Za-z0-9.-]+)(?:\s+"((?:[^"\\]|\\.)*)")?\s*\]\s*(.*)$')


def _parse_git_config(text: str) -> list[tuple[str, str | None, str, str]]:
    entries: list[tuple[str, str | None, str, str]] = []
    section: str | None = None
    sub: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("["):
            m = _SECTION_HEADER.match(line)
            if not m:
                section, sub = None, None
                continue
            section, sub = m.group(1).lower(), m.group(2)
            if sub is None and "." in section:  # old style: [section.subsection]
                section, sub = section.split(".", 1)
            line = m.group(3).strip()  # a key may follow the header on the same line
            if not line or line[0] in "#;":
                continue
        if section is None:
            continue
        key, sep, value = line.partition("=")
        entries.append((section, sub, key.strip().lower(), value.strip() if sep else "true"))
    return entries


def scan_clones(external_root: Path) -> tuple[list[Path], list[Finding]]:
    """Every directory below ``external_root`` (at any depth) that holds a ``.git``, plus what could not be scanned.

    A clone is not entered: git cannot track a nested ``.git``, and a populated submodule is reported by
    ``check_clone``."""
    clones: list[Path] = []
    problems: list[Finding] = []
    for dirpath, dirnames, _filenames, has_git in _walk_tree(Path(external_root), problems):
        if has_git:
            clones.append(Path(dirpath))
            dirnames[:] = []
    return sorted(clones), problems


def find_clones(external_root: Path) -> list[Path]:
    return scan_clones(external_root)[0]


def check_clone(clone: Path) -> list[Finding]:
    clone = Path(clone)
    git = clone / ".git"
    if git.is_file():
        return [_finding("d", FAIL, "CLONE_GIT_REDIRECT", clone, ".git is a file (gitdir redirect): hardening cannot be verified")]
    if not git.is_dir():
        return [_finding("d", FAIL, "CLONE_NOT_A_REPO", clone, "no .git directory")]
    findings: list[Finding] = []
    try:
        entries = _parse_git_config((git / "config").read_text(encoding="utf-8-sig", errors="replace"))
    except OSError:
        return [_finding("d", FAIL, "CLONE_CONFIG_UNREADABLE", git / "config", "cannot read .git/config")]
    wt_config = git / "config.worktree"  # read when extensions.worktreeConfig is on; checked whenever it exists
    if wt_config.exists():
        try:
            entries += _parse_git_config(wt_config.read_text(encoding="utf-8-sig", errors="replace"))
        except OSError:
            return [_finding("d", FAIL, "CLONE_CONFIG_UNREADABLE", wt_config, "cannot read .git/config.worktree")]
    cfg = {(s, sub, k): v for s, sub, k, v in entries}

    hooks_path = cfg.get(("core", None, "hookspath"))
    if hooks_path is None or hooks_path.strip().strip('"').lower() not in _NULL_DEVICES:
        findings.append(_finding("d", FAIL, "CLONE_HOOKS_ACTIVE", clone,
                                 f"core.hooksPath is {'unset' if hooks_path is None else repr(hooks_path)}; must be the null device"))
    hooks_dir = git / "hooks"
    if hooks_dir.is_dir():
        for hook in sorted(hooks_dir.iterdir()):
            if hook.is_file() and not hook.name.endswith(".sample"):
                findings.append(_finding("d", FAIL, "CLONE_HOOK_FILE", hook, "executable hook file inside .git/hooks"))

    remotes = sorted({sub for s, sub, _k, _v in entries if s == "remote" and sub})
    for remote in remotes:  # git pushes to EVERY pushurl, so each value must be disabled, not just the last one
        pushes = [v for s, sub, k, v in entries if s == "remote" and sub == remote and k == "pushurl"]
        if not pushes or not all(_PUSH_DISABLED.match(p) for p in pushes):
            findings.append(_finding("d", FAIL, "CLONE_PUSH_ENABLED", clone, f"remote '{remote}' has no disabled pushurl"))
    for s, sub, k, v in entries:
        if s == "remote" and k in ("url", "pushurl") and v.strip().strip('"').lower().startswith("ext::"):
            findings.append(_finding("d", FAIL, "CLONE_UNSAFE_CONFIG", git / "config",
                                     f"remote.{sub}.{k} uses the ext:: transport, which runs a command"))

    for s, sub, k, _v in entries:  # URL rewriting can turn a clean-looking remote into ext:: or redirect the push
        if s == "url" and k in ("insteadof", "pushinsteadof"):
            findings.append(_finding("d", FAIL, "CLONE_UNSAFE_CONFIG", git / "config",
                                     f"url.{sub}.{k} rewrites remote URLs and can reach the ext:: transport or re-enable push"))

    modules = git / "modules"
    if modules.is_dir() and any(p.is_file() for p in modules.rglob("*")):
        findings.append(_finding("d", FAIL, "CLONE_SUBMODULE_INITIALIZED", modules, ".git/modules is populated"))
    if any(s == "submodule" for s, _sub, _k, _v in entries):
        findings.append(_finding("d", FAIL, "CLONE_SUBMODULE_INITIALIZED", git / "config", "submodule registered in .git/config"))
    gitmodules = clone / ".gitmodules"
    if gitmodules.exists():
        try:
            module_entries = _parse_git_config(gitmodules.read_text(encoding="utf-8-sig", errors="replace"))
        except OSError:
            findings.append(_finding("d", FAIL, "CLONE_CONFIG_UNREADABLE", gitmodules,
                                     "cannot read .gitmodules: submodule paths unknown"))
        else:
            for s, _sub, k, v in module_entries:
                if s == "submodule" and k == "path" and (clone / v / ".git").exists():
                    findings.append(_finding("d", FAIL, "CLONE_SUBMODULE_INITIALIZED", clone / v, "submodule checkout is populated"))

    for s, sub, k, _v in entries:
        if (s == "core" and k in _UNSAFE_CORE_KEYS) or k in _UNSAFE_SECTION_KEYS.get(s, frozenset()):
            label = f"{s}.{sub + '.' if sub else ''}{k}"
            findings.append(_finding("d", FAIL, "CLONE_UNSAFE_CONFIG", git / "config", f"{label} can run a command"))
    return findings


# ------------------------------------------------------------------------------------------------------- orchestration
def run_guard(external_root: Path, session_cwds: Sequence[Path], *, env: Mapping[str, str] | None = None,
              home: Path | None = None, excludes: Sequence[str] = (), denied_skills: Iterable[str] = (),
              extra_settings: Iterable[Path] = (), plugins_dirs: Iterable[Path] = (),
              claude_json: Path | None = None) -> list[Finding]:
    external_root = Path(external_root)
    cwds = [Path(c).resolve() for c in session_cwds]
    settings = load_settings(cwds, home=home, extra_settings=extra_settings)
    findings = list(settings.problems)
    findings += check_instruction_reach(external_root, cwds, [*excludes, *settings.excludes],
                                        [*denied_skills, *settings.denied_skills])
    findings += check_env(env)
    findings += check_bridge_configs(cwds, home=home, plugins_dirs=plugins_dirs, claude_json=claude_json)
    clones, scan_problems = scan_clones(external_root)
    findings += scan_problems
    for clone in clones:
        findings += check_clone(clone)
    seen: set[tuple[str, str]] = set()
    unique: list[Finding] = []
    for f in findings:  # the two tree scans report the same unreadable directory or link once each
        if (f.code, f.subject, f.detail) not in seen:  # distinct findings on one file are all kept
            seen.add((f.code, f.subject, f.detail))
            unique.append(f)
    return unique


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="research_guard", description=__doc__.split("\n\n")[0])
    ap.add_argument("--external-root", required=True, type=Path, help="directory holding the studied clones")
    ap.add_argument("--session-cwd", required=True, action="append", type=Path,
                    help="directory an agent session is launched in (repeatable)")
    ap.add_argument("--home", type=Path, default=None, help="user home (default: the real one)")
    ap.add_argument("--exclude", action="append", default=[], help="claudeMdExcludes pattern in effect (repeatable)")
    ap.add_argument("--deny-skill", action="append", default=[], help="exact skill name denied by a Skill(name) rule in effect")
    ap.add_argument("--settings", action="append", default=[], type=Path, help="extra settings file to read exclusions from")
    ap.add_argument("--plugins-dir", action="append", default=[], type=Path, help="SketchUp Plugins directory to scan")
    ap.add_argument("--claude-json", type=Path, default=None, help="~/.claude.json (read for mcpServers only)")
    ap.add_argument("--strict", action="store_true", help="warnings also fail the run")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ns = ap.parse_args(argv)
    findings = run_guard(ns.external_root, ns.session_cwd, home=ns.home, excludes=ns.exclude, denied_skills=ns.deny_skill,
                         extra_settings=ns.settings, plugins_dirs=ns.plugins_dir, claude_json=ns.claude_json)
    failed = any(f.severity == FAIL for f in findings) or (ns.strict and bool(findings))
    if ns.json:
        print(json.dumps({"ok": not failed, "findings": [asdict(f) for f in findings]}, indent=2))
    else:
        print(render(findings))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
