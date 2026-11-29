# Research guard

`python -m agent_runtime.research_guard` checks that repositories cloned only to be **read** cannot reach an agent as
policy or as running code. It reads files and git configuration; it executes nothing it scans (no git command, no hook,
no script of a studied repository) and it never prints the value of an environment variable.

## What it checks

| | Question | Findings |
|---|---|---|
| (a) | Is an instruction file of a studied repository reachable from the directory an agent session is launched in? | `AUTOLOAD_CLAUDE_MD`, `AUTOLOAD_RULE`, `AUTOLOAD_SKILL`, `SESSION_CWD_INSIDE_CLONE` (fail); `AUTOLOAD_SKILL_DENIED`, `AGENTS_MD_REACHABLE`, `MCP_JSON_NESTED` (warn) |
| (b) | Does the environment handed to a research process carry credentials or ambient authority? | `ENV_CREDENTIAL`, `ENV_AMBIENT_AUTHORITY`, `ENV_SECRET_LIKE_NAME` |
| (c) | Is anything configured that would start the SAIE bridge? | `SAIE_BRIDGE_CONFIGURED`, `SAIE_BRIDGE_INSTALLED`, `SAIE_BRIDGE_PORT_FILE` |
| (d) | Is each clone inert? | `CLONE_HOOKS_ACTIVE`, `CLONE_HOOK_FILE`, `CLONE_PUSH_ENABLED`, `CLONE_SUBMODULE_INITIALIZED`, `CLONE_UNSAFE_CONFIG`, `CLONE_GIT_REDIRECT` |
| scan | Was the whole tree looked at? | `SCAN_UNREADABLE` (fail); `SCAN_LINK_NOT_FOLLOWED` (fail) |

## What it scans, and what it never reads

- **The tree.** The scans of (a) and (d) walk `--external-root` at **any depth**, with no limit. A directory that cannot be
  listed is `SCAN_UNREADABLE` (fail), and a directory link (a symbolic link; on Windows also a junction or mount point) is
  **not followed** and is reported as `SCAN_LINK_NOT_FOLLOWED` (fail): the guard does not skip a place without saying so.
  The first release stopped silently at four levels below the root, so a clone deeper than that passed unexamined. A clone
  is not entered: git cannot track a nested `.git`, and a populated submodule is reported by (d).
- **Git configuration.** Only each clone's own `.git/config` and `.gitmodules` are read. The global and system git
  configuration (`~/.gitconfig`, `$XDG_CONFIG_HOME/git/config`, `/etc/gitconfig`) is **not read**, and neither are
  environment variables that inject git configuration (`GIT_CONFIG_COUNT`, `GIT_CONFIG_GLOBAL`, ...; (b) reports only
  `GIT_DIR`, `GIT_WORK_TREE` and `GIT_SSH_COMMAND`). A global `core.hooksPath` does not defeat (d), because the clone's own
  value must be the null device and the local value takes precedence; a command-running key set **only** globally is not seen.
- **Command-running keys.** `core.{fsmonitor,sshCommand,editor,pager,askpass,gitProxy}`, `credential.helper`,
  `include.path`, `includeIf.*.path`, `filter.*.{clean,smudge,process}`, `diff.external`, `diff.*.{textconv,command}`,
  `gpg.program`, `gpg.*.program`, `merge.*.driver`, `remote.*.{uploadpack,receivepack,vcs}` (the last three run a command on
  fetch, push or through a remote helper) and a remote URL on the `ext::` transport. The list is **not exhaustive**
  (aliases and `pager.*` run only when someone invokes them and are not examined).
- **Push.** Git pushes to **every** `pushurl`; each one of a remote must be disabled, not only the last. An unreadable
  `.gitmodules` is `CLONE_CONFIG_UNREADABLE` (fail), and a section header with a key on the same line or in the old
  `[section.subsection]` form is read like any other.

Run it with the environment the research process will receive, because (b) inspects the environment of the process
that runs the guard:

```
python -m agent_runtime.research_guard --external-root <dir with the clones> --session-cwd <dir the session starts in> \
    [--exclude <claudeMdExcludes pattern in effect>] [--deny-skill <name>] [--settings <extra settings file>] \
    [--plugins-dir <SketchUp Plugins dir>] [--strict] [--json]
```

Exit code `0` = no failure, `1` = at least one `FAIL` (or any finding with `--strict`), `2` = usage error.

## What was observed (Claude Code 2.1.158, inert canary files)

The reachability rules in (a) come from running Claude Code against canary `CLAUDE.md`, rule and skill files, not from the
documentation alone. A canary names a unique token; whether the token reached the model context was read from the
`InstructionsLoaded` hook log (the harness's own record, independent of the model) and, for skills, from the result of
calling the `Skill` tool.

| Variable | Observation |
|---|---|
| Session launched **above** the file (the directory is in its subtree) | `CLAUDE.md` and `.claude/rules` are loaded (`load_reason = nested_traversal`) when a file in that directory is read or written; a `.claude/skills` entry is discovered |
| Session launched in a **sibling** directory (not an ancestor) | nothing loaded, with absolute or relative paths |
| Tool used | `Read` and `Write` load; shell reads and `Grep` did not |
| `claudeMdExcludes` | stops `CLAUDE.md` and rules for forward-slash and backslash absolute globs; a `CLAUDE.md`-only pattern leaves rules loaded; **does not stop skills** |
| `permissions.deny` `Skill(name)` | blocks the invocation (3 of 3 runs, "blocked by permission rules"); whether the description still reaches the context was **not** verified, so the guard reports it as a warning (`AUTOLOAD_SKILL_DENIED`) and not as clean |
| `AGENTS.md` | not loaded |
| `.claude/settings.json` below the launch directory | not applied (its hook did not run) |
| Session launched **inside** the directory with `.claude/settings.json` | applied; its hook ran in headless (`-p`) mode with no trust prompt |
| `permissions.deny` `Read(//E:/...)` | silently matched nothing; `Read(//e/...)` blocked the read |
| Launch directory vs shell directory | moving the shell's working directory later does not change what is loaded |

The guard encodes these as tests. **A passing run certifies only these rules and the file layout it was given.** It does
not prove a session was actually launched where it was declared, does not look at agents other than Claude Code, and does
not validate the contents of any instruction file. Re-run the canary protocol whenever the Claude Code version changes
(`OBSERVED_CLAUDE_CODE_VERSION` in the module records the version the rules were observed on).

## Why the SAIE bridge is blocked

`iamahsanmehmood/saie@eff6f41ff866`: `ruby_plugin/su_mcp_bridge/ops/execute.rb:10` runs `eval(code, TOPLEVEL_BINDING)` on
the code of the request; `config.rb:70,73` default `auth_token` to empty and `enable_raw_ruby_exec` to true, and neither
value is read anywhere else in the repository (static reading). `transport.rb:12` listens on the loopback and the
handshake only checks for a `Sec-WebSocket-Key` header. Until that changes, any configuration that starts the bridge is a
failure.

## Hardening added after the independent review of #86 (2026-11-29)

- `url.<base>.insteadOf` and `url.<base>.pushInsteadOf` in a clone are a failure (`CLONE_UNSAFE_CONFIG`): they rewrite remote URLs, so a clean-looking remote can become an `ext::` transport or the push can be re-enabled despite a disabled `pushurl`.
- `.git/config.worktree` is read and checked like `.git/config` (it is used when `extensions.worktreeConfig` is on); unreadable is a failure.
- A directory link (symlink or Windows junction) is a **failure**, not a warning: whatever sits behind it is never examined, which is the exact "looking away" the guard exists to prevent. Known limit: on Windows the reparse-point attribute also marks cloud-files placeholders (for example OneDrive), which are reported the same way.
- A `pushurl` is "disabled" only when it is a bare marker word (`DISABLED...`, `no_push`, `nul`); `DISABLEDhttps://x/y` or `DISABLED/x` is a usable relative path and fails.
- The orchestrator keeps every distinct finding on a file (the dedupe key includes the detail), so two unsafe keys in one config are both reported.
- Still not covered: global and system git config, `pager.*`/alias entries, and `core.fsmonitor` set only outside the clone. See "What it scans, and what it never reads".
