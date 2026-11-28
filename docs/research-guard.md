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
