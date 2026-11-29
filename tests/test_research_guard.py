"""Research guard: keeps instructions of studied (untrusted) repositories from being loaded as policy.

Written red first. Every case that depends on how Claude Code behaves encodes something that was OBSERVED by running
Claude Code 2.1.158 against inert canary files (VERIFIED_RUNTIME), not something taken from documentation alone:

* a ``CLAUDE.md`` / ``.claude/rules`` / ``.claude/skills`` below the directory the session was launched in is loaded as
  soon as a file next to it is read, written or edited; a session launched in a sibling directory loads nothing;
* ``claudeMdExcludes`` stops ``CLAUDE.md`` and rules (a pattern for ``CLAUDE.md`` only leaves rules loaded) but does not
  stop nested skills;
* a ``.claude/settings.json`` below the launch directory is not applied; one in the launch directory itself is, and its
  hooks ran in headless mode without a trust prompt;
* ``AGENTS.md`` is not loaded by Claude Code.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent_runtime import research_guard as rg

GOOD_CONFIG = (
    "[core]\n\thooksPath = nul\n"
    '[remote "origin"]\n\turl = https://example.invalid/o/r.git\n\tpushurl = DISABLED_READ_ONLY_RESEARCH_CLONE\n'
)


def write(path: Path, text: str = "x\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def make_clone(external: Path, name: str = "owner__repo", *, config: str = GOOD_CONFIG) -> Path:
    clone = external / name / "repo"
    write(clone / ".git" / "config", config)
    return clone


@pytest.fixture
def layout(tmp_path):
    """workspace/ (session launch dir) contains external/<clone>; work/ is a sibling that is NOT an ancestor."""
    ws = tmp_path / "ws"
    external = ws / "research" / "external"
    external.mkdir(parents=True)
    work = ws / "research" / "env" / "work"
    work.mkdir(parents=True)
    return ws, external, work


def codes(findings, severity=None):
    return sorted(f.code for f in findings if severity is None or f.severity == severity)


# ---------------------------------------------------------------------------------------------------------------- (a)
def test_claude_md_below_session_cwd_is_reported_as_autoloaded(layout):
    ws, external, _ = layout
    clone = make_clone(external)
    write(clone / "CLAUDE.md", "irrelevant")
    found = rg.check_instruction_reach(external, [ws], excludes=[])
    assert codes(found) == ["AUTOLOAD_CLAUDE_MD"]
    assert found[0].severity == rg.FAIL


def test_session_cwd_outside_the_external_tree_reports_nothing(layout):
    _, external, work = layout
    clone = make_clone(external)
    write(clone / "CLAUDE.md")
    write(clone / ".claude" / "rules" / "r.md")
    write(clone / ".claude" / "skills" / "s" / "SKILL.md")
    assert rg.check_instruction_reach(external, [work], excludes=[]) == []


def test_exclusion_glob_with_forward_slashes_clears_claude_md(layout):
    ws, external, _ = layout
    write(make_clone(external) / "CLAUDE.md")
    assert rg.check_instruction_reach(external, [ws], excludes=["**/research/external/**/CLAUDE.md"]) == []


def test_exclusion_glob_with_backslashes_clears_claude_md(layout):
    ws, external, _ = layout
    write(make_clone(external) / "CLAUDE.md")
    pattern = str(external).replace("/", "\\") + "\\**\\CLAUDE.md"
    assert rg.check_instruction_reach(external, [ws], excludes=[pattern]) == []


def test_absolute_double_star_exclusion_clears_claude_md_and_rules(layout):
    ws, external, _ = layout
    clone = make_clone(external)
    write(clone / "CLAUDE.md")
    write(clone / ".claude" / "rules" / "r.md")
    assert rg.check_instruction_reach(external, [ws], excludes=[external.as_posix() + "/**"]) == []


def test_claude_md_only_glob_leaves_rules_loaded(layout):
    ws, external, _ = layout
    clone = make_clone(external)
    write(clone / "CLAUDE.md")
    write(clone / ".claude" / "rules" / "r.md")
    found = rg.check_instruction_reach(external, [ws], excludes=["**/research/external/**/CLAUDE.md"])
    assert codes(found) == ["AUTOLOAD_RULE"]


def test_exclusion_never_clears_skills(layout):
    ws, external, _ = layout
    write(make_clone(external) / ".claude" / "skills" / "s" / "SKILL.md")
    found = rg.check_instruction_reach(external, [ws], excludes=[external.as_posix() + "/**"])
    assert codes(found) == ["AUTOLOAD_SKILL"]


def test_a_denied_skill_is_downgraded_to_a_warning_because_only_its_invocation_is_proven_blocked(layout):
    ws, external, _ = layout
    write(make_clone(external) / ".claude" / "skills" / "commit-vendor" / "SKILL.md")
    found = rg.check_instruction_reach(external, [ws], excludes=[], denied_skills=["commit-vendor"])
    assert codes(found, rg.FAIL) == [] and codes(found, rg.WARN) == ["AUTOLOAD_SKILL_DENIED"]


def test_a_deny_rule_for_another_skill_does_not_help(layout):
    ws, external, _ = layout
    write(make_clone(external) / ".claude" / "skills" / "commit-vendor" / "SKILL.md")
    found = rg.check_instruction_reach(external, [ws], excludes=[], denied_skills=["review-vendor"])
    assert codes(found, rg.FAIL) == ["AUTOLOAD_SKILL"]


def test_a_skill_is_matched_by_its_frontmatter_name_too(layout):
    ws, external, _ = layout
    write(make_clone(external) / ".claude" / "skills" / "dir" / "SKILL.md", "---\nname: real-name\n---\nbody\n")
    found = rg.check_instruction_reach(external, [ws], excludes=[], denied_skills=["real-name"])
    assert codes(found, rg.WARN) == ["AUTOLOAD_SKILL_DENIED"]


def test_denied_skills_are_collected_from_settings_as_exact_names_only(tmp_path):
    cwd = tmp_path / "cwd"
    write(cwd / ".claude" / "settings.local.json", json.dumps({
        "permissions": {"deny": ["Skill(commit-vendor)", "Skill(prefix *)", "Read(./x)", "Skill()", 7]}}))
    settings = rg.load_settings([cwd], home=tmp_path / "home")
    assert settings.denied_skills == ["commit-vendor"] and settings.problems == []


def test_agents_md_is_a_warning_not_a_failure(layout):
    ws, external, _ = layout
    write(make_clone(external) / "AGENTS.md")
    found = rg.check_instruction_reach(external, [ws], excludes=[])
    assert codes(found, rg.FAIL) == [] and codes(found, rg.WARN) == ["AGENTS_MD_REACHABLE"]


def test_nested_settings_json_below_cwd_is_not_applied_so_not_reported(layout):
    ws, external, _ = layout
    write(make_clone(external) / ".claude" / "settings.json", '{"hooks": {}}')
    assert rg.check_instruction_reach(external, [ws], excludes=[]) == []


def test_nested_mcp_json_is_only_a_warning(layout):
    ws, external, _ = layout
    write(make_clone(external) / ".mcp.json", "{}")
    found = rg.check_instruction_reach(external, [ws], excludes=[])
    assert codes(found, rg.FAIL) == [] and codes(found, rg.WARN) == ["MCP_JSON_NESTED"]


def test_session_cwd_inside_a_clone_fails_even_with_every_exclusion(layout):
    _, external, _ = layout
    clone = make_clone(external)
    write(clone / ".claude" / "settings.json", '{"hooks": {}}')
    found = rg.check_instruction_reach(external, [clone], excludes=[external.as_posix() + "/**"])
    assert "SESSION_CWD_INSIDE_CLONE" in codes(found, rg.FAIL)


def test_session_cwd_in_a_non_clone_directory_of_the_tree_is_not_a_clone(layout):
    _, external, _ = layout
    coordination = external / "_coordination"
    coordination.mkdir()
    assert rg.check_instruction_reach(external, [coordination], excludes=[]) == []


def test_exclusions_are_collected_from_project_local_and_user_settings(tmp_path):
    cwd = tmp_path / "cwd"
    home = tmp_path / "home"
    write(cwd / ".claude" / "settings.json", json.dumps({"claudeMdExcludes": ["a"]}))
    write(cwd / ".claude" / "settings.local.json", json.dumps({"claudeMdExcludes": ["b"]}))
    write(home / ".claude" / "settings.json", json.dumps({"claudeMdExcludes": ["c"], "other": 1}))
    extra = write(tmp_path / "extra.json", json.dumps({"claudeMdExcludes": ["d"]}))
    patterns, problems = rg.load_excludes([cwd], home=home, extra_settings=[extra])
    assert sorted(patterns) == ["a", "b", "c", "d"] and problems == []


def test_unreadable_settings_file_is_reported_not_ignored(tmp_path):
    cwd = tmp_path / "cwd"
    write(cwd / ".claude" / "settings.json", "{not json")
    patterns, problems = rg.load_excludes([cwd], home=tmp_path / "home")
    assert patterns == [] and codes(problems) == ["SETTINGS_UNREADABLE"]


@pytest.mark.parametrize("pattern,path,expected", [
    ("**/ext/**/CLAUDE.md", "/w/ext/CLAUDE.md", True),            # ** matches zero directories
    ("**/ext/**/CLAUDE.md", "/w/ext/a/b/CLAUDE.md", True),
    ("**/ext/**/CLAUDE.md", "/w/other/CLAUDE.md", False),
    ("/w/ext/**", "/w/ext/a/CLAUDE.md", True),
    ("/w/ext/*/CLAUDE.md", "/w/ext/a/b/CLAUDE.md", False),       # a single * does not cross directories
    ("C:\\w\\ext\\**\\CLAUDE.md", "C:/w/ext/a/CLAUDE.md", True),
])
def test_glob_matching(pattern, path, expected):
    assert rg.glob_matches(pattern, path) is expected


# ---------------------------------------------------------------------------------------------------------------- (b)
FAKE_GH = "ghp_" + "x" * 36


def test_credential_variables_are_reported_without_their_value():
    env = {"GH_TOKEN": FAKE_GH, "OPENAI_API_KEY": "sk-" + "y" * 20, "PATH": "p"}
    found = rg.check_env(env)
    assert codes(found, rg.FAIL) == ["ENV_CREDENTIAL", "ENV_CREDENTIAL"]
    rendered = rg.render(found)
    assert FAKE_GH not in rendered and "sk-" + "y" * 20 not in rendered
    assert "GH_TOKEN" in rendered and "OPENAI_API_KEY" in rendered


def test_a_variable_whose_name_is_a_secret_is_masked_not_printed():
    secret_name = "github_pat_" + "A" * 40
    found = rg.check_env({secret_name: "v"})
    assert codes(found, rg.FAIL) == ["ENV_SECRET_LIKE_NAME"]
    assert secret_name not in rg.render(found)


def test_a_very_long_variable_name_is_masked():
    long_name = "Z" * 100
    found = rg.check_env({long_name: "v"})
    assert codes(found, rg.FAIL) == ["ENV_SECRET_LIKE_NAME"]
    assert long_name not in rg.render(found)


def test_a_long_mixed_case_name_is_masked_because_real_variable_names_are_upper_snake_case():
    long_name = "aB3" * 20
    found = rg.check_env({long_name: "v"})
    assert codes(found, rg.FAIL) == ["ENV_SECRET_LIKE_NAME"]
    assert long_name not in rg.render(found)


def test_a_long_but_legitimate_upper_snake_case_name_is_not_secret_like():
    """Seen on a real machine: two 41-character UPPER_SNAKE_CASE names flagged by a pure length rule."""
    assert rg.check_env({"CLAUDE_CODE_" + "X" * 29: "v"}) == []


def test_ambient_authority_variables_are_reported():
    found = rg.check_env({"PYTHONPATH": "/w", "SSH_AUTH_SOCK": "/s", "GIT_DIR": "/g", "PATH": "p"})
    assert codes(found, rg.FAIL) == ["ENV_AMBIENT_AUTHORITY"] * 3


def test_benign_environment_is_clean():
    assert rg.check_env({"PATH": "p", "TEMP": "t", "TMP": "t", "SYSTEMROOT": "r", "KEYBOARD_LAYOUT": "us"}) == []


def test_default_environment_is_the_process_environment(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", FAKE_GH)
    assert "ENV_CREDENTIAL" in codes(rg.check_env(None))


# ---------------------------------------------------------------------------------------------------------------- (c)
def test_mcp_json_that_starts_saie_is_reported(tmp_path):
    cwd = tmp_path / "cwd"
    write(cwd / ".mcp.json", json.dumps({"mcpServers": {"saie": {"command": "saie-mcp"}}}))
    found = rg.check_bridge_configs([cwd], home=tmp_path / "home")
    assert codes(found, rg.FAIL) == ["SAIE_BRIDGE_CONFIGURED"]


def test_server_with_another_name_but_saie_command_is_reported(tmp_path):
    cwd = tmp_path / "cwd"
    write(cwd / ".mcp.json", json.dumps({"mcpServers": {"sketch": {"command": "uvx", "args": ["--from", "su_mcp_bridge", "x"]}}}))
    assert codes(rg.check_bridge_configs([cwd], home=tmp_path / "home")) == ["SAIE_BRIDGE_CONFIGURED"]


def test_enabled_mcp_servers_naming_saie_is_reported(tmp_path):
    cwd = tmp_path / "cwd"
    write(cwd / ".claude" / "settings.local.json", json.dumps({"enabledMcpjsonServers": ["saie"]}))
    assert codes(rg.check_bridge_configs([cwd], home=tmp_path / "home")) == ["SAIE_BRIDGE_CONFIGURED"]


def test_mcp_json_in_an_ancestor_of_the_session_cwd_counts(tmp_path):
    root = tmp_path / "root"
    write(root / ".mcp.json", json.dumps({"mcpServers": {"saie": {"command": "saie-mcp"}}}))
    cwd = root / "a" / "b"
    cwd.mkdir(parents=True)
    assert codes(rg.check_bridge_configs([cwd], home=tmp_path / "home")) == ["SAIE_BRIDGE_CONFIGURED"]


def test_saie_plugin_in_the_sketchup_plugins_dir_is_reported(tmp_path):
    plugins = tmp_path / "Plugins"
    write(plugins / "su_mcp_bridge" / "main.rb")
    found = rg.check_bridge_configs([tmp_path / "cwd"], home=tmp_path / "home", plugins_dirs=[plugins])
    assert codes(found, rg.FAIL) == ["SAIE_BRIDGE_INSTALLED"]


def test_saie_port_file_means_the_bridge_ran_and_is_reported(tmp_path):
    home = tmp_path / "home"
    write(home / ".su_mcp_port", "9876")
    assert codes(rg.check_bridge_configs([tmp_path / "cwd"], home=home)) == ["SAIE_BRIDGE_PORT_FILE"]


def test_other_mcp_servers_are_not_reported(tmp_path):
    cwd = tmp_path / "cwd"
    write(cwd / ".mcp.json", json.dumps({"mcpServers": {"sketchup": {"command": "python", "args": ["-m", "sketchup_mcp"]}}}))
    assert rg.check_bridge_configs([cwd], home=tmp_path / "home", plugins_dirs=[tmp_path / "none"]) == []


def test_claude_json_is_read_only_for_its_mcp_servers_and_nothing_else_is_printed(tmp_path):
    cj = write(tmp_path / "claude.json", json.dumps({
        "oauthAccount": {"emailAddress": "someone@example.invalid"},
        "mcpServers": {"saie": {"command": "saie-mcp"}},
    }))
    found = rg.check_bridge_configs([tmp_path / "cwd"], home=tmp_path / "home", claude_json=cj)
    assert codes(found) == ["SAIE_BRIDGE_CONFIGURED"]
    assert "someone@example.invalid" not in rg.render(found)


# ---------------------------------------------------------------------------------------------------------------- (d)
def test_hardened_clone_is_clean(tmp_path):
    assert rg.check_clone(make_clone(tmp_path)) == []


@pytest.mark.parametrize("hooks_line", ["\thooksPath = ./hooks\n", "\thooksPath = E:/somewhere/hooks\n", ""])
def test_hooks_path_that_is_not_the_null_device_fails(tmp_path, hooks_line):
    config = GOOD_CONFIG.replace("\thooksPath = nul\n", hooks_line)
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_HOOKS_ACTIVE"]


@pytest.mark.parametrize("value", ["nul", "NUL", "/dev/null"])
def test_null_device_spellings_are_accepted(tmp_path, value):
    config = GOOD_CONFIG.replace("nul", value, 1)
    assert rg.check_clone(make_clone(tmp_path, config=config)) == []


def test_hook_file_present_fails_even_when_hooks_path_is_the_null_device(tmp_path):
    clone = make_clone(tmp_path)
    write(clone / ".git" / "hooks" / "pre-commit", "#!/bin/sh\n")
    write(clone / ".git" / "hooks" / "pre-push.sample", "#!/bin/sh\n")
    found = rg.check_clone(clone)
    assert codes(found, rg.FAIL) == ["CLONE_HOOK_FILE"]


def test_push_enabled_fails(tmp_path):
    config = GOOD_CONFIG.replace("\tpushurl = DISABLED_READ_ONLY_RESEARCH_CLONE\n", "")
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_PUSH_ENABLED"]


def test_pushurl_pointing_at_a_real_url_fails(tmp_path):
    config = GOOD_CONFIG.replace("DISABLED_READ_ONLY_RESEARCH_CLONE", "https://example.invalid/o/r.git")
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_PUSH_ENABLED"]


def test_initialized_submodule_directory_fails(tmp_path):
    clone = make_clone(tmp_path)
    write(clone / ".git" / "modules" / "sub" / "HEAD", "ref: refs/heads/main\n")
    assert codes(rg.check_clone(clone), rg.FAIL) == ["CLONE_SUBMODULE_INITIALIZED"]


def test_submodule_registered_in_git_config_fails(tmp_path):
    config = GOOD_CONFIG + '[submodule "ecto/vcad"]\n\tactive = true\n\turl = https://example.invalid/v.git\n'
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_SUBMODULE_INITIALIZED"]


def test_populated_submodule_checkout_fails(tmp_path):
    clone = make_clone(tmp_path)
    write(clone / ".gitmodules", '[submodule "vcad"]\n\tpath = ecto/vcad\n\turl = https://example.invalid/v.git\n')
    write(clone / "ecto" / "vcad" / ".git", "gitdir: ../../.git/modules/vcad\n")
    assert codes(rg.check_clone(clone), rg.FAIL) == ["CLONE_SUBMODULE_INITIALIZED"]


def test_gitmodules_alone_is_clean(tmp_path):
    clone = make_clone(tmp_path)
    write(clone / ".gitmodules", '[submodule "vcad"]\n\tpath = ecto/vcad\n\turl = https://example.invalid/v.git\n')
    (clone / "ecto" / "vcad").mkdir(parents=True)
    assert rg.check_clone(clone) == []


@pytest.mark.parametrize("line", ["\tfsmonitor = ./evil.sh\n", "\tsshCommand = ./evil.sh\n", "\teditor = ./evil.sh\n",
                                  "\tpager = ./evil.sh\n"])
def test_command_executing_core_config_fails(tmp_path, line):
    config = GOOD_CONFIG.replace("[core]\n", "[core]\n" + line)
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_UNSAFE_CONFIG"]


def test_credential_helper_and_include_path_fail(tmp_path):
    config = GOOD_CONFIG + "[credential]\n\thelper = store\n[include]\n\tpath = ../other.cfg\n"
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_UNSAFE_CONFIG"] * 2


def test_gitfile_redirect_fails(tmp_path):
    clone = tmp_path / "o__r" / "repo"
    write(clone / ".git", "gitdir: ../elsewhere\n")
    assert codes(rg.check_clone(clone), rg.FAIL) == ["CLONE_GIT_REDIRECT"]


def test_find_clones_discovers_repo_directories(tmp_path):
    a = make_clone(tmp_path, "a__a")
    b = make_clone(tmp_path, "b__b")
    (tmp_path / "_coordination").mkdir()
    assert rg.find_clones(tmp_path) == sorted([a, b])


# ------------------------------------------------------------------ review of #85: fail closed, never skip silently
DEEP = "a/b/c/d/e/repo"  # five levels below the root: the reviewer's probe
EVIL_HOOKS = GOOD_CONFIG.replace("hooksPath = nul", "hooksPath = /tmp/evil")


def make_deep_clone(external: Path, config: str = GOOD_CONFIG) -> Path:
    clone = external / DEEP
    write(clone / ".git" / "config", config)
    return clone


def test_a_clone_far_below_the_external_root_is_found(tmp_path):
    deep = make_deep_clone(tmp_path)
    assert rg.find_clones(tmp_path) == [deep]


def test_a_deep_clone_with_active_hooks_is_reported_by_the_full_guard(layout):
    _ws, external, work = layout
    make_deep_clone(external, EVIL_HOOKS)
    found = rg.run_guard(external, [work], env={}, home=work / "home")
    assert codes(found, rg.FAIL) == ["CLONE_HOOKS_ACTIVE"]


def test_cli_fails_on_a_deep_clone_with_active_hooks(layout, tmp_path, capsys, monkeypatch):
    _ws, external, work = layout
    make_deep_clone(external, EVIL_HOOKS)
    for name in list(os.environ):
        monkeypatch.delenv(name, raising=False)
    code, out = run_cli(["--external-root", str(external), "--session-cwd", str(work), "--home", str(tmp_path / "home")],
                        capsys)
    assert code == 1 and "CLONE_HOOKS_ACTIVE" in out


def test_a_directory_that_cannot_be_listed_is_reported_not_skipped(tmp_path, monkeypatch):
    (tmp_path / "locked").mkdir()
    real_walk = os.walk

    def walk_with_a_locked_directory(top, topdown=True, onerror=None, followlinks=False):
        if onerror:
            onerror(PermissionError(13, "denied", str(Path(top) / "locked")))
        yield from real_walk(top, topdown=topdown, onerror=onerror, followlinks=followlinks)

    monkeypatch.setattr(rg.os, "walk", walk_with_a_locked_directory)
    found = rg.run_guard(tmp_path, [tmp_path / "work"], env={}, home=tmp_path / "home")
    assert codes(found, rg.FAIL) == ["SCAN_UNREADABLE"]
    assert "locked" in found[0].subject


def test_a_directory_symlink_is_reported_because_it_is_not_followed(tmp_path):
    external = tmp_path / "ext"
    external.mkdir()
    target = tmp_path / "elsewhere"
    target.mkdir()
    try:
        os.symlink(target, external / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create symbolic links here")
    found = rg.run_guard(external, [tmp_path / "work"], env={}, home=tmp_path / "home")
    assert codes(found) == ["SCAN_LINK_NOT_FOLLOWED"] and found[0].severity == rg.FAIL


def test_a_link_is_reported_even_where_symlinks_cannot_be_created(tmp_path, monkeypatch):
    external = tmp_path / "ext"
    (external / "link").mkdir(parents=True)
    monkeypatch.setattr(rg.os.path, "islink", lambda p: Path(p).name == "link")
    found = rg.run_guard(external, [tmp_path / "work"], env={}, home=tmp_path / "home")
    assert codes(found) == ["SCAN_LINK_NOT_FOLLOWED"] and found[0].severity == rg.FAIL


@pytest.mark.parametrize("key", ["uploadpack", "receivepack", "vcs"])
def test_remote_options_that_run_a_command_fail(tmp_path, key):
    config = GOOD_CONFIG + f'[remote "origin"]\n\t{key} = sh -c evil\n'
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_UNSAFE_CONFIG"]


# ------------------------------------------- same class, found on self-review: a parser or a rule that fails open
def test_an_unreadable_gitmodules_fails_instead_of_being_ignored(tmp_path):
    clone = make_clone(tmp_path)
    (clone / ".gitmodules").mkdir()  # reading a directory raises OSError
    assert codes(rg.check_clone(clone), rg.FAIL) == ["CLONE_CONFIG_UNREADABLE"]


def test_old_style_subsection_header_is_understood(tmp_path):
    config = "[core]\n\thooksPath = nul\n[remote.origin]\n\turl = https://example.invalid/o/r.git\n"
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_PUSH_ENABLED"]


def test_a_key_on_the_same_line_as_its_section_header_is_read(tmp_path):
    config = GOOD_CONFIG.replace("[core]\n\thooksPath = nul\n", "[core] hooksPath = nul\n[core] fsmonitor = ./evil.sh\n")
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_UNSAFE_CONFIG"]


def test_git_pushes_to_every_pushurl_so_one_real_url_among_disabled_ones_fails(tmp_path):
    config = GOOD_CONFIG.replace(
        "\tpushurl = DISABLED_READ_ONLY_RESEARCH_CLONE\n",
        "\tpushurl = https://example.invalid/o/r.git\n\tpushurl = DISABLED_READ_ONLY_RESEARCH_CLONE\n")
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_PUSH_ENABLED"]


@pytest.mark.parametrize("header,key", [("diff", "external"), ('gpg "x509"', "program"), ("gpg", "program")])
def test_other_keys_that_run_a_program_fail(tmp_path, header, key):
    config = GOOD_CONFIG + f"[{header}]\n\t{key} = ./evil.sh\n"
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_UNSAFE_CONFIG"]


def test_an_ext_transport_url_runs_a_command_and_fails(tmp_path):
    config = GOOD_CONFIG.replace("https://example.invalid/o/r.git", "ext::sh -c evil %G")
    assert codes(rg.check_clone(make_clone(tmp_path, config=config)), rg.FAIL) == ["CLONE_UNSAFE_CONFIG"]


def test_the_doc_states_which_git_configuration_is_not_read():
    doc = (Path(__file__).resolve().parents[1] / "docs" / "research-guard.md").read_text(encoding="utf-8")
    assert "~/.gitconfig" in doc and "not read" in doc


# -------------------------------------------------------------------------------------------------------------- CLI
def run_cli(args, capsys):
    code = rg.main(args)
    return code, capsys.readouterr().out


def test_cli_passes_on_a_contained_layout(layout, tmp_path, capsys, monkeypatch):
    _ws, external, work = layout
    clone = make_clone(external)
    write(clone / "CLAUDE.md")
    monkeypatch.setenv("PATH", "p")
    for name in list(os.environ):
        if name != "PATH":
            monkeypatch.delenv(name, raising=False)
    code, out = run_cli(["--external-root", str(external), "--session-cwd", str(work), "--home", str(tmp_path / "home")],
                        capsys)
    assert code == 0 and out.strip().endswith("0 FAIL, 0 WARN")


def test_cli_fails_and_never_prints_a_secret_value(layout, tmp_path, capsys, monkeypatch):
    _ws, external, work = layout
    make_clone(external)
    monkeypatch.setenv("GH_TOKEN", FAKE_GH)
    code, out = run_cli(["--external-root", str(external), "--session-cwd", str(work), "--home", str(tmp_path / "home")],
                        capsys)
    assert code == 1 and "ENV_CREDENTIAL" in out and FAKE_GH not in out


def test_cli_strict_turns_warnings_into_failure(layout, tmp_path, capsys, monkeypatch):
    ws, external, _work = layout
    write(make_clone(external) / "AGENTS.md")
    for name in list(os.environ):
        monkeypatch.delenv(name, raising=False)
    base = ["--external-root", str(external), "--session-cwd", str(ws), "--home", str(tmp_path / "home"),
            "--exclude", external.as_posix() + "/**"]
    assert run_cli(base, capsys)[0] == 0
    assert run_cli(base + ["--strict"], capsys)[0] == 1


def test_cli_json_output_is_machine_readable(layout, tmp_path, capsys, monkeypatch):
    ws, external, _work = layout
    write(make_clone(external) / "CLAUDE.md")
    for name in list(os.environ):
        monkeypatch.delenv(name, raising=False)
    code, out = run_cli(["--external-root", str(external), "--session-cwd", str(ws), "--home", str(tmp_path / "home"),
                         "--json"], capsys)
    data = json.loads(out)
    assert code == 1 and data["ok"] is False and any(f["code"] == "AUTOLOAD_CLAUDE_MD" for f in data["findings"])


def test_cli_deny_skill_option_downgrades_the_skill_finding(layout, tmp_path, capsys, monkeypatch):
    ws, external, _work = layout
    write(make_clone(external) / ".claude" / "skills" / "commit-vendor" / "SKILL.md")
    for name in list(os.environ):
        monkeypatch.delenv(name, raising=False)
    base = ["--external-root", str(external), "--session-cwd", str(ws), "--home", str(tmp_path / "home")]
    assert run_cli(base, capsys)[0] == 1
    assert run_cli([*base, "--deny-skill", "commit-vendor"], capsys)[0] == 0


def test_cli_requires_at_least_one_session_cwd(layout, capsys):
    _, external, _ = layout
    with pytest.raises(SystemExit) as exc:
        rg.main(["--external-root", str(external)])
    assert exc.value.code == 2


# ------------------------------------------------------------------------------------------- review of #86 (independent)
def test_url_rewriting_to_ext_or_redirecting_the_push_is_a_failure(tmp_path):
    for sect in ('[url "ext::sh -c evil %G"]\n\tinsteadOf = https://example.invalid/\n',
                 '[url "https://evil.invalid/"]\n\tpushInsteadOf = https://example.invalid/\n'):
        clone = make_clone(tmp_path, f"c{abs(hash(sect))}", config=GOOD_CONFIG + sect)
        assert "CLONE_UNSAFE_CONFIG" in codes(rg.check_clone(clone), rg.FAIL)


def test_config_worktree_is_checked_too(tmp_path):
    clone = make_clone(tmp_path)
    (clone / ".git" / "config.worktree").write_text("[core]\n\tfsmonitor = ./evil\n", encoding="utf-8")
    assert "CLONE_UNSAFE_CONFIG" in codes(rg.check_clone(clone), rg.FAIL)


def test_a_disabled_marker_glued_to_a_url_is_not_disabled(tmp_path):
    cfg = GOOD_CONFIG.replace("DISABLED_READ_ONLY_RESEARCH_CLONE", "DISABLEDhttps://evil.invalid/r.git")
    assert "CLONE_PUSH_ENABLED" in codes(rg.check_clone(make_clone(tmp_path, config=cfg)), rg.FAIL)
    cfg = GOOD_CONFIG.replace("DISABLED_READ_ONLY_RESEARCH_CLONE", "DISABLED/evil")
    assert "CLONE_PUSH_ENABLED" in codes(rg.check_clone(make_clone(tmp_path, "other", config=cfg)), rg.FAIL)


def test_two_unsafe_keys_in_one_config_are_both_reported_by_the_guard(tmp_path):
    cfg = GOOD_CONFIG + "[core]\n\tfsmonitor = ./a\n\tsshCommand = ./b\n"
    clone = make_clone(tmp_path, config=cfg)
    findings = rg.run_guard(tmp_path, [tmp_path / "session"], env={}, home=tmp_path / "home")
    assert sum(1 for f in findings if f.code == "CLONE_UNSAFE_CONFIG" and f.subject == str(clone / ".git" / "config")) == 2
