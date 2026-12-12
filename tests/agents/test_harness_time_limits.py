"""Time limits of the harness on a stalled host (agent-runtime#122).

In gates that shared the machine, a `git worktree add` passed its 60 s limit and a tiny pytest run passed its
120 s one, so tests that judge a verdict failed on the host's speed, and two of those limits were reported as
something else. The stall is injected here; no test loads the machine.
"""
import subprocess
from types import SimpleNamespace

from agent_runtime.agents import harness as harness_module
from agent_runtime.agents import isolated_eval
from agent_runtime.agents.contract import Limits
from tests.agents.test_isolated_evaluator import CORRECT, _run

TINY_S = 0.001  # no interpreter starts within this: a deterministic timeout
SEEN_STALL_S = 121  # one subprocess was seen to outlast a 120 s limit


def test_a_baseline_that_times_out_says_so(tmp_path):
    res = _run(tmp_path, CORRECT, Limits(max_attempts=1, tool_timeout_s=TINY_S))
    assert res["outcome"] == "INFRA_FAILURE"
    assert "baseline tests timed out" in res["error"], res["error"]


def test_an_evaluator_timeout_is_named_in_the_error(tmp_path, monkeypatch):
    real = harness_module.run_bounded

    def slow_judge(argv, cwd, timeout_s, env, **kw):
        return real(argv, cwd, TINY_S if "-I" in argv else timeout_s, env, **kw)

    monkeypatch.setattr(harness_module, "run_bounded", slow_judge)
    res = _run(tmp_path, CORRECT)
    assert res["outcome"] == "FUNCTIONAL_FAILURE"  # the verdict policy is unchanged; only the reason is told
    assert "timed out" in res["error"], res["error"]


def test_a_stalled_host_does_not_change_the_verdict_of_a_correct_change(tmp_path, monkeypatch):
    # every subprocess of the harness behaves as if it took SEEN_STALL_S: a shorter limit expires
    real_run, real_bounded = subprocess.run, harness_module.run_bounded

    def stalled_run(argv, *args, timeout=None, **kw):
        if timeout is not None and timeout < SEEN_STALL_S:
            raise subprocess.TimeoutExpired(argv, timeout)
        return real_run(argv, *args, timeout=timeout, **kw)

    def stalled_bounded(argv, cwd, timeout_s, env, **kw):
        return real_bounded(argv, cwd, TINY_S if timeout_s < SEEN_STALL_S else timeout_s, env, **kw)

    stalled = SimpleNamespace(run=stalled_run, TimeoutExpired=subprocess.TimeoutExpired,
                              SubprocessError=subprocess.SubprocessError,
                              CompletedProcess=subprocess.CompletedProcess)
    monkeypatch.setattr(harness_module, "subprocess", stalled)
    monkeypatch.setattr(isolated_eval, "subprocess", stalled)
    monkeypatch.setattr(harness_module, "run_bounded", stalled_bounded)
    res = _run(tmp_path, CORRECT)
    assert res["outcome"] == "SUCCESS", (res["outcome"], res.get("error"))
