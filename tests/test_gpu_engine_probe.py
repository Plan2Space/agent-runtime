"""The engine probe driver against a real arbiter and meter; SketchUp, V-Ray and the GPU are fakes."""
from __future__ import annotations

import dataclasses
import json
import struct
import time

import pytest

from agent_runtime import gpu_engine_probe as ep
from agent_runtime.gpu import GpuArbiter
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.peak import EngineKey
from agent_runtime.gpu.telemetry import NS_PER_S

BASE, LOADED, TICKS = 2300.0, 7000.0, 40


class Clock:
    ns = 100 * NS_PER_S

    def __call__(self):
        return self.ns


VRAY_PID, SKETCHUP_PID, OTHER_PID = 111, 222, 333


class Source:
    used, util = BASE, 3.0          # ``util`` is what the vray.exe process does; ``other_util`` another process
    other_util, stamp = 0.0, 0

    def process_utilization(self, since_us):
        self.stamp += 1
        return [(VRAY_PID, int(self.util), self.stamp), (OTHER_PID, int(self.other_util), self.stamp)]

    def read(self, now_ns):
        s = make_sample(now_ns, 45.0, uuid=FAKE_UUID, used_mib=self.used)
        return s.__class__(**{**s.__dict__, "util_gpu_pct": max(self.util, self.other_util)})


def key(kind="render", **kw) -> EngineKey:
    args = {"kind": kind, "sketchup_version": "26.0.429", "vray_version": "7.0" if kind == "render" else "",
            "scene_class": "single-room", "resolution": "1600x900" if kind == "render" else "",
            "render_device": "gpu_rtx" if kind == "render" else "", "preset": "noise0.02" if kind == "render" else "",
            "gpu_uuid": FAKE_UUID, "driver": "610.88"}
    args.update(kw)
    return EngineKey(**args)


class Machine:
    """The engine as a child process: VRAM and utilisation rise while it runs and fall when it ends."""

    def __init__(self, tmp_path, kind="render", *, used=LOADED, util=95.0, rc=0, ticks=TICKS, frame_s=10.0,
                 size=(1600, 900), flags=("-rtEngine=7", "-rtNoise=0.02"), sketchup="26.0.429", vray="7.0",
                 status="OK", verdict="PASS", frames=("day_a",), log="", orphan=False, image=None, export_ticks=0,
                 busy_ticks=None, other=0.0):
        image = image or ("vray.exe" if kind == "render" else "SketchUp.exe")
        self.__dict__.update(locals())
        self.clock, self.src = Clock(), Source()
        self.arb = GpuArbiter(tmp_path / "g.sqlite", self.src, clock_ns=self.clock, wall_ns=self.clock, lease_s=300,
                              hold_settle_s=0.0, monitor_required=False, boot=lambda: None, alive=lambda pid: True)
        self.repo = tmp_path / "engine"
        self.repo.mkdir()
        for name in ("fixture.json", "scene.skp"):
            (self.repo / name).write_text("{}", encoding="utf-8")
        (self.repo / "spec.json").write_text(json.dumps({"engine": {"kind": "gpu_rtx", "noise_threshold": 0.02}}), encoding="utf-8")
        self.python = tmp_path / "python.exe"
        self.python.write_bytes(b"")
        self.out = tmp_path / "out"
        self.job = {"fixture": "fixture.json"} if kind == "build" else \
            {"render_spec": "spec.json", "skp": "scene.skp", "only": ["day_a"]}
        self.running, self.left, self.killed, self.commands, self.pid = set(), ticks, 0, [], 4242
        self.code = None

    # the child process
    def start(self, cmd, cwd, log):
        self.commands.append(cmd)
        self.run_dir = self.out / cmd[cmd.index("--run-id") + 1]
        self.running, self.src.used, self.src.util = {self.image}, self.used, self.util
        self.src.other_util = self.other          # another program starts using the GPU once the render is running
        if self.export_ticks:                      # SketchUp exporting the scene, GPU busy, before V-Ray starts
            self.running, self.src.util = {"SketchUp.exe"}, 95.0
        log.write_text(self.log, encoding="utf-8")
        return self

    def poll(self):
        return self.code

    def finish(self, code):
        self.code = code
        self.running = {"vray.exe"} if self.orphan else set()
        self.src.used, self.src.util, self.src.other_util = BASE, 3.0, 0.0
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.kind == "build":
            manifest, name = {"sketchup": {"version": self.sketchup}}, "run_manifest.json"
        else:
            (self.run_dir / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + struct.pack(">II", *self.size))
            render = {"exit_code": 0, "errors": 0, "png_written": True, "frame_s": self.frame_s,
                      "engine_args": list(self.flags)}
            manifest = {"export": {"sketchup_version": self.sketchup, "vray_version": self.vray},
                        "outputs": [{"key": k, "png": "a.png", "render": render} for k in self.frames]}
            name = "render_manifest.json"
        (self.run_dir / name).write_text(json.dumps({**manifest, "status": self.status, "verdict": self.verdict}),
                                         encoding="utf-8")

    def kill(self, proc):
        if self.code is None:
            self.killed += 1
            self.code, self.running = 1, set()
            self.src.used, self.src.util = BASE, 3.0
        return True

    def sleep(self, seconds):
        self.clock.ns += int(seconds * NS_PER_S)
        time.sleep(0.001)
        if self.commands and self.code is None:
            self.left -= 1
            gone = self.ticks - self.left
            if self.export_ticks and gone == self.export_ticks:
                self.running, self.src.util = {self.image}, self.util
            if self.busy_ticks is not None and gone == self.busy_ticks:
                self.src.util = 3.0
            if self.left <= 0:
                self.finish(self.rc)

    def table(self):
        return {n: {VRAY_PID if n == "vray.exe" else SKETCHUP_PID} for n in self.running}

    def run(self, k=None, approve=True, **kw):
        k = k or key(self.kind)
        if approve:
            self.arb.approve_probe(k, approval_ref="APROVADO HIGH " + "a" * 40, approved_by="t")
        args = {"repo": self.repo, "python": str(self.python), "out_dir": self.out, "ceiling_mib": 9000.0,
                "driver_version": lambda: "610.88", "processes": self.table, "start": self.start,
                "kill": self.kill, "clock_ns": self.clock, "sleep": self.sleep}
        args.update(kw)
        return ep.run_probe(self.arb, self.src, k, self.job, **args)

    def records(self, k=None):
        return [r["verdict"] for r in self.arb.peak_records(k or key(self.kind))]


@pytest.mark.parametrize("kind", ["render", "build"])
def test_a_clean_run_on_the_gpu_is_proven_with_the_engines_own_command(tmp_path, kind):
    m = Machine(tmp_path, kind)
    out = m.run()
    assert out["verdict"] == "PROVEN", out
    assert out["peak_delta_mib"] == pytest.approx(LOADED - BASE) and m.records() == ["PROVEN"] and m.killed == 0
    module = "p2s_engine.run" if kind == "build" else "p2s_engine.render"
    assert m.commands[0][1:3] == ["-m", module]
    assert kind == "build" or m.commands[0][-2:] == ["--only", "day_a"]


@pytest.mark.parametrize("change, verdict, word", [
    ({"util": 10.0}, "INVALID", "busy"),                                   # a CPU render: nothing on the GPU
    ({"used": BASE + 3.0}, "INVALID", "implausible"),
    ({"flags": ()}, "INVALID", "not rendered by V-Ray GPU"),
    ({"size": (800, 450)}, "INVALID", "800x450"),
    ({"sketchup": "26.1"}, "INVALID", "SketchUp is 26.1"),
    ({"vray": "7.1"}, "INVALID", "V-Ray is 7.1"),
    ({"status": "BLOCKED"}, "FAILED", "BLOCKED"),
    ({"verdict": "FAIL"}, "FAILED", "FAIL"),
    ({"frames": ()}, "FAILED", "planned"),
    ({"frame_s": None}, "FAILED", "cleanly"),
    ({"rc": 1}, "FAILED", "did not complete"),
    ({"ticks": 3}, "FAILED", "load samples"),
    ({"orphan": True}, "FAILED", "left a process behind"),
    ({"export_ticks": 20, "ticks": 60, "util": 3.0}, "INVALID", "busy"),     # only SketchUp's export used the GPU
    ({"ticks": 200, "busy_ticks": 30}, "INVALID", "busy"),                   # idle during almost all of the render
    ({"ticks": 200, "busy_ticks": 30, "frame_s": 1.0}, "INVALID", "busy"),   # whatever frame time V-Ray reports
    ({"frame_s": 100.0}, "INVALID", "watched"),
    ({"image": "SketchUp.exe"}, "INVALID", "watched"),
    ({"export_ticks": 20, "ticks": 60}, "PROVEN", ""),
])
def test_only_a_complete_run_that_used_the_gpu_is_proven(tmp_path, change, verdict, word):
    m = Machine(tmp_path, **change)
    out = m.run()
    assert out["verdict"] == verdict and word in out["detail"], out
    assert m.records() == [verdict]


def test_a_run_whose_engine_process_was_never_seen_is_failed(tmp_path):
    m = Machine(tmp_path)
    out = m.run(processes=lambda: {})
    assert out["verdict"] == "FAILED" and "not running" in out["detail"], out


def test_out_of_memory_in_the_engine_log_is_oom(tmp_path):
    m = Machine(tmp_path, rc=1, log="CUDA error: out of memory")
    assert m.run()["verdict"] == "OOM" and m.records() == ["OOM"]


def test_a_missing_manifest_is_not_proven(tmp_path):
    m = Machine(tmp_path)
    real = m.finish

    def finish(code):
        real(code)
        (m.run_dir / "render_manifest.json").unlink()
    m.finish = finish
    out = m.run()
    assert out["verdict"] == "FAILED" and "manifest" in out["detail"], out


def test_going_over_the_ceiling_kills_our_child_and_is_recorded(tmp_path):
    m = Machine(tmp_path, used=BASE + 9500.0)
    out = m.run()
    assert out["verdict"] == "ABORTED_OVER_CEILING" and m.killed == 1, out


def test_an_error_while_watching_kills_the_child_and_is_recorded(tmp_path):
    m = Machine(tmp_path)

    def processes():
        if m.commands and m.code is None:
            raise OSError("tasklist broke")
        return m.table()
    out = m.run(processes=processes)
    assert out["verdict"] == "FAILED" and "tasklist broke" in out["detail"] and m.killed == 1, out
    assert "; " in out["detail"]                                  # the meter's own detail is kept too


def test_an_interrupted_probe_kills_the_child(tmp_path):
    m = Machine(tmp_path)

    def processes():
        if m.commands:
            raise KeyboardInterrupt
        return {}
    with pytest.raises(KeyboardInterrupt):
        m.run(processes=processes)
    assert m.killed == 1


@pytest.mark.parametrize("setup, word", [
    (lambda m: m.running.add("SketchUp.exe"), "already running"),
    (lambda m: (m.repo / "spec.json").write_text("{}", encoding="utf-8"), "CPU render"),
    (lambda m: (m.repo / "scene.skp").unlink(), "skp not found"),
    (lambda m: m.job.update(only=[]), "frames"),
    (lambda m: m.python.unlink(), "engine python"),
    (lambda m: (m.out / "r1").mkdir(parents=True), "already exists"),
])
def test_what_cannot_be_measured_is_refused_and_nothing_runs(tmp_path, setup, word):
    m = Machine(tmp_path)
    setup(m)
    out = m.run(run_id="r1")
    assert out["status"] == "REFUSED" and word in out["detail"] and m.commands == [], out


@pytest.mark.parametrize("change, word", [({"driver": "611.00"}, "driver"),
                                          ({"gpu_uuid": "GPU-22222222-2222-2222-2222-222222222222"}, "another one")])
def test_a_key_of_another_machine_is_refused(tmp_path, change, word):
    m = Machine(tmp_path)
    out = m.run(key(**change))
    assert out["status"] == "REFUSED" and word in out["detail"] and m.commands == [], out


def test_without_an_approval_nothing_runs(tmp_path):
    m = Machine(tmp_path)
    out = m.run(approve=False)
    assert out["status"] == "REFUSED" and "approval" in out["detail"] and m.commands == [], out


def test_an_engine_opened_while_the_lease_was_granted_stops_the_probe_and_is_recorded(tmp_path):
    m = Machine(tmp_path)
    answers = [{}, {"vray.exe": {VRAY_PID}}]
    out = m.run(processes=lambda: answers.pop(0))
    assert out["verdict"] == "FAILED" and "while the lease" in out["detail"] and m.commands == [], out
    assert m.records() == ["FAILED"]


def test_the_command_line_exits_2_on_a_key_it_cannot_read(tmp_path, capsys):
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({"keys": [{"key_id": "x", "workload": "w",
                                          "key": dataclasses.asdict(key())}], "workloads": {}}), encoding="utf-8")
    rc = ep.main(["--keys", str(keys), "--key-id", "x", "--ceiling-mib", "1", "--gpu-arbiter-db", "d",
                  "--engine-repo", ".", "--engine-python", "p", "--out-dir", "o"])
    assert rc == 2 and json.loads(capsys.readouterr().out)["status"] == "REFUSED"


def test_a_telemetry_failure_after_the_grant_is_recorded_not_lost(tmp_path, monkeypatch):
    m = Machine(tmp_path)

    def broken(*args):
        raise OSError("nvml went away")
    monkeypatch.setattr(ep, "_measure", broken)
    out = m.run()
    assert out["status"] == "RECORDED" and out["verdict"] == "FAILED" and "nvml went away" in out["detail"], out
    assert m.records() == ["FAILED"] and m.commands == []


def test_the_process_table_is_read_once_and_by_exact_image_name(monkeypatch):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return type("P", (), {"stdout": b'"vray.exe","12","Console"\r\n"notSketchUp.exe","13","Console"\r\n'
                                         b'"VRAY.EXE","14","Console"\r\n'})()
    monkeypatch.setattr(ep.subprocess, "run", run)
    assert ep.running_images() == {"vray.exe": {12, 14}} and len(calls) == 1


# ------------------------------------------------------------------------------------- the GPU work must be vray's own
def test_another_process_keeping_the_gpu_busy_does_not_prove_a_cpu_render(tmp_path):
    m = Machine(tmp_path, util=3.0, other=100.0)          # averaged with vray's 3 % it would pass the 50 % threshold
    out = m.run()
    assert out["verdict"] == "INVALID" and "vray.exe was busy on the GPU for 0 s" in out["detail"], out


def test_two_vray_processes_at_once_are_not_attributable(tmp_path):
    m = Machine(tmp_path)
    one = m.table

    def table():
        found = one()
        if "vray.exe" in found:
            found["vray.exe"] = {VRAY_PID, OTHER_PID}
        return found
    m.table = table
    out = m.run()
    assert out["verdict"] == "INVALID" and "more than one vray.exe" in out["detail"], out


def test_without_per_process_data_nothing_is_proven(tmp_path):
    m = Machine(tmp_path)

    def broken(since_us):
        raise OSError("not supported")
    m.src.process_utilization = broken
    out = m.run()
    assert out["verdict"] in ("FAILED", "ABORTED_TELEMETRY") and m.records() == [out["verdict"]], out
    assert m.killed == 1


def test_only_newer_per_process_samples_are_asked_for(tmp_path):
    m = Machine(tmp_path)
    real, asked = m.src.process_utilization, []

    def spy(since_us):
        asked.append(since_us)
        return real(since_us)
    m.src.process_utilization = spy
    assert m.run()["verdict"] == "PROVEN"
    assert asked == sorted(asked) and asked[0] == 0 and asked[-1] > 0


@pytest.mark.parametrize("change", [{"render_device": "gpu_cuda"}, {"render_device": "cpu"}, {"preset": "noise0.01"}])
def test_a_key_for_another_device_or_preset_is_refused(tmp_path, change):
    m = Machine(tmp_path)
    out = m.run(key(**change))
    assert out["status"] == "REFUSED" and "preset" in out["detail"] and m.commands == [], out


@pytest.mark.parametrize("every, verdict", [(3, "PROVEN"), (12, "INVALID")])      # a sample each 1.5 s or each 6 s
def test_a_per_process_sample_speaks_for_two_seconds_only(tmp_path, every, verdict):
    m = Machine(tmp_path, ticks=240)
    real, calls = m.src.process_utilization, []

    def sparse(since_us):
        calls.append(since_us)
        return real(since_us) if len(calls) % every == 1 else []
    m.src.process_utilization = sparse
    out = m.run()
    assert out["verdict"] == verdict, out


def test_an_old_sample_returned_again_does_not_keep_the_process_busy(tmp_path):
    m = Machine(tmp_path)
    m.src.process_utilization = lambda since_us: [(VRAY_PID, 95, 7)]
    out = m.run()
    assert out["verdict"] == "INVALID" and "busy" in out["detail"], out


def test_a_proven_render_records_how_long_the_process_was_busy(tmp_path):
    m = Machine(tmp_path)
    out = m.run()
    assert out["verdict"] == "PROVEN", out
    stored = m.arb.peak_records(key())[0]["detail"]
    assert stored == out["detail"] and "busy_s=" in stored and "vray_s=" in stored and "frame_s=10" in stored, stored


def test_a_version_the_engine_writes_as_a_number_equals_the_keys_text(tmp_path):
    m = Machine(tmp_path, vray=72001)                                      # render_export.rb writes VRay::VERSION
    out = m.run(key(vray_version="72001"))
    assert out["verdict"] == "PROVEN", out
