"""pid_alive and boot_epoch_s: the probe never needs a right to end a process and fails to the safe side."""

import ctypes
import os
import subprocess
import sys
import time

import pytest

from agent_runtime.gpu import procs

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="exercises the Windows probe with a stand-in kernel32")


class Fn:
    """A callable that, like a ctypes function, accepts ``restype`` and ``argtypes``."""

    def __init__(self, f):
        self._f = f

    def __call__(self, *args):
        return self._f(*args)


class FakeKernel32:
    """What ``OpenProcess`` and friends would answer. ``handle`` 0 means the call failed with ``error``."""

    def __init__(self, handle=1234, error=0, exit_code=259, exit_ok=True):
        self.handle, self.error, self.exit_code, self.exit_ok = handle, error, exit_code, exit_ok
        self.access, self.closed = None, False
        self.OpenProcess = Fn(self._open)
        self.GetExitCodeProcess = Fn(self._exit)
        self.CloseHandle = Fn(self._close)

    def _open(self, access, inherit, pid):
        self.access = access
        return self.handle

    def _exit(self, handle, ref):
        if self.exit_ok:
            ref._obj.value = self.exit_code
        return 1 if self.exit_ok else 0

    def _close(self, handle):
        self.closed = True
        return 1


def probe(monkeypatch, fake, pid=4242):
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_k: fake)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: fake.error)
    return procs.pid_alive(pid)


def test_the_probe_asks_for_query_rights_only(monkeypatch):
    fake = FakeKernel32()
    assert probe(monkeypatch, fake) is True
    assert fake.access == 0x1000 == procs._PROCESS_QUERY_LIMITED_INFORMATION
    assert fake.access & 0x0001 == 0, "PROCESS_TERMINATE must never be requested"
    assert fake.closed


def test_a_process_that_has_exited_is_dead(monkeypatch):
    assert probe(monkeypatch, FakeKernel32(exit_code=0)) is False


def test_a_process_still_running_is_alive(monkeypatch):
    assert probe(monkeypatch, FakeKernel32(exit_code=259)) is True


def test_a_pid_that_does_not_exist_is_dead(monkeypatch):
    assert probe(monkeypatch, FakeKernel32(handle=0, error=87)) is False


@pytest.mark.parametrize("error", [5, 8, 1450, 6, 1, 0])
def test_any_other_failure_reads_as_alive(monkeypatch, error):
    """Access denied, out of memory, out of resources: 'cannot tell' must never become 'gone'."""
    assert probe(monkeypatch, FakeKernel32(handle=0, error=error)) is True


def test_a_failing_exit_code_query_reads_as_alive(monkeypatch):
    assert probe(monkeypatch, FakeKernel32(exit_ok=False)) is True


@pytest.mark.parametrize("pid", [0, -1, 2**32, 2**32 + os.getpid()])
def test_a_pid_outside_the_real_range_is_not_aliased_to_another_process(pid):
    assert procs.pid_alive(pid) is False


def test_the_real_probe_sees_this_process_and_a_finished_child():
    assert procs.pid_alive(os.getpid())
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert not procs.pid_alive(child.pid)


def test_the_boot_time_is_stable_between_two_readings():
    first = procs.boot_epoch_s()
    time.sleep(0.2)
    second = procs.boot_epoch_s()
    assert isinstance(first, int) and abs(first - second) <= 5
    assert 0 < first < time.time()


def test_a_failing_boot_query_is_unknown_not_a_guess(monkeypatch):
    class Broken:
        def __getattr__(self, name):
            raise OSError("no")

    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_k: Broken())
    assert procs.boot_epoch_s() is None
