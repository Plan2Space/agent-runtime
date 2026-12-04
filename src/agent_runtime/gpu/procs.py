"""Is a process alive? Answered without ever signalling it.

On Windows ``os.kill`` does not probe (signal 0 is ``CTRL_C_EVENT`` there, and any other value calls
``TerminateProcess``), so the check uses ``OpenProcess`` with query-only rights and ``GetExitCodeProcess``. On POSIX,
signal 0 is a pure probe. This module never terminates, suspends or modifies a process (GPU-R08).

The check fails to the safe side: only an explicit "no such process" answer means gone. Any other failure
(out of memory, out of resources, a protected process) reads as alive, because a lease taken from a living holder
is the dangerous mistake.
"""

from __future__ import annotations

import os
import sys

_STILL_ACTIVE = 259
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000     # query only: no terminate, no suspend, no read of memory
_ERROR_INVALID_PARAMETER = 87                    # what OpenProcess returns for a pid that does not exist
_MAX_PID = 2**32 - 1


def pid_alive(pid: int) -> bool:
    if pid <= 0 or pid > _MAX_PID:
        return False
    if sys.platform == "win32":
        return _alive_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True            # exists, owned by someone else
    return True


def _alive_windows(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # only "invalid parameter" means the pid does not exist; every other failure is "cannot tell": alive
        return ctypes.get_last_error() != _ERROR_INVALID_PARAMETER
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True        # cannot tell: treat as alive, the safe side for a lease
        return code.value == _STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def boot_epoch_s() -> int | None:
    """When this machine booted, in wall-clock seconds, or ``None`` if it cannot be told. Two readings of the same
    boot agree within a few seconds; a different boot differs by far more. Used to know that monotonic times written
    before a reboot mean nothing now."""
    import time
    try:
        if sys.platform == "win32":
            import ctypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetTickCount64.restype = ctypes.c_ulonglong
            return int(time.time() - k32.GetTickCount64() / 1000.0)
        with open("/proc/stat", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("btime "):
                    return int(line.split()[1])
    except (OSError, ValueError, AttributeError):
        return None
    return None


def process_start_time(pid: int) -> int | None:
    """When the process with this pid started, as an integer that is stable for that process and different for a later
    process that reuses the pid. ``None`` when it cannot be told: callers then trust the pid alone (the safe side)."""
    if pid <= 0 or pid > _MAX_PID:
        return None
    try:
        if sys.platform == "win32":
            return _start_windows(pid)
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as fh:
            return int(fh.read().rsplit(")", 1)[1].split()[19])      # field 22: starttime, in clock ticks
    except (OSError, ValueError, IndexError):
        return None


def _start_windows(pid: int) -> int | None:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
        if not k32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return (created.dwHighDateTime << 32) | created.dwLowDateTime
    finally:
        k32.CloseHandle(handle)
