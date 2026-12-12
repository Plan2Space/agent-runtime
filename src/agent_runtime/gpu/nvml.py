"""Read-only NVML access through ctypes (P2S-GPU-RESOURCE-SAFETY-001, GPU-R02).

Why ctypes and not ``pynvml``: the runtime has no third-party dependencies, and the NVML library
ships with the NVIDIA driver (``nvml.dll`` in System32 on Windows).

Contract:
- Only ``nvmlDeviceGet*`` reads. There is no call that writes: no power limit, clocks, fan curve or
  persistence mode. A test greps this module to keep it that way.
- Every function maps an NVML status to ``NvmlError``. ``NOT_SUPPORTED`` on an optional metric means
  "this board does not expose it" and becomes ``None`` in the sample, not an error.
- ``NvmlSource.read`` never raises. Library missing, init failure, no device, an ambiguous device or
  an identity mismatch all become an ``INVALID`` sample that says why.
- The device is chosen by UUID. Without an expected UUID, exactly one GPU is accepted; with several,
  the identity is ambiguous and the sample is invalid.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Protocol

from .telemetry import GpuSample, Quality, grade, invalid_sample

NVML_SUCCESS = 0
NVML_ERROR_UNINITIALIZED = 1
NVML_ERROR_NOT_SUPPORTED = 3
NVML_ERROR_NOT_FOUND = 6
NVML_ERROR_INSUFFICIENT_SIZE = 7

# The ONLY NVML entry points this module may call. ``_call`` refuses anything else, so a write-type function
# (``nvmlDeviceSet*``, ``Reset*``, ...) cannot be reached even by mistake; a test also scans this file's AST.
ALLOWED_FUNCTIONS = frozenset({
    "nvmlInit_v2", "nvmlDeviceGetCount_v2", "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetUUID", "nvmlDeviceGetName",
    "nvmlDeviceGetTemperature", "nvmlDeviceGetMemoryInfo", "nvmlDeviceGetUtilizationRates", "nvmlDeviceGetPowerUsage",
    "nvmlDeviceGetPowerManagementLimit", "nvmlDeviceGetFanSpeed", "nvmlDeviceGetProcessUtilization",
})
NVML_TEMPERATURE_GPU = 0
_MIB = 1024 * 1024


class NvmlError(Exception):
    def __init__(self, function: str, code: int):
        super().__init__(f"{function} failed with NVML status {code}")
        self.function = function
        self.code = code

    @property
    def not_supported(self) -> bool:
        return self.code == NVML_ERROR_NOT_SUPPORTED


class NvmlUnavailable(Exception):
    """The NVML library could not be loaded on this host."""


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _ProcessUtilization(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("timeStamp", ctypes.c_ulonglong), ("smUtil", ctypes.c_uint),
                ("memUtil", ctypes.c_uint), ("encUtil", ctypes.c_uint), ("decUtil", ctypes.c_uint)]


class Backend(Protocol):
    """What ``NvmlSource`` needs. ``NvmlLibrary`` implements it with ctypes; tests implement it with fakes."""

    def init(self) -> None: ...
    def device_count(self) -> int: ...
    def handle(self, index: int) -> object: ...
    def uuid(self, handle: object) -> str: ...
    def name(self, handle: object) -> str: ...
    def temperature_c(self, handle: object) -> float: ...
    def memory_mib(self, handle: object) -> tuple[float, float]: ...
    def utilization_pct(self, handle: object) -> float: ...
    def power_w(self, handle: object) -> float: ...
    def power_limit_w(self, handle: object) -> float: ...
    def fan_pct(self, handle: object) -> float: ...
    def process_utilization(self, handle: object, since_us: int) -> list[tuple[int, int, int]]: ...


def _library_path() -> str:
    """An absolute path on Windows: a bare ``nvml.dll`` would be searched in the Python directory first."""
    if sys.platform != "win32":
        return "libnvidia-ml.so.1"
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    for candidate in (os.path.join(root, "System32", "nvml.dll"),
                      r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll"):
        if os.path.isfile(candidate):
            return candidate
    raise NvmlUnavailable("nvml.dll not found in System32 or NVSMI")


class NvmlLibrary:
    def __init__(self, library_name: str | None = None, *, lib: object | None = None):
        """``lib`` lets a test supply a stand-in for the loaded DLL; production code never passes it."""
        if lib is not None:
            self._lib = lib
        else:
            name = library_name or _library_path()
            try:
                self._lib = ctypes.CDLL(name)
            except OSError as exc:
                raise NvmlUnavailable(f"cannot load {name}: {exc}") from exc
        self._ready = False

    def _call(self, function: str, *args) -> None:
        if function not in ALLOWED_FUNCTIONS:
            raise ValueError(f"NVML function {function!r} is not on the read-only allowlist")
        fn = getattr(self._lib, function, None)
        if fn is None:
            raise NvmlError(function, NVML_ERROR_NOT_SUPPORTED)
        code = fn(*args)
        if code != NVML_SUCCESS:
            if code == NVML_ERROR_UNINITIALIZED:
                self._ready = False          # the driver was reset under us: the next read starts the session again
            raise NvmlError(function, code)

    def init(self) -> None:
        if self._ready:
            return
        self._call("nvmlInit_v2")
        self._ready = True

    def device_count(self) -> int:
        n = ctypes.c_uint()
        self._call("nvmlDeviceGetCount_v2", ctypes.byref(n))
        return n.value

    def handle(self, index: int) -> object:
        h = ctypes.c_void_p()
        self._call("nvmlDeviceGetHandleByIndex_v2", ctypes.c_uint(index), ctypes.byref(h))
        return h

    def uuid(self, handle: object) -> str:
        buf = ctypes.create_string_buffer(96)
        self._call("nvmlDeviceGetUUID", handle, buf, ctypes.c_uint(96))
        return buf.value.decode("ascii", "replace")

    def name(self, handle: object) -> str:
        buf = ctypes.create_string_buffer(96)
        self._call("nvmlDeviceGetName", handle, buf, ctypes.c_uint(96))
        return buf.value.decode("ascii", "replace")

    def temperature_c(self, handle: object) -> float:
        t = ctypes.c_uint()
        self._call("nvmlDeviceGetTemperature", handle, ctypes.c_uint(NVML_TEMPERATURE_GPU), ctypes.byref(t))
        return float(t.value)

    def memory_mib(self, handle: object) -> tuple[float, float]:
        m = _Memory()
        self._call("nvmlDeviceGetMemoryInfo", handle, ctypes.byref(m))
        return m.total / _MIB, m.used / _MIB

    def utilization_pct(self, handle: object) -> float:
        u = _Utilization()
        self._call("nvmlDeviceGetUtilizationRates", handle, ctypes.byref(u))
        return float(u.gpu)

    def power_w(self, handle: object) -> float:
        mw = ctypes.c_uint()
        self._call("nvmlDeviceGetPowerUsage", handle, ctypes.byref(mw))
        return mw.value / 1000.0

    def power_limit_w(self, handle: object) -> float:
        mw = ctypes.c_uint()
        self._call("nvmlDeviceGetPowerManagementLimit", handle, ctypes.byref(mw))
        return mw.value / 1000.0

    def fan_pct(self, handle: object) -> float:
        p = ctypes.c_uint()
        self._call("nvmlDeviceGetFanSpeed", handle, ctypes.byref(p))
        return float(p.value)


    def process_utilization(self, handle: object, since_us: int) -> list[tuple[int, int, int]]:
        """(pid, SM utilisation %, timestamp us) of the samples newer than ``since_us``; [] when there are none."""
        count = ctypes.c_uint(0)
        buf = None
        for _ in range(3):                   # the number of processes can grow between the two calls
            try:
                self._call("nvmlDeviceGetProcessUtilization", handle, buf, ctypes.byref(count),
                           ctypes.c_ulonglong(since_us))
            except NvmlError as exc:
                if exc.code == NVML_ERROR_NOT_FOUND:
                    return []
                if exc.code != NVML_ERROR_INSUFFICIENT_SIZE:
                    raise
                count = ctypes.c_uint(count.value + 8)
                buf = (_ProcessUtilization * count.value)()
                continue
            return [] if buf is None else [(s.pid, s.smUtil, s.timeStamp) for s in buf[:count.value]]
        raise NvmlError("nvmlDeviceGetProcessUtilization", NVML_ERROR_INSUFFICIENT_SIZE)


class NvmlSource:
    """Reads one GPU, chosen by UUID. Keeps the NVML session open between reads."""

    source_name = "nvml"

    def __init__(self, expected_uuid: str | None = None, backend: Backend | None = None):
        self._expected = expected_uuid
        self._backend = backend
        self._load_error: str | None = None

    def _get_backend(self) -> Backend | None:
        if self._backend is None and self._load_error is None:
            try:
                self._backend = NvmlLibrary()
            except NvmlUnavailable as exc:
                self._load_error = str(exc)
        return self._backend

    def read(self, now_ns: int) -> GpuSample:
        be = self._get_backend()
        if be is None:
            return invalid_sample(now_ns, self.source_name, f"NVML unavailable: {self._load_error}")
        try:
            be.init()
            handle, error = self._pick(be)
            if handle is None:
                return invalid_sample(now_ns, self.source_name, error or "no GPU")
            return self._sample(be, handle, now_ns)
        except NvmlError as exc:
            return invalid_sample(now_ns, self.source_name, f"NVML error: {exc}")
        except Exception as exc:  # a source must never take the caller down
            return invalid_sample(now_ns, self.source_name, f"unexpected error reading NVML: {type(exc).__name__}: {exc}")

    def process_utilization(self, since_us: int) -> list[tuple[int, int, int]]:
        """Per process utilisation of the GPU ``read`` picks. Unlike ``read`` it raises when it cannot tell."""
        be = self._get_backend()
        if be is None:
            raise NvmlUnavailable(f"NVML unavailable: {self._load_error}")
        be.init()
        handle, error = self._pick(be)
        if handle is None:
            raise NvmlUnavailable(error or "no GPU")
        return be.process_utilization(handle, since_us)

    def _pick(self, be: Backend) -> tuple[object | None, str | None]:
        count = be.device_count()
        if count == 0:
            return None, "NVML reports no GPU"
        if self._expected is None:
            if count > 1:
                return None, f"{count} GPUs and no expected UUID: identity is ambiguous"
            return be.handle(0), None
        for index in range(count):
            h = be.handle(index)
            if be.uuid(h) == self._expected:
                return h, None
        return None, f"GPU with UUID {self._expected} not found among {count} device(s)"

    def _sample(self, be: Backend, handle: object, now_ns: int) -> GpuSample:
        notes: list[str] = []

        def optional(label: str, fn) -> float | None:
            try:
                return fn(handle)
            except NvmlError as exc:
                notes.append(f"{label}: {'not supported' if exc.not_supported else exc}")
                return None

        uuid = be.uuid(handle)
        name = optional("name", be.name)
        temp = optional("temperature", be.temperature_c)
        memory = optional("memory", be.memory_mib)
        fields = {
            "uuid": uuid,
            "temp_c": temp,
            "vram_total_mib": memory[0] if memory else None,
            "vram_used_mib": memory[1] if memory else None,
            "util_gpu_pct": optional("utilization", be.utilization_pct),
            "power_w": optional("power", be.power_w),
            "power_limit_w": optional("power limit", be.power_limit_w),
            "fan_pct": optional("fan", be.fan_pct),
        }
        quality, graded = grade(fields, expected_uuid=self._expected)
        return GpuSample(uuid=uuid, name=name, taken_ns=now_ns, source=self.source_name, quality=quality,
                         temp_c=fields["temp_c"], vram_total_mib=fields["vram_total_mib"],
                         vram_used_mib=fields["vram_used_mib"], util_gpu_pct=fields["util_gpu_pct"],
                         power_w=fields["power_w"], power_limit_w=fields["power_limit_w"],
                         fan_pct=fields["fan_pct"], notes=tuple(notes) + graded)


__all__ = ["NvmlSource", "NvmlLibrary", "NvmlError", "NvmlUnavailable", "Backend", "Quality"]
