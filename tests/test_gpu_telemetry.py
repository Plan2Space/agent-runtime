"""GPU telemetry: unavailable stays unavailable, identity is checked, nothing writes to the hardware."""

import ast
import math
import os
import re
import sys
from pathlib import Path

import pytest

from agent_runtime.gpu import nvml
from agent_runtime.gpu.fake import FAKE_UUID, make_sample
from agent_runtime.gpu.nvml import NvmlError, NvmlSource
from agent_runtime.gpu.telemetry import NS_PER_S, Quality, grade, invalid_sample

NOW = 1_000 * NS_PER_S


class FakeBackend:
    """A stand-in for NVML. Fields set to an exception are raised when read."""

    def __init__(self, devices=None, **overrides):
        self.devices = devices if devices is not None else [FAKE_UUID]
        self.values = {"name": "Fake GPU", "temperature_c": 55.0, "memory_mib": (16303.0, 4000.0), "utilization_pct": 12.0,
                       "power_w": 120.0, "power_limit_w": 360.0, "fan_pct": 33.0}
        self.values.update(overrides)
        self.init_calls = 0

    def init(self):
        self.init_calls += 1

    def device_count(self):
        return len(self.devices)

    def handle(self, index):
        return index

    def uuid(self, handle):
        return self.devices[handle]

    def _get(self, key):
        v = self.values[key]
        if isinstance(v, Exception):
            raise v
        return v

    def name(self, handle): return self._get("name")
    def temperature_c(self, handle): return self._get("temperature_c")
    def memory_mib(self, handle): return self._get("memory_mib")
    def utilization_pct(self, handle): return self._get("utilization_pct")
    def power_w(self, handle): return self._get("power_w")
    def power_limit_w(self, handle): return self._get("power_limit_w")
    def fan_pct(self, handle): return self._get("fan_pct")


def test_healthy_gpu_reads_a_valid_sample():
    s = NvmlSource(backend=FakeBackend()).read(NOW)
    assert s.quality is Quality.VALID and s.uuid == FAKE_UUID and s.temp_c == 55.0
    assert s.vram_free_mib == pytest.approx(16303.0 - 4000.0)
    assert s.age_s(NOW + 3 * NS_PER_S) == 3.0


def test_missing_nvml_library_is_an_invalid_sample_not_an_exception(monkeypatch):
    def boom(*_a, **_k):
        raise nvml.NvmlUnavailable("cannot load nvml.dll")
    monkeypatch.setattr(nvml, "NvmlLibrary", boom)
    s = NvmlSource().read(NOW)
    assert s.quality is Quality.INVALID and s.temp_c is None and "NVML unavailable" in s.notes[0]


def test_unsupported_optional_metrics_are_none_never_zero():
    not_supported = NvmlError("nvmlDeviceGetFanSpeed", nvml.NVML_ERROR_NOT_SUPPORTED)
    s = NvmlSource(backend=FakeBackend(fan_pct=not_supported, power_limit_w=not_supported)).read(NOW)
    assert s.quality is Quality.PARTIAL
    assert s.fan_pct is None and s.power_limit_w is None
    assert any("fan" in n for n in s.notes)


def test_temperature_failure_makes_the_sample_invalid():
    s = NvmlSource(backend=FakeBackend(temperature_c=NvmlError("nvmlDeviceGetTemperature", 15))).read(NOW)
    assert s.quality is Quality.INVALID and s.temp_c is None


def test_nvml_error_from_init_is_contained():
    be = FakeBackend()
    be.init = lambda: (_ for _ in ()).throw(NvmlError("nvmlInit_v2", 9))
    s = NvmlSource(backend=be).read(NOW)
    assert s.quality is Quality.INVALID and "nvmlInit_v2" in s.notes[0]


def test_unexpected_exception_is_contained():
    be = FakeBackend(temperature_c=RuntimeError("driver crashed"))
    s = NvmlSource(backend=be).read(NOW)
    assert s.quality is Quality.INVALID and "RuntimeError" in s.notes[0]


def test_wrong_uuid_is_not_found_and_blocks():
    s = NvmlSource(expected_uuid="GPU-OTHER", backend=FakeBackend()).read(NOW)
    assert s.quality is Quality.INVALID and "not found" in s.notes[0]


def test_picks_the_expected_gpu_among_several_by_uuid_not_by_index():
    be = FakeBackend(devices=["GPU-A", "GPU-B"])
    s = NvmlSource(expected_uuid="GPU-B", backend=be).read(NOW)
    assert s.uuid == "GPU-B" and s.quality is Quality.VALID


def test_several_gpus_without_an_expected_uuid_is_ambiguous():
    s = NvmlSource(backend=FakeBackend(devices=["GPU-A", "GPU-B"])).read(NOW)
    assert s.quality is Quality.INVALID and "ambiguous" in s.notes[0]


def test_no_gpu_at_all():
    s = NvmlSource(backend=FakeBackend(devices=[])).read(NOW)
    assert s.quality is Quality.INVALID


@pytest.mark.parametrize("temp", [float("nan"), float("inf"), -5.0, 0.0, 130.0, None])
def test_implausible_temperatures_are_invalid(temp):
    fields = {"uuid": FAKE_UUID, "temp_c": temp, "vram_total_mib": 16303.0, "vram_used_mib": 100.0}
    q, notes = grade(fields, expected_uuid=None)
    assert q is Quality.INVALID and notes


@pytest.mark.parametrize("total,used", [(16303.0, 20000.0), (0.0, 0.0), (16303.0, -1.0), (None, 1.0), (16303.0, math.nan)])
def test_inconsistent_vram_is_invalid(total, used):
    q, _ = grade({"uuid": FAKE_UUID, "temp_c": 50.0, "vram_total_mib": total, "vram_used_mib": used}, expected_uuid=None)
    assert q is Quality.INVALID


def test_future_sample_reads_as_infinitely_old():
    s = make_sample(NOW + 10 * NS_PER_S, 50.0)
    assert s.age_s(NOW) == math.inf


def test_invalid_sample_carries_no_numbers():
    s = invalid_sample(NOW, "nvml", "x")
    assert s.temp_c is None and s.vram_free_mib is None and s.power_w is None


def test_the_allowlist_holds_only_read_functions():
    assert nvml.ALLOWED_FUNCTIONS and all(f.startswith(("nvmlInit", "nvmlDeviceGet")) for f in nvml.ALLOWED_FUNCTIONS)
    assert not any(re.match(r"nvmlDevice(Set|Reset|Clear|Enable|Disable|Validate|Register)", f) for f in nvml.ALLOWED_FUNCTIONS)


def test_no_nvml_name_in_the_module_source_escapes_the_allowlist():
    """Walks the syntax tree: any string, attribute or getattr that names an NVML function must be on the allowlist,
    however it is quoted or reached (single quotes, ``self._lib.nvmlDeviceSet...``, ``getattr``)."""
    tree = ast.parse(Path(nvml.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"nvml[A-Za-z0-9_]+", node.value):
            names.add(node.value)
        if isinstance(node, ast.Attribute) and node.attr.startswith("nvml"):
            names.add(node.attr)
    assert names, "expected the module to name its NVML calls"
    assert names <= nvml.ALLOWED_FUNCTIONS, f"outside the allowlist: {sorted(names - nvml.ALLOWED_FUNCTIONS)}"
    getattr_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr"]
    in_call = [n for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef) and fn.name == "_call"
               for n in ast.walk(fn) if n in getattr_calls]
    assert len(getattr_calls) == len(in_call) == 1, "getattr on the library is allowed only inside _call"


def test_call_refuses_any_function_off_the_allowlist():
    lib = FakeLib()
    be = nvml.NvmlLibrary(lib=lib)
    for forbidden in ("nvmlDeviceSetPowerManagementLimit", "nvmlDeviceSetDefaultFanSpeed_v2", "nvmlDeviceResetGpuLockedClocks"):
        with pytest.raises(ValueError):
            be._call(forbidden, 1)
    assert lib.calls == []


class FakeLib:
    """Stands in for the loaded DLL. Output arguments are filled through ``byref(x)._obj`` like the driver would."""

    def __init__(self):
        self.calls, self.codes, self.sensor, self.init_count = [], {}, None, 0
        mib = 1024 * 1024
        self.impl = {
            "nvmlInit_v2": self._init,
            "nvmlDeviceGetCount_v2": lambda out: self._set(out, value=1),
            "nvmlDeviceGetHandleByIndex_v2": lambda i, out: self._set(out, value=1234),
            "nvmlDeviceGetUUID": lambda h, buf, n: setattr(buf, "value", b"GPU-AAAA") or 0,
            "nvmlDeviceGetName": lambda h, buf, n: setattr(buf, "value", b"Fake RTX") or 0,
            "nvmlDeviceGetTemperature": self._temperature,
            "nvmlDeviceGetMemoryInfo": lambda h, out: self._set(out, total=16000 * mib, free=11000 * mib, used=5000 * mib),
            "nvmlDeviceGetUtilizationRates": lambda h, out: self._set(out, gpu=33, memory=77),
            "nvmlDeviceGetPowerUsage": lambda h, out: self._set(out, value=123456),
            "nvmlDeviceGetPowerManagementLimit": lambda h, out: self._set(out, value=360000),
            "nvmlDeviceGetFanSpeed": lambda h, out: self._set(out, value=42),
        }

    def _init(self):
        self.init_count += 1
        return 0

    def _temperature(self, h, sensor, out):
        self.sensor = sensor.value
        return self._set(out, value=61)

    def _set(self, out, **fields):
        for key, value in fields.items():
            setattr(out._obj, key, value)
        return 0

    def __getattr__(self, name):
        if name not in self.impl:
            raise AttributeError(name)

        def call(*args):
            self.calls.append(name)
            if name in self.codes:
                return self.codes[name]
            return self.impl[name](*args)
        return call


def test_the_ctypes_layer_converts_every_unit_and_field_correctly():
    be = nvml.NvmlLibrary(lib=(lib := FakeLib()))
    be.init()
    h = be.handle(0)
    assert be.uuid(h) == "GPU-AAAA" and be.name(h) == "Fake RTX" and be.device_count() == 1
    assert be.temperature_c(h) == 61.0 and lib.sensor == nvml.NVML_TEMPERATURE_GPU == 0
    assert be.memory_mib(h) == (16000.0, 5000.0)                    # total then USED (not free), MiB not MB
    assert be.utilization_pct(h) == 33.0                            # the GPU figure, not the memory one
    assert be.power_w(h) == pytest.approx(123.456) and be.power_limit_w(h) == 360.0
    assert be.fan_pct(h) == 42.0


def test_a_real_looking_sample_goes_through_source_with_the_right_numbers():
    s = NvmlSource(backend=nvml.NvmlLibrary(lib=FakeLib())).read(NOW)
    assert s.quality is Quality.VALID and (s.vram_total_mib, s.vram_used_mib, s.vram_free_mib) == (16000.0, 5000.0, 11000.0)
    assert s.temp_c == 61.0 and s.util_gpu_pct == 33.0 and s.power_w == pytest.approx(123.456) and s.fan_pct == 42.0


@pytest.mark.parametrize("code", [1, 2, 9, 15, 999])
def test_every_nonzero_nvml_status_is_an_error_not_swallowed(code):
    lib = FakeLib()
    lib.codes["nvmlDeviceGetTemperature"] = code
    be = nvml.NvmlLibrary(lib=lib)
    with pytest.raises(NvmlError) as err:
        be.temperature_c(be.handle(0))
    assert err.value.code == code


def test_a_driver_reset_makes_the_next_read_start_a_new_session():
    lib = FakeLib()
    source = NvmlSource(backend=nvml.NvmlLibrary(lib=lib))
    assert source.read(NOW).quality is Quality.VALID and lib.init_count == 1
    lib.codes["nvmlDeviceGetCount_v2"] = nvml.NVML_ERROR_UNINITIALIZED
    assert source.read(NOW).quality is Quality.INVALID
    del lib.codes["nvmlDeviceGetCount_v2"]
    assert source.read(NOW).quality is Quality.VALID and lib.init_count == 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows search order")
def test_the_windows_library_is_loaded_by_absolute_path():
    path = nvml._library_path() if os.path.isfile(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvml.dll")) else None
    if path is None:
        pytest.skip("no nvml.dll on this host")
    assert os.path.isabs(path) and path.lower().endswith("nvml.dll")


@pytest.mark.skipif(sys.platform != "win32", reason="reads the real driver; Windows host only")
def test_real_driver_read_is_read_only_and_sane():
    try:
        nvml.NvmlLibrary()
    except nvml.NvmlUnavailable:
        pytest.skip("no NVML on this host")
    s = NvmlSource().read(NOW)
    if s.quality is Quality.INVALID:
        pytest.skip(f"no usable GPU here: {s.notes}")
    assert s.uuid.startswith("GPU-") and 0 < s.temp_c < 125 and s.vram_total_mib > 1000


def test_without_the_dll_in_a_known_folder_windows_refuses_instead_of_searching_by_name(monkeypatch):
    monkeypatch.setattr(nvml.sys, "platform", "win32")
    monkeypatch.setattr(nvml.os.path, "isfile", lambda _p: False)
    with pytest.raises(nvml.NvmlUnavailable):
        nvml._library_path()
