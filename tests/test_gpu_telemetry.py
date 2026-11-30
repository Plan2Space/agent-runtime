"""GPU telemetry: unavailable stays unavailable, identity is checked, nothing writes to the hardware."""

import math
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


def test_the_nvml_module_never_writes_to_the_hardware():
    src = Path(nvml.__file__).read_text(encoding="utf-8")
    calls = set(re.findall(r'"(nvml[A-Za-z0-9_]+)"', src))
    assert calls, "expected the module to name its NVML calls"
    writes = {c for c in calls if re.match(r"nvmlDevice(Set|Reset|Clear|Enable|Disable)", c)}
    assert not writes, f"write-type NVML calls found: {sorted(writes)}"
    assert all(c.startswith(("nvmlInit", "nvmlDeviceGet")) for c in calls), sorted(calls)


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
