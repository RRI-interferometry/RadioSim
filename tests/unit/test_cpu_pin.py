"""The test session runs under the pinned OpenBLAS kernel and NumPy dispatch."""

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np
import pytest

from tests.support import cpu_pin


def _loaded_openblas_core() -> str:
    """Ask the loaded OpenBLAS directly, independently of ``cpu_pin``."""
    for name in ("libblas.so.3", "libblas.3.dylib"):
        try:
            library = ctypes.CDLL(name)
        except OSError:
            continue
        library.openblas_get_corename.restype = ctypes.c_char_p
        return library.openblas_get_corename().decode()
    pytest.skip("no conda-forge libblas in this environment")


def test_this_session_runs_the_pinned_kernel_and_dispatch() -> None:
    pin = cpu_pin.pin_for_this_platform()
    if pin is None:
        pytest.skip(f"no pin for {sys.platform}")
    assert _loaded_openblas_core().lower() == pin.expected_core.lower()
    from numpy._core import _multiarray_umath as umath  # type: ignore[attr-defined]

    enabled = tuple(
        target for target in umath.__cpu_dispatch__ if umath.__cpu_features__[target]
    )
    assert enabled == pin.expected_dispatch
    assert os.environ.get("NPY_ENABLE_CPU_FEATURES") == pin.numpy_enable


def _x86_pin(monkeypatch, system: str, numpy: tuple[int, int]) -> cpu_pin.CpuPin:
    monkeypatch.setattr(cpu_pin, "_machine", lambda: "x86_64")
    monkeypatch.setattr(cpu_pin.sys, "platform", system)
    monkeypatch.setattr(cpu_pin, "_numpy_version", lambda: numpy)
    pin = cpu_pin.pin_for_this_platform()
    assert pin is not None
    return pin


def test_linux_is_pinned_at_the_avx2_fma_level_in_both_numpy_spellings(
    monkeypatch,
) -> None:
    legacy = _x86_pin(monkeypatch, "linux", (2, 3))
    grouped = _x86_pin(monkeypatch, "linux", (2, 4))
    assert legacy.openblas_coretype == grouped.openblas_coretype == "Haswell"
    assert legacy.expected_dispatch == (
        "SSSE3",
        "SSE41",
        "POPCNT",
        "SSE42",
        "AVX",
        "F16C",
        "FMA3",
        "AVX2",
    )
    assert legacy.numpy_enable == "SSSE3 SSE41 POPCNT SSE42 AVX F16C FMA3 AVX2"
    assert (grouped.numpy_enable, grouped.expected_dispatch) == ("X86_V3", ("X86_V3",))
    assert {"avx2", "fma"} <= set(legacy.required_cpu_flags)


def test_osx_64_is_pinned_at_the_sse42_level_rosetta_reports(monkeypatch) -> None:
    legacy = _x86_pin(monkeypatch, "darwin", (2, 3))
    grouped = _x86_pin(monkeypatch, "darwin", (2, 4))
    assert legacy.openblas_coretype == grouped.openblas_coretype == "Nehalem"
    # conda-forge's osx-64 NumPy 2.3 is built with SSSE3 in its baseline, so the
    # dispatch list starts above it (the linux-64 build's baseline stops at SSE3).
    assert legacy.expected_dispatch == ("SSE41", "POPCNT", "SSE42")
    assert legacy.numpy_enable == "SSE41 POPCNT SSE42"
    # NumPy 2.4's baseline is X86_V2 (SSE4.2); enabling only it dispatches nothing
    # above the baseline.
    assert (grouped.numpy_enable, grouped.expected_dispatch) == ("X86_V2", ())


def test_a_conflicting_variable_is_refused_not_overwritten(monkeypatch) -> None:
    pin = cpu_pin.pin_for_this_platform()
    if pin is None:
        pytest.skip(f"no pin for {sys.platform}")
    monkeypatch.delitem(sys.modules, "numpy")
    monkeypatch.setenv("NPY_ENABLE_CPU_FEATURES", "SOMETHING_ELSE")
    with pytest.raises(cpu_pin.CpuPinError, match="SOMETHING_ELSE"):
        cpu_pin.apply_before_numpy()
    assert os.environ["NPY_ENABLE_CPU_FEATURES"] == "SOMETHING_ELSE"
    monkeypatch.setenv("NPY_ENABLE_CPU_FEATURES", pin.numpy_enable)
    monkeypatch.setenv("NPY_DISABLE_CPU_FEATURES", "AVX2")
    with pytest.raises(cpu_pin.CpuPinError, match="NPY_DISABLE_CPU_FEATURES"):
        cpu_pin.apply_before_numpy()


def test_verification_reports_a_process_that_is_not_pinned(monkeypatch) -> None:
    pin = cpu_pin.pin_for_this_platform()
    if pin is None:
        pytest.skip(f"no pin for {sys.platform}")
    monkeypatch.setattr(cpu_pin, "numpy_effective_dispatch", lambda: ("X86_V4",))
    with pytest.raises(cpu_pin.CpuPinError, match=r"NumPy dispatch is \['X86_V4'\]"):
        cpu_pin.verify_running_process()
    assert np.__name__ == "numpy"


def test_a_glibc_hwcaps_mask_is_refused_on_linux(monkeypatch) -> None:
    monkeypatch.setattr(cpu_pin.sys, "platform", "linux")
    monkeypatch.setattr(
        cpu_pin,
        "_startup_environment",
        lambda: {"GLIBC_TUNABLES": "glibc.cpu.hwcaps=-AVX2,-FMA"},
    )
    with pytest.raises(cpu_pin.CpuPinError, match="glibc.cpu.hwcaps"):
        cpu_pin._refuse_glibc_hwcaps_tuning()
