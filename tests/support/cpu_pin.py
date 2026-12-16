"""Fix the BLAS kernel and NumPy's SIMD dispatch for every test session.

The characterization digests hash raw visibility cubes bit for bit.  Measured on
``compute04`` (AMD Ryzen 9 5900X, 2026-12-11), three choices made at run time
from the CPU change those bits:

* the OpenBLAS kernel table.  conda-forge builds OpenBLAS with
  ``DYNAMIC_ARCH``, and the library picks ``Zen``, ``Haswell``, ``SkylakeX``,
  ``Cooperlake`` ... at load time from CPUID.  ``OPENBLAS_CORETYPE`` forces one;
* NumPy's dispatched SIMD targets (``AVX2``, ``AVX512_SKX`` ... in NumPy 2.3,
  ``X86_V3``, ``X86_V4`` ... in NumPy 2.4).  ``NPY_ENABLE_CPU_FEATURES`` limits
  them;
* on Linux, glibc's libm variant (``exp``, ``log``, ``sin`` ... in FMA or SSE2
  code, chosen by glibc from CPUID when the process starts).  Only
  ``GLIBC_TUNABLES`` set before the process starts can change it.

This module fixes the first two, per platform, at the highest level every
machine of that platform the project uses has, so a digest is a function of
``(platform, python)`` and no longer of the CPU model:

* ``linux-64``: ``OPENBLAS_CORETYPE=Haswell`` and NumPy dispatch at the
  x86-64-v3 level (AVX2 and FMA, no AVX-512).  Every GitHub-hosted
  ``ubuntu-24.04`` runner (AMD EPYC and Intel Xeon generations) and
  ``compute04`` have AVX2 and FMA, and on such a CPU glibc picks its FMA libm
  variants, so the third choice is the same on all of them without a setting.
  The session refuses a Linux CPU without AVX2/FMA and a ``GLIBC_TUNABLES``
  that changes ``glibc.cpu.hwcaps``.
* ``osx-64``: ``OPENBLAS_CORETYPE=Nehalem`` and NumPy dispatch at the
  x86-64-v2 level (SSE4.2, no AVX).  osx-64 runs under Rosetta 2 on Apple
  silicon as well as on Intel Macs, and Rosetta 2 reports SSE4.2 and no AVX
  (measured on macOS 27.2 with a compiled ``__builtin_cpu_supports`` probe).
* ``osx-arm64``: the conda-forge OpenBLAS is a single-target ``VORTEX`` build
  (its ``openblas_get_config()`` has no ``DYNAMIC_ARCH``, so
  ``OPENBLAS_CORETYPE`` does nothing).  NumPy's dispatch is fixed to the targets
  an Apple M1 dispatches: a no-op on an M1, and it keeps a later Apple chip
  from enabling a target an M1 lacks (``ASIMDFHM``).

The pin is a test-measurement setting.  It applies to the whole pytest session
(one process runs many tests, so it cannot be narrower than that) and to
nothing outside pytest: a user's simulation runs whatever kernel and dispatch
level the user's CPU selects, and its results can differ from these digests at
round-off.

Two parts, used by ``tests/conftest.py``:

``apply_before_numpy()``
    Sets the variables in ``os.environ`` when NumPy has not been imported yet,
    so OpenBLAS and NumPy read them when they load.  A variable already set to
    another value is an error, never overwritten.

``verify_running_process()``
    Imports NumPy and checks the *loaded* state: the OpenBLAS core name through
    ``openblas_get_corename()`` and NumPy's effective dispatch list.  Any
    mismatch is an error.  This, not the environment, is the guarantee: NumPy
    silently ignores feature names it does not know (measured: NumPy 2.4.6
    ignores ``AVX2`` in ``NPY_ENABLE_CPU_FEATURES``), and a plugin that imports
    NumPy before ``conftest.py`` makes the variables too late.

This module imports nothing outside the standard library at import time.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import platform
import sys
from dataclasses import dataclass

#: NumPy 2.3 spells each x86 dispatch target singly; NumPy 2.4 groups them.
#: A target in a build's baseline is compiled in, so it is never in the dispatch
#: list.  conda-forge's NumPy 2.3.2 has an SSE3 baseline on linux-64 and an SSSE3
#: one on osx-64 (read from ``__cpu_baseline__`` of both builds).
_NUMPY_23_V2_ABOVE_SSSE3 = ("SSE41", "POPCNT", "SSE42")
_NUMPY_23_V3 = ("SSSE3", *_NUMPY_23_V2_ABOVE_SSSE3, "AVX", "F16C", "FMA3", "AVX2")


@dataclass(frozen=True)
class CpuPin:
    """The pinned BLAS core and NumPy dispatch list for one platform and NumPy."""

    openblas_coretype: str | None
    """Value for ``OPENBLAS_CORETYPE``; ``None`` where the build has one kernel."""

    expected_core: str
    """What ``openblas_get_corename()`` must report in the running process."""

    numpy_enable: str
    """Value for ``NPY_ENABLE_CPU_FEATURES`` (an allowlist, never a blocklist)."""

    expected_dispatch: tuple[str, ...]
    """NumPy's effective dispatch list the running process must report."""

    required_cpu_flags: tuple[str, ...]
    """Lower-case CPUID flags the machine needs to run the pinned code at all."""


class CpuPinError(RuntimeError):
    """The running process does not have the pinned kernel or dispatch level."""


def _machine() -> str:
    machine = platform.machine()
    return {"AMD64": "x86_64", "amd64": "x86_64", "aarch64": "arm64"}.get(
        machine, machine
    )


def _numpy_version() -> tuple[int, int]:
    """NumPy's version from its metadata, without importing NumPy."""
    major, minor = importlib.metadata.version("numpy").split(".")[:2]
    return int(major), int(minor)


def pin_for_this_platform() -> CpuPin | None:
    """Return the pin for the running platform and NumPy, or ``None`` if none.

    NumPy 2.4 names the x86 dispatch levels ``X86_V2`` (its baseline),
    ``X86_V3`` and ``X86_V4``; NumPy 2.3 lists single features above its
    baseline.  Each pin is written in the spelling of the NumPy it runs under.
    """
    machine = _machine()
    numpy_24 = _numpy_version() >= (2, 4)
    if machine == "x86_64" and sys.platform.startswith("linux"):
        dispatch = ("X86_V3",) if numpy_24 else _NUMPY_23_V3
        return CpuPin(
            openblas_coretype="Haswell",
            expected_core="Haswell",
            numpy_enable=" ".join(dispatch),
            expected_dispatch=dispatch,
            required_cpu_flags=("avx", "avx2", "fma", "f16c"),
        )
    if machine == "x86_64" and sys.platform == "darwin":
        # NumPy 2.4's baseline is X86_V2: enabling only it dispatches nothing
        # above the baseline (measured: effective dispatch list empty).
        enable, dispatch = (
            ("X86_V2", ())
            if numpy_24
            else (" ".join(_NUMPY_23_V2_ABOVE_SSSE3), _NUMPY_23_V2_ABOVE_SSSE3)
        )
        return CpuPin(
            openblas_coretype="Nehalem",
            expected_core="Nehalem",
            numpy_enable=enable,
            expected_dispatch=dispatch,
            required_cpu_flags=(),
        )
    if machine == "arm64" and sys.platform == "darwin":
        dispatch = ("ASIMDHP", "ASIMDDP") if numpy_24 else ("ASIMDHP",)
        return CpuPin(
            openblas_coretype=None,
            expected_core="VORTEX",
            numpy_enable=" ".join(dispatch),
            expected_dispatch=dispatch,
            required_cpu_flags=(),
        )
    return None


def pinned_environment(pin: CpuPin) -> dict[str, str]:
    """The variables the pin sets, for the shell or a CI job."""
    variables = {"NPY_ENABLE_CPU_FEATURES": pin.numpy_enable}
    if pin.openblas_coretype is not None:
        variables["OPENBLAS_CORETYPE"] = pin.openblas_coretype
    return variables


def _export_hint(pin: CpuPin) -> str:
    return " ".join(
        f"{name}={value!r}" for name, value in sorted(pinned_environment(pin).items())
    )


def _cpu_flags() -> set[str] | None:
    """The CPU's feature flags from ``/proc/cpuinfo`` (Linux), else ``None``.

    Not read on macOS: under Rosetta 2 ``sysctl machdep.cpu.features`` omits
    POPCNT although CPUID reports it (measured on macOS 27.2 with a compiled
    ``__builtin_cpu_supports`` probe: popcnt=1, sse4.2=1, avx=0), so the text
    would refuse a machine that runs the pin.  ``verify_running_process`` still
    checks the loaded state there.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as handle:
            for line in handle:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        return None
    return None


def _startup_environment() -> dict[str, str]:
    """The environment the process started with (``/proc/self/environ``)."""
    try:
        with open("/proc/self/environ", "rb") as handle:
            block = handle.read()
    except OSError:
        return dict(os.environ)
    pairs = (item.split(b"=", 1) for item in block.split(b"\0") if b"=" in item)
    return {
        key.decode(errors="replace"): value.decode(errors="replace")
        for key, value in pairs
    }


def _refuse_glibc_hwcaps_tuning() -> None:
    """Refuse a Linux process whose glibc was told to hide CPU features.

    glibc picks its libm variants when the process starts; masking FMA/AVX2
    through ``glibc.cpu.hwcaps`` switches them to SSE2 code, which moved the
    shipped ``config.yaml`` digests and 16 of the 20 sky-draw pins on
    ``compute04``.  The pin relies on the FMA variants every Linux host has.
    """
    if not sys.platform.startswith("linux"):
        return
    tunables = _startup_environment().get("GLIBC_TUNABLES", "")
    if "glibc.cpu.hwcaps" in tunables:
        raise CpuPinError(
            f"GLIBC_TUNABLES={tunables!r} changes glibc.cpu.hwcaps, which selects "
            "glibc's libm variants; the characterization digests are measured "
            "with the default selection. Unset it."
        )


def apply_before_numpy() -> None:
    """Set the pinned variables, or refuse, before NumPy is first imported.

    Does nothing when NumPy is already imported: then only
    ``verify_running_process`` can tell whether the process is pinned.
    """
    pin = pin_for_this_platform()
    if pin is None or "numpy" in sys.modules:
        return
    flags = _cpu_flags() if pin.required_cpu_flags else None
    if flags is not None:
        missing = [flag for flag in pin.required_cpu_flags if flag not in flags]
        if missing:
            raise CpuPinError(
                f"this CPU lacks {', '.join(missing)}, which the pinned "
                f"{pin.expected_core} BLAS kernel, NumPy dispatch level and "
                "glibc libm variants need"
            )
    _refuse_glibc_hwcaps_tuning()
    disable = os.environ.get("NPY_DISABLE_CPU_FEATURES", "")
    if disable.strip():
        raise CpuPinError(
            f"NPY_DISABLE_CPU_FEATURES={disable!r} is set; the test session pins "
            f"NumPy's dispatch with an allowlist instead. Unset it and run with "
            f"{_export_hint(pin)}"
        )
    for name, value in pinned_environment(pin).items():
        current = os.environ.get(name)
        if current is not None and current != value:
            raise CpuPinError(
                f"{name}={current!r} is set, but the test session pins "
                f"{name}={value!r}. Unset it or run with {_export_hint(pin)}"
            )
        os.environ[name] = value


def _openblas_core() -> str | None:
    """``openblas_get_corename()`` of the BLAS this process loaded, if any."""
    names = (
        ("libblas.3.dylib", "libopenblas.0.dylib")
        if sys.platform == "darwin"
        else ("libblas.so.3", "libopenblas.so.0")
    )
    for name in names:
        try:
            library = ctypes.CDLL(name)
            corename = library.openblas_get_corename
        except (OSError, AttributeError):
            continue
        corename.restype = ctypes.c_char_p
        value = corename()
        return value.decode("ascii", "replace") if value else None
    return None


def numpy_effective_dispatch() -> tuple[str, ...]:
    """The dispatch targets NumPy enabled in this process, in NumPy's order."""
    from numpy._core import _multiarray_umath  # type: ignore[attr-defined]

    features = _multiarray_umath.__cpu_features__
    return tuple(
        target for target in _multiarray_umath.__cpu_dispatch__ if features.get(target)
    )


def verify_running_process() -> str:
    """Check the loaded BLAS core and NumPy dispatch; return a one-line summary.

    Raises ``CpuPinError`` naming what differs and the variables to export.
    """
    pin = pin_for_this_platform()
    if pin is None:
        return f"no CPU pin defined for {sys.platform}/{platform.machine()}"
    import numpy  # noqa: F401  (loads the BLAS whose core is checked below)

    _refuse_glibc_hwcaps_tuning()
    problems = []
    core = _openblas_core()
    if core is None:
        problems.append("no OpenBLAS library answered openblas_get_corename()")
    elif core.lower() != pin.expected_core.lower():
        problems.append(f"OpenBLAS core is {core!r}, pinned {pin.expected_core!r}")
    dispatch = numpy_effective_dispatch()
    if dispatch != pin.expected_dispatch:
        problems.append(
            f"NumPy dispatch is {list(dispatch)}, pinned {list(pin.expected_dispatch)}"
        )
    if problems:
        raise CpuPinError(
            "the test process does not run the pinned BLAS kernel and NumPy "
            "dispatch level (" + "; ".join(problems) + "). The characterization "
            "digests are measured under this pin. Something imported NumPy before "
            "tests/conftest.py could set it, or the environment overrides it: "
            f"start pytest with {_export_hint(pin)}"
        )
    return f"OpenBLAS core {core}, NumPy dispatch {list(dispatch) or '[baseline only]'}"
