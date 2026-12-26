"""Characterize the hybrid-runtime, worker, and backend baseline.

Except for the explicitly labelled historical ablations, tests
in this module pin current behavior of the solver, worker, backend,
and offline-policy surfaces, and records raw-cube and ``scientific_sha256``
reference digests for a set of hermetic workloads.  When a test's behavior is
changed deliberately, the test is updated in the same commit.

Reproducibility scope of the pinned digests
===========================================

The historical fingerprints differ between the two locked Python
environments *and* between the three locked pixi platforms. Each digest is
reproducible to the bit *within* one ``(platform, python)`` environment and is
not reproducible across either axis. Corrected polarized production pins cover
the same six environment cells, including translated Nehalem runtime classes
on the x86 platforms. The corrected full-efield sky-frame production pin has
been measured in all six cells since full-efield files are interpolated in a
non-turning basis (osx-64 last, in queue row 10), while that workload's
six pre-rotation cells survive as an explicit zero-rotation ablation. Every
workload and shipped configuration whose beam is a tapered circular aperture
(the default 10 dB Gaussian among them) changed when the taper became the exact
transform of its illumination; their earlier cells survive, unchanged, as an
explicit pre-exact-taper ablation (``_previous_circular_taper``), and their
exact-taper production pins have been measured on all three platforms in
both Python environments (osx-64 last, in queue row 10).  The two
shipped configurations that use ``distribution: random`` (``config.yaml`` and
``receptor_circular_example.yaml``) changed again when the random test-source
generator began drawing declination uniform in ``sin(dec)``; their production
and ablation cells were re-measured on osx-arm64 and their x86 ablation cells
were dropped (see the comment above ``_SHIPPED_CONFIG_PRE_TAPER_FINGERPRINTS``),
then measured again on linux-64 and, in queue row 10, on osx-64.
Unobserved classes still fail closed. ``_ENVIRONMENT_KEY``
names both axes -- ``linux-64-py311``, ``osx-64-py312``, ``osx-arm64-py311`` and so on.
Neither axis is nondeterminism, and neither is the solver.

Since the ``rime`` solvers run under the one pinned offline IERS table
(``radiosim.core.iers``), the py312 cells changed and the ``linux-64-py312``
and ``osx-64-py312`` cells were dropped (``_IERS_UNMEASURED_ENVIRONMENTS``): they
had been measured under astropy 8.0.1's ambient ``IERS_Auto``, which
substitutes IERS-B polar motion into the table (``x_p`` at 2025-01-01 is
0.144115" there against 0.144124" in the packaged ``finals2000A.all``), and
that table can no longer be selected.  The py311 cells were unchanged on
osx-arm64 -- astropy 7.1.0's ambient table held the packaged values for the
workload dates -- and are kept.  ``scientific_sha256`` pins changed in every
cell because the ``rime`` solver record now carries ``iers_table_sha256``; only
the osx-arm64 cells could be re-measured, so the others failed closed until
linux-64 was measured on ``compute04`` and osx-64 on a hosted Intel runner
(queue row 10).

* Python environment (astropy).  The py311 environment resolves astropy 7.1.0
  while py312 resolves astropy 8.0.1.  The difference between them that these
  workloads used to see -- about 1.4e-11 rad in altitude and 2.0e-8 rad in
  azimuth for the same source at the same instant, which the geometric phase
  amplifies into every visibility -- was the ambient IERS table, not the
  transform: under the pinned table the point-source workloads give
  bit-identical cubes in both environments on osx-arm64.  The HEALPix
  workloads and the shipped configurations still differ between them.
* Platform (CPU architecture and platform math libraries).  The three locked
  platforms produce three different raw visibility cubes for the identical
  source, package versions, and Python version.  ``linux-64`` and ``osx-64``,
  both ``x86_64``, do not agree with each other either, so the platform's own
  libm/BLAS build participates.  The spread is architecture-level floating-point
  non-associativity in the vectorized trig/BLAS paths, not a determinism defect.
* Individual runner.  On a single platform, different CI machines produced
  more than one byte-stable digest class for the identical source, which is why
  every pin below is a *set* of observed digests rather than one value.  The
  discriminators were identified on ``compute04`` on 2026-12-11: the OpenBLAS
  kernel table that ``DYNAMIC_ARCH`` picks from the CPU, NumPy's dispatched SIMD
  level, and (on Linux) glibc's libm variant.  ``tests/conftest.py`` now pins the
  first two for every test session and refuses a session whose glibc would pick
  another libm variant (``tests/support/cpu_pin.py``), so on ``linux-64`` each
  cell holds the one value of the pinned level.  The ``osx-64`` cells were
  measured under the pin too (queue row 10), and each holds one value.

Outside the test session nothing is pinned: a user's run uses the kernel and
dispatch level of the user's CPU, and its cube can differ from these digests at
round-off.

None of this is nondeterminism within a run: inside one process the computation
is bit-reproducible (worker-count invariance, loader worker invariance, and
hybrid additivity are all tested).  A digest comparison is only meaningful in
the same ``(platform, python)`` environment as the pin, and only up to the
recorded set of digests that environment has been observed to produce.
Cross-environment agreement is a tolerance-level claim (``|V_a - V_b| <= atol +
rtol * |V_b|``), never a bit-level one, and no fingerprint may be treated as an
environment-independent constant.  An unrecorded digest is a hard failure that
prints what it measured together with a machine fingerprint, so the observation
can be adjudicated deliberately.  A set never grows to make a failure go away: a
new value is either a real regression or a newly observed machine class, and
which one it is must be decided before it is written down.

Evidence path.  ``_record_machine_fingerprint`` writes the machine fingerprint
(CPU model, dispatched features, thread environment, BLAS build, libc version,
runner image, CPU count and affinity, cache topology) to
``output/characterization/`` on pass as well as on failure, and
``_assert_pinned_digests`` optionally takes the array a digest was computed over
so that a failure reports ``max|dV|``, the maximum relative delta, the
differing-element count, and the first differing index against every captured
reference.  Both write only into ``output/`` (gitignored) and swallow every
error: a diagnostic that can fail a test is worse than no diagnostic.

Not covered by the hermetic pins: ``configs/realistic_foreground_example.yaml``
needs a 12 MB network download of the Haslam 408 MHz map, so it can never be a
hermetic test.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import inspect
import io
import os
import platform
import re
import subprocess
import sys
import time
import tomllib
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from astropy import units as u
from astropy.coordinates import EarthLocation
from astropy.table import Table
from astropy.time import Time

from radiosim.api import Simulator
from radiosim.backends import get_backend
from radiosim.backends.base import ArrayBackend
from radiosim.backends.dask_backend import DaskBackend
from radiosim.backends.numpy_backend import NumPyBackend
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    SkyFormat,
    SkyModel,
    create_from_arrays,
    materialize_healpix_model,
)
from radiosim.core.sky.combine.engine import _combine_models
from radiosim.core.sky.operations.parallel import load_models_parallel
from radiosim.core.time_grid import build_observation_time_grid
from radiosim.core.visibility import calculate_visibility
from radiosim.core.visibility_healpix import calculate_visibility_healpix
from radiosim.io.config import ExecutionConfig, VisibilityConfig
from radiosim.simulator.rime import RIMESimulator
from radiosim.utils import network as network_module
from tests.fixtures.configs import (
    hybrid_config_mapping,
    valid_config_mapping,
    visibility_section,
)
from tests.support.catalogue_conventions import stated
from tests.support.cpu_pin import verify_running_process
from tests.support.repo_scan import PYTHON_SUFFIXES, iter_tracked_files

REPO_ROOT = Path(__file__).resolve().parents[2]


def _source(relative_path: str) -> str:
    """Return the text of a repository file, for source-truth pins."""
    return (REPO_ROOT / relative_path).read_text(encoding="utf-8")


def _shipped_config_mapping(name: str, tmp_path: Path) -> dict[str, Any]:
    """Load a shipped configuration, redirecting all output into ``tmp_path``."""
    data = yaml.safe_load((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
    workflow = dict(data.get("workflow") or {})
    workflow["output_dir"] = str(tmp_path)
    workflow["save_results"] = False
    workflow["save_log"] = False
    workflow["plot_results"] = False
    data["workflow"] = workflow
    return data


def _run_shipped_config(name: str, tmp_path: Path):
    """Run a shipped configuration exactly as the CLI would, minus artifacts."""
    data = _shipped_config_mapping(name, tmp_path)
    simulator = Simulator.from_mapping(data, base_dir=REPO_ROOT / "configs")
    simulator.setup()
    return simulator.run(progress=False)


def _cube_digest(cube: Any) -> str:
    """Stable digest of a visibility cube.

    The recipe is fixed so it can be reproduced: cast to a C-contiguous
    ``complex128`` array, hash the raw little-endian buffer together with the
    shape, and return the hex ``sha256``.  This is the raw-solver analogue of
    ``SimulationResult.scientific_sha256`` for the low-level workloads, which are
    solver calls rather than whole runs.
    """
    array = np.ascontiguousarray(np.asarray(cube, dtype=np.complex128))
    digest = hashlib.sha256()
    digest.update(repr(array.shape).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


# Every fingerprint below is a function of the *environment*, not only of the
# source, along two independent axes -- the locked Python environment (astropy's
# ICRS->AltAz transform changed between 7.1.0/py311 and 8.0.1/py312) and the
# platform (the three locked pixi platforms disagree in the last bits of the
# vectorized trig/BLAS paths, and the two x86_64 platforms disagree with each
# other as well as with arm64).  See the "Reproducibility scope" note in this
# module's docstring.
_PIXI_ARCHITECTURES = {
    "x86_64": "64",
    "AMD64": "64",
    "amd64": "64",
    "arm64": "arm64",
    "aarch64": "aarch64",
}


def _platform_key() -> str:
    """Return the pixi platform name for the running interpreter.

    The three names this can produce in the locked matrix are ``linux-64``,
    ``osx-64`` and ``osx-arm64``, exactly the ``pixi.toml`` ``platforms`` list
    and exactly the CI job matrix.  Anything else falls through to a descriptive
    key that no pin table contains, which is the intended loud failure.
    """
    operating_system = {"linux": "linux", "darwin": "osx", "win32": "win"}.get(
        sys.platform, sys.platform
    )
    machine = platform.machine()
    return f"{operating_system}-{_PIXI_ARCHITECTURES.get(machine, machine)}"


_PLATFORM_KEY = _platform_key()
_PYTHON_KEY = f"py{sys.version_info[0]}{sys.version_info[1]}"
_ENVIRONMENT_KEY = f"{_PLATFORM_KEY}-{_PYTHON_KEY}"
_MEASURED_ENVIRONMENTS = {
    "linux-64-py311": "linux-64, python 3.11.13, numpy 2.3.2, astropy 7.1.0",
    "linux-64-py312": "linux-64, python 3.12.13, numpy 2.4.6, astropy 8.0.1",
    "osx-64-py311": "osx-64, python 3.11.13, numpy 2.3.2, astropy 7.1.0",
    "osx-64-py312": "osx-64, python 3.12.13, numpy 2.4.6, astropy 8.0.1",
    "osx-arm64-py311": "osx-arm64, python 3.11.13, numpy 2.3.2, astropy 7.1.0",
    "osx-arm64-py312": "osx-arm64, python 3.12.13, numpy 2.4.6, astropy 8.0.1",
}

#: Cells whose earlier pins depended on astropy 8.0.1's ambient ``IERS_Auto``
#: table (IERS-B polar motion substituted into ``finals2000A.all``) and cannot be
#: reproduced now that the solvers run under the pinned packaged table.  No
#: runner of these classes was available to re-measure them, so they hold no
#: rime cube pin and fail closed until measured.  The ``linux-64-py312`` cells
#: were measured under the pinned table on 2026-12-11 (see the comment below),
#: and the ``osx-64-py312`` cells on 2026-12-21 (queue row 10, below), so none
#: remains.
_IERS_UNMEASURED_ENVIRONMENTS: frozenset[str] = frozenset()

# linux-64 measurement of 2026-12-11.  Every linux-64 cell that was missing
# here, and the three stale HEALPix cells named below, was measured on the
# homelab node ``compute04`` (AMD Ryzen 9 5900X: AVX2/FMA3, no AVX-512; BLAS
# threads pinned to 1) in both locked Python environments, each value in three
# separate pytest processes with different worker counts; none was copied from
# another cell.  The three linux-64-py311 HEALPix cells this replaced
# (``fbf00499...``, ``98dd5ca8...``, ``ea3b066c...``) were stale, not platform
# drift: the code at ``352b4ee^`` (before HEALPix maps became float64)
# reproduces all three on ``compute04``, so they were values of the earlier
# code, and the current cubes differ from the osx-arm64 ones by at most 9.4e-13
# of their peak.
#
# CPU pin (owner decision of 2026-12-11).  Measured on ``compute04`` against
# the native run (OpenBLAS core ``Zen``, NumPy AVX2 dispatch), 31 tier-6 digests
# and 20 sky draws per environment, py311 and py312 alike:
# ``OPENBLAS_CORETYPE=Haswell`` moves nothing; 8 BLAS threads move nothing;
# ``Nehalem`` and ``Sandybridge`` each move the same 11 tier-6 digests to the
# same values; NumPy at the SSE4.2 level moves 12 (alone or with ``Nehalem``);
# glibc's SSE2 libm variants (``GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA,-AVX``)
# move the 4 ``config.yaml`` digests and 16 of the 20 draws.  The session now
# runs ``Haswell`` with NumPy at the AVX2/FMA level on linux-64
# (``tests/support/cpu_pin.py``), so each linux-64 cell holds one value.  Nine
# linux-64-py311 values recorded from earlier CI runners were removed from six
# cells (each cell keeps the value the pinned runs reproduce):
#
# * ``07fe9d17...`` (``_EFIELD_ZERO_SKY_FRAME_DIGESTS``), ``9758ea75...`` and
#   ``a4e8cdd4...`` (``_POLARIZED_TRANSPORT_DIGESTS`` heterogeneous, squint),
#   ``1f192b58...``, ``7dbda814...`` and ``1d273d18...`` (``_WORKLOAD_DIGESTS``
#   heterogeneous, full-efield, squint): the ``Nehalem``/``Sandybridge`` kernel
#   class, which both forced kernels reproduce byte for byte on ``compute04``.
# * ``9f07661c...``, ``1dd695bb...`` and ``02b3b0a9...`` (``_WORKLOAD_DIGESTS``
#   heterogeneous, full-efield, squint): the AVX-512 dispatch class of CI
#   runners, recorded when admitted as within the float64 tolerance predicate
#   of the kept value (full-efield max|dV| 2.24e-16, squint 1.64e-16).  An AVX-512
#   CPU cannot be run here; the pin forces such a runner onto the ``Haswell``
#   kernel and the AVX2 dispatch level, which is why these values are expected
#   not to recur, and the first pinned AVX-512 run is the check.
#
# Checkpoint 2 re-measurement (2026-12-16).  Every cell below that moved was
# re-measured on the merged tree: osx-arm64 on the M1 Max, linux-64 on
# ``compute04`` under the CPU pin, py311 and py312 each.  Which merge moved what
# was measured on linux-64 py311 at the merge commits in sequence (base
# ``13915dd8``; ``45d24fc3`` rows 47, 56, A1; ``93d1ad00`` rows 71, 72, A3;
# ``9b213b41`` rows 25, 30, 90, 63, 6c; ``9b781766`` the sky, export, user-guide
# and solver lanes; ``29abb23b`` rows 16, A2, A9 and the m-mode lane; the tip,
# row 69 and A7):
#
# * Row 56 (the pole of date): the polarized ``celestial`` cubes, at
#   ``45d24fc3``.
# * Row A3 (HERA's registry height, 1051.69 m): nearly every cube, at
#   ``93d1ad00``; it moves the site the workloads and both configurations use.
# * Row 63 (full-efield files interpolated in the non-turning basis): the
#   full-efield production cube, at ``9b213b41``.
# * Row 54 (pairwise source sums): the HEALPix workloads and the four
#   configuration cubes, at ``9b781766``.  Its note names the ``config.yaml``
#   and HEALPix ones; the ``receptor_circular_example.yaml`` cubes also moved
#   there on linux-64 (not on osx-arm64).  The checkpoint verifier's control on
#   linux-64 py311 confirms it: reverting the one ``backend.stable_sum`` line of
#   ``core/contraction.py`` to ``backend.sum`` restores both cubes bit for bit,
#   at that merge and at the checkpoint tip.
# * Row 69 (``receptor_sha256`` without the receptor's rule): every
#   ``scientific_sha256`` cell, at the tip, and no raw cube.
#
# The osx-arm64 cells were not staged this way; each lane measured its own
# osx-arm64 move, and the merged values combine them.  The full-efield
# production cell gained linux-64 values (none was recorded after row 63).
#
# linux-64 re-measurement of 2026-12-12, where rows 70 and 62 met these cells.
# Measured on ``compute04`` under the CPU pin, in three separate processes with
# 4, 3 and 2 workers per Python environment: 27 of the 31 digests moved, in py311
# and py312 alike, and their cells were rewritten (54 values); the other four
# did not move.  Control trees hold this branch's base with row 62 alone,
# row 70 alone and both.  Every moved digest equals the tree with both, so no
# other merged change contributes.
#
# * 21 digests (19 workloads, and the production and ablated raw cubes of
#   ``receptor_circular_example.yaml``) equal the tree with row 62 alone; their
#   cubes moved by at most 2.5e-14, 8.7e-15 of their peak.
# * The four ``scientific_sha256`` digests also hash row 70's time coordinates.
# * The production and ablated raw cubes of ``config.yaml`` need both rows here, unlike on osx-arm64,
#   where row 70 moved no cube.  Of the 48 centres row 70 moved by one ulp
#   (4.8e-12 s), one, sample 17, falls on the other side of a rounding step of
#   ERFA's Earth rotation angle on linux-64: the angle changes by 2.8e-14 rad
#   there and by 0 on osx-arm64.  In the production cube that sample moved by
#   2.8e-13 of the peak and the other 59 by at most 8.4e-16, as under row 62
#   alone.
#
# Row 54 (2026-12-14): the NumPy sum over sources became pairwise in an order
# fixed by the source indices (``radiosim.backends.numpy_backend.folded_sum``)
# instead of a running sum.  Nine osx-arm64 digests moved in each Python
# environment and were re-measured in two fresh processes each: the four of
# ``config.yaml`` (122 to 131 sources a step; scientific and raw cube,
# production and ablated), and the HEALPix workloads (6 pixels a step):
# ``healpix_scalar`` in ``_WORKLOAD_DIGESTS`` and
# ``_EXACT_TAPER_PRODUCTION_DIGESTS``, and ``healpix_polarized`` in those two and
# in ``_POLARIZED_TRANSPORT_DIGESTS``.  Against the same run with each source sum
# exactly rounded (``math.fsum``, py311), the largest error of the production
# ``config.yaml`` cube fell from 9.8e-16 to 1.4e-16 of its peak; the HEALPix
# cubes stayed within 1.9e-16 before and after.  The linux-64 values of these
# nine digests were re-measured on ``compute04`` at checkpoint 2 (2026-12-16;
# see the checkpoint 2 note above).  The osx-64 values were re-measured on
# 2026-12-21 (queue row 10; see the osx-64 measurement note below).
#
# osx-64 measurement of 2026-12-21 (queue row 10).  No Intel Mac is available
# here, so every osx-64 cell was harvested from GitHub-hosted CI run
# 50844355261 at ``5af78083``: jobs ``osx-64 / Python 3.11`` and
# ``osx-64 / Python 3.12`` on ``macos-15-intel`` (image 20261215.0925.1, an
# Intel Core i7-8700B), under the test session's CPU pin: OpenBLAS ``Nehalem``
# in both jobs; NumPy dispatch ``['SSE41', 'POPCNT', 'SSE42']`` under Python
# 3.11 and ``[baseline only]`` under Python 3.12, whose NumPy 2.4 baseline is
# ``X86_V2`` (the SSE4.2 level), as the ``cpu pin`` line of each worker's
# machine fingerprint reports.  Each value is the ``observed-digests-osx-64-py31x`` row of the
# job's ``characterization-osx-64-py31x`` artifact, and the same digest is
# printed in the job's failure log.  It is one run per Python environment, not
# two fresh processes.  The configuration digests the tier-7 tests measured in
# separate workers equal these.  The 31 digests of each environment replace
# every earlier osx-64 cell, which supersedes the "osx-64 cells were not
# re-measured" notes below.  The 15 replaced ``osx-64-py311`` cells held 21
# observations made before the CPU pin and before the source changes those
# notes list.  None of them reproduced, and none was kept.  The artifact also
# holds each failing cube: against the osx-arm64 and linux-64 reference cubes
# of the same run and Python, every osx-64 cube differs by at most 1.07e-12
# (osx-arm64) and 1.03e-13 (linux-64) of its peak.  The two Pythons agree bit
# for bit on every point workload, as on osx-arm64, and differ by at most
# 6.9e-15 of the peak on the HEALPix workloads and the configurations.


def _thread_environment() -> str:
    """Report the thread-count environment a vectorized reduction can depend on."""
    names = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "GOTO_NUM_THREADS",
    )
    settings = [f"{name}={os.environ[name]}" for name in names if name in os.environ]
    if not settings:
        settings = ["<none set>"]
    return f"{' '.join(settings)} (os.cpu_count()={os.cpu_count()})"


def _blas_build() -> str:
    """Report the BLAS/LAPACK build NumPy is actually linked against.

    ``numpy.__config__.show(mode="dicts")`` is the only machine-readable form of
    this fact; it is a NumPy-internal shape rather than a stability guarantee, so
    every access is defensive and any failure degrades to a marker string rather
    than masking the pin failure this text accompanies.
    """
    try:
        config = np.__config__.show(mode="dicts")  # type: ignore[call-arg]
        libraries = config.get("Build Dependencies", {})
        parts = []
        for key in ("blas", "lapack"):
            entry = libraries.get(key)
            if isinstance(entry, dict):
                parts.append(
                    f"{key}={entry.get('name', '?')} {entry.get('version', '?')}"
                    f" [openblas configuration: "
                    f"{entry.get('openblas configuration', '?')}]"
                )
        if parts:
            return " ".join(parts)
    except Exception:  # pragma: no cover - a NumPy internal, not public API
        pass
    return "unavailable"


def _libc_fingerprint() -> str:
    """Report the C library the process runs against; targets ``libm``.

    ``libm`` dispatch is one candidate source of digest divergence.
    ``platform.libc_ver()`` inspects the interpreter binary; on Linux,
    ``os.confstr("CS_GNU_LIBC_VERSION")`` adds the glibc the process actually
    loaded.  Best-effort on every axis; evidence path only.
    """
    parts: list[str] = []
    try:
        library, version = platform.libc_ver()
        if library or version:
            parts.append(f"{library} {version}".strip())
    except Exception:  # pragma: no cover - diagnostics must never fail a run
        pass
    try:
        runtime = os.confstr("CS_GNU_LIBC_VERSION")
        if runtime:
            parts.append(f"runtime {runtime}")
    except Exception:  # pragma: no cover - Linux-only constant
        pass
    return "; ".join(parts) if parts else "unavailable"


def _runner_image() -> str:
    """Report the GitHub-hosted runner image identity, when present.

    The cheapest possible discriminator: if digest-class membership
    tracks ``ImageOS``/``ImageVersion``, the axis is the image's ``libm`` and
    the search ends there.  Off CI both variables are unset, and saying so is
    itself the datum.
    """
    image_os = os.environ.get("ImageOS")
    image_version = os.environ.get("ImageVersion")
    if image_os or image_version:
        return (
            f"ImageOS={image_os or '<unset>'} ImageVersion={image_version or '<unset>'}"
        )
    return "<ImageOS/ImageVersion unset: not a GitHub-hosted runner>"


def _numpy_runtime() -> str:
    """Report NumPy's runtime BLAS state, including the OpenBLAS core name.

    OpenBLAS picks its kernels at *runtime* from the CPU it lands on, so the
    runtime core name is a candidate discriminator.  Three
    best-effort sources, most direct first: ``openblas_get_corename()`` /
    ``openblas_get_config()`` via ``ctypes`` on the BLAS the process already
    loaded (no new dependency); ``threadpoolctl`` (the same source
    ``numpy.show_runtime()`` uses), whose ``architecture`` field is the core
    name; and finally the captured ``numpy.show_runtime()`` text.
    """
    entries: list[str] = []
    try:
        import ctypes

        for soname in (
            "libblas.so.3",
            "libopenblas.so.0",
            "libblas.3.dylib",
            "libopenblas.0.dylib",
        ):
            try:
                library = ctypes.CDLL(soname)
                library.openblas_get_corename.restype = ctypes.c_char_p
                library.openblas_get_config.restype = ctypes.c_char_p
                core = library.openblas_get_corename()
                config = library.openblas_get_config()
                entries.append(
                    f"openblas runtime core="
                    f"{(core or b'?').decode('ascii', 'replace')}"
                    f" config={(config or b'?').decode('ascii', 'replace')!r}"
                    f" (via {soname})"
                )
                break
            except (OSError, AttributeError):
                continue
    except Exception:  # pragma: no cover - diagnostics must never fail a run
        pass
    try:
        from threadpoolctl import threadpool_info  # type: ignore[import-not-found]

        for pool in threadpool_info():
            entries.append(
                f"{pool.get('internal_api', '?')} {pool.get('version', '?')}"
                f" core={pool.get('architecture', '?')}"
                f" threads={pool.get('num_threads', '?')}"
            )
    except Exception:  # pragma: no cover - optional dependency
        pass
    if entries:
        return "; ".join(entries)
    try:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            np.show_runtime()
        flattened = " ".join(buffer.getvalue().split())
        if flattened:
            return flattened
    except Exception:  # pragma: no cover - diagnostics must never fail a run
        pass
    return "unavailable"


def _cpu_pin_state() -> str:
    """Report whether this process runs the session's pinned BLAS core and dispatch.

    ``tests/conftest.py`` refuses a session without the pin, so a record that
    says anything but the pinned state came from outside that session.
    """
    try:
        return verify_running_process()
    except Exception as error:  # pragma: no cover - evidence path only
        return f"NOT PINNED: {error}"


def _cpu_topology() -> str:
    """Report the CPU count and the scheduler affinity actually granted."""
    try:
        count = os.cpu_count()
    except Exception:  # pragma: no cover - diagnostics must never fail a run
        count = None
    try:
        affinity: object = len(os.sched_getaffinity(0))
    except Exception:  # pragma: no cover - Linux-only API
        affinity = "unavailable"
    return f"os.cpu_count()={count} sched_getaffinity={affinity}"


def _cache_topology() -> str:
    """Report the CPU cache topology (``lscpu`` on Linux, ``sysctl`` on macOS).

    OpenBLAS blocking follows detected cache sizes, which vary across VM SKUs
    with identical CPU model strings -- one of the few axes that crosses
    vendors while staying byte-stable per class.
    """
    if sys.platform.startswith("linux"):
        command = ["lscpu"]
    elif sys.platform == "darwin":
        command = ["sysctl", "hw"]
    else:  # pragma: no cover - no locked platform reaches this
        return "unavailable"
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=10, check=False
        )
        lines = [
            " ".join(line.split())
            for line in completed.stdout.splitlines()
            if "cache" in line.lower()
        ]
        if lines:
            return "; ".join(lines)
    except Exception:  # pragma: no cover - diagnostics must never fail a run
        pass
    return "unavailable"


def _machine_fingerprint() -> str:
    """Describe the machine facts a raw-cube digest is actually a function of.

    Attached to every pin failure, and also written to disk unconditionally by
    ``_record_machine_fingerprint`` on pass as well as fail.  A divergence
    observed without any evidence of *what* differed between two runners cannot
    be diagnosed, so the next divergence must arrive with that evidence already
    attached.  The record covers NumPy's dispatched CPU feature set, the CPU
    model string, the thread environment, the BLAS build, the libc/glibc
    version, the runner image identity, NumPy's runtime BLAS report with the
    OpenBLAS core name, the CPU topology, and the cache topology.  Evidence path
    only: every field is best-effort and none changes an assertion, a digest, or
    a test outcome.
    """
    try:
        from numpy._core._multiarray_umath import (  # type: ignore[import-not-found]
            __cpu_features__ as cpu_features,
        )

        features = ",".join(sorted(name for name, on in cpu_features.items() if on))
    except Exception:  # pragma: no cover - a NumPy internal, not public API
        features = "unavailable"
    try:
        from radiosim.utils.device import get_device_resources

        model = get_device_resources().cpu.model or platform.processor()
    except Exception:  # pragma: no cover - diagnostics must never mask a failure
        model = platform.processor()
    return (
        f"environment key: {_ENVIRONMENT_KEY}\n"
        f"cpu model: {model!r}\n"
        f"numpy dispatched features: {features}\n"
        f"thread environment: {_thread_environment()}\n"
        f"blas build: {_blas_build()}\n"
        f"libc: {_libc_fingerprint()}\n"
        f"runner image: {_runner_image()}\n"
        f"numpy runtime: {_numpy_runtime()}\n"
        f"cpu pin: {_cpu_pin_state()}\n"
        f"cpu topology: {_cpu_topology()}\n"
        f"cache topology: {_cache_topology()}\n"
        f"python {platform.python_version()}, numpy {np.__version__}, "
        f"platform {platform.platform()}"
    )


#: Where the unconditional machine-fingerprint record and the reference cubes
#: land.  ``output/`` is gitignored (``.gitignore:176``) apart from two named
#: exceptions, so nothing written here can dirty a working tree or enter a
#: commit.  Setting the environment variable to a path relocates the directory
#: (which is how a CI job stages the record as a build artifact); setting it to
#: the empty string disables every write.
_RECORD_DIR_ENV = "RADIOSIM_CHARACTERIZATION_RECORD_DIR"

#: Reference cubes larger than this are not captured.  The published
#: ``configs/config.yaml`` cube is 5.8 MB; the cap exists so that a future,
#: larger pinned workload cannot silently fill a contributor's disk.
_MAX_REFERENCE_CUBE_BYTES = 64 * 1024 * 1024

#: The float64 predicate ``|dV| <= atol + rtol*|V_ref|`` used to adjudicate a
#: novel machine-class digest.  The absolute term is essential near zero: a relative
#: delta of 1.0 can still be a harmless 1e-21 residual when the reference is
#: exactly zero.  It compares cubes of one ``(platform, python)`` cell only, where
#: ERFA's ``era00`` is one binary on the same instants, so the Earth-rotation
#: floor of ``tests/support/era_floor.py`` does not enter it; a comparison
#: between cells would have to add that floor.
_SECTION_13_5_RTOL = 1e-12
_SECTION_13_5_ATOL_SCALE = 1e-12


def _record_dir() -> Path | None:
    """Return the diagnostics directory, or ``None`` when recording is disabled."""
    raw = os.environ.get(_RECORD_DIR_ENV)
    if raw is not None and not raw.strip():
        return None
    base = Path(raw) if raw else REPO_ROOT / "output" / "characterization"
    try:
        base.mkdir(parents=True, exist_ok=True)
    except Exception:  # pragma: no cover - diagnostics must never fail a run
        return None
    return base


def _record_slug(what: str) -> str:
    """Turn a pin's human description into a filesystem-safe directory name."""
    return re.sub(r"[^A-Za-z0-9]+", "-", what).strip("-").lower()


def _record_machine_fingerprint() -> None:
    """Write this session's machine fingerprint, on pass as well as on failure.

    Recording only on failure would leave a record of a runner *only when that
    runner disagreed*, which is backwards for adjudicating a second digest class:
    the question "what was different about the machines that produced the
    recorded value?" needs the passing runners to have described themselves too.
    The file is per (environment, xdist worker) so parallel
    workers cannot clobber each other, and every failure mode is swallowed --
    a diagnostic that can fail a test is worse than no diagnostic.

    This changes no assertion, no digest, and no test outcome; it only makes the
    pass path leave evidence behind.
    """
    base = _record_dir()
    if base is None:
        return
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    path = base / f"machine-fingerprint-{_ENVIRONMENT_KEY}-{worker}.txt"
    try:
        path.write_text(
            f"# RadioSim characterization machine fingerprint\n"
            f"# written unconditionally, on pass as well as on failure\n"
            f"recorded (UTC): {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
            f"xdist worker: {worker}\n"
            f"characterized as: "
            f"{_MEASURED_ENVIRONMENTS.get(_ENVIRONMENT_KEY, 'never characterized')}\n"
            f"{_machine_fingerprint()}\n",
            encoding="utf-8",
        )
    except Exception:  # pragma: no cover - diagnostics must never fail a run
        return


def _record_observed_digest(what: str, digest: str) -> None:
    """Retain every measured pin value, including values that pass.

    The ``linux-64-py311`` environment accepts more than one machine class.  Once
    more than one value is accepted, a passing pytest log no longer identifies which class
    ran.  A per-worker TSV manifest preserves that distinction without changing
    the assertion, the digest, or the reference-cube retention policy.
    """
    base = _record_dir()
    if base is None:
        return
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    path = base / f"observed-digests-{_ENVIRONMENT_KEY}-{worker}.tsv"
    try:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(f"{_record_slug(what)}\t{digest}\n")
    except Exception:  # pragma: no cover - diagnostics must never fail a run
        return


_record_machine_fingerprint()


def _reference_cube_dir(what: str) -> Path | None:
    """Return the directory holding reference cubes for one pin, if enabled."""
    base = _record_dir()
    if base is None:
        return None
    return base / "reference_cubes" / _record_slug(what) / _ENVIRONMENT_KEY


def _capture_reference_cube(what: str, digest: str, cube: Any) -> None:
    """Store a cube whose digest is a *recorded* observation, for later deltas.

    A digest gate cannot tell 1 ULP from 100%: a failing log would otherwise
    contain only hex strings.  A numeric delta needs something to subtract, and the only honest reference is a
    cube that was measured while its digest still matched the pin -- so the
    capture happens on the *pass* path, keyed by the digest it matched.  Writes
    are one-shot (an existing file is never rewritten), size-capped, and entirely
    best-effort.
    """
    if cube is None:
        return
    directory = _reference_cube_dir(what)
    if directory is None:
        return
    path = directory / f"{digest}.npy"
    if path.exists():
        return
    try:
        array = np.ascontiguousarray(np.asarray(cube))
        if array.nbytes > _MAX_REFERENCE_CUBE_BYTES:
            return
        directory.mkdir(parents=True, exist_ok=True)
        np.save(path, array)
    except Exception:  # pragma: no cover - diagnostics must never fail a run
        return


def _capture_observed_cube(what: str, digest: str, cube: Any) -> None:
    """Retain a failing candidate cube for controlled scientific changes.

    Reference cubes are intentionally written only by a passing pin.  A
    deliberate scientific change needs the complementary artifact: the candidate
    cube whose novel digest failed, so every CI cell can prove a relation such
    as ``V_new=P V_old P^H`` against the restored reference before any pin table
    is edited.  Like all
    characterization diagnostics, this is size-capped, one-shot, and unable to
    affect a test outcome.
    """
    if cube is None:
        return
    base = _record_dir()
    if base is None:
        return
    path = (
        base
        / "observed_cubes"
        / _record_slug(what)
        / _ENVIRONMENT_KEY
        / f"{digest}.npy"
    )
    if path.exists():
        return
    try:
        array = np.ascontiguousarray(np.asarray(cube))
        if array.nbytes > _MAX_REFERENCE_CUBE_BYTES:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)
    except Exception:  # pragma: no cover - diagnostics must never fail a run
        return


def _cube_delta(measured: Any, reference: Any) -> str:
    """Report cube deltas and the float64 tolerance verdict."""
    left = np.ascontiguousarray(np.asarray(measured))
    right = np.ascontiguousarray(np.asarray(reference))
    if left.shape != right.shape:
        return f"shape differs: measured {left.shape} vs recorded {right.shape}"
    difference = np.abs(left - right)
    max_absolute = float(np.max(difference)) if difference.size else 0.0
    scale = np.maximum(np.abs(right), np.abs(left))
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(scale > 0.0, difference / scale, 0.0)
    max_relative = float(np.max(relative)) if relative.size else 0.0
    reference_scale = max(1.0, float(np.max(np.abs(right))) if right.size else 0.0)
    atol = _SECTION_13_5_ATOL_SCALE * reference_scale
    allowed = atol + _SECTION_13_5_RTOL * np.abs(right)
    within = bool(np.all(difference <= allowed))
    with np.errstate(divide="ignore", invalid="ignore"):
        tolerance_ratio = np.where(allowed > 0.0, difference / allowed, 0.0)
    max_tolerance_ratio = (
        float(np.max(tolerance_ratio)) if tolerance_ratio.size else 0.0
    )
    verdict = "WITHIN" if within else "OUTSIDE"
    differing = np.flatnonzero(left.ravel() != right.ravel())
    count = int(differing.size)
    if count == 0:
        return (
            "identical to the byte (0 differing elements); tolerance verdict: "
            f"{verdict} (rtol={_SECTION_13_5_RTOL:.0e}, atol={atol:.17g}, "
            f"max tolerance ratio={max_tolerance_ratio:.17g})"
        )
    first = tuple(int(axis) for axis in np.unravel_index(int(differing[0]), left.shape))
    return (
        f"max|dV| = {max_absolute!r}, max relative d = {max_relative!r}, "
        f"{count} of {left.size} elements differ, first at index {first} "
        f"(measured {left[first].item()!r} vs recorded {right[first].item()!r}); "
        f"tolerance verdict: {verdict} "
        f"(rtol={_SECTION_13_5_RTOL:.0e}, atol={atol:.17g}, "
        f"max tolerance ratio={max_tolerance_ratio:.17g})"
    )


def _cube_delta_report(
    table: dict[str, tuple[str, ...]], what: str, cube: Any
) -> list[str]:
    """Compare a measured cube against every recorded observation held on disk.

    The delta is reported against *each*
    recorded observation that has a captured reference, and the nearest -- the
    one with the smallest ``max|dV|`` -- is named, because the adjudication
    question is "how far is this class from the class we already accepted?".
    When nothing has been captured the report says so and states the recipe that
    would produce one, so a reader is never left with an unexplained silence.
    """
    if cube is None:
        return []
    directory = _reference_cube_dir(what)
    recorded = table.get(_ENVIRONMENT_KEY, ())
    if directory is None:
        return ["  numeric delta: recording is disabled via " + _RECORD_DIR_ENV]
    available = [
        (digest, directory / f"{digest}.npy")
        for digest in recorded
        if (directory / f"{digest}.npy").exists()
    ]
    if not available:
        return [
            "  numeric delta: unavailable -- no reference cube has been captured "
            f"for {_ENVIRONMENT_KEY} in {directory}.  A reference is written "
            "automatically the next time this pin *passes* on this machine; to "
            "compare a divergent runner against an accepted one, stage that "
            f"directory (see {_RECORD_DIR_ENV}) from a passing run.",
        ]
    lines = ["  numeric delta against each captured reference cube:"]
    distances: list[tuple[float, str]] = []
    for digest, path in available:
        try:
            reference = np.load(path)
        except Exception:  # pragma: no cover - diagnostics must never fail a run
            lines.append(f"    {digest[:16]}...: reference unreadable at {path}")
            continue
        lines.append(f"    {digest[:16]}...: {_cube_delta(cube, reference)}")
        try:
            left = np.ascontiguousarray(np.asarray(cube))
            if left.shape == reference.shape:
                distances.append((float(np.max(np.abs(left - reference))), digest))
        except Exception:  # pragma: no cover - diagnostics must never fail a run
            continue
    if distances:
        distance, digest = min(distances)
        lines.append(
            f"  nearest recorded observation: {digest} at max|dV| = {distance!r}"
        )
    return lines


def _pin_problem(table: dict[str, tuple[str, ...]], what: str, measured: str) -> str:
    """Describe how a measured digest fails its pin, or return ``""`` if it does not.

    Each pin is a *recorded observation set*, not a single value: within one
    ``(platform, python)`` environment the x86_64 CI fleet has been observed to
    produce more than one digest for the same source, and pretending otherwise
    would mean either a permanently red gate or a silently relaxed one.  A digest
    that has been observed and recorded before passes; anything else -- an
    uncharacterized environment, or a value never seen in this one -- fails
    loudly and prints what it measured.  The set only ever grows deliberately,
    one reviewed CI observation at a time; see the "Reproducibility scope" note
    in this module's docstring.
    """
    if _ENVIRONMENT_KEY not in table:
        return (
            f"{what}: no digest has ever been recorded for environment "
            f"{_ENVIRONMENT_KEY} "
            f"({_MEASURED_ENVIRONMENTS.get(_ENVIRONMENT_KEY, 'never characterized')})"
            f".\n  measured:  {measured}\n  recorded environments: "
            f"{sorted(table)}"
        )
    recorded = table[_ENVIRONMENT_KEY]
    if measured not in recorded:
        return (
            f"{what}: digest not among those recorded for environment "
            f"{_ENVIRONMENT_KEY}.\n  measured:  {measured}\n  recorded:  "
            + "\n             ".join(recorded)
        )
    return ""


def _assert_pinned_digests(
    *checks: (
        tuple[dict[str, tuple[str, ...]], str, str]
        | tuple[dict[str, tuple[str, ...]], str, str, Any]
    ),
) -> None:
    """Check every ``(table, what, measured)`` triple and report all failures at once.

    Deliberately non-short-circuiting.  When these checks were plain chained
    ``assert`` statements, the first one to fail hid every later measurement in
    the same test, and each hidden value cost a whole CI round to harvest.  One
    run must now surface everything a reviewer needs.

    A check may carry an **optional fourth element**: the array the digest was
    computed over.  When it is supplied, a pass captures that cube as a reference
    for this ``(pin, environment)`` and a failure reports a numeric delta against
    every captured reference instead of two bare hex strings.  The element is
    optional so that ``test_tier7_current_behavior.py``'s call sites keep working
    unchanged; a three-element check carries only the digest.
    """
    problems: list[str] = []
    for check in checks:
        table, what, measured = check[0], check[1], check[2]
        cube = check[3] if len(check) == 4 else None
        _record_observed_digest(what, measured)
        problem = _pin_problem(table, what, measured)
        if not problem:
            _capture_reference_cube(what, measured, cube)
            continue
        _capture_observed_cube(what, measured, cube)
        problems.append("\n".join([problem, *_cube_delta_report(table, what, cube)]))
    if problems:
        pytest.fail(
            "\n".join(problems)
            + "\n\nEvery pin here is a recorded set of observed digests.  A value "
            "that is not in the set is either a real regression -- a change that "
            "moved the numbers -- or a runner whose vectorized floating-point "
            "behaviour has never been observed in this environment.  Decide "
            "which before recording it, and never record a value you cannot "
            "explain.  Never relax the assertion and never reuse another "
            "environment's digest.\n" + _machine_fingerprint()
        )


class _SetAtCountingBackend(NumPyBackend):
    """A NumPy backend that counts accumulation calls.

    It counts the block assemblies as well as the per-cell writes, and the pins
    that use it assert that the ``set_at`` count is zero.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.set_at_calls = 0
        self.stack_calls = 0
        self.cube_assemblies: list[tuple[int, ...]] = []

    def set_at(self, arr: Any, index: Any, value: Any) -> Any:
        self.set_at_calls += 1
        return super().set_at(arr, index, value)

    def stack(self, arrays: Any, axis: int = 0) -> Any:
        result = super().stack(arrays, axis=axis)
        self.stack_calls += 1
        shape = tuple(np.asarray(result).shape)
        if len(shape) == 5:
            self.cube_assemblies.append(shape)
        return result


# =========================================================================
# Workload fixtures (hermetic, no network)
# =========================================================================


def _solver_components(tmp_path: Path, **overrides: Any):
    data = valid_config_mapping(tmp_path, **overrides)
    simulator = Simulator.from_mapping(data, base_dir=tmp_path)
    simulator._ensure_instrument_state()
    simulator._ensure_receptor_set()
    simulator._ensure_beam_system()
    from radiosim.core.instrument_adapters import SolverInstrumentView

    return (
        SolverInstrumentView.from_state(simulator._instrument_state),
        simulator.beam_system,
        simulator.receptors,
    )


_WORKLOAD_FREQS = np.array([100e6, 101e6], dtype=np.float64)
# Matches ``tests.fixtures.configs.valid_config_mapping`` exactly, so the
# low-level workloads run on the same instrument and time grid the
# fixture would have produced through ``Simulator.setup()``.
WORKLOAD_LOCATION = EarthLocation.from_geodetic(
    21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m
)
WORKLOAD_OBSTIME = Time("2025-01-01T00:00:00")
WORKLOAD_TIME_GRID = build_observation_time_grid(
    start_time=WORKLOAD_OBSTIME.isot,
    duration_seconds=2.0,
    cadence_seconds=1.0,
    exposure_rule="full_cadence",
)
WORKLOAD_SINGLE_TIME_GRID = build_observation_time_grid(
    start_time=WORKLOAD_OBSTIME.isot,
    duration_seconds=1.0,
    cadence_seconds=1.0,
    exposure_rule="full_cadence",
)
_WORKLOAD_LST_RAD = WORKLOAD_OBSTIME.sidereal_time(
    "apparent", longitude=WORKLOAD_LOCATION.lon
).rad


def _workload_point_sources(*, polarized: bool, gaussian: bool) -> dict[str, Any]:
    n = 2
    zeros = np.zeros(n, dtype=np.float64)
    return {
        "ra_rad": np.array(
            [_WORKLOAD_LST_RAD, _WORKLOAD_LST_RAD + 0.01], dtype=np.float64
        ),
        "dec_rad": np.array([-0.536, -0.526], dtype=np.float64),
        "flux": np.array([2.0, 1.0], dtype=np.float64),
        "spectral_index": np.array([-0.7, -0.8], dtype=np.float64),
        "stokes_q": np.array([0.2, 0.0]) if polarized else zeros.copy(),
        "stokes_u": np.array([0.0, 0.1]) if polarized else zeros.copy(),
        "stokes_v": np.array([0.05, 0.0]) if polarized else zeros.copy(),
        "ref_freq": np.full(n, 100e6, dtype=np.float64),
        "rotation_measure": zeros.copy(),
        "spectral_coeffs": None,
        "per_channel_flux": None,
        "per_channel_stokes_q": None,
        "per_channel_stokes_u": None,
        "per_channel_stokes_v": None,
        "channel_frequencies": None,
        "major_arcsec": np.full(n, 120.0) if gaussian else zeros.copy(),
        "minor_arcsec": np.full(n, 60.0) if gaussian else zeros.copy(),
        "pa_deg": np.full(n, 30.0) if gaussian else zeros.copy(),
    }


def _workload_healpix_model(
    *, polarized: bool, frequencies: np.ndarray = _WORKLOAD_FREQS
) -> SkyModel:
    """The workload cube, one plane per channel of ``frequencies``.

    Plane ``k`` is ``base * 1.1**k``, so the default two-channel cube is the
    one the pins were taken on. A run on another grid passes its own channels:
    a HEALPix cube is read only at its own channels (owner decision D10).
    """
    npix = 12
    base = np.linspace(1.0, 2.0, npix, dtype=np.float64)
    channels = np.asarray(frequencies, dtype=np.float64)
    maps = np.vstack([base] + [base * 1.1**k for k in range(1, channels.size)])
    return SkyModel(
        healpix=HealpixData(
            maps=maps,
            nside=1,
            frequencies=channels,
            coordinate_frame="icrs",
            q_maps=np.full_like(maps, 0.1) if polarized else None,
            u_maps=np.full_like(maps, 0.05) if polarized else None,
            v_maps=np.full_like(maps, 0.02) if polarized else None,
        ),
        model_name="tier6a-workload",
        brightness_conversion="rayleigh-jeans",
        precision=PrecisionConfig.double(),
    )


def _run_point_workload(
    tmp_path: Path,
    *,
    polarized: bool = True,
    gaussian: bool = False,
    heterogeneous: bool = False,
    single_time: bool = False,
):
    overrides: dict[str, Any] = {}
    if heterogeneous:
        overrides["receptors"] = {
            "default": {"basis": "linear", "feed_rotation_deg": 0.0},
            "overrides": [
                {"antenna": {"kind": "number", "number": 1}, "basis": "circular"}
            ],
            "output_basis": "linear",
        }
    instrument, beam_system, receptors = _solver_components(tmp_path, **overrides)
    return calculate_visibility(
        instrument=instrument,
        beam_system=beam_system,
        source_arrays=_workload_point_sources(polarized=polarized, gaussian=gaussian),
        gaussian_source_model="flat_envelope",
        location=WORKLOAD_LOCATION,
        time_grid=(WORKLOAD_SINGLE_TIME_GRID if single_time else WORKLOAD_TIME_GRID),
        frequencies=_WORKLOAD_FREQS,
        backend=get_backend("numpy"),
        receptors=receptors,
    )


#: A ``beams.squint`` block, on the default two-antenna fixture with a rotated
#: linear receptor so the composed ``E = C^dagger D_b C`` is generally full
#: rather than accidentally diagonal.  ``15 deg`` at the reference frequency stays inside the
#: main lobe at both ``_WORKLOAD_FREQS`` channels and is a physically large
#: native-feed squint, matching this module's large-value convention for a
#: term's own fingerprint.
_SQUINT_BEAMS: dict[str, Any] = {
    "mode": "analytic",
    "model": {
        "kind": "circular_aperture",
        "taper": {"kind": "gaussian", "edge_taper_db": 10.0},
    },
    "squint": {
        "default": {
            "convention": "differential_pointing_exact_v1",
            "reference_frequency_hz": 1.0e8,
            "per_feed_offset_deg_at_reference": 15.0,
            "mechanical_feed_position_angle_deg": 40.0,
            "positive_native_feed": "x",
        }
    },
}

_SQUINT_RECEPTORS: dict[str, Any] = {
    "default": {"basis": "linear", "feed_rotation_deg": 23.0},
}


def _run_squint_workload(tmp_path: Path):
    """Two antennas, one squint-enabled analytic beam.

    Deliberately small and deterministic: the shipped two-antenna fixture, the
    default two-time/two-frequency workload grid, and a fixed (non-rotating)
    mount, so the resolved boresight is the topocentric zenith and
    ``eta_p == 0`` supplies exactly ``0.0`` for the parallactic angle, so the
    rotating-mount exactly-zenith rejection is never touched.
    """
    instrument, beam_system, receptors = _solver_components(
        tmp_path,
        beams=_SQUINT_BEAMS,
        receptors=_SQUINT_RECEPTORS,
    )
    return calculate_visibility(
        instrument=instrument,
        beam_system=beam_system,
        source_arrays=_workload_point_sources(polarized=True, gaussian=False),
        location=WORKLOAD_LOCATION,
        time_grid=WORKLOAD_TIME_GRID,
        frequencies=_WORKLOAD_FREQS,
        backend=get_backend("numpy"),
        receptors=receptors,
    )


def _run_full_efield_workload(tmp_path: Path):
    """Two antennas, one full-efield BeamFITS transport.

    This is its own workload key, so no scalar/default fingerprint is touched.

    The quadrupolar fixture science is the generally full one, so the composed
    ``E = C^dagger J_native`` has non-zero off-diagonals at the workload
    directions and the digest fingerprints the full-efield physics rather than
    the scalar path.  The transport itself is deterministic offline bytes written
    into the test's own temporary directory; the pinned digest is of the
    visibility cube, which no path or file timestamp enters.
    """
    from tests.fixtures.beamfits import (
        EfieldScienceVariant,
        write_efield_beamfits,
    )

    written = write_efield_beamfits(
        tmp_path / "efield-transport",
        science=EfieldScienceVariant.QUADRUPOLAR,
    )
    instrument, beam_system, receptors = _solver_components(
        tmp_path,
        beams={
            "mode": "shared_fits",
            "beam": {
                "kind": "fits",
                "angular_interpolation": "bilinear",
                "path": str(written.path),
                "normalization": "uvbeam_peak_common_v1",
                "time_convention": "exp_plus_i_omega_t",
            },
        },
    )
    return calculate_visibility(
        instrument=instrument,
        beam_system=beam_system,
        source_arrays=_workload_point_sources(polarized=True, gaussian=False),
        location=WORKLOAD_LOCATION,
        time_grid=WORKLOAD_TIME_GRID,
        frequencies=_WORKLOAD_FREQS,
        backend=get_backend("numpy"),
        receptors=receptors,
    )


def _run_healpix_workload(tmp_path: Path, *, polarized: bool):
    instrument, beam_system, receptors = _solver_components(tmp_path)
    return calculate_visibility_healpix(
        _workload_healpix_model(polarized=polarized),
        instrument=instrument,
        beam_system=beam_system,
        location=WORKLOAD_LOCATION,
        time_grid=WORKLOAD_TIME_GRID,
        frequencies=_WORKLOAD_FREQS,
        backend=get_backend("numpy"),
        receptors=receptors,
        include_polarization=polarized,
        pixel_measure="catalogue_flux",
    )


# =========================================================================
# The hybrid sky reaches the solver
# =========================================================================


def test_sky_representation_admits_the_hybrid_literal() -> None:
    """The config accepts the ``hybrid`` literal.

    The high-level API can express a hybrid sky, and point-to-HEALPix
    rasterization has an explicit opt-in.
    """
    field = VisibilityConfig.model_fields["sky_representation"]
    assert field.annotation is not None
    literals = set(getattr(field.annotation, "__args__", ()))
    assert literals == {"point_sources", "healpix_map", "hybrid"}
    assert VisibilityConfig().sky_representation == "point_sources"
    assert "allow_lossy_point_rasterization" in VisibilityConfig.model_fields
    assert VisibilityConfig().allow_lossy_point_rasterization is False


def test_each_representation_runs_exactly_its_own_components(
    tmp_path, monkeypatch
) -> None:
    """Each representation runs exactly the solvers for its own components.

    A ``hybrid`` run calls both solvers, in a fixed order (point, then HEALPix),
    and sums their cubes.
    """
    point_module = importlib.import_module("radiosim.core.visibility")
    healpix_module = importlib.import_module("radiosim.core.visibility_healpix")
    calls: list[str] = []

    original_point = point_module.calculate_visibility
    original_healpix = healpix_module.calculate_visibility_healpix

    def record_point(*args: Any, **kwargs: Any):
        calls.append("point")
        return original_point(*args, **kwargs)

    def record_healpix(*args: Any, **kwargs: Any):
        calls.append("healpix")
        return original_healpix(*args, **kwargs)

    monkeypatch.setattr(point_module, "calculate_visibility", record_point)
    monkeypatch.setattr(healpix_module, "calculate_visibility_healpix", record_healpix)

    for representation, expected in (
        ("point_sources", ["point"]),
        ("healpix_map", ["healpix"]),
    ):
        calls.clear()
        data = valid_config_mapping(
            tmp_path,
            visibility=visibility_section(
                representation,
                allow_lossy_point_rasterization=representation == "healpix_map",
            ),
        )
        Simulator.from_mapping(data, base_dir=tmp_path).run(progress=False)
        assert calls == expected

    calls.clear()
    hybrid_dir = tmp_path / "hybrid"
    hybrid_dir.mkdir(exist_ok=True)
    Simulator.from_mapping(hybrid_config_mapping(hybrid_dir), base_dir=hybrid_dir).run(
        progress=False
    )
    assert calls == ["point", "healpix"]


def test_hybrid_model_under_point_representation_is_now_rejected(
    tmp_path,
) -> None:
    """A hybrid model under the point representation is rejected, not discarded.

    The model's HEALPix payload is inflated to an absurd brightness; a surviving
    HEALPix payload cannot contribute nothing in silence, so the request is
    rejected with an exact message, and ``hybrid`` is the mode that sums both
    payloads.
    """
    from radiosim.core.hybrid import HybridSkyError
    from radiosim.core.sky.combine import pipeline

    data = valid_config_mapping(tmp_path)
    baseline = np.asarray(
        Simulator.from_mapping(data, base_dir=tmp_path).run(progress=False).visibilities
    )

    hybrid_run = Simulator.from_mapping(data, base_dir=tmp_path)
    original_prepare = pipeline.prepare_sky_model
    frequencies = np.asarray(
        hybrid_run._resolved.frequency.channel_frequencies_hz, dtype=np.float64
    )

    def hybridize(*args: Any, **kwargs: Any):
        resolved = original_prepare(*args, **kwargs)
        maps = materialize_healpix_model(resolved, nside=8, frequencies=frequencies)
        inflated = np.full_like(maps.healpix.maps, 1.0e6)
        return resolved.replace(healpix=maps.healpix.replace(maps=inflated))

    monkeypatch_target = pipeline
    saved = monkeypatch_target.prepare_sky_model
    monkeypatch_target.prepare_sky_model = hybridize
    try:
        with pytest.raises(HybridSkyError) as excinfo:
            hybrid_run.setup()
    finally:
        monkeypatch_target.prepare_sky_model = saved

    assert str(excinfo.value) == (
        "visibility.sky_representation=point_sources would discard the HEALPix "
        "payload carried by the resolved sky model. Request hybrid to sum both "
        "components, or set "
        "visibility.allow_lossy_point_materialization=true to convert the "
        "HEALPix payload to point sources."
    )
    # The point-only run itself is untouched by the new gate.
    assert baseline.shape == (2, 3, 3, 4)


def test_setup_publishes_the_payloads_the_requested_mode_solves(tmp_path) -> None:
    """``setup`` publishes the payloads the requested mode solves.

    A ``hybrid`` request publishes both payloads; the other modes publish only
    the one they imply.
    """
    healpix_data = valid_config_mapping(
        tmp_path,
        visibility={
            "sky_representation": "healpix_map",
            "pixel_sum_accuracy": 0.01,
            "allow_lossy_point_rasterization": True,
        },
    )
    healpix_sim = Simulator.from_mapping(healpix_data, base_dir=tmp_path)
    healpix_sim.setup()
    assert healpix_sim._source_arrays is None
    assert healpix_sim._sky_model.healpix is not None

    point_sim = Simulator.from_mapping(
        valid_config_mapping(tmp_path), base_dir=tmp_path
    )
    point_sim.setup()
    assert point_sim._source_arrays is not None
    assert point_sim._sky_model.healpix is None

    hybrid_dir = tmp_path / "hybrid_setup"
    hybrid_dir.mkdir(exist_ok=True)
    hybrid_sim = Simulator.from_mapping(
        hybrid_config_mapping(hybrid_dir), base_dir=hybrid_dir
    )
    hybrid_sim.setup()
    assert hybrid_sim._source_arrays is not None
    assert hybrid_sim._sky_model.healpix is not None
    assert hybrid_sim._sky_model.formats == {
        SkyFormat.POINT_SOURCES,
        SkyFormat.HEALPIX,
    }


def test_point_target_combine_still_drops_a_hybrid_contributor_maps() -> None:
    """The low-level point-target combine still drops a hybrid contributor's maps.

    The combine *primitive* is deliberately unchanged, so a direct
    ``_combine_models`` call still drops the maps.  No configuration can reach
    that drop: the simulator rejects the request first, with an exact message
    (``tests/unit/test_core/test_hybrid_visibility.py``).  This test pins both
    halves of that boundary.
    """
    precision = PrecisionConfig.double()
    frequencies = np.asarray([100e6, 150e6], dtype=np.float64)
    npix = 12
    point_only = create_from_arrays(
        ra_rad=np.asarray([0.1, 0.2]),
        dec_rad=np.asarray([0.0, 0.0]),
        flux=np.asarray([1.0, 2.0]),
        reference_frequency=150e6,
        precision=precision,
    )
    hybrid = point_only.replace(
        healpix=HealpixData(
            maps=np.full((frequencies.size, npix), 9.0, dtype=np.float64),
            nside=1,
            frequencies=frequencies,
            coordinate_frame="icrs",
        )
    )
    assert hybrid.formats == {SkyFormat.POINT_SOURCES, SkyFormat.HEALPIX}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        combined = _combine_models(
            [hybrid, point_only],
            representation=SkyFormat.POINT_SOURCES,
            precision=precision,
            mixed_model_policy="allow",
        )

    assert combined.formats == {SkyFormat.POINT_SOURCES}
    assert combined.healpix is None
    assert combined.n_point_sources == 4
    assert [str(w.message) for w in caught] == []

    # The same shape is unreachable from a configuration: the representation
    # compatibility gate rejects it before any solver runs.
    from radiosim.core.hybrid import HybridSkyError, check_representation_compatibility

    with pytest.raises(HybridSkyError, match="would discard the HEALPix payload"):
        check_representation_compatibility(
            sky_representation="point_sources",
            contributed_models=[hybrid, point_only],
            resolved_model=combined,
            allow_lossy_point_rasterization=False,
        )


def test_healpix_target_combine_rasterizes_only_behind_the_new_opt_in() -> None:
    """The HEALPix-target combine rasterizes points only behind the opt-in.

    The combine primitive still folds point flux into the map cube, but a
    configuration can only reach it by setting
    ``visibility.allow_lossy_point_rasterization``.
    """
    precision = PrecisionConfig.double()
    frequencies = np.asarray([100e6, 150e6], dtype=np.float64)
    npix = 12
    point_only = create_from_arrays(
        ra_rad=np.asarray([0.1]),
        dec_rad=np.asarray([0.0]),
        flux=np.asarray([5.0]),
        reference_frequency=150e6,
        precision=precision,
    )
    healpix_only = SkyModel(
        healpix=HealpixData(
            maps=np.zeros((frequencies.size, npix), dtype=np.float64),
            nside=1,
            frequencies=frequencies,
            coordinate_frame="icrs",
        ),
        precision=precision,
    )

    combined = _combine_models(
        [point_only, healpix_only],
        representation=SkyFormat.HEALPIX,
        frequencies=frequencies,
        precision=precision,
        mixed_model_policy="allow",
    )

    assert combined.formats == {SkyFormat.HEALPIX}
    assert combined.point is None
    assert float(np.max(np.abs(combined.healpix.maps))) > 0.0

    from radiosim.core.hybrid import HybridSkyError, check_representation_compatibility

    with pytest.raises(HybridSkyError, match="would rasterize 1 point source"):
        check_representation_compatibility(
            sky_representation="healpix_map",
            contributed_models=[point_only, healpix_only],
            resolved_model=combined,
            allow_lossy_point_rasterization=False,
        )
    check_representation_compatibility(
        sky_representation="healpix_map",
        contributed_models=[point_only, healpix_only],
        resolved_model=combined,
        allow_lossy_point_rasterization=True,
    )


def test_point_target_combine_rejects_a_healpix_only_contributor() -> None:
    """A point-target combine rejects a HEALPix-only contributor.

    The rejection message names ``hybrid`` as the lossless alternative.
    """
    precision = PrecisionConfig.double()
    frequencies = np.asarray([100e6, 150e6], dtype=np.float64)
    point_only = create_from_arrays(
        ra_rad=np.asarray([0.1]),
        dec_rad=np.asarray([0.0]),
        flux=np.asarray([5.0]),
        reference_frequency=150e6,
        precision=precision,
    )
    healpix_only = SkyModel(
        healpix=HealpixData(
            maps=np.full((frequencies.size, 12), 3.0, dtype=np.float64),
            nside=1,
            frequencies=frequencies,
            coordinate_frame="icrs",
        ),
        precision=precision,
    )

    with pytest.raises(ValueError) as excinfo:
        _combine_models(
            [point_only, healpix_only],
            representation=SkyFormat.POINT_SOURCES,
            precision=precision,
            mixed_model_policy="allow",
        )
    assert str(excinfo.value) == (
        "Point-source combination requires converting a HEALPix-only model to "
        "point sources, which is lossy. Request "
        "visibility.sky_representation=hybrid to sum a point component and a "
        "HEALPix component without converting either, or re-run with "
        "allow_lossy_point_materialization=True to opt in."
    )


def test_memory_estimate_counts_every_solved_component(tmp_path) -> None:
    """The memory estimate sums every component the requested mode solves.

    A HEALPix run reports its pixel count, and a hybrid run reports points plus
    pixels.
    """
    data = valid_config_mapping(
        tmp_path,
        visibility={
            "sky_representation": "healpix_map",
            "pixel_sum_accuracy": 0.01,
            "allow_lossy_point_rasterization": True,
        },
    )
    simulator = Simulator.from_mapping(data, base_dir=tmp_path)
    simulator.setup()
    assert simulator._source_arrays is None
    assert simulator._sky_model.healpix is not None
    assert simulator._solved_sky_element_count() == (
        simulator._sky_model.n_healpix_pixels
    )
    estimate = simulator.get_memory_estimate()
    assert isinstance(estimate, dict)

    hybrid_dir = tmp_path / "hybrid_memory"
    hybrid_dir.mkdir(exist_ok=True)
    hybrid_sim = Simulator.from_mapping(
        hybrid_config_mapping(hybrid_dir), base_dir=hybrid_dir
    )
    hybrid_sim.setup()
    assert hybrid_sim._solved_sky_element_count() == (
        hybrid_sim._sky_model.n_point_sources + hybrid_sim._sky_model.n_healpix_pixels
    )


# =========================================================================
# Worker policy
# =========================================================================


def test_sky_loading_consumes_the_resolved_worker_count() -> None:
    """Sky loading consumes the resolved worker count.

    Neither ``api/simulator.py`` nor ``load_models_parallel`` hard-codes a worker
    number, so the driver has no default a caller can silently inherit and the
    only call site passes the resolved value.
    """
    simulator_source = _source("src/radiosim/api/simulator.py")
    assert "max_workers=8," not in simulator_source
    assert "max_workers=sky_loading.max_workers," in simulator_source

    signature = inspect.signature(load_models_parallel)
    assert signature.parameters["max_workers"].default is inspect.Parameter.empty


def test_execution_config_expresses_worker_policy_in_two_typed_blocks() -> None:
    """``ExecutionConfig`` expresses worker policy in two typed blocks.

    The ``sky_loading`` and ``solver`` blocks carry the worker count and executor
    kind; see ``tests/unit/test_simulator/test_worker_policy.py`` for how they
    are consumed.
    """
    assert set(ExecutionConfig.model_fields) == {
        "backend",
        "precision",
        "simulator",
        # ``execution.mmode`` is required with ``simulator='mmode'`` and
        # forbidden with ``rime``, so the block is a field of this model.
        "mmode",
        "offline",
        "sky_loading",
        "solver",
        # ``execution.dask`` is required with ``backend='dask'`` and forbidden
        # with any other backend (queue row 12).
        "dask",
        # ``execution.jax`` names the JAX device; it is required with
        # ``backend='jax'`` and refused with any other backend.
        "jax",
    }
    execution = ExecutionConfig()
    assert execution.sky_loading.max_workers is None
    assert execution.sky_loading.executor == "auto"
    assert execution.solver.workers == 1
    assert execution.solver.executor == "thread"


def test_execution_config_backend_literal_now_offers_dask() -> None:
    """The ``execution.backend`` literal offers ``dask``, not ``numba``.

    ``dask`` is the name of what the class actually is (NumPy kernels on
    Dask arrays); the removed ``numba`` literal gets the rejection asserted here
    and in ``tests/unit/test_io/test_config.py``, so no config name exists that
    the registry cannot construct.
    """
    backend_literals = set(
        getattr(ExecutionConfig.model_fields["backend"].annotation, "__args__", ())
    )
    assert backend_literals == {"auto", "numpy", "jax", "dask"}
    with pytest.raises(Exception, match="removed before v1.0"):
        ExecutionConfig(backend="numba")


def test_run_no_longer_advertises_n_workers(tmp_path) -> None:
    """``run()`` no longer advertises an ``n_workers`` parameter.

    The rejection is Python's own ``TypeError`` naming the removed keyword,
    ``progress`` is keyword-only, and solver concurrency is expressed once, in
    ``execution.solver.workers``.
    """
    signature = inspect.signature(Simulator.run)
    assert list(signature.parameters) == ["self", "progress"]
    assert signature.parameters["progress"].kind is inspect.Parameter.KEYWORD_ONLY
    docstring = Simulator.run.__doc__ or ""
    assert "Number of parallel workers (default: auto)" not in docstring
    assert "execution.solver.workers" in docstring

    simulator = Simulator.from_mapping(
        valid_config_mapping(tmp_path), base_dir=tmp_path
    )
    with pytest.raises(TypeError, match="n_workers"):
        simulator.run(n_workers=1)  # type: ignore[call-arg]


def test_no_worker_value_is_recorded_in_provenance(tmp_path) -> None:
    """No worker value is recorded in the bounded result snapshot.

    The resolved worker policy does reach ``SimulationResult.resolved_config``
    and therefore ``provenance_sha256``, the HDF5 ``resolved_config_json`` and
    the summary JSON (``tests/unit/test_simulator/test_worker_policy.py``), and
    the executed loader policy is surfaced in ``SimulationResult.history`` and in
    the summary-JSON ``execution`` block.  ``to_summary_snapshot()``, however,
    is a bounded metadata view that embeds no resolved configuration and stays
    free of worker values.  The count the solver executes is exactly the
    resolved, already-clamped ``ResolvedSolverExecutionConfig.workers``, so
    there is no separate executed value that could diverge from the resolved one.
    """
    result = Simulator.from_mapping(
        valid_config_mapping(tmp_path), base_dir=tmp_path
    ).run(progress=False)
    snapshot = result.to_summary_snapshot()
    flattened = repr(snapshot)
    assert "max_workers" not in flattened
    assert "n_workers" not in flattened
    assert "workers" not in flattened


# =========================================================================
# Backend truthfulness and accumulation
# =========================================================================


def test_get_backend_auto_is_deterministic_numpy() -> None:
    """``auto`` deterministically selects NumPy.

    ``auto`` returns a real ``NumPyBackend`` whose provenance name says what
    executed, asks NumPy to honor the requested precision, and never imports or
    probes JAX; accelerator discovery is explicit.
    """
    backend = get_backend("auto")
    assert isinstance(backend, NumPyBackend)
    assert backend.name == "numpy-cpu"
    assert backend.xp is np


def test_no_numba_kernel_decorator_exists_in_the_package() -> None:
    """No Numba kernel decorator or ``numba`` backend module exists.

    The decorator sweep asserts zero matches: the compiled kernels are
    compiled by **JAX**, through ``ArrayBackend.compile`` at a call site, not by
    a Numba decorator.
    """
    pattern = re.compile(r"@(njit|jit|vectorize|guvectorize|cuda\.jit)\b")
    offenders = [
        str(path.relative_to(REPO_ROOT))
        for path in iter_tracked_files(
            REPO_ROOT / "src" / "radiosim", suffixes=PYTHON_SUFFIXES
        )
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []

    assert not (
        REPO_ROOT / "src" / "radiosim" / "backends" / "numba_backend.py"
    ).exists()
    dask_source = _source("src/radiosim/backends/dask_backend.py")
    assert "import numba" not in dask_source
    assert "prange(" not in dask_source
    assert "def jit_compile" not in dask_source


def test_dask_backend_docstring_makes_no_compilation_claim() -> None:
    """The Dask backend docstring makes no compilation claim.

    The class states what it is and states explicitly that no compilation ever
    occurred and none is added.
    """
    docstring = DaskBackend.__doc__ or ""
    assert "JIT" not in docstring
    assert "parallel loops" not in docstring
    assert "It compiles nothing." in docstring
    module_doc = sys.modules[DaskBackend.__module__].__doc__ or ""
    assert "it never" in module_doc and "compiled a single kernel" in module_doc
    # Since queue row 12 the backend always computes on Dask arrays, so its
    # namespace is not plain NumPy and its name carries the chunking choice.
    assert DaskBackend(mode="cpu", chunks="whole_array").name == (
        "dask-cpu[whole_array]"
    )
    assert DaskBackend(mode="cpu", chunks="whole_array").xp is not np


def test_rime_simulator_claims_only_the_measured_gpu() -> None:
    """``RIMESimulator.supports_gpu`` is ``True`` and names what was measured.

    It was ``False`` until an end-to-end run on one NVIDIA GPU was recorded.
    """
    simulator = RIMESimulator()
    assert simulator.supports_gpu is True
    docstring = " ".join((type(simulator).supports_gpu.__doc__ or "").split())
    assert "RTX 3090" in docstring
    assert "It is not a promise of speed" in docstring


def test_rime_simulator_docstring_states_the_canonical_chain_order() -> None:
    """The ``RIMESimulator`` docstring states the canonical Jones chain order.

    The class docstring must state the order ``_build_jones_chain`` actually
    builds rather than a superseded one; this is asserted against the current
    canonical order (``P`` sky-side of ``C``) and against two stale orders.
    """
    docstring = RIMESimulator.__doc__ or ""
    assert "J = B @ G @ D @ P @ E @ T @ Z @ K" not in docstring
    assert "J = H @ G @ B @ D @ P @ C @ E @ T @ Z" not in docstring
    assert "J = H @ G @ B @ Rc @ Kd @ X @ D @ C @ E @ P @ T @ Z" in " ".join(
        docstring.split()
    )


def test_point_solver_accumulates_one_set_at_per_time_baseline_frequency(
    tmp_path,
) -> None:
    """The point solver assembles blocks and makes zero ``set_at`` calls.

    The solver assembles one ``(B, F, 2, 2)`` block per time and exactly one
    ``(T, B, F, 2, 2)`` cube per call, because the compiled kernel is
    baseline-batched and returns the whole ``(B, 2, 2)`` block from one call.
    That is ``T + 1`` ``stack`` calls and no per-``(t, b, f)`` ``set_at``
    accumulation.  The shape itself is asserted in
    ``tests/unit/test_core/test_visibility_accumulation.py``; this pin only
    records that the per-cell write shape is gone.
    """
    instrument, beam_system, receptors = _solver_components(tmp_path)
    backend = _SetAtCountingBackend()
    cube = calculate_visibility(
        instrument=instrument,
        beam_system=beam_system,
        source_arrays=_workload_point_sources(polarized=True, gaussian=False),
        location=WORKLOAD_LOCATION,
        time_grid=WORKLOAD_TIME_GRID,
        frequencies=_WORKLOAD_FREQS,
        backend=backend,
        receptors=receptors,
    )
    n_times, n_baselines, n_freqs = cube.shape[:3]
    assert backend.set_at_calls == 0
    assert backend.stack_calls == n_times + 1
    assert backend.cube_assemblies == [tuple(np.asarray(cube).shape)]


def test_healpix_solver_accumulates_one_set_at_per_time_baseline_frequency(
    tmp_path,
) -> None:
    """The HEALPix solver assembles blocks and makes zero ``set_at`` calls.

    Same property as the point solver above, in both the scalar and the
    polarized HEALPix path.
    """
    instrument, beam_system, receptors = _solver_components(tmp_path)
    backend = _SetAtCountingBackend()
    cube = calculate_visibility_healpix(
        _workload_healpix_model(polarized=False),
        instrument=instrument,
        beam_system=beam_system,
        location=WORKLOAD_LOCATION,
        time_grid=WORKLOAD_TIME_GRID,
        frequencies=_WORKLOAD_FREQS,
        backend=backend,
        receptors=receptors,
        include_polarization=False,
        pixel_measure="catalogue_flux",
    )
    n_times, n_baselines, n_freqs = cube.shape[:3]
    assert backend.set_at_calls == 0
    assert backend.stack_calls == n_times + 1
    assert backend.cube_assemblies == [tuple(np.asarray(cube).shape)]


def test_healpix_solver_rebuilds_the_constant_receptor_transforms_per_time() -> None:
    """The HEALPix solver builds the constant receptor terms once, not per time.

    The run-constant receptor chain terms (``H_p`` and ``C_p``) are resolved by
    one ``_resolved_receptor_terms`` call above the time loop.  The per-time body
    is the ``_time_step`` closure that each solver worker walks over its contiguous
    time range, and the per-channel body (``_channel_operands``, called for each
    channel of each block) passes a frequency index to every term but never uses
    it to write into a cube.
    """
    source = _source("src/radiosim/core/visibility_healpix.py")
    time_loop = source.index("def _time_step(time_idx: int")
    transforms = source.index("receptor_terms = _resolved_receptor_terms(")
    channel_body = source.index("def _channel_operands(freq_idx: int")
    channel_loop = source.index("in channel_blocks(")
    assert transforms < time_loop < channel_body < channel_loop
    assert source.count("def _time_step(") == 1
    assert source.count("receptor_terms = _resolved_receptor_terms(") == 1
    assert "_receptor_transforms" not in source
    # No per-cell output write survives: the index reaches terms, not a cube.
    assert "set_at" not in source


def test_backend_surface_exposes_the_compilation_boundary() -> None:
    """The backend surface exposes the compilation boundary.

    ``ArrayBackend`` carries ``supports_compilation`` (default ``False``) and
    ``compile`` (default identity), so the solvers can request compilation
    without importing JAX.
    """
    for attribute in ("compile", "supports_compilation"):
        assert hasattr(ArrayBackend, attribute), attribute
    assert ArrayBackend.supports_compilation.fget(None) is False  # type: ignore[arg-type]

    marker = object()

    def _reference() -> object:
        return marker

    numpy_backend = NumPyBackend()
    dask_backend = DaskBackend(mode="cpu", chunks="whole_array")
    for backend in (numpy_backend, dask_backend):
        assert backend.supports_compilation is False
        assert backend.compile(_reference) is _reference

    # The removed Numba helper answers with its replacement rather than a bare
    # attribute miss.
    with pytest.raises(AttributeError, match="removed before v1.0"):
        dask_backend.jit_compile  # noqa: B018

    jax_backend = get_backend("jax", device="cpu")
    assert jax_backend.supports_compilation is True


def test_exactly_one_solver_call_site_requests_compilation() -> None:
    """Two solver modules request compilation, and nothing else does.

    The direct-sum solvers compile one kernel -- the per-(time, frequency)
    baseline-batched contraction in the contraction module -- and since row M1
    the m-mode solver compiles its two dense stages (the per-``m`` block
    contraction and the exposure synthesis).  ``backend.compile`` is called from
    those two modules and nowhere else, and no direct ``.jit(``/``.vmap(`` call
    escapes the JAX backend.
    """
    compile_callers: list[str] = []
    private_callers: list[str] = []
    compile_pattern = re.compile(r"\bbackend\.compile\s*\(")
    private_pattern = re.compile(r"\.(jit|vmap|jit_compile)\s*\(")
    for path in iter_tracked_files(
        REPO_ROOT / "src" / "radiosim", suffixes=PYTHON_SUFFIXES
    ):
        text = path.read_text(encoding="utf-8")
        relative = str(path.relative_to(REPO_ROOT))
        for match in compile_pattern.finditer(text):
            line = text[: match.start()].count("\n") + 1
            compile_callers.append(f"{relative}:{line}")
        if path.name == "jax_backend.py":
            continue
        for match in private_pattern.finditer(text):
            line = text[: match.start()].count("\n") + 1
            private_callers.append(f"{relative}:{line}")

    assert private_callers == []
    assert sorted({caller.split(":")[0] for caller in compile_callers}) == [
        "src/radiosim/core/contraction.py",
        "src/radiosim/core/mmode/solver.py",
    ], compile_callers


def test_jax_synchronize_blocks_on_the_callers_array() -> None:
    """``synchronize`` blocks on the caller's array.

    Blocking on a freshly constructed throwaway constant would complete
    immediately and order none of the caller's work, making every JAX timing
    number meaningless.  This is asserted by execution.
    """
    import inspect as _inspect

    backend = get_backend("jax", device="cpu")
    signature = _inspect.signature(type(backend).synchronize)
    assert list(signature.parameters) == ["self", "arr"]
    assert signature.parameters["arr"].default is None

    pending = backend.exp(backend.asarray([1.0, 2.0, 3.0]))
    ready = backend.synchronize(pending)
    assert ready is not None
    assert np.allclose(backend.to_numpy(ready), np.exp([1.0, 2.0, 3.0]))
    assert backend.synchronize() is None


def test_jax_cpu_dependency_remains_exact_in_every_cpu_pixi_environment() -> None:
    """The CPU JAX dependency is exact in every CPU pixi environment.

    The ``jax-cpu`` feature pins ``jax``/``jaxlib`` 0.10.x ``cpu_*`` builds and
    is carried into every CPU environment, so the NumPy/JAX parity tests run in
    each of them instead of skipping.  The ``cpu*`` build constraint is asserted
    because conda-forge also ships CUDA ``jaxlib`` variants on the Linux
    subdirs.

    The optional ``crossval`` environment is ``default`` plus one feature, in
    ``default``'s own solve group.  The Linux-only, non-gating ``gpu``
    environment intentionally omits ``jax-cpu`` because the CUDA plugin/PJRT
    stack has a separate ``gpu-py311`` solve group.

    The optional reference-simulator environments (one ``crossval-<name>`` per
    simulator) are ``default`` plus their feature.  Those whose dependencies
    leave ``default``'s lock unchanged share its solve group; ``fftvis``,
    ``oskar`` and ``casa`` have their own, because their native dependencies
    would move it.  ``crossval-casa`` omits ``jax-cpu``: conda-forge's
    ``casatools`` and ``jaxlib`` need different ``libabseil`` builds.
    """
    pixi_toml = _source("pixi.toml")
    assert "[feature.jax-cpu.dependencies]" in pixi_toml
    assert 'jax = ">=0.10.2,<0.11"' in pixi_toml
    assert 'build = "cpu*"' in pixi_toml
    assert 'numpy = ">=1.24,<2.5"' in pixi_toml

    manifest = tomllib.loads(pixi_toml)
    environments = manifest["environments"]
    shared_group = {
        "crossval-matvis",
        "crossval-africanus",
        "crossval-ehtim",
        "crossval-herasim",
    }
    own_group = {"crossval-fftvis", "crossval-oskar", "crossval-casa"}
    assert (
        set(environments)
        == {"default", "py312", "crossval", "gpu"} | shared_group | own_group
    )
    for name in shared_group | own_group:
        expected = ["py311", "jax-cpu", name]
        if name == "crossval-casa":
            expected = ["py311", name]
        assert environments[name]["features"] == expected, name
        same_group = (
            environments[name]["solve-group"] == environments["default"]["solve-group"]
        )
        assert same_group is (name in shared_group), name
    for name in ("default", "py312", "crossval"):
        declaration = environments[name]
        features = (
            declaration if isinstance(declaration, list) else declaration["features"]
        )
        assert "jax-cpu" in features, name
    assert environments["gpu"] == {
        "features": ["py311", "jax-gpu"],
        "solve-group": "gpu-py311",
    }
    # The optional environment is `default` plus one feature, in `default`'s own
    # solve group, so it cannot resolve a different stack.
    assert (
        environments["crossval"]["solve-group"]
        == (environments["default"]["solve-group"])
    )
    assert set(environments["default"]["features"]) < set(
        environments["crossval"]["features"]
    )
    assert "[feature.py311.dependencies]" in pixi_toml
    assert "[feature.py312.dependencies]" in pixi_toml

    # The dependency is real, not just declared: the JAX parity tests can only
    # run because this import succeeds in the gate environment.
    import jax

    assert jax.devices()[0].platform == "cpu"


def test_the_benchmark_harness_task_and_performance_test_now_exist() -> None:
    """The benchmark harness, its pixi task, and its performance test exist.

    The benchmark package, the ``bench`` task, and ``tests/performance/`` are the
    surfaces for producing performance evidence.  The directory listings are
    asserted exactly so that a stray new file in either directory is visible in
    a diff.
    """
    performance = sorted(
        p.name for p in (REPO_ROOT / "tests" / "performance").glob("*.py")
    )
    integration = sorted(
        p.name for p in (REPO_ROOT / "tests" / "integration").glob("*.py")
    )
    assert performance == [
        "__init__.py",
        "test_backend_benchmarks.py",
        "test_newer_term_benchmarks.py",
        "test_sci004_mmode.py",
    ]
    assert integration == [
        "__init__.py",
        "test_cli_end_to_end.py",
        "test_hybrid_end_to_end.py",
        "test_job_cancel_commit.py",
        "test_job_layer_end_to_end.py",
        "test_job_resume_cli.py",
        "test_job_resume_end_to_end.py",
        "test_jones_end_to_end.py",
        "test_location_precedence_dataset.py",
        "test_mmode_integration_fraction_oracle.py",
        "test_mmode_wheel_hashing.py",
        "test_noise_covariance_end_to_end.py",
        "test_noise_end_to_end.py",
        "test_sci004_mmode.py",
        "test_sci005_beam_physics.py",
        "test_sci006_output_roundtrip.py",
        "test_spectral_loss_policy_oracle.py",
        "test_standard_export_phase_convention.py",
    ]

    benchmarks = REPO_ROOT / "src" / "radiosim" / "benchmarks"
    assert benchmarks.is_dir()
    assert sorted(p.name for p in benchmarks.glob("*.py")) == [
        "__init__.py",
        "harness.py",
        "record.py",
    ]

    pixi_toml = _source("pixi.toml")
    assert 'bench = "python -m pytest tests/performance/ -m performance"' in pixi_toml

    # The benchmarks must not become a gate: performance tests never gate; CI
    # continues to run only ``-m "not slow"``.
    performance_source = _source("tests/performance/test_backend_benchmarks.py")
    assert (
        "pytestmark = [pytest.mark.performance, pytest.mark.slow]" in performance_source
    )


# =========================================================================
# Offline policy and executor degradation
# =========================================================================


def test_forced_offline_policy_short_circuits_the_socket_probe(
    monkeypatch,
) -> None:
    """A forced-offline policy short-circuits the socket probe.

    A forced-offline ``NetworkStatus`` leaves the module cache empty, and the
    installed policy -- not the TTL cache -- is the authority, so
    ``is_online()`` probes no socket at all.
    """
    monkeypatch.setattr(network_module, "_cached_status", None)
    status = network_module.get_network_status(offline=True)
    assert status.forced_offline is True
    assert status.internet is False
    assert network_module._cached_status is None

    probed: list[tuple[str, int]] = []

    def fake_socket(host: str, port: int, timeout: float) -> bool:
        probed.append((host, port))
        return True

    monkeypatch.setattr(network_module, "_check_socket", fake_socket)
    monkeypatch.setattr(network_module, "_offline_policy", True)
    assert network_module.is_online() is False
    assert probed == []


def test_require_service_consults_the_installed_offline_policy(
    monkeypatch,
) -> None:
    """``require_service`` consults the installed offline policy.

    The gate reads the policy before it probes the service's own host, so a
    forced-offline run fails a network-requiring loader without a probe.
    """
    source = inspect.getsource(network_module.require_service)
    assert source.index("if _offline_policy:") < source.index("if not check_service(")
    assert "offline" not in inspect.signature(network_module.require_service).parameters

    probed: list[tuple[str, int]] = []
    monkeypatch.setattr(network_module, "_cached_status", None)
    monkeypatch.setattr(
        network_module,
        "_check_socket",
        lambda host, port, timeout: probed.append((host, port)) or True,
    )
    monkeypatch.setattr(network_module, "_offline_policy", True)
    with pytest.raises(ConnectionError, match="No internet connection"):
        network_module.require_service("vizier", "download catalog 'gleam'")
    assert probed == []


def test_an_explicit_process_request_is_rejected_and_auto_degradation_recorded(
    caplog, monkeypatch
) -> None:
    """An explicit process request is rejected; ``auto`` degradation is recorded.

    When the pickle probe fails, an *explicit* ``executor="process"`` request is
    rejected outright, while an ``auto`` request degrades to threads and records
    the degradation in ``LoaderExecutionRecord``.
    """
    parallel_module = importlib.import_module("radiosim.core.sky.operations.parallel")
    monkeypatch.setattr(
        parallel_module,
        "_pickle_probe",
        lambda *args, **kwargs: ("test_sources", "cannot pickle 'function' object"),
    )

    loaders = [
        ("test_sources", {"num_sources": 1, "distribution": "uniform", "seed": 1})
    ]
    with pytest.raises(parallel_module.WorkerPolicyError, match="requested explicitly"):
        load_models_parallel(
            loaders,
            2,
            precision=PrecisionConfig.double(),
            strict=True,
            executor="process",
        )

    with caplog.at_level("WARNING", logger=parallel_module.__name__):
        models, record = load_models_parallel(
            loaders,
            2,
            precision=PrecisionConfig.double(),
            strict=True,
            executor="auto",
        )

    assert len(models) == 1
    assert record.requested_executor == "auto"
    assert record.actual_executor == "thread"
    assert record.degraded_reason is not None
    assert any(
        "Falling back to thread pool" in message.message for message in caplog.records
    )
    assert "LoaderExecutionRecord" in _source(
        "src/radiosim/core/sky/operations/parallel.py"
    )


def test_recommend_executor_is_registry_driven() -> None:
    """Executor recommendation is driven by the loader registry."""
    from radiosim.core.sky.operations.parallel import recommend_executor_for_loaders

    assert recommend_executor_for_loaders([("test_sources", {})]) == "process"
    assert recommend_executor_for_loaders([("gleam", {})]) == "thread"


# =========================================================================
# Baseline fingerprints
# =========================================================================


# The scientific digests below are *checkout-independent*: the scientific digest
# does not hash the absolute antenna-layout path carried by the instrument
# snapshot or the filesystem-transport keys of the beam snapshot, so the same
# commit checked out at any path reproduces them.  They remain per-environment,
# because the astropy version difference described in this module's docstring
# still moves the last bits of every visibility.
#
# Each value is a recorded *observation*, and each cell holds the set of
# observations made in it.  The ``linux-64`` and ``osx-64`` rows were harvested
# from CI logs, which print the full measured digest in the pytest string diff;
# the ``osx-arm64`` rows were measured locally.  A second observation in a
# ``linux-64`` cell is a distinct machine class: the first observations were
# measured on both AMD EPYC 9V74 and EPYC 7763 runners, so the CPU model string
# is not the discriminator, and one py311 runner reproduced both classes, the
# second with NumPy's AVX-512 dispatch and OpenBLAS's runtime core changed.  The
# changed cubes were within the float64 tolerance predicate by wide margins (max
# absolute deltas 7.11e-15, 3.47e-18, and 1.57e-21).  Adding a further
# observation to any cell requires deciding from evidence that it is a machine
# class and not a regression.  Since the CPU pin of 2026-12-11 (see the comment
# below ``_IERS_UNMEASURED_ENVIRONMENTS``), a second ``linux-64`` value means the
# pinned level itself gives another digest on that runner, which is a finding to
# investigate, not a machine class to record.
#
# Since the rime solver record carries ``iers_table_sha256`` (the pinned
# offline IERS table), every ``scientific_sha256`` here changed even where the
# cube did not.  Only the two osx-arm64 cells were re-measured, each reproduced
# in two fresh processes; the ``linux-64`` and ``osx-64`` observations cannot be
# recomputed without their runners and were dropped.  The linux-64 cells were
# later measured on ``compute04`` (see the linux-64 notes near the top), and
# the osx-64 cells on a hosted Intel runner (queue row 10; see the osx-64
# measurement note near the top).  The raw-cube tables keep their py311 cells,
# whose cubes the pinned table left bit-identical on osx-arm64.
#
# Both shipped configurations draw their sky with ``distribution: random``
# (``config.yaml`` seed 42, ``receptor_circular_example.yaml`` seed 7).  When
# that generator began drawing declination uniform in ``sin(dec)`` -- uniform
# on the sphere -- instead of uniform in degrees, every cell of all four tables
# moved: the right ascensions and fluxes drawn for a seed are bit-identical,
# only the declinations changed (with the generator's declination step reverted
# to the earlier law, every earlier cell reproduced on osx-arm64 in both Python
# environments).  The four ``osx-arm64`` cells of each configuration were
# re-measured in two fresh processes per Python environment, under the locked
# environments as they stand.  The ``linux-64-py311`` and ``osx-64-py311``
# cells of ``_SHIPPED_CONFIG_PRE_TAPER_CUBE_DIGESTS`` were CI-harvested and
# cannot be recomputed here, so they were dropped.  The linux-64 cells now
# held were measured on ``compute04`` under the CPU pin, and the osx-64 cells
# on a hosted Intel runner (queue row 10; see the notes near the top).
#
# When that draw was solved from the band edge nearer a pole instead of through
# ``arcsin``, its declinations moved by rounding only.  The eight ``osx-arm64``
# cells of ``config.yaml`` moved and were re-measured in two fresh processes per
# Python environment; no visibility moved by more than 6.6e-16 of the largest
# one, and with only the declination step reverted all eight earlier values
# reproduce.  ``receptor_circular_example.yaml`` (three sources) did not move.
# No cell of another platform was left in these tables to drop.
#
# When the UTC grid became exact (each sample centre the correctly rounded
# two-part Julian date of the exact instant, queue row 70), the
# ``scientific_sha256`` cells of both configurations moved and were re-measured
# in two fresh processes per Python environment: of the time coordinates, 48 of
# 60 (``config.yaml``) and 6 of 6 (``receptor_circular_example.yaml``) centres
# changed, by at most 4.8e-12 s, and on osx-arm64 every raw cube stayed
# bit-identical, so no cube-digest cell moved there (on linux-64 the two
# ``config.yaml`` cubes did; see the re-measurement note near the top).
#
# Row 62 (2026-12-11): the osx-arm64 cells that moved here were re-measured
# (two fresh processes each, py311 and py312) when the analytic beams began
# forming sin(theta) as cos(alt) instead of sin(fl(pi/2) - alt); over the 23
# captured cubes they moved by at most 2.1e-14, 5.2e-15 of their peak.  The
# linux-64 cells were re-measured on ``compute04`` at the merge (see the note
# on the linux-64 re-measurement near the top); the osx-64 cells were
# re-measured on 2026-12-21 (queue row 10; see the osx-64 measurement note
# near the top).
#
# The two changes above were made on separate branches, so the eight
# ``scientific_sha256`` cells were re-measured once more where they met (two
# fresh processes per Python environment).  Every raw cube is bit-identical to
# row 62's, so its cube cells stand; row 70's time coordinates enter the digest
# on top.  A tree holding only those two changes gives the same eight values.
#
# When the resolved site became the configured one (queue row 71) the same
# eight cells moved again and were re-measured in two fresh processes per Python
# environment: the latitude went from -30.721519999999995 to -30.72152 and the
# height from 1073.0000000011523 to 1073.0 m, the geocentric position is
# unchanged, and every raw cube stayed bit-identical.
#
# When the shipped configurations took the registry height of HERA, 1051.69 m
# instead of 1073 m, all sixteen ``osx-arm64`` cells of the four tables moved
# and were re-measured in two fresh processes per Python environment; with
# 1073 m put back in the document every earlier value reproduces.  No
# visibility moved by more than 8.8e-11 (``config.yaml``) or 1.4e-10
# (``receptor_circular_example.yaml``) of the largest one.
#
# The row 71 and HERA-height values were measured on a branch without row 62;
# at checkpoint 2 the osx-arm64 cells were re-measured on the merged tree.
#: Queue row M1 (2026-12-24) moved these scientific digests through the
#: ``execution_path`` label alone: both shipped skies carry no Q, U or V, so the
#: point solver runs its Stokes-I kernel and the label now says ``"scalar"``.
#: The cubes are bit-identical (their cube digests below did not move; checked
#: against ``5f65ea87`` on an M1 Pro).  osx-arm64 measured on an M1 Pro, linux-64
#: on ``compute04``; the osx-64 cells come from the failure logs of CI run
#: 51743408743 at ``9a0de8f0``.
_SHIPPED_CONFIG_PRE_TAPER_FINGERPRINTS: dict[str, dict[str, tuple[str, ...]]] = {
    "config.yaml": {
        "linux-64-py311": (
            "c1f39f059e2c85c70f1d6c7ee3648d56e5c7ce9eb9dd5592dc2f02e52c8cb658",
        ),
        "linux-64-py312": (
            "373ec3ce069949e3155253e804a04a0f623d3ced29c00ea689509f9305eec9ca",
        ),
        "osx-64-py311": (
            "4e6e81978007cf7b4096c8d04d153784195226f3ececc1bc980732f5d904c896",
        ),
        "osx-64-py312": (
            "5a422d5939824374bff84ccaf44183e2d390201ecb428a961bb1a68dee2d603a",
        ),
        "osx-arm64-py311": (
            "eb8f0e8b719358f8d9c07143fcd9e90a5ed77dd72aa8edb2f42f69ebbd6ba894",
        ),
        "osx-arm64-py312": (
            "f253cda88ed62d10bce3c1a766cab523e709308bf532f3ce0049f8117061c77d",
        ),
    },
    "receptor_circular_example.yaml": {
        "linux-64-py311": (
            "a756f028dafac5981cbe1ffe3693ce1278627598b082f3e2d9da3bea4536ced9",
        ),
        "linux-64-py312": (
            "2ac147d92f24463101ece624f0d5566d099c2e450234730532e26692d8ed4708",
        ),
        "osx-64-py311": (
            "d45525bb721d0545f7a577ee8e38be98f98fe831c0d75da312e878e79f2e0d9c",
        ),
        "osx-64-py312": (
            "10f8ac589f6096d0bb2dcd673d6682f61db0ee644fd4c275be3d4143ccdc7dbd",
        ),
        "osx-arm64-py311": (
            "a5b020f7432249b61dc2bdd423dc9c3d7eb721ec6ce7b476ff8313d114553cfe",
        ),
        "osx-arm64-py312": (
            "ca9293cbf4e0613b7ac7e7315319ec69fc2029b621344666481760729500b314",
        ),
    },
}

#: The raw visibility-cube digests of the two shipped configurations, asserted
#: directly alongside the ``scientific_sha256`` pins so that a change in the
#: provenance surface can be told apart from a change in the science.  Recipe:
#: ``sha256`` of the C-contiguous ``complex128`` buffer.  All values are
#: distinct, which is the same per-``(platform, python)`` structure every other
#: pin family in this module shows.
#:
#: The earlier ``linux-64-py311`` cells (which held two observations, one per
#: runner machine class) and the ``osx-64-py311`` cells were dropped when the
#: random test-source declination law changed, as described above
#: ``_SHIPPED_CONFIG_PRE_TAPER_FINGERPRINTS``.  The earlier second class came
#: from runners dispatching the AVX-512 tiers (an AMD EPYC 9V74 and an Intel
#: Xeon Platinum 8370C).  The ``linux-64`` cells now held were measured on
#: ``compute04`` under the CPU pin, which forces such a runner down to the AVX2
#: level, so each holds one value.
# Row 62 (2026-12-11): the osx-arm64 cells that moved here were re-measured
# (two fresh processes each, py311 and py312) when the analytic beams began
# forming sin(theta) as cos(alt) instead of sin(fl(pi/2) - alt); over the 23
# captured cubes they moved by at most 2.1e-14, 5.2e-15 of their peak.  The
# linux-64 cells were re-measured on ``compute04`` at the merge (see the note
# on the linux-64 re-measurement near the top); the osx-64 cells were
# re-measured on 2026-12-21 (queue row 10; see the osx-64 measurement note
# near the top).
_SHIPPED_CONFIG_PRE_TAPER_CUBE_DIGESTS: dict[str, dict[str, tuple[str, ...]]] = {
    "config.yaml": {
        "linux-64-py311": (
            "f2e0ff0d138def48f54b9ef9c757de57fd8a70bee47459b9e32aaef955ca5bc2",
        ),
        "linux-64-py312": (
            "bea3f00aca0bf14edad02b24b58890fccff32183c1528f532bd94ab74df9b5ce",
        ),
        "osx-64-py311": (
            "d2b13a85bf53b9d364965b01c2badd33c744ed6102ec964f0de5151510b22b03",
        ),
        "osx-64-py312": (
            "8e7421b2c2100a0ebdc3d1d4a73b960cb31f47f44b0da4b322070586230f24a0",
        ),
        "osx-arm64-py311": (
            "7371664147f32ea12856ed452fc9aa1415842d5c607053b971d2504f8feace56",
        ),
        "osx-arm64-py312": (
            "b0581325812a8d7915b55a4efd325199129cf0823b376ad6be5a23473e7cce93",
        ),
    },
    "receptor_circular_example.yaml": {
        "linux-64-py311": (
            "4b412cba54f90429228abd276b0aef5a9307ba56ecb7cf54d283c65fbc43aa2c",
        ),
        "linux-64-py312": (
            "0b0124da3f16b767786c42e052cec41e686984ef9c5172bfd420b84470610660",
        ),
        "osx-64-py311": (
            "669a241f7630bde69ef101794984eb868c2e43c1c83da006dfba15c0c9f7e852",
        ),
        "osx-64-py312": (
            "976d94602cc99c34f442bbc9870c93663482313097f897f67db69448d6d64321",
        ),
        "osx-arm64-py311": (
            "2707304e42fdadd618271e2d37c4246e71947c4bd0a7f5f5f70e3d2e60a90efc",
        ),
        "osx-arm64-py312": (
            "5edea6f094181aac31605bba79e6b737d0c3374e0e946dce592c6921b37b64e9",
        ),
    },
}


def _raw_cube_digest(cube: Any) -> str:
    """Digest a published cube as the raw C-order byte buffer."""
    array = np.ascontiguousarray(np.asarray(cube))
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


# The two shipped configurations' beams are tapered circular apertures, so they
# changed when each taper became the exact transform of its illumination with
# the requested realized edge.  The six-cell tables above were measured before
# that and are retained, unchanged, as an explicit pre-exact-taper ablation
# (``_previous_circular_taper``) protecting the rest of the pipeline in every
# environment.  The production tables below were measured on osx-arm64 in both
# locked Python environments, each cell reproduced in two fresh processes;
# other platform cells must be measured independently and fail closed until
# then.  Do not copy them from any other table.  The linux-64 cells were
# measured on 2026-12-11 (see the comment below
# ``_IERS_UNMEASURED_ENVIRONMENTS``), and the osx-64 cells on 2026-12-21
# (queue row 10; see the osx-64 measurement note near the top).  Both
# scientific cells and the
# py312 cube cells were re-measured (two fresh processes each) when the rime
# solver began running under, and recording, the pinned offline IERS table.
# All four cells of each configuration were re-measured again (two fresh
# processes each) when the random test-source declination law changed, and the
# ``config.yaml`` cells once more when its rounding did (see above).
# Row 62 (2026-12-11): the osx-arm64 cells that moved here were re-measured
# (two fresh processes each, py311 and py312) when the analytic beams began
# forming sin(theta) as cos(alt) instead of sin(fl(pi/2) - alt); over the 23
# captured cubes they moved by at most 2.1e-14, 5.2e-15 of their peak.  The
# linux-64 cells were re-measured on ``compute04`` at the merge (see the note
# on the linux-64 re-measurement near the top); the osx-64 cells were
# re-measured on 2026-12-21 (queue row 10; see the osx-64 measurement note
# near the top).
#: Queue row M1 (2026-12-24) moved these scientific digests through the
#: ``execution_path`` label alone: both shipped skies carry no Q, U or V, so the
#: point solver runs its Stokes-I kernel and the label now says ``"scalar"``.
#: The cubes are bit-identical (their cube digests below did not move; checked
#: against ``5f65ea87`` on an M1 Pro).  osx-arm64 measured on an M1 Pro, linux-64
#: on ``compute04``; the osx-64 cells come from the failure logs of CI run
#: 51743408743 at ``9a0de8f0``.
_SHIPPED_CONFIG_FINGERPRINTS: dict[str, dict[str, tuple[str, ...]]] = {
    "config.yaml": {
        "linux-64-py311": (
            "d73c01d996b938d70bae1d7ea5f19e57b98caf428ee976539f9dff2bdf65b19e",
        ),
        "linux-64-py312": (
            "c0898fadbf8fc9f060e824f38cd56e2192dabe8fafefa59a12ef6aab7bfd1c5a",
        ),
        "osx-64-py311": (
            "da283aeae81d2b6106d030476932a3f37579742d18805e2b492174f6954fbcb6",
        ),
        "osx-64-py312": (
            "2bdee88b1dd5a3e428c3552dd8aa44ef2ee87df94e6e56f1194f65f08d41cdb0",
        ),
        "osx-arm64-py311": (
            "02e87bc3bac89a4a8e262c2c841c52738fc8514471a246e4e6ee23510e91b49a",
        ),
        "osx-arm64-py312": (
            "51aa10bd5fd6f7861542cf218afe09dd1fd2ead1b1952156a77d42382d9bc406",
        ),
    },
    "receptor_circular_example.yaml": {
        "linux-64-py311": (
            "3d3472a4c141db8005672cbe953ac8a4f6e1c144f91d59fa34307e568d435204",
        ),
        "linux-64-py312": (
            "655b7dc046a0092aa7cc58a1da46289916a9016b17488d30eb77bd0f254e840a",
        ),
        "osx-64-py311": (
            "22dd82b68ef6d85963b81ae09b508373e698626b2a67ee93fb2c2e9f1aa68b29",
        ),
        "osx-64-py312": (
            "8726baf9d9964599f38de507682e4d1f8562a88853dbe72b25094c478f3f7a8f",
        ),
        "osx-arm64-py311": (
            "bf1b8acb6c101c654929450ed8f77436360a514b06e6554b3cee07e929114ef9",
        ),
        "osx-arm64-py312": (
            "01fcafbfc4b4d8af90370fecaa069e04e5cb5c52e50b3e5f8310e271a8d6d544",
        ),
    },
}
# Row 62 (2026-12-11): the osx-arm64 cells that moved here were re-measured
# (two fresh processes each, py311 and py312) when the analytic beams began
# forming sin(theta) as cos(alt) instead of sin(fl(pi/2) - alt); over the 23
# captured cubes they moved by at most 2.1e-14, 5.2e-15 of their peak.  The
# linux-64 cells were re-measured on ``compute04`` at the merge (see the note
# on the linux-64 re-measurement near the top); the osx-64 cells were
# re-measured on 2026-12-21 (queue row 10; see the osx-64 measurement note
# near the top).
_SHIPPED_CONFIG_CUBE_DIGESTS: dict[str, dict[str, tuple[str, ...]]] = {
    "config.yaml": {
        "linux-64-py311": (
            "b22afedbb2c288c4c11846df1d357c188adf5cd6d9592e5edbd059de960239a6",
        ),
        "linux-64-py312": (
            "9e1363f7cf788ba653c314c98f4e1038d7c984398991b5560c2c33814a3fd98e",
        ),
        "osx-64-py311": (
            "e4faa34e07f64a32f4f1c2fd1d1d0f1c697df6438468674bfaddbc8a2c92df2e",
        ),
        "osx-64-py312": (
            "1bb40d76a0b0ce2be66f319cfaa848706a702f10e970463403304116ead55194",
        ),
        "osx-arm64-py311": (
            "1371a6de6db5f98300c6c4da555e9cbb09ecf3cd367dcc568fed2b0c8f47d384",
        ),
        "osx-arm64-py312": (
            "82c44ae8fc675016310f6d1bb1ea4e59babe1d0d5763bf9a14a2ccb39fe65410",
        ),
    },
    "receptor_circular_example.yaml": {
        "linux-64-py311": (
            "7bdc1242dc740887fd90f1a8ca5b5917fb8146e3ce36d26b8df4241880d3c5da",
        ),
        "linux-64-py312": (
            "9dfe164a3d53d665f421e9aec9556c260561705104285948e2cd02ce14b2bb86",
        ),
        "osx-64-py311": (
            "492388e44fbbc72d7bcad0a213c863764f7efc3fc8c541c18930a10f1d558a95",
        ),
        "osx-64-py312": (
            "d369d17ee4290345a22f0444249ea84ffc65546467423f105880387b96880e87",
        ),
        "osx-arm64-py311": (
            "396460bac51db42c471664cbabf287120d3180e2f2c17cef8dcff0ccfd010b52",
        ),
        "osx-arm64-py312": (
            "d0b135110aefd17d94f4bcdf4fe594f888bad8ea27962872b88f6f81219335e1",
        ),
    },
}


def _previous_finite_difference_tangents(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ablate the exact ICRS-to-AltAz derivative to the earlier differences.

    Before the exact derivative, the Q/U transport angle and the Gaussian axes
    were Richardson-extrapolated central differences between points that
    ``directional_offset_by`` placed ``2**-12`` and ``2**-13`` rad away. The
    arithmetic below is that code's, operation for operation, so the ablated
    cubes reproduce the earlier pins bit for bit. No workload has a source
    inside the pole branch of ``offset_by``, so that branch is left out.
    """
    from astropy import units as u
    from astropy.coordinates import AltAz, SkyCoord

    import radiosim.core.visibility as point
    import radiosim.core.visibility_healpix as diffuse
    from radiosim.core.jones.directions import equatorial_from_horizontal

    def difference(coordinates: Any, frame: Any, position_angle: float) -> np.ndarray:
        derivatives = []
        for step in (2.0**-12, 2.0**-13):
            plus, minus = (
                coordinates.directional_offset_by(
                    position_angle * u.rad, signed_step * u.rad
                )
                .transform_to(frame)
                .cartesian.xyz.value.T
                for signed_step in (step, -step)
            )
            derivatives.append((plus - minus) / (2 * np.sin(step)))
        return (4 * derivatives[1] - derivatives[0]) / 3

    def angle(coordinates, obstime, location, *, mask=None):
        if mask is not None:
            coordinates = coordinates[mask]
        frame = AltAz(obstime=obstime, location=location, pressure=0 * u.hPa)
        horizontal = coordinates.transform_to(frame)
        centre = horizontal.cartesian.xyz.value.T
        north = difference(coordinates, frame, 0)
        north -= np.sum(north * centre, axis=-1, keepdims=True) * centre
        hour, dec = equatorial_from_horizontal(
            alt_rad=horizontal.alt.rad,
            az_rad=horizontal.az.rad,
            latitude_rad=location.lat.rad,
        )
        lat = location.lat.rad
        # Astropy AltAz Cartesian axes are North, East, Up.
        operational_north = np.stack(
            (
                np.cos(lat) * np.cos(dec) + np.sin(lat) * np.sin(dec) * np.cos(hour),
                np.sin(dec) * np.sin(hour),
                np.sin(lat) * np.cos(dec) - np.cos(lat) * np.sin(dec) * np.cos(hour),
            ),
            axis=-1,
        )
        operational_east = np.stack(
            (-np.sin(lat) * np.sin(hour), np.cos(hour), np.cos(lat) * np.sin(hour)),
            axis=-1,
        )
        return np.arctan2(
            np.sum(north * operational_east, axis=-1),
            np.sum(north * operational_north, axis=-1),
        )

    def icrs(ra_rad, dec_rad):
        return SkyCoord(ra=ra_rad * u.rad, dec=dec_rad * u.rad, frame="icrs")

    def axes(ra_rad, dec_rad, obstime, location):
        frame = AltAz(obstime=obstime, location=location, pressure=0 * u.hPa)
        coordinates = icrs(ra_rad, dec_rad)
        return tuple(
            difference(coordinates, frame, position_angle)[:, [1, 0, 2]]
            for position_angle in (np.pi / 2, 0.0)
        )

    monkeypatch.setattr(
        point,
        "icrs_tangent_basis_angle",
        lambda ra, dec, time, location: angle(icrs(ra, dec), time, location),
    )
    monkeypatch.setattr(diffuse, "tangent_basis_angle", angle)
    monkeypatch.setattr(point, "icrs_tangent_axes_enu", axes)


def _previous_circular_taper(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ablate the exact circular-taper transforms to the pre-fix far fields.

    Before the fix the Gaussian was ``p Airy(u) + (1 - p) exp(-alpha u^2)``
    (the aperture exponent reused as a far-field width), the pedestal tapers
    used ``p = 10^(-T/20)`` as a far-field mixture weight
    ``p Lambda_1 + (1 - p) Lambda_{n+1}``, and the cosine taper was the
    one-dimensional line-source pattern ``cos(pi u/2)/(1 - u^2)``.  The
    arithmetic below is that code's, operation for operation, so the ablated
    cubes reproduce the earlier pins bit for bit; and the handler fingerprint
    drops the exact-transform convention it did not carry then.
    """
    from radiosim.core.beam import analytic

    def previous(transform: Any, u_beam: np.ndarray, *, real_dtype: Any):
        u = np.asarray(u_beam, dtype=real_dtype)
        pi = analytic._pi(real_dtype)
        if transform.kind == "cosine":
            result = np.empty_like(u)
            zero = u == real_dtype.type(0.0)
            singular = np.abs(np.abs(u) - real_dtype.type(1.0)) < real_dtype.type(1e-12)
            regular = ~zero & ~singular
            result[zero] = real_dtype.type(1.0)
            result[singular] = pi / real_dtype.type(4.0)
            result[regular] = np.cos(pi * u[regular] / real_dtype.type(2.0)) / (
                real_dtype.type(1.0) - u[regular] ** 2
            )
            return result
        taper = real_dtype.type(transform.edge_taper_db)
        pedestal = real_dtype.type(10.0) ** (-taper / real_dtype.type(20.0))
        if transform.kind == "gaussian":
            alpha = taper * np.log(real_dtype.type(10.0)) / real_dtype.type(20.0)
            return pedestal * analytic._uniform_taper(u, real_dtype=real_dtype) + (
                real_dtype.type(1.0) - pedestal
            ) * np.exp(-alpha * u**2)
        argument = pi * u
        tapered = np.ones_like(argument)
        nonzero = argument != real_dtype.type(0.0)
        if transform.kind == "parabolic_squared":
            tapered[nonzero] = (
                real_dtype.type(48.0)
                * analytic._bessel_j_integer(
                    3, argument[nonzero], real_dtype=real_dtype
                )
                / argument[nonzero] ** 3
            )
        else:
            tapered[nonzero] = (
                real_dtype.type(8.0)
                * analytic._bessel_j_integer(
                    2, argument[nonzero], real_dtype=real_dtype
                )
                / argument[nonzero] ** 2
            )
        return (
            pedestal * analytic._uniform_taper(u, real_dtype=real_dtype)
            + (real_dtype.type(1.0) - pedestal) * tapered
        )

    monkeypatch.setattr(analytic, "_evaluate_taper", previous)
    monkeypatch.setattr(analytic, "_uses_taper_transform", lambda definition: False)


def _assert_shipped_config(name: str, result: Any, *, ablated: bool) -> None:
    fingerprints, cubes, label = (
        (
            _SHIPPED_CONFIG_PRE_TAPER_FINGERPRINTS,
            _SHIPPED_CONFIG_PRE_TAPER_CUBE_DIGESTS,
            f"Pre-exact-taper ablation configs/{name}",
        )
        if ablated
        else (
            _SHIPPED_CONFIG_FINGERPRINTS,
            _SHIPPED_CONFIG_CUBE_DIGESTS,
            f"configs/{name}",
        )
    )
    _assert_pinned_digests(
        (
            fingerprints[name],
            f"{label} scientific_sha256",
            result.scientific_sha256,
        ),
        (
            cubes[name],
            f"{label} raw cube sha256",
            _raw_cube_digest(result.visibilities),
            result.visibilities,
        ),
    )


def test_shipped_default_config_scientific_fingerprint(tmp_path) -> None:
    """Pins the scientific fingerprint of ``configs/config.yaml``.

    The digest must reproduce bit-for-bit *in the same environment*, from any
    checkout location.  A change here is a scientific change and must be
    justified, never re-pinned silently.
    """
    result = _run_shipped_config("config.yaml", tmp_path)
    assert result.visibilities.shape == (60, 15, 101, 4)
    assert str(result.visibilities.dtype) == "complex128"
    assert result.solver.sky_representation == "point_sources"
    # The shipped sky carries no Q, U or V, so the point solver runs its
    # Stokes-I kernel; the label said "polarized" until row M1.
    assert result.solver.execution_path == "scalar"
    assert result.solver.components == ("point",)
    _assert_shipped_config("config.yaml", result, ablated=False)


def test_shipped_default_config_pre_exact_taper_ablation(tmp_path, monkeypatch) -> None:
    """The earlier ``configs/config.yaml`` pins, under the explicit taper ablation."""
    _previous_circular_taper(monkeypatch)
    result = _run_shipped_config("config.yaml", tmp_path)
    assert result.visibilities.shape == (60, 15, 101, 4)
    _assert_shipped_config("config.yaml", result, ablated=True)


def test_shipped_circular_receptor_config_scientific_fingerprint(tmp_path) -> None:
    """Pins the scientific fingerprint of ``configs/receptor_circular_example.yaml``."""
    result = _run_shipped_config("receptor_circular_example.yaml", tmp_path)
    assert result.visibilities.shape == (6, 15, 3, 4)
    assert str(result.visibilities.dtype) == "complex128"
    assert result.solver.sky_representation == "point_sources"
    assert result.solver.components == ("point",)
    _assert_shipped_config("receptor_circular_example.yaml", result, ablated=False)


def test_shipped_circular_receptor_config_pre_exact_taper_ablation(
    tmp_path, monkeypatch
) -> None:
    """The earlier circular-receptor pins, under the explicit taper ablation."""
    _previous_circular_taper(monkeypatch)
    result = _run_shipped_config("receptor_circular_example.yaml", tmp_path)
    assert result.visibilities.shape == (6, 15, 3, 4)
    _assert_shipped_config("receptor_circular_example.yaml", result, ablated=True)


def test_shipped_realistic_foreground_config_cannot_run_at_this_gate(
    monkeypatch,
) -> None:
    """Records why the third shipped configuration cannot be fingerprinted.

    The realistic-foreground configuration needs a 12 MB network download of the
    Remazeilles/Haslam map, so it can never be a hermetic fingerprint.  The
    VizieR point-catalog wrappers do reach the VizieR fetch boundary: with the
    fetch mocked, ``load_gleam`` returns a real :class:`SkyModel`.  The
    repository has no ``network`` pytest marker, so the configuration stays
    outside the hermetic fingerprints and this test records why.
    """
    from radiosim.core.sky.loaders.vizier import core as vizier_core
    from radiosim.core.sky.loaders.vizier.point_catalogs import load_gleam

    catalog = Table(
        {
            "RAJ2000": [180.0],
            "DEJ2000": [-30.0],
            "Fpwide": [4000.0],
            "alpha": [-0.8],
        }
    )
    monkeypatch.setattr(
        vizier_core,
        "_fetch_vizier_catalog",
        lambda **kwargs: catalog,
    )

    sky = load_gleam(
        flux_limit=1000.0,
        max_rows=1,
        precision=PrecisionConfig.double(),
        vizier_host="vizier.example.invalid",
        **stated("gleam_egc"),
    )
    assert sky.n_point_sources == 1

    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "realistic_foreground_example.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert config["sky_model"]["sources"][0]["bright_catalogs"] == "gleam"
    assert config["visibility"]["sky_representation"] == "healpix_map"
    # Blocker (1): the diffuse layer this recipe composes is a network download.
    assert config["sky_model"]["sources"][0]["diffuse"] == "haslam"


_WORKLOAD_RUNNERS: dict[str, Any] = {
    "point_unpolarized_1time_2freq": lambda tmp: _run_point_workload(
        tmp, polarized=False, single_time=True
    ),
    "point_polarized_2times": lambda tmp: _run_point_workload(tmp, polarized=True),
    "point_gaussian_morphology": lambda tmp: _run_point_workload(
        tmp, polarized=True, gaussian=True
    ),
    "healpix_scalar": lambda tmp: _run_healpix_workload(tmp, polarized=False),
    "healpix_polarized": lambda tmp: _run_healpix_workload(tmp, polarized=True),
    "heterogeneous_receptor_bases": lambda tmp: _run_point_workload(
        tmp, polarized=True, heterogeneous=True
    ),
    # Native-feed beam squint on a rotated linear
    # receptor, so the composed E is generally full.
    "point_squint_rotated_linear_receptor": _run_squint_workload,
    # The full-efield BeamFITS subset, whose
    # E = C^dagger J_native is generally full at every direction.
    "point_full_efield_quadrupolar": _run_full_efield_workload,
}

_WORKLOAD_SHAPES: dict[str, tuple[int, ...]] = {
    "healpix_polarized": (2, 3, 2, 2, 2),
    "healpix_scalar": (2, 3, 2, 2, 2),
    "heterogeneous_receptor_bases": (2, 3, 2, 2, 2),
    "point_full_efield_quadrupolar": (2, 3, 2, 2, 2),
    "point_gaussian_morphology": (2, 3, 2, 2, 2),
    "point_polarized_2times": (2, 3, 2, 2, 2),
    "point_squint_rotated_linear_receptor": (2, 3, 2, 2, 2),
    "point_unpolarized_1time_2freq": (1, 3, 2, 2, 2),
}

# The ``linux-64`` and ``osx-64`` rows were harvested from CI runs and matched
# the same platforms before any solver restructure, showing that the platform
# spread is inherent -- see the "Reproducibility scope" note in this module's
# docstring.
#
# The four polarized workloads' cubes are related to their predecessors by
# ``V_new = P V_old P^H``, while the two unpolarized workloads and both shipped
# configurations are unchanged. The historical ``linux-64``/py311 observations
# of the heterogeneous workload cover AVX2 and AVX-512 dispatch classes.
# The ``linux-64``/py312 AVX-512 class was sampled on a runner whose
# machine fingerprint reports NumPy's AVX-512 effective dispatch and OpenBLAS
# runtime core ``Cooperlake``; its candidate digest ``1dd95c93...`` is
# byte-identical to ``P V_old P^H`` for the historical ``11d4c0a5...`` cube and
# does not match that transform of the AVX2-class ``73f340f1...`` cube.
# Additional translated Nehalem observations retain every historical pin.  The
# linux-64 AVX-512 and Nehalem classes are no longer pinned: the test session
# now runs linux-64 at the AVX2 level (see the comment below
# ``_IERS_UNMEASURED_ENVIRONMENTS``).  Each
# new polarized ablation digest was reproduced with the actual pre-transport
# solvers from 4e35b38 in the same locked runtime before it was admitted. See
# docs/migration_guide.md for the execution venues and observation scope.
# The ``osx-arm64-py312`` cells were re-measured (two fresh processes) when the
# rime solvers began running under the pinned offline IERS table, and the
# ``linux-64-py312`` / ``osx-64-py312`` cells were dropped: they depended on
# astropy 8.0.1's ambient ``IERS_Auto`` table (see the module docstring).  Those
# py312 cells were later measured: linux-64 on ``compute04`` and osx-64 on a
# hosted Intel runner (queue row 10).
# The HEALPix cells were re-measured (two fresh processes each, osx-arm64 py311
# and py312) when ``PrecisionConfig.double()`` began storing HEALPix maps in
# float64 (owner decision D08); the cube changed by at most 3e-8 of its peak.
# Their osx-64 cells were re-measured on 2026-12-21 (queue row 10; see the
# osx-64 measurement note near the top); the linux-64 cells were re-measured
# on 2026-12-11 (see the comment below ``_IERS_UNMEASURED_ENVIRONMENTS``).
# The same HEALPix osx-arm64 cells were re-measured again (two fresh processes
# each, py311 and py312) when every Rayleigh-Jeans factor became correctly
# rounded (exact rational arithmetic, one rounding): the cubes moved by at most
# 4.1e-16 relative, in 12 to 24 of 48 cells; their osx-64 cells were
# re-measured later, on 2026-12-21 (queue row 10).
# None of these cells moved when the Q/U transport angle became the physical
# rotation of the catalogue basis (the rotation part of the tangent map; owner
# decision R2, queue rows 103 and 113): the polarized workloads here run under
# the zero-angle transport ablation, so the angle is replaced, not computed.
# Row 62 (2026-12-11): the osx-arm64 cells that moved here were re-measured
# (two fresh processes each, py311 and py312) when the analytic beams began
# forming sin(theta) as cos(alt) instead of sin(fl(pi/2) - alt); over the 23
# captured cubes they moved by at most 2.1e-14, 5.2e-15 of their peak.  The
# linux-64 cells were re-measured on ``compute04`` at the merge (see the note
# on the linux-64 re-measurement near the top); the osx-64 cells were
# re-measured on 2026-12-21 (queue row 10; see the osx-64 measurement note
# near the top).
# When the shared test site took the registry height of HERA, 1051.69 m instead
# of 1073 m, every ``osx-arm64`` cell of the workload tables below was
# re-measured in two fresh processes per Python environment (46 cells; the
# cubes moved by 1.2e-10 to 2.0e-10 of their peak, and the parent revision
# reproduced every earlier value in the same session).  The ``linux-64``
# cells were re-measured on ``compute04`` at checkpoint 2 (2026-12-16), and
# the ``osx-64`` cells on 2026-12-21 (queue row 10; see the notes near the
# top).
_WORKLOAD_DIGESTS: dict[str, dict[str, tuple[str, ...]]] = {
    "healpix_polarized": {
        "linux-64-py311": (
            "bc6092ebcec7318a6bf56adcbc294d3a3b3fb8e579de05c93217bcf955099f86",
        ),
        "linux-64-py312": (
            "876d615ef32b0be4cced03717c0a947f1908a71179f055ffd5451c6fbbced1a6",
        ),
        "osx-64-py311": (
            "7e4ab19feed8d07ae46693b3bdc6b64a60c53160527e75c4fd6aa15364aaf7de",
        ),
        "osx-64-py312": (
            "cec701a1bc27059ff7daff9c3a222d4fab37649b318364b72917dd7b6ec46e47",
        ),
        "osx-arm64-py311": (
            "fca3a8aad7b57feef6601f1072ae0f07cb0ebe3f56f41a40b390edd436741398",
        ),
        "osx-arm64-py312": (
            "867c7b212970db7b8d5ef256c54da00a438b404a0bd3a953c8aed5163bc6584f",
        ),
    },
    "healpix_scalar": {
        "linux-64-py311": (
            "e0189e644fcc76dbd01e6135fa1d4c65b2012ce631ee44817cc9b8d3b15e48e3",
        ),
        "linux-64-py312": (
            "dfe4bec821e043db3820a2bce0cd4e850fbfcc6e57890e657b1c3615051d1add",
        ),
        "osx-64-py311": (
            "60269553f46cf50e4f9cf605e0c1cd95054693bd6e85cd92f787b50244f8b793",
        ),
        "osx-64-py312": (
            "60269553f46cf50e4f9cf605e0c1cd95054693bd6e85cd92f787b50244f8b793",
        ),
        "osx-arm64-py311": (
            "3a441df48a14f2606cc2942e6dbe3032c47a224fcf689a594ef71852cbb1a624",
        ),
        "osx-arm64-py312": (
            "d65bed7824509eb6b7ff8ff061eb9b62d5c004bc5c8495d8c05458a6b731d9fe",
        ),
    },
    "heterogeneous_receptor_bases": {
        "linux-64-py311": (
            "51d899b130da71d3cd592016fb0c71de3facc4e5be19ebfa436940485f39e409",
        ),
        "linux-64-py312": (
            "51d899b130da71d3cd592016fb0c71de3facc4e5be19ebfa436940485f39e409",
        ),
        "osx-64-py311": (
            "858bbc4eb1aeda6a6438c9a4e6ea9f8d373595979ac96c0ede0a29b4ffb98528",
        ),
        "osx-64-py312": (
            "858bbc4eb1aeda6a6438c9a4e6ea9f8d373595979ac96c0ede0a29b4ffb98528",
        ),
        "osx-arm64-py311": (
            "c8febd26c0d810625ac0915c288557493d2c031bf34a7bacab5ea40b0ee6d905",
        ),
        "osx-arm64-py312": (
            "c8febd26c0d810625ac0915c288557493d2c031bf34a7bacab5ea40b0ee6d905",
        ),
    },
    # Harvested only for the environment(s) in which it has been run; a later
    # environment class is added deliberately.
    #
    # The chain-basis conversion is the constant ``M = [[0, 1], [-1, 0]]``,
    # which matters for full-efield workloads and for those alone: a scalar
    # ``E = e I_2`` is basis-free and squint is a receptor-space sandwich, so no
    # other workload in this table depends on it.
    # The py311 cells differ from the osx-arm64-py311 cube at vectorized-dispatch
    # scale (max rel ~3.3e-12), and all three py312 cells differ at ~5.2e-8 on
    # the locked-stack axis (numpy 2.4.6 / astropy 8.0.1 / scipy 1.18.0 vs
    # py311's 2.3.2 / 7.1.0 / 1.17.0) -- the same axis that gives every older
    # workload distinct py312 digests.  The osx-arm64-py312 value was reproduced
    # byte-identically before recording.
    "point_full_efield_quadrupolar": {
        "linux-64-py311": (
            "3b3e32006950dcc66cbe054e5a96baea9225f0eaf69e2de31170e596879afd20",
        ),
        "linux-64-py312": (
            "3b3e32006950dcc66cbe054e5a96baea9225f0eaf69e2de31170e596879afd20",
        ),
        "osx-64-py311": (
            "da469ac5bcc117c11aedf0c2290b4677743fbaed8ea3598d6cc379ea749de220",
        ),
        "osx-64-py312": (
            "da469ac5bcc117c11aedf0c2290b4677743fbaed8ea3598d6cc379ea749de220",
        ),
        "osx-arm64-py311": (
            "b8c2eccd34bfd755c6e2ca6ea7bc0269f7117521ff642aa1d2c8200db95cf20d",
        ),
        "osx-arm64-py312": (
            "b8c2eccd34bfd755c6e2ca6ea7bc0269f7117521ff642aa1d2c8200db95cf20d",
        ),
    },
    "point_gaussian_morphology": {
        "linux-64-py311": (
            "8cfbefc303af03c8f3813ede64d71ed6ff6450aa0e6f4f9a34c9fbc3c7ff8f1c",
        ),
        "linux-64-py312": (
            "8cfbefc303af03c8f3813ede64d71ed6ff6450aa0e6f4f9a34c9fbc3c7ff8f1c",
        ),
        "osx-64-py311": (
            "32afa63d2e0515fd1778e60b116ba08976d8e8e6246c92a48473c07ae28d135b",
        ),
        "osx-64-py312": (
            "32afa63d2e0515fd1778e60b116ba08976d8e8e6246c92a48473c07ae28d135b",
        ),
        "osx-arm64-py311": (
            "84f15152b4e4a8f1fb97b1d9ede4990866579ef463f637f1d7a30d977735d78a",
        ),
        "osx-arm64-py312": (
            "84f15152b4e4a8f1fb97b1d9ede4990866579ef463f637f1d7a30d977735d78a",
        ),
    },
    "point_polarized_2times": {
        "linux-64-py311": (
            "75619190081f728e473e222375b40681c274ccfdf7c5e751123461f9429564e1",
        ),
        "linux-64-py312": (
            "75619190081f728e473e222375b40681c274ccfdf7c5e751123461f9429564e1",
        ),
        "osx-64-py311": (
            "50bfbce2262d2dbd08d708761e6dccb5f85e4704384070f361d3a45234344446",
        ),
        "osx-64-py312": (
            "50bfbce2262d2dbd08d708761e6dccb5f85e4704384070f361d3a45234344446",
        ),
        "osx-arm64-py311": (
            "ad51f6010635c4065213c741eb934fd3f888eb75b707da4c2d7ec0ef8a05d90a",
        ),
        "osx-arm64-py312": (
            "ad51f6010635c4065213c741eb934fd3f888eb75b707da4c2d7ec0ef8a05d90a",
        ),
    },
    # Harvested only for the environment(s) in which it has been run; a later
    # environment class is added deliberately, like every other row in this
    # table.  The py311 cells differ from the osx-arm64-py311 cube at dispatch
    # scale (max rel ~1.1e-12), and the py312 cells at ~1.4e-9 on the same
    # locked-stack axis documented for the quadrupolar row above; the
    # osx-arm64-py312 value was reproduced byte-identically before recording.
    "point_squint_rotated_linear_receptor": {
        "linux-64-py311": (
            "32348f900cfafc6193502300049a907fd508d706658440f454357f0182b51800",
        ),
        "linux-64-py312": (
            "32348f900cfafc6193502300049a907fd508d706658440f454357f0182b51800",
        ),
        "osx-64-py311": (
            "0a8160672d59d2bb002cf66b3f306c6943ecc695d1c78e65b9839e1fb0069a37",
        ),
        "osx-64-py312": (
            "0a8160672d59d2bb002cf66b3f306c6943ecc695d1c78e65b9839e1fb0069a37",
        ),
        "osx-arm64-py311": (
            "3ccee16a040b15b15f3d6ad692dff630f832a45e30e15d2023f75eb9a96e02aa",
        ),
        "osx-arm64-py312": (
            "3ccee16a040b15b15f3d6ad692dff630f832a45e30e15d2023f75eb9a96e02aa",
        ),
    },
    "point_unpolarized_1time_2freq": {
        "linux-64-py311": (
            "b5f5ef7173276985ecf3cb4e9a0abadbce99be0f2b23f9e7c7aa6b8966d185d9",
        ),
        "linux-64-py312": (
            "b5f5ef7173276985ecf3cb4e9a0abadbce99be0f2b23f9e7c7aa6b8966d185d9",
        ),
        "osx-64-py311": (
            "9416d54eaf073c8cef7186779270d9dfd94ee7b96eddcdc05879e160065683df",
        ),
        "osx-64-py312": (
            "9416d54eaf073c8cef7186779270d9dfd94ee7b96eddcdc05879e160065683df",
        ),
        "osx-arm64-py311": (
            "183587f1a2cc2ad847aa28aadb8a7f5b0f69d15422a30e66a86638b9f33847fc",
        ),
        "osx-arm64-py312": (
            "183587f1a2cc2ad847aa28aadb8a7f5b0f69d15422a30e66a86638b9f33847fc",
        ),
    },
}


# Historical transported-polarization model with horizontal Gaussian UV.
# The ``osx-arm64-py312`` cells were re-measured (two fresh processes) when the
# rime solvers began running under the pinned offline IERS table, and the
# ``linux-64-py312`` / ``osx-64-py312`` cells were dropped: they depended on
# astropy 8.0.1's ambient ``IERS_Auto`` table (see the module docstring).  Those
# py312 cells were later measured: linux-64 on ``compute04`` and osx-64 on a
# hosted Intel runner (queue row 10).
# Row 62 (2026-12-11): the osx-arm64 cells that moved here were re-measured
# (two fresh processes each, py311 and py312) when the analytic beams began
# forming sin(theta) as cos(alt) instead of sin(fl(pi/2) - alt); over the 23
# captured cubes they moved by at most 2.1e-14, 5.2e-15 of their peak.  The
# linux-64 cells were re-measured on ``compute04`` at the merge (see the note
# on the linux-64 re-measurement near the top); the osx-64 cells were
# re-measured on 2026-12-21 (queue row 10; see the osx-64 measurement note
# near the top).
_GAUSSIAN_PRE_PROJECTION_DIGESTS: dict[str, tuple[str, ...]] = {
    "linux-64-py311": (
        "7dd8139acf5be28632fd0fd324f8567022a4bb17e19996b0a512c23b718ae9dd",
    ),
    "linux-64-py312": (
        "7dd8139acf5be28632fd0fd324f8567022a4bb17e19996b0a512c23b718ae9dd",
    ),
    "osx-64-py311": (
        "ee880b8c4df88fbed284cab1b06e70b28db6a7aa5b3f47f776e2631be61dd25f",
    ),
    "osx-64-py312": (
        "ee880b8c4df88fbed284cab1b06e70b28db6a7aa5b3f47f776e2631be61dd25f",
    ),
    "osx-arm64-py311": (
        "7bdc452d587d387a176e46fd86024b1dd303d4cb3e33c6ca3128f5703d4a059e",
    ),
    "osx-arm64-py312": (
        "7bdc452d587d387a176e46fd86024b1dd303d4cb3e33c6ca3128f5703d4a059e",
    ),
}


# Non-Gaussian observations: ARM at 873f709, translated x86 at a609780, and
# native Linux at 63133f3. The Gaussian row below uses source-centred geometry;
# each cell was reproduced in two fresh processes on native ARM macOS, Rosetta
# x86 macOS, or native Ryzen Linux. Its old model is pinned separately above.
# Corrected-production native Intel macOS cells were measured on 2026-12-21
# (queue row 10; see the osx-64 measurement note near the top).
# Every one of these workloads uses a tapered circular beam, so since the exact
# circular-taper transform these cells pin corrected transport *under* the
# explicit pre-exact-taper ablation; ``_EXACT_TAPER_PRODUCTION_DIGESTS`` below
# pins the production cubes.
# They also predate the exact tangent derivative and hold under
# ``_previous_finite_difference_tangents``.
# The ``osx-arm64-py312`` cells were re-measured (two fresh processes) when the
# rime solvers began running under the pinned offline IERS table, and the
# ``linux-64-py312`` / ``osx-64-py312`` cells were dropped: they depended on
# astropy 8.0.1's ambient ``IERS_Auto`` table (see the module docstring).  Those
# py312 cells were later measured: linux-64 on ``compute04`` and osx-64 on a
# hosted Intel runner (queue row 10).
# The HEALPix cells were re-measured (two fresh processes each, osx-arm64 py311
# and py312) when ``PrecisionConfig.double()`` began storing HEALPix maps in
# float64 (owner decision D08); the cube changed by at most 3e-8 of its peak.
# Their osx-64 cells were re-measured on 2026-12-21 (queue row 10; see the
# osx-64 measurement note near the top); the linux-64 cells were re-measured
# on 2026-12-11 (see the comment below ``_IERS_UNMEASURED_ENVIRONMENTS``).
# The same HEALPix osx-arm64 cells were re-measured again (two fresh processes
# each, py311 and py312) when every Rayleigh-Jeans factor became correctly
# rounded (exact rational arithmetic, one rounding): the cubes moved by at most
# 4.1e-16 relative, in 12 to 24 of 48 cells; their osx-64 cells were
# re-measured later, on 2026-12-21 (queue row 10).
# None of these cells moved when the Q/U transport angle became the physical
# rotation of the catalogue basis (the rotation part of the tangent map; owner
# decision R2, queue rows 103 and 113): their test replaces the exact tangent
# derivative with the earlier finite differences, whose angle is the image of
# North alone, so the angle these cells pin is unchanged.
# Row 62 (2026-12-11): the osx-arm64 cells that moved here were re-measured
# (two fresh processes each, py311 and py312) when the analytic beams began
# forming sin(theta) as cos(alt) instead of sin(fl(pi/2) - alt); over the 23
# captured cubes they moved by at most 2.1e-14, 5.2e-15 of their peak.  The
# linux-64 cells were re-measured on ``compute04`` at the merge (see the note
# on the linux-64 re-measurement near the top); the osx-64 cells were
# re-measured on 2026-12-21 (queue row 10; see the osx-64 measurement note
# near the top).
_POLARIZED_TRANSPORT_DIGESTS: dict[str, dict[str, tuple[str, ...]]] = {
    "healpix_polarized": {
        "linux-64-py311": (
            "9b3ba3e7a42d364b042f12d0b13994000ca5ac21a96e8f75f1184ff4db2136e5",
        ),
        "linux-64-py312": (
            "2326189c16b0b79dedcbcd0badf68ac56d247b5ad36c1275d5e21c75914fc97a",
        ),
        "osx-64-py311": (
            "5717ab1e88b2ff2b9f30433fe4c33c5cc0fd95eb2bdae3bdc94c557ff9e13b31",
        ),
        "osx-64-py312": (
            "9c9fe854a19e372ee5a495477f56cafb842fc4373d2a58d699f5fc8e395ba000",
        ),
        "osx-arm64-py311": (
            "9c77c880eeed70a52f65bac297703a6b4ab74091cd1b19d61e104595fdef65b4",
        ),
        "osx-arm64-py312": (
            "cac61c399b05f9e831855833f38d38945407b2351b15904acead88ff2fd2aaa6",
        ),
    },
    "heterogeneous_receptor_bases": {
        "linux-64-py311": (
            "80360018e75a525f96e2aea18742536193481b9dc4f89bdd50dc97be0648bdfc",
        ),
        "linux-64-py312": (
            "80360018e75a525f96e2aea18742536193481b9dc4f89bdd50dc97be0648bdfc",
        ),
        "osx-64-py311": (
            "9fa2d42d30ab9106c5cf6453f9f0e24c4eba473af81793516f078fe1421cfbf4",
        ),
        "osx-64-py312": (
            "9fa2d42d30ab9106c5cf6453f9f0e24c4eba473af81793516f078fe1421cfbf4",
        ),
        "osx-arm64-py311": (
            "24b30bf85f720b352511befb64dcc74b84c12ef76153ceb5b95e5b76dfa12170",
        ),
        "osx-arm64-py312": (
            "24b30bf85f720b352511befb64dcc74b84c12ef76153ceb5b95e5b76dfa12170",
        ),
    },
    "point_gaussian_morphology": {
        "linux-64-py311": (
            "c79ff040cfce717e8fc7be0034043baa0d48c51b156729fcda50c34fd321cb62",
        ),
        "linux-64-py312": (
            "c79ff040cfce717e8fc7be0034043baa0d48c51b156729fcda50c34fd321cb62",
        ),
        "osx-64-py311": (
            "08e380c739921b7dc070f6b0007e1cb0680340e281c5cff3e27daf3c724c9def",
        ),
        "osx-64-py312": (
            "08e380c739921b7dc070f6b0007e1cb0680340e281c5cff3e27daf3c724c9def",
        ),
        "osx-arm64-py311": (
            "072d502116ce46a7f6b14aaf7d5394e2ea304c4a4b31947b2061885f6c8a146c",
        ),
        "osx-arm64-py312": (
            "072d502116ce46a7f6b14aaf7d5394e2ea304c4a4b31947b2061885f6c8a146c",
        ),
    },
    "point_polarized_2times": {
        "linux-64-py311": (
            "0eaae2aee876befbd1f39f737a7924b6b2304483c830feafa025a8530ca523ab",
        ),
        "linux-64-py312": (
            "0eaae2aee876befbd1f39f737a7924b6b2304483c830feafa025a8530ca523ab",
        ),
        "osx-64-py311": (
            "9ae4834a7432de5a24556bf96b923f6cf24a8fb50164cbed07b509c450105137",
        ),
        "osx-64-py312": (
            "9ae4834a7432de5a24556bf96b923f6cf24a8fb50164cbed07b509c450105137",
        ),
        "osx-arm64-py311": (
            "6a1e378c70b2a0ed35e323c6327ac744eb89c09dc28243e6e95681ac3061c86a",
        ),
        "osx-arm64-py312": (
            "6a1e378c70b2a0ed35e323c6327ac744eb89c09dc28243e6e95681ac3061c86a",
        ),
    },
    "point_squint_rotated_linear_receptor": {
        "linux-64-py311": (
            "71c0ce69c72cd53c417bae688e63ece55393065691ef9cb2f02a92ced5f9a87b",
        ),
        "linux-64-py312": (
            "71c0ce69c72cd53c417bae688e63ece55393065691ef9cb2f02a92ced5f9a87b",
        ),
        "osx-64-py311": (
            "595623259044d1b300829a29724c25ef7f03bd18d207eb68494cfdf09d0d91fe",
        ),
        "osx-64-py312": (
            "595623259044d1b300829a29724c25ef7f03bd18d207eb68494cfdf09d0d91fe",
        ),
        "osx-arm64-py311": (
            "33da0da5970b4c26e3516c878ae1a1e7ab38e02cb5a46e576992cc8e3a4d24d8",
        ),
        "osx-arm64-py312": (
            "33da0da5970b4c26e3516c878ae1a1e7ab38e02cb5a46e576992cc8e3a4d24d8",
        ),
    },
}


# The full-efield workload's six transported production cells above were
# measured before the full-efield ``E`` carried the per-direction rotation from
# the celestial ``(North, East)`` basis into the beam-frame tangent pair.  They
# are retained, unchanged, as an explicit zero-rotation ablation of that
# composition -- catalogue transport on, ``psi(s) = 0`` -- so every platform
# cell keeps protecting the rest of the full-efield kernel.  They are not pins
# of the corrected forward model.
# The ``osx-arm64-py312`` cells were re-measured (two fresh processes) when the
# rime solvers began running under the pinned offline IERS table, and the
# ``linux-64-py312`` / ``osx-64-py312`` cells were dropped: they depended on
# astropy 8.0.1's ambient ``IERS_Auto`` table (see the module docstring).  Those
# py312 cells were later measured: linux-64 on ``compute04`` and osx-64 on a
# hosted Intel runner (queue row 10).
_EFIELD_ZERO_SKY_FRAME_DIGESTS: dict[str, tuple[str, ...]] = {
    "linux-64-py311": (
        "188855c2060e87a65eca1c5deba3831d159513db94eb605a0833a8417403f273",
    ),
    "linux-64-py312": (
        "188855c2060e87a65eca1c5deba3831d159513db94eb605a0833a8417403f273",
    ),
    "osx-64-py311": (
        "ba373ca51ff871aeb853f0a505dbb1217f547074c324a93e257d0a3da8a72964",
    ),
    "osx-64-py312": (
        "ba373ca51ff871aeb853f0a505dbb1217f547074c324a93e257d0a3da8a72964",
    ),
    "osx-arm64-py311": (
        "dbd11f7b50de4a8673f783f0af7876f8fd39dea9e57aa04b81fb36b3faa3ba66",
    ),
    "osx-arm64-py312": (
        "dbd11f7b50de4a8673f783f0af7876f8fd39dea9e57aa04b81fb36b3faa3ba66",
    ),
}


# Corrected full-efield production model: ``E = C^dagger J_native R(psi(s))``,
# measured from unpatched solvers on osx-arm64 in both locked Python
# environments, each cell reproduced in two fresh processes.  Other platform
# cells must be measured independently and fail closed until then; do not copy
# them from any other table.  The linux-64 cells were measured on 2026-12-11
# (see the comment below ``_IERS_UNMEASURED_ENVIRONMENTS``), and the osx-64
# cells on 2026-12-21 (queue row 10; see the osx-64 measurement note near the
# top).
# The ``osx-arm64-py312`` cells were re-measured (two fresh processes) when the
# rime solvers began running under the pinned offline IERS table.
# Every cell was re-measured (two fresh processes each) when the tangent
# derivative became exact, and again on 2026-12-03 when the Q/U transport angle
# became the rotation part of the tangent map (the cube moved by 2.7e-10 of its
# peak).
# Row 56 (2026-12-12): the osx-arm64 cells were re-measured (two fresh processes
# each) when the pole of the sky's North/East pair became the Celestial
# Intermediate Pole instead of geodetic latitude.  The beam's rotation is about the
# same pole, so it cancels: the cube moved by 3.2e-16 of its peak.  The linux-64
# cells were re-measured on ``compute04`` at checkpoint 2 (2026-12-16; see the
# checkpoint 2 note near the top).
# Row 63 (2026-12-13): the osx-arm64 cells were re-measured (two fresh processes
# each, py311 and py312) when full-efield files began to be interpolated in the
# non-turning basis ``J R(az)^T``.  The fixture's grid has 45 by 22.5 degree
# cells, so interpolating the turning components cost much: against the same
# workload on a 0.5 by 0.25 degree grid the earlier cube was off by 12.5% of the
# peak and this one is off by 0.32%.  The linux-64 cells were re-measured on
# ``compute04`` at checkpoint 2 (see the comment on those cells below).
_EFIELD_SKY_FRAME_PRODUCTION_DIGESTS: dict[str, tuple[str, ...]] = {
    # Measured on compute04 at checkpoint 2 (both Pythons give one value).
    "linux-64-py311": (
        "ab08b916a3c4f37776fb974063f10aaa9393641f42ea8e7ec291fb230f7316b5",
    ),
    "linux-64-py312": (
        "ab08b916a3c4f37776fb974063f10aaa9393641f42ea8e7ec291fb230f7316b5",
    ),
    "osx-64-py311": (
        "6c5cb39472742e3b1dfd3ac567a954d7046f7a4bf4fd433395cdaa378298242c",
    ),
    "osx-64-py312": (
        "6c5cb39472742e3b1dfd3ac567a954d7046f7a4bf4fd433395cdaa378298242c",
    ),
    "osx-arm64-py311": (
        "fc5bd600a0a4eb68b866d987d8e4cbb03494f7c6b654d07b4b55fc86ae05c795",
    ),
    "osx-arm64-py312": (
        "fc5bd600a0a4eb68b866d987d8e4cbb03494f7c6b654d07b4b55fc86ae05c795",
    ),
}


def _zero_efield_sky_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ablate the full-efield sky-to-beam rotation to ``psi(s) = 0``."""
    from radiosim.core.beam import runtime as beam_runtime

    monkeypatch.setattr(
        beam_runtime,
        "_celestial_to_beam_tangent_angle",
        lambda altitude_rad, azimuth_rad, pole: np.zeros(
            np.shape(altitude_rad), dtype=np.float64
        ),
    )


def _previous_turning_interpolation_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ablate the full-efield interpolation to the file's turning components.

    Before the fix the spline ran through the stored (azimuth, zenith-angle)
    components, which turn once per turn of azimuth, and nothing was turned
    back.  The workload has no source at the exact zenith, the one direction
    that was already de-spun.
    """
    from radiosim.core.beam import fits, runtime

    monkeypatch.setattr(fits, "_despun_components", lambda data, azimuth: data)
    monkeypatch.setattr(
        runtime, "_respun_native_jones", lambda matrices, azimuth: matrices
    )


def test_full_efield_zero_sky_frame_ablation_fingerprint(tmp_path, monkeypatch) -> None:
    """The pre-rotation full-efield cube, reproduced under an explicit ablation.

    The cells also predate the exact tangent derivative and the non-turning
    interpolation basis, which are ablated too.  The comparison cube keeps the
    sky rotation and the exact tangent derivative and ablates only the
    interpolation basis, so the difference does not state the basis, and it must
    be far larger than that derivative moves the cube.
    """
    production_root = tmp_path / "production"
    production_root.mkdir()
    _previous_turning_interpolation_basis(monkeypatch)
    production = np.asarray(_run_full_efield_workload(production_root))
    _zero_efield_sky_frame(monkeypatch)
    _previous_finite_difference_tangents(monkeypatch)
    cube = np.asarray(_run_full_efield_workload(tmp_path))
    assert cube.shape == _WORKLOAD_SHAPES["point_full_efield_quadrupolar"]
    assert np.max(np.abs(production - cube)) > 1e-10
    _assert_pinned_digests(
        (
            _EFIELD_ZERO_SKY_FRAME_DIGESTS,
            "Zero sky-frame full-efield ablation 'point_full_efield_quadrupolar'",
            _cube_digest(cube),
            cube,
        ),
    )


def test_full_efield_sky_frame_production_fingerprint(tmp_path) -> None:
    """Pin the corrected full-efield cube with no solver monkeypatches."""
    cube = np.asarray(_run_full_efield_workload(tmp_path))
    assert cube.shape == _WORKLOAD_SHAPES["point_full_efield_quadrupolar"]
    assert str(cube.dtype) == "complex128"
    assert np.all(np.isfinite(cube))
    assert float(np.max(np.abs(cube))) > 0.0
    _assert_pinned_digests(
        (
            _EFIELD_SKY_FRAME_PRODUCTION_DIGESTS,
            "Corrected full-efield production workload 'point_full_efield_quadrupolar'",
            _cube_digest(cube),
            cube,
        ),
    )


def _unprojected_gaussian_uv(uvw, east, north, *, xp):
    """Historical morphology model: horizontal ENU components, not source UV."""
    return uvw[:, 0:1], uvw[:, 1:2]


def test_historical_gaussian_projection_ablation(tmp_path, monkeypatch):
    import radiosim.core.visibility as point

    monkeypatch.setattr(point, "source_tangent_uv", _unprojected_gaussian_uv)
    _previous_finite_difference_tangents(monkeypatch)
    _previous_circular_taper(monkeypatch)
    cube = _WORKLOAD_RUNNERS["point_gaussian_morphology"](tmp_path)
    _assert_pinned_digests(
        (
            _GAUSSIAN_PRE_PROJECTION_DIGESTS,
            "Historical Gaussian horizontal-projection ablation",
            _cube_digest(cube),
            cube,
        )
    )


@pytest.mark.parametrize("workload", sorted(_POLARIZED_TRANSPORT_DIGESTS))
def test_corrected_polarized_pins_cover_the_locked_environment_matrix(
    workload: str,
) -> None:
    """Every measured platform/Python cell has its own transport observation.

    A cell not yet re-measured under the pinned IERS table would be named in
    ``_IERS_UNMEASURED_ENVIRONMENTS``; since queue row 10 none is.
    """
    table = _POLARIZED_TRANSPORT_DIGESTS[workload]
    assert set(table) == set(_MEASURED_ENVIRONMENTS) - _IERS_UNMEASURED_ENVIRONMENTS
    for environment, digests in table.items():
        assert digests
        assert set(digests).isdisjoint(_WORKLOAD_DIGESTS[workload][environment])


@pytest.mark.parametrize("workload", sorted(_POLARIZED_TRANSPORT_DIGESTS))
def test_corrected_polarized_transport_pre_exact_taper_fingerprints(
    tmp_path, workload: str, monkeypatch
) -> None:
    """Pin transported visibility cubes under the two ablations they predate.

    The circular taper is ablated to its pre-fix far field and the tangent
    derivative to its earlier finite differences; transport, morphology and
    sky-frame rotation stay on.
    """
    _previous_circular_taper(monkeypatch)
    _previous_finite_difference_tangents(monkeypatch)
    cube = np.asarray(_WORKLOAD_RUNNERS[workload](tmp_path))
    assert cube.shape == _WORKLOAD_SHAPES[workload]
    assert str(cube.dtype) == "complex128"
    assert np.all(np.isfinite(cube))
    assert float(np.max(np.abs(cube))) > 0.0
    _assert_pinned_digests(
        (
            _POLARIZED_TRANSPORT_DIGESTS[workload],
            f"Corrected polarized transport, pre-exact-taper workload {workload!r}",
            _cube_digest(cube),
            cube,
        ),
    )


# Exact circular-taper production cubes: every workload whose beam is a tapered
# circular aperture (all but the full-efield BeamFITS one), with no
# monkeypatches.  Measured on osx-arm64 in both locked Python environments,
# each cell reproduced in two fresh processes.  Other platform cells must be
# measured independently and fail closed until then; do not copy them from any
# other table.  The linux-64 cells were measured on 2026-12-11 (see the comment
# below ``_IERS_UNMEASURED_ENVIRONMENTS``), and the osx-64 cells on 2026-12-21
# (queue row 10; see the osx-64 measurement note near the top).
# The ``osx-arm64-py312`` cells were re-measured (two fresh processes) when the
# rime solvers began running under the pinned offline IERS table.
# The cells of the polarized and the Gaussian workloads were re-measured (two
# fresh processes each) when the tangent derivative became exact.
# The HEALPix cells were re-measured (two fresh processes each, osx-arm64 py311
# and py312) when ``PrecisionConfig.double()`` began storing HEALPix maps in
# float64 (owner decision D08); the cube changed by at most 3e-8 of its peak.
# Their osx-64 cells were re-measured on 2026-12-21 (queue row 10; see the
# osx-64 measurement note near the top); the linux-64 cells were re-measured
# on 2026-12-11 (see the comment below ``_IERS_UNMEASURED_ENVIRONMENTS``).
# The same HEALPix osx-arm64 cells were re-measured again (two fresh processes
# each, py311 and py312) when every Rayleigh-Jeans factor became correctly
# rounded (exact rational arithmetic, one rounding): the cubes moved by at most
# 4.1e-16 relative, in 12 to 24 of 48 cells; their osx-64 cells were
# re-measured later, on 2026-12-21 (queue row 10).
# Every polarized cell (and the Gaussian one, whose source is polarized) was
# re-measured on 2026-12-03 (two fresh processes, osx-arm64 py311 and py312)
# when the Q/U transport angle became the physical rotation of the catalogue
# basis (the rotation part of the tangent map) instead of the image of North
# alone (owner decision R2, queue rows 103 and 113): the cubes moved by 2.7e-10
# to 4.9e-10 of their peak.  The linux-64 cells were measured on 2026-12-11;
# the osx-64 cells were measured on 2026-12-21 (queue row 10).
# Row 62 (2026-12-11): the osx-arm64 cells that moved here were re-measured
# (two fresh processes each, py311 and py312) when the analytic beams began
# forming sin(theta) as cos(alt) instead of sin(fl(pi/2) - alt); over the 23
# captured cubes they moved by at most 2.1e-14, 5.2e-15 of their peak.  The
# linux-64 cells were re-measured on ``compute04`` at the merge (see the note
# on the linux-64 re-measurement near the top); the osx-64 cells were
# re-measured on 2026-12-21 (queue row 10; see the osx-64 measurement note
# near the top).
# Row 56 (2026-12-12): the osx-arm64 cells of the polarized and the Gaussian
# workloads were re-measured (two fresh processes each, py311 and py312) when
# the pole of the sky's North/East pair became the Celestial Intermediate Pole
# instead of geodetic latitude (polar motion, 1.6e-6 rad at this epoch): under
# ``receptors.frame: celestial`` the cubes moved by 2.2e-7 to 2.5e-7 of their
# peak.  The unpolarized cells did not move.  The linux-64 cells were
# re-measured on ``compute04`` at checkpoint 2 (2026-12-16; see the checkpoint
# 2 note near the top).
_EXACT_TAPER_PRODUCTION_DIGESTS: dict[str, dict[str, tuple[str, ...]]] = {
    "healpix_polarized": {
        "linux-64-py311": (
            "8633497e3ed91882d490f364de012261e442ae2d44657224fd99d80458ef031a",
        ),
        "linux-64-py312": (
            "d7c52f44ed64989c3a36d781b7c2fa6bfe6ba6edf6074320b9478b32e6bc2511",
        ),
        "osx-64-py311": (
            "6577689275b912f06c5f3dd8d50b8b7b4dad8e0cb11f17f9bf66edb949e67112",
        ),
        "osx-64-py312": (
            "c9171c8239704363f47513ee43ff6515cfb9527716c8659229494a10a888e581",
        ),
        "osx-arm64-py311": (
            "a76c8df8384c259142bad6d8d4f49ac3c65283baece1b84c5b7e69acbc9fcf0c",
        ),
        "osx-arm64-py312": (
            "a6becadb8698ed955ea97a26bb4751926a29f5108d7317e600c5bef9d8dd293a",
        ),
    },
    "healpix_scalar": {
        "linux-64-py311": (
            "f53d48667432af29dcefaecfe209eba6ffc06919e1def6d8f91a1176b70ad66a",
        ),
        "linux-64-py312": (
            "8ba00f1b0eeb39991abfa03d7100ca73573a774bc79d03cc9b19b52e0a0871f3",
        ),
        "osx-64-py311": (
            "0e94b4f73ad4e560e580948bf6d533fb2dd61992dd1fc18c7955e13f56d45a2a",
        ),
        "osx-64-py312": (
            "45fdf40e23a09e616c2668da8faeb265464140fec9b7e5675dc909cb661d2b42",
        ),
        "osx-arm64-py311": (
            "6337fefaaf0ec29a89f9b2243f9684c394161fddcb6c9a386c52717a4e6b5bea",
        ),
        "osx-arm64-py312": (
            "fd0210499c8c149f668a02789336e8d0313da56a7d9067fc685d21598abf25ce",
        ),
    },
    "heterogeneous_receptor_bases": {
        "linux-64-py311": (
            "f84cd8c679e9cdae85cb263461d9659c724b5a86c4e39d4f155b20239b495b63",
        ),
        "linux-64-py312": (
            "f84cd8c679e9cdae85cb263461d9659c724b5a86c4e39d4f155b20239b495b63",
        ),
        "osx-64-py311": (
            "87be5dc918f8af700a4e65c9d38a2111e4a8c8921915630140b96ed616a294e9",
        ),
        "osx-64-py312": (
            "87be5dc918f8af700a4e65c9d38a2111e4a8c8921915630140b96ed616a294e9",
        ),
        "osx-arm64-py311": (
            "b317248cada1e9f1baf4abd9d12f12b1c2c46792575f09a09a104cdc4dc03011",
        ),
        "osx-arm64-py312": (
            "b317248cada1e9f1baf4abd9d12f12b1c2c46792575f09a09a104cdc4dc03011",
        ),
    },
    "point_gaussian_morphology": {
        "linux-64-py311": (
            "62e033b50abd3878b450d7baa41c907c9ed543aa145786cf3375e1eb4b59e40c",
        ),
        "linux-64-py312": (
            "62e033b50abd3878b450d7baa41c907c9ed543aa145786cf3375e1eb4b59e40c",
        ),
        "osx-64-py311": (
            "808babe9e8ed50f7595c816cd39c4aa47be696b2f5e0c7df06f75b9ee2ff48fb",
        ),
        "osx-64-py312": (
            "808babe9e8ed50f7595c816cd39c4aa47be696b2f5e0c7df06f75b9ee2ff48fb",
        ),
        "osx-arm64-py311": (
            "1db90a92c051f4c0ff150cc36a6d094c289492069418d051518fff34d952398b",
        ),
        "osx-arm64-py312": (
            "1db90a92c051f4c0ff150cc36a6d094c289492069418d051518fff34d952398b",
        ),
    },
    "point_polarized_2times": {
        "linux-64-py311": (
            "e88b2e3ec943da2c6ca289db2f68e3f957dd049bd5b7430c361b1b3cd8a811f3",
        ),
        "linux-64-py312": (
            "e88b2e3ec943da2c6ca289db2f68e3f957dd049bd5b7430c361b1b3cd8a811f3",
        ),
        "osx-64-py311": (
            "7e89e9b929fd79139e00f5b7cf337244aa0d2f6384aa588fe295688e692158e4",
        ),
        "osx-64-py312": (
            "7e89e9b929fd79139e00f5b7cf337244aa0d2f6384aa588fe295688e692158e4",
        ),
        "osx-arm64-py311": (
            "5f7100f7c63c3ed9839e98d49d16a1e970d37e1e7c6d3fa3ddfecc5b72125337",
        ),
        "osx-arm64-py312": (
            "5f7100f7c63c3ed9839e98d49d16a1e970d37e1e7c6d3fa3ddfecc5b72125337",
        ),
    },
    "point_squint_rotated_linear_receptor": {
        "linux-64-py311": (
            "a80e640e161ea27230907d62d06f2d0d9ad0cfa92884d812f02b1e3825b42821",
        ),
        "linux-64-py312": (
            "a80e640e161ea27230907d62d06f2d0d9ad0cfa92884d812f02b1e3825b42821",
        ),
        "osx-64-py311": (
            "acda7a6efdfe4afd08b14650680c2e4e6b800d1f0922f0098c62d2368f6bada4",
        ),
        "osx-64-py312": (
            "acda7a6efdfe4afd08b14650680c2e4e6b800d1f0922f0098c62d2368f6bada4",
        ),
        "osx-arm64-py311": (
            "09544998cb9415c29c26cb61c9c8fe9a42693b204fbc9012e1141f10a895bdc1",
        ),
        "osx-arm64-py312": (
            "09544998cb9415c29c26cb61c9c8fe9a42693b204fbc9012e1141f10a895bdc1",
        ),
    },
    "point_unpolarized_1time_2freq": {
        "linux-64-py311": (
            "23064dd07fba964a88756715c09cea6af7e498c330d9622a8597cd4b8497c36b",
        ),
        "linux-64-py312": (
            "23064dd07fba964a88756715c09cea6af7e498c330d9622a8597cd4b8497c36b",
        ),
        "osx-64-py311": (
            "d995bb50021b0e1b80d7d63219c4b41664cdce30a94c671df379496fda862237",
        ),
        "osx-64-py312": (
            "d995bb50021b0e1b80d7d63219c4b41664cdce30a94c671df379496fda862237",
        ),
        "osx-arm64-py311": (
            "b0d2fdf20b197c849ee0bec5d8682ef03445e768b99f48dba5638569d9bcdfec",
        ),
        "osx-arm64-py312": (
            "b0d2fdf20b197c849ee0bec5d8682ef03445e768b99f48dba5638569d9bcdfec",
        ),
    },
}


@pytest.mark.parametrize("workload", sorted(_EXACT_TAPER_PRODUCTION_DIGESTS))
def test_exact_taper_production_workload_fingerprints(
    tmp_path, workload: str, monkeypatch
) -> None:
    """Pin the production cubes of the tapered-beam workloads, unpatched.

    The ablated cube must differ, which makes the ablation a statement about
    the taper transform alone.
    """
    (tmp_path / "production").mkdir()
    (tmp_path / "ablated").mkdir()
    cube = np.asarray(_WORKLOAD_RUNNERS[workload](tmp_path / "production"))
    assert cube.shape == _WORKLOAD_SHAPES[workload]
    assert str(cube.dtype) == "complex128"
    assert np.all(np.isfinite(cube))
    assert float(np.max(np.abs(cube))) > 0.0
    _previous_circular_taper(monkeypatch)
    ablated = np.asarray(_WORKLOAD_RUNNERS[workload](tmp_path / "ablated"))
    assert np.max(np.abs(cube - ablated)) > 1e-10
    _assert_pinned_digests(
        (
            _EXACT_TAPER_PRODUCTION_DIGESTS[workload],
            f"Exact-taper production workload {workload!r}",
            _cube_digest(cube),
            cube,
        ),
    )


@pytest.mark.parametrize("workload", sorted(_WORKLOAD_RUNNERS))
def test_section_13_4_workload_fingerprints(
    tmp_path, workload: str, monkeypatch
) -> None:
    """Records raw-cube digests for the hermetic low-level solver workloads.

    Every cell predates the exact circular-taper transform and holds under the
    explicit pre-exact-taper ablation; ``_EXACT_TAPER_PRODUCTION_DIGESTS``
    pins the production cubes. The Gaussian family also
    disables source-centred morphology projection. The six polarized families
    below retain their pre-transport pins only under an explicit zero-angle
    ablation, protecting the rest of the kernel. They do not claim unchanged
    polarized output from the corrected production model.
    """
    # The following pins predate catalogue tangent transport. Retain them as
    # an explicit zero-transport ablation of the remaining kernel, not as pins
    # for the corrected polarized forward model. Independent public-path
    # spherical-oracle tests cover the new transport across sources and times.
    changed = set(_POLARIZED_TRANSPORT_DIGESTS) | {"point_full_efield_quadrupolar"}
    if workload in changed:
        import radiosim.core.visibility as point
        import radiosim.core.visibility_healpix as diffuse

        transported_root = tmp_path / "transported"
        transported_root.mkdir()
        current = np.asarray(_WORKLOAD_RUNNERS[workload](transported_root))
        monkeypatch.setattr(
            point,
            "icrs_tangent_basis_angle",
            lambda ra, dec, time, location: np.zeros(len(ra)),
        )
        monkeypatch.setattr(
            diffuse,
            "tangent_basis_angle",
            lambda coords, time, location, *, mask: np.zeros(np.count_nonzero(mask)),
        )
    if workload == "point_gaussian_morphology":
        # This family also predates source-centred morphology. Preserve that
        # historical model explicitly, never as corrected production output.
        monkeypatch.setattr(point, "source_tangent_uv", _unprojected_gaussian_uv)
    # Every cell here also predates the exact circular-taper transform. The
    # ablation is a no-op for the full-efield BeamFITS workload.
    _previous_circular_taper(monkeypatch)
    if workload == "point_full_efield_quadrupolar":
        # This family also predates the full-efield sky-to-beam rotation and
        # the non-turning interpolation basis.  Preserve that historical
        # composition explicitly as well.
        _zero_efield_sky_frame(monkeypatch)
        _previous_turning_interpolation_basis(monkeypatch)
    expected_shape = _WORKLOAD_SHAPES[workload]
    cube = _WORKLOAD_RUNNERS[workload](tmp_path)
    if workload in changed:
        assert np.max(np.abs(current - np.asarray(cube))) > 1e-10

    array = np.asarray(cube)

    assert array.shape == expected_shape
    assert str(array.dtype) == "complex128"
    # A digest of an all-zero cube would pin nothing.
    assert float(np.max(np.abs(array))) > 0.0
    _assert_pinned_digests(
        (
            _WORKLOAD_DIGESTS[workload],
            f"Section 13.4 workload {workload!r}",
            _cube_digest(array),
            array,
        ),
    )


def test_run_records_the_numpy_backend_as_the_actual_backend(tmp_path) -> None:
    """The run records NumPy as both the requested and the actual backend."""
    result = Simulator.from_mapping(
        valid_config_mapping(tmp_path), base_dir=tmp_path
    ).run(progress=False)
    assert result.backend.requested_backend == "numpy"
    assert result.backend.actual_backend == "numpy-cpu"


def test_solver_seconds_is_componentized_but_stays_out_of_the_fingerprints(
    tmp_path,
) -> None:
    """Solver time is componentized but stays out of the fingerprints.

    ``ResultPerformance`` carries ``solver_point_seconds`` and
    ``solver_healpix_seconds``; because timings are nondeterministic they stay
    outside ``scientific_sha256``, ``provenance_sha256``, and the bounded
    metadata snapshot.
    """
    result = Simulator.from_mapping(
        valid_config_mapping(tmp_path), base_dir=tmp_path
    ).run(progress=False)

    assert result.performance.solver_point_seconds > 0.0
    assert result.performance.solver_healpix_seconds == 0.0
    assert result.performance.solver_point_seconds <= result.performance.solver_seconds

    flattened = repr(result.to_summary_snapshot())
    assert "solver_point_seconds" not in flattened
    assert "solver_healpix_seconds" not in flattened
    assert isinstance(time.perf_counter(), float)
