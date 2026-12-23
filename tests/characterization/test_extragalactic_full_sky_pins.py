"""Pin full-sky extragalactic draws.

The digests were measured on osx-arm64 under both locked Python environments
(py311: python 3.11.13, numpy 2.3.2; py312: python 3.12.13, numpy 2.4.6),
identically, when two changes gave every seed a new sky: each loader, count
model and flux band draws from its own ``SeedSequence`` child stream, and the
``dN/dS`` integrals and the flux sampler became exact to rounding. The older
digests (``a0859f1``, before) belong to the shared ``default_rng(seed)`` stream.

The draws pass through vectorized ``exp``/``log``/``arcsin`` and healpy's
``alm2map``, whose last bits can differ between platforms, so a digest is
only meaningful in the environment class it was measured in. The other
platform cells have not been measured and fail closed; record a value for
them only when the replay tests pass on that platform. The
platform-independent replay of the documented draw order lives in
``tests/unit/test_core/test_sky_extragalactic_region_counts.py``.
"""

from __future__ import annotations

import hashlib
import platform
import sys

import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.extragalactic import load_extragalactic_point_sources

_PIXI_ARCHITECTURES = {
    "x86_64": "64",
    "AMD64": "64",
    "amd64": "64",
    "arm64": "arm64",
    "aarch64": "aarch64",
}


def _environment_key() -> str:
    operating_system = {"linux": "linux", "darwin": "osx", "win32": "win"}.get(
        sys.platform, sys.platform
    )
    machine = platform.machine()
    arch = _PIXI_ARCHITECTURES.get(machine, machine)
    return f"{operating_system}-{arch}-py{sys.version_info[0]}{sys.version_info[1]}"


_ENVIRONMENT_KEY = _environment_key()

#: (source or pixel count, sha256 of the float64 payload) per draw.  The HEALPix
#: draws were re-measured (osx-arm64 py311 and py312, identical) when
#: ``PrecisionConfig.double()`` began storing HEALPix maps in float64 (owner
#: decision D08); the old maps equal the new ones rounded to float32.
#: They were re-measured again (osx-arm64 py311 and py312, identical, two runs
#: each) when every Rayleigh-Jeans factor became correctly rounded: the float64
#: maps moved by at most 2 ulp (3.9e-16 relative) and are unchanged in float32.
#: The clustered draws were re-measured (osx-arm64 py311 and py312, identical)
#: when the 2PACF transform began integrating its singular end exactly: the
#: clustering power it had missed changes every overdensity map, and through it
#: the counts. The isotropic draws did not move.
#: Every draw moved when each synthetic population got its own random stream
#: and the source counts were integrated to rounding (queue row 79); the
#: clustered draws, which both changes move, were re-measured on the merged
#: tree at checkpoint 2.
_FULL_SKY = {
    "point_isotropic": (
        287651,
        "3605071777191f2dfc4ef357872bbd7d50bb08d81d936ce552a3074fbab35bc7",
    ),
    "point_clustered": (
        287724,
        "8afd9e6a3c76d96c340a58b3d3b66709663f33cf26037456caae11a13f371b8c",
    ),
    "healpix_isotropic": (
        3072,
        "742014d15e48d720f06fafc12cdae639ee548dbcf8c4dbdecefe42613ff5d9b7",
    ),
    "healpix_clustered": (
        3072,
        "9aad1007edc354ba7878aeef3e7bf3a29471565d16cfba806c211e7522a171ac",
    ),
}
#: The linux-64 cells, measured on 2026-12-11 on ``compute04`` (AMD Ryzen 9
#: 5900X, AVX2/FMA3, no AVX-512) under both locked Python environments, which
#: agree: three runs per environment (two processes with 8 xdist workers, one
#: with 3), every value identical.  Before recording, the protocol above was
#: run on the same machine in both environments: with this file as it stood at
#: ``22c0764``, the pre-fix code ``a0859f1`` gives the same two point values,
#: and its two HEALPix values (float32 maps, before D08) equal the digests of
#: today's float64 maps rounded to float32.  All four differ from osx-arm64.
#: The values hold under the test session's CPU pin (``tests/conftest.py``);
#: on ``compute04`` they did not move under any forced OpenBLAS kernel or NumPy
#: dispatch level tried, but glibc's SSE2 libm variants
#: (``GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA,-AVX``) moved 16 of the 20
#: draws, so they also depend on the host's glibc, which the session requires
#: at its default selection.
#: At checkpoint 2 (2026-12-16) every linux-64 cell was re-measured on
#: ``compute04`` (four processes, py311 and py312 alike, all equal): queue row 79
#: gave each synthetic population its own random stream and integrated the
#: source counts to rounding, which moves every draw, and the 2PACF fix moves
#: the clustered ones.  No merge after both rows (``a4a0afe5``) moved a draw.
_FULL_SKY_LINUX_64: dict[str, tuple[int, str] | None] = {
    "point_isotropic": (
        287651,
        "7e17df0eabd428d255909a62197f4faac49ce0a271a74bddcc069a543d99dd8f",
    ),
    "point_clustered": (
        287724,
        "c67a6c4fbeb932d5c8e9444747a703541aceda4306592be6b09486179b8e22ec",
    ),
    "healpix_isotropic": (
        3072,
        "3b912ec8b83b1a502ae4ba8ced28f15c4cf3aa1e5fcb9708e05c1f52bd46aa67",
    ),
    "healpix_clustered": (
        3072,
        "aaf77a3be22aa89ce4946d1ef277ce9ff7322867e0018b9607206fe286910d95",
    ),
}
#: The osx-64 cells, harvested on 2026-12-21 (queue row 10) from GitHub-hosted
#: CI run 50844355261 at ``5af78083``: the failure logs of jobs
#: ``osx-64 / Python 3.11`` and ``osx-64 / Python 3.12`` on ``macos-15-intel``
#: (an Intel Core i7-8700B) under the test session's CPU pin (OpenBLAS
#: ``Nehalem``; NumPy at the SSE4.2 level: dispatch ``SSE41``, ``POPCNT``,
#: ``SSE42`` under Python 3.11, baseline only under Python 3.12, whose NumPy
#: 2.4 baseline is ``X86_V2``).  The two Pythons agree, as on the
#: other two platforms, and the replay tests named above passed in both jobs.
#: Every source count equals both other platforms', and all four digests
#: differ from theirs.  Only the digests were available: no drawn array was
#: compared across platforms.
_FULL_SKY_OSX_64: dict[str, tuple[int, str] | None] = {
    "point_isotropic": (
        287651,
        "5156fe841302ff481c385efde63d8d5bad0caf35f9afe81fa9f95b6a4aee0c6f",
    ),
    "point_clustered": (
        287724,
        "7a7906434d9451ffb50758a31b81d4645ef5056ad63aa984d7b59ef20e9554ef",
    ),
    "healpix_isotropic": (
        3072,
        "d9f634dcca296bf50e4c4aacbd63b89f0dee53e38c6218fcd8e35fecf2436075",
    ),
    "healpix_clustered": (
        3072,
        "e7068be252b57ba5e9dc3119fa0e9854d65c6d730134c949dd2c03f7d9da89ef",
    ),
}
_PINS = {
    "linux-64-py311": _FULL_SKY_LINUX_64,
    "linux-64-py312": _FULL_SKY_LINUX_64,
    "osx-64-py311": _FULL_SKY_OSX_64,
    "osx-64-py312": _FULL_SKY_OSX_64,
    "osx-arm64-py311": _FULL_SKY,
    "osx-arm64-py312": _FULL_SKY,
}


def _digest(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
        h.update(repr(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _measure(name: str) -> tuple[int, str]:
    representation, mode = name.split("_")
    kwargs = {
        "flux_range_jy": (5e-2, 1e-1),
        "clustering_amp": 0.0 if mode == "isotropic" else 7.8e-3,
        "nside": 16,
        "seed": 12345,
        "precision": PrecisionConfig.double(),
    }
    if representation == "point":
        sky = load_extragalactic_point_sources(**kwargs)
        p = sky.point
        return sky.n_point_sources, _digest(
            p.ra_rad, p.dec_rad, p.flux, p.spectral_index
        )
    sky = load_extragalactic_point_sources(
        representation="healpix_map",
        frequencies=np.array([150e6, 175e6]),
        **kwargs,
    )
    return int(sky.healpix.maps.shape[1]), _digest(sky.healpix.maps)


@pytest.mark.parametrize("name", sorted(_FULL_SKY))
def test_full_sky_draw_matches_its_pin(name):
    measured = _measure(name)
    pins = _PINS.get(_ENVIRONMENT_KEY)
    if pins is None:
        pytest.fail(
            f"No full-sky extragalactic pin has been measured for "
            f"{_ENVIRONMENT_KEY!r} (measured {measured!r}). Confirm on this "
            "platform that the replay tests (test_sky_extragalactic_region_counts) "
            "pass before recording it; never reuse another environment's digest."
        )
    if pins[name] is None:
        pytest.fail(
            f"The {name!r} pin of {_ENVIRONMENT_KEY!r} has not been measured since "
            f"the 2PACF transform changed (measured {measured!r})."
        )
    assert measured == pins[name]
