"""Pin full-sky extragalactic draws (measured across the H44 region fix).

The H44 fix changed only region-limited draws: clustered point and streamed
HEALPix draws with a ``region`` now populate every pixel that intersects it
and reject dithered positions outside it. A draw without a region must stay
bit-identical. The digests below were measured on HEAD ``a0859f1`` (before
the fix) and re-measured after it, identically, on osx-arm64 under both
locked Python environments (py311: python 3.11.13, numpy 2.3.2; py312:
python 3.12.13, numpy 2.4.6).

The draws pass through vectorized ``exp``/``log``/``arcsin`` and healpy's
``alm2map``, whose last bits can differ between platforms, so a digest is
only meaningful in the environment class it was measured in. The other
platform cells have not been measured and fail closed; record a value for
them only after confirming on that platform that the pre-fix code produces
it too. The platform-independent replay of the documented draw order lives
in ``tests/unit/test_core/test_sky_extragalactic_region_counts.py``.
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
_FULL_SKY = {
    "point_isotropic": (
        286560,
        "6ce052afa431dcd3e24cdbd747e878c3c2b840913dd53ae39e0399414a9c8f21",
    ),
    "point_clustered": (
        286643,
        "7f87c37eea735ecfb5b0e0c9a5f1170d0e4cdfa9761f5e77fb80efac2b163b6f",
    ),
    "healpix_isotropic": (
        3072,
        "b8b524a26bbdbf1c905b363bd9f1028c9fa11f16255c050d93d7cdaff62b01de",
    ),
    "healpix_clustered": (
        3072,
        "c1005d6f1acc4f32a639c17d9f324c55d223d1f45f670a9f1a608533dcc39518",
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
#: The clustered cells are ``None`` since the 2PACF transform changed: their
#: earlier values describe the old transform and no new ones were measured on
#: linux-64, so they fail until somebody records them there.
_FULL_SKY_LINUX_64: dict[str, tuple[int, str] | None] = {
    "point_isotropic": (
        286560,
        "1b6d893333bab31f3231b91afe2e3ff2e0ad82d8e295320402702c56e73fa03d",
    ),
    "point_clustered": None,
    "healpix_isotropic": (
        3072,
        "09467f8ed3f039380250a31e8fe8446a1ef2b9e2465d1253b92095f5f1ad12c9",
    ),
    "healpix_clustered": None,
}
_PINS = {
    "linux-64-py311": _FULL_SKY_LINUX_64,
    "linux-64-py312": _FULL_SKY_LINUX_64,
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
            "platform that the pre-fix code (a0859f1) yields the same value "
            "before recording it; never reuse another environment's digest."
        )
    if pins[name] is None:
        pytest.fail(
            f"The {name!r} pin of {_ENVIRONMENT_KEY!r} has not been measured since "
            f"the 2PACF transform changed (measured {measured!r})."
        )
    assert measured == pins[name]
