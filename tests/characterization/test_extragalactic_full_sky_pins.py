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

#: (source or pixel count, sha256 of the float64 payload) per draw.
_FULL_SKY = {
    "point_isotropic": (
        287651,
        "3605071777191f2dfc4ef357872bbd7d50bb08d81d936ce552a3074fbab35bc7",
    ),
    "point_clustered": (
        287762,
        "cbf09c050b99dec4c1e16ddc5c328c43e26967d958e0d84c284825a1fb0c49a5",
    ),
    "healpix_isotropic": (
        3072,
        "742014d15e48d720f06fafc12cdae639ee548dbcf8c4dbdecefe42613ff5d9b7",
    ),
    "healpix_clustered": (
        3072,
        "f4b48823a97e8cb26a8c647f12106d4621bdb8bace82899db6d4046aae958ec4",
    ),
}
_PINS = {"osx-arm64-py311": _FULL_SKY, "osx-arm64-py312": _FULL_SKY}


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
    assert measured == pins[name]
