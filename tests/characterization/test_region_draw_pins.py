"""Pin seeded region-limited synthetic draws across the exact union-area fix.

``UnionRegion.area_sr()`` used to count centre-inside HEALPix pixels at
``nside=512``; it now returns the exact union solid angle. The area feeds the
Poisson mean ``λ`` of ``poisson_confusion`` and of the isotropic
``extragalactic_point_sources`` draw, the acceptance fraction of the
region-limited position sampler, and the ``λ`` recorded in provenance notes.

* **Cone, box and region-free draws** must stay bit-identical: their ``area_sr`` is the
  unchanged closed form, and a region-free draw uses ``4π``. Their digests were measured on HEAD ``22c0764``
  (before the fix) and re-measured after it, identically.
* **Union draws** change by design: the isotropic point draws get the new
  ``λ`` (so a different count and stream), and every union draw records the
  new ``λ`` in its notes (the clustered and HEALPix arrays themselves are
  unchanged; their per-pixel rates never used ``λ``). Their digests were
  measured after the fix only.

Both were measured on osx-arm64 under the locked Python environments
(py311: python 3.11.13, numpy 2.3.2, and python 3.11.15, numpy 2.4.6;
py312: python 3.12.13, numpy 2.4.6), which agree. The draws pass through
vectorized ``exp``/``log``/``arcsin`` and healpy's ``alm2map``, whose last
bits can differ between platforms, so a digest is only meaningful in the
environment class it was measured in. The other platform cells have not been
measured and fail closed; record a value for them only after confirming on
that platform that the pre-fix code (``22c0764``) yields the same cone and
box values. The platform-independent physics of these draws is covered in
``tests/unit/test_core/test_sky_union_area.py`` and
``tests/unit/test_core/test_sky_extragalactic_region_counts.py``.
"""

from __future__ import annotations

import hashlib
import platform
import sys

import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyRegion
from radiosim.core.sky.loaders.extragalactic import load_extragalactic_point_sources
from radiosim.core.sky.loaders.synthetic import load_poisson_confusion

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


def _regions() -> dict[str, SkyRegion | None]:
    return {
        "sky": None,
        "cone": SkyRegion.sky_circle(150.0, -25.0, 3.0),
        # The retired box (359.5, 40, 6 x 4 deg) as its coordinate range.
        "box": SkyRegion.coordinate_range(356.5, 2.5, 38.0, 42.0),
        "union": SkyRegion.union(
            [
                SkyRegion.sky_circle(150.0, -25.0, 1.5),
                SkyRegion.sky_circle(151.5, -25.0, 1.5),
                # The retired box (152.5, -24, 2 x 1.5 deg) as its range.
                SkyRegion.coordinate_range(151.5, 153.5, -24.75, -23.25),
            ]
        ),
    }


#: (source or pixel count, sha256 of the float64 payload and the notes).  The
#: HEALPix draws were re-measured (osx-arm64 py311 and py312, identical) when
#: ``PrecisionConfig.double()`` began storing HEALPix maps in float64 (owner
#: decision D08); the old maps equal the new ones rounded to float32.
_MEASURED = {
    "sky/poisson_point": (
        71509,
        "a1dc6ce6cb9e0db93af6562e26a0bd5b0b884c4624470b5aac126c2d2dbcc388",
    ),
    "cone/poisson_point": (
        9596,
        "ef076dd0dd06a77ef73bc14d816014bc9134e81f38fe5535fcf8034744a2e700",
    ),
    "cone/extragalactic_point_isotropic": (
        7635,
        "2280af9abbb1766bbd38ada833cfc5ed6b3ae1a2fee01f2a6f99417a9e7b265d",
    ),
    "cone/extragalactic_point_clustered": (
        7407,
        "5fba1d28ddd746b2d21f4819482f8ed1eb286e0ce59c0063550d3a5a7a87aac0",
    ),
    "cone/extragalactic_healpix_isotropic": (
        22,
        "22ff141e06a5f9ce7102bfb3eaadec5fc7a4a3be14b3b6e574fdfa60011c4fe0",
    ),
    "cone/extragalactic_healpix_clustered": (
        22,
        "064d22ab69fb06aa619bf49b25b15704bce744477b6405f8c8a09020f678c31e",
    ),
    "box/poisson_point": (
        6272,
        "28f270f130622f81633ae07b853d486c21d7b2de9404d21e772fdcdefaf0dcc1",
    ),
    "box/extragalactic_point_isotropic": (
        4959,
        "96b028fc42a33f38951663cfab8cec9cf22146f11e7b6878d795bf2b17153694",
    ),
    "box/extragalactic_point_clustered": (
        5111,
        "2298ae30c91b950035184336a05a373a9ffca52f2f04fa17767e886d4698be27",
    ),
    "box/extragalactic_healpix_isotropic": (
        20,
        "b0e386fab9d231d1304bdd5ad995c48d9217a12d59a4b0e2243b34ed40b61470",
    ),
    "box/extragalactic_healpix_clustered": (
        20,
        "cd3874c7c5e5c2c2b133e48a953052136cb0dd839d8379370edd80b579576bcf",
    ),
    "union/poisson_point": (
        4236,
        "709e65658cb7a477548de89b929ce14d8c8c3412da6de2a894d0f7fc87396025",
    ),
    "union/extragalactic_point_isotropic": (
        3326,
        "f877edb659b08b33d9a9396dd69672e19966e863f078bf7a923a811513016627",
    ),
    "union/extragalactic_point_clustered": (
        3248,
        "14ca003a43d1d512027da19c8a42031304f7edae0108f5656778bd1ed9df9120",
    ),
    "union/extragalactic_healpix_isotropic": (
        14,
        "236bf664b8fdf988c66a34108abbaf2fe324054515e9adb25b43b8f312670ac8",
    ),
    "union/extragalactic_healpix_clustered": (
        14,
        "21f5d2553f45726efd1426992e9c75deb78c63f120ebc2f6f5af3ed6fa2a734d",
    ),
}
_PINS = {"osx-arm64-py311": _MEASURED, "osx-arm64-py312": _MEASURED}


def _digest(notes: str, *arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(notes.encode())
    for array in arrays:
        a = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
        h.update(repr(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _measure(name: str) -> tuple[int, str]:
    region_name, draw = name.split("/")
    region = _regions()[region_name]
    precision = PrecisionConfig.double()
    if draw == "poisson_point":
        sky = load_poisson_confusion(
            # A full-sky draw over the regional band would hold ~1e7 sources.
            flux_range_jy=(1e-3, 1e-1) if region is not None else (0.5, 5.0),
            reference_frequency=154e6,
            region=region,
            seed=101,
            precision=precision,
        )
        p = sky.point
        return sky.n_point_sources, _digest(
            str(sky.provenance.notes), p.ra_rad, p.dec_rad, p.flux, p.spectral_index
        )
    _, representation, mode = draw.split("_")
    kwargs = {
        "clustering_amp": 0.0 if mode == "isotropic" else 7.8e-3,
        "region": region,
        "nside": 32,
        "precision": precision,
    }
    if representation == "point":
        sky = load_extragalactic_point_sources(
            flux_range_jy=(1e-3, 1e-1), seed=202, **kwargs
        )
        p = sky.point
        return sky.n_point_sources, _digest(
            str(sky.provenance.notes), p.ra_rad, p.dec_rad, p.flux, p.spectral_index
        )
    sky = load_extragalactic_point_sources(
        flux_range_jy=(1e-4, 1e-3),
        representation="healpix_map",
        frequencies=np.array([150e6, 160e6]),
        seed=303,
        **kwargs,
    )
    healpix = sky.healpix
    inds = np.asarray(healpix.hpx_inds, dtype=np.float64)
    return int(inds.size), _digest(str(sky.provenance.notes), healpix.maps, inds)


@pytest.mark.parametrize("name", sorted(_MEASURED))
def test_region_draw_matches_its_pin(name):
    measured = _measure(name)
    pins = _PINS.get(_ENVIRONMENT_KEY)
    if pins is None:
        pytest.fail(
            f"No region-limited draw pin has been measured for "
            f"{_ENVIRONMENT_KEY!r} (measured {measured!r}). Confirm on this "
            "platform that the pre-fix code (22c0764) yields the same cone and "
            "box values before recording it; never reuse another environment's "
            "digest."
        )
    assert measured == pins[name]
