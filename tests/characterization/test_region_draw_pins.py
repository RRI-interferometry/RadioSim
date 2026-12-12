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
#: They were re-measured again (osx-arm64 py311 and py312, identical, two runs
#: each) when every Rayleigh-Jeans factor became correctly rounded: the float64
#: maps moved by at most 2 ulp (3.9e-16 relative) and are unchanged in float32.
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
        "a9384e9f45f44790fbef07a125468914615196c634b5c50f176341311541d201",
    ),
    "cone/extragalactic_healpix_clustered": (
        22,
        "95304c847da15d381d393a60cd568e30a4be8c03f0fc85f16b3a3b0f1545f828",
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
        "f30b24afd316b59f020b49b7ec35542d6698fa08b9c73d63ebda07618af98cb7",
    ),
    "box/extragalactic_healpix_clustered": (
        20,
        "d5bfe3b517aa925c613e3d42fc4d51a7b16a8cccebf46d38c393949e78dae7b1",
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
        "518ff4800c7f7e6754d4745469d1eb292b2bf512b6858b8439b2dd1dbfcb9af6",
    ),
    "union/extragalactic_healpix_clustered": (
        14,
        "fdd2c65b56de3435982249a0aa4f9fb6c8a51e291b6815fce0c09579f1c20f0b",
    ),
}
#: The linux-64 cells, measured on 2026-12-11 on ``compute04`` (AMD Ryzen 9
#: 5900X, AVX2/FMA3, no AVX-512) under both locked Python environments, which
#: agree: three runs per environment (two processes with 8 xdist workers, one
#: with 3), every value identical.  Before recording, the protocol above was
#: run on the same machine in both environments: with this file as it stood at
#: ``7e1b6fb``, the pre-fix code ``22c0764`` and the fix ``7e1b6fb`` give the
#: same 11 sky, cone and box values, and only the five union values differ.
#: The point draws differ from the osx-arm64 ones (vectorized ``exp``/``log``/
#: ``arcsin``); the regional HEALPix draws are byte-identical to them.
#: The values hold under the test session's CPU pin (``tests/conftest.py``);
#: on ``compute04`` they did not move under any forced OpenBLAS kernel or NumPy
#: dispatch level tried, but glibc's SSE2 libm variants
#: (``GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA,-AVX``) moved 16 of the 20
#: draws, so they also depend on the host's glibc, which the session requires
#: at its default selection.
_MEASURED_LINUX_64 = {
    "sky/poisson_point": (
        71509,
        "57f80c05708637ff39929d990a38b23d681e5fe8d3e71296e5e36ebe6ae227a3",
    ),
    "cone/poisson_point": (
        9596,
        "1ee31ee83016fea125e42cf5b76740ddf46634e3e43e66a766f04ef1a9b53d1e",
    ),
    "cone/extragalactic_point_isotropic": (
        7635,
        "28d88f585911ccc717722a9ceab2775c63528cb4d65fcf342c4fb014b1d9e9d5",
    ),
    "cone/extragalactic_point_clustered": (
        7407,
        "b19fb5e7dd9722da561135c3c2f8cc663d8c47750cd628ad57c1f6198c05aec7",
    ),
    "cone/extragalactic_healpix_isotropic": (
        22,
        "a9384e9f45f44790fbef07a125468914615196c634b5c50f176341311541d201",
    ),
    "cone/extragalactic_healpix_clustered": (
        22,
        "95304c847da15d381d393a60cd568e30a4be8c03f0fc85f16b3a3b0f1545f828",
    ),
    "box/poisson_point": (
        6272,
        "c53337df7af4ea3b38b7dd988b25ae127bdfce75a239e639f33876ae8e6b47dc",
    ),
    "box/extragalactic_point_isotropic": (
        4959,
        "b9e6d488d7bf0330d9e5e7a3edc4a72485f3acc4d24dfba75243fd7dfa292dd9",
    ),
    "box/extragalactic_point_clustered": (
        5111,
        "2193fab63befcc394044542de172375c2a7baefe59f7da6f5ea76ac7aabe6ea9",
    ),
    "box/extragalactic_healpix_isotropic": (
        20,
        "f30b24afd316b59f020b49b7ec35542d6698fa08b9c73d63ebda07618af98cb7",
    ),
    "box/extragalactic_healpix_clustered": (
        20,
        "d5bfe3b517aa925c613e3d42fc4d51a7b16a8cccebf46d38c393949e78dae7b1",
    ),
    "union/poisson_point": (
        4236,
        "3f7b58e2f5cc0962d21568ec6712b9def54b366660ae51cac12bb03321d2aec9",
    ),
    "union/extragalactic_point_isotropic": (
        3326,
        "e2601fe693c0a9937188634d8293e469a20b29b293c64b81e5d7dc8d338a6790",
    ),
    "union/extragalactic_point_clustered": (
        3248,
        "b13cebcf62fa7460db8b5e90e0df440bdf9a6d28bd0ebd023f7e71a39a5bea30",
    ),
    "union/extragalactic_healpix_isotropic": (
        14,
        "518ff4800c7f7e6754d4745469d1eb292b2bf512b6858b8439b2dd1dbfcb9af6",
    ),
    "union/extragalactic_healpix_clustered": (
        14,
        "fdd2c65b56de3435982249a0aa4f9fb6c8a51e291b6815fce0c09579f1c20f0b",
    ),
}
_PINS = {
    "linux-64-py311": _MEASURED_LINUX_64,
    "linux-64-py312": _MEASURED_LINUX_64,
    "osx-arm64-py311": _MEASURED,
    "osx-arm64-py312": _MEASURED,
}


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
