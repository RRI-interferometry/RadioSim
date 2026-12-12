"""Pin seeded region-limited synthetic draws, one region-free draw included.

A region's area feeds the Poisson mean ``λ`` of ``poisson_confusion`` and of
the isotropic ``extragalactic_point_sources`` draw, the acceptance fraction of
the region-limited position sampler, and the ``λ`` recorded in provenance
notes, which the digest covers.

The digests were measured when two changes gave every seed a new sky: each
loader, count model and flux band draws from its own ``SeedSequence`` child
stream, and the ``dN/dS`` integrals and the flux sampler became exact to
rounding. The older digests belong to the shared ``default_rng(seed)`` stream.

They were measured on osx-arm64 under the locked Python environments
(py311: python 3.11.13, numpy 2.3.2; py312: python 3.12.13, numpy 2.4.6),
which agree. The draws pass through vectorized ``exp``/``log``/``arcsin`` and
healpy's ``alm2map``, whose last bits can differ between platforms, so a digest
is only meaningful in the environment class it was measured in. The other
platform cells have not been measured and fail closed; record a value for them
only when the replay tests named below pass on that platform. The
platform-independent physics of these draws is covered in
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


#: (source or pixel count, sha256 of the float64 payload and the notes).
_MEASURED = {
    "sky/poisson_point": (
        70560,
        "f7267a5b3d642e7d74ed14ac2529ea69294c25116298a136e191498341361b64",
    ),
    "cone/poisson_point": (
        9378,
        "1e9513092109cd8f6887bdd5110f359fe8bd470f1031564abc50652539250706",
    ),
    "cone/extragalactic_point_isotropic": (
        7809,
        "26856f11d907d9f38cad12861f8090453f4954bb4b41de2742288fc91556a116",
    ),
    "cone/extragalactic_point_clustered": (
        8263,
        "69fd6a2d0e4a3fd90c3c0d96e7100b781b1af6d66d2dc77caecfa58164d36158",
    ),
    "cone/extragalactic_healpix_isotropic": (
        22,
        "3b83266a81704ac7a5bda02caff0e8452a626b5096dd0b43c34133dadb4d12bf",
    ),
    "cone/extragalactic_healpix_clustered": (
        22,
        "a56bed588320c2a386efcc1cfe6cf859b9459063da1038f6b47af3aee81026c2",
    ),
    "box/poisson_point": (
        6096,
        "ad22d5fbd959b1a68146c14d23a5f5f6373c679814d6e76c8eb5478ca8e3c179",
    ),
    "box/extragalactic_point_isotropic": (
        5099,
        "92d0dea581fba0586a4c668591dac31757eaa00b95c6f86ed44ac6e1dc6eb482",
    ),
    "box/extragalactic_point_clustered": (
        5508,
        "f158e9473a0f83d9739cdef583ad60916620b445d4dc27f72cbf8fde8d05e901",
    ),
    "box/extragalactic_healpix_isotropic": (
        20,
        "32b5ff81b86f841bd8df885ea783333182622ba6f4cc04820bc5635af0897ab9",
    ),
    "box/extragalactic_healpix_clustered": (
        20,
        "8c68843362e7e94e32b86930ed2789a54a962fa41409b17001e1a488d1f371e1",
    ),
    "union/poisson_point": (
        4092,
        "f3a615b31f2ef81e5585f15deb04b9112c6a45f4da7f881fad1685d748c7a9f6",
    ),
    "union/extragalactic_point_isotropic": (
        3440,
        "c1d1b9fa19f3faab98a939ae379a3f461f7758b288c978e8974d3fc36d34dbd5",
    ),
    "union/extragalactic_point_clustered": (
        3646,
        "355ef3c745b9d6979545ebc05965786f51c428c030ff4cf2a7f3dd3f3fc8bbe1",
    ),
    "union/extragalactic_healpix_isotropic": (
        14,
        "5cbc54658366a312c37d7b651e4ca75e102d4b31bd16bd597c9f6fad500251fc",
    ),
    "union/extragalactic_healpix_clustered": (
        14,
        "2982e5c53bdac6417fa56a5d2b5537d824c5b1df8d02f0f5f5fa85865558131a",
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
            "platform that the replay tests (test_sky_extragalactic_region_counts) "
            "pass before recording it; never reuse another environment's digest."
        )
    assert measured == pins[name]
