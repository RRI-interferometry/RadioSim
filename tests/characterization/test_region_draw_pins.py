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


#: (source or pixel count, sha256 of the float64 payload and the notes).  The
#: HEALPix draws were re-measured (osx-arm64 py311 and py312, identical) when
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
#: The clustered cells are ``None`` since the 2PACF transform changed: their
#: earlier values describe the old transform and no new ones were measured on
#: linux-64, so they fail until somebody records them there.
_MEASURED_LINUX_64: dict[str, tuple[int, str] | None] = {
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
    "cone/extragalactic_point_clustered": None,
    "cone/extragalactic_healpix_isotropic": (
        22,
        "a9384e9f45f44790fbef07a125468914615196c634b5c50f176341311541d201",
    ),
    "cone/extragalactic_healpix_clustered": None,
    "box/poisson_point": (
        6272,
        "c53337df7af4ea3b38b7dd988b25ae127bdfce75a239e639f33876ae8e6b47dc",
    ),
    "box/extragalactic_point_isotropic": (
        4959,
        "b9e6d488d7bf0330d9e5e7a3edc4a72485f3acc4d24dfba75243fd7dfa292dd9",
    ),
    "box/extragalactic_point_clustered": None,
    "box/extragalactic_healpix_isotropic": (
        20,
        "f30b24afd316b59f020b49b7ec35542d6698fa08b9c73d63ebda07618af98cb7",
    ),
    "box/extragalactic_healpix_clustered": None,
    "union/poisson_point": (
        4236,
        "3f7b58e2f5cc0962d21568ec6712b9def54b366660ae51cac12bb03321d2aec9",
    ),
    "union/extragalactic_point_isotropic": (
        3326,
        "e2601fe693c0a9937188634d8293e469a20b29b293c64b81e5d7dc8d338a6790",
    ),
    "union/extragalactic_point_clustered": None,
    "union/extragalactic_healpix_isotropic": (
        14,
        "518ff4800c7f7e6754d4745469d1eb292b2bf512b6858b8439b2dd1dbfcb9af6",
    ),
    "union/extragalactic_healpix_clustered": None,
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
            "platform that the replay tests (test_sky_extragalactic_region_counts) "
            "pass before recording it; never reuse another environment's digest."
        )
    if pins[name] is None:
        pytest.fail(
            f"The {name!r} pin of {_ENVIRONMENT_KEY!r} has not been measured since "
            f"the 2PACF transform changed (measured {measured!r})."
        )
    assert measured == pins[name]
