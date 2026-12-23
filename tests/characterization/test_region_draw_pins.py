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
        8265,
        "e6585616860c6bc16a8b3ef3aeb7a8014fcbf80962783a4da20141b50a6e20e3",
    ),
    "cone/extragalactic_healpix_isotropic": (
        22,
        "3b83266a81704ac7a5bda02caff0e8452a626b5096dd0b43c34133dadb4d12bf",
    ),
    "cone/extragalactic_healpix_clustered": (
        22,
        "f061fde431b10245bfea2b034473d303c48c068e9dcc48d2d15bc11421400508",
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
        5507,
        "970cf3bb9a04d3e48af02090cb2036bd0b3f4fa1b373889b4fb998849417e69c",
    ),
    "box/extragalactic_healpix_isotropic": (
        20,
        "32b5ff81b86f841bd8df885ea783333182622ba6f4cc04820bc5635af0897ab9",
    ),
    "box/extragalactic_healpix_clustered": (
        20,
        "a210c131c5ab5e9e0620e2a3d9df0e9922955e4370936404ac6c30ffaf491dfd",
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
        3648,
        "0e76ca193d4a4c1ae009f27af663ceca1336c66cc8803cdb2f349e00b35cb45a",
    ),
    "union/extragalactic_healpix_isotropic": (
        14,
        "5cbc54658366a312c37d7b651e4ca75e102d4b31bd16bd597c9f6fad500251fc",
    ),
    "union/extragalactic_healpix_clustered": (
        14,
        "074e6c7a94cd80bbcf4d2137ccd83e15440cf39d9bfdfac05b70090fd0e976d3",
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
#: At checkpoint 2 (2026-12-16) every linux-64 cell was re-measured on
#: ``compute04`` (four processes, py311 and py312 alike, all equal): queue row 79
#: gave each synthetic population its own random stream and integrated the
#: source counts to rounding, which moves every draw, and the 2PACF fix moves
#: the clustered ones.  No merge after both rows (``a4a0afe5``) moved a draw.
_MEASURED_LINUX_64: dict[str, tuple[int, str] | None] = {
    "sky/poisson_point": (
        70560,
        "d52861c8d5f1fb672845540609990c98173ee4bdb580b79f2d2a222734957155",
    ),
    "cone/poisson_point": (
        9378,
        "1ef17e392dfb03371bf766e51652eaeb0819faf30777fd91f3d87c01f2149add",
    ),
    "cone/extragalactic_point_isotropic": (
        7809,
        "8cf05a0549fc11f79624fd101b09098859f1582ab2dd368414cff042e2fb287d",
    ),
    "cone/extragalactic_point_clustered": (
        8265,
        "aa145ffe5771e59cdd7fc70b180d95c1cf15ea45b90cbfcf0f84c4badf43bfe4",
    ),
    "cone/extragalactic_healpix_isotropic": (
        22,
        "3b83266a81704ac7a5bda02caff0e8452a626b5096dd0b43c34133dadb4d12bf",
    ),
    "cone/extragalactic_healpix_clustered": (
        22,
        "f061fde431b10245bfea2b034473d303c48c068e9dcc48d2d15bc11421400508",
    ),
    "box/poisson_point": (
        6096,
        "fabccbfcc510407748cbebbf9230ba907f6b388e9b17a7f76e117427c826ab0f",
    ),
    "box/extragalactic_point_isotropic": (
        5099,
        "6cfa9b623a33608f9b8d7c662a985c415281b9efe9e1d3e9e3354c273072d355",
    ),
    "box/extragalactic_point_clustered": (
        5507,
        "d5f7441176405d6f8dc781350132f8bae06c65178e46add0ba0cce4cad2f9322",
    ),
    "box/extragalactic_healpix_isotropic": (
        20,
        "32b5ff81b86f841bd8df885ea783333182622ba6f4cc04820bc5635af0897ab9",
    ),
    "box/extragalactic_healpix_clustered": (
        20,
        "a210c131c5ab5e9e0620e2a3d9df0e9922955e4370936404ac6c30ffaf491dfd",
    ),
    "union/poisson_point": (
        4092,
        "8543491dbcbe3fcd925012faed93c1114345002d85de6bc42e73b498529b8a58",
    ),
    "union/extragalactic_point_isotropic": (
        3440,
        "c2662fe352851347d60b0af90d24c31d31fe394cf0cf214a1c6da2a06dbf63c7",
    ),
    "union/extragalactic_point_clustered": (
        3648,
        "f2bc6be8e9aa928cfd5db0cf9c2fc9cf4fc93cf41d9d9a216c76f4996852fc99",
    ),
    "union/extragalactic_healpix_isotropic": (
        14,
        "0988317acf1f6df2644367851ee7f06dee61ff8cb8b8f37763e7b559d6fa2936",
    ),
    "union/extragalactic_healpix_clustered": (
        14,
        "074e6c7a94cd80bbcf4d2137ccd83e15440cf39d9bfdfac05b70090fd0e976d3",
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
#: Every source count equals both other platforms'.  The regional HEALPix
#: draws equal osx-arm64's byte for byte; the point draws differ from both
#: other platforms.  Only the digests were available: no drawn array was
#: compared across platforms.
_MEASURED_OSX_64: dict[str, tuple[int, str] | None] = {
    "sky/poisson_point": (
        70560,
        "63afc14b519b2b236b5f9b2aa73ce8e0bc1af9d449ea0cf56877a67951d4cd8e",
    ),
    "cone/poisson_point": (
        9378,
        "e9b40a61e3456f0ca25102a8b52a9e8350272d55f1fdcd37b8b3cabda24d5628",
    ),
    "cone/extragalactic_point_isotropic": (
        7809,
        "953915ede613446bbeedaf82b62f2074168cfbe7c93c0b8458cd1aa95d6facd2",
    ),
    "cone/extragalactic_point_clustered": (
        8265,
        "1b25a6cffa925cad859ca51c2c8f2bfd1553f5e9fcb87da7424086b2d2bb5b3f",
    ),
    "cone/extragalactic_healpix_isotropic": (
        22,
        "3b83266a81704ac7a5bda02caff0e8452a626b5096dd0b43c34133dadb4d12bf",
    ),
    "cone/extragalactic_healpix_clustered": (
        22,
        "f061fde431b10245bfea2b034473d303c48c068e9dcc48d2d15bc11421400508",
    ),
    "box/poisson_point": (
        6096,
        "fe7167aebb495e0addaf69fc16b2e867860f2aa671b073c31e605e705d8a0e67",
    ),
    "box/extragalactic_point_isotropic": (
        5099,
        "f13764afc704a95c2a596dfd3f3d45e8587ef58b50431eba54fd6c4444a62af8",
    ),
    "box/extragalactic_point_clustered": (
        5507,
        "a0f02c2ca4a67639da7e6dc5551750e86e634450000abf1f66aaae32908ec45f",
    ),
    "box/extragalactic_healpix_isotropic": (
        20,
        "32b5ff81b86f841bd8df885ea783333182622ba6f4cc04820bc5635af0897ab9",
    ),
    "box/extragalactic_healpix_clustered": (
        20,
        "a210c131c5ab5e9e0620e2a3d9df0e9922955e4370936404ac6c30ffaf491dfd",
    ),
    "union/poisson_point": (
        4092,
        "a26aa1ae77a59ac05312d41021160fa3fed28de32fff941c86793e2994b0fcaa",
    ),
    "union/extragalactic_point_isotropic": (
        3440,
        "e31540151631643cd8cec84355d7364213c32073786424871e52c2d0ac58f871",
    ),
    "union/extragalactic_point_clustered": (
        3648,
        "afd0d2e03f6ca24cdd71eeca2aae7a8c9e4bfd972a83d52e085cfb2488cc3348",
    ),
    "union/extragalactic_healpix_isotropic": (
        14,
        "5cbc54658366a312c37d7b651e4ca75e102d4b31bd16bd597c9f6fad500251fc",
    ),
    "union/extragalactic_healpix_clustered": (
        14,
        "074e6c7a94cd80bbcf4d2137ccd83e15440cf39d9bfdfac05b70090fd0e976d3",
    ),
}
_PINS = {
    "linux-64-py311": _MEASURED_LINUX_64,
    "linux-64-py312": _MEASURED_LINUX_64,
    "osx-64-py311": _MEASURED_OSX_64,
    "osx-64-py312": _MEASURED_OSX_64,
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
