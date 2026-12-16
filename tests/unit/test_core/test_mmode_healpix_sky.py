"""HEALPix and hybrid skies on the public m-mode path (queue row 31).

A HEALPix map reaches the m-mode solver as the pixel-measure sky the ``rime``
HEALPix solver integrates: every stored pixel is a delta function at its
centre carrying its flux density, the map value converted from kelvin to Jy
with the pixel solid angle.  The checks here are independent of the code under
test:

* the conversion against the Rayleigh-Jeans and Planck laws written out with
  the exact SI constants in 40-digit arithmetic;
* the Galactic map's ``Q``/``U`` against the rotation of the Galactic basis
  into the frozen ``CIRS(t0)`` one, built from the Galactic-to-ICRS axes and
  Richardson differences of Astropy positions;
* the harmonic cube against the horizon-free direct sum of
  :func:`tests.support.mmode_oracle.direct_oracle_cube`, fed the pixels as
  point sources in the ICRS basis.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import healpy as hp
import mpmath as mp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyModel
from radiosim.core.sky.containers import HealpixData
from radiosim.core.sky.containers.constants import BrightnessConversion
from tests.support import mmode_oracle as oracle
from tests.unit.test_core.test_mmode_receptor_frames import (
    oracle_sources,
    solve_request,
)

#: The exact SI constants (2019 redefinition).
_K_B = mp.mpf("1.380649e-23")
_H = mp.mpf("6.62607015e-34")
_C = mp.mpf(299792458)

NSIDE = 4
FREQUENCIES = (50e6, 60e6)
#: m-mode against ``rime`` on the same run: the frozen-frame floor, the
#: certificate's own cube limit (``FRAME_CUBE_RELATIVE_LIMIT``).
FRAME_FLOOR = 1e-5
#: The cap's lowest pixels sit closer to the horizon than the point fixture's
#: sources, so the horizon-free kernel needs more ``l``: the scalar ICRS cap
#: measured 1.8e-4, 1.5e-7, 8.2e-10 and 2.4e-11 at lmax 16, 24, 32 and 48 (no
#: floor), so the harmonic cube is compared at lmax 48 within 1e-10.
HARMONIC_LMAX = 48
HARMONIC_NSIDE = 32
HARMONIC_LIMIT = 1e-10
#: Every pixel centre south of this declination is circumpolar at -30.7 deg
#: latitude (limit -59.3 deg), so the cap maps never meet the horizon.
CAP_DEC_DEG = -62.0


def _cap_maps(
    nside: int, *, polarized: bool, frame: str = "icrs"
) -> dict[str, np.ndarray]:
    """Two-channel Stokes maps, zero outside a circumpolar cap of the sky."""
    theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    if frame == "icrs":
        dec = 90.0 - np.degrees(theta)
    else:
        from astropy.coordinates import SkyCoord

        dec = SkyCoord(
            l=phi, b=0.5 * np.pi - theta, unit="rad", frame="galactic"
        ).icrs.dec.deg
    cap = dec < CAP_DEC_DEG
    base = np.where(cap, 40.0 + 15.0 * np.cos(phi) * np.sin(theta), 0.0)
    maps = {"I": np.stack((base, 0.8 * base))}
    if polarized:
        maps["Q"] = np.stack((0.2 * base * np.cos(2 * phi), 0.1 * base))
        maps["U"] = np.stack((-0.15 * base * np.sin(phi), 0.05 * base))
        maps["V"] = np.stack((0.02 * base, -0.01 * base))
    return maps


def _sky(
    maps: dict[str, np.ndarray],
    *,
    nside: int = NSIDE,
    frame: str = "icrs",
    ordering: str = "ring",
    hpx_inds: np.ndarray | None = None,
    conversion: BrightnessConversion = BrightnessConversion.RAYLEIGH_JEANS,
    point: Any = None,
) -> SkyModel:
    payload = {key: np.asarray(value, dtype=np.float64) for key, value in maps.items()}
    healpix = HealpixData(
        maps=payload["I"],
        nside=nside,
        frequencies=np.asarray(FREQUENCIES),
        coordinate_frame=frame,
        ordering=ordering,
        hpx_inds=hpx_inds,
        q_maps=payload.get("Q"),
        u_maps=payload.get("U"),
        v_maps=payload.get("V"),
        i_brightness_conversion=conversion.value,
    )
    return SkyModel(
        point=point,
        healpix=healpix,
        brightness_conversion=conversion,
        precision=PrecisionConfig.double(),
    )


def _request(tmp_path: Path, sky: SkyModel, representation: str, **kwargs: Any) -> Any:
    """The compact m-mode request of the receptor-frame tests, on this sky."""
    from radiosim import Simulator
    from tests.unit.test_core.test_mmode_receptor_frames import mmode_mapping

    mapping = mmode_mapping(tmp_path, **kwargs)
    mapping["obs_frequency"] = {
        "mode": "explicit",
        "channel_frequencies_hz": list(FREQUENCIES),
        "channel_widths_hz": [1e6] * len(FREQUENCIES),
    }
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    return dataclasses.replace(
        simulator.build_solve_request(),
        sky_model=sky,
        sky_representation=representation,
        # The reading the m-mode solver computes; ``rime`` (the reference
        # below) requires it to be stated for a HEALPix component (row 55).
        healpix_pixel_measure=(
            None if representation == "point_sources" else "catalogue_flux"
        ),
        source_arrays=(sky.as_point_source_arrays() if sky.point is not None else None),
    )


def _native(request: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    from radiosim.core.mmode import solver

    _grid, frame, context = oracle.frozen_setup(request)
    cirs, stokes, icrs = solver._resolve_native_component(  # pyright: ignore[reportPrivateUsage]
        request, frame, context
    )
    return cirs, stokes, icrs, frame


def _rayleigh_jeans(temperature: float, frequency: float, nside: int) -> float:
    omega = 4 * mp.pi / (12 * nside * nside)
    return float(2 * _K_B * mp.mpf(frequency) ** 2 * omega / _C**2 * temperature * 1e26)


def _planck(temperature: float, frequency: float, nside: int) -> float:
    omega = 4 * mp.pi / (12 * nside * nside)
    nu = mp.mpf(frequency)
    intensity = 2 * _H * nu**3 / _C**2 / mp.expm1(_H * nu / (_K_B * temperature))
    return float(intensity * omega * 1e26)


@pytest.fixture(autouse=True)
def _precision() -> None:
    mp.mp.dps = 40


# --- the resolved pixels ------------------------------------------------------


@pytest.mark.parametrize("conversion", list(BrightnessConversion))
def test_pixel_flux_densities_are_the_kelvin_to_jansky_laws(
    tmp_path: Path, conversion: BrightnessConversion
) -> None:
    """Stokes I by the model's law, Q/U/V by Rayleigh-Jeans, per channel."""
    maps = _cap_maps(NSIDE, polarized=True)
    if conversion is BrightnessConversion.PLANCK:
        maps["I"] = maps["I"] + 5.0  # every pixel strictly positive
    request = _request(
        tmp_path,
        _sky(maps, conversion=conversion),
        "healpix_map",
        frame="ludwig3",
        samples=49,
    )
    _cirs, stokes, icrs, _frame = _native(request)
    law = _planck if conversion is BrightnessConversion.PLANCK else _rayleigh_jeans
    active = np.any(np.stack([maps[k] for k in "IQUV"]) != 0.0, axis=(0, 1))
    pixels = np.flatnonzero(active)
    assert stokes.shape == (pixels.size, 2, 4)
    theta, phi = hp.pix2ang(NSIDE, pixels)
    assert np.array_equal(icrs[:, 0], phi)
    assert np.array_equal(icrs[:, 1], 0.5 * np.pi - theta)
    for row, pixel in enumerate(pixels):
        for channel, frequency in enumerate(FREQUENCIES):
            expected = law(float(maps["I"][channel, pixel]), frequency, NSIDE)
            assert stokes[row, channel, 0] == pytest.approx(expected, rel=4e-16)
            v = _rayleigh_jeans(float(maps["V"][channel, pixel]), frequency, NSIDE)
            assert stokes[row, channel, 3] == pytest.approx(v, rel=1e-15, abs=0.0)
            # Q and U are rotated into CIRS, which keeps Q**2 + U**2.
            q = _rayleigh_jeans(float(maps["Q"][channel, pixel]), frequency, NSIDE)
            u = _rayleigh_jeans(float(maps["U"][channel, pixel]), frequency, NSIDE)
            assert math.hypot(*stokes[row, channel, 1:3]) == pytest.approx(
                math.hypot(q, u), rel=1e-15, abs=1e-300
            )


def test_a_planck_map_with_a_pixel_at_zero_kelvin_is_refused(tmp_path: Path) -> None:
    """The ``rime`` solver's T <= 0 rule, over the whole stored map."""
    maps = _cap_maps(NSIDE, polarized=False)
    # A pixel outside the cap, where the map is zero, is outside the Planck domain.
    request = _request(
        tmp_path,
        _sky(maps, conversion=BrightnessConversion.PLANCK),
        "healpix_map",
        polarized=False,
    )
    with pytest.raises(ValueError, match="brightness_conversion='planck'"):
        _native(request)


def test_nest_and_sparse_maps_give_the_ring_ledger_bit_for_bit(tmp_path: Path) -> None:
    """Canonical RING rows whatever the stored order; zero pixels have no row."""
    maps = _cap_maps(NSIDE, polarized=True)
    ring = _native(_request(tmp_path / "r", _sky(maps), "healpix_map", frame="ludwig3"))
    order = hp.nest2ring(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    nested = {key: value[:, order] for key, value in maps.items()}
    nest = _native(
        _request(
            tmp_path / "n",
            _sky(nested, ordering="nest"),
            "healpix_map",
            frame="ludwig3",
        )
    )
    stored = np.flatnonzero(maps["I"][0] != 0.0)[::-1]  # out of order on purpose
    sparse = _native(
        _request(
            tmp_path / "s",
            _sky(
                {key: value[:, stored] for key, value in maps.items()},
                hpx_inds=stored,
            ),
            "healpix_map",
            frame="ludwig3",
        )
    )
    for other in (nest, sparse):
        for left, right in zip(ring[:3], other[:3], strict=True):
            assert np.array_equal(left, right)
    assert ring[0].shape[0] == np.count_nonzero(maps["I"][0])


def _galactic_to_icrs_axes() -> np.ndarray:
    from astropy.coordinates import CartesianRepresentation, SkyCoord

    axes = SkyCoord(
        CartesianRepresentation(np.eye(3)[0], np.eye(3)[1], np.eye(3)[2]),
        frame="galactic",
    ).icrs.cartesian
    return np.asarray(axes.xyz.value, dtype=float)  # column k: image of axis k


def test_a_galactic_maps_qu_is_carried_into_the_frozen_cirs_basis(
    tmp_path: Path,
) -> None:
    """Galactic North/East pushed through Astropy into CIRS, by differences."""
    maps = _cap_maps(NSIDE, polarized=True, frame="galactic")
    request = _request(
        tmp_path, _sky(maps, frame="galactic"), "healpix_map", frame="ludwig3"
    )
    _cirs, stokes, icrs, frame = _native(request)
    rotation = _galactic_to_icrs_axes()
    active = np.flatnonzero(np.any(maps["I"] != 0.0, axis=0))
    theta, phi = hp.pix2ang(NSIDE, active)
    galactic = oracle.icrs_vectors(phi, 0.5 * np.pi - theta)
    north_g, east_g = oracle.north_east(galactic)
    vectors = galactic @ rotation.T
    north, east = north_g @ rotation.T, east_g @ rotation.T
    step = 1e-4

    def difference(direction: np.ndarray, size: float) -> np.ndarray:
        plus = oracle.astropy_cirs(
            frame, vectors * math.cos(size) + direction * math.sin(size)
        )
        minus = oracle.astropy_cirs(
            frame, vectors * math.cos(size) - direction * math.sin(size)
        )
        return (plus - minus) / (2.0 * math.sin(size))

    def image(direction: np.ndarray) -> np.ndarray:
        return (4.0 * difference(direction, step / 2) - difference(direction, step)) / 3

    north_image, east_image = image(north), image(east)
    centre = oracle.astropy_cirs(frame, vectors)
    cirs_north = oracle.unit(np.array([0.0, 0.0, 1.0]) - centre[:, 2:3] * centre)
    cirs_east = np.cross(cirs_north, centre)
    a = np.sum(north_image * cirs_north, -1)
    c = np.sum(north_image * cirs_east, -1)
    b = np.sum(east_image * cirs_north, -1)
    d = np.sum(east_image * cirs_east, -1)
    angle = np.arctan2(c - b, a + d)
    assert np.allclose(
        np.mod(icrs[:, 0], 2 * np.pi),
        np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), 2 * np.pi),
        atol=1e-12,
    )
    for channel, frequency in enumerate(FREQUENCIES):
        factor = _rayleigh_jeans(1.0, frequency, NSIDE)
        linear = (maps["Q"][channel, active] + 1j * maps["U"][channel, active]) * factor
        expected = linear * np.exp(2j * angle)
        got = stokes[:, channel, 1] + 1j * stokes[:, channel, 2]
        assert np.max(np.abs(got - expected)) < 5e-11 * np.max(np.abs(expected))
    # The basis rotation is not small: a missing Galactic leg would show.
    assert np.max(np.abs(angle)) > 0.5


# --- the harmonic cube against the independent direct sum ----------------------


def _pixel_sources(maps: dict[str, np.ndarray], frame: str) -> list[dict[str, Any]]:
    """The map's non-zero pixels as oracle point sources in the ICRS basis."""
    rotation = _galactic_to_icrs_axes()
    pixels = np.flatnonzero(np.any(np.stack(list(maps.values())) != 0.0, axis=(0, 1)))
    theta, phi = hp.pix2ang(NSIDE, pixels)
    vectors = oracle.icrs_vectors(phi, 0.5 * np.pi - theta)
    if frame == "galactic":
        # The Galactic-to-ICRS map is a rotation, so the basis angle is exact.
        north_g, _east_g = oracle.north_east(vectors)
        vectors = vectors @ rotation.T
        north_i, east_i = oracle.north_east(vectors)
        image = north_g @ rotation.T
        basis = np.arctan2(np.sum(image * east_i, -1), np.sum(image * north_i, -1))
    else:
        basis = np.zeros(pixels.size)
    sources = []
    for row, pixel in enumerate(pixels):
        stokes = np.zeros((len(FREQUENCIES), 4))
        for channel, frequency in enumerate(FREQUENCIES):
            factor = _rayleigh_jeans(1.0, frequency, NSIDE)
            values = [
                float(maps[key][channel, pixel]) * factor if key in maps else 0.0
                for key in "IQUV"
            ]
            linear = (values[1] + 1j * values[2]) * np.exp(2j * basis[row])
            stokes[channel] = (values[0], linear.real, linear.imag, values[3])
        sources.append(
            {
                "ra": float(np.arctan2(vectors[row, 1], vectors[row, 0])),
                "dec": float(np.arcsin(np.clip(vectors[row, 2], -1, 1))),
                "stokes": stokes,
                "gauss": None,
            }
        )
    return sources


@pytest.mark.parametrize(
    ("polarized", "frame"),
    [(False, "icrs"), (True, "icrs"), (True, "galactic")],
)
def test_the_healpix_harmonic_cube_matches_the_independent_direct_sum(
    tmp_path: Path, polarized: bool, frame: str
) -> None:
    maps = _cap_maps(NSIDE, polarized=polarized, frame=frame)
    request = _request(
        tmp_path,
        _sky(maps, frame=frame),
        "healpix_map",
        polarized=polarized,
        frame="ludwig3",
        samples=2 * HARMONIC_LMAX + 1,
    )
    cube, info = oracle.mmode_horizon_free_cube(
        request, lmax=HARMONIC_LMAX, nside=HARMONIC_NSIDE
    )
    expected = oracle.direct_oracle_cube(
        request,
        info["grid"],
        info["frame"],
        sources=_pixel_sources(maps, frame),
        receptor_frame="ludwig3",
    )
    assert oracle.relative(cube, expected) < HARMONIC_LIMIT


def test_a_hybrid_sky_is_the_point_cube_plus_the_map_cube(tmp_path: Path) -> None:
    """Point and pixel rows enter one sum; the oracle adds the two source sets."""
    maps = _cap_maps(NSIDE, polarized=True)
    points = solve_request(tmp_path / "q", frame="ludwig3").sky_model.point
    request = _request(
        tmp_path / "h",
        _sky(maps, point=points),
        "hybrid",
        frame="ludwig3",
        samples=2 * HARMONIC_LMAX + 1,
    )
    cube, info = oracle.mmode_horizon_free_cube(
        request, lmax=HARMONIC_LMAX, nside=HARMONIC_NSIDE
    )
    point_sources = oracle_sources()
    for source in point_sources:
        source["stokes"] = np.repeat(source["stokes"], len(FREQUENCIES), axis=0)
    expected = oracle.direct_oracle_cube(
        request,
        info["grid"],
        info["frame"],
        sources=point_sources + _pixel_sources(maps, "icrs"),
        receptor_frame="ludwig3",
    )
    assert oracle.relative(cube, expected) < HARMONIC_LIMIT


# --- the public path end to end ----------------------------------------------------


def _rime_exposure_average(request: Any, nodes: int = 8) -> np.ndarray:
    """The ``rime`` cube averaged over each m-mode exposure, Gauss-Legendre in UT1.

    ``rime`` samples instants and m-mode averages each exposure over its ERA
    top hat; ERA is linear in UT1, so Gauss-Legendre nodes in UT1 between the
    grid's own UT1 exposure edges give the same average from ``rime``.
    """
    from astropy.time import Time

    from radiosim.core.time_grid import build_mmode_observation_time_grid
    from radiosim.simulator.rime import RIMESimulator

    grid = request.era_grid
    lower1, lower2 = (np.asarray(v, dtype=float) for v in grid.lower_ut1_two_part)
    upper1, upper2 = (np.asarray(v, dtype=float) for v in grid.upper_ut1_two_part)
    x, w = np.polynomial.legendre.leggauss(nodes)
    width = (upper1 - lower1) + (upper2 - lower2)
    jd2 = (lower2[:, None] + width[:, None] * (0.5 * (x[None, :] + 1.0))).reshape(-1)
    utc = Time(np.repeat(lower1, nodes), jd2, format="jd", scale="ut1").utc
    samples = build_mmode_observation_time_grid(
        start_time_iso=grid.start_time_iso,
        utc_jd1=np.asarray(utc.jd1, dtype=float),
        utc_jd2=np.asarray(utc.jd2, dtype=float),
        integration_time_seconds=np.ones(jd2.size),
        duration_seconds=86164.0905,
        cadence_seconds=86164.0905 / jd2.size,
    )
    outcome = RIMESimulator().solve(
        dataclasses.replace(request, time_grid=samples, mmode=None, era_grid=None)
    )
    cube = np.asarray(outcome.receptor_visibilities)
    cube = cube.reshape(lower1.size, nodes, *cube.shape[1:])
    return np.einsum("g,tg...->t...", 0.5 * w, cube)


def test_a_public_healpix_run_differs_from_rime_by_the_recorded_deficit(
    tmp_path: Path,
) -> None:
    """A polarized Galactic NEST cap map through ``solve_mmode`` and the gate.

    At ``lmax = 16`` the harmonic cube carries the residual of the ``ludwig3``
    window, here 1.8e-4 of the largest visibility; every pixel stays up, so no
    horizon step enters it. The gate records that difference as its tier-2 deficit
    against the frozen Gauss-128 direct cube, and that cube agrees with ``rime`` to the frozen-frame
    floor, so the measured gap to ``rime`` must equal the recorded deficit to
    within that floor (triangle inequality). The record counts every stored
    pixel, as ``rime`` does.
    """
    from radiosim.core.mmode import solver

    maps = _cap_maps(NSIDE, polarized=True, frame="galactic")
    order = hp.nest2ring(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    nested = {key: value[:, order] for key, value in maps.items()}
    request = _request(
        tmp_path,
        _sky(nested, frame="galactic", ordering="nest"),
        "healpix_map",
        frame="ludwig3",
    )
    outcome = solver.solve_mmode(request)
    record = outcome.solver_record
    assert record.components == ("healpix",)
    assert record.component_element_counts == (hp.nside2npix(NSIDE),)
    assert record.execution_path == "polarized"
    assert record.direct_gate.pass_
    cube = np.asarray(outcome.receptor_visibilities)
    expected = _rime_exposure_average(request)
    scale = float(np.max(np.abs(expected)))
    assert scale > 0.1
    gap = float(np.max(np.abs(cube - expected)))
    assert abs(gap - record.direct_gate.deficit_max_jy) <= FRAME_FLOOR * scale
    assert gap < 3e-4 * scale


def test_a_public_hybrid_run_integrates_both_components(tmp_path: Path) -> None:
    """Point sources plus a scalar map through ``solve_mmode`` and the gate.

    The map is scaled to the point sources' brightness, so a run that left
    either component out of the production sum would differ from ``rime`` and
    from the gate's direct sums by a large part of the visibility. The harmonic
    test above builds its coefficients itself and cannot see that sum.
    """
    from radiosim.core.mmode import solver

    maps = {"I": _cap_maps(NSIDE, polarized=False)["I"] / 300.0}
    points = solve_request(tmp_path / "p", polarized=False).sky_model.point
    request = _request(
        tmp_path / "h", _sky(maps, point=points), "hybrid", polarized=False
    )
    outcome = solver.solve_mmode(request)
    record = outcome.solver_record
    assert record.components == ("point", "healpix")
    assert record.component_element_counts == (2, hp.nside2npix(NSIDE))
    assert record.direct_gate.pass_

    cube = np.asarray(outcome.receptor_visibilities)
    both = _rime_exposure_average(request)
    scale = float(np.max(np.abs(both)))
    gap = float(np.max(np.abs(cube - both)))
    assert abs(gap - record.direct_gate.deficit_max_jy) <= FRAME_FLOOR * scale
    # Each component alone is far from the cube: neither can be missing.
    for sky, representation in (
        (dataclasses.replace(request.sky_model, healpix=None), "point_sources"),
        (dataclasses.replace(request.sky_model, point=None), "healpix_map"),
    ):
        alone = _rime_exposure_average(
            dataclasses.replace(
                request,
                sky_model=sky,
                sky_representation=representation,
                source_arrays=(
                    sky.as_point_source_arrays() if sky.point is not None else None
                ),
            )
        )
        assert float(np.max(np.abs(cube - alone))) > 3.0 * gap
