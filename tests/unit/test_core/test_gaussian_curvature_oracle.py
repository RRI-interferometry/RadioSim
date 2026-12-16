"""Gaussian sources in ``rime`` against a direct sum over the sky (cmp-test-1).

The oracle shares no code with the solver.  It samples the Gaussian brightness
on the sphere with a Gauss-Hermite rule (offsets taken along great circles
from the centre with astropy's ``spherical_offsets_by``), moves every sample to
a pressure-zero ``AltAz`` frame with astropy, and sums
``exp(-2 pi i (u l + v m + w (n - 1)))`` over the samples with the full,
unlinearized direction cosines of each sample.  Baselines are the layout's
``x_q - x_p`` in local ENU (``docs/user_guide/configuration_support.rst``), and
an unpolarized source of flux ``S`` gives ``V_XX = S / 2`` per unit Jones.

Two oracles are formed from the same samples:

* ``exact``: the sum above.  It contains the sky-curvature phase, the term
  ``-pi w_s |delta|^2`` (``w_s`` the baseline's component along the source
  direction) that a flat Fourier envelope leaves out.
* ``linear``: the same sum with each sample direction replaced by the
  first-order Taylor expansion of the ICRS-to-AltAz map about the centre,
  ``s0 + J delta`` (``J`` from central differences of the astropy transform).
  This is the documented local small-source model of
  ``docs/user_guide/sky_models.rst`` ("local small-source approximation"),
  evaluated by quadrature instead of by a closed-form envelope.

The solver matches ``linear`` to round-off, which shows the oracle's geometry,
sign and normalization are right; ``exact`` differs from both by the
curvature phase, about 1e-4 per unit ``V_XX`` here, so the comparison with
``exact`` is sensitive to it.  The rime solver does not yet carry that phase
(cmp-design-1, queue row 88), so the ``exact`` comparison is a strict xfail
until a sphere-exact Gaussian exists.

The oracle's frames use the solver's own Earth-orientation table
(``pinned_earth_orientation``).  Astropy's default replaces the measured rows of
that table by IERS-B; with ``astropy-iers-data`` 0.2026.7.13 the two differ by
19 microarcseconds of polar motion at this epoch, which is 5e-7 rad of fringe
phase on the 8 km baseline and not what these tests measure.

The beam is replaced by the identity so the comparison isolates the source
morphology from the (centre-evaluated) Jones response, as in
``test_gaussian_morphology.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers

from radiosim import Simulator
from radiosim.core.beam import BeamSystem
from radiosim.core.iers import pinned_earth_orientation
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from tests.fixtures.configs import valid_config_mapping

SPEED_OF_LIGHT_M_S = 299792458.0
LOCATION = EarthLocation.from_geodetic(21.4283 * u.deg, -30.72152 * u.deg, 1073 * u.m)
#: ENU antenna positions in metres; 8 km east and a baseline with a large
#: vertical component make ``w_s`` large, which is what curvature scales with.
ANTENNAS_ENU_M = np.array([[0.0, 0.0, 0.0], [8000.0, 0.0, 0.0], [0.0, 3000.0, 2500.0]])
FREQUENCIES_HZ = np.array([100e6, 160e6])
START = "2025-01-01T00:00:00"
#: Gauss-Hermite order per axis.  Orders 40 and 64 agree to 2e-16 on these
#: sources (measured); 48 is used.
ORDER = 48

#: Measured 2026-12-11: |solver - linear| = 9.5e-11 (150x60) and 1.20e-10
#: (75x30) (the central-difference Jacobian with step 1e-6 rad carries a
#: relative cancellation error near 1e-10).  The tolerance is about eight
#: times the larger one.
LINEAR_ATOL = 1e-9
#: The exact comparison is limited by how a "Gaussian on the sphere" is
#: parametrized, not by quadrature: great-circle offsets and gnomonic offsets
#: give sums that differ by at most 5.8e-9 here (measured).  The tolerance is
#: about 17 times that.
EXACT_ATOL = 1e-7
#: The curvature effect |exact - linear| measured on the large case: 1.02e-4
#: (150" x 60" at 25 deg elevation) and 3.78e-5 on the smaller one.  The
#: sensitivity check requires it to exceed the exact tolerance a hundredfold.
CASES = [
    # elevation, azimuth, major ", minor ", pa deg
    (25.0, 80.0, 150.0, 60.0, 30.0),
    (25.0, 80.0, 75.0, 30.0, 30.0),
]
#: Measured max |rime - exact| per (major, minor); the xfail below accepts only
#: a residual within 2 per cent of it.
CURVATURE_GAP = {(150.0, 60.0): 1.0178e-4, (75.0, 30.0): 3.7835e-5}


class CurvaturePhaseGap(Exception):
    """rime's residual against the sphere is the known missing curvature phase."""


@pytest.fixture(autouse=True)
def unit_beam(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate source morphology from spatial variation of the Jones response."""
    monkeypatch.setattr(
        BeamSystem,
        "evaluate_jones",
        lambda self, antenna, **kw: np.broadcast_to(
            np.eye(2), (len(kw["altitude_rad"]), 2, 2)
        ),
    )


def _sky(centre: SkyCoord, **kwargs: np.ndarray):
    return create_from_arrays(
        np.atleast_1d(centre.ra.rad),
        np.atleast_1d(centre.dec.rad),
        np.array([1.0]),
        spectral_index=np.zeros(1),
        reference_frequency=100e6,
        precision=PrecisionConfig.double(),
        **kwargs,
    )


def _run(root: Path, sky, monkeypatch: pytest.MonkeyPatch):
    root.mkdir()
    mapping = valid_config_mapping(
        root,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": FREQUENCIES_HZ.tolist(),
            "channel_widths_hz": [1e6, 1e6],
        },
        execution={
            "backend": "numpy",
            "sky_loading": {"executor": "thread", "max_workers": 1},
        },
        obs_time={
            "start_time": START,
            "duration_seconds": 2400,
            "time_step_seconds": 1200,
            "exposure_rule": "full_cadence",
        },
    )
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n"
        + "".join(
            f"ANT{i} {i} 0 {float(e)!r} {float(n)!r} {float(z)!r} 14\n"
            for i, (e, n, z) in enumerate(ANTENNAS_ENU_M)
        )
    )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    with iers.conf.set_temp("auto_download", False):
        return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def _centre(elevation: float, azimuth: float) -> SkyCoord:
    with pinned_earth_orientation():
        return SkyCoord(
            alt=elevation * u.deg,
            az=azimuth * u.deg,
            frame=AltAz(obstime=Time(START), location=LOCATION, pressure=0 * u.hPa),
        ).icrs


def _enu_unit_vectors(coords: SkyCoord) -> np.ndarray:
    alt, az = coords.alt.rad, coords.az.rad
    return np.stack(
        [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)], axis=-1
    )


def _oracle(
    centre: SkyCoord,
    major: float,
    minor: float,
    pa: float,
    times: Time,
    *,
    model: str,
) -> np.ndarray:
    """Return ``V_XX`` with shape ``(time, baseline, frequency)``.

    ``model`` is ``"exact"`` (true sample directions) or ``"linear"`` (the
    first-order map ``s0 + J delta``).  A zero-size source is a delta.
    """
    if major == 0.0:
        nodes, weights = np.zeros(1), np.full(1, np.sqrt(np.pi))
    else:
        nodes, weights = np.polynomial.hermite.hermgauss(ORDER)
    sigma = np.deg2rad(np.array([major, minor]) / 3600.0) / (
        2.0 * np.sqrt(2.0 * np.log(2.0))
    )
    along_major, along_minor = np.meshgrid(
        np.sqrt(2.0) * sigma[0] * nodes, np.sqrt(2.0) * sigma[1] * nodes, indexing="ij"
    )
    sample_weight = (weights[:, None] * weights[None, :] / np.pi).ravel()
    angle = np.deg2rad(pa)
    # Position angle east of north: the major axis points along (sin pa, cos pa).
    east = (along_major * np.sin(angle) + along_minor * np.cos(angle)).ravel()
    north = (along_major * np.cos(angle) - along_minor * np.sin(angle)).ravel()
    samples = centre.spherical_offsets_by(east * u.rad, north * u.rad)
    pairs = [(p, q) for p in range(3) for q in range(p, 3)]
    out = np.zeros((len(times), len(pairs), len(FREQUENCIES_HZ)), dtype=complex)
    for t_index, when in enumerate(times):
        with pinned_earth_orientation():
            frame = AltAz(obstime=when, location=LOCATION, pressure=0 * u.hPa)
            s0 = _enu_unit_vectors(centre.transform_to(frame))
            if model == "exact":
                directions = _enu_unit_vectors(samples.transform_to(frame))
            else:
                step = 1e-6
                columns = []
                for d_east, d_north in ((step, 0.0), (0.0, step)):
                    pair = centre.spherical_offsets_by(
                        np.array([d_east, -d_east]) * u.rad,
                        np.array([d_north, -d_north]) * u.rad,
                    )
                    ends = _enu_unit_vectors(pair.transform_to(frame))
                    columns.append((ends[0] - ends[1]) / (2.0 * step))
                directions = (
                    s0 + np.outer(east, columns[0]) + np.outer(north, columns[1])
                )
        for b_index, (p, q) in enumerate(pairs):
            baseline = ANTENNAS_ENU_M[q] - ANTENNAS_ENU_M[p]
            for f_index, frequency in enumerate(FREQUENCIES_HZ):
                wavelength = SPEED_OF_LIGHT_M_S / frequency
                path = (directions @ baseline - baseline[2]) / wavelength
                out[t_index, b_index, f_index] = 0.5 * np.sum(
                    sample_weight * np.exp(-2j * np.pi * path)
                )
    return out


def _solve(tmp_path, monkeypatch, case):
    elevation, azimuth, major, minor, pa = case
    centre = _centre(elevation, azimuth)
    result = _run(
        tmp_path / "gaussian",
        _sky(
            centre,
            major_arcsec=np.array([major]),
            minor_arcsec=np.array([minor]),
            pa_deg=np.array([pa]),
        ),
        monkeypatch,
    )
    times = result.time_grid.as_astropy()
    return centre, times, np.asarray(result.visibilities)[..., 0]


def test_point_source_matches_the_direct_sum_oracle(tmp_path, monkeypatch):
    """The oracle's geometry, sign and 1/2 normalization, on a delta source."""
    centre = _centre(25.0, 80.0)
    result = _run(tmp_path / "point", _sky(centre), monkeypatch)
    solved = np.asarray(result.visibilities)[..., 0]
    oracle = _oracle(
        centre, 0.0, 0.0, 0.0, result.time_grid.as_astropy(), model="exact"
    )
    # Measured 3.6e-12: float64 rounding of a phase of up to 2 pi * 4.3e3 turns.
    np.testing.assert_allclose(solved, oracle, rtol=0, atol=1e-10)


@pytest.mark.parametrize("case", CASES, ids=["150x60", "75x30"])
def test_gaussian_matches_the_linearized_sky_sum(tmp_path, monkeypatch, case):
    """rime's envelope is the documented first-order model, to round-off."""
    centre, times, solved = _solve(tmp_path, monkeypatch, case)
    _, _, major, minor, pa = case
    linear = _oracle(centre, major, minor, pa, times, model="linear")
    exact = _oracle(centre, major, minor, pa, times, model="exact")
    np.testing.assert_allclose(solved, linear, rtol=0, atol=LINEAR_ATOL)
    # Sensitivity: the curvature phase the linear model drops is resolved
    # by the exact comparison below.
    assert np.max(np.abs(exact - linear)) > 100 * EXACT_ATOL
    # The source is resolved (not a trivially flat envelope).
    assert np.min(np.abs(solved[:, [1, 2, 4]])) < 0.9 * 0.5


@pytest.mark.xfail(
    strict=True,
    raises=CurvaturePhaseGap,
    reason=(
        "cmp-design-1 / queue row 88: rime applies a flat tangent-plane "
        "Gaussian envelope with no sky-curvature phase "
        "(src/radiosim/core/visibility.py:1084-1093); measured "
        "max |rime - exact sphere sum| = 1.018e-4 (150x60 arcsec) and "
        "3.78e-5 (75x30 arcsec) in V_XX of a 1 Jy source, against a "
        "tolerance of 1e-7.  When row 88 lands, "
        "test_gaussian_matches_the_linearized_sky_sum retires: it pins the "
        "first-order model the fix replaces"
    ),
)
@pytest.mark.parametrize("case", CASES, ids=["150x60", "75x30"])
def test_gaussian_matches_the_exact_sky_sum(tmp_path, monkeypatch, case):
    """The curved-sky integral, including ``w (n - 1)`` at every sample.

    Passes inside ``EXACT_ATOL``, raises ``CurvaturePhaseGap`` at the measured
    gap, and fails outright on any other residual.
    """
    centre, times, solved = _solve(tmp_path, monkeypatch, case)
    _, _, major, minor, pa = case
    exact = _oracle(centre, major, minor, pa, times, model="exact")
    residual = float(np.max(np.abs(solved - exact)))
    if residual <= EXACT_ATOL:
        return
    gap = CURVATURE_GAP[(major, minor)]
    assert abs(residual - gap) <= 0.02 * gap, residual
    raise CurvaturePhaseGap(f"max |rime - exact| = {residual:.4e}")
