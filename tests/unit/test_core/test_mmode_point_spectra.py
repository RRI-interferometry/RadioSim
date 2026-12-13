"""m-mode evaluates the direct solver's point spectra (D29 addenda 3 to 5).

Queue row 103, stage B: a piecewise power-law Stokes I spectrum, validity
bounds, the rotation measure and independent polarization tables reach the
m-mode solver through the one evaluator the ``rime`` solver uses
(:func:`~radiosim.core.sky.containers.spectral.evaluate_point_flux_at_freq`),
so the two solvers evaluate the same spectrum at every channel.

The checks here: the m-mode per-channel Stokes equal the ``rime`` solver's
per-channel tables bit for bit and a closed form written out with ``mpmath``;
the earlier power-law arithmetic is kept bit for bit; a table declared
``rotated`` passes through without a second rotation while an ``intrinsic``
one turns by ``RM * lambda**2``; a channel past a validity bound is refused;
and the horizon-free m-mode cube agrees with an independent direct sum to
machine precision, while the single power law or a doubly rotated table does
not.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyModel
from radiosim.core.sky.containers.point import (
    PointPiecewiseSpectrum,
    PointPolarization,
    PointPolarizationTable,
    PointSourceData,
)
from tests.support import mmode_oracle as oracle
from tests.unit.test_core.test_mmode_receptor_frames import (
    MACHINE_LIMIT,
    SHORT_DIPOLE,
    mmode_mapping,
)

mp.mp.dps = 50
EPS = float(np.finfo(np.float64).eps)
C = mp.mpf(299792458)

#: The simulated channels: 60 MHz is exactly on a break and is source A's
#: reference frequency, so the shared value of both segments is exercised.
CHANNELS = np.array([50e6, 60e6, 75e6, 90e6])
BREAKS = [60e6, 80e6]
ALPHAS = [-0.3, -0.9, -1.6]

#: name, RA, Dec (deg): circumpolar at latitude -30.7.
POSITIONS = (("A", 60.0, -75.0), ("B", 200.0, -62.0), ("C", 330.0, -70.0))

#: Source B's intrinsic table and source C's already-rotated one.
TABLE_B = ([45e6, 70e6, 95e6], [0.1, 0.3, -0.2], [0.0, 0.02, 0.1], [0.0, 0.05, 0.01])
TABLE_C = ([40e6, 100e6], [0.2, -0.1], [0.05, 0.15], [0.02, 0.0])
RM = (2.0, 1.5, 4.0)


def _point(*, rotation_measure: tuple[float, ...] = RM) -> PointSourceData:
    """Three sources: a piecewise one with bounds, an intrinsic table, a rotated one."""
    piecewise = PointPiecewiseSpectrum.from_rows(
        [BREAKS, [], []],
        [ALPHAS, [], []],
        lower_bound_hz=[45e6, np.nan, np.nan],
        upper_bound_hz=[95e6, np.nan, np.nan],
    )
    table = PointPolarizationTable.from_rows(
        [[], TABLE_B[0], TABLE_C[0]],
        [[], TABLE_B[1], TABLE_C[1]],
        [[], TABLE_B[2], TABLE_C[2]],
        [[], TABLE_B[3], TABLE_C[3]],
        ["", "intrinsic", "rotated"],
    )
    return PointSourceData(
        ra_rad=np.deg2rad([row[1] for row in POSITIONS]),
        dec_rad=np.deg2rad([row[2] for row in POSITIONS]),
        flux=np.array([2.0, 1.0, 1.5]),
        # On a break the reference segment is the one above: index -0.9.
        spectral_index=np.array([-0.9, -0.7, -0.5]),
        stokes_q=np.array([0.3, 0.0, 0.0]),
        stokes_u=np.array([-0.2, 0.0, 0.0]),
        stokes_v=np.array([0.05, 0.0, 0.0]),
        ref_freq=np.array([60e6, 70e6, 50e6]),
        piecewise=piecewise,
        polarization_table=table,
        polarization=PointPolarization(rotation_measure=np.array(rotation_measure)),
    )


def _scale(nu: float) -> mp.mpf:
    """Source A's piecewise ``S(nu) / S_ref`` at 50 digits, reference 60 MHz."""
    edges = [mp.mpf(0), *(mp.mpf(b) for b in BREAKS), mp.inf]
    out = mp.mpf(1)
    for k, alpha in enumerate(ALPHAS):
        x = min(max(mp.mpf(nu), edges[k]), edges[k + 1])
        r = min(max(mp.mpf(60e6), edges[k]), edges[k + 1])
        out *= (x / r) ** mp.mpf(alpha)
    return out


def _table(rows: tuple[list[float], ...], nu: float) -> tuple[float, float, float]:
    freqs = rows[0]
    k = max(i for i in range(len(freqs) - 1) if freqs[i] <= nu)
    t = (nu - freqs[k]) / (freqs[k + 1] - freqs[k])
    q, u, v = ((1 - t) * r[k] + t * r[k + 1] for r in rows[1:])
    return q, u, v


def closed_form(*, double_rotation: bool = False) -> np.ndarray:
    """Return ``(3, n_channel, 4)`` catalogue-basis Stokes, written out here.

    ``double_rotation`` turns source C's already-rotated table by its rotation
    measure once more: the error the declaration exists to prevent.
    """
    out = np.zeros((3, CHANNELS.size, 4))
    for c, nu in enumerate(CHANNELS):
        s = _scale(nu)
        phase = 2 * RM[0] * ((C / mp.mpf(nu)) ** 2 - (C / mp.mpf(60e6)) ** 2)
        linear = mp.mpc(0.3, -0.2) * s * mp.exp(1j * phase)
        out[0, c] = (float(2 * s), float(linear.real), float(linear.imag), 0.05 * s)
        q, u, v = _table(TABLE_B, nu)
        turned = mp.mpc(q, u) * mp.exp(2j * RM[1] * (C / mp.mpf(nu)) ** 2)
        i_b = float(mp.mpf(70e6) ** 0 * (mp.mpf(nu) / mp.mpf(70e6)) ** mp.mpf(-0.7))
        out[1, c] = (i_b, float(turned.real), float(turned.imag), v)
        q, u, v = _table(TABLE_C, nu)
        linear_c = mp.mpc(q, u)
        if double_rotation:
            linear_c *= mp.exp(2j * RM[2] * (C / mp.mpf(nu)) ** 2)
        i_c = float(1.5 * (mp.mpf(nu) / mp.mpf(50e6)) ** mp.mpf(-0.5))
        out[2, c] = (i_c, float(linear_c.real), float(linear_c.imag), v)
    return out


def _request(tmp_path: Path, point: PointSourceData, channels: np.ndarray) -> Any:
    """The short-dipole m-mode request of the stage A fixture with ``point``."""
    from radiosim import Simulator

    mapping = mmode_mapping(tmp_path, beams=SHORT_DIPOLE, samples=65)
    mapping["obs_frequency"] = {
        "mode": "explicit",
        "channel_frequencies_hz": [float(f) for f in channels],
        "channel_widths_hz": [1e6] * len(channels),
    }
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    request = simulator.build_solve_request()
    sky = SkyModel(
        point=point,
        reference_frequency=60e6,
        precision=PrecisionConfig.double(),
    )
    return dataclasses.replace(
        request, sky_model=sky, source_arrays=point.as_source_arrays()
    )


def test_mmode_evaluates_the_direct_solvers_spectrum_bit_for_bit() -> None:
    """The m-mode per-channel Stokes are the rime solver's per-channel tables."""
    from radiosim.core.mmode import solver
    from radiosim.core.sky.containers.spectral import tabulate_source_arrays

    arrays = _point().as_source_arrays()
    got = solver._point_stokes_per_channel(arrays, CHANNELS)  # pyright: ignore[reportPrivateUsage]
    tables = tabulate_source_arrays(arrays, CHANNELS)
    assert np.array_equal(tables["channel_frequencies"], CHANNELS)
    for index, name in enumerate(
        (
            "per_channel_flux",
            "per_channel_stokes_q",
            "per_channel_stokes_u",
            "per_channel_stokes_v",
        )
    ):
        assert np.array_equal(got[:, :, index], np.asarray(tables[name]).T)
    # Against the closed form: a few ulp, the phase error scaled by RM lambda^2.
    expected = closed_form()
    lam2 = (299792458.0 / CHANNELS.min()) ** 2
    tolerance = 32 * EPS * max(1.0, 2 * max(RM) * 2 * lam2) * np.max(np.abs(expected))
    assert np.max(np.abs(got - expected)) < tolerance


def test_power_law_rows_keep_the_earlier_mmode_arithmetic() -> None:
    """``flux * (nu / nu_ref) ** alpha``, Q/U/V the same or fixed in Jy, bit for bit."""
    from radiosim.core.mmode import solver

    rng = np.random.default_rng(103)
    n = 64
    fixed = rng.random(n) < 0.5
    point = PointSourceData(
        ra_rad=rng.uniform(0.0, 2 * math.pi, n),
        dec_rad=rng.uniform(-1.5, 1.5, n),
        flux=rng.uniform(0.1, 5.0, n),
        spectral_index=rng.uniform(-2.0, 1.0, n),
        stokes_q=rng.normal(0.0, 0.3, n),
        stokes_u=rng.normal(0.0, 0.3, n),
        stokes_v=rng.normal(0.0, 0.1, n),
        ref_freq=rng.uniform(40e6, 200e6, n),
        fixed_polarization_mask=fixed,
        polarization=PointPolarization(rotation_measure=np.zeros(n)),
    )
    got = solver._point_stokes_per_channel(point.as_source_arrays(), CHANNELS)  # pyright: ignore[reportPrivateUsage]
    shape = (CHANNELS[None, :] / point.ref_freq[:, None]) ** point.spectral_index[
        :, None
    ]
    polarized = np.where(fixed[:, None], 1.0, shape)
    expected = np.stack(
        (
            point.flux[:, None] * shape,
            point.stokes_q[:, None] * polarized,
            point.stokes_u[:, None] * polarized,
            point.stokes_v[:, None] * polarized,
        ),
        axis=-1,
    )
    assert np.array_equal(got.view(np.uint64), expected.view(np.uint64))


def test_a_rotated_table_passes_through_and_an_intrinsic_one_turns() -> None:
    from radiosim.core.mmode import solver

    turned = solver._point_stokes_per_channel(  # pyright: ignore[reportPrivateUsage]
        _point().as_source_arrays(), CHANNELS
    )
    still = solver._point_stokes_per_channel(  # pyright: ignore[reportPrivateUsage]
        _point(rotation_measure=(0.0, 0.0, 0.0)).as_source_arrays(), CHANNELS
    )
    # Source C's table is already rotated: its rotation measure changes nothing.
    assert np.array_equal(turned[2], still[2])
    # Source B's is intrinsic: Q + iU turns by 2 RM lambda^2 from zero wavelength.
    chi = 2 * RM[1] * (299792458.0 / CHANNELS) ** 2
    linear = (still[1, :, 1] + 1j * still[1, :, 2]) * np.exp(1j * chi)
    assert np.max(np.abs(turned[1, :, 1] + 1j * turned[1, :, 2] - linear)) < 1e-14
    assert np.max(np.abs(np.angle(np.exp(1j * chi)))) > 0.5


def test_a_channel_past_a_validity_bound_is_refused(tmp_path: Path) -> None:
    from radiosim.simulator import get_simulator

    request = _request(tmp_path, _point(), np.array([50e6, 100e6]))
    with pytest.raises(ValueError, match="outside the validity"):
        get_simulator("mmode").solve(request)


def test_the_piecewise_mmode_run_matches_the_independent_direct_sum(
    tmp_path: Path,
) -> None:
    """Horizon-free, lmax 32: the m-mode cube against a direct sum built from
    the closed-form Stokes; the single power law and a doubly rotated table
    both miss by far more.

    At lmax 24 the 75 and 90 MHz channels miss by 2.0e-12 and 9.4e-11 for
    every source alike, the harmonic truncation of the longer baselines in
    wavelengths; at lmax 32 every channel agrees to 1.1e-13 to 1.5e-13.
    """
    request = _request(tmp_path, _point(), CHANNELS)
    cube, info = oracle.mmode_horizon_free_cube(request, lmax=32, nside=16)

    def direct(stokes: np.ndarray) -> np.ndarray:
        sources = [
            {
                "ra": math.radians(ra),
                "dec": math.radians(dec),
                "stokes": stokes[index],
                "gauss": None,
            }
            for index, (_name, ra, dec) in enumerate(POSITIONS)
        ]
        return oracle.direct_oracle_cube(
            request,
            info["grid"],
            info["frame"],
            sources=sources,
            receptor_frame="celestial",
            beam_kind="dipole",
        )

    expected = closed_form()
    assert oracle.relative(cube, direct(expected)) < MACHINE_LIMIT
    # Source A as its reference segment's single power law instead.
    single = expected.copy()
    law = (CHANNELS / 60e6) ** -0.9
    single[0, :, 0] = 2.0 * law
    phase = 2 * RM[0] * ((299792458.0 / CHANNELS) ** 2 - (299792458.0 / 60e6) ** 2)
    single[0, :, 1] = np.real((0.3 - 0.2j) * law * np.exp(1j * phase))
    single[0, :, 2] = np.imag((0.3 - 0.2j) * law * np.exp(1j * phase))
    single[0, :, 3] = 0.05 * law
    assert oracle.relative(cube, direct(single)) > 1e-3
    assert oracle.relative(cube, direct(closed_form(double_rotation=True))) > 1e-3
