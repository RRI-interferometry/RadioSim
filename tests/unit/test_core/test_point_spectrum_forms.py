"""Point-source spectrum forms of owner decisions D24 and D29 (addenda 3-5).

D24: a sampled ``PointSpectrum`` without Q/U (or V) whose source has a nonzero
reference Q/U (or V) needs the statement ``polarization_from_reference``; its
one value ``fractional`` keeps the reference polarized fraction and applies the
rotation measure. A rotation measure on a table that carries Q/U is refused,
and the export keeps the polarization (FINDINGS-medium #61).

D29: a piecewise power-law Stokes I spectrum (ordered breaks, one index per
segment, continuous at breaks, reference allowed on a break, optional validity
bounds), shared scaling of I, Q, U, V with the rotation measure applied after,
and an opt-in polarization table (linear interpolation) with a required
intrinsic-or-rotated declaration. The native skyh5 schema round-trips all of
it; exports that cannot hold it refuse; m-mode accepts it (its evaluation there
is checked in ``test_mmode_point_spectra.py``).

Every oracle below is a closed form evaluated with ``mpmath`` at 50 digits or
written out in the test, never a second call of the evaluator.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any

import mpmath as mp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyModel, materialize_healpix_model, write_bbs
from radiosim.core.sky.containers.point import (
    PointPiecewiseSpectrum,
    PointPolarization,
    PointPolarizationTable,
    PointSourceData,
    PointSpectrum,
)
from radiosim.core.sky.containers.spectral import (
    evaluate_point_flux_at_freq,
    piecewise_power_law_scale,
)
from radiosim.core.sky.io.serialization import load_skyh5, save_skyh5, to_pyradiosky

mp.mp.dps = 50
C = mp.mpf(299792458)
EPS = float(np.finfo(np.float64).eps)
PRECISION = PrecisionConfig.double()


def _oracle_scale(breaks, alphas, nu, ref) -> mp.mpf:
    """``prod_k (clip(nu) / clip(ref)) ** alpha_k`` over segments, at 50 digits."""
    edges = [mp.mpf(0), *(mp.mpf(float(b)) for b in breaks), mp.inf]
    out = mp.mpf(1)
    for k, alpha in enumerate(alphas):
        lo, hi = edges[k], edges[k + 1]
        x = min(max(mp.mpf(float(nu)), lo), hi)
        r = min(max(mp.mpf(float(ref)), lo), hi)
        out *= (x / r) ** mp.mpf(float(alpha))
    return out


def _phase_atol(linear: Any, rm: float, *wavelengths_squared: Any) -> float:
    """Float64 error of ``|P| exp(i 2 RM (l^2 - l0^2))``: each ``l^2`` carries a
    few ulp, so the phase error scales with ``RM * sum(l^2)``, not with the
    (possibly cancelled) phase itself."""
    span = 2 * abs(rm) * float(sum(wavelengths_squared))
    return 8 * EPS * float(abs(linear)) * max(1.0, span)


def _point(**changes: Any) -> PointSourceData:
    base: dict[str, Any] = {
        "ra_rad": np.array([0.1]),
        "dec_rad": np.array([-0.5]),
        "flux": np.array([2.0]),
        "spectral_index": np.array([0.0]),
        "stokes_q": np.array([0.2]),
        "stokes_u": np.array([0.1]),
        "stokes_v": np.array([0.05]),
        "ref_freq": np.array([150e6]),
    }
    base.update(changes)
    return PointSourceData(**base)


def _evaluate(point: PointSourceData, nu: float) -> np.ndarray:
    """The four Stokes values the solver path reads (as_source_arrays)."""
    arrays = point.as_source_arrays()
    return np.stack(
        evaluate_point_flux_at_freq(
            arrays["flux"],
            arrays["stokes_q"],
            arrays["stokes_u"],
            arrays["stokes_v"],
            arrays["spectral_index"],
            arrays["spectral_coeffs"],
            arrays["ref_freq"],
            arrays["rotation_measure"],
            arrays["per_channel_flux"],
            arrays["per_channel_stokes_q"],
            arrays["per_channel_stokes_u"],
            arrays["per_channel_stokes_v"],
            arrays["channel_frequencies"],
            nu,
            piecewise=arrays["piecewise"],
            polarization_table=arrays["polarization_table"],
        )
    )


TABLE_FREQS = np.array([100e6, 150e6, 200e6])
TABLE_I = np.array([[4.0], [2.0], [1.0]])
RM = 5.0


# =============================================================================
# D24: a sampled table that lacks Q/U or V
# =============================================================================


class TestSampledPolarizationStatement:
    def test_missing_columns_with_nonzero_reference_need_the_statement(self):
        with pytest.raises(ValueError, match="polarization_from_reference") as err:
            _point(spectrum=PointSpectrum(flux=TABLE_I, frequencies=TABLE_FREQS))
        assert "from_polarization_fractions" in str(err.value)

    def test_zero_reference_needs_and_refuses_the_statement(self):
        zeros = np.zeros(1)
        table = PointSpectrum(flux=TABLE_I, frequencies=TABLE_FREQS)
        kept = _point(stokes_q=zeros, stokes_u=zeros, stokes_v=zeros, spectrum=table)
        assert kept.spectrum is table
        stated = PointSpectrum(
            flux=TABLE_I,
            frequencies=TABLE_FREQS,
            polarization_from_reference="fractional",
        )
        with pytest.raises(ValueError, match="no source takes anything from it"):
            _point(stokes_q=zeros, stokes_u=zeros, stokes_v=zeros, spectrum=stated)

    def test_statement_refused_on_a_complete_table(self):
        with pytest.raises(ValueError, match="carries Q, U and V itself"):
            PointSpectrum(
                flux=TABLE_I,
                frequencies=TABLE_FREQS,
                stokes_q=TABLE_I * 0.1,
                stokes_u=TABLE_I * 0.1,
                stokes_v=TABLE_I * 0.1,
                polarization_from_reference="fractional",
            )

    def test_no_fixed_in_jansky_value(self):
        with pytest.raises(ValueError, match="'fractional' or None"):
            PointSpectrum(
                flux=TABLE_I,
                frequencies=TABLE_FREQS,
                polarization_from_reference="constant",
            )

    def test_fractional_follows_the_table_and_applies_the_rotation_measure(self):
        point = _point(
            spectrum=PointSpectrum(
                flux=TABLE_I,
                frequencies=TABLE_FREQS,
                polarization_from_reference="fractional",
            ),
            polarization=PointPolarization(rotation_measure=np.array([RM])),
        )
        for channel, nu in enumerate(TABLE_FREQS):
            fraction = mp.mpf(float(TABLE_I[channel, 0])) / 2
            phase = 2 * RM * ((C / mp.mpf(nu)) ** 2 - (C / mp.mpf(150e6)) ** 2)
            linear = (mp.mpf(0.2) + 1j * mp.mpf(0.1)) * fraction * mp.exp(1j * phase)
            got = _evaluate(point, float(nu))
            assert got[0, 0] == TABLE_I[channel, 0]
            atol = _phase_atol(linear, RM, (C / nu) ** 2, (C / 150e6) ** 2)
            assert abs(got[1, 0] - float(linear.real)) <= atol
            assert abs(got[2, 0] - float(linear.imag)) <= atol
            assert got[3, 0] == pytest.approx(float(0.05 * fraction), rel=4 * EPS)
            # The polarized fraction is constant, not 5.6 % -> 22 % as before.
            assert np.hypot(got[1, 0], got[2, 0]) / got[0, 0] == pytest.approx(
                np.hypot(0.2, 0.1) / 2.0, rel=8 * EPS
            )

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"ref_freq": np.array([140e6])}, "no table channel lies within 1 Hz"),
            ({"flux": np.array([2.5])}, "disagrees with the table value"),
            ({"ref_freq": np.array([0.0])}, "no positive reference frequency"),
        ],
    )
    def test_fractional_reference_rules(self, changes, message):
        stated = PointSpectrum(
            flux=TABLE_I,
            frequencies=TABLE_FREQS,
            polarization_from_reference="fractional",
        )
        with pytest.raises(ValueError, match=message):
            _point(spectrum=stated, **changes)

    def test_fractional_needs_a_positive_reference_stokes_i(self):
        stated = PointSpectrum(
            flux=np.array([[4.0], [0.0], [1.0]]),
            frequencies=TABLE_FREQS,
            polarization_from_reference="fractional",
        )
        with pytest.raises(ValueError, match="positive Stokes I"):
            _point(spectrum=stated, flux=np.array([0.0]))

    def test_rotation_measure_on_a_table_carrying_q_u_is_refused(self):
        table = PointSpectrum(
            flux=TABLE_I,
            frequencies=TABLE_FREQS,
            stokes_q=TABLE_I * 0.1,
            stokes_u=TABLE_I * 0.05,
            stokes_v=TABLE_I * 0.0,
        )
        with pytest.raises(ValueError, match="would rotate them twice"):
            _point(
                spectrum=table,
                polarization=PointPolarization(rotation_measure=np.array([RM])),
            )

    def test_helper_builds_explicit_tables_from_fractions(self):
        wavelength = 2.0
        spectrum = PointSpectrum.from_polarization_fractions(
            TABLE_I,
            TABLE_FREQS,
            fraction_q=np.array([0.1]),
            fraction_u=np.array([-0.05]),
            fraction_v=np.array([0.02]),
            rotation_measure=np.array([RM]),
            reference_wavelength_m=wavelength,
        )
        for channel, nu in enumerate(TABLE_FREQS):
            intensity = mp.mpf(float(TABLE_I[channel, 0]))
            phase = 2 * RM * ((C / mp.mpf(nu)) ** 2 - mp.mpf(wavelength) ** 2)
            linear = intensity * (mp.mpf(0.1) - 0.05j) * mp.exp(1j * phase)
            atol = _phase_atol(linear, RM, (C / nu) ** 2, wavelength**2)
            assert abs(spectrum.stokes_q[channel, 0] - float(linear.real)) <= atol
            assert abs(spectrum.stokes_u[channel, 0] - float(linear.imag)) <= atol
            assert spectrum.stokes_v[channel, 0] == pytest.approx(
                float(intensity * mp.mpf(0.02)), rel=2 * EPS
            )

    def test_masking_away_the_polarized_rows_drops_the_statement(self):
        stated = PointSpectrum(
            flux=np.hstack([TABLE_I, TABLE_I]),
            frequencies=TABLE_FREQS,
            polarization_from_reference="fractional",
        )
        point = _point(
            ra_rad=np.zeros(2),
            dec_rad=np.zeros(2),
            flux=np.array([2.0, 2.0]),
            spectral_index=np.zeros(2),
            stokes_q=np.array([0.2, 0.0]),
            stokes_u=np.array([0.1, 0.0]),
            stokes_v=np.array([0.0, 0.0]),
            ref_freq=np.full(2, 150e6),
            spectrum=stated,
        )
        kept = point.masked(np.array([False, True]))
        assert kept.spectrum is not None
        assert kept.spectrum.polarization_from_reference is None

    def test_export_keeps_the_polarization(self):
        """FINDINGS-medium #61: was exported as [I, 0, 0, 0]."""
        point = _point(
            spectrum=PointSpectrum(
                flux=TABLE_I,
                frequencies=TABLE_FREQS,
                polarization_from_reference="fractional",
            )
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exported = to_pyradiosky(SkyModel(point=point, precision=PRECISION))
        stokes = exported.stokes.to_value("Jy")[:, :, 0]
        fraction = TABLE_I[:, 0] / 2.0
        np.testing.assert_allclose(stokes[1], 0.2 * fraction, rtol=2 * EPS)
        np.testing.assert_allclose(stokes[2], 0.1 * fraction, rtol=2 * EPS)
        np.testing.assert_allclose(stokes[3], 0.05 * fraction, rtol=2 * EPS)

    def test_raw_sampled_arrays_no_longer_hold_q_u_v_fixed_in_jansky(self):
        with pytest.raises(ValueError, match="nonzero reference Q or U"):
            evaluate_point_flux_at_freq(
                np.array([2.0]),
                np.array([0.2]),
                np.array([0.1]),
                np.zeros(1),
                np.zeros(1),
                None,
                np.array([150e6]),
                None,
                TABLE_I,
                None,
                None,
                None,
                TABLE_FREQS,
                100e6,
            )


# =============================================================================
# D29: the piecewise power-law spectrum
# =============================================================================

BREAKS = [100e6, 300e6]
ALPHAS = [-0.5, -0.8, -1.2]


def _piecewise_point(**changes: Any) -> PointSourceData:
    block = PointPiecewiseSpectrum.from_rows([BREAKS], [ALPHAS])
    defaults: dict[str, Any] = {
        "spectral_index": np.array([-0.8]),
        "stokes_q": np.array([0.3]),
        "stokes_u": np.array([-0.2]),
        "stokes_v": np.array([0.05]),
        "piecewise": block,
    }
    defaults.update(changes)
    return _point(**defaults)


class TestPiecewisePowerLaw:
    def test_matches_the_closed_form_in_every_segment(self):
        rng = np.random.default_rng(65)
        worst = 0.0
        for _ in range(200):
            k = int(rng.integers(1, 5))
            breaks = np.sort(rng.uniform(50e6, 500e6, k))
            alphas = rng.uniform(-3.0, 2.0, k + 1)
            ref = float(rng.uniform(40e6, 600e6))
            for nu in (*rng.uniform(10e6, 2e9, 4), *breaks):
                got = piecewise_power_law_scale(
                    breaks[None, :], alphas[None, :], float(nu), np.array([ref])
                )[0]
                expected = _oracle_scale(breaks, alphas, nu, ref)
                worst = max(worst, float(abs(mp.mpf(got) - expected) / expected))
        assert worst <= 4 * EPS

    def test_inside_the_reference_segment_it_is_the_single_power_law(self):
        for nu in (120e6, 150e6, 299e6):
            got = piecewise_power_law_scale(
                np.array([BREAKS]), np.array([ALPHAS]), nu, np.array([150e6])
            )[0]
            assert got == (nu / 150e6) ** -0.8

    def test_continuous_at_every_break(self):
        rng = np.random.default_rng(2903)
        for _ in range(200):
            k = int(rng.integers(1, 5))
            breaks = np.sort(rng.uniform(50e6, 500e6, k))
            alphas = rng.uniform(-3.0, 2.0, k + 1)
            ref = float(rng.uniform(40e6, 600e6))

            def scale(nu, breaks=breaks, alphas=alphas, ref=ref):
                return piecewise_power_law_scale(
                    breaks[None, :], alphas[None, :], float(nu), np.array([ref])
                )[0]

            for b in breaks:
                at = scale(b)
                for side in (np.nextafter(b, 0.0), np.nextafter(b, np.inf)):
                    # One ulp of frequency moves S by |alpha| ulp; allow the
                    # step plus a few ulp of rounding, never a jump.
                    assert abs(scale(side) - at) <= (max(abs(alphas)) + 4) * EPS * at

    @pytest.mark.parametrize("nu", [80e6, 100e6, 150e6])
    def test_reference_on_a_break(self, nu):
        point = _piecewise_point(
            ref_freq=np.array([100e6]), spectral_index=np.array([-0.8])
        )
        got = _evaluate(point, nu)
        expected = 2 * _oracle_scale(BREAKS, ALPHAS, nu, 100e6)
        assert abs(got[0, 0] - float(expected)) <= 2 * EPS * float(expected)
        if nu == 100e6:
            assert got[0, 0] == 2.0

    def test_shared_scaling_then_rotation_measure(self):
        rm = np.array([3.0])
        point = _piecewise_point(polarization=PointPolarization(rotation_measure=rm))
        for nu in (60e6, 120e6, 250e6, 400e6, 900e6):
            scale = _oracle_scale(BREAKS, ALPHAS, nu, 150e6)
            phase = 2 * mp.mpf(3) * ((C / mp.mpf(nu)) ** 2 - (C / mp.mpf(150e6)) ** 2)
            linear = (mp.mpf(0.3) - 0.2j) * scale * mp.exp(1j * phase)
            got = _evaluate(point, nu)
            atol = _phase_atol(linear, 3.0, (C / nu) ** 2, (C / 150e6) ** 2)
            assert abs(got[1, 0] - float(linear.real)) <= atol
            assert abs(got[2, 0] - float(linear.imag)) <= atol
            assert abs(got[3, 0] - float(0.05 * scale)) <= 4 * EPS * float(0.05 * scale)

    def test_validity_bounds_raise_instead_of_extrapolating(self):
        block = PointPiecewiseSpectrum.from_rows(
            [BREAKS], [ALPHAS], lower_bound_hz=[50e6], upper_bound_hz=[1e9]
        )
        point = _piecewise_point(piecewise=block)
        assert np.isfinite(_evaluate(point, 50e6)).all()
        assert np.isfinite(_evaluate(point, 1e9)).all()
        for nu in (49e6, 1.1e9):
            with pytest.raises(ValueError, match="outside the validity"):
                _evaluate(point, nu)
        with pytest.raises(ValueError, match="outside the validity"):
            point.sampled_at(np.array([100e6, 2e9]))

    @pytest.mark.parametrize(
        ("rows", "message"),
        [
            (([[300e6, 100e6]], [ALPHAS]), "strictly increasing"),
            (([BREAKS], [[-0.5, -0.8]]), "one index per segment"),
            (([[-1.0, 300e6]], [ALPHAS]), "must be positive"),
        ],
    )
    def test_block_validation(self, rows, message):
        with pytest.raises(ValueError, match=message):
            PointPiecewiseSpectrum.from_rows(*rows)

    def test_breaks_must_lie_inside_the_bounds(self):
        with pytest.raises(ValueError, match="strictly inside"):
            PointPiecewiseSpectrum.from_rows(
                [BREAKS], [ALPHAS], lower_bound_hz=[100e6], upper_bound_hz=[1e9]
            )

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"spectral_index": np.array([-0.5])}, "segment holding its reference"),
            ({"ref_freq": np.array([0.0])}, "no positive reference frequency"),
            ({"spectral_coeffs": np.array([[-0.8, 0.1]])}, "higher-order"),
        ],
    )
    def test_source_rules(self, changes, message):
        with pytest.raises(ValueError, match=message):
            _piecewise_point(**changes)

    def test_reference_outside_the_bounds_is_refused(self):
        block = PointPiecewiseSpectrum.from_rows(
            [BREAKS], [ALPHAS], lower_bound_hz=[50e6], upper_bound_hz=[1e9]
        )
        with pytest.raises(ValueError, match="outside its validity bounds"):
            _piecewise_point(
                piecewise=block,
                ref_freq=np.array([1.2e9]),
                spectral_index=np.array([-1.2]),
            )

    def test_reanchoring_keeps_the_spectrum(self):
        sky = SkyModel(point=_piecewise_point(), precision=PRECISION)
        moved = sky.with_reference_frequency(400e6)
        assert moved.point is not None
        assert moved.point.spectral_index[0] == -1.2
        for nu in (60e6, 150e6, 500e6):
            expected = 2 * _oracle_scale(BREAKS, ALPHAS, nu, 150e6)
            got = _evaluate(moved.point, nu)[0, 0]
            assert abs(got - float(expected)) <= 8 * EPS * float(expected)

    def test_healpix_materialization_uses_the_piecewise_flux(self):
        from radiosim.core.sky.containers.constants import C_LIGHT, K_BOLTZMANN

        frequencies = np.array([80e6, 200e6, 500e6])
        sky = SkyModel(
            point=_piecewise_point(
                stokes_q=np.zeros(1), stokes_u=np.zeros(1), stokes_v=np.zeros(1)
            ),
            precision=PRECISION.model_copy(
                update={
                    "sky_model": PRECISION.sky_model.model_copy(
                        update={"healpix_maps": "float64"}
                    )
                }
            ),
        )
        healpix = materialize_healpix_model(sky, nside=4, frequencies=frequencies)
        assert healpix.healpix is not None
        omega = 4 * np.pi / (12 * 16)
        for channel, nu in enumerate(frequencies):
            flux = float(2 * _oracle_scale(BREAKS, ALPHAS, nu, 150e6))
            kelvin = flux * 1e-26 * C_LIGHT**2 / (2 * K_BOLTZMANN * nu**2 * omega)
            assert healpix.healpix.maps[channel].sum() == pytest.approx(
                kelvin, rel=1e-14
            )

    def test_concatenation_keeps_both_kinds_of_rows(self):
        from radiosim.core.sky import prepare_sky_model

        plain = SkyModel(
            point=_point(
                stokes_q=np.zeros(1), stokes_u=np.zeros(1), stokes_v=np.zeros(1)
            ),
            precision=PRECISION,
        )
        piecewise = SkyModel(point=_piecewise_point(), precision=PRECISION)
        combined = prepare_sky_model(
            [plain, piecewise],
            representation="point_sources",
            mixed_model_policy="allow",
        )
        assert combined.point is not None and combined.point.piecewise is not None
        assert combined.point.piecewise.piecewise_rows.tolist() == [False, True]
        got = _evaluate(combined.point, 400e6)[0]
        expected = 2 * _oracle_scale(BREAKS, ALPHAS, 400e6, 150e6)
        assert got[0] == 2.0
        assert abs(got[1] - float(expected)) <= 4 * EPS * float(expected)


# =============================================================================
# D29: the independent polarization table
# =============================================================================


def _table_point(declaration: str, *, rm: float = 0.0) -> PointSourceData:
    table = PointPolarizationTable.from_rows(
        [[100e6, 200e6, 400e6]],
        [[0.10, 0.30, -0.20]],
        [[0.00, 0.02, 0.10]],
        [[0.00, 0.05, 0.01]],
        [declaration],
    )
    zeros = np.zeros(1)
    return _point(
        stokes_q=zeros,
        stokes_u=zeros,
        stokes_v=zeros,
        spectral_index=np.array([-0.7]),
        polarization_table=table,
        polarization=(
            None if rm == 0.0 else PointPolarization(rotation_measure=np.array([rm]))
        ),
    )


class TestPolarizationTable:
    def test_linear_interpolation_and_exact_rows(self):
        point = _table_point("rotated")
        for nu, q, u, v in (
            (100e6, 0.10, 0.00, 0.00),
            (200e6, 0.30, 0.02, 0.05),
            (400e6, -0.20, 0.10, 0.01),
        ):
            got = _evaluate(point, nu)
            assert (got[1, 0], got[2, 0], got[3, 0]) == (q, u, v)
        t = mp.mpf(50e6) / mp.mpf(200e6)
        for column, (a, b) in (
            (1, (0.30, -0.20)),
            (2, (0.02, 0.10)),
            (3, (0.05, 0.01)),
        ):
            expected = (1 - t) * mp.mpf(a) + t * mp.mpf(b)
            got = _evaluate(point, 250e6)[column, 0]
            assert abs(got - float(expected)) <= 2 * EPS

    def test_stokes_i_keeps_its_own_spectrum(self):
        got = _evaluate(_table_point("rotated"), 300e6)[0, 0]
        assert got == 2.0 * (300e6 / 150e6) ** -0.7

    def test_rotated_table_passes_through_without_a_second_rotation(self):
        plain = _evaluate(_table_point("rotated"), 250e6)
        with_rm = _evaluate(_table_point("rotated", rm=40.0), 250e6)
        np.testing.assert_array_equal(with_rm, plain)

    def test_intrinsic_table_is_rotated_by_rm_lambda_squared(self):
        rm = 2.5
        got = _evaluate(_table_point("intrinsic", rm=rm), 200e6)
        phase = 2 * mp.mpf(rm) * (C / mp.mpf(200e6)) ** 2
        linear = (mp.mpf(0.30) + 1j * mp.mpf(0.02)) * mp.exp(1j * phase)
        atol = _phase_atol(linear, rm, (C / 200e6) ** 2)
        assert abs(got[1, 0] - float(linear.real)) <= atol
        assert abs(got[2, 0] - float(linear.imag)) <= atol
        assert got[3, 0] == 0.05

    def test_outside_the_table_raises(self):
        for nu in (99e6, 401e6):
            with pytest.raises(ValueError, match="not extrapolated"):
                _evaluate(_table_point("rotated"), nu)

    def test_declaration_is_required(self):
        with pytest.raises(ValueError, match="There is no default"):
            _table_point("")

    def test_reference_polarization_must_be_zero_on_a_table_row(self):
        table = _table_point("rotated").polarization_table
        with pytest.raises(ValueError, match="from the table alone"):
            _point(polarization_table=table, spectral_index=np.array([-0.7]))


# =============================================================================
# Storage, exports, solvers
# =============================================================================


def _full_point() -> PointSourceData:
    piecewise = PointPiecewiseSpectrum.from_rows(
        [BREAKS, []],
        [ALPHAS, []],
        lower_bound_hz=[50e6, np.nan],
        upper_bound_hz=[1e9, 600e6],
    )
    table = PointPolarizationTable.from_rows(
        [[], [60e6, 200e6, 400e6]],
        [[], [0.1, 0.3, -0.2]],
        [[], [0.0, 0.02, 0.1]],
        [[], [0.0, 0.05, 0.01]],
        ["", "intrinsic"],
    )
    return PointSourceData(
        ra_rad=np.array([0.1, 0.2]),
        dec_rad=np.array([-0.5, -0.4]),
        flux=np.array([2.0, 1.0]),
        spectral_index=np.array([-0.8, -0.7]),
        stokes_q=np.array([0.3, 0.0]),
        stokes_u=np.array([-0.2, 0.0]),
        stokes_v=np.array([0.05, 0.0]),
        ref_freq=np.array([150e6, 150e6]),
        piecewise=piecewise,
        polarization_table=table,
        polarization=PointPolarization(rotation_measure=np.array([3.0, 1.5])),
    )


class TestStorageAndExports:
    def test_native_skyh5_round_trip(self, tmp_path):
        point = _full_point()
        path = str(tmp_path / "piecewise.skyh5")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            save_skyh5(SkyModel(point=point, precision=PRECISION), path)
            loaded = load_skyh5(path, precision=PRECISION).point
        assert loaded is not None
        assert loaded.piecewise == point.piecewise
        assert loaded.polarization_table == point.polarization_table
        assert loaded.polarization_table is not None
        assert loaded.polarization_table.faraday_rotation.tolist() == ["", "intrinsic"]
        assert loaded.polarization == point.polarization
        for name in (
            "flux",
            "spectral_index",
            "stokes_q",
            "stokes_u",
            "stokes_v",
            "ref_freq",
        ):
            np.testing.assert_array_equal(getattr(loaded, name), getattr(point, name))
        for nu in (90e6, 150e6, 350e6):
            np.testing.assert_array_equal(_evaluate(loaded, nu), _evaluate(point, nu))

    def test_exports_that_cannot_hold_it_refuse(self, tmp_path):
        sky = SkyModel(point=_full_point(), precision=PRECISION)
        with pytest.raises(ValueError, match="cannot preserve a piecewise"):
            to_pyradiosky(sky)
        with pytest.raises(ValueError, match="cannot preserve a piecewise"):
            write_bbs(sky, tmp_path / "out.skymodel")
        table_only = _table_point("rotated")
        with pytest.raises(ValueError, match="polarization table"):
            to_pyradiosky(SkyModel(point=table_only, precision=PRECISION))

    def test_mmode_accepts_the_new_forms(self):
        """m-mode's public rule set no longer refuses them (queue row 103,
        stage B); it evaluates them with the same evaluator, checked in
        ``test_mmode_point_spectra.py``."""
        from radiosim.core.jones_terms import EMPTY_JONES_TERMS
        from radiosim.core.mmode import solver

        request = SimpleNamespace(
            sky_model=None,
            sky_representation="point_sources",
            source_arrays=_full_point().as_source_arrays(),
            jones=EMPTY_JONES_TERMS,
            beam_system=SimpleNamespace(
                state=SimpleNamespace(resolved=SimpleNamespace(assignments=()))
            ),
        )
        assert solver._rejects_public_capability(request) == []  # type: ignore[arg-type]  # pyright: ignore[reportPrivateUsage]


class TestDirectSumSolver:
    """The rime solver evaluates the same spectrum as the closed form."""

    def test_piecewise_and_table_visibilities_match_the_closed_form(self, tmp_path):
        from astropy import units as u
        from astropy.coordinates import EarthLocation
        from astropy.time import Time

        from radiosim.api import Simulator
        from radiosim.backends.numpy_backend import NumPyBackend
        from radiosim.core.instrument_adapters import SolverInstrumentView
        from radiosim.core.time_grid import build_observation_time_grid
        from radiosim.core.visibility import calculate_visibility
        from tests.fixtures.configs import valid_config_mapping

        location = EarthLocation.from_geodetic(
            21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m
        )
        obstime = Time("2025-01-01T00:00:00")
        grid = build_observation_time_grid(
            start_time=obstime.isot,
            duration_seconds=2.0,
            cadence_seconds=1.0,
            exposure_rule="full_cadence",
        )
        frequencies = np.array([90e6, 100e6, 200e6, 350e6])
        simulator = Simulator.from_mapping(
            valid_config_mapping(tmp_path), base_dir=tmp_path
        )
        simulator._ensure_instrument_state()  # pyright: ignore[reportPrivateUsage]
        simulator._ensure_receptor_set()  # pyright: ignore[reportPrivateUsage]
        simulator._ensure_beam_system()  # pyright: ignore[reportPrivateUsage]
        lst = obstime.sidereal_time("apparent", longitude=location.lon).rad
        point = _full_point()
        point = point._rebuilt(  # pyright: ignore[reportPrivateUsage]
            ra_rad=np.array([lst, lst + 0.01]), dec_rad=np.array([-0.536, -0.526])
        )

        # Closed-form Stokes at each channel, written out here.
        oracle_i = np.empty((frequencies.size, 2))
        oracle_q = np.empty_like(oracle_i)
        oracle_u = np.empty_like(oracle_i)
        oracle_v = np.empty_like(oracle_i)
        for c, nu in enumerate(frequencies):
            s = _oracle_scale(BREAKS, ALPHAS, nu, 150e6)
            phase = 2 * 3 * ((C / mp.mpf(nu)) ** 2 - (C / mp.mpf(150e6)) ** 2)
            linear = (mp.mpf(0.3) - 0.2j) * s * mp.exp(1j * phase)
            oracle_i[c, 0] = float(2 * s)
            oracle_q[c, 0], oracle_u[c, 0] = float(linear.real), float(linear.imag)
            oracle_v[c, 0] = float(0.05 * s)
            oracle_i[c, 1] = 1.0 * (nu / 150e6) ** -0.7
            freqs = [60e6, 200e6, 400e6]
            k = 0 if nu <= 200e6 else 1
            t = (nu - freqs[k]) / (freqs[k + 1] - freqs[k])
            rows = ([0.1, 0.3, -0.2], [0.0, 0.02, 0.1], [0.0, 0.05, 0.01])
            q, uu, v = ((1 - t) * r[k] + t * r[k + 1] for r in rows)
            chi = 2 * 1.5 * (299792458.0 / nu) ** 2
            oracle_q[c, 1] = q * np.cos(chi) - uu * np.sin(chi)
            oracle_u[c, 1] = q * np.sin(chi) + uu * np.cos(chi)
            oracle_v[c, 1] = v
        oracle = point._rebuilt(  # pyright: ignore[reportPrivateUsage]
            piecewise=None,
            polarization_table=None,
            polarization=None,
            spectrum=PointSpectrum(
                flux=oracle_i,
                frequencies=frequencies,
                stokes_q=oracle_q,
                stokes_u=oracle_u,
                stokes_v=oracle_v,
            ),
        )

        def solve(payload: PointSourceData) -> np.ndarray:
            return np.asarray(
                calculate_visibility(
                    instrument=SolverInstrumentView.from_state(
                        simulator._instrument_state  # pyright: ignore[reportPrivateUsage]
                    ),
                    beam_system=simulator.beam_system,
                    source_arrays=payload.as_source_arrays(),
                    location=location,
                    time_grid=grid,
                    frequencies=frequencies,
                    backend=NumPyBackend(),
                    receptors=simulator.receptors,
                )
            )

        got = solve(point)
        expected = solve(oracle)
        scale = np.max(np.abs(expected))
        assert scale > 0
        np.testing.assert_allclose(got, expected, rtol=0, atol=64 * EPS * scale)

        bounded = point._rebuilt(  # pyright: ignore[reportPrivateUsage]
            piecewise=PointPiecewiseSpectrum.from_rows(
                [BREAKS, []], [ALPHAS, []], upper_bound_hz=[320e6, np.nan]
            )
        )
        with pytest.raises(ValueError, match="outside the validity"):
            solve(bounded)


# =============================================================================
# Row M1: the kernel choice that execution_path reports
# =============================================================================


class TestPolarizedKernelChoice:
    """``point_sources_are_polarized`` is the solver's own kernel choice."""

    FREQUENCIES = np.array([150e6, 300e6])

    def _choice(self, point: PointSourceData) -> bool:
        from radiosim.core.visibility import point_sources_are_polarized

        return point_sources_are_polarized(point.as_source_arrays(), self.FREQUENCIES)

    def test_an_unpolarized_sky_takes_the_stokes_i_kernel(self):
        zeros = np.zeros(1)
        assert not self._choice(_point(stokes_q=zeros, stokes_u=zeros, stokes_v=zeros))

    @pytest.mark.parametrize("column", ["stokes_q", "stokes_u", "stokes_v"])
    def test_any_nonzero_column_takes_the_polarized_kernel(self, column):
        zeros = np.zeros(1)
        columns = {"stokes_q": zeros, "stokes_u": zeros, "stokes_v": zeros}
        columns[column] = np.array([0.01])
        assert self._choice(_point(**columns))

    def test_a_table_only_polarization_is_seen_after_tabulation(self):
        """The scalar columns are zero; only the tabulated channels carry Q, U, V,
        so a predicate on the untabulated columns would call this sky scalar."""
        point = _table_point("rotated")
        arrays = point.as_source_arrays()
        assert not any(
            np.any(arrays[name] != 0) for name in ("stokes_q", "stokes_u", "stokes_v")
        )
        assert self._choice(point)


def test_the_point_solver_keeps_its_pinned_earth_orientation_wrapper():
    """Row M1 put the kernel-choice predicate between the decorator and the
    solver, which moved the pinned-IERS wrapper onto the predicate and let the
    point solver read the installed table (1.6e-9 relative on a polarized
    workload under py312).  The wrapper belongs to the solver alone."""
    from radiosim.core import visibility

    assert hasattr(visibility._calculate_visibility, "__wrapped__")  # pyright: ignore[reportPrivateUsage]
    assert not hasattr(visibility.tabulated_point_sources_are_polarized, "__wrapped__")
    assert not hasattr(visibility.point_sources_are_polarized, "__wrapped__")
