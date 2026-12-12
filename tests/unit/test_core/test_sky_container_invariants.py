"""Regression tests for container invariants hardened in the 2026-06 audit.

Covers: array immutability (the copy-on-write contract), boolean-mask
validation on ``masked()`` entry points, ``nside`` legality, ``hpx_inds``
uniqueness, and point-array ndim enforcement.
"""

import healpy as hp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    PointSourceData,
    SkyRegion,
    create_from_arrays,
)
from radiosim.core.sky.containers.point import (
    PointMorphology,
    PointPolarization,
    PointSpectrum,
    empty_source_arrays,
)


@pytest.fixture
def precision():
    return PrecisionConfig.double()


def _point(n=4, precision=None):
    return create_from_arrays(
        ra_rad=np.linspace(0.0, 1.0, n),
        dec_rad=np.linspace(-0.5, 0.5, n),
        flux=np.linspace(1.0, 4.0, n),
        spectral_index=np.full(n, -0.7),
        stokes_q=np.zeros(n),
        stokes_u=np.zeros(n),
        stokes_v=np.zeros(n),
        reference_frequency=100e6,
        precision=precision,
    )


def _healpix(nside=8, n_freq=2, precision=None):
    npix = hp.nside2npix(nside)
    return HealpixData(
        maps=np.ones((n_freq, npix), dtype=np.float64),
        nside=nside,
        frequencies=np.array([100e6, 101e6][:n_freq], dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Immutability (copy-on-write contract)
# ---------------------------------------------------------------------------


class TestArraysAreReadOnly:
    def test_point_arrays_are_frozen(self, precision):
        sky = _point(precision=precision)
        assert sky.point.flux.flags.writeable is False
        assert sky.point.ra_rad.flags.writeable is False
        with pytest.raises(ValueError):
            sky.point.flux[0] = 999.0

    def test_healpix_maps_are_frozen(self):
        hpx = _healpix()
        assert hpx.maps.flags.writeable is False
        with pytest.raises(ValueError):
            hpx.maps[0, 0] = 5.0

    def test_caller_array_cannot_corrupt_model_after_construction(self, precision):
        arr = np.array([1.0, 2.0, 3.0, 4.0])
        sky = create_from_arrays(
            ra_rad=arr,
            dec_rad=np.zeros(4),
            flux=np.ones(4),
            spectral_index=np.full(4, -0.7),
            stokes_q=np.zeros(4),
            stokes_u=np.zeros(4),
            stokes_v=np.zeros(4),
            reference_frequency=100e6,
            precision=precision,
        )
        # The stored array is read-only; attempting to mutate the shared
        # buffer raises rather than silently corrupting the "frozen" model.
        with pytest.raises(ValueError):
            sky.point.ra_rad[0] = -1.0


# ---------------------------------------------------------------------------
# Mask validation on masked() entry points
# ---------------------------------------------------------------------------


class TestMaskValidation:
    def test_boolean_mask_works(self, precision):
        sky = _point(n=4, precision=precision)
        out = sky.point.masked(np.array([True, False, True, False]))
        assert out.n_sources == 2

    def test_integer_mask_rejected(self, precision):
        sky = _point(n=4, precision=precision)
        with pytest.raises(ValueError, match="boolean"):
            sky.point.masked(np.array([0, 2]))

    def test_wrong_length_mask_rejected(self, precision):
        sky = _point(n=4, precision=precision)
        with pytest.raises(ValueError, match="shape"):
            sky.point.masked(np.array([True, False]))


# ---------------------------------------------------------------------------
# HealpixData validators
# ---------------------------------------------------------------------------


class TestHealpixValidators:
    def test_invalid_nside_rejected(self):
        with pytest.raises(ValueError, match="NSIDE"):
            HealpixData(
                maps=np.ones((1, 100), dtype=np.float64),
                nside=100,  # not a power of two
                frequencies=np.array([100e6]),
            )

    def test_duplicate_hpx_inds_rejected(self):
        with pytest.raises(ValueError, match="unique"):
            HealpixData(
                maps=np.ones((1, 3), dtype=np.float64),
                nside=8,
                frequencies=np.array([100e6]),
                hpx_inds=np.array([0, 0, 1]),
            )

    def test_non_finite_frequencies_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            HealpixData(
                maps=np.ones((1, hp.nside2npix(8)), dtype=np.float64),
                nside=8,
                frequencies=np.array([np.inf]),
            )

    def test_nest_ordering_round_trips_pixel_coords(self):
        # A NEST-ordered map must report pixel coords using NEST geometry.
        nside = 8
        npix = hp.nside2npix(nside)
        hpx = HealpixData(
            maps=np.ones((1, npix), dtype=np.float64),
            nside=nside,
            frequencies=np.array([100e6]),
            ordering="nest",
        )
        coords = hpx.pixel_coords
        # Expected RING-vs-NEST distinction: pix 1 has different coordinates.
        theta_nest, phi_nest = hp.pix2ang(nside, np.arange(npix), nest=True)
        np.testing.assert_allclose(coords.ra.rad, phi_nest, atol=1e-12)

    def test_ring_and_nest_twins_materialize_to_same_sky(self):
        # Build a RING map, reorder a copy to NEST; materializing point sources
        # from each must yield the same set of (ra, dec, flux) — i.e. NEST is
        # honored end-to-end, not silently read as RING.
        from radiosim.core.sky import materialize_point_sources_model
        from radiosim.core.sky.containers.model import SkyModel

        nside = 8
        npix = hp.nside2npix(nside)
        rng = np.random.default_rng(0)
        ring_maps = np.zeros((1, npix), dtype=np.float64)
        hot = rng.choice(npix, size=12, replace=False)
        ring_maps[0, hot] = 50.0  # Kelvin
        prec = PrecisionConfig.double()

        def _materialize(hpx):
            sky = SkyModel(healpix=hpx, reference_frequency=100e6, precision=prec)
            pt = materialize_point_sources_model(sky, frequency=100e6, lossy=True)
            order = np.argsort(pt.point.ra_rad)
            return (
                pt.point.ra_rad[order],
                pt.point.dec_rad[order],
                pt.point.flux[order],
            )

        ring = HealpixData(maps=ring_maps, nside=nside, frequencies=np.array([100e6]))
        nest = ring.reordered("nest")
        assert nest.ordering == "nest"

        ra_r, dec_r, flux_r = _materialize(ring)
        ra_n, dec_n, flux_n = _materialize(nest)
        np.testing.assert_allclose(ra_r, ra_n, atol=1e-9)
        np.testing.assert_allclose(dec_r, dec_n, atol=1e-9)
        np.testing.assert_allclose(flux_r, flux_n, rtol=1e-6)


# ---------------------------------------------------------------------------
# Point-array ndim enforcement
# ---------------------------------------------------------------------------


class TestReferenceFrequencyReanchor:
    @staticmethod
    def _polarized_power_law(precision, rotation_measure):
        return create_from_arrays(
            ra_rad=np.array([0.2, 0.8, 1.4]),
            dec_rad=np.array([-0.5, 0.1, 0.7]),
            flux=np.array([10.0, 12.0, 8.0]),
            spectral_index=np.array([-0.7, 0.0, 0.4]),
            stokes_q=np.array([1.0, -0.2, 0.3]),
            stokes_u=np.array([0.4, 0.6, -0.5]),
            stokes_v=np.array([0.2, -0.1, 0.05]),
            rotation_measure=rotation_measure,
            ref_freq=np.array([100e6, 130e6, 180e6]),
            reference_frequency=100e6,
            precision=precision,
        )

    @staticmethod
    def _evaluate(sky, frequency):
        from radiosim.core.sky.containers.spectral import evaluate_point_flux_at_freq

        arrays = sky.as_point_source_arrays()
        return np.stack(
            evaluate_point_flux_at_freq(
                stokes_i=arrays["flux"],
                stokes_q=arrays["stokes_q"],
                stokes_u=arrays["stokes_u"],
                stokes_v=arrays["stokes_v"],
                spectral_index=arrays["spectral_index"],
                spectral_coeffs=arrays["spectral_coeffs"],
                ref_freq=arrays["ref_freq"],
                rotation_measure=arrays["rotation_measure"],
                per_channel_flux=arrays["per_channel_flux"],
                per_channel_stokes_q=arrays["per_channel_stokes_q"],
                per_channel_stokes_u=arrays["per_channel_stokes_u"],
                per_channel_stokes_v=arrays["per_channel_stokes_v"],
                channel_frequencies=arrays["channel_frequencies"],
                freq=frequency,
            )
        )

    @staticmethod
    def _analytic_stokes(sky, frequency):
        """Independent complex-polarization law at each source's own anchor."""
        arrays = sky.as_point_source_arrays()
        reference = np.asarray(arrays["ref_freq"], dtype=np.float64)
        scale = (frequency / reference) ** np.asarray(
            arrays["spectral_index"], dtype=np.float64
        )
        rm = arrays["rotation_measure"]
        rm = (
            np.zeros(reference.size) if rm is None else np.asarray(rm, dtype=np.float64)
        )
        polarization = (
            np.asarray(arrays["stokes_q"], dtype=np.float64)
            + 1j * np.asarray(arrays["stokes_u"], dtype=np.float64)
        ) * scale
        polarization *= np.exp(
            2j * rm * 299792458.0**2 * (frequency**-2 - reference**-2)
        )
        return np.stack(
            (
                arrays["flux"] * scale,
                polarization.real,
                polarization.imag,
                arrays["stokes_v"] * scale,
            )
        )

    @pytest.mark.parametrize("new_reference", [85e6, 200e6])
    @pytest.mark.parametrize(
        "rotation_measure",
        [None, np.zeros(3), np.array([1.0, -0.35, 0.0])],
        ids=["no_rm", "zero_rm", "mixed_signed_rm"],
    )
    def test_reanchor_preserves_polarized_power_law_at_every_frequency(
        self, precision, new_reference, rotation_measure
    ):
        sky = self._polarized_power_law(precision, rotation_measure)
        original = {
            name: np.array(getattr(sky.point, name), copy=True)
            for name in (
                "flux",
                "stokes_q",
                "stokes_u",
                "stokes_v",
                "ref_freq",
                "spectral_index",
            )
        }
        out = sky.with_reference_frequency(new_reference)

        for frequency in (70e6, 100e6, 150e6, 240e6, new_reference):
            expected = self._analytic_stokes(sky, frequency)
            np.testing.assert_allclose(
                self._evaluate(sky, frequency), expected, rtol=2e-13, atol=2e-13
            )
            np.testing.assert_allclose(
                self._evaluate(out, frequency), expected, rtol=2e-13, atol=2e-13
            )

        reference_stokes = self._analytic_stokes(sky, new_reference)
        np.testing.assert_allclose(
            out.point.stokes_q + 1j * out.point.stokes_u,
            reference_stokes[1] + 1j * reference_stokes[2],
            rtol=2e-13,
            atol=2e-13,
        )
        np.testing.assert_array_equal(out.point.ref_freq, np.full(3, new_reference))
        assert out.reference_frequency == new_reference
        assert sky.reference_frequency == 100e6
        for name, before in original.items():
            np.testing.assert_array_equal(getattr(sky.point, name), before)
            assert getattr(sky.point, name).flags.writeable is False
        if rotation_measure is None:
            assert out.point.polarization is None
        else:
            np.testing.assert_array_equal(
                out.point.polarization.rotation_measure, rotation_measure
            )
            np.testing.assert_array_equal(
                sky.point.polarization.rotation_measure, rotation_measure
            )

    def test_reanchor_composition_preserves_faraday_rotated_sky(self, precision):
        sky = self._polarized_power_law(precision, np.array([1.0, -0.35, 0.0]))
        direct = sky.with_reference_frequency(210e6)
        composed = sky.with_reference_frequency(85e6).with_reference_frequency(210e6)
        returned = composed.with_reference_frequency(100e6)

        for frequency in (70e6, 150e6, 240e6):
            expected = self._analytic_stokes(sky, frequency)
            for candidate in (direct, composed, returned):
                np.testing.assert_allclose(
                    self._evaluate(candidate, frequency),
                    expected,
                    rtol=2e-13,
                    atol=2e-13,
                )

    def test_reanchor_keeps_the_requested_reference_under_float32_storage(self):
        """The reference frequency is float64 even where the flux is float32.

        It was rounded to float32 (123456792 Hz here), and the fluxes were
        re-anchored at the rounded value.
        """
        sky = self._polarized_power_law(
            PrecisionConfig.mixed(), np.array([50.0, -35.0, 0.0])
        )
        requested = 123456789.0
        assert float(np.float32(requested)) != requested
        out = sky.with_reference_frequency(requested)

        assert out.point.flux.dtype == np.dtype("float32")
        assert out.point.ref_freq.dtype == np.dtype("float64")
        np.testing.assert_array_equal(out.point.ref_freq, np.full(3, requested))
        expected = self._analytic_stokes(sky, requested)
        np.testing.assert_allclose(
            np.stack(
                (
                    out.point.flux,
                    out.point.stokes_q,
                    out.point.stokes_u,
                    out.point.stokes_v,
                )
            ),
            expected,
            rtol=5e-7,
            atol=5e-7,
        )
        # Evaluate the same stored values in float64 to isolate reanchoring
        # from the float32 evaluator's separate phase-arithmetic error.
        promoted = out.replace(precision=PrecisionConfig.double())
        np.testing.assert_allclose(
            self._evaluate(promoted, requested), expected, rtol=5e-7, atol=5e-7
        )

    def test_reanchor_resolves_all_zero_source_refs_from_model_reference(
        self, precision
    ):
        from dataclasses import replace

        # Only a flat, unrotated source may leave ref_freq at zero.
        original = self._polarized_power_law(precision, np.zeros(3))
        sky = original.replace(
            point=replace(
                original.point, ref_freq=np.zeros(3), spectral_index=np.zeros(3)
            )
        )
        out = sky.with_reference_frequency(200e6)

        for name in ("flux", "stokes_q", "stokes_u", "stokes_v"):
            np.testing.assert_array_equal(
                getattr(out.point, name), getattr(original.point, name)
            )
        np.testing.assert_array_equal(out.point.ref_freq, np.full(3, 200e6))
        np.testing.assert_array_equal(sky.point.ref_freq, np.zeros(3))

    @pytest.mark.parametrize("sampled_polarization", [False, True])
    def test_reanchor_preserves_sampled_and_fallback_stokes(
        self, precision, sampled_polarization
    ):
        from dataclasses import replace

        rotation_measure = np.array([1.0, -0.35, 0.0])
        # D24: a table carrying Q/U holds them as observed, so it carries no
        # rotation measure; an I-only table states 'fractional'.
        sky = self._polarized_power_law(
            precision, np.zeros(3) if sampled_polarization else rotation_measure
        )
        frequencies = np.array([100e6, 130e6, 180e6])  # each source's reference
        intensity = np.arange(1.0, 10.0).reshape(3, 3)
        intensity[[0, 1, 2], [0, 1, 2]] = [10.0, 12.0, 8.0]  # flux at reference
        spectrum = PointSpectrum(
            flux=intensity,
            frequencies=frequencies,
            stokes_q=0.1 * intensity if sampled_polarization else None,
            stokes_u=-0.05 * intensity if sampled_polarization else None,
            stokes_v=0.02 * intensity if sampled_polarization else None,
            polarization_from_reference=(
                None if sampled_polarization else "fractional"
            ),
        )
        sky = sky.replace(point=replace(sky.point, spectrum=spectrum))
        out = sky.with_reference_frequency(200e6)

        reference = np.array([100e6, 130e6, 180e6])
        for channel, frequency in enumerate(spectrum.frequencies):
            if sampled_polarization:
                expected = np.stack(
                    (
                        intensity[channel],
                        spectrum.stokes_q[channel],
                        spectrum.stokes_u[channel],
                        spectrum.stokes_v[channel],
                    )
                )
            else:
                fraction = intensity[channel] / np.array([10.0, 12.0, 8.0])
                linear = (
                    (sky.point.stokes_q + 1j * sky.point.stokes_u)
                    * fraction
                    * np.exp(
                        2j
                        * rotation_measure
                        * 299792458.0**2
                        * (frequency**-2 - reference**-2)
                    )
                )
                expected = np.stack(
                    (
                        intensity[channel],
                        linear.real,
                        linear.imag,
                        sky.point.stokes_v * fraction,
                    )
                )
            np.testing.assert_allclose(
                self._evaluate(sky, frequency), expected, rtol=4e-15, atol=4e-16
            )
            np.testing.assert_array_equal(
                self._evaluate(out, frequency), self._evaluate(sky, frequency)
            )

        assert out.reference_frequency == 200e6
        assert sky.reference_frequency == 100e6
        for name in (
            "ra_rad",
            "dec_rad",
            "flux",
            "spectral_index",
            "stokes_q",
            "stokes_u",
            "stokes_v",
            "ref_freq",
        ):
            np.testing.assert_array_equal(
                getattr(out.point, name), getattr(sky.point, name)
            )
        np.testing.assert_array_equal(
            out.point.polarization.rotation_measure,
            sky.point.polarization.rotation_measure,
        )
        for name in ("flux", "frequencies", "stokes_q", "stokes_u", "stokes_v"):
            original_values = getattr(spectrum, name)
            actual_values = getattr(out.point.spectrum, name)
            if original_values is None:
                assert actual_values is None
            else:
                np.testing.assert_array_equal(actual_values, original_values)
                assert actual_values.flags.writeable is False

    def test_reanchor_rescales_flux_power_law(self, precision):
        sky = create_from_arrays(
            ra_rad=np.zeros(3),
            dec_rad=np.zeros(3),
            flux=np.array([10.0, 20.0, 5.0]),
            spectral_index=np.array([-1.0, -0.5, -2.0]),
            stokes_q=np.zeros(3),
            stokes_u=np.zeros(3),
            stokes_v=np.zeros(3),
            ref_freq=np.full(3, 100e6),
            reference_frequency=100e6,
            precision=precision,
        )
        out = sky.with_reference_frequency(200e6)
        scale = (200e6 / 100e6) ** np.array([-1.0, -0.5, -2.0])
        np.testing.assert_allclose(
            out.point.flux, np.array([10.0, 20.0, 5.0]) * scale, rtol=1e-5
        )
        np.testing.assert_allclose(out.point.ref_freq, np.full(3, 200e6), rtol=1e-6)
        assert out.reference_frequency == 200e6

    def test_reanchor_rejects_spectral_coeffs(self, precision):
        sky = create_from_arrays(
            ra_rad=np.zeros(2),
            dec_rad=np.zeros(2),
            flux=np.array([10.0, 20.0]),
            spectral_index=np.array([-0.7, -0.7]),
            stokes_q=np.zeros(2),
            stokes_u=np.zeros(2),
            stokes_v=np.zeros(2),
            ref_freq=np.full(2, 100e6),
            spectral_coeffs=np.array([[-0.7, 0.1], [-0.7, 0.1]]),
            reference_frequency=100e6,
            precision=precision,
        )
        with pytest.raises(NotImplementedError, match="spectral_coeffs"):
            sky.with_reference_frequency(200e6)


class TestHealpixUnitsLoadBearing:
    def test_jy_per_sr_input_converted_to_kelvin(self):
        nside = 4
        npix = hp.nside2npix(nside)
        freq = 150e6
        sr_value = 1.0  # Jy/sr
        hpx = HealpixData(
            maps=np.full((1, npix), sr_value, dtype=np.float64),
            nside=nside,
            frequencies=np.array([freq]),
            i_unit="Jy/sr",
        )
        # Stored map is now Kelvin and the unit reflects that.
        assert hpx.i_unit == "K"
        from radiosim.core.sky.containers.constants import (
            flux_density_to_brightness_temp,
        )

        expected = flux_density_to_brightness_temp(
            np.array([sr_value]), freq, 1.0, method="rayleigh-jeans"
        )[0]
        np.testing.assert_allclose(hpx.maps[0], expected, rtol=1e-9)

    def test_unknown_unit_rejected(self):
        with pytest.raises(ValueError, match="unit must be one of"):
            HealpixData(
                maps=np.ones((1, hp.nside2npix(4)), dtype=np.float64),
                nside=4,
                frequencies=np.array([100e6]),
                i_unit="Jy/foo",
            )


class TestRngSeedProvenance:
    # Keep S_min at 0.2 Jy: a 0.01 Jy floor over this cone draws ~335k sources
    # through ~0.07%-acceptance rejection sampling (~50s per call), and the
    # seed-provenance assertions need only a non-trivial draw.
    def test_poisson_confusion_records_seed(self):
        from radiosim.core.sky.loaders.synthetic import load_poisson_confusion

        sky = load_poisson_confusion(
            flux_range_jy=(0.2, 1.0),
            region=SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=3.0),
            reference_frequency=154e6,
            seed=12345,
            precision=PrecisionConfig.double(),
        )
        assert sky.provenance.rng_seed == 12345

    def test_seed_none_resolved_and_recorded(self):
        from radiosim.core.sky.loaders.synthetic import load_poisson_confusion

        sky = load_poisson_confusion(
            flux_range_jy=(0.2, 1.0),
            region=SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=3.0),
            reference_frequency=154e6,
            seed=None,
            precision=PrecisionConfig.double(),
        )
        assert isinstance(sky.provenance.rng_seed, int)


class TestSkyModelCheck:
    def test_check_passes_on_valid_model(self, precision):
        sky = _point(precision=precision)
        sky.check()  # should not raise

    def test_check_collects_acceptability_problems(self, precision):
        sky = _point(precision=precision)
        bad = PointSourceData(
            ra_rad=np.array([0.0]),
            dec_rad=np.array([0.0]),
            flux=np.array([-5.0]),  # negative
            spectral_index=np.array([np.nan]),  # non-finite
            stokes_q=np.zeros(1),
            stokes_u=np.zeros(1),
            stokes_v=np.zeros(1),
            ref_freq=np.array([100e6]),
        )
        bad_sky = sky.replace(point=bad)
        with pytest.raises(ValueError, match=r"check\(\) found"):
            bad_sky.check()


class TestSpectralType:
    def test_power_law_default(self, precision):
        from radiosim.core.sky import SpectralType

        sky = _point(precision=precision)
        assert sky.point.spectral_type is SpectralType.POWER_LAW

    def test_per_channel_when_spectrum_present(self, precision):
        from radiosim.core.sky import SpectralType
        from radiosim.core.sky.containers.point import PointSpectrum

        sky = _point(n=2, precision=precision)
        spec = PointSpectrum(flux=np.ones((2, 2)), frequencies=np.array([100e6, 200e6]))
        p = sky.point
        new_point = PointSourceData(
            ra_rad=p.ra_rad,
            dec_rad=p.dec_rad,
            flux=p.flux,
            spectral_index=p.spectral_index,
            stokes_q=p.stokes_q,
            stokes_u=p.stokes_u,
            stokes_v=p.stokes_v,
            ref_freq=p.ref_freq,
            spectrum=spec,
        )
        assert new_point.spectral_type is SpectralType.PER_CHANNEL


class TestPointNdim:
    def test_2d_core_array_rejected(self):
        with pytest.raises(ValueError, match="1-D"):
            PointSourceData(
                ra_rad=np.zeros((2, 2)),
                dec_rad=np.zeros(2),
                flux=np.ones(2),
                spectral_index=np.zeros(2),
                stokes_q=np.zeros(2),
                stokes_u=np.zeros(2),
                stokes_v=np.zeros(2),
                ref_freq=np.full(2, 100e6),
            )


class TestSpectralRepresentationLayering:
    def _dual(self, precision):
        # A source carrying BOTH a higher-order log-polynomial (spectral_coeffs
        # with >1 term) AND a per-channel PointSpectrum.
        from radiosim.core.sky.containers.point import PointSpectrum

        sky = _point(n=2, precision=precision)
        p = sky.point
        spec = PointSpectrum(flux=np.ones((2, 2)), frequencies=np.array([100e6, 200e6]))
        return PointSourceData(
            ra_rad=p.ra_rad,
            dec_rad=p.dec_rad,
            flux=p.flux,
            spectral_index=p.spectral_index,
            stokes_q=p.stokes_q,
            stokes_u=p.stokes_u,
            stokes_v=p.stokes_v,
            ref_freq=p.ref_freq,
            spectral_coeffs=np.array([[-0.7, 0.1, 0.01], [-0.7, 0.1, 0.01]]),
            spectrum=spec,
        )

    def test_populated_spectral_fields_lists_all_present(self, precision):
        from radiosim.core.sky import SpectralType

        dual = self._dual(precision)
        assert dual.populated_spectral_fields == frozenset(
            {
                SpectralType.POWER_LAW,
                SpectralType.LOG_POLYNOMIAL,
                SpectralType.PER_CHANNEL,
            }
        )

    def test_assert_single_representation_raises_on_overlap(self, precision):
        dual = self._dual(precision)
        with pytest.raises(ValueError):
            dual.assert_single_spectral_representation()

    def test_assert_single_representation_passes_power_law_only(self, precision):
        sky = _point(precision=precision)
        from radiosim.core.sky import SpectralType

        assert sky.point.populated_spectral_fields == frozenset(
            {SpectralType.POWER_LAW}
        )
        # No raise for the plain power-law-only source.
        sky.point.assert_single_spectral_representation()


class TestPointSourceDataDtypes:
    def _valid_kwargs(self):
        return {
            "ra_rad": np.array([0.0, 1.0], dtype=np.float64),
            "dec_rad": np.array([0.0, 0.5], dtype=np.float64),
            "flux": np.array([1.0, 2.0], dtype=np.float64),
            "spectral_index": np.array([-0.7, -0.8], dtype=np.float64),
            "stokes_q": np.zeros(2, dtype=np.float64),
            "stokes_u": np.zeros(2, dtype=np.float64),
            "stokes_v": np.zeros(2, dtype=np.float64),
            "ref_freq": np.full(2, 100e6, dtype=np.float64),
        }

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_core_float_dtypes_pass(self, dtype):
        kwargs = {name: arr.astype(dtype) for name, arr in self._valid_kwargs().items()}
        point = PointSourceData(**kwargs)
        assert point.flux.dtype == dtype

    @pytest.mark.parametrize("dtype", [np.int64, np.complex128, object])
    def test_core_non_float_dtypes_rejected(self, dtype):
        kwargs = self._valid_kwargs()
        kwargs["flux"] = np.array([1, 2], dtype=dtype)
        with pytest.raises(ValueError, match="floating dtype"):
            PointSourceData(**kwargs)

    @pytest.mark.parametrize("dtype", [np.int64, np.complex128, object])
    def test_spectral_coeffs_non_float_dtypes_rejected(self, dtype):
        kwargs = self._valid_kwargs()
        kwargs["spectral_coeffs"] = np.array([[1, 2], [3, 4]], dtype=dtype)
        with pytest.raises(ValueError, match="spectral_coeffs.*floating dtype"):
            PointSourceData(**kwargs)

    @pytest.mark.parametrize("dtype", [np.int64, np.complex128, object])
    def test_morphology_non_float_dtypes_rejected(self, dtype):
        with pytest.raises(ValueError, match="PointMorphology.major_arcsec.*floating"):
            PointMorphology(
                major_arcsec=np.array([1, 2], dtype=dtype),
                minor_arcsec=np.array([1.0, 1.0]),
                pa_deg=np.array([0.0, 45.0]),
            )

    @pytest.mark.parametrize("dtype", [np.int64, np.complex128, object])
    def test_polarization_non_float_dtypes_rejected(self, dtype):
        with pytest.raises(ValueError, match="rotation_measure.*floating dtype"):
            PointPolarization(rotation_measure=np.array([0, 1], dtype=dtype))


class TestPointSpectrumDtypes:
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_floating_flux_dtypes_pass(self, dtype):
        spec = PointSpectrum(
            flux=np.ones((2, 2), dtype=dtype),
            frequencies=np.array([100e6, 200e6]),
        )
        assert spec.flux.dtype == dtype

    @pytest.mark.parametrize("dtype", [np.int64, np.complex128, object])
    def test_non_float_flux_rejected(self, dtype):
        with pytest.raises(ValueError, match="PointSpectrum.flux.*floating dtype"):
            PointSpectrum(
                flux=np.ones((2, 2), dtype=dtype),
                frequencies=np.array([100e6, 200e6]),
            )

    @pytest.mark.parametrize("dtype", [np.int64, np.complex128, object])
    def test_non_float_stokes_rejected(self, dtype):
        with pytest.raises(ValueError, match="PointSpectrum.stokes_q.*floating dtype"):
            PointSpectrum(
                flux=np.ones((2, 2), dtype=np.float64),
                frequencies=np.array([100e6, 200e6]),
                stokes_q=np.ones((2, 2), dtype=dtype),
                stokes_u=np.ones((2, 2), dtype=np.float64),
            )


class TestHealpixMapDtypes:
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_floating_map_dtypes_pass(self, dtype):
        nside = 4
        npix = hp.nside2npix(nside)
        hpx = HealpixData(
            maps=np.ones((1, npix), dtype=dtype),
            nside=nside,
            frequencies=np.array([100e6]),
        )
        assert hpx.maps.dtype == dtype

    @pytest.mark.parametrize("dtype", [np.int64, np.complex128, object])
    def test_non_float_maps_rejected(self, dtype):
        nside = 4
        npix = hp.nside2npix(nside)
        with pytest.raises(ValueError, match="HealpixData.maps.*floating dtype"):
            HealpixData(
                maps=np.ones((1, npix), dtype=dtype),
                nside=nside,
                frequencies=np.array([100e6]),
            )


class TestEmptyAndZeroLengthPaths:
    def test_point_source_data_empty_factory(self):
        from radiosim.core.sky import SpectralType

        point = PointSourceData.empty()
        assert point.is_empty
        assert point.n_sources == 0
        assert point.populated_spectral_fields == frozenset({SpectralType.POWER_LAW})

    def test_empty_point_as_source_arrays(self):
        point = PointSourceData.empty()
        arrays = point.as_source_arrays()
        assert len(arrays["ra_rad"]) == 0
        assert arrays["rotation_measure"] is None

    def test_zero_length_morphology_and_polarization_attach_cleanly(self):
        z = np.zeros(0, dtype=np.float64)
        point = PointSourceData(
            ra_rad=z.copy(),
            dec_rad=z.copy(),
            flux=z.copy(),
            spectral_index=z.copy(),
            stokes_q=z.copy(),
            stokes_u=z.copy(),
            stokes_v=z.copy(),
            ref_freq=z.copy(),
            morphology=PointMorphology(
                major_arcsec=z.copy(),
                minor_arcsec=z.copy(),
                pa_deg=z.copy(),
            ),
            polarization=PointPolarization(rotation_measure=z.copy()),
        )
        assert point.is_empty
        assert point.morphology is not None
        assert point.polarization is not None

    def test_flux_limit_masking_all_sources_returns_empty_arrays(self, precision):
        sky = create_from_arrays(
            ra_rad=np.array([0.0, 1.0]),
            dec_rad=np.zeros(2),
            flux=np.array([0.01, 0.02]),
            spectral_index=np.full(2, -0.7),
            stokes_q=np.zeros(2),
            stokes_u=np.zeros(2),
            stokes_v=np.zeros(2),
            reference_frequency=100e6,
            precision=precision,
        )
        arrays = sky.point.as_source_arrays(flux_limit=1.0)
        empty = empty_source_arrays()
        assert len(arrays["ra_rad"]) == 0
        assert arrays["rotation_measure"] is empty["rotation_measure"]

    def test_sparse_healpix_zero_stored_pixels(self):
        hpx = HealpixData(
            maps=np.zeros((1, 0), dtype=np.float64),
            nside=4,
            frequencies=np.array([100e6]),
            hpx_inds=np.zeros(0, dtype=np.int64),
        )
        assert hpx.n_pixels == 0
        assert hpx.is_sparse


class TestSpectralOptInReplaceMaterialize:
    def _point_with_spectrum(self, precision):
        sky = _point(n=2, precision=precision)
        p = sky.point
        spec = PointSpectrum(
            flux=np.ones((2, 2), dtype=np.float64),
            frequencies=np.array([100e6, 200e6]),
        )
        return PointSourceData(
            ra_rad=p.ra_rad,
            dec_rad=p.dec_rad,
            flux=p.flux,
            spectral_index=p.spectral_index,
            stokes_q=p.stokes_q,
            stokes_u=p.stokes_u,
            stokes_v=p.stokes_v,
            ref_freq=p.ref_freq,
            spectrum=spec,
        )

    def test_replace_point_with_spectrum_preserves_opt_in_introspection(
        self, precision
    ):
        from radiosim.core.sky import SpectralType

        sky = _point(n=2, precision=precision)
        point = self._point_with_spectrum(precision)
        replaced = sky.replace(point=point)

        assert replaced.point.populated_spectral_fields == frozenset(
            {SpectralType.POWER_LAW, SpectralType.PER_CHANNEL}
        )
        replaced.point.assert_single_spectral_representation()

    def test_replace_point_dual_representation_raises_on_opt_in_gate(self, precision):
        sky = _point(n=2, precision=precision)
        p = sky.point
        spec = PointSpectrum(
            flux=np.ones((2, 2)),
            frequencies=np.array([100e6, 200e6]),
        )
        dual = PointSourceData(
            ra_rad=p.ra_rad,
            dec_rad=p.dec_rad,
            flux=p.flux,
            spectral_index=p.spectral_index,
            stokes_q=p.stokes_q,
            stokes_u=p.stokes_u,
            stokes_v=p.stokes_v,
            ref_freq=p.ref_freq,
            spectral_coeffs=np.array([[-0.7, 0.1], [-0.7, 0.1]]),
            spectrum=spec,
        )
        replaced = sky.replace(point=dual)
        with pytest.raises(ValueError):
            replaced.point.assert_single_spectral_representation()

    def test_materialize_point_sources_yields_only_the_sampled_spectrum(
        self, precision
    ):
        from radiosim.core.sky import SpectralType, materialize_point_sources_model
        from radiosim.core.sky.containers.model import SkyModel

        nside = 8
        npix = hp.nside2npix(nside)
        ring_maps = np.zeros((1, npix), dtype=np.float64)
        ring_maps[0, 42] = 25.0
        hpx = HealpixData(maps=ring_maps, nside=nside, frequencies=np.array([100e6]))
        sky = SkyModel(healpix=hpx, reference_frequency=100e6, precision=precision)
        point_sky = materialize_point_sources_model(sky, frequency=100e6, lossy=True)

        assert point_sky.point.spectrum is not None
        assert point_sky.point.populated_spectral_fields == frozenset(
            {SpectralType.POWER_LAW, SpectralType.PER_CHANNEL}
        )
        point_sky.point.assert_single_spectral_representation()


class TestSpectralFieldsWithExtensions:
    def test_populated_spectral_fields_unchanged_with_morphology(self, precision):
        from radiosim.core.sky import SpectralType

        sky = _point(n=2, precision=precision)
        p = sky.point
        morph = PointMorphology(
            major_arcsec=np.array([10.0, 20.0]),
            minor_arcsec=np.array([5.0, 10.0]),
            pa_deg=np.array([0.0, 45.0]),
        )
        point = PointSourceData(
            ra_rad=p.ra_rad,
            dec_rad=p.dec_rad,
            flux=p.flux,
            spectral_index=p.spectral_index,
            stokes_q=p.stokes_q,
            stokes_u=p.stokes_u,
            stokes_v=p.stokes_v,
            ref_freq=p.ref_freq,
            morphology=morph,
            polarization=PointPolarization(rotation_measure=np.array([1.0, 2.0])),
        )
        assert point.populated_spectral_fields == frozenset({SpectralType.POWER_LAW})
        point.assert_single_spectral_representation()


class TestSubpackageImportSmoke:
    def test_support_reexports(self):
        from radiosim.core.sky.support import (
            apply_point_region_filter,
            get_sky_storage_dtype,
            pixel_solid_angle,
            point_source_data_from_mapping,
            validate_frequency_axis,
        )

        assert callable(apply_point_region_filter)
        assert callable(get_sky_storage_dtype)
        assert callable(pixel_solid_angle)
        assert callable(point_source_data_from_mapping)
        assert callable(validate_frequency_axis)

    def test_recipes_reexport(self):
        from radiosim.core.sky.recipes import realistic_foreground_sky

        assert callable(realistic_foreground_sky)

    def test_io_reexports(self):
        from radiosim.core.sky.io import load_skyh5, save_skyh5, to_pyradiosky

        assert callable(load_skyh5)
        assert callable(save_skyh5)
        assert callable(to_pyradiosky)
