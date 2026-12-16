"""Tests for radiosim.core.jones.beam.analysis — radial profile + features."""

import inspect
from pathlib import Path

import healpy as hp
import numpy as np
import pytest
from scipy.special import j1

from radiosim.api.simulator import Simulator
from radiosim.core.beam import BeamSystem
from radiosim.core.jones.beam.analysis import (
    BeamFeatures,
    BeamRadialProfile,
    azimuthal_radial_profile,
    detect_beam_features,
)
from radiosim.core.observability.geometry import compute_beam_map_on_healpix
from radiosim.utils.coordinates import radec_to_za_az

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _gaussian_power(za_rad, az_rad, hpbw_deg):
    sigma = np.deg2rad(hpbw_deg) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return np.exp(-(za_rad**2) / (2.0 * sigma**2))


def _airy_power(za_rad, az_rad, ka):
    """Idealised Airy disc ``[2 J_1(x) / x]^2`` with ``x = ka·sin(za)``."""
    x = ka * np.sin(za_rad)
    out = np.ones_like(x)
    nz = x != 0.0
    out[nz] = (2.0 * j1(x[nz]) / x[nz]) ** 2
    return out


def _synthetic_beam_map(
    beam_power_func,
    *,
    nside: int,
    zenith_ra_deg: float = 0.0,
    zenith_dec_deg: float = 0.0,
    max_za_deg: float = 90.0,
):
    theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    ra_deg = np.degrees(phi)
    dec_deg = 90.0 - np.degrees(theta)
    za_rad, az_rad = radec_to_za_az(
        ra_deg,
        dec_deg,
        zenith_ra_deg=zenith_ra_deg,
        zenith_dec_deg=zenith_dec_deg,
    )
    result = np.asarray(beam_power_func(za_rad, az_rad), dtype=np.float64)
    result[za_rad > np.deg2rad(max_za_deg)] = 0.0
    peak = float(np.max(result))
    if peak > 0.0:
        result /= peak
    return result


# ---------------------------------------------------------------------------
# compute_beam_map_on_healpix
# ---------------------------------------------------------------------------


class TestBeamMapOnHealpix:
    def test_synthetic_analysis_map_peak_normalises_to_one(self):
        nside = 32
        beam_map = _synthetic_beam_map(
            lambda za, az: _gaussian_power(za, az, hpbw_deg=10.0),
            nside=nside,
        )
        assert beam_map.shape == (hp.nside2npix(nside),)
        assert beam_map.max() == pytest.approx(1.0, rel=1e-6)
        assert beam_map.min() >= 0.0

    def test_horizon_mask_zeros_below_horizon(self):
        nside = 32
        beam_map = _synthetic_beam_map(
            lambda za, az: np.ones_like(za),
            nside=nside,
            max_za_deg=90.0,
        )
        # With a uniform beam, peak normalisation off, anything within
        # za<=90° is 1, beyond is 0.  Half the sphere should be zeroed.
        n_zero = np.sum(beam_map == 0.0)
        n_total = hp.nside2npix(nside)
        assert 0.45 * n_total < n_zero < 0.55 * n_total


def _beam_simulator(tmp_path: Path) -> Simulator:
    antenna_path = tmp_path / "beam-map-antennas.txt"
    antenna_path.write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0.0 0.0 0.0 14.0\n"
        "ANT1 1 0 14.0 0.0 0.0 14.0\n",
        encoding="utf-8",
    )
    simulator = Simulator.from_mapping(
        {
            "instrument": {
                "source": {
                    "kind": "layout_file",
                    "path": str(antenna_path),
                    "format": "radiosim",
                    "telescope_name": "Beam Map Array",
                },
                "location": {
                    "longitude_deg": 21.0,
                    "latitude_deg": -30.0,
                    "height_m": 1000.0,
                },
            },
            "baseline_selection": {"correlations": "cross"},
            "beams": {
                "mode": "analytic",
                "model": {
                    "kind": "circular_aperture",
                    "taper": {"kind": "uniform"},
                },
            },
            "obs_time": {
                "start_time": "2025-01-01T00:00:00",
                "duration_seconds": 1.0,
                "time_step_seconds": 1.0,
                "exposure_rule": "full_cadence",
            },
            "obs_frequency": {
                "mode": "explicit",
                "channel_frequencies_hz": [150_000_000.0],
                "channel_widths_hz": [1_000_000.0],
            },
            "sky_model": {
                "sources": [{"kind": "test_sources", "num_sources": 1, "seed": 1}]
            },
            "execution": {"backend": "numpy", "offline": True},
        },
        base_dir=tmp_path,
    )
    simulator._ensure_instrument_state()
    simulator._ensure_beam_system()
    return simulator


class TestTier3GCanonicalBeamMap:
    def test_signature_rejects_callable_and_display_fallback_options(self):
        parameters = inspect.signature(compute_beam_map_on_healpix).parameters
        assert tuple(parameters) == (
            "beam_system",
            "reference_antenna",
            "nside",
            "nest",
            "coordinate_frame",
            "location",
            "utc_mjd",
            "frequency_hz",
            "time_mjd",
            "peak_power",
        )
        assert "beam_power_func" not in parameters
        assert "max_za_deg" not in parameters
        assert "peak_normalize" not in parameters

    def test_full_jones_half_trace_is_normalized_and_read_only(
        self,
        tmp_path,
        monkeypatch,
    ):
        simulator = _beam_simulator(tmp_path)

        def cross_polarized(
            self,
            antenna_id,
            *,
            altitude_rad,
            azimuth_rad,
            frequency_hz,
            time_mjd,
            backend=None,
        ):
            del self, antenna_id, azimuth_rad, frequency_hz, time_mjd, backend
            visible = np.asarray(altitude_rad) > 0.0
            result = np.zeros(visible.shape + (2, 2), dtype=np.complex128)
            result[..., 1, 0] = np.where(visible, 2.0j, 0.0)
            result.setflags(write=False)
            return result

        monkeypatch.setattr(BeamSystem, "evaluate_jones", cross_polarized)

        beam_map = compute_beam_map_on_healpix(
            beam_system=simulator.beam_system,
            reference_antenna=simulator.instrument.antennas[0].id,
            nside=8,
            nest=False,
            coordinate_frame="icrs",
            location=simulator.instrument.location,
            utc_mjd=60_676.0,
            frequency_hz=150_000_000.0,
            time_mjd=60_676.0,
        )

        assert beam_map.max() == 1.0
        assert np.count_nonzero(beam_map == 0.0) > 0
        assert beam_map.flags.owndata
        assert not beam_map.flags.writeable

    @pytest.mark.parametrize(
        ("value", "error_name"),
        [
            (np.nan, "NonFiniteBeamResponseError"),
            (0.0, "BeamDisplayNormalizationError"),
        ],
    )
    def test_nonfinite_and_all_zero_maps_fail_typed(
        self,
        tmp_path,
        monkeypatch,
        value,
        error_name,
    ):
        import radiosim.core.beam as beam

        simulator = _beam_simulator(tmp_path)

        def constant(
            self,
            antenna_id,
            *,
            altitude_rad,
            azimuth_rad,
            frequency_hz,
            time_mjd,
            backend=None,
        ):
            del self, antenna_id, azimuth_rad, frequency_hz, time_mjd, backend
            result = np.full(
                np.asarray(altitude_rad).shape + (2, 2),
                value,
                dtype=np.complex128,
            )
            result.setflags(write=False)
            return result

        monkeypatch.setattr(BeamSystem, "evaluate_jones", constant)
        error = getattr(beam, error_name)
        with pytest.raises(error):
            compute_beam_map_on_healpix(
                beam_system=simulator.beam_system,
                reference_antenna=simulator.instrument.antennas[0].id,
                nside=4,
                nest=False,
                coordinate_frame="icrs",
                location=simulator.instrument.location,
                utc_mjd=60_676.0,
                frequency_hz=150_000_000.0,
                time_mjd=60_676.0,
            )


# ---------------------------------------------------------------------------
# azimuthal_radial_profile
# ---------------------------------------------------------------------------


class TestRadialProfile:
    def test_recovers_gaussian_hpbw(self):
        nside = 64
        hpbw_in = 10.0
        beam_map = _synthetic_beam_map(
            lambda za, az: _gaussian_power(za, az, hpbw_deg=hpbw_in),
            nside=nside,
        )
        profile = azimuthal_radial_profile(
            beam_map,
            nside=nside,
            nest=False,
            zenith_ra_deg=0.0,
            zenith_dec_deg=0.0,
            bin_step_deg=0.25,
        )
        assert isinstance(profile, BeamRadialProfile)

        finite = np.isfinite(profile.power_db)
        idx_minus3 = int(np.argmin(np.abs(profile.power_db[finite] + 3.0)))
        za_minus3 = profile.za_deg[finite][idx_minus3]
        # Half-width at half max is HPBW/2.
        assert za_minus3 == pytest.approx(hpbw_in / 2.0, abs=0.5)

    def test_shape_matches_bin_step(self):
        nside = 16
        beam_map = np.ones(hp.nside2npix(nside), dtype=float)
        profile = azimuthal_radial_profile(
            beam_map,
            nside=nside,
            nest=False,
            zenith_ra_deg=0.0,
            zenith_dec_deg=0.0,
            bin_step_deg=1.0,
            max_za_deg=90.0,
        )
        # 90 / 1 = 90 bins (open interval; 0..90 with step 1 → 90 centres)
        assert len(profile.za_deg) == 90

    def test_wrong_shape_raises(self):
        nside = 8
        with pytest.raises(ValueError, match="expected"):
            azimuthal_radial_profile(
                np.zeros(10),
                nside=nside,
                nest=False,
                zenith_ra_deg=0.0,
                zenith_dec_deg=0.0,
            )


# ---------------------------------------------------------------------------
# detect_beam_features (Airy reference)
# ---------------------------------------------------------------------------


class TestDetectFeatures:
    def test_airy_first_null_and_sidelobe(self):
        # Choose ka so first null lies at za ≈ 5° (analytic root: x≈3.8317).
        first_null_deg = 5.0
        ka = 3.8317059702 / np.sin(np.deg2rad(first_null_deg))

        nside = 128
        beam_map = _synthetic_beam_map(
            lambda za, az: _airy_power(za, az, ka=ka),
            nside=nside,
            max_za_deg=45.0,
        )
        profile = azimuthal_radial_profile(
            beam_map,
            nside=nside,
            nest=False,
            zenith_ra_deg=0.0,
            zenith_dec_deg=0.0,
            bin_step_deg=0.1,
            max_za_deg=45.0,
        )
        features = detect_beam_features(
            profile, prominence_db=3.0, exclude_inner_deg=2.0
        )
        assert isinstance(features, BeamFeatures)

        assert features.nulls_za_deg.size >= 1
        assert features.sidelobes_za_deg.size >= 1

        # First null near the analytic value within 0.5°.
        assert features.nulls_za_deg[0] == pytest.approx(first_null_deg, abs=0.5)

        # First sidelobe peak: x ≈ 5.1356 → za_sl = arcsin(5.1356 / ka).
        first_sl_deg = np.rad2deg(np.arcsin(5.1356223018 / ka))
        assert features.sidelobes_za_deg[0] == pytest.approx(first_sl_deg, abs=0.6)

        # Sidelobe peak level should be near the analytic ~-17.6 dB.
        assert features.sidelobes_power_db[0] == pytest.approx(-17.6, abs=2.0)

    @pytest.mark.parametrize("peak", [1.0, 0.5])
    def test_hpbw_is_the_full_width_at_half_the_peak(self, peak):
        nside = 64
        hpbw_in = 10.0
        theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
        za_rad, az_rad = radec_to_za_az(
            np.degrees(phi), 90.0 - np.degrees(theta), 0.0, 0.0
        )
        beam_map = peak * _gaussian_power(za_rad, az_rad, hpbw_deg=hpbw_in)
        beam_map[za_rad > np.pi / 2] = 0.0
        profile = azimuthal_radial_profile(
            beam_map,
            nside=nside,
            nest=False,
            zenith_ra_deg=0.0,
            zenith_dec_deg=0.0,
            bin_step_deg=0.25,
        )
        features = detect_beam_features(profile, prominence_db=3.0)
        # Closed form: a Gaussian's power falls to half its peak at FWHM / 2,
        # and to a tenth at FWHM * sqrt(ln 10 / ln 2) / 2.  The parent gave
        # 5.0 (peak 1) and 0.625 (peak 0.5) for this 10-degree beam.
        assert features.hpbw_deg == pytest.approx(hpbw_in, abs=0.25)
        assert features.radius_minus10_deg == pytest.approx(
            hpbw_in * np.sqrt(np.log(10.0) / np.log(2.0)) / 2.0, abs=0.25
        )

    @pytest.mark.parametrize("peak", [1.0, 0.5])
    def test_hpbw_level_is_exactly_half_the_peak(self, peak):
        """Half power is ``-10 log10(2) = -3.0103`` dB, not ``-3`` dB.

        A profile linear in dB is interpolated exactly, so the crossing is the
        level itself: 10 dB per degree from a peak at zenith.  Reading the level
        as -3 dB would give 0.6 degrees, and the half width half of either.
        """
        za = np.linspace(0.0, 4.0, 41)
        profile = BeamRadialProfile(
            za_deg=za, power_db=10.0 * np.log10(peak) - 10.0 * za
        )
        features = detect_beam_features(profile)
        assert features.hpbw_deg == pytest.approx(2.0 * np.log10(2.0), rel=1e-12)
        assert features.radius_minus10_deg == pytest.approx(1.0, rel=1e-12)

    def test_profile_reads_a_nest_map_in_its_own_order(self):
        nside = 32
        beam_map = _synthetic_beam_map(
            lambda za, az: _gaussian_power(za, az, hpbw_deg=10.0),
            nside=nside,
        )
        ring = azimuthal_radial_profile(
            beam_map, nside=nside, nest=False, zenith_ra_deg=0.0, zenith_dec_deg=0.0
        )
        nest = azimuthal_radial_profile(
            hp.reorder(beam_map, r2n=True),
            nside=nside,
            nest=True,
            zenith_ra_deg=0.0,
            zenith_dec_deg=0.0,
        )
        np.testing.assert_allclose(nest.power_db, ring.power_db, rtol=1e-12)

    def test_hpbw_field_finite_for_gaussian(self):
        nside = 64
        beam_map = _synthetic_beam_map(
            lambda za, az: _gaussian_power(za, az, hpbw_deg=10.0),
            nside=nside,
        )
        profile = azimuthal_radial_profile(
            beam_map,
            nside=nside,
            nest=False,
            zenith_ra_deg=0.0,
            zenith_dec_deg=0.0,
            bin_step_deg=0.25,
        )
        features = detect_beam_features(profile, prominence_db=3.0)
        assert np.isfinite(features.hpbw_deg)
        # Pin P17 rewritten: this pinned 5.0, the half width at half maximum,
        # for a beam whose half-power beam width is 10 degrees.  ``hpbw_deg``
        # is now the full width, so the pin is the input FWHM.
        assert features.hpbw_deg == pytest.approx(10.0, abs=0.5)
