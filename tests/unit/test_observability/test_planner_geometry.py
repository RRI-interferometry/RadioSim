"""Value tests of the observability geometry against independent oracles.

Every oracle here is computed in the test with Astropy (``AltAz`` at zero
pressure for directions, ``Galactic -> ICRS`` for frames), healpy with an
explicit ordering, or a closed-form Gaussian beam; none calls the planner's
own geometry helpers.
"""

from __future__ import annotations

import math
from pathlib import Path

import astropy.units as u
import healpy as hp
import matplotlib
import numpy as np
import pytest
from astropy.coordinates import ICRS, AltAz, EarthLocation, SkyCoord
from astropy.time import Time

matplotlib.use("Agg")

from radiosim.api.simulator import Simulator  # noqa: E402
from radiosim.core.beam import BeamSystem  # noqa: E402
from radiosim.core.iers import pinned_earth_orientation  # noqa: E402
from radiosim.core.observability import (  # noqa: E402
    compute_drift_scan_lightcurve,
    draw_observability_overlay,
)
from radiosim.core.observability.geometry import (  # noqa: E402
    anchor_lst_hours_to_utc_mjd,
    reference_beam_peak_power,
    zenith_icrs_deg,
)
from radiosim.core.precision import PrecisionConfig  # noqa: E402
from radiosim.core.sky import HealpixData, create_from_arrays  # noqa: E402
from radiosim.core.sky.containers.model import SkyModel  # noqa: E402

SITE = (21.4283, -30.72152, 1051.69)
FREQUENCY_HZ = 150_000_000.0


def _simulator(tmp_path: Path, *, site=SITE) -> Simulator:
    antenna_path = tmp_path / "geometry-antennas.txt"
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
                    "telescope_name": "Geometry Array",
                },
                "location": {
                    "longitude_deg": site[0],
                    "latitude_deg": site[1],
                    "height_m": site[2],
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
                "duration_seconds": 130.0,
                "time_step_seconds": 1.0,
                "exposure_rule": "full_cadence",
            },
            "obs_frequency": {
                "mode": "explicit",
                "channel_frequencies_hz": [FREQUENCY_HZ],
                "channel_widths_hz": [1_000_000.0],
            },
            "sky_model": {
                "sources": [{"kind": "test_sources", "num_sources": 1, "seed": 3}]
            },
            "execution": {"backend": "numpy", "offline": True},
        },
        base_dir=tmp_path,
    )
    simulator._ensure_instrument_state()
    simulator._ensure_beam_system()
    return simulator


def _astropy_location(site=SITE) -> EarthLocation:
    return EarthLocation.from_geodetic(site[0] * u.deg, site[1] * u.deg, site[2] * u.m)


def _oracle_za_az(ra_deg, dec_deg, utc_mjd, site=SITE):
    """Zenith angle and azimuth (radians) from Astropy, pressure zero."""
    with pinned_earth_orientation():
        frame = AltAz(
            obstime=Time(utc_mjd, format="mjd", scale="utc"),
            location=_astropy_location(site),
            pressure=0 * u.hPa,
        )
        horizontal = SkyCoord(
            np.ravel(ra_deg) * u.deg, np.ravel(dec_deg) * u.deg, frame="icrs"
        ).transform_to(frame)
    za = np.pi / 2 - np.asarray(horizontal.alt.rad)
    return (
        za.reshape(np.shape(ra_deg)),
        np.asarray(horizontal.az.rad).reshape(np.shape(ra_deg)),
    )


def _oracle_zenith(utc_mjd, site=SITE):
    with pinned_earth_orientation():
        zenith = SkyCoord(
            AltAz(
                az=0 * u.deg,
                alt=90 * u.deg,
                obstime=Time(utc_mjd, format="mjd", scale="utc"),
                location=_astropy_location(site),
                pressure=0 * u.hPa,
            )
        ).transform_to(ICRS())
    return SkyCoord(zenith.ra, zenith.dec, frame="icrs")


def _gaussian_beam(peak: float, sigma_deg: float, za0_deg=0.0, az0_deg=0.0):
    """A closed-form Gaussian power pattern centred at (za0, az0)."""
    axis = np.array(
        [
            math.sin(math.radians(za0_deg)) * math.sin(math.radians(az0_deg)),
            math.sin(math.radians(za0_deg)) * math.cos(math.radians(az0_deg)),
            math.cos(math.radians(za0_deg)),
        ]
    )

    def power_of(za, az):
        n = np.stack(
            [np.sin(za) * np.sin(az), np.sin(za) * np.cos(az), np.cos(za)], axis=-1
        )
        sep = np.arccos(np.clip(n @ axis, -1.0, 1.0))
        return peak * np.exp(-0.5 * (sep / math.radians(sigma_deg)) ** 2)

    def evaluate_jones(
        self,
        antenna_id,
        *,
        altitude_rad,
        azimuth_rad,
        frequency_hz,
        time_mjd,
        backend=None,
    ):
        del self, antenna_id, frequency_hz, time_mjd, backend
        altitude = np.asarray(altitude_rad)
        power = power_of(np.pi / 2 - altitude, np.asarray(azimuth_rad))
        result = np.zeros(altitude.shape + (2, 2), dtype=np.complex128)
        result[..., 0, 0] = np.sqrt(power)
        result[..., 1, 1] = np.sqrt(power)
        result[altitude < 0.0] = 0.0
        result.setflags(write=False)
        return result

    return evaluate_jones, power_of


class TestZenithIsTheAstropyAltAzZenith:
    @pytest.mark.parametrize(
        "site",
        [SITE, (6.8689, 52.9088, 15.0), (116.67, -26.70, 377.0), (0.0, -89.99, 2835.0)],
    )
    @pytest.mark.parametrize("utc_mjd", [51_544.5, 60_676.0, 61_206.229])
    def test_zenith_matches_astropy_at_sites_and_dates(self, site, utc_mjd, tmp_path):
        location = _simulator(tmp_path, site=site).instrument.location
        with pinned_earth_orientation():
            ra, dec = zenith_icrs_deg(location=location, utc_mjd=np.array([utc_mjd]))
        separation = (
            SkyCoord(ra[0] * u.deg, dec[0] * u.deg)
            .separation(_oracle_zenith(utc_mjd, site))
            .arcsec
        )
        assert separation < 1e-6

    def test_plan_track_and_snapshots_use_the_astropy_zenith(self, tmp_path):
        simulator = _simulator(tmp_path)
        plan = simulator.plan_observability(
            footprint_step_seconds=60.0,
            snapshot_step_seconds=60.0,
            grid_resolution_deg=10.0,
        )
        start = Time("2025-01-01T00:00:00", scale="utc").mjd
        instants = start + np.array([0.0, 60.0, 120.0, 130.0]) / 86400.0
        oracle = _oracle_zenith(instants)
        snapshots = SkyCoord(
            [s.zenith_ra_deg for s in plan.snapshots] * u.deg,
            [s.zenith_dec_deg for s in plan.snapshots] * u.deg,
        )
        # The apparent-LST + geodetic-latitude zenith was off by 833 arcsec here.
        assert np.max(snapshots.separation(oracle).arcsec) < 1e-6
        track = SkyCoord(plan.track_ra_deg * u.deg, plan.track_dec_deg * u.deg)
        assert np.max(track.separation(oracle).arcsec) < 1e-6
        np.testing.assert_allclose(plan.track_utc_mjd, instants, rtol=0, atol=1e-10)


class TestLstAnchoring:
    @pytest.mark.parametrize("target", [0.0, 5.25, 23.999])
    def test_first_instant_with_the_apparent_lst(self, target, tmp_path):
        location = _simulator(tmp_path).instrument.location
        epoch = 60_676.3
        with pinned_earth_orientation():
            instant = float(
                anchor_lst_hours_to_utc_mjd(
                    np.array([target]), location=location, not_before_utc_mjd=epoch
                )[0]
            )
            last = (
                Time(instant, format="mjd", scale="utc", location=_astropy_location())
                .sidereal_time("apparent")
                .hour
            )
        assert abs(((last - target + 12.0) % 24.0) - 12.0) < 1e-9
        assert epoch <= instant < epoch + 1.0 / 1.0027379


class TestBeamRelativeToTruePeak:
    def test_peak_search_recovers_an_off_zenith_peak(self, tmp_path, monkeypatch):
        simulator = _simulator(tmp_path)
        evaluate, _power = _gaussian_beam(0.8, 3.0, za0_deg=7.3, az0_deg=41.0)
        monkeypatch.setattr(BeamSystem, "evaluate_jones", evaluate)
        peak = reference_beam_peak_power(
            beam_system=simulator.beam_system,
            reference_antenna=simulator.instrument.antennas[0].id,
            frequency_hz=FREQUENCY_HZ,
            time_mjd=60_676.0,
        )
        assert peak == pytest.approx(0.8, rel=1e-12)

    def test_beam_projection_is_relative_to_the_true_peak(self, tmp_path, monkeypatch):
        simulator = _simulator(tmp_path)
        evaluate, power_of = _gaussian_beam(0.8, 2.0)
        monkeypatch.setattr(BeamSystem, "evaluate_jones", evaluate)
        plan = simulator.plan_observability(
            footprint_step_seconds=60.0, grid_resolution_deg=2.0
        )
        projection = plan.beam_projection
        ra_mesh, dec_mesh = np.meshgrid(projection.ra_grid_deg, projection.dec_grid_deg)
        za, az = _oracle_za_az(ra_mesh, dec_mesh, plan.beam_time_reference_utc_mjd)
        visible = za < np.deg2rad(80.0)
        truth_db = 10.0 * np.log10(power_of(za, az) / 0.8 + 1e-30)
        # The grid-maximum normalisation put the best node at 0 dB here, where
        # the true value is -0.27 dB.
        np.testing.assert_allclose(
            projection.power_db[visible], truth_db[visible], rtol=0, atol=1e-9
        )
        assert np.nanmax(projection.power_db) < -0.1

    def test_half_power_footprint_is_peak_relative(self, tmp_path, monkeypatch):
        simulator = _simulator(tmp_path)
        evaluate, power_of = _gaussian_beam(0.8, 5.0)
        monkeypatch.setattr(BeamSystem, "evaluate_jones", evaluate)
        plan = simulator.plan_observability(
            footprint_step_seconds=60.0,
            snapshot_step_seconds=60.0,
            grid_resolution_deg=0.5,
            lst_start_hours=6.0,
            lst_end_hours=6.0,
        )
        assert len(plan.track_utc_mjd) == 1
        ra_mesh, dec_mesh = np.meshgrid(plan.ra_grid_deg, plan.dec_grid_deg)
        za, az = _oracle_za_az(ra_mesh, dec_mesh, float(plan.track_utc_mjd[0]))
        ratio = power_of(za, az) / 0.8
        decided = np.abs(ratio - 0.5) > 1e-9
        expected = ratio >= 0.5
        mask = plan.snapshots[0].footprint_mask
        np.testing.assert_array_equal(mask[decided], expected[decided])
        np.testing.assert_array_equal(plan.footprint_mask[decided], expected[decided])
        # Closed form: the half-power radius is sigma * sqrt(2 ln 2) = 5.887 deg;
        # an absolute 0.5 threshold gave 4.848 deg.
        radius = np.rad2deg(za[mask]).max()
        assert 5.887 - 0.5 < radius <= 5.887


class TestTimeWeightedVisibleFraction:
    def test_fraction_is_the_trapezoid_share_of_the_window(self, tmp_path):
        simulator = _simulator(tmp_path)
        ras = np.array([355.0, 5.0, 20.0, 40.0])
        decs = np.array([-30.0, -25.0, -35.0, -31.0])
        simulator._sky_model = create_from_arrays(
            ra_rad=np.deg2rad(ras),
            dec_rad=np.deg2rad(decs),
            flux=np.array([4.0, 3.0, 2.0, 1.0]),
            spectral_index=np.zeros(4),
            stokes_q=np.zeros(4),
            stokes_u=np.zeros(4),
            stokes_v=np.zeros(4),
            model_name="fraction_points",
            brightness_conversion="planck",
            precision=PrecisionConfig.double(),
        )
        plan = simulator.plan_observability(
            footprint_model="manual_circular",
            field_radius_deg=10.0,
            include_source_metrics=True,
            footprint_step_seconds=50.0,
            grid_resolution_deg=10.0,
            lst_start_hours=23.5,
            lst_end_hours=2.0096,
        )
        metrics = plan.source_metrics
        assert metrics is not None
        instants = plan.track_utc_mjd
        # Offsets read back from float MJD carry microsecond rounding, hence
        # the 1e-9 tolerance on the trapezoid share below.
        seconds = (instants - instants[0]) * 86400.0
        steps = np.diff(seconds)
        assert steps[-1] < 0.5 * steps[0]  # an uneven last interval
        weights = np.zeros(len(seconds))
        weights[:-1] += steps / 2.0
        weights[1:] += steps / 2.0
        weights /= seconds[-1]
        dense = np.linspace(instants[0], instants[-1], 4001)
        for index in range(len(ras)):
            za, _az = _oracle_za_az(
                np.full(len(instants), metrics.ra_deg[index]),
                np.full(len(instants), metrics.dec_deg[index]),
                instants,
            )
            visible = np.rad2deg(za) <= 10.0
            assert metrics.visible_fraction[index] == pytest.approx(
                float(weights @ visible), abs=1e-9
            )
            za_dense, _ = _oracle_za_az(
                np.full(len(dense), metrics.ra_deg[index]),
                np.full(len(dense), metrics.dec_deg[index]),
                dense,
            )
            truth = float(np.mean(np.rad2deg(za_dense) <= 10.0))
            transitions = int(np.count_nonzero(np.diff(visible.astype(int))))
            assert abs(metrics.visible_fraction[index] - truth) <= (
                transitions * steps[0] / 2.0 / seconds[-1] + 1e-3
            )


class TestLightcurveReadsMapOrderingAndFrame:
    @staticmethod
    def _sky(values, *, frame, nest, nside):
        kwargs = {
            "maps": values[None, :],
            "nside": nside,
            "frequencies": np.array([FREQUENCY_HZ]),
            "coordinate_frame": frame,
        }
        if nest:
            kwargs["ordering"] = "nest"
        return SkyModel(
            healpix=HealpixData(**kwargs),
            model_name="lightcurve_frame",
            brightness_conversion="rayleigh-jeans",
            precision=PrecisionConfig.double(),
        )

    @pytest.mark.parametrize(("frame", "nest"), [("galactic", False), ("icrs", True)])
    def test_matches_a_direct_healpy_and_astropy_oracle(
        self, frame, nest, tmp_path, monkeypatch
    ):
        simulator = _simulator(tmp_path)
        evaluate, power_of = _gaussian_beam(0.6, 12.0)
        monkeypatch.setattr(BeamSystem, "evaluate_jones", evaluate)
        nside = 16
        npix = hp.nside2npix(nside)
        theta, phi = hp.pix2ang(nside, np.arange(npix), nest=nest)
        lon = np.degrees(phi)
        lat = 90.0 - np.degrees(theta)
        if frame == "galactic":
            icrs = SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic").icrs
            ra, dec = icrs.ra.deg, icrs.dec.deg
        else:
            ra, dec = lon, lat
        values = 1.0 + np.cos(np.deg2rad(dec)) * np.cos(np.deg2rad(ra - 40.0)) ** 2
        lst = np.array([0.0, 6.0, 13.5, 20.0])
        epoch = 60_676.0
        result = compute_drift_scan_lightcurve(
            self._sky(values, frame=frame, nest=nest, nside=nside),
            beam_system=simulator.beam_system,
            reference_antenna=simulator.instrument.antennas[0].id,
            location=simulator.instrument.location,
            frequency_hz=FREQUENCY_HZ,
            lst_hours=lst,
            beam_evaluation_time_mjd=epoch,
        )
        for index, target in enumerate(lst):
            with pinned_earth_orientation():
                instant = float(
                    anchor_lst_hours_to_utc_mjd(
                        np.array([target]),
                        location=simulator.instrument.location,
                        not_before_utc_mjd=epoch,
                    )[0]
                )
            za, az = _oracle_za_az(ra, dec, instant)
            beam = np.where(za <= np.pi / 2, power_of(za, az) / 0.6, 0.0)
            # Beam-weighted integral in K sr: each pixel weighs its solid angle.
            assert result.beam_integral[index] == pytest.approx(
                float(np.sum(values * beam)) * 4.0 * np.pi / npix, rel=1e-10
            )
        assert result.beam_integral_unit == "K sr"


class TestOverlayIsPlacedInTheAxesFrame:
    def test_tracks_land_on_their_galactic_positions(self, tmp_path):
        import matplotlib.pyplot as plt

        from radiosim.visualization import plot_healpix_map

        simulator = _simulator(tmp_path)
        plan = simulator.plan_observability(
            footprint_step_seconds=60.0, grid_resolution_deg=10.0
        )
        nside = 8
        sky = SkyModel(
            healpix=HealpixData(
                maps=np.ones((1, hp.nside2npix(nside))),
                nside=nside,
                frequencies=np.array([FREQUENCY_HZ]),
                coordinate_frame="icrs",
            ),
            model_name="overlay_frame",
            brightness_conversion="rayleigh-jeans",
            precision=PrecisionConfig.double(),
        )
        fig = plot_healpix_map(sky, frequency=FREQUENCY_HZ, log_scale=False, coord="G")
        ax = next(a for a in fig.axes if hasattr(a, "projplot"))
        before = len(ax.collections)
        draw_observability_overlay(fig, plan, draw_tracks=True, draw_beam=False)
        drawn = np.asarray(ax.collections[before].get_offsets())
        galactic = SkyCoord(
            plan.track_ra_deg * u.deg, plan.track_dec_deg * u.deg
        ).galactic
        x, y = ax.proj.ang2xy(galactic.l.deg, galactic.b.deg, lonlat=True)
        # healpy's equatorial-to-Galactic matrix is FK5-based; ICRS differs by
        # tens of milliarcseconds, far below 1e-5 of the projection's unit.
        np.testing.assert_allclose(drawn[:, 0], np.ravel(x), atol=1e-5)
        np.testing.assert_allclose(drawn[:, 1], np.ravel(y), atol=1e-5)
        plt.close(fig)

    def test_axes_without_a_frame_are_refused(self, tmp_path):
        import matplotlib.pyplot as plt

        plan = _simulator(tmp_path).plan_observability(
            footprint_step_seconds=60.0, grid_resolution_deg=10.0
        )
        fig = plt.figure()
        hp.mollview(np.zeros(12), fig=fig.number)
        with pytest.raises(ValueError, match="declares no coordinate frame"):
            draw_observability_overlay(fig, plan)
        plt.close(fig)


class TestLightcurveBeamIntegralUnits:
    @pytest.mark.parametrize("unit", ["K", "Jy/sr"])
    def test_uniform_sky_gives_brightness_times_beam_solid_angle(
        self, unit, tmp_path, monkeypatch
    ):
        from scipy.integrate import quad

        simulator = _simulator(tmp_path)
        sigma_deg = 10.0
        evaluate, _power = _gaussian_beam(1.0, sigma_deg)
        monkeypatch.setattr(BeamSystem, "evaluate_jones", evaluate)
        sigma = math.radians(sigma_deg)
        solid_angle, _error = quad(
            lambda theta: (
                2.0 * math.pi * math.exp(-0.5 * (theta / sigma) ** 2) * math.sin(theta)
            ),
            0.0,
            math.pi / 2.0,
        )
        brightness_k = 7.0
        # A Jy/sr map is held in K: 7 K written as Jy/sr through the
        # Rayleigh-Jeans relation I = 2 k T nu^2 / c^2.
        written = (
            brightness_k
            if unit == "K"
            else 2.0
            * 1.380649e-23
            * brightness_k
            * FREQUENCY_HZ**2
            / 299_792_458.0**2
            / 1e-26
        )
        integrals = []
        for nside in (32, 64):
            sky = SkyModel(
                healpix=HealpixData(
                    maps=np.full((1, hp.nside2npix(nside)), written),
                    nside=nside,
                    frequencies=np.array([FREQUENCY_HZ]),
                    i_unit=unit,
                ),
                model_name="uniform_units",
                brightness_conversion="rayleigh-jeans",
                precision=PrecisionConfig.double(),
            )
            result = compute_drift_scan_lightcurve(
                sky,
                beam_system=simulator.beam_system,
                reference_antenna=simulator.instrument.antennas[0].id,
                location=simulator.instrument.location,
                frequency_hz=FREQUENCY_HZ,
                lst_hours=np.array([3.0]),
                beam_evaluation_time_mjd=60_676.0,
                area_normalize=True,
            )
            assert result.beam_integral_unit == "K sr"
            assert result.mean_brightness[0] == pytest.approx(brightness_k, rel=1e-9)
            integrals.append(float(result.beam_integral[0]))
        # Brightness x beam solid angle, independent of nside (it was the
        # pixel sum, which grew from 4.1 at nside 8 to 26.9 at nside 32 for a
        # 1 K sky).
        for value in integrals:
            assert value == pytest.approx(brightness_k * solid_angle, rel=2e-3)
