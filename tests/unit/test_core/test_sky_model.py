"""Tests for the public SkyModel API."""

import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    BrightnessConversion,
    HealpixData,
    PointSourceData,
    SkyCoverage,
    SkyRegion,
    create_from_arrays,
    create_test_sources,
    materialize_healpix_model,
    materialize_point_sources_model,
    prepare_sky_model,
    with_memmap_backing,
)
from radiosim.core.sky.containers.model import SkyFormat, SkyModel
from radiosim.core.sky.containers.point import PointMetadata, PointMorphology
from radiosim.core.sky.diagnostics.discovery import estimate_healpix_memory
from radiosim.core.sky.loaders import load_test_sources
from radiosim.core.sky.operations.factories import create_empty
from radiosim.core.sky.support.frequencies import OffGridFrequencyError


@pytest.fixture
def precision():
    return PrecisionConfig.double()


@pytest.fixture
def observation_frequencies():
    return np.arange(100e6, 106e6, 1e6, dtype=np.float64)


def make_point_model(
    *,
    n: int = 8,
    precision: PrecisionConfig | None = None,
    reference_frequency: float | None = 100e6,
    model_name: str = "point",
    seed: int = 0,
) -> SkyModel:
    rng = np.random.default_rng(seed)
    return create_from_arrays(
        ra_rad=rng.uniform(0, 2 * np.pi, n),
        dec_rad=rng.uniform(-np.pi / 2, np.pi / 2, n),
        flux=rng.uniform(1.0, 10.0, n),
        spectral_index=np.full(n, -0.7),
        stokes_q=np.zeros(n),
        stokes_u=np.zeros(n),
        stokes_v=np.zeros(n),
        reference_frequency=reference_frequency,
        model_name=model_name,
        precision=precision,
    )


def make_healpix_model(
    *,
    nside: int = 8,
    freqs: np.ndarray | None = None,
    precision: PrecisionConfig | None = None,
    model_name: str = "healpix",
    include_pol: bool = False,
    coordinate_frame: str = "icrs",
    dtype: np.dtype | type = np.float32,
) -> SkyModel:
    if freqs is None:
        freqs = np.array([100e6, 101e6], dtype=np.float64)
    npix = hp.nside2npix(nside)
    maps = np.ones((len(freqs), npix), dtype=dtype)
    q_maps = np.full((len(freqs), npix), 0.1, dtype=dtype) if include_pol else None
    u_maps = np.full((len(freqs), npix), 0.05, dtype=dtype) if include_pol else None
    v_maps = np.full((len(freqs), npix), 0.01, dtype=dtype) if include_pol else None
    return SkyModel(
        healpix=HealpixData(
            maps=maps,
            nside=nside,
            frequencies=freqs,
            coordinate_frame=coordinate_frame,
            q_maps=q_maps,
            u_maps=u_maps,
            v_maps=v_maps,
        ),
        reference_frequency=float(freqs[0]),
        model_name=model_name,
        precision=precision,
    )


@pytest.fixture
def test_sky(precision):
    return make_point_model(n=50, precision=precision, model_name="test")


class TestPostInitValidation:
    def test_requires_payload(self):
        with pytest.raises(ValueError, match="requires at least one payload"):
            SkyModel()

    def test_precision_is_required(self):
        with pytest.raises(ValueError, match="explicit PrecisionConfig"):
            SkyModel(point=PointSourceData.empty())

    def test_point_payload_validation_is_strict(self):
        with pytest.raises(ValueError, match="expected 5"):
            PointSourceData(
                ra_rad=np.zeros(5),
                dec_rad=np.zeros(4),
                flux=np.ones(5),
                spectral_index=np.zeros(5),
                stokes_q=np.zeros(5),
                stokes_u=np.zeros(5),
                stokes_v=np.zeros(5),
                ref_freq=np.full(5, 100e6),
            )

    def test_morphology_validation_is_strict(self):
        with pytest.raises(ValueError, match="morphology has 4 sources, expected 5"):
            PointSourceData(
                ra_rad=np.zeros(5),
                dec_rad=np.zeros(5),
                flux=np.ones(5),
                spectral_index=np.zeros(5),
                stokes_q=np.zeros(5),
                stokes_u=np.zeros(5),
                stokes_v=np.zeros(5),
                ref_freq=np.full(5, 100e6),
                morphology=PointMorphology(
                    major_arcsec=np.ones(4),
                    minor_arcsec=np.ones(4),
                    pa_deg=np.zeros(4),
                ),
            )

    def test_point_metadata_validation_is_strict(self):
        with pytest.raises(ValueError, match="metadata has 4 sources, expected 5"):
            PointSourceData(
                ra_rad=np.zeros(5),
                dec_rad=np.zeros(5),
                flux=np.ones(5),
                spectral_index=np.zeros(5),
                stokes_q=np.zeros(5),
                stokes_u=np.zeros(5),
                stokes_v=np.zeros(5),
                ref_freq=np.full(5, 100e6),
                metadata=PointMetadata(
                    extra_columns={"catalog": np.array(["a", "b", "c", "d"])},
                ),
            )

    def test_healpix_requires_matching_frequency_axis(self):
        with pytest.raises(ValueError, match="channels"):
            HealpixData(
                maps=np.ones((2, hp.nside2npix(8)), dtype=np.float32),
                nside=8,
                frequencies=np.array([100e6]),
            )


class TestBasicBehavior:
    def test_no_active_mode_surface(self, test_sky):
        assert not hasattr(test_sky, "mode")
        assert not hasattr(test_sky, "native_format")
        assert not hasattr(test_sky, "active_representation")

    def test_create_test_sources_basic(self, precision):
        sky = create_test_sources(
            num_sources=20,
            flux_range=(1.0, 5.0),
            dec_deg=-30.0,
            spectral_index=-0.8,
            reference_frequency=150e6,
            precision=precision,
        )
        assert SkyFormat.POINT_SOURCES in sky.formats
        assert sky.formats == {SkyFormat.POINT_SOURCES}
        assert sky.n_point_sources == 20
        assert np.allclose(sky.point.spectral_index, -0.8)

    def test_healpix_carries_per_stokes_unit_metadata(self, precision):
        sky = make_healpix_model(precision=precision, include_pol=True)
        assert sky.healpix.i_unit == "K"
        assert sky.healpix.q_unit == "K"
        assert sky.healpix.i_brightness_conversion == "rayleigh-jeans"
        assert sky.healpix.q_brightness_conversion == "rayleigh-jeans"

    def test_typed_loader_replaces_from_catalog(self, precision):
        sky = load_test_sources(
            num_sources=4,
            reference_frequency_hz=100e6,
            precision=precision,
        )
        assert sky.n_point_sources == 4
        assert np.array_equal(sky.point.ref_freq, np.full(4, 100e6))

    def test_typed_loader_requires_precision_keyword(self):
        with pytest.raises(TypeError, match="precision"):
            load_test_sources()

    def test_removed_compatibility_wrappers(self):
        assert not hasattr(SkyModel, "with_healpix_maps")
        assert not hasattr(SkyModel, "with_representation")
        assert not hasattr(SkyModel, "materialize_healpix")
        assert not hasattr(SkyModel, "materialize_point_sources")
        assert not hasattr(SkyModel, "with_memmap_backing")
        assert not hasattr(SkyModel, "plot")
        assert not hasattr(SkyModel, "save")

    def test_functional_operations_surface(self, precision, tmp_path):
        point = make_point_model(n=4, precision=precision)
        healpix = materialize_healpix_model(
            point,
            nside=8,
            frequencies=np.array([100e6]),
        )
        recovered = materialize_point_sources_model(
            make_healpix_model(precision=precision),
            frequency=100e6,
            lossy=True,
        )
        mapped = with_memmap_backing(healpix, str(tmp_path))

        assert healpix.healpix is not None
        assert recovered.point is not None
        assert isinstance(mapped.healpix.maps, np.memmap)


class TestMaterialization:
    def test_materialize_healpix_preserves_point_payload(
        self, test_sky, observation_frequencies
    ):
        sky = materialize_healpix_model(
            test_sky,
            nside=16,
            frequencies=observation_frequencies,
            clear_other=False,
        )
        assert sky is not test_sky
        assert sky.point is not None
        assert sky.healpix is not None
        assert sky.formats == {SkyFormat.POINT_SOURCES, SkyFormat.HEALPIX}
        assert sky.n_healpix_pixels == hp.nside2npix(16)

    def test_materialize_healpix_needs_a_reference_only_for_a_spectrum(self, precision):
        with pytest.raises(ValueError, match="no positive reference frequency"):
            make_point_model(n=5, precision=precision, reference_frequency=None)
        flat = create_test_sources(num_sources=5, precision=precision)
        maps = materialize_healpix_model(
            flat, nside=16, frequencies=np.array([100e6])
        ).healpix.maps
        assert int(np.sum(maps > 0)) == 5

    def test_empty_point_model_cannot_become_healpix_and_says_so(self, precision):
        """An empty model has a reference frequency; what it lacks is sources."""
        empty = create_empty(
            "nvss", "rayleigh-jeans", precision=precision, reference_frequency=1.4e9
        )
        for convert in (
            lambda: materialize_healpix_model(
                empty, nside=8, frequencies=np.array([100e6])
            ),
            lambda: prepare_sky_model(
                [empty],
                representation="healpix_map",
                nside=8,
                frequencies=np.array([100e6]),
                precision=precision,
            ),
        ):
            with pytest.raises(ValueError, match="holds 0 sources") as raised:
                convert()
            assert "'nvss'" in str(raised.value)
            assert "ref_frequency" not in str(raised.value)

    def test_materialize_healpix_uses_per_source_reference_frequencies(self, precision):
        sky = create_from_arrays(
            ra_rad=np.array([0.0, 1.0]),
            dec_rad=np.array([0.1, -0.1]),
            flux=np.array([1.0, 2.0]),
            spectral_index=np.array([0.0, -0.7]),
            ref_freq=np.array([100e6, 200e6]),
            reference_frequency=None,
            precision=precision,
        )

        hp_sky = materialize_healpix_model(sky, nside=8, frequencies=np.array([100e6]))

        assert hp_sky.healpix is not None
        assert hp_sky.healpix.maps.shape == (1, hp.nside2npix(8))

    def test_counts_per_representation(self, test_sky, observation_frequencies):
        hp_sky = materialize_healpix_model(
            test_sky,
            nside=8,
            frequencies=observation_frequencies,
            clear_other=False,
        )
        assert hp_sky.n_point_sources == test_sky.n_point_sources
        assert hp_sky.n_sky_elements_for("point_sources") == test_sky.n_point_sources
        assert hp_sky.n_sky_elements_for("healpix_map") == hp_sky.n_healpix_pixels

    def test_materialize_point_sources_requires_explicit_lossy_opt_in(self, precision):
        sky = make_healpix_model(precision=precision)
        with pytest.raises(ValueError, match="lossy"):
            materialize_point_sources_model(sky, frequency=100e6)

    def test_materialize_point_sources_from_healpix(self, precision):
        sky = make_healpix_model(precision=precision, include_pol=True)
        point = materialize_point_sources_model(
            sky, frequency=100e6, lossy=True, clear_other=False
        )
        assert point.formats == {SkyFormat.POINT_SOURCES, SkyFormat.HEALPIX}
        assert point.point is not None
        assert point.healpix is not None
        assert point.n_point_sources > 0

    def test_materialize_point_sources_flux_limit_handles_optional_arrays(
        self, precision
    ):
        sky = make_healpix_model(precision=precision)
        point = materialize_point_sources_model(
            sky,
            frequency=100e6,
            flux_limit=1e6,
            lossy=True,
        )
        assert point.n_point_sources == 0


class TestFilteringAndAccessors:
    def test_filter_region_filters_both_payloads(
        self, test_sky, observation_frequencies
    ):
        hp_sky = materialize_healpix_model(
            test_sky,
            nside=8,
            frequencies=observation_frequencies,
            clear_other=False,
        )
        region = SkyRegion.sky_circle(
            np.rad2deg(test_sky.point.ra_rad[0]),
            np.rad2deg(test_sky.point.dec_rad[0]),
            2.0,
        )
        filtered = hp_sky.filter_region(region)
        assert filtered.point is not None
        assert filtered.healpix is not None
        assert filtered.n_point_sources <= hp_sky.n_point_sources
        assert np.count_nonzero(filtered.healpix.maps) <= np.count_nonzero(
            hp_sky.healpix.maps
        )

    @pytest.mark.parametrize(
        "region",
        [
            SkyRegion.coordinate_range(0.0, 360.0, -90.0, 90.0),
            SkyRegion.sky_circle(10.0, -20.0, 180.0),
        ],
        ids=["coordinate-range", "circle-180"],
    )
    def test_filter_region_to_the_whole_sky_stays_full_sky(
        self,
        test_sky: SkyModel,
        observation_frequencies: np.ndarray,
        region: SkyRegion,
    ) -> None:
        """Parent: ``SkyProvenance`` refused the PARTIAL_SKY coverage the
        filter set beside a footprint of every pixel."""
        hp_sky = materialize_healpix_model(
            test_sky,
            nside=8,
            frequencies=observation_frequencies,
            clear_other=False,
        )
        hp_sky = hp_sky.replace(
            provenance=hp_sky.provenance.replace(sky_coverage=SkyCoverage.FULL_SKY)
        )
        filtered = hp_sky.filter_region(region)
        assert filtered.provenance.sky_coverage is SkyCoverage.FULL_SKY
        assert filtered.provenance.coverage_fraction == 1.0
        assert filtered.provenance.coverage_footprint is None
        assert filtered.provenance.monopole_k is None
        assert filtered.n_point_sources == hp_sky.n_point_sources
        assert filtered.healpix is not None and hp_sky.healpix is not None
        np.testing.assert_array_equal(
            np.asarray(filtered.healpix.to_dense().maps),
            np.asarray(hp_sky.healpix.to_dense().maps),
        )

    def test_as_point_source_arrays_requires_point_payload(self, precision):
        sky = make_healpix_model(precision=precision)
        with pytest.raises(ValueError, match="materialize_point_sources_model"):
            sky.as_point_source_arrays()

    def test_frequency_accessors(self, precision):
        freqs = np.array([100e6, 102e6], dtype=np.float64)
        sky = make_healpix_model(freqs=freqs, precision=precision)
        # D10: a channel within 1 Hz matches; anything further is refused.
        assert sky.healpix.resolve_frequency_index(102e6 - 0.5) == 1
        with pytest.raises(OffGridFrequencyError, match="101900000"):
            sky.healpix.resolve_frequency_index(101.9e6)
        np.testing.assert_array_equal(
            sky.healpix.get_map_at_frequency(100e6), sky.healpix.maps[0]
        )
        maps, returned_freqs = sky.healpix.get_multifreq_maps()
        assert sky.healpix.nside == 8
        np.testing.assert_array_equal(maps, sky.healpix.maps)
        np.testing.assert_array_equal(returned_freqs, freqs)

    def test_pixel_helpers(self, precision):
        sky = make_healpix_model(nside=4, precision=precision)
        coords = sky.healpix.pixel_coords
        assert isinstance(coords, SkyCoord)
        assert len(coords) == hp.nside2npix(4)
        assert sky.healpix.pixel_solid_angle == pytest.approx(
            4 * np.pi / hp.nside2npix(4)
        )

    def test_pixel_helpers_honor_galactic_frame(self, precision):
        sky = make_healpix_model(
            nside=4,
            precision=precision,
            coordinate_frame="galactic",
        )
        coords = sky.healpix.pixel_coords

        assert coords.frame.name == "galactic"
        assert len(coords) == hp.nside2npix(4)

    def test_has_polarized_healpix_maps(self, precision):
        assert not make_healpix_model(precision=precision).has_polarized_healpix_maps
        assert make_healpix_model(
            precision=precision, include_pol=True
        ).has_polarized_healpix_maps


class TestMemmapAndEquality:
    def test_with_memmap_backing(self, precision, tmp_path):
        sky = make_healpix_model(precision=precision, coordinate_frame="galactic")
        mapped = with_memmap_backing(sky, str(tmp_path))
        assert isinstance(mapped.healpix.maps, np.memmap)
        assert (tmp_path / "i_maps.dat").exists()
        assert mapped.healpix.coordinate_frame == "galactic"

    def test_repr_and_memory_estimate(self, precision):
        sky = make_healpix_model(precision=precision, coordinate_frame="galactic")
        rep = repr(sky)
        assert "nside=8" in rep
        assert "frame='galactic'" in rep
        estimate = estimate_healpix_memory(8, len(sky.healpix.frequencies), np.float32)
        assert estimate["total_mb"] >= 0

    def test_repr_uses_actual_healpix_storage_bytes(self, precision):
        sky = make_healpix_model(
            nside=64,
            precision=precision,
            coordinate_frame="galactic",
            dtype=np.float64,
        )
        actual_mb = sky.healpix.maps.nbytes / 1e6
        rep = repr(sky)
        assert f"memory={actual_mb:.1f}MB" in rep

    def test_value_equality_and_closeness(self, precision):
        sky_a = make_point_model(n=5, precision=precision, seed=1)
        sky_b = make_point_model(n=5, precision=precision, seed=1)
        sky_c = make_point_model(n=5, precision=precision, seed=2)
        assert sky_a == sky_b
        assert sky_a.is_close(sky_b)
        assert sky_a != sky_c

    def test_healpix_equality_includes_coordinate_frame(self, precision):
        sky_icrs = make_healpix_model(precision=precision, coordinate_frame="icrs")
        sky_gal = make_healpix_model(precision=precision, coordinate_frame="galactic")

        assert sky_icrs != sky_gal
        assert not sky_icrs.is_close(sky_gal)

    def test_eq_is_bit_exact_across_precisions(self):
        """``==`` is bit-exact: f32 and f64 versions of the same logical sky
        compare as unequal even when the only differences are representation
        error.  ``is_close`` is the appropriate tool for cross-precision
        comparisons."""
        f32 = PrecisionConfig.mixed()
        f64 = PrecisionConfig.extended()
        sky_f32 = make_point_model(n=5, precision=f32, seed=42)
        sky_f64 = make_point_model(n=5, precision=f64, seed=42)
        # The two models hold the same logical sky; their array dtypes differ.
        assert sky_f32 != sky_f64
        assert sky_f32.is_close(sky_f64)

    def test_eq_round_trips_through_replace(self, precision):
        """A no-op ``replace`` must produce an instance that compares equal."""
        sky = make_point_model(n=4, precision=precision, seed=7)
        assert sky == sky.replace()

    def test_polarization_brightness_conversion_defaults_to_rj(self, precision):
        sky = make_point_model(n=2, precision=precision, seed=1)
        assert (
            sky.polarization_brightness_conversion
            is BrightnessConversion.RAYLEIGH_JEANS
        )

    def test_polarization_brightness_conversion_round_trips(self, precision):
        sky = make_point_model(n=2, precision=precision, seed=1)
        flipped = sky.replace(
            polarization_brightness_conversion=BrightnessConversion.PLANCK
        )
        assert flipped.polarization_brightness_conversion is BrightnessConversion.PLANCK
        # Original is untouched.
        assert (
            sky.polarization_brightness_conversion
            is BrightnessConversion.RAYLEIGH_JEANS
        )

    def test_polarization_brightness_conversion_string_is_coerced(self, precision):
        """Strings are coerced to the BrightnessConversion enum."""
        sky_pol = make_point_model(n=2, precision=precision, seed=1).replace(
            polarization_brightness_conversion="planck"
        )
        assert sky_pol.polarization_brightness_conversion is BrightnessConversion.PLANCK

    def test_polarization_brightness_conversion_rejects_unknown(self, precision):
        sky = make_point_model(n=2, precision=precision, seed=1)
        with pytest.raises(ValueError, match="polarization_brightness_conversion"):
            sky.replace(polarization_brightness_conversion="bogus")


class TestRandomTestSourceDistribution:
    """``create_test_sources(distribution="random")`` is uniform on the sphere.

    Expected values come from the closed-form law: in a declination band
    ``[lo, hi]`` the solid-angle CDF is
    ``F(dec) = (sin dec - sin lo) / (sin hi - sin lo)``, so ten bins with edges
    at equal steps of ``sin dec`` each hold a tenth of the sources, and the
    full-sky fraction beyond ``|dec| = 60`` deg is ``1 - sin 60``.  The
    right-ascension and flux pins are literal values recorded from the
    generator before the declination law was corrected (commit ``1b620fd``),
    when it drew declination uniform in degrees from the same stream.
    """

    _N = 200_000
    _SEED = 20261126
    # chi-square (9 dof) and KS thresholds, both at a false-alarm rate of 1e-6.
    _P_FLOOR = 1e-6

    @staticmethod
    def _draw(n, seed, dec_deg, dec_range_deg, precision=None):
        return create_test_sources(
            num_sources=n,
            distribution="random",
            seed=seed,
            dec_deg=dec_deg,
            dec_range_deg=dec_range_deg,
            precision=precision or PrecisionConfig.double(),
        )

    def test_full_sky_fraction_beyond_sixty_degrees(self):
        sky = self._draw(self._N, self._SEED, 0.0, 90.0)
        dec = np.asarray(sky.point.dec_rad, dtype=np.float64)
        expected = 1.0 - np.sin(np.deg2rad(60.0))  # 0.1339746
        measured = float(np.mean(np.abs(dec) > np.deg2rad(60.0)))
        sigma = np.sqrt(expected * (1.0 - expected) / self._N)
        assert abs(measured - expected) < 5.0 * sigma, (measured, expected)

    @pytest.mark.parametrize(
        ("dec_deg", "dec_range_deg", "lo", "hi"),
        [
            pytest.param(0.0, 90.0, -90.0, 90.0, id="full-sky"),
            pytest.param(-30.0, None, -40.0, -20.0, id="default-band"),
            pytest.param(80.0, 20.0, 60.0, 90.0, id="clipped-at-north-pole"),
            pytest.param(-75.0, 30.0, -90.0, -45.0, id="clipped-at-south-pole"),
            pytest.param(20.0, 15.0, 5.0, 35.0, id="northern-hemisphere"),
        ],
    )
    def test_declination_follows_the_solid_angle_law(
        self, dec_deg, dec_range_deg, lo, hi
    ):
        from scipy import stats

        sky = self._draw(self._N, self._SEED, dec_deg, dec_range_deg)
        dec = np.asarray(sky.point.dec_rad, dtype=np.float64)
        sin_lo, sin_hi = np.sin(np.deg2rad(lo)), np.sin(np.deg2rad(hi))

        edges = np.arcsin(np.linspace(sin_lo, sin_hi, 11))
        counts, _ = np.histogram(dec, bins=edges)
        expected = self._N / 10.0
        chi2 = float(np.sum((counts - expected) ** 2 / expected))
        assert stats.chi2.sf(chi2, 9) > self._P_FLOOR, (chi2, counts)

        ks = stats.kstest(dec, lambda d: (np.sin(d) - sin_lo) / (sin_hi - sin_lo))
        assert ks.pvalue > self._P_FLOOR, ks

    # Declination dtypes per preset: source positions are part of the phase
    # path and are float64 under every preset (owner decision D08).
    @pytest.mark.parametrize(
        ("precision_name", "dtype"),
        [("double", np.float64), ("mixed", np.float64), ("single", np.float64)],
    )
    @pytest.mark.parametrize(
        ("dec_deg", "dec_range_deg", "lo", "hi"),
        [
            (0.0, 90.0, -90.0, 90.0),
            (-30.0, None, -40.0, -20.0),
            (85.0, 10.0, 75.0, 90.0),
            (-85.0, 10.0, -90.0, -75.0),
            (90.0, 30.0, 60.0, 90.0),
            (-90.0, 30.0, -90.0, -60.0),
            # Narrow bands, where rounding through arcsin(sin(.)) left the band.
            (90.0, 3e-5, 90.0 - 3e-5, 90.0),
            (-90.0, 3e-5, -90.0, -90.0 + 3e-5),
            (85.0, 1e-12, 85.0 - 1e-12, 85.0 + 1e-12),
        ],
    )
    def test_every_declination_lies_in_the_closed_band(
        self, precision_name, dtype, dec_deg, dec_range_deg, lo, hi
    ):
        precision = getattr(PrecisionConfig, precision_name)()
        sky = self._draw(50_000, 3, dec_deg, dec_range_deg, precision)
        bounds = SkyModel.deg_to_rad_at_precision(np.array([lo, hi]), precision)
        dec = sky.point.dec_rad
        assert dec.dtype == bounds.dtype == dtype
        assert np.all(np.isfinite(dec))
        assert dec.min() >= bounds[0]
        assert dec.max() <= bounds[1]

    @pytest.mark.parametrize("dec_deg", [-45.0, 90.0, -90.0, 0.0])
    def test_zero_width_band_is_a_ring(self, dec_deg, precision):
        sky = self._draw(7, 5, dec_deg, 0.0)
        ring = SkyModel.deg_to_rad_at_precision(np.full(7, dec_deg), precision)
        assert np.array_equal(sky.point.dec_rad, ring)

    @pytest.mark.parametrize("num_sources", [1, 4])
    @pytest.mark.parametrize(
        ("dec_deg", "dec_range_deg"),
        [
            pytest.param(100.0, 5.0, id="centre-beyond-north-pole"),
            pytest.param(-100.0, 5.0, id="centre-beyond-south-pole"),
            pytest.param(90.0000001, 0.0, id="ring-just-beyond-north-pole"),
            pytest.param(-90.0000001, 0.0, id="ring-just-beyond-south-pole"),
            pytest.param(110.0, None, id="default-band-beyond-north-pole"),
            pytest.param(-110.0, None, id="default-band-beyond-south-pole"),
            pytest.param(-30.0, -5.0, id="negative-half-width"),
            pytest.param(-30.0, -200.0, id="negative-half-width-past-the-poles"),
            pytest.param(90.0, -5.0, id="negative-half-width-at-the-pole"),
            pytest.param(np.inf, 5.0, id="centre-inf"),
            pytest.param(-np.inf, 5.0, id="centre-minus-inf"),
            pytest.param(-30.0, -np.inf, id="half-width-minus-inf"),
        ],
    )
    def test_empty_declination_band_is_rejected(
        self, num_sources, dec_deg, dec_range_deg, precision
    ):
        if not np.isfinite(dec_deg):
            message = "dec_deg must be a finite declination"
        elif dec_range_deg is not None and dec_range_deg < 0.0:
            message = "needs a finite dec_range_deg >= 0"
        else:
            message = "empty declination band: dec_deg must lie in"
        with pytest.raises(ValueError, match=message):
            self._draw(num_sources, 1, dec_deg, dec_range_deg, precision)

    def test_empty_declination_band_is_rejected_before_any_draw(
        self, precision, monkeypatch
    ):
        def no_generator(*_args, **_kwargs):
            raise AssertionError("a generator was created for an empty band")

        monkeypatch.setattr(np.random, "default_rng", no_generator)
        monkeypatch.setattr(np.random, "SeedSequence", no_generator)
        for seed in (None, 1):
            with pytest.raises(ValueError, match="empty declination band"):
                self._draw(4, seed, 100.0, 5.0, precision)

    # The centre may lie beyond a pole as long as the band still reaches it.
    @pytest.mark.parametrize(
        ("dec_deg", "dec_range_deg", "lo", "hi"),
        [(95.0, 10.0, 85.0, 90.0), (-95.0, 10.0, -90.0, -85.0)],
    )
    def test_band_reaching_back_over_a_pole_is_accepted(
        self, dec_deg, dec_range_deg, lo, hi
    ):
        dec = self._draw(1000, 3, dec_deg, dec_range_deg).point.dec_rad
        assert np.deg2rad(lo) <= dec.min() < dec.max() <= np.deg2rad(hi)

    def test_one_source_lies_in_the_default_band(self, precision):
        sky = self._draw(1, 0, -30.0, None)
        assert sky.n_point_sources == 1
        assert np.deg2rad(-40.0) <= sky.point.dec_rad[0] <= np.deg2rad(-20.0)

    # (seed, num_sources, dec_deg, dec_range_deg, flux_range): ra_rad, flux,
    # recorded from the parent commit's generator.
    _PARENT_PINS = [
        (
            (0, 1, -30.0, None, (1.0, 10.0)),
            [4.002148315014479],
            [1.368761715425752],
        ),
        (
            (42, 5, -30.72, 10.0, (1.0, 5.0)),
            [
                4.862909272689599,
                2.7575545642879966,
                5.394729835162153,
                4.381692553882582,
                0.59173372851682,
            ],
            [
                2.483192096930325,
                4.707059955394407,
                3.575460480322658,
                4.29104645308332,
                2.7736567953093245,
            ],
        ),
        (
            (7, 4, 0.0, 90.0, (1.0, 10.0)),
            [
                3.9275906513550116,
                5.637360571650786,
                4.873776931938056,
                1.4150185072200883,
            ],
            [
                8.173624858768417,
                5.211414575593487,
                3.727291841373822,
                3.5058305089069597,
            ],
        ),
        (
            (12345, 3, 80.0, 20.0, (1.0, 10.0)),
            [1.428394356158369, 1.9902513459909195, 5.009994925965566],
            [6.384778782284709, 2.68060767043342, 7.054804396131591],
        ),
        (
            (2026, 3, -45.0, 0.0, (1.0, 10.0)),
            [1.1242805922284174, 4.020693000692235, 2.9359339525740427],
            [9.146294530094565, 2.596178726407438, 6.875063224166188],
        ),
    ]

    @pytest.mark.parametrize(("case", "ra_rad", "flux"), _PARENT_PINS)
    def test_right_ascension_and_flux_are_unchanged_for_a_seed(
        self, case, ra_rad, flux, precision
    ):
        seed, n, dec_deg, dec_range_deg, flux_range = case
        sky = create_test_sources(
            num_sources=n,
            distribution="random",
            seed=seed,
            dec_deg=dec_deg,
            dec_range_deg=dec_range_deg,
            flux_range=flux_range,
            precision=precision,
        )
        assert np.array_equal(sky.point.ra_rad, np.array(ra_rad))
        assert np.array_equal(sky.point.flux, np.array(flux))
        assert sky.provenance.rng_seed == seed

    def test_uniform_distribution_is_a_deterministic_ring(self, precision):
        sky = create_test_sources(
            num_sources=4, dec_deg=-30.0, flux_range=(1.0, 4.0), precision=precision
        )
        assert np.array_equal(
            sky.point.ra_rad,
            SkyModel.deg_to_rad_at_precision(
                np.array([0.0, 90.0, 180.0, 270.0]), precision
            ),
        )
        assert np.array_equal(
            sky.point.dec_rad,
            SkyModel.deg_to_rad_at_precision(np.full(4, -30.0), precision),
        )
        assert np.array_equal(sky.point.flux, np.array([1.0, 2.0, 3.0, 4.0]))
