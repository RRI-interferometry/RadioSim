"""Reference frequency of synthetic and custom point sources.

Expected values are closed forms. A source of flux ``S`` at ``nu0`` with
spectral index ``alpha`` has ``S (nu / nu0) ** alpha`` at ``nu`` in every
representation, for any number of sky entries, whatever channel comes first;
``alpha`` is chosen so that ``(nu / nu0) ** alpha`` is a short fraction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from radiosim.api import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    create_from_arrays,
    create_test_sources,
    load_test_sources,
    prepare_sky_model,
    realistic_foreground_sky,
)
from radiosim.core.sky.combine import combine_healpix
from radiosim.core.sky.containers import (
    MonopoleConvention,
    PointPolarization,
    PointSourceData,
    PointSpectrum,
    SkyProvenance,
)
from radiosim.core.sky.containers.model import SkyModel
from radiosim.core.sky.containers.spectral import (
    evaluate_point_flux_at_freq,
    per_source_reference_frequencies,
)
from radiosim.core.sky.loaders import load_bbs, load_pyradiosky_file
from radiosim.core.sky.operations.operations import materialize_healpix_model
from radiosim.io.config import (
    RadioSimConfig,
    collect_semantic_issues,
    parse_sky_source_config,
)
from tests.fixtures.configs import valid_config_mapping

PRECISION = PrecisionConfig.double()
NU0 = 150e6


def _point(n: int = 3, **columns: Any) -> PointSourceData:
    values: dict[str, Any] = {
        "ra_rad": np.linspace(0.1, 1.0, n),
        "dec_rad": np.linspace(-0.6, -0.4, n),
        "flux": np.full(n, 2.0),
        "spectral_index": np.zeros(n),
        "stokes_q": np.zeros(n),
        "stokes_u": np.zeros(n),
        "stokes_v": np.zeros(n),
        "ref_freq": np.zeros(n),
    }
    values.update(columns)
    return PointSourceData(**values)


def _stokes_i(sky: SkyModel, frequency: float) -> np.ndarray:
    a = sky.as_point_source_arrays()
    return evaluate_point_flux_at_freq(
        a["flux"],
        a["stokes_q"],
        a["stokes_u"],
        a["stokes_v"],
        a["spectral_index"],
        a["spectral_coeffs"],
        a["ref_freq"],
        a["rotation_measure"],
        a["per_channel_flux"],
        a["per_channel_stokes_q"],
        a["per_channel_stokes_u"],
        a["per_channel_stokes_v"],
        a["channel_frequencies"],
        frequency,
        ordinary_polynomial_mask=a["ordinary_polynomial_mask"],
    )[0]


class TestContainerRequiresAReferenceFrequency:
    _TERMS = {
        "spectral_index": {"spectral_index": np.array([0.0, -0.7, 0.0])},
        "tiny-spectral-index": {"spectral_index": np.array([0.0, 5e-324, 0.0])},
        "nan-spectral-index": {"spectral_index": np.array([0.0, np.nan, 0.0])},
        "log-polynomial-curvature": {
            "spectral_coeffs": np.array([[0.0, 0.0], [0.0, 0.2], [0.0, 0.0]])
        },
        "ordinary-polynomial": {
            "spectral_coeffs": np.array([[0.0, 0.0], [0.0, 0.2], [0.0, 0.0]]),
            "ordinary_polynomial_mask": np.array([False, True, False]),
        },
        "rotation-measure": {
            "stokes_q": np.array([0.0, 0.5, 0.0]),
            "polarization": PointPolarization(
                rotation_measure=np.array([0.0, -3.0, 0.0])
            ),
        },
    }
    _NAMES = {
        "spectral_index": "spectral_index",
        "tiny-spectral-index": "spectral_index",
        "nan-spectral-index": "spectral_index",
        "log-polynomial-curvature": "spectral_coeffs",
        "ordinary-polynomial": "spectral_coeffs",
        "rotation-measure": "rotation_measure",
    }

    @pytest.mark.parametrize("bad", [0.0, -1e8, np.nan, np.inf])
    @pytest.mark.parametrize("term", list(_TERMS))
    def test_only_the_row_with_a_spectrum_needs_one(self, term, bad):
        columns = self._TERMS[term]
        with pytest.raises(
            ValueError,
            match=rf"1 of 3 source\(s\) \(row 1\) have a nonzero {self._NAMES[term]} "
            "and no positive reference frequency",
        ):
            _point(**columns, ref_freq=np.array([NU0, bad, NU0]))
        # The flat rows need none.
        kept = _point(**columns, ref_freq=np.array([0.0, NU0, 0.0]))
        assert np.array_equal(kept.ref_freq, [0.0, NU0, 0.0])

    def test_every_term_and_the_first_rows_are_named(self):
        with pytest.raises(
            ValueError,
            match=r"7 of 7 source\(s\) \(row 0, 1, 2, 3, 4, \.\.\.\) have a nonzero "
            "spectral_index / rotation_measure and",
        ):
            _point(
                7,
                spectral_index=np.full(7, -0.7),
                stokes_u=np.full(7, 0.3),
                polarization=PointPolarization(rotation_measure=np.ones(7)),
            )

    # Decision D09 item 1, as the owner accepted it: a rotation measure needs a
    # reference frequency only on a row it can rotate.
    @pytest.mark.parametrize(
        "columns",
        [
            pytest.param({}, id="unpolarized"),
            pytest.param({"stokes_v": np.array([0.0, 0.4, 0.0])}, id="stokes-v-only"),
            pytest.param(
                {
                    "spectrum": PointSpectrum(
                        flux=np.ones((2, 3)),
                        frequencies=np.array([NU0, 2 * NU0]),
                        stokes_q=np.zeros((2, 3)),
                        stokes_u=np.zeros((2, 3)),
                    )
                },
                id="sampled-q-u-zero",
            ),
        ],
    )
    def test_a_rotation_measure_with_nothing_to_rotate_needs_none(self, columns):
        rm = PointPolarization(rotation_measure=np.array([0.0, -3.0, 0.0]))
        kept = _point(**columns, polarization=rm)
        assert np.array_equal(kept.ref_freq, np.zeros(3))
        assert np.array_equal(kept.polarization.rotation_measure, [0.0, -3.0, 0.0])

    @pytest.mark.parametrize("stokes", ["stokes_q", "stokes_u"])
    @pytest.mark.parametrize("value", [0.2, np.nan])
    def test_a_sampled_q_or_u_needs_a_reference_for_a_rotation(self, stokes, value):
        table = {"stokes_q": np.zeros((2, 3)), "stokes_u": np.zeros((2, 3))}
        table[stokes][1, 1] = value
        spectrum = PointSpectrum(
            flux=np.ones((2, 3)), frequencies=np.array([NU0, 2 * NU0]), **table
        )
        rm = PointPolarization(rotation_measure=np.array([0.0, -3.0, 0.0]))
        with pytest.raises(
            ValueError,
            match=r"1 of 3 source\(s\) \(row 1\) have a nonzero rotation_measure",
        ):
            _point(spectrum=spectrum, polarization=rm)
        # With a reference the row is still refused (owner decision D24): its
        # table already carries Q/U as observed, so a rotation measure would
        # rotate them a second time.
        with pytest.raises(ValueError, match="would rotate them twice"):
            _point(
                spectrum=spectrum, polarization=rm, ref_freq=np.array([0.0, NU0, 0.0])
            )

    def test_a_sampled_spectrum_does_not_exempt_a_slope(self):
        spectrum = PointSpectrum(flux=np.ones((1, 3)), frequencies=np.array([NU0]))
        assert _point(spectrum=spectrum).spectrum is spectrum
        with pytest.raises(ValueError, match="no positive reference frequency"):
            _point(spectrum=spectrum, spectral_index=np.full(3, -0.7))

    def test_a_model_level_reference_does_not_stand_in(self):
        with pytest.raises(ValueError, match="no positive reference frequency"):
            create_from_arrays(
                ra_rad=np.zeros(1),
                dec_rad=np.zeros(1),
                flux=np.ones(1),
                spectral_index=np.array([-0.7]),
                ref_freq=np.zeros(1),
                reference_frequency=NU0,
                precision=PRECISION,
            )

    @pytest.mark.parametrize("preset", ["double", "mixed"])
    def test_create_from_arrays_is_flat_by_default(self, preset):
        precision = getattr(PrecisionConfig, preset)()
        sky = create_from_arrays(
            ra_rad=np.zeros(2),
            dec_rad=np.zeros(2),
            flux=np.array([3.0, 5.0]),
            precision=precision,
        )
        assert np.array_equal(sky.point.spectral_index, np.zeros(2))
        for frequency in (50e6, 150e6, 1.4e9):
            assert np.array_equal(_stokes_i(sky, frequency), [3.0, 5.0])


class TestBbsRowsWithoutAReference:
    @staticmethod
    def _load(path: Any, columns: str, row: str) -> SkyModel:
        path.write_text(
            f"# (Name, Type, Ra, Dec, I{columns}) = format\n"
            f"a, POINT, 01:00:00, +10.00.00, 5.0{row}\n"
        )
        return load_bbs(str(path), precision=PRECISION)

    @pytest.mark.parametrize(
        ("columns", "row"), [("", ""), (", SpectralIndex='[]'", ", []")]
    )
    def test_a_row_that_states_no_slope_is_flat(self, tmp_path, columns, row):
        sky = self._load(tmp_path / "flat.skymodel", columns, row)
        assert np.array_equal(sky.point.spectral_index, [0.0])
        assert np.array_equal(sky.point.ref_freq, [0.0])
        assert np.array_equal(_stokes_i(sky, 2 * NU0), [5.0])

    def test_a_row_that_states_a_slope_is_refused(self, tmp_path):
        with pytest.raises(
            ValueError,
            match=r"sloped\.skymodel, line 2: BBS source 'a': SpectralIndex \[-0\.5\] "
            "needs a positive ReferenceFrequency, and the row has 0 Hz",
        ):
            self._load(tmp_path / "sloped.skymodel", ", SpectralIndex='[]'", ", [-0.5]")


class TestPyradioskyFilesWithoutAReference:
    """A pyradiosky file may state a slope at 0 Hz; a flat row may carry 0 Hz."""

    @staticmethod
    def _write(path: Any, alpha: np.ndarray, reference: np.ndarray) -> str:
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        from pyradiosky import SkyModel as PyRadioSkyModel

        n = alpha.size
        stokes = np.zeros((4, 1, n))
        stokes[0] = 1.0
        PyRadioSkyModel(
            name=[f"s{i}" for i in range(n)],
            skycoord=SkyCoord(
                np.linspace(0, 1, n) * u.rad,
                np.linspace(-1, 0, n) * u.rad,
                frame="icrs",
            ),
            stokes=stokes * u.Jy,
            spectral_type="spectral_index",
            spectral_index=alpha,
            reference_frequency=reference * u.Hz,
        ).write_skyh5(str(path), run_check=False)
        return str(path)

    def test_a_sloped_row_is_refused_and_a_flat_one_kept(self, tmp_path):
        alpha = np.array([0.0, -0.7, 0.4])
        bad = self._write(tmp_path / "bad.skyh5", alpha, np.array([NU0, 0.0, NU0]))
        with pytest.raises(ValueError, match=r"1 of 3 source\(s\) \(row 1\)"):
            load_pyradiosky_file(bad, reference_frequency_hz=NU0, precision=PRECISION)
        good = self._write(tmp_path / "good.skyh5", alpha, np.array([0.0, NU0, NU0]))
        sky = load_pyradiosky_file(
            good, reference_frequency_hz=NU0, precision=PRECISION
        )
        assert np.array_equal(sky.point.ref_freq, [0.0, NU0, NU0])


class TestTestSourcesSpectrum:
    @pytest.mark.parametrize("build", [create_test_sources, load_test_sources])
    def test_the_default_is_flat_and_carries_no_reference(self, build):
        sky = build(num_sources=4, precision=PRECISION)
        assert np.array_equal(sky.point.spectral_index, np.zeros(4))
        assert np.array_equal(sky.point.ref_freq, np.zeros(4))
        assert sky.reference_frequency is None
        expected = np.linspace(1.0, 10.0, 4)
        for frequency in (50e6, 150e6, 1.4e9):
            assert np.array_equal(_stokes_i(sky, frequency), expected)

    @pytest.mark.parametrize("build", [create_test_sources, load_test_sources])
    @pytest.mark.parametrize("alpha", [-0.7, 1e-300, np.nan])
    def test_a_slope_without_a_reference_is_refused(self, build, alpha):
        with pytest.raises(ValueError, match="needs a reference frequency"):
            build(num_sources=2, spectral_index=alpha, precision=PRECISION)

    @pytest.mark.parametrize("bad", [0.0, -NU0, np.nan, np.inf])
    @pytest.mark.parametrize("alpha", [0.0, -0.7])
    def test_a_reference_must_be_positive_and_finite(self, alpha, bad):
        with pytest.raises(ValueError, match="must be positive and finite"):
            load_test_sources(
                num_sources=2,
                spectral_index=alpha,
                reference_frequency_hz=bad,
                precision=PRECISION,
            )

    @pytest.mark.parametrize("representation", ["point_sources", "healpix_map"])
    def test_a_refused_slope_is_refused_in_either_representation(self, representation):
        with pytest.raises(ValueError, match="needs a reference frequency"):
            load_test_sources(
                num_sources=2,
                spectral_index=-2.0,
                representation=representation,
                nside=8,
                frequencies=np.array([100e6, 200e6]),
                precision=PRECISION,
            )

    @pytest.mark.parametrize("channels", [(75e6, 300e6), (300e6, 600e6), (600e6,)])
    def test_point_and_healpix_hold_the_same_power_law(self, channels):
        # alpha = -2: the flux is S (nu0 / nu)**2, and so is kelvin at fixed S
        # in Rayleigh-Jeans, hence T ~ nu**-4 in one pixel.
        kwargs = {
            "num_sources": 1,
            "flux_min": 3.0,
            "flux_max": 3.0,
            "spectral_index": -2.0,
            "reference_frequency_hz": NU0,
            "precision": PRECISION,
        }
        point = load_test_sources(**kwargs)
        assert point.reference_frequency == NU0
        assert point.provenance.flux_completeness_freq_hz == NU0
        maps = load_test_sources(
            **kwargs,
            representation="healpix_map",
            nside=8,
            frequencies=np.array(channels),
        ).healpix.maps
        flat = load_test_sources(
            **{**kwargs, "spectral_index": 0.0},
            representation="healpix_map",
            nside=8,
            frequencies=np.array(channels),
        ).healpix.maps
        hot = int(np.argmax(flat[0]))
        for row, channel in enumerate(channels):
            scale = (NU0 / channel) ** 2
            assert np.array_equal(_stokes_i(point, channel), [3.0 * scale])
            np.testing.assert_allclose(
                maps[row, hot], flat[row, hot] * scale, rtol=2e-7
            )

    def test_flat_healpix_sources_need_no_reference(self):
        frequencies = np.array([100e6, 200e6])
        without = load_test_sources(
            num_sources=5,
            representation="healpix_map",
            nside=8,
            frequencies=frequencies,
            precision=PRECISION,
        )
        assert without.reference_frequency is None
        # Rayleigh-Jeans kelvin of a fixed flux falls as nu**-2.
        lit = without.healpix.maps[0] > 0
        assert int(np.sum(lit)) == 5
        np.testing.assert_allclose(
            without.healpix.maps[1, lit], without.healpix.maps[0, lit] / 4.0, rtol=2e-7
        )


class TestNoChannelIsUsedAsAReference:
    @staticmethod
    def _declared(sky: SkyModel) -> SkyModel:
        return sky.replace(
            provenance=SkyProvenance(
                monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB
            )
        )

    def test_combining_leaves_a_flat_source_without_a_reference(self):
        flat = self._declared(load_test_sources(num_sources=2, precision=PRECISION))
        sloped = self._declared(
            load_test_sources(
                num_sources=3,
                spectral_index=-2.0,
                reference_frequency_hz=NU0,
                precision=PRECISION,
            )
        )
        combined = prepare_sky_model(
            [flat, sloped],
            mixed_model_policy="allow",  # two catalogues sharing sky; this test is about the merge, not the gate
            frequency=100e6,
            frequencies=np.array([100e6, 200e6]),
            precision=PRECISION,
        )
        assert np.array_equal(combined.point.ref_freq, [0, 0, NU0, NU0, NU0])
        assert combined.reference_frequency == NU0
        assert np.array_equal(
            _stokes_i(combined, 2 * NU0), [1.0, 10.0, 0.25, 1.375, 2.5]
        )

        both_flat = prepare_sky_model(
            [flat, flat],
            frequency=100e6,
            precision=PRECISION,
            mixed_model_policy="allow",
        )
        assert np.array_equal(both_flat.point.ref_freq, np.zeros(4))
        assert both_flat.reference_frequency is None

    def test_source_arrays_are_the_stored_columns(self):
        sky = create_from_arrays(
            ra_rad=np.zeros(1),
            dec_rad=np.zeros(1),
            flux=np.ones(1),
            precision=PRECISION,
        ).replace(reference_frequency=NU0)
        assert np.array_equal(sky.as_point_source_arrays()["ref_freq"], [0.0])

    @pytest.mark.parametrize(
        "call",
        [
            lambda: per_source_reference_frequencies(_point(), fallback=1e8),
            lambda: _point().as_source_arrays(reference_frequency=1e8),
            lambda: materialize_healpix_model(
                load_test_sources(num_sources=1, precision=PRECISION),
                nside=8,
                frequencies=[1e8],
                ref_frequency=1e8,
            ),
            lambda: combine_healpix(
                [], ref_nside=8, ref_freqs=np.array([1e8]), ref_frequency=1e8
            ),
        ],
    )
    def test_the_fallback_arguments_are_gone(self, call):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            call()

    def test_a_bright_catalogue_without_a_frequency_is_refused(self, monkeypatch):
        """Refused when the local catalogue is loaded, before the diffuse map,
        which may be downloaded, is requested."""
        import radiosim.core.sky.recipes.realistic_foreground as recipe

        def no_diffuse(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("the diffuse map was requested")

        monkeypatch.setattr(recipe, "_load_diffuse", no_diffuse)
        with pytest.raises(ValueError, match="states no frequency for its fluxes"):
            realistic_foreground_sky(
                diffuse_kwargs={"output_frame": "icrs"},
                bright_catalogs="test_sources",
                bright_catalog_kwargs={"flux_max": 20.0},
                frequencies=np.array([150e6]),
                nside=8,
                precision=PRECISION,
                bright_catalog_flux_min_jy=3.3,
                bright_catalog_spectral_index_range=(-2.5, -0.71),
            )

    # Every source has the same spectrum, so each channel of every baseline is
    # the flat sky's visibility times (nu / nu0)**alpha, and nu0 = 137 MHz is
    # not a channel.
    @pytest.mark.parametrize("channels", [(100e6, 150e6, 200e6), (150e6, 200e6)])
    @pytest.mark.parametrize("second_entry", [False, True])
    def test_visibilities_follow_the_stated_reference(
        self, tmp_path, channels, second_entry
    ):
        alpha, nu0 = -0.7, 137e6

        def run(slope: dict[str, float]) -> np.ndarray:
            sources: list[dict[str, Any]] = [
                {"kind": "test_sources", "num_sources": 20, "dec_deg": -30.0, **slope}
            ]
            if second_entry:
                # Never rises at -30.7 deg latitude.
                sources.append(
                    {"kind": "test_sources", "num_sources": 1, "dec_deg": 85.0}
                )
            data = valid_config_mapping(
                tmp_path,
                sky_sources=sources,
                frequency={
                    "mode": "explicit",
                    "channel_frequencies_hz": list(channels),
                    "channel_widths_hz": [1e6] * len(channels),
                },
            )
            # Two synthetic catalogues share sky; the gate is not under test.
            data["sky_model"]["mixed_model_policy"] = "allow"
            result = Simulator.from_mapping(data, base_dir=tmp_path).run(progress=False)
            return np.asarray(result.visibilities)

        flat = run({})
        sloped = run({"spectral_index": alpha, "reference_frequency_hz": nu0})
        # (time, baseline, frequency, correlation)
        assert flat.shape[2] == len(channels)
        scale = (np.array(channels) / nu0) ** alpha
        assert np.max(np.abs(flat)) > 0.1
        np.testing.assert_allclose(sloped, flat * scale[:, np.newaxis], rtol=1e-12)


class TestConfigurationRules:
    @staticmethod
    def _codes(tmp_path, **source: Any) -> dict[str, str]:
        config = RadioSimConfig.model_validate(
            valid_config_mapping(
                tmp_path, sky_sources=[{"kind": "test_sources", **source}]
            )
        )
        return {
            issue.path: issue.code
            for issue in collect_semantic_issues(config)
            if issue.path.startswith("sky_model")
        }

    def test_a_slope_needs_a_reference_frequency(self, tmp_path):
        path = "sky_model.sources[0].reference_frequency_hz"
        code = "missing_test_source_reference_frequency"
        assert self._codes(tmp_path, spectral_index=-0.7) == {path: code}
        for fine in (
            {},
            {"spectral_index": 0},
            {"spectral_index": -0.7, "reference_frequency_hz": NU0},
            {"reference_frequency_hz": NU0},
        ):
            assert self._codes(tmp_path, **fine) == {}

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    def test_the_field_is_a_positive_finite_frequency(self, bad):
        with pytest.raises(ValueError, match="greater than 0|finite number"):
            parse_sky_source_config(
                {"kind": "test_sources", "reference_frequency_hz": bad}
            )

    # There is no band-relative option: a channel is never the reference.
    def test_there_is_no_first_channel_option(self):
        with pytest.raises(ValueError, match="should be a valid number"):
            parse_sky_source_config(
                {
                    "kind": "test_sources",
                    "spectral_index": -0.7,
                    "reference_frequency_hz": "first_channel",
                }
            )

    def test_the_field_reaches_the_loader(self):
        kind, kwargs = parse_sky_source_config(
            {
                "kind": "test_sources",
                "spectral_index": -0.7,
                "reference_frequency_hz": NU0,
            }
        ).to_loader_request()
        assert kind == "test_sources"
        sky = load_test_sources(**kwargs, precision=PRECISION)
        assert np.array_equal(sky.point.ref_freq, np.full(100, NU0))
