"""What the sky containers accept, and what they store.

Brightness units and laws, positions in radians, acceptability checks, dense
copies of maps with native evidence, and the float64 spectral columns. The
oracles are closed forms in exact rational or 50-digit arithmetic, never a
second call of the package's own converters.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import healpy as hp
import mpmath
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    SkyModel,
    create_from_arrays,
    materialize_healpix_model,
)
from radiosim.core.sky.containers._polarization_materialization import (
    complete_model_native_identity,
)
from radiosim.core.sky.containers.point import (
    PointPolarization,
    PointSourceData,
    PointSpectrum,
    TangentPolarizationFrame,
)
from radiosim.core.sky.containers.provenance import SkyProvenance
from radiosim.core.sky.io.serialization import load_skyh5, save_skyh5
from radiosim.core.sky.operations.convert import healpix_map_to_point_arrays

NSIDE = 2
NPIX = 12 * NSIDE**2
FREQUENCIES = np.array([120e6, 150e6])
PLANCK = "planck"
RAYLEIGH_JEANS = "rayleigh-jeans"

mpmath.mp.dps = 50
_H = mpmath.mpf("6.62607015e-34")
_K = mpmath.mpf("1.380649e-23")
_C = mpmath.mpf(299792458)


def _intensity_jy_per_sr(kelvin: float, freq_hz: float, law: str) -> Any:
    """Jy/sr of a temperature under ``law``, in 50-digit arithmetic."""
    t, nu = mpmath.mpf(float(kelvin)), mpmath.mpf(float(freq_hz))
    if law == RAYLEIGH_JEANS:
        return 2 * _K * t * nu**2 / _C**2 * mpmath.mpf(10) ** 26
    x = _H * nu / (_K * t)
    return 2 * _H * nu**3 / _C**2 / mpmath.expm1(x) * mpmath.mpf(10) ** 26


def _relative_error(kelvin: float, freq_hz: float, law: str, expected: float) -> float:
    return float(abs(_intensity_jy_per_sr(kelvin, freq_hz, law) / expected - 1))


def _intensity_map(values: np.ndarray, **changes: Any) -> HealpixData:
    fields: dict[str, Any] = {
        "maps": values,
        "nside": NSIDE,
        "frequencies": FREQUENCIES,
        "i_unit": "Jy/sr",
    }
    fields.update(changes)
    return HealpixData(**fields)


def _intensities() -> np.ndarray:
    """1 to 1e6 Jy/sr: 1 Jy/sr is 1.4 mK at 150 MHz, far off Rayleigh-Jeans."""
    return np.geomspace(1.0, 1e6, 2 * NPIX).reshape(2, NPIX)


class TestIntensityMaps:
    """A Jy/sr map describes one sky, whichever kelvin law stores it."""

    @pytest.mark.parametrize("law", [RAYLEIGH_JEANS, PLANCK])
    def test_the_model_s_law_returns_the_given_intensity(self, law: str) -> None:
        values = _intensities()
        sky = SkyModel(
            healpix=_intensity_map(values),
            brightness_conversion=law,
            precision=PrecisionConfig.double(),
        )
        assert sky.healpix is not None
        assert sky.healpix.i_unit == "K"
        assert sky.healpix.i_brightness_conversion == law
        errors = [
            _relative_error(sky.healpix.maps[c, p], f, law, values[c, p])
            for c, f in enumerate(FREQUENCIES)
            for p in range(0, NPIX, 5)
        ]
        # Parent: 0.97 of the intensity lost at 1 Jy/sr and 150 MHz (planck).
        # A few roundings of the two laws; x / (1 - exp(-x)) amplifies none.
        assert max(errors) < 2e-15

    def test_coherent_reading_uses_rayleigh_jeans_for_a_planck_model(self) -> None:
        values = _intensities()
        sky = SkyModel(
            healpix=_intensity_map(values),
            brightness_conversion=PLANCK,
            coherent_brightness_conversion=True,
            precision=PrecisionConfig.double(),
        )
        assert sky.healpix is not None
        assert sky.healpix.i_brightness_conversion == RAYLEIGH_JEANS
        assert (
            _relative_error(
                sky.healpix.maps[1, 0], FREQUENCIES[1], RAYLEIGH_JEANS, values[1, 0]
            )
            < 1e-15
        )

    def test_the_payload_s_own_law_is_used_without_a_model(self) -> None:
        values = _intensities()
        healpix = _intensity_map(values, i_brightness_conversion=PLANCK)
        assert healpix.i_brightness_conversion == PLANCK
        assert (
            _relative_error(healpix.maps[1, 0], FREQUENCIES[1], PLANCK, values[1, 0])
            < 2e-15
        )

    def test_polarization_maps_follow_the_polarization_law(self) -> None:
        values = _intensities()
        q, u = 0.1 * values, 0.2 * values
        sky = SkyModel(
            healpix=_intensity_map(
                values, q_maps=q, u_maps=u, q_unit="Jy/sr", u_unit="Jy/sr"
            ),
            brightness_conversion=PLANCK,
            polarization_brightness_conversion=PLANCK,
            precision=PrecisionConfig.double(),
        )
        assert sky.healpix is not None
        assert sky.healpix.q_maps is not None and sky.healpix.u_maps is not None
        for stored, given in ((sky.healpix.q_maps, q), (sky.healpix.u_maps, u)):
            assert (
                _relative_error(stored[1, 0], FREQUENCIES[1], PLANCK, given[1, 0])
                < 2e-15
            )

    def test_redeclaring_the_law_keeps_the_sky(self) -> None:
        values = _intensities()
        sky = SkyModel(
            healpix=_intensity_map(values), precision=PrecisionConfig.double()
        )
        planck = sky.replace(brightness_conversion=PLANCK)
        assert planck.healpix is not None
        assert (
            _relative_error(
                planck.healpix.maps[1, 0], FREQUENCIES[1], PLANCK, values[1, 0]
            )
            < 2e-15
        )

    def test_derived_payloads_stay_intensities(self) -> None:
        healpix = _intensity_map(_intensities())
        mask = np.arange(NPIX) < 7
        for derived in (
            healpix.cropped_to_mask(mask),
            healpix.reordered("nest"),
            healpix.cropped_to_mask(mask).to_dense(),
        ):
            assert derived.intensity_maps == ("maps",)

    def test_kelvin_maps_are_read_as_they_stand(self) -> None:
        kelvin = np.full((2, NPIX), 3.0)
        sky = SkyModel(
            healpix=HealpixData(kelvin, NSIDE, FREQUENCIES),
            brightness_conversion=PLANCK,
            precision=PrecisionConfig.double(),
        )
        assert sky.healpix is not None and sky.healpix.intensity_maps == ()
        np.testing.assert_array_equal(sky.healpix.maps, kelvin)

    def test_planck_refuses_an_intensity_it_has_no_temperature_for(self) -> None:
        values = _intensities()
        values[0, 3] = 0.0
        healpix = _intensity_map(values)  # Rayleigh-Jeans holds it
        with pytest.raises(ValueError, match="S <= 0"):
            SkyModel(
                healpix=healpix,
                brightness_conversion=PLANCK,
                precision=PrecisionConfig.double(),
            )

    def test_unknown_map_names_are_refused(self) -> None:
        with pytest.raises(ValueError, match="intensity_maps may name only"):
            _intensity_map(_intensities(), intensity_maps=("stokes_i",))


class TestCallStyle:
    """Positional and keyword arguments build the same container."""

    @pytest.mark.parametrize("n_positional", [1, 2, 3])
    def test_jy_per_sr_maps(self, n_positional: int) -> None:
        values = _intensities()
        positional = (values, NSIDE, FREQUENCIES)
        names = ("maps", "nside", "frequencies")
        keywords = dict(zip(names, positional, strict=True))
        for name in names[:n_positional]:
            del keywords[name]
        healpix = HealpixData(
            *positional[:n_positional],  # pyright: ignore[reportArgumentType]
            **keywords,  # pyright: ignore[reportArgumentType]
            i_unit="Jy/sr",
        )
        assert healpix.i_unit == "K"
        # Parent: 1.0 and 'Jy/sr' with three positional arguments.
        assert (
            _relative_error(healpix.maps[1, 0], 150e6, RAYLEIGH_JEANS, values[1, 0])
            < 1e-15
        )

    def test_positional_model_payload_takes_the_precision(self) -> None:
        point = _points()
        sky = SkyModel(point, precision=PrecisionConfig.single())
        assert sky.point is not None and sky.point.flux.dtype == np.float32

    def test_positional_provenance_is_completed(self) -> None:
        from radiosim.core.sky.containers.footprint import SkyCoverage

        names = list(SkyProvenance.__dataclass_fields__)  # type: ignore[attr-defined]
        defaults = SkyProvenance()
        index = names.index("sky_coverage")
        leading = [getattr(defaults, name) for name in names[:index]]
        provenance = SkyProvenance(*leading, SkyCoverage.FULL_SKY)
        assert provenance.coverage_fraction == 1.0

    def test_a_wrong_call_is_still_reported_as_one(self) -> None:
        with pytest.raises(ValueError, match="multiple_argument_values|Got multiple"):
            HealpixData(
                np.ones((2, NPIX)),
                NSIDE,
                FREQUENCIES,
                maps=np.ones((2, NPIX)),  # type: ignore[misc]
            )

    def test_the_caller_s_mapping_is_not_changed(self) -> None:
        fields = {
            "maps": _intensities(),
            "nside": NSIDE,
            "frequencies": FREQUENCIES,
            "i_unit": "Jy/sr",
        }
        before = dict(fields)
        HealpixData(**fields)  # type: ignore[arg-type]
        assert fields == before


def _points(**changes: Any) -> PointSourceData:
    fields: dict[str, Any] = {
        "ra_rad": np.array([1.0, -0.5]),
        "dec_rad": np.array([0.2, -0.4]),
        "flux": np.array([1.0, 2.0]),
        "spectral_index": np.array([-0.7, -0.8]),
        "stokes_q": np.array([0.1, 0.0]),
        "stokes_u": np.zeros(2),
        "stokes_v": np.zeros(2),
        "ref_freq": np.full(2, 150e6),
    }
    fields.update(changes)
    return PointSourceData(**fields)


class TestPositions:
    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("dec_rad", 2.0),
            ("dec_rad", -45.0),
            ("ra_rad", 180.0),
            ("ra_rad", np.nan),
            ("dec_rad", np.inf),
        ],
    )
    def test_values_that_are_no_direction_are_refused(
        self, name: str, value: float
    ) -> None:
        sky = SkyModel(
            point=_points(**{name: np.array([0.1, value])}),
            precision=PrecisionConfig.double(),
        )
        with pytest.raises(ValueError, match=rf"point.{name} has 1 value\(s\)"):
            sky.check()

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_poles_and_both_ra_conventions_are_accepted(self, dtype: type) -> None:
        # float32(pi / 2) is larger than pi / 2.
        point = _points(
            ra_rad=np.array([-np.pi, 2.0 * np.pi], dtype=dtype),
            dec_rad=np.array([-np.pi / 2.0, np.pi / 2.0], dtype=dtype),
        )
        SkyModel(point=point, precision=PrecisionConfig.double()).check()


class TestCheck:
    @pytest.mark.parametrize(
        ("changes", "label"),
        [
            ({"stokes_q": np.array([0.1, np.nan])}, "point.stokes_q"),
            ({"stokes_u": np.array([np.inf, 0.0])}, "point.stokes_u"),
            ({"stokes_v": np.array([np.nan, 0.0])}, "point.stokes_v"),
            (
                {
                    "polarization": PointPolarization(
                        rotation_measure=np.array([np.nan, 0.0])
                    )
                },
                "point.polarization.rotation_measure",
            ),
            (
                {
                    "spectrum": PointSpectrum(
                        flux=np.ones((1, 2)),
                        frequencies=np.array([150e6]),
                        stokes_q=np.zeros((1, 2)),
                        stokes_u=np.zeros((1, 2)),
                        stokes_v=np.array([[np.nan, 0.0]]),
                    )
                },
                "point.spectrum.stokes_v",
            ),
        ],
    )
    def test_non_finite_point_values(self, changes: dict[str, Any], label: str) -> None:
        sky = SkyModel(point=_points(**changes), precision=PrecisionConfig.double())
        with pytest.raises(ValueError, match=f"{label} contains non-finite"):
            sky.check()

    @pytest.mark.parametrize("name", ["maps", "q_maps", "u_maps", "v_maps"])
    @pytest.mark.parametrize("bad", [np.nan, np.inf, hp.UNSEEN])
    @pytest.mark.parametrize("preset", ["single", "double"])
    def test_unusable_map_pixels(self, name: str, bad: float, preset: str) -> None:
        planes = {
            key: np.ones((2, NPIX)) for key in ("maps", "q_maps", "u_maps", "v_maps")
        }
        planes[name][1, 3] = bad
        sky = SkyModel(
            healpix=HealpixData(nside=NSIDE, frequencies=FREQUENCIES, **planes),  # type: ignore[arg-type]
            precision=getattr(PrecisionConfig, preset)(),
        )
        with pytest.raises(ValueError, match=f"healpix.{name} has 1 of 96 pixels"):
            sky.check()

    def test_over_polarization_warns_and_passes(self) -> None:
        sky = SkyModel(
            point=_points(stokes_v=np.array([5.0, 0.0])),
            precision=PrecisionConfig.double(),
        )
        with pytest.warns(UserWarning, match="1 of 2 source"):
            sky.check()

    @pytest.mark.parametrize("preset", ["single", "double"])
    def test_a_fully_polarized_source_does_not_warn(self, preset: str) -> None:
        angle = np.linspace(0.0, 2.0 * np.pi, 400)
        flux = np.geomspace(1e-3, 1e3, 400)
        sky = create_from_arrays(
            ra_rad=np.zeros(400),
            dec_rad=np.zeros(400),
            flux=flux,
            stokes_q=flux * np.cos(angle),
            stokes_u=flux * np.sin(angle),
            precision=getattr(PrecisionConfig, preset)(),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sky.check()


class TestDenseCopiesOfNativeMaps:
    """A reloaded sparse polarized map can be put on the full-sky grid."""

    INDICES = np.array([1, 4, 9], dtype=np.int64)

    def _native(self, tmp_path: Path) -> SkyModel:
        n = self.INDICES.size
        precision = PrecisionConfig.double()
        sky = SkyModel(
            healpix=HealpixData(
                maps=np.arange(1.0, 2.0 * n + 1).reshape(2, n),
                q_maps=np.full((2, n), 0.25),
                u_maps=np.full((2, n), -0.5),
                v_maps=np.full((2, n), 0.125),
                nside=NSIDE,
                frequencies=FREQUENCIES,
                hpx_inds=self.INDICES,
            ),
            precision=precision,
        )
        sky = complete_model_native_identity(
            sky,
            source_profile="radiosim_ne_iau_v1",
            tangent_frame=TangentPolarizationFrame.canonical("icrs"),
        )
        path = tmp_path / "native.skyh5"
        save_skyh5(sky, str(path))
        return load_skyh5(str(path), precision=precision)

    def test_payload_and_model(self, tmp_path: Path) -> None:
        sky = self._native(tmp_path)
        stored = sky.healpix
        assert stored is not None and stored.is_sparse
        assert stored.polarization_materialization is not None

        dense = stored.to_dense()  # parent: ValidationError
        assert dense.polarization_materialization is None
        model = sky.to_dense()
        assert model.healpix is not None
        # New evidence of the new values, under the same frame.
        evidence = model.healpix.polarization_materialization
        assert evidence is not None
        assert evidence != stored.polarization_materialization
        assert (
            model.healpix.tangent_polarization_frame
            == stored.tangent_polarization_frame
        )
        for name in ("maps", "q_maps", "u_maps", "v_maps"):
            expected = np.zeros((2, NPIX))
            expected[:, self.INDICES] = getattr(stored, name)
            np.testing.assert_array_equal(getattr(dense, name), expected)
            np.testing.assert_array_equal(getattr(model.healpix, name), expected)
        # The input keeps its own evidence.
        stored.validate_polarization_materialization()

    def test_nan_fill_has_no_evidence(self, tmp_path: Path) -> None:
        model = self._native(tmp_path).to_dense(np.nan)
        assert model.healpix is not None
        assert model.healpix.polarization_materialization is None
        assert np.isnan(model.healpix.maps).sum() == 2 * (NPIX - self.INDICES.size)

    def test_a_dense_model_is_returned_unchanged(self) -> None:
        sky = SkyModel(
            healpix=HealpixData(np.ones((2, NPIX)), NSIDE, FREQUENCIES),
            precision=PrecisionConfig.double(),
        )
        assert sky.to_dense() is sky


class TestFloat64SpectralColumns:
    """No preset shortens a reference frequency or a rotation measure."""

    REFERENCE = 151_234_567.0  # its float32 neighbour is 7 Hz lower
    MEASURE = 12.3456789012345

    @pytest.mark.parametrize("preset", ["single", "mixed", "double"])
    def test_every_construction_route(self, preset: str) -> None:
        precision = getattr(PrecisionConfig, preset)()
        built = create_from_arrays(
            ra_rad=np.zeros(1),
            dec_rad=np.zeros(1),
            flux=np.ones(1),
            stokes_q=np.full(1, 0.1),
            reference_frequency=self.REFERENCE,
            rotation_measure=np.array([self.MEASURE]),
            precision=precision,
        )
        for sky in (built, built.replace(model_name="again")):
            assert sky.point is not None and sky.point.polarization is not None
            for values, expected in (
                (sky.point.ref_freq, self.REFERENCE),
                (sky.point.polarization.rotation_measure, self.MEASURE),
            ):
                assert values.dtype == np.float64
                assert float(values[0]) == expected

    def test_a_float32_column_is_stored_as_float64(self) -> None:
        point = _points(ref_freq=np.full(2, 150e6, dtype=np.float32))
        assert point.ref_freq.dtype == np.float64
        assert not point.ref_freq.flags.writeable
        measure = PointPolarization(rotation_measure=np.ones(2, dtype=np.float32))
        assert measure.rotation_measure.dtype == np.float64

    def test_combined_catalogues(self) -> None:
        from radiosim.core.sky import prepare_sky_model

        precision = PrecisionConfig.mixed()
        models = [
            create_from_arrays(
                ra_rad=np.array([ra]),
                dec_rad=np.zeros(1),
                flux=np.ones(1),
                stokes_q=np.full(1, 0.1),
                reference_frequency=self.REFERENCE,
                rotation_measure=np.array([self.MEASURE]),
                model_name=name,
                precision=precision,
            )
            for ra, name in ((0.1, "a"), (1.1, "b"))
        ]
        combined = prepare_sky_model(
            models, mixed_model_policy="allow", precision=precision
        )
        assert combined.point is not None and combined.point.polarization is not None
        np.testing.assert_array_equal(combined.point.ref_freq, [self.REFERENCE] * 2)
        np.testing.assert_array_equal(
            combined.point.polarization.rotation_measure, [self.MEASURE] * 2
        )


class TestNothingIsDroppedSilently:
    def test_a_hybrid_model_s_map_is_not_discarded(self) -> None:
        sky = SkyModel(
            point=_points(),
            healpix=HealpixData(np.full((2, NPIX), 100.0), NSIDE, FREQUENCIES),
            precision=PrecisionConfig.double(),
        )
        with pytest.raises(ValueError, match="also holds a HEALPix map"):
            materialize_healpix_model(sky, nside=NSIDE, frequencies=FREQUENCIES)

    def test_polarization_without_a_channel_is_refused(self) -> None:
        plane = np.ones(NPIX)
        with pytest.raises(ValueError, match="healpix_q_maps hold one map per"):
            healpix_map_to_point_arrays(
                plane,
                150e6,
                RAYLEIGH_JEANS,
                healpix_q_maps=np.ones((1, NPIX)),
                warn=False,
            )
        arrays = healpix_map_to_point_arrays(
            plane,
            150e6,
            RAYLEIGH_JEANS,
            healpix_q_maps=np.full((1, NPIX), 0.5),
            freq_index=0,
            warn=False,
        )
        np.testing.assert_allclose(arrays["stokes_q"], 0.5 * arrays["flux"], rtol=1e-15)
