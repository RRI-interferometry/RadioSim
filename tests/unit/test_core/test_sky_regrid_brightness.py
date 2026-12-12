"""Independent brightness-law and evidence checks for HEALPix regridding."""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest
from scipy.constants import c, h, k

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import HealpixData, SkyModel, regrid_healpix_model
from radiosim.core.sky.containers._polarization_materialization import (
    complete_model_native_identity,
)
from radiosim.core.sky.containers.point import TangentPolarizationFrame

FREQUENCIES = np.array([0.2e9, 2.0e9, 10.0e9])
RESOLUTIONS = [(4, 2), (2, 4), (4, 1), (1, 4)]


def _planck_radiance(temperatures: np.ndarray) -> np.ndarray:
    """Evaluate SI spectral radiance directly from the physical constants."""
    frequency = FREQUENCIES[:, None]
    exponent = h * frequency / (k * np.asarray(temperatures, dtype=np.float64))
    return (2.0 * h * frequency**3 / c**2) / np.expm1(exponent)


def _planck_temperature(radiances: np.ndarray) -> np.ndarray:
    frequency = FREQUENCIES[:, None]
    return (h * frequency / k) / np.log1p((2.0 * h * frequency**3 / c**2) / radiances)


def _to_ordering(nested: np.ndarray, ordering: str) -> np.ndarray:
    if ordering == "nest":
        return nested.copy()
    return np.stack([hp.reorder(row, n2r=True) for row in nested])


def _to_nested(values: np.ndarray, ordering: str) -> np.ndarray:
    if ordering == "nest":
        return values
    return np.stack([hp.reorder(row, r2n=True) for row in values])


def _nested_resample(
    radiances: np.ndarray, source_nside: int, target_nside: int
) -> np.ndarray:
    """Use the NEST child numbering directly, without a regridding routine."""
    if source_nside > target_nside:
        children = (source_nside // target_nside) ** 2
        return radiances.reshape(len(FREQUENCIES), -1, children).mean(axis=-1)
    children = (target_nside // source_nside) ** 2
    return np.repeat(radiances, children, axis=-1)


def _north_east(nside: int, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IAU North and East unit vectors at NEST pixel centres, from RA/Dec."""
    ra, dec = hp.pix2ang(nside, pixels, nest=True, lonlat=True)
    ra, dec = np.radians(ra), np.radians(dec)
    north = np.stack(
        [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], axis=-1
    )
    east = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], axis=-1)
    return north, east


def _carry_polarization(
    q: np.ndarray,
    u: np.ndarray,
    source: tuple[int, np.ndarray],
    target: tuple[int, np.ndarray],
) -> np.ndarray:
    """Q + iU at NEST ``source`` pixels, expressed at the ``target`` pixels.

    The geodesic rotation taking each source centre to its target centre is
    built with scipy's rotation vectors and applied to the source North; the
    polarization angle gains the rotated North's position angle there.
    """
    from scipy.spatial.transform import Rotation

    (source_nside, source_pixels), (target_nside, target_pixels) = source, target
    a = np.stack(hp.pix2vec(source_nside, source_pixels, nest=True), axis=-1)
    b = np.stack(hp.pix2vec(target_nside, target_pixels, nest=True), axis=-1)
    axis = np.cross(a, b)
    sine = np.linalg.norm(axis, axis=-1)
    angle = np.arctan2(sine, np.sum(a * b, axis=-1))
    safe = np.where(sine > 0, sine, 1.0)[:, None]
    rotation = Rotation.from_rotvec(axis / safe * angle[:, None])
    source_north, _ = _north_east(source_nside, source_pixels)
    carried = rotation.apply(source_north)
    target_north, target_east = _north_east(target_nside, target_pixels)
    position_angle = np.arctan2(
        np.sum(carried * target_east, axis=-1),
        np.sum(carried * target_north, axis=-1),
    )
    return (q + 1j * u) * np.exp(2j * position_angle)


def _spin2_nested_resample(
    q_nested: np.ndarray,
    u_nested: np.ndarray,
    source_nside: int,
    target_nside: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Regrid NEST Q/U rows as a spin-2 field with an independent rotation."""
    q_nested = np.asarray(q_nested, dtype=np.float64)
    u_nested = np.asarray(u_nested, dtype=np.float64)
    if source_nside > target_nside:
        children = (source_nside // target_nside) ** 2
        pixels = np.arange(12 * source_nside**2)
        carried = _carry_polarization(
            q_nested,
            u_nested,
            (source_nside, pixels),
            (target_nside, pixels // children),
        )
        mean = carried.reshape(len(q_nested), -1, children).mean(axis=-1)
        return mean.real, mean.imag
    children = (target_nside // source_nside) ** 2
    pixels = np.arange(12 * target_nside**2)
    parents = pixels // children
    carried = _carry_polarization(
        q_nested[:, parents],
        u_nested[:, parents],
        (source_nside, parents),
        (target_nside, pixels),
    )
    return carried.real, carried.imag


def _assert_spin2_regrid(model: SkyModel, result: SkyModel, dtype: str) -> None:
    assert model.healpix is not None and result.healpix is not None
    ordering = model.healpix.ordering
    q_expected, u_expected = _spin2_nested_resample(
        _to_nested(model.healpix.q_maps, ordering),
        _to_nested(model.healpix.u_maps, ordering),
        model.healpix.nside,
        result.healpix.nside,
    )
    tolerance = 1e-6 if dtype == "float32" else 1e-13
    for name, expected in (("q_maps", q_expected), ("u_maps", u_expected)):
        actual = getattr(result.healpix, name)
        assert actual.dtype == np.dtype(dtype)
        np.testing.assert_allclose(
            actual, _to_ordering(expected, ordering), rtol=0, atol=tolerance
        )


def _nonuniform_temperatures(nside: int) -> np.ndarray:
    pixels = np.arange(12 * nside**2)
    child_values = np.array([0.02, 0.04, 0.08, 0.16])[pixels % 4]
    spatial = child_values * (1.0 + 0.005 * (pixels // 4))
    return np.array([1.0, 1.3, 0.7])[:, None] * spatial[None, :]


def _model(
    nside: int,
    ordering: str,
    dtype: str,
    *,
    method: str = "planck",
    nested_maps: np.ndarray | None = None,
    polarized: bool = False,
) -> SkyModel:
    precision = PrecisionConfig.double().with_overrides(
        sky_model={"healpix_maps": dtype}
    )
    maps = _nonuniform_temperatures(nside) if nested_maps is None else nested_maps
    kwargs = {}
    if polarized:
        pixels = np.arange(12 * nside**2, dtype=np.float64)
        q = np.array([1.0, -0.5, 2.0])[:, None] * np.sin(pixels)[None, :]
        u = np.array([-2.0, 0.5, 1.0])[:, None] * np.cos(pixels)[None, :]
        v = np.tile(0.01 * (pixels % 5 - 2), (len(FREQUENCIES), 1))
        kwargs = {
            "q_maps": _to_ordering(q, ordering).astype(dtype),
            "u_maps": _to_ordering(u, ordering).astype(dtype),
            "v_maps": _to_ordering(v, ordering).astype(dtype),
        }
    return SkyModel(
        healpix=HealpixData(
            maps=_to_ordering(maps, ordering).astype(dtype),
            nside=nside,
            frequencies=FREQUENCIES,
            coordinate_frame="galactic",
            ordering=ordering,
            **kwargs,
        ),
        brightness_conversion=method,
        model_name="regrid-brightness-regression",
        precision=precision,
    )


@pytest.mark.parametrize(("source_nside", "target_nside"), RESOLUTIONS)
@pytest.mark.parametrize("ordering", ["ring", "nest"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_planck_regrid_preserves_physical_intensity(
    source_nside: int, target_nside: int, ordering: str, dtype: str
) -> None:
    model = _model(source_nside, ordering, dtype)
    assert model.healpix is not None
    original = model.healpix.maps.copy()
    input_radiance = _planck_radiance(_to_nested(original, ordering))
    expected_radiance = _nested_resample(input_radiance, source_nside, target_nside)
    expected_temperature = _to_ordering(
        _planck_temperature(expected_radiance), ordering
    )

    result = regrid_healpix_model(model, nside=target_nside)

    assert result.healpix is not None
    output = result.healpix
    temperature_rtol = 3e-7 if dtype == "float32" else 3e-13
    radiance_rtol = 5e-6 if dtype == "float32" else 5e-13
    np.testing.assert_allclose(
        output.maps, expected_temperature, rtol=temperature_rtol, atol=0
    )
    output_radiance = _planck_radiance(_to_nested(output.maps, ordering))
    np.testing.assert_allclose(
        output_radiance, expected_radiance, rtol=radiance_rtol, atol=0
    )
    # This independently catches an incorrect old/new pixel-area factor.
    input_integral = input_radiance.sum(axis=1) * (4 * np.pi / (12 * source_nside**2))
    output_integral = output_radiance.sum(axis=1) * (4 * np.pi / (12 * target_nside**2))
    np.testing.assert_allclose(
        output_integral, input_integral, rtol=radiance_rtol, atol=0
    )
    assert output.nside == target_nside
    assert output.coordinate_frame == "galactic"
    assert output.ordering == ordering
    assert output.maps.dtype == np.dtype(dtype)
    assert output.frequencies.dtype == np.dtype("float64")
    assert output.i_brightness_conversion == "planck"
    assert result.brightness_conversion == model.brightness_conversion
    assert result.precision == model.precision
    assert result.model_name == model.model_name
    np.testing.assert_array_equal(output.frequencies, FREQUENCIES)
    np.testing.assert_array_equal(model.healpix.maps, original)


@pytest.mark.parametrize(("source_nside", "target_nside"), [(2, 1), (1, 2)])
@pytest.mark.parametrize("ordering", ["ring", "nest"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_planck_uniform_temperature_is_preserved(
    source_nside: int, target_nside: int, ordering: str, dtype: str
) -> None:
    temperatures = np.array([0.02, 0.08, 0.16])[:, None] * np.ones(
        (len(FREQUENCIES), 12 * source_nside**2)
    )
    model = _model(source_nside, ordering, dtype, nested_maps=temperatures)

    result = regrid_healpix_model(model, nside=target_nside)

    assert result.healpix is not None
    expected = np.repeat(temperatures[:, :1], 12 * target_nside**2, axis=1)
    np.testing.assert_allclose(
        result.healpix.maps,
        expected,
        rtol=3e-7 if dtype == "float32" else 3e-13,
        atol=0,
    )


@pytest.mark.parametrize(("source_nside", "target_nside"), [(2, 1), (1, 2)])
@pytest.mark.parametrize("ordering", ["ring", "nest"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_signed_rayleigh_jeans_regrid_matches_legacy_exactly(
    source_nside: int, target_nside: int, ordering: str, dtype: str
) -> None:
    temperatures = 10 * _nonuniform_temperatures(source_nside) - 0.8
    temperatures[:, 0] = 0.0
    model = _model(
        source_nside,
        ordering,
        dtype,
        method="rayleigh-jeans",
        nested_maps=temperatures,
        polarized=True,
    )
    assert model.healpix is not None

    result = regrid_healpix_model(model, nside=target_nside)

    assert result.healpix is not None
    order = "NESTED" if ordering == "nest" else "RING"
    # Row 48 (F18): Q/U are a spin-2 field and no longer follow ud_grade.
    _assert_spin2_regrid(model, result, dtype)
    for name in ("maps", "v_maps"):
        before = getattr(model.healpix, name)
        expected = np.stack(
            [
                hp.ud_grade(
                    row,
                    nside_out=target_nside,
                    power=0,
                    order_in=order,
                    order_out=order,
                )
                for row in before
            ]
        )
        actual = getattr(result.healpix, name)
        assert actual.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(("source_nside", "target_nside"), [(2, 1), (1, 2)])
@pytest.mark.parametrize("ordering", ["ring", "nest"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_planck_regrid_transports_quv_as_spin_two_and_zero(
    source_nside: int, target_nside: int, ordering: str, dtype: str
) -> None:
    model = _model(source_nside, ordering, dtype, polarized=True)
    assert model.healpix is not None

    result = regrid_healpix_model(model, nside=target_nside)

    assert result.healpix is not None
    order = "NESTED" if ordering == "nest" else "RING"
    # Row 48 (F18): this test used to pin Q/U to ud_grade of each component.
    # Q/U are now regridded as a spin-2 field; V stays a scalar.
    _assert_spin2_regrid(model, result, dtype)
    for name in ("v_maps",):
        expected = np.stack(
            [
                hp.ud_grade(
                    row,
                    nside_out=target_nside,
                    power=0,
                    order_in=order,
                    order_out=order,
                )
                for row in getattr(model.healpix, name)
            ]
        )
        np.testing.assert_array_equal(getattr(result.healpix, name), expected)
    for name in (
        "q_brightness_conversion",
        "u_brightness_conversion",
        "v_brightness_conversion",
    ):
        assert getattr(result.healpix, name) == "rayleigh-jeans"


@pytest.mark.parametrize(("source_nside", "target_nside"), [(2, 1), (1, 2)])
@pytest.mark.parametrize("invalid", [0.0, -0.1, np.nan, np.inf, -np.inf])
def test_planck_regrid_rejects_each_invalid_input_pixel(
    source_nside: int, target_nside: int, invalid: float
) -> None:
    temperatures = _nonuniform_temperatures(source_nside)
    # In a downgrade the other three children remain positive, so a scalar
    # mean cannot hide the invalid child by producing a positive parent.
    temperatures[1, 1] = invalid
    model = _model(source_nside, "nest", "float64", nested_maps=temperatures)
    assert model.healpix is not None
    original = model.healpix.maps.copy()

    with pytest.raises(ValueError, match="[Pp]lanck"):
        regrid_healpix_model(model, nside=target_nside)

    np.testing.assert_array_equal(model.healpix.maps, original)


@pytest.mark.parametrize(("source_nside", "target_nside"), [(2, 1), (1, 2)])
@pytest.mark.parametrize(
    "temperature", [1e-300, np.finfo(np.float64).max], ids=["underflow", "overflow"]
)
def test_planck_regrid_rejects_unrepresentable_positive_child(
    source_nside: int, target_nside: int, temperature: float
) -> None:
    temperatures = _nonuniform_temperatures(source_nside)
    temperatures[1, 1] = temperature
    model = _model(source_nside, "nest", "float64", nested_maps=temperatures)
    assert model.healpix is not None
    original = model.healpix.maps.copy()

    # These finite positive temperatures exceed the conversion's numeric range.
    # Reject before averaging can hide the bad child among valid siblings.
    with pytest.raises(ValueError, match="[Pp]lanck"):
        regrid_healpix_model(model, nside=target_nside)

    np.testing.assert_array_equal(model.healpix.maps, original)


@pytest.mark.parametrize("invalid_nside", [0, 3, -1])
def test_planck_regrid_rejects_invalid_nside(invalid_nside: int) -> None:
    model = _model(2, "nest", "float64")

    with pytest.raises(ValueError):
        regrid_healpix_model(model, nside=invalid_nside)


@pytest.mark.parametrize("method", ["planck", "rayleigh-jeans"])
@pytest.mark.parametrize("ordering", ["ring", "nest"])
def test_unchanged_grid_is_an_identity(method: str, ordering: str) -> None:
    model = _model(2, ordering, "float64", method=method, polarized=True)

    assert regrid_healpix_model(model) is model
    assert regrid_healpix_model(model, nside=2, frequencies=FREQUENCIES) is model


def _native_model(method: str) -> SkyModel:
    return complete_model_native_identity(
        _model(2, "nest", "float64", method=method, polarized=True),
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=TangentPolarizationFrame.canonical("galactic"),
    )


@pytest.mark.parametrize("method", ["planck", "rayleigh-jeans"])
@pytest.mark.parametrize("target_nside", [1, 4])
def test_regrid_rejects_resolution_change_with_native_evidence(
    method: str, target_nside: int
) -> None:
    model = _native_model(method)
    assert model.healpix is not None
    evidence = model.healpix.polarization_materialization
    original = model.healpix.maps.copy()

    with pytest.raises(ValueError, match="native.*materialization"):
        regrid_healpix_model(model, nside=target_nside)

    assert model.healpix.polarization_materialization is evidence
    np.testing.assert_array_equal(model.healpix.maps, original)
    model.healpix.validate_polarization_materialization(
        brightness_conversion=model.brightness_conversion
    )


@pytest.mark.parametrize("method", ["planck", "rayleigh-jeans"])
def test_unchanged_grid_preserves_native_identity(method: str) -> None:
    model = _native_model(method)
    assert model.healpix is not None
    evidence = model.healpix.polarization_materialization

    result = regrid_healpix_model(model, nside=2, frequencies=FREQUENCIES)

    assert result is model
    assert result.healpix is not None
    assert result.healpix.polarization_materialization is evidence
    result.healpix.validate_polarization_materialization(
        brightness_conversion=result.brightness_conversion
    )
