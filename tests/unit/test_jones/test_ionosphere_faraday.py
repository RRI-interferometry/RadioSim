"""Faraday rotation derived from the slant TEC and the IGRF.

Oracles are independent of the code under test: field values computed with
``ppigrf`` 2.2.0 (the IAGA V-MOD group's package, run in a separate environment
and written out here), finite differences of the potential with SciPy's Legendre
functions, the closed form of an axial dipole, WGS84 positions from astropy, and
for the sign and the size of the rotation the propagation of a wave through a
magnetized electron gas from the electrons' equation of motion.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation
from astropy.time import Time
from pydantic import ValidationError
from scipy import constants as codata
from scipy import linalg, special

from radiosim.backends import get_backend
from radiosim.core.jones.directions import DirectionBatch
from radiosim.core.jones.geomagnetic import (
    GaussCoefficients,
    ResolvedGeomagneticFaraday,
    decimal_year,
    field_ecef_nt,
    igrf14,
    rotation_measure_rad_m2,
)
from radiosim.core.jones.ionosphere import IonosphereJones, ResolvedTecModel
from radiosim.core.jones.plasma import FARADAY_CONSTANT_RAD_PER_T
from radiosim.core.jones_errors import (
    IdentityJonesTermError,
    InvalidJonesConfigError,
)
from radiosim.io.jones_config import IonosphereTermConfig
from tests.unit.test_core.test_jones_resolution import resolve_for
from tests.unit.test_jones.test_ionosphere_ionex import (
    _EPOCHS,
    _linear_map,
    write_ionex,
)

_BACKEND = get_backend("numpy")
_C = 299_792_458.0
_K_F = codata.e**3 / (8.0 * math.pi**2 * codata.epsilon_0 * codata.m_e**2 * codata.c**3)
_R = 6_371_000.0
_MJD = 60676.0  # 2025-01-01 00:00 UTC
_LATITUDE, _LONGITUDE, _HEIGHT = -30.72152, 21.4283, 1051.69
_POSITIONS = np.array([[0.0, 0.0, 0.0], [3000.0, 1000.0, 5.0], [-1500.0, 2500.0, 2.0]])


def _directions(alt_deg, az_deg) -> DirectionBatch:
    alt = np.radians(np.atleast_1d(np.asarray(alt_deg, dtype=np.float64)))
    az = np.radians(np.atleast_1d(np.asarray(az_deg, dtype=np.float64)))
    return DirectionBatch.from_horizontal(
        alt_rad=alt,
        az_rad=az,
        dir_l=np.cos(alt) * np.sin(az),
        dir_m=np.cos(alt) * np.cos(az),
        dir_n=np.sin(alt),
        latitude_rad=math.radians(_LATITUDE),
        local_sidereal_time_rad=0.0,
    )


def _spherical_axes(colatitude: float, longitude: float) -> np.ndarray:
    """Rows: the unit vectors of increasing radius, colatitude and longitude."""
    st, ct = math.sin(colatitude), math.cos(colatitude)
    sp, cp = math.sin(longitude), math.cos(longitude)
    return np.array([[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]])


# ---------------------------------------------------------------------------
# The field model
# ---------------------------------------------------------------------------

#: ``ppigrf.igrf_gc``: year (1 January), radius km, colatitude deg, longitude deg,
#: then the radial, southward and eastward components in nT.
_PPIGRF = (
    (1900, 6721.0, 59.0, 21.4, -23308.23795598775, -24367.90966591137, -3057.57013785489),
    (1900, 7171.0, 150.0, 179.0, 45012.54088729385, -8118.491133756123, 4239.904156316409),
    (2015, 6821.0, 37.1, 6.87, -37348.72401329317, -15377.718608301402, 131.27207003468698),
    (2015, 6371.2, 0.500001, -100.0, -56264.702348617786, 453.50812610116884, -1771.3347379755796),
    (2025, 6721.0, 59.0, 21.4, -25634.40038842495, -25744.110459589687, 1629.573360633677),
    (2025, 7171.0, 150.0, 179.0, 41393.73889028234, -5850.113370758583, 6504.500250118251),
)  # fmt: skip


@pytest.mark.parametrize("row", _PPIGRF, ids=lambda row: f"{row[0]}-{row[2]}")
def test_the_field_matches_the_reference_implementation(row) -> None:
    year, radius_km, colatitude, longitude, radial, south, east = row
    axes = _spherical_axes(math.radians(colatitude), math.radians(longitude))
    g, h = igrf14().at(float(year))
    field = field_ecef_nt(g, h, 1000.0 * radius_km * axes[0])
    np.testing.assert_allclose(axes @ field, [radial, south, east], atol=1e-9)


def test_the_field_is_minus_the_gradient_of_the_potential() -> None:
    """Central differences of ``V`` from SciPy's associated Legendre functions.

    SciPy's ``P_n^m`` carries the Condon-Shortley phase, so the Schmidt factor is
    ``(-1)^m sqrt(2 (n - m)! / (n + m)!)`` for ``m > 0``.  The geographic pole is
    one of the points: ``B_phi`` there has no ``1 / sin(theta)`` to lose.
    """
    g, h = igrf14().at(2027.3)
    a = 6_371_200.0

    def potential(position: np.ndarray) -> float:
        x, y, z = position
        r = float(np.linalg.norm(position))
        phi = math.atan2(y, x)
        total = 0.0
        for n in range(1, 14):
            for m in range(n + 1):
                schmidt = 1.0
                if m:
                    schmidt = (-1.0) ** m * math.sqrt(
                        2.0 * math.factorial(n - m) / math.factorial(n + m)
                    )
                total += (
                    a
                    * (a / r) ** (n + 1)
                    * (g[n, m] * math.cos(m * phi) + h[n, m] * math.sin(m * phi))
                    * schmidt
                    * float(special.lpmv(m, n, z / r))
                )
        return total

    step = 200.0
    for position in (
        np.array([0.0, 0.0, 6_721_000.0]),
        np.array([0.0, 0.0, -6_821_000.0]),
        np.array([4.1e6, -2.2e6, -4.9e6]),
        np.array([-6.6e6, 0.3e6, 0.8e6]),
    ):
        gradient = [
            (potential(position + step * axis) - potential(position - step * axis))
            / (2.0 * step)
            for axis in np.eye(3)
        ]
        np.testing.assert_allclose(
            field_ecef_nt(g, h, position), -np.array(gradient), atol=2e-3
        )


def test_the_coefficients_are_linear_in_decimal_year_and_not_extrapolated() -> None:
    """The table's own numbers: ``g10`` and its secular variation, read by eye."""
    model = igrf14()
    assert model.at(2025.0)[0][1, 0] == -29350.0
    assert model.at(2020.0)[0][1, 0] == -29403.41
    assert model.at(2022.5)[0][1, 0] == pytest.approx(-(29403.41 + 29350.0) / 2)
    assert model.at(2027.0)[0][1, 0] == pytest.approx(-29350.0 + 2.0 * 12.6)
    for year in (1899.99, 2030.01):
        with pytest.raises(ValueError, match="not extrapolated"):
            model.at(year)


def test_the_decimal_year_counts_the_length_of_the_year() -> None:
    assert decimal_year(_MJD) == 2025.0
    noon_day_183_of_2024 = Time("2024-07-02T00:00:00", scale="utc").mjd
    assert decimal_year(noon_day_183_of_2024) == pytest.approx(2024.5, abs=1e-12)


def test_a_changed_coefficient_file_is_refused(tmp_path, monkeypatch) -> None:
    from radiosim.core.jones import geomagnetic

    path = tmp_path / "igrf14coeffs.txt"
    raw = geomagnetic._IGRF14_PATH.read_bytes()
    path.write_bytes(raw.replace(b"-29350.0", b"-29351.0", 1))
    monkeypatch.setattr(geomagnetic, "_IGRF14_PATH", path)
    with pytest.raises(RuntimeError, match="SHA-256"):
        geomagnetic.igrf14.__wrapped__()


# ---------------------------------------------------------------------------
# The physics: size and sign of the rotation
# ---------------------------------------------------------------------------


def _slab_rotation_rad(
    electron_density: float, field_to_observer_t: float, path_m: float, nu: float
) -> float:
    """Position-angle change of a wave through a uniform magnetized electron gas.

    Axes: ``x`` North, ``y`` East as the observer sees them on the sky, so the wave
    travels along ``+z = x cross y``, toward the observer.  Each electron obeys
    ``m dv/dt = -e (E + v cross B)``; with ``exp(-i w t)`` that is
    ``A v = -(e/m) E``, ``A = -i w + (e/m)[cross B]``, the current is ``-n e v`` and
    ``eps = 1 + i J / (eps_0 w E)``.  The transverse field propagates with
    ``exp(i (w / c) sqrt(eps) z)``.  The angle comes out of the real fields; no
    rotation measure, no circular modes and no sign convention enter.
    """
    omega = 2.0 * math.pi * nu
    gyro = codata.e / codata.m_e * field_to_observer_t
    # v cross (0, 0, B) = (v_y B, -v_x B).
    motion = np.array([[-1j * omega, gyro], [-gyro, -1j * omega]])
    velocity = np.linalg.solve(motion, -codata.e / codata.m_e * np.eye(2))
    current = -electron_density * codata.e * velocity
    permittivity = np.eye(2) + 1j * current / (codata.epsilon_0 * omega)
    index = linalg.sqrtm(permittivity)
    out = linalg.expm(1j * omega / codata.c * path_m * (index - np.eye(2))) @ [1.0, 0.0]
    stokes_q = abs(out[0]) ** 2 - abs(out[1]) ** 2
    stokes_u = 2.0 * float(np.real(out[0] * np.conj(out[1])))
    return 0.5 * math.atan2(stokes_u, stokes_q)


@pytest.mark.parametrize("field_t", [4.0e-5, -2.5e-5])
def test_the_rotation_has_the_size_and_the_sense_of_the_plasma(field_t: float) -> None:
    """``RM lambda^2`` with ``B`` toward the observer positive raises the IAU angle.

    10 TECU in 1000 km at 1 GHz: the neglected terms of the high-frequency
    expansion are of order ``(nu_B / nu)^2 ~ 1e-6`` and ``(nu_p / nu)^2 ~ 1e-5``.
    The matrix the term applies, on a ``Q``-only coherency in the (North, East)
    sky basis, must turn the angle the same way.
    """
    nu, path, column = 1.0e9, 1.0e6, 10.0
    expected = _slab_rotation_rad(column * 1.0e16 / path, field_t, path, nu)
    measure = float(rotation_measure_rad_m2(column, field_t * 1.0e9))
    assert measure * (_C / nu) ** 2 == pytest.approx(expected, rel=2e-5)
    assert math.copysign(1.0, measure) == math.copysign(1.0, field_t)

    class _UniformField(ResolvedGeomagneticFaraday):
        def field_toward_observer_nt(self, row, alt_rad, az_rad, time_mjd):
            return np.full(np.shape(alt_rad), field_t * 1.0e9)

    term = _term(_resolved(_dipole(), cls=_UniformField), vertical=column)
    matrix = _matrix(term, 0, _directions([90.0], [0.0]), nu)[0]
    matrix = matrix / np.sqrt(np.linalg.det(matrix))
    coherency = matrix @ np.diag([1.0, 0.0]) @ matrix.conj().T
    angle = 0.5 * math.atan2(
        2.0 * float(np.real(coherency[0, 1])),
        float(np.real(coherency[0, 0] - coherency[1, 1])),
    )
    assert angle == pytest.approx(expected, rel=2e-5)


def test_the_faraday_constant_is_derived_from_codata() -> None:
    assert FARADAY_CONSTANT_RAD_PER_T == pytest.approx(_K_F, rel=3e-9)
    assert FARADAY_CONSTANT_RAD_PER_T == pytest.approx(2.6312e-13, rel=1e-5)


# ---------------------------------------------------------------------------
# The analytic invariant: an axial dipole over a known column
# ---------------------------------------------------------------------------

_G10 = -30000.0


def _dipole() -> GaussCoefficients:
    g = np.zeros((1, 14, 14))
    g[0, 1, 0] = _G10
    return GaussCoefficients(np.array([2025.0]), g, np.zeros_like(g))


def _resolved(
    coefficients: GaussCoefficients,
    *,
    cls: type[ResolvedGeomagneticFaraday] = ResolvedGeomagneticFaraday,
    **changes: Any,
) -> ResolvedGeomagneticFaraday:
    options: dict[str, Any] = {
        "coefficients": coefficients,
        "field_model": "test",
        "fixed_decimal_year": 2025.0,
        "pierce_coordinates": "geocentric",
        "field_height_m": 350_000.0,
        "base_radius_m": _R,
        "slant_tec": "screen_slant_mapping",
        "latitude_deg": _LATITUDE,
        "longitude_deg": _LONGITUDE,
        "height_m": _HEIGHT,
        "antenna_positions_enu_m": _POSITIONS,
    }
    return cls(**{**options, **changes})


def _term(
    geomagnetic: ResolvedGeomagneticFaraday | None, *, vertical: float = 10.0
) -> IonosphereJones:
    return IonosphereJones(
        tec_model=ResolvedTecModel(vertical),
        antenna_positions_enu_m=_POSITIONS,
        shell_height_m=350_000.0,
        rotation_measures_rad_m2=np.zeros(3),
        minimum_elevation_deg=0.0,
        geomagnetic_faraday=geomagnetic,
    )


def _matrix(term, row: int, directions, nu: float, time_mjd: float = _MJD):
    return np.asarray(
        term.compute_jones_batch(
            antenna_idx=row,
            directions=directions,
            frequency_hz=nu,
            freq_idx=0,
            time_mjd=time_mjd,
            time_idx=0,
            backend=_BACKEND,
            dtype=np.complex128,
        )
    )


def _dipole_field(position: np.ndarray) -> np.ndarray:
    """``(a/r)^3 [3 (m . r^) r^ - m]`` with ``m = g10 z^``, in nT."""
    r = float(np.linalg.norm(position))
    unit = position / r
    moment = np.array([0.0, 0.0, _G10])
    return (6_371_200.0 / r) ** 3 * (3.0 * (moment @ unit) * unit - moment)


def _ray(alt_deg: float, az_deg: float, axes: np.ndarray) -> np.ndarray:
    alt, az = math.radians(alt_deg), math.radians(az_deg)
    return (
        math.cos(alt) * math.sin(az) * axes[0]
        + math.cos(alt) * math.cos(az) * axes[1]
        + math.sin(alt) * axes[2]
    )


def _enu_axes(latitude_rad: float, longitude_rad: float) -> np.ndarray:
    sp, cp = math.sin(latitude_rad), math.cos(latitude_rad)
    sl, cl = math.sin(longitude_rad), math.cos(longitude_rad)
    return np.array([[-sl, cl, 0.0], [-sp * cl, -sp * sl, cp], [cp * cl, cp * sl, sp]])


_ALT = [90.0, 70.0, 45.0, 20.0, 5.0]
_AZ = [0.0, 10.0, 100.0, 190.0, 300.0]


def _slant(alt_deg: float) -> float:
    ratio = _R / (_R + 350_000.0)
    return 1.0 / math.cos(math.asin(ratio * math.cos(math.radians(alt_deg))))


@pytest.mark.parametrize("field_height_m", [350_000.0, 600_000.0])
def test_a_dipole_over_a_uniform_column_is_the_closed_form(
    field_height_m: float,
) -> None:
    """``RM = K_F V S(el) (-s . B_dipole)`` on the spherical Earth, per antenna.

    The pierce point is the positive root of ``|p + t s| = R + h``, with the site
    at its geocentric latitude from astropy's ECEF position.
    """
    site = EarthLocation.from_geodetic(
        _LONGITUDE * u.deg, _LATITUDE * u.deg, _HEIGHT * u.m
    )
    xyz = np.array([site.x.to_value("m"), site.y.to_value("m"), site.z.to_value("m")])
    axes = _enu_axes(math.asin(xyz[2] / np.linalg.norm(xyz)), math.radians(_LONGITUDE))
    term = _term(_resolved(_dipole(), field_height_m=field_height_m))
    directions = _directions(_ALT, _AZ)
    for row, enu in enumerate(_POSITIONS):
        got = term.rotation_measure_rad_m2(row, directions, time_mjd=_MJD)
        antenna = _R * axes[2] + enu @ axes
        for j, (alt, az) in enumerate(zip(_ALT, _AZ, strict=True)):
            ray = _ray(alt, az, axes)
            b = float(antenna @ ray)
            c = float(antenna @ antenna) - (_R + field_height_m) ** 2
            pierce = antenna + (-b + math.sqrt(b * b - c)) * ray
            field = float(_dipole_field(pierce) @ ray) * -1.0e-9
            expected = _K_F * 10.0e16 * _slant(alt) * field
            assert got[j] == pytest.approx(expected, rel=1e-8)
    # Overhead it reduces to K_F V 2 g10 (a/r)^3 sin(lat), away from the observer in
    # the south: the dipole has g10 < 0, so B_r > 0 (up) there and RM < 0.
    latitude = math.asin(xyz[2] / np.linalg.norm(xyz))
    overhead = (
        -_K_F
        * 10.0e16
        * 2.0
        * _G10
        * 1e-9
        * (6_371_200.0 / (_R + field_height_m)) ** 3
        * math.sin(latitude)
    )
    zenith = term.rotation_measure_rad_m2(0, _directions([90.0], [0.0]), time_mjd=_MJD)
    assert zenith[0] == pytest.approx(overhead, rel=1e-8)
    assert overhead < 0.0


def test_the_geodetic_pierce_point_is_on_the_true_ray_at_the_stated_height() -> None:
    """Astropy's WGS84: the height is 350 km and the point lies on the ray."""
    geodetic = _resolved(igrf14(), pierce_coordinates="geodetic")
    site = EarthLocation.from_geodetic(
        _LONGITUDE * u.deg, _LATITUDE * u.deg, _HEIGHT * u.m
    )
    xyz = np.array([site.x.to_value("m"), site.y.to_value("m"), site.z.to_value("m")])
    axes = _enu_axes(math.radians(_LATITUDE), math.radians(_LONGITUDE))
    antenna = xyz + _POSITIONS[1] @ axes
    points = geodetic.pierce_points_ecef_m(1, np.radians(_ALT), np.radians(_AZ))
    located = EarthLocation.from_geocentric(*(points.T * u.m))
    np.testing.assert_allclose(located.height.to_value("m"), 350_000.0, atol=1e-5)
    for point, alt, az in zip(points, _ALT, _AZ, strict=True):
        ray = _ray(alt, az, axes)
        offset = point - antenna
        assert offset @ ray > 0.0
        assert np.linalg.norm(np.cross(offset, ray)) < 1e-6
    field = geodetic.field_toward_observer_nt(
        1, np.radians(_ALT), np.radians(_AZ), _MJD
    )
    g, h = igrf14().at(2025.0)
    for j, (point, alt, az) in enumerate(zip(points, _ALT, _AZ, strict=True)):
        expected = -float(field_ecef_nt(g, h, point) @ _ray(alt, az, axes))
        assert field[j] == pytest.approx(expected, abs=1e-6)
    # The two readings of "the pierce point" are different points.
    geocentric = _resolved(igrf14())
    other = geocentric.field_toward_observer_nt(
        1, np.radians(_ALT), np.radians(_AZ), _MJD
    )
    assert np.all(np.abs(field - other) > 1.0)


@pytest.mark.parametrize(
    ("name", "latitude", "longitude", "sign"),
    [("LOFAR", 52.915, 6.870, 1.0), ("HERA", -30.72152, 21.4283, -1.0)],
)
def test_the_rotation_is_positive_in_the_north_and_negative_in_the_south(
    name: str, latitude: float, longitude: float, sign: float
) -> None:
    """The observed sense: the field points down at LOFAR and up at HERA."""
    resolved = _resolved(
        igrf14(),
        latitude_deg=latitude,
        longitude_deg=longitude,
        pierce_coordinates="geodetic",
    )
    measure = _term(resolved).rotation_measure_rad_m2(
        0, _directions([90.0], [0.0]), time_mjd=_MJD
    )[0]
    # 10 TECU through 2e4 to 5e4 nT is 0.5 to 1.3 rad m^-2.
    assert 0.4 < sign * measure < 1.4, (name, measure)


# ---------------------------------------------------------------------------
# The configuration block
# ---------------------------------------------------------------------------

_DERIVED: dict[str, Any] = {
    "field_model": "igrf14",
    "field_epoch": {"kind": "observation_time"},
    "pierce_point_coordinates": "geodetic",
    "field_height": {"kind": "screen_height"},
}
_CONSTANT: dict[str, Any] = {"kind": "constant", "vertical_tec_tecu": 25.0}
_GRADIENT: dict[str, Any] = {
    "kind": "gradient",
    "vertical_tec_tecu": 20.0,
    "gradient_east_tecu_per_km": 0.05,
    "gradient_north_tecu_per_km": -0.03,
    "evaluated_at": "pierce_point_shell",
}
_DRIFT: dict[str, Any] = {
    "velocity": {"kind": "east_north", "east_m_per_s": 150.0, "north_m_per_s": -40.0},
    "reference_epoch_utc": "2024-12-31T22:00:00",
}
_TURBULENT: dict[str, Any] = {
    "kind": "turbulent",
    "vertical_tec_tecu": 10.0,
    "strength": {"kind": "r0", "r0_m": 2000.0, "reference_frequency_hz": 1.5e8},
    "outer_scale": {"kind": "von_karman", "outer_scale_m": 30000.0},
    "screen_plane": "shell",
    "seed": 42,
    "drift": _DRIFT,
}


def _block(tec: dict[str, Any], **changes: Any) -> dict[str, Any]:
    return {
        "tec": tec,
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        "minimum_elevation_deg": 0.0,
        "faraday_from_tec": {**_DERIVED, **changes},
    }


@pytest.mark.parametrize(
    ("missing", "choices"),
    [
        ("field_model", ["igrf14"]),
        ("field_epoch", ["observation_time", "fixed"]),
        ("pierce_point_coordinates", ["geocentric", "geodetic"]),
        ("field_height", ["screen_height", "explicit"]),
    ],
)
def test_every_choice_is_required_and_the_message_lists_its_values(
    missing: str, choices: list[str]
) -> None:
    block = _block(_CONSTANT)
    block["faraday_from_tec"].pop(missing)
    with pytest.raises(ValidationError, match=f"{missing} is required") as caught:
        IonosphereTermConfig.model_validate(block)
    for choice in choices:
        assert choice in str(caught.value)


def test_the_two_readings_of_the_rotation_measure_are_exclusive() -> None:
    block = {**_block(_CONSTANT), "faraday": {"rotation_measure_rad_m2": 0.5}}
    with pytest.raises(ValidationError, match="not both"):
        IonosphereTermConfig.model_validate(block)


def test_the_slant_choice_is_asked_exactly_where_it_matters(tmp_path) -> None:
    ionex = {
        "kind": "ionex",
        "file": str(tmp_path / "a.25i"),
        "time_interpolation": "linear",
        "spatial_interpolation": "bilinear",
    }
    mslm = {"kind": "modified_single_layer", "height_km": 506.7, "alpha": 0.9782}
    modified = {**ionex, "slant_mapping": mslm}
    thin = {**ionex, "slant_mapping": {"kind": "thin_shell"}}
    with pytest.raises(ValidationError, match="slant_tec is required"):
        IonosphereTermConfig.model_validate(_block(modified))
    IonosphereTermConfig.model_validate(_block(modified, slant_tec="thin_shell"))
    IonosphereTermConfig.model_validate(_block(thin))
    for tec in (thin, _CONSTANT):
        with pytest.raises(ValidationError, match="read only with an ionex"):
            IonosphereTermConfig.model_validate(_block(tec, slant_tec="thin_shell"))


def test_a_gradient_drifts_only_with_a_derived_rotation() -> None:
    drifting = {**_GRADIENT, "drift": _DRIFT}
    IonosphereTermConfig.model_validate(_block(drifting))
    with pytest.raises(ValidationError, match="accepted only with faraday_from_tec"):
        IonosphereTermConfig.model_validate(
            {
                "tec": drifting,
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
                "minimum_elevation_deg": 0.0,
            }
        )


def test_a_block_without_the_new_fields_dumps_as_it_did() -> None:
    """The dump is what the fingerprints hash."""
    block = IonosphereTermConfig.model_validate(
        {
            "tec": _GRADIENT,
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 0.0,
        }
    ).model_dump(mode="json")
    assert set(block) == {
        "tec",
        "antenna_geometry",
        "array_reference_tolerance",
        "shell_height_km",
        "minimum_elevation_deg",
        "faraday",
    }
    assert "drift" not in block["tec"]
    derived = IonosphereTermConfig.model_validate(_block(_CONSTANT)).model_dump(
        mode="json"
    )
    assert derived["faraday_from_tec"] == _DERIVED


def test_a_column_of_zero_is_the_identity(tmp_path) -> None:
    """No electrons, no rotation: the block resolves to nothing and is refused."""
    zero = {"kind": "constant", "vertical_tec_tecu": 0.0}
    with pytest.raises(IdentityJonesTermError):
        resolve_for(tmp_path, {"Z": _block(zero)})


def test_an_epoch_outside_the_model_is_refused(tmp_path) -> None:
    epoch = {"kind": "fixed", "decimal_year": 2031.0}
    with pytest.raises(InvalidJonesConfigError, match="field_epoch.*not extrapolated"):
        resolve_for(tmp_path, {"Z": _block(_CONSTANT, field_epoch=epoch)})


def test_every_choice_enters_the_jones_fingerprint_and_the_record(tmp_path) -> None:
    blocks = [
        _block(_CONSTANT),
        _block(_CONSTANT, field_epoch={"kind": "fixed", "decimal_year": 2025.0}),
        _block(_CONSTANT, pierce_point_coordinates="geocentric"),
        _block(_CONSTANT, field_height={"kind": "explicit", "height_km": 450.0}),
    ]
    resolved = [resolve_for(tmp_path, {"Z": block}) for block in blocks]
    assert len({one.provenance.jones_sha256 for one in resolved}) == len(blocks)
    records = [one.term("Z").get_config()["faraday_from_tec"] for one in resolved]
    assert records[0] == {
        "convention": "radiosim.ionosphere.faraday-from-tec.v1",
        "field_model": "igrf14",
        "field_epoch": "observation_time",
        "pierce_point_coordinates": "geodetic",
        "field_height_m": 350_000.0,
        "base_radius_m": _R,
        "slant_tec": "screen_slant_mapping",
    }
    assert records[1]["field_epoch"] == 2025.0
    assert records[3]["field_height_m"] == 450_000.0


# ---------------------------------------------------------------------------
# Every TEC source, through resolution
# ---------------------------------------------------------------------------


def _ionex_tec(path: Path, slant_mapping: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "ionex",
        "file": str(path),
        "time_interpolation": "linear",
        "spatial_interpolation": "bilinear",
        "slant_mapping": slant_mapping,
    }


@pytest.mark.parametrize(
    ("label", "varies"),
    [
        ("constant", False),
        ("gradient", False),
        ("drifting gradient", True),
        ("turbulent", True),
        ("ionex", True),
    ],
)
def test_the_rotation_follows_the_column_of_every_tec_source(
    tmp_path, label: str, varies: bool
) -> None:
    """``RM / (K_F sTEC)`` is the field, whatever the column; it moves with it."""
    tec = {
        "constant": _CONSTANT,
        "gradient": _GRADIENT,
        "drifting gradient": {**_GRADIENT, "drift": _DRIFT},
        "turbulent": _TURBULENT,
    }.get(label)
    if tec is None:
        path = write_ionex(
            tmp_path / "map.25i", [_linear_map(k) for k in range(3)], epochs=_EPOCHS
        )
        tec = _ionex_tec(path, {"kind": "thin_shell"})
    # A frozen field epoch, so any change with time is the column's.
    epoch = {"kind": "fixed", "decimal_year": 2025.0}
    term = resolve_for(tmp_path, {"Z": _block(tec, field_epoch=epoch)}).term("Z")
    directions = _directions(_ALT, _AZ)
    measures = []
    for time_mjd in (_MJD, _MJD + 1.0 / 24.0):
        column = term.slant_tec_tecu(1, directions, time_mjd=time_mjd)
        measure = term.rotation_measure_rad_m2(1, directions, time_mjd=time_mjd)
        field = term.geomagnetic_faraday.field_toward_observer_nt(
            1, directions.alt_rad, directions.az_rad, time_mjd
        )
        np.testing.assert_allclose(
            measure, _K_F * column * 1e16 * field * 1e-9, rtol=3e-9
        )
        assert np.all(np.abs(measure) > 1e-3)
        measures.append(measure)
    changed = float(np.max(np.abs(measures[1] - measures[0])))
    assert (changed > 1e-3) is varies


def test_the_field_is_read_at_the_screens_own_shell(tmp_path) -> None:
    """IONEX brings its base radius and height; the sphere under the field is it."""
    path = write_ionex(
        tmp_path / "map.25i", [_linear_map(k) for k in range(3)], epochs=_EPOCHS
    )
    tec = _ionex_tec(path, {"kind": "thin_shell"})
    block = _block(tec, pierce_point_coordinates="geocentric")
    term = resolve_for(tmp_path, {"Z": block}).term("Z")
    ionex = term.tec_model.ionex
    points = term.geomagnetic_faraday.pierce_points_ecef_m(
        0, np.radians(_ALT), np.radians(_AZ)
    )
    np.testing.assert_allclose(
        np.linalg.norm(points, axis=-1),
        ionex.base_radius_m + ionex.shell_height_m,
        rtol=1e-14,
    )


def test_the_slant_choice_selects_the_factor(tmp_path) -> None:
    """MSLM against thin shell in ``RM``, by hand, with the phase unchanged."""
    path = write_ionex(
        tmp_path / "map.25i", [_linear_map(k) for k in range(3)], epochs=_EPOCHS
    )
    tec = _ionex_tec(
        path, {"kind": "modified_single_layer", "height_km": 506.7, "alpha": 0.9782}
    )
    directions = _directions(_ALT, _AZ)
    terms = {
        choice: resolve_for(tmp_path, {"Z": _block(tec, slant_tec=choice)}).term("Z")
        for choice in ("screen_slant_mapping", "thin_shell")
    }
    measures = {
        choice: term.rotation_measure_rad_m2(0, directions, time_mjd=_MJD)
        for choice, term in terms.items()
    }
    ionex = terms["thin_shell"].tec_model.ionex
    base, height = ionex.base_radius_m, ionex.shell_height_m
    zenith = math.pi / 2 - np.radians(_ALT)
    thin = 1.0 / np.sqrt(1.0 - (base / (base + height) * np.sin(zenith)) ** 2)
    modified = 1.0 / np.sqrt(
        1.0 - (base / (base + 506_700.0) * np.sin(0.9782 * zenith)) ** 2
    )
    np.testing.assert_allclose(
        measures["screen_slant_mapping"] / measures["thin_shell"],
        modified / thin,
        rtol=1e-12,
    )
    assert abs(modified[-1] / thin[-1] - 1.0) > 0.03
    np.testing.assert_array_equal(
        terms["thin_shell"].slant_tec_tecu(0, directions, time_mjd=_MJD),
        terms["screen_slant_mapping"].slant_tec_tecu(0, directions, time_mjd=_MJD),
    )


# ---------------------------------------------------------------------------
# The matrix and the solver
# ---------------------------------------------------------------------------


def test_the_matrix_rotates_each_direction_by_its_own_angle() -> None:
    term = _term(_resolved(igrf14()))
    directions = _directions(_ALT, _AZ)
    nu = 1.2e8
    measure = term.rotation_measure_rad_m2(2, directions, time_mjd=_MJD)
    phase = term.dispersive_phase_rad(2, directions, nu, time_mjd=_MJD)
    matrices = _matrix(term, 2, directions, nu)
    for j, matrix in enumerate(matrices):
        angle = float(measure[j]) * (_C / nu) ** 2
        rotation = np.array(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
        )
        np.testing.assert_allclose(
            matrix, np.exp(1j * phase[j]) * rotation, rtol=0.0, atol=1e-12
        )
    assert not term.is_diagonal()
    assert not term.is_scalar()
    assert not term.is_identity()
    with pytest.raises(ValueError, match="no single angle"):
        term.faraday_angle_rad(0, nu)
    with pytest.raises(ValueError, match="needs time_mjd"):
        term.rotation_measure_rad_m2(0, directions)


def test_a_term_takes_one_reading_and_matching_antennas() -> None:
    options: dict[str, Any] = {
        "tec_model": ResolvedTecModel(10.0),
        "shell_height_m": 350_000.0,
        "minimum_elevation_deg": 0.0,
        "geomagnetic_faraday": _resolved(igrf14()),
    }
    with pytest.raises(ValueError, match="not both"):
        IonosphereJones(
            antenna_positions_enu_m=_POSITIONS,
            rotation_measures_rad_m2=np.ones(3),
            **options,
        )
    with pytest.raises(ValueError, match="one antenna row"):
        IonosphereJones(
            antenna_positions_enu_m=_POSITIONS[:2],
            rotation_measures_rad_m2=np.zeros(2),
            **options,
        )


def _cube(tmp_path, jones, *, polarized: bool = True, workers: int = 1, grid=None):
    from radiosim.core.runtime_config import ResolvedSolverExecutionConfig
    from radiosim.core.visibility import calculate_visibility
    from tests.characterization.test_tier6_current_behavior import (
        WORKLOAD_LOCATION,
        WORKLOAD_TIME_GRID,
        _workload_point_sources,
    )
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    tmp_path.mkdir(exist_ok=True)
    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones)
    )
    return np.asarray(
        calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=_workload_point_sources(polarized=polarized, gaussian=False),
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID if grid is None else grid,
            frequencies=frequencies,
            backend=_BACKEND,
            receptors=receptors,
            jones_terms=jones_terms,
            solver_execution=ResolvedSolverExecutionConfig(
                workers=workers, executor="thread"
            ),
        )
    )


def test_the_derived_rotation_changes_polarized_visibilities_alone(tmp_path) -> None:
    """A constant column cancels in the phase, so the change is the rotation's."""
    plain = {
        "Z": {
            "tec": _CONSTANT,
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 0.0,
        }
    }
    derived = {"Z": _block(_CONSTANT)}
    reference = _cube(tmp_path / "a", plain)
    rotated = _cube(tmp_path / "b", derived)
    scale = float(np.max(np.abs(reference)))
    assert float(np.max(np.abs(rotated - reference))) / scale > 1e-3
    threaded = _cube(tmp_path / "c", derived, workers=2)
    np.testing.assert_array_equal(threaded, rotated)

    quiet = _cube(tmp_path / "d", plain, polarized=False)
    quiet_rotated = _cube(tmp_path / "e", derived, polarized=False)
    # An unpolarized sky sees only the *difference* of two antennas' angles: none
    # on an autocorrelation, and a small one between two pierce points.
    change = np.max(np.abs(quiet_rotated - quiet), axis=(0, 2, 3, 4)) / scale
    assert change.shape == (3,)
    auto, cross, other_auto = (float(value) for value in change)
    assert max(auto, other_auto) < 1e-14
    assert 1e-14 < cross < 1e-4


def test_a_drifting_gradient_changes_the_visibilities(tmp_path) -> None:
    """The uniform column a drift adds is visible through the rotation.

    150 m/s East for the two hours since the reference epoch is 1080 km, which is
    54 TECU on a gradient of 0.05 TECU/km.
    """
    static = _cube(tmp_path / "a", {"Z": _block(_GRADIENT)})
    moving = _cube(tmp_path / "b", {"Z": _block({**_GRADIENT, "drift": _DRIFT})})
    scale = float(np.max(np.abs(static)))
    assert float(np.max(np.abs(moving - static))) / scale > 1e-3


def test_one_source_at_one_time_equals_the_configured_reading(tmp_path) -> None:
    """``faraday_from_tec`` is ``faraday`` with the number this module derives.

    One source, one time: the derived run must equal the run in which each
    antenna's rotation measure is written out from the closed form evaluated here
    (the IGRF component on the geodetic ray, times the thin-shell column).
    """
    from radiosim import Simulator
    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.sky.loaders.bbs import write_bbs
    from radiosim.core.sky.operations.factories import create_from_arrays
    from tests.fixtures.configs import valid_config_mapping

    start = Time("2025-01-01T00:00:00", scale="utc")
    gmst = 280.46061837 + 360.98564736629 * (float(start.jd) - 2451545.0)
    sky = create_from_arrays(
        ra_rad=np.radians([(gmst + _LONGITUDE + 25.0) % 360.0]),
        dec_rad=np.radians([-40.0]),
        flux=np.array([1.0]),
        spectral_index=np.array([0.0]),
        stokes_q=np.array([0.6]),
        stokes_u=np.array([0.2]),
        reference_frequency=1.5e8,
        precision=PrecisionConfig.double(),
    )

    def run(name: str, z: dict[str, Any]):
        directory = tmp_path / name
        directory.mkdir()
        write_bbs(sky, str(directory / "sky.bbs"), reference_frequency_hz=1.5e8)
        data = valid_config_mapping(directory)
        data["sky_model"] = {
            "sources": [{"kind": "bbs", "filename": str(directory / "sky.bbs")}]
        }
        data["receptors"] = {**(data.get("receptors") or {}), "frame": "celestial"}
        data["obs_time"] = {
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        }
        data["jones"] = {"Z": z}
        simulator = Simulator.from_mapping(data, base_dir=directory)
        result = simulator.run(progress=False)
        return np.asarray(result.visibilities), simulator

    captured: list[tuple[int, np.ndarray]] = []
    original = IonosphereJones.rotation_measure_rad_m2

    def spy(self, antenna_idx, directions, *, time_mjd=None):
        value = original(self, antenna_idx, directions, time_mjd=time_mjd)
        captured.append((antenna_idx, np.array(value)))
        return value

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(IonosphereJones, "rotation_measure_rad_m2", spy)
        derived, _ = run("derived", _block(_CONSTANT))
    per_row = {row: float(value[0]) for row, value in captured}
    assert all(value.size == 1 for _, value in captured)
    # -0.6 to -1.9 rad m^-2 for 25 TECU above the Karoo.
    assert all(-2.5 < value < -0.5 for value in per_row.values())
    configured, _ = run(
        "configured",
        {
            "tec": _CONSTANT,
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 0.0,
            "faraday": {
                "rotation_measure_rad_m2": per_row[0],
                "per_antenna": [
                    {"antenna": row, "rotation_measure_rad_m2": value}
                    for row, value in per_row.items()
                ],
            },
        },
    )
    clean, _ = run(
        "clean",
        {
            "tec": _CONSTANT,
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 0.0,
        },
    )
    scale = float(np.max(np.abs(configured)))
    np.testing.assert_allclose(derived, configured, rtol=0.0, atol=1e-13 * scale)
    assert float(np.max(np.abs(derived - clean))) / scale > 1e-2
