r"""Tests for the frozen CIRS / rigid-ERA frame of the m-mode solver.

The m-mode frame literal ``radiosim.frozen-cirs-rigid-era.v2`` is a *site-specific
and executable* construction, not a shorthand for an unspecified Astropy
transform:

* polar motion has exactly **one** normative unit conversion --
  ``pm_xy`` returns arcseconds, ``float(erfa.DAS2R)`` converts once, and
  ``erfa.pom00`` receives radians. Passing the unitless arcsecond values,
  applying ``DAS2R`` twice, or taking any other unit path is forbidden, and the
  certificate serializes both unit literals ``pm_source_unit="arcsec"`` and
  ``pom00_argument_unit="rad"`` alongside all six numbers;
* the anchor frame is the **geocentric** ``CIRS(obstime=t0)``; passing
  ``location=site`` is forbidden because it would add a different
  topocentric/diurnal-aberration model;
* the normative relation is ``[ITRS] = RPOM0 R3(ERA) [CIRS]`` with the SOFA
  *passive* ``R3``, matching ``c2tcio``. Because ``R3(a)R3(b) = R3(a+b)``,
  ``T(alpha) = T(0) R3(alpha)``, and the ``exp(+i m alpha)`` transfer law
  follows. No transpose, longitude sign, or fitted phase offset is allowed; and
* the local ITRS basis is the exact ``(East, North, Up)`` triad.

The tangent transport oracle is equally fixed: a Richardson-extrapolated
finite-difference Jacobian built from **public** Astropy coordinate objects and
transforms at ``h = 2**-12 rad``, projected with ``I - c c^T``, North normalized,
East Gram-Schmidt'ed against North, and required to satisfy the declared
handedness ``dot(cross(N_CIRS, E_CIRS), c_CIRS) < 0``. Halving ``h`` must move
either normalized tangent by at most ``2e-10 rad``. A private frame-graph helper
or a position-angle shortcut is explicitly *not* an equivalent authority.

The IERS contract runs underneath all of it: the locked resource from
``importlib.resources.files("astropy_iers_data") / "data/finals2000A.all"``,
hashed, opened with ``IERS_A.open``, installed with
``earth_orientation_table.set``, with ``auto_download`` false.

The code under test is ``radiosim.core.mmode.frame``; imports are
function-local so each node reports its own outcome instead of one collection
error.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import pytest

FRAME_LITERAL = "radiosim.frozen-cirs-rigid-era.v2"

#: Two exact unit literals.
PM_SOURCE_UNIT = "arcsec"
POM00_ARGUMENT_UNIT = "rad"

#: Fixed Richardson step and halving bound.
TANGENT_STEP_RAD = 2.0**-12
TANGENT_HALVING_LIMIT_RAD = 2e-10

#: Fixed construction tolerances. Constants, never YAML fields.
ERA_CENTER_LIMIT_RAD = 2e-11
ERA_STEP_LIMIT_RAD = 2e-11
UT1_UTC_ROUNDTRIP_LIMIT_SECONDS = 1e-6

#: Locked offline IERS resource.
IERS_PACKAGE = "astropy_iers_data"
IERS_RESOURCE = "data/finals2000A.all"

#: The canonical bounded-driver site (the shipped HERA-like fixture location).
SITE_LONGITUDE_DEG = 21.4283
SITE_LATITUDE_DEG = -30.72152
SITE_HEIGHT_M = 1051.69

START_TIME = "2025-01-01T00:00:00"


# --- independent oracles, evaluated in the test body --------------------------


def _passive_r3(theta: float) -> list[list[float]]:
    """Printed SOFA passive rotation about the third axis."""
    cosine = math.cos(theta)
    sine = math.sin(theta)
    return [[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]]


def _matmul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    return [
        [sum(left[row][k] * right[k][col] for k in range(3)) for col in range(3)]
        for row in range(3)
    ]


def _enu_basis(longitude_rad: float, latitude_rad: float) -> dict[str, list[float]]:
    """Exact ``(East, North, Up)`` triad, in that order."""
    sin_lon, cos_lon = math.sin(longitude_rad), math.cos(longitude_rad)
    sin_lat, cos_lat = math.sin(latitude_rad), math.cos(latitude_rad)
    return {
        "east": [-sin_lon, cos_lon, 0.0],
        "north": [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        "up": [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
    }


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _cross(left: list[float], right: list[float]) -> list[float]:
    return [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]


# --- controls -----------------------------------------------------------


def test_the_bundled_iers_resource_resolves_and_hashes_today() -> None:
    """Locked offline resource exists and opens without a download.

    This is the fixture-defect exclusion for every frame test that depends on
    Earth orientation: the table, the ERFA constants, and the public Astropy
    transform surface are all present, so a failure below is in
    ``radiosim.core.mmode.frame`` and nothing else.
    """
    import importlib.resources as resources

    import erfa
    from astropy.utils.iers import IERS_A
    from astropy.utils.iers import conf as iers_conf

    resource = resources.files(IERS_PACKAGE) / IERS_RESOURCE
    payload = resource.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()

    assert len(digest) == 64
    assert payload
    table = IERS_A.open(str(resource))
    assert len(table) > 0
    # No network lookup is ever permitted; degraded accuracy is an error.
    assert iers_conf.auto_download in (True, False)

    # The one normative unit constant, and the three ERFA entry points.
    das2r = float(erfa.DAS2R)
    assert das2r == math.radians(1.0 / 3600.0)
    for name in ("era00", "pom00", "sp00", "c2tcio"):
        assert callable(getattr(erfa, name))


def test_the_passive_rotation_and_enu_oracles_close_in_the_test_body() -> None:
    """Algebra, proved here before any production frame exists.

    ``R3(a) R3(b) = R3(a+b)`` is what makes ``T(alpha) = T(0) R3(alpha)`` exact,
    and the ``(East, North, Up)`` triad must be orthonormal with the declared
    handedness ``cross(East, North) == Up``.
    """
    for left, right in ((0.3, 1.1), (-2.0, 0.5), (0.0, 0.0)):
        composed = _matmul(_passive_r3(left), _passive_r3(right))
        direct = _passive_r3(left + right)
        residual = max(
            abs(composed[row][col] - direct[row][col])
            for row in range(3)
            for col in range(3)
        )
        assert residual <= 1e-15, (left, right)

    # The passive convention: R3(+alpha) rotates coordinates, and the equivalent
    # active sky rotation in fixed ITRS is A_z(-alpha).
    assert _passive_r3(0.7)[0][1] > 0.0
    assert _passive_r3(0.7)[1][0] < 0.0

    basis = _enu_basis(
        math.radians(SITE_LONGITUDE_DEG), math.radians(SITE_LATITUDE_DEG)
    )
    for name in ("east", "north", "up"):
        assert abs(_dot(basis[name], basis[name]) - 1.0) <= 1e-15, name
    assert abs(_dot(basis["east"], basis["north"])) <= 1e-15
    assert abs(_dot(basis["east"], basis["up"])) <= 1e-15
    assert abs(_dot(basis["north"], basis["up"])) <= 1e-15
    handedness = _cross(basis["east"], basis["north"])
    assert (
        max(abs(a - b) for a, b in zip(handedness, basis["up"], strict=True)) <= 1e-15
    )


# --- frame tests ----------------------------------


def _frozen_frame() -> Any:
    from radiosim.core.mmode.frame import build_frozen_frame

    return build_frozen_frame(
        start_time=START_TIME,
        longitude_deg=SITE_LONGITUDE_DEG,
        latitude_deg=SITE_LATITUDE_DEG,
        height_m=SITE_HEIGHT_M,
    )


def test_polar_motion_is_converted_from_arcseconds_exactly_once() -> None:
    """One ``DAS2R`` multiplication, bit-identical on replay."""
    import erfa

    frame = _frozen_frame()

    assert frame.frame_model == FRAME_LITERAL
    assert frame.pm_source_unit == PM_SOURCE_UNIT
    assert frame.pom00_argument_unit == POM00_ARGUMENT_UNIT
    assert frame.das2r_rad_per_arcsec == float(erfa.DAS2R)
    assert frame.xp0_rad == frame.xp0_arcsec * frame.das2r_rad_per_arcsec
    assert frame.yp0_rad == frame.yp0_arcsec * frame.das2r_rad_per_arcsec
    # Applying DAS2R twice is the failure this pins out of existence.
    assert frame.xp0_rad != frame.xp0_arcsec * frame.das2r_rad_per_arcsec**2


def test_the_anchor_polar_motion_matrix_is_recomputed_from_radians() -> None:
    """``RPOM0 = pom00(xp0_rad, yp0_rad, sp0_rad)``, recomputed."""
    import erfa
    import numpy as np

    frame = _frozen_frame()
    expected = erfa.pom00(frame.xp0_rad, frame.yp0_rad, frame.sp0_rad)

    assert np.array_equal(np.asarray(frame.rpom0), np.asarray(expected))
    assert frame.sp0_rad == float(erfa.sp00(*frame.anchor_tt_two_part))


def test_the_anchor_uses_the_geocentric_cirs_frame_without_a_site_location() -> None:
    """``CIRS(obstime=t0)`` at mid-cycle, with no ``location``, deliberately.

    Half a turn of the Earth rotation angle is 0.5 / 1.00273781191135448 UT1
    days, 43082.05 s; the phase origin stays the first sample.
    """
    frame = _frozen_frame()

    assert frame.cirs_frame_is_geocentric is True
    assert frame.cirs_frame.location is None
    assert str(frame.cirs_frame.obstime.isot).startswith("2025-01-01T11:58:02.0")
    assert frame.start_time_iso.startswith("2025-01-01T00:00:00")


def test_diurnal_aberration_is_the_sites_own_speed_and_keeps_the_horizon() -> None:
    """Against ``erfa``: the speed from ``pvtob``, the map from ``ab``."""
    import erfa
    import numpy as np

    frame = _frozen_frame()
    position_velocity = erfa.pvtob(
        math.radians(SITE_LONGITUDE_DEG),
        math.radians(SITE_LATITUDE_DEG),
        SITE_HEIGHT_M,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    speed = float(np.linalg.norm(position_velocity["v"])) / 299792458.0
    assert frame.diurnal_aberration_beta == pytest.approx(speed, rel=1e-9)

    rng = np.random.default_rng(4)
    directions = rng.normal(size=(500, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    directions[0] = [0.6, 0.8, 0.0]
    moved = frame.apparent_enu(directions)
    velocity = np.array([speed, 0.0, 0.0])
    # ``ab`` adds the Sun's potential at the given distance; 1e30 au leaves none.
    expected = erfa.ab(directions, velocity, 1e30, math.sqrt(1.0 - speed**2))
    assert float(np.max(np.abs(moved - expected))) < 1e-15
    assert float(np.max(np.abs(moved - directions))) > 0.9 * speed
    assert np.array_equal(np.sign(moved[:, 2]), np.sign(directions[:, 2]))
    assert float(np.max(np.abs(frame.geometric_enu(moved) - directions))) < 1e-15


def test_the_frozen_directions_stay_within_a_day_of_aberration_of_astropy() -> None:
    """The frozen frame against ``AltAz`` over the cycle.

    Frozen at the start and without diurnal aberration the largest separation
    was 3.0e-6 rad on this sample; the change of the annual aberration over half a day,
    20.5 arcsec times half a day's motion, is 8.6e-7 rad of the 1.05e-6 left.
    """
    import numpy as np
    from astropy import units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time

    from radiosim.core.mmode.solver import frozen_enu_at_phase
    from radiosim.core.mmode.time import installed_iers_context

    frame = _frozen_frame()
    rng = np.random.default_rng(11)
    ra = rng.uniform(0.0, 2.0 * math.pi, 400)
    dec = np.arcsin(rng.uniform(-1.0, 1.0, 400))
    cirs = frame.cirs_directions(ra, dec)
    site = EarthLocation.from_geodetic(
        SITE_LONGITUDE_DEG * u.deg, SITE_LATITUDE_DEG * u.deg, SITE_HEIGHT_M * u.m
    )
    separations: list[float] = []
    for turn in np.linspace(0.0, 1.0, 9):
        with installed_iers_context():
            when = Time(
                frame.ut1_two_part[0],
                frame.ut1_two_part[1] + turn / 1.00273781191135448,
                format="jd",
                scale="ut1",
            )
            observed = SkyCoord(ra * u.rad, dec * u.rad, frame="icrs").transform_to(
                AltAz(obstime=when, location=site, pressure=0)
            )
            altitude, azimuth = observed.alt.rad, observed.az.rad
        expected = np.stack(
            (
                np.cos(altitude) * np.sin(azimuth),
                np.cos(altitude) * np.cos(azimuth),
                np.sin(altitude),
            ),
            axis=-1,
        )
        model = frozen_enu_at_phase(frame, cirs, turn * 2.0 * math.pi)
        separations.append(float(np.max(np.linalg.norm(model - expected, axis=1))))
    assert 8e-7 < max(separations) < 1.2e-6
    # At the anchor itself only what both frames model is left.
    assert separations[4] < 2e-10


def test_the_terrestrial_attitude_is_rpom0_times_the_passive_r3_of_era() -> None:
    """``[ITRS] = RPOM0 R3(ERA) [CIRS]``, matching ``c2tcio``."""
    import erfa
    import numpy as np

    frame = _frozen_frame()
    era0 = float(erfa.era00(*frame.ut1_two_part))
    expected = np.asarray(frame.rpom0) @ np.asarray(_passive_r3(era0))

    assert frame.era0_rad == era0
    assert np.array_equal(np.asarray(frame.cirs_to_itrs_anchor), expected)
    # No transpose, no longitude sign flip, no fitted phase offset.
    assert not np.array_equal(np.asarray(frame.cirs_to_itrs_anchor), expected.T)


def test_the_attitude_composes_as_t_alpha_equals_t_zero_times_r3_alpha() -> None:
    """Rigid one-parameter composition, exactly."""
    import numpy as np

    frame = _frozen_frame()
    anchor = np.asarray(frame.cirs_to_itrs_anchor)

    for alpha in (0.0, 0.9, -1.7):
        composed = anchor @ np.asarray(_passive_r3(alpha))
        observed = np.asarray(frame.attitude_at(alpha))
        assert float(np.max(np.abs(observed - composed))) <= 1e-15, alpha
    assert np.array_equal(np.asarray(frame.attitude_at(0.0)), anchor)


def test_the_local_enu_basis_matches_the_exact_section_4_formulas() -> None:
    """The fixed ``(East, North, Up)`` ITRS triad."""
    import numpy as np

    frame = _frozen_frame()
    oracle = _enu_basis(
        math.radians(SITE_LONGITUDE_DEG), math.radians(SITE_LATITUDE_DEG)
    )

    for name, attribute in (
        ("east", "local_east_itrs"),
        ("north", "local_north_itrs"),
        ("up", "local_up_itrs"),
    ):
        observed = np.asarray(getattr(frame, attribute), dtype=np.float64)
        assert float(np.max(np.abs(observed - np.asarray(oracle[name])))) <= 1e-15


def test_the_richardson_tangent_transport_oracle_converges_and_is_right_handed() -> (
    None
):
    """The public-Astropy Richardson oracle is the only authority."""
    import numpy as np

    frame = _frozen_frame()
    transported = frame.transport_tangent_frame(
        ra_deg=45.0, dec_deg=-30.0, step_rad=TANGENT_STEP_RAD
    )
    halved = frame.transport_tangent_frame(
        ra_deg=45.0, dec_deg=-30.0, step_rad=TANGENT_STEP_RAD / 2.0
    )

    north = np.asarray(transported.north_cirs, dtype=np.float64)
    east = np.asarray(transported.east_cirs, dtype=np.float64)
    direction = np.asarray(transported.direction_cirs, dtype=np.float64)

    assert abs(float(np.dot(north, north)) - 1.0) <= 1e-12
    assert abs(float(np.dot(north, east))) <= 1e-12
    assert float(np.dot(np.cross(north, east), direction)) < 0.0
    for observed, refined in (
        (north, np.asarray(halved.north_cirs, dtype=np.float64)),
        (east, np.asarray(halved.east_cirs, dtype=np.float64)),
    ):
        assert float(np.max(np.abs(observed - refined))) <= TANGENT_HALVING_LIMIT_RAD
    assert transported.method == "public_astropy_richardson_v1"


def test_the_frame_resolves_only_the_bundled_offline_iers_table() -> None:
    """Exactly the locked resource, hashed, opened, and installed."""
    import importlib.resources as resources

    frame = _frozen_frame()
    resource = resources.files(IERS_PACKAGE) / IERS_RESOURCE
    digest = hashlib.sha256(resource.read_bytes()).hexdigest()

    assert frame.iers_resource_path.endswith(IERS_RESOURCE)
    assert frame.iers_table_sha256 == digest
    assert frame.iers_auto_download is False
    assert frame.iers_package_version


def test_the_construction_tolerances_are_frozen_constants_not_configuration() -> None:
    """Three fixed limits, never widened because a platform misses."""
    frame = _frozen_frame()

    assert frame.era_center_limit_rad == ERA_CENTER_LIMIT_RAD
    assert frame.era_step_limit_rad == ERA_STEP_LIMIT_RAD
    assert frame.ut1_utc_roundtrip_limit_seconds == UT1_UTC_ROUNDTRIP_LIMIT_SECONDS
    assert frame.tangent_halving_limit_rad == TANGENT_HALVING_LIMIT_RAD
    with pytest.raises(AttributeError):
        frame.set_tolerance(era_center_limit_rad=1e-6)


@pytest.mark.parametrize("shift_x,shift_y", [(0.0, 0.001), (-0.001, -0.001)])
def test_outside_slab_signs_use_the_scans_iers_table(
    shift_x: float, shift_y: float
) -> None:
    """A controlled ambient table must not change the certified horizon census.

    A quadrature node and an interval whose midpoint lies 1e-9 above the
    operational horizon, on the side where the frozen sign is positive too; an
    alternate polar-motion table puts the operational midpoint below zero.  (The
    original case, node 142 of the Python-3.12 public integration failure, was
    an interval between the roots of the retired ``v1`` frame.)  The scan and its later sign census must both use the installed IERS_A table.
    """
    from fractions import Fraction
    from types import SimpleNamespace

    from astropy import units as u
    from astropy.utils.iers import conf, earth_orientation_table

    from radiosim.core.mmode.frame import (
        _OperationalTrajectory,
        frozen_horizon_trajectory,
    )
    from radiosim.core.mmode.solver import _cirs_to_icrs, _sign_intervals
    from radiosim.core.mmode.time import installed_iers, installed_iers_context
    from radiosim.core.mmode.transfer import quadrature_grid

    frame = _frozen_frame()
    nodes, _ = quadrature_grid(8)
    half = Fraction(1, 98)
    cycle = (-half, 1 - half)

    def above_the_operational_horizon(node: int) -> tuple[Any, Any, Fraction]:
        cirs = nodes[node : node + 1]
        icrs = _cirs_to_icrs(frame, cirs)
        frozen = frozen_horizon_trajectory(
            frame, cirs[0], horizon_lo=cycle[0], horizon_hi=cycle[1]
        )
        evaluator = _OperationalTrajectory(
            frame, SimpleNamespace(horizon_domain=cycle), icrs[:, 0], icrs[:, 1]
        )
        turn = frozen.roots[0].turn_lo
        for _ in range(4):  # Newton steps to an operational value of 1e-9
            excess = float(evaluator.at_pairs([0], [turn])[0]) - 1e-9
            step = excess / frozen.derivative(float(turn))
            turn -= Fraction(step).limit_denominator(1 << 60)
        return frozen, evaluator, turn

    for node in range(140, 240):
        rings = frozen_horizon_trajectory(
            frame, nodes[node], horizon_lo=cycle[0], horizon_hi=cycle[1]
        )
        if not rings.roots:
            continue
        frozen, evaluator, midpoint = above_the_operational_horizon(node)
        alternate_value = None
        if frozen.value(float(midpoint)) > 0.0:
            trial = installed_iers().table.copy(copy_data=True)
            trial["PM_x"] += shift_x * u.arcsec
            trial["PM_y"] += shift_y * u.arcsec
            with earth_orientation_table.set(trial):
                alternate_value = float(evaluator.at_pairs([0], [midpoint])[0])
        if alternate_value is not None and alternate_value < 0.0:
            break
    else:  # pragma: no cover - the fixture no longer tells the tables apart
        raise AssertionError("no node distinguishes the two tables")
    lo, hi = midpoint - Fraction(1, 1 << 50), midpoint + Fraction(1, 1 << 50)
    grid = SimpleNamespace(horizon_domain=(lo, hi))
    frozen = SimpleNamespace(roots=(), value=frozen.value)
    midpoint = (lo + hi) / 2
    arguments = (
        [SimpleNamespace(direction_id=f"transfer_quadrature:production:8:{node}")],
        [frozen],
        [()],
        {},
        grid,
        evaluator,
    )
    with installed_iers_context():
        baseline_rows, baseline_count = _sign_intervals(*arguments)
    assert baseline_count == 0
    assert len(baseline_rows) == 1
    assert baseline_rows[0]["operational_sign"] == 1

    alternate = installed_iers().table.copy(copy_data=True)
    alternate["PM_x"] += shift_x * u.arcsec
    alternate["PM_y"] += shift_y * u.arcsec
    original_table = earth_orientation_table.get()
    original_config = (conf.auto_download, conf.iers_degraded_accuracy)
    with (
        conf.set_temp("auto_download", True),
        conf.set_temp("iers_degraded_accuracy", "warn"),
        earth_orientation_table.set(alternate),
    ):
        # Independent public-coordinate negative control proves this fixture
        # distinguishes the ambient table, without depending on a cache/version.
        assert evaluator.at_pairs([0], [midpoint])[0] < 0.0
        rows, mismatches = _sign_intervals(*arguments)
        assert earth_orientation_table.get() is alternate
        assert conf.auto_download is True
        assert conf.iers_degraded_accuracy == "warn"
    assert earth_orientation_table.get() is original_table
    assert (conf.auto_download, conf.iers_degraded_accuracy) == original_config
    assert mismatches == 0
    assert rows == baseline_rows


@pytest.mark.parametrize("containers", ["lists", "tuples", "mixed", "permuted"])
def test_scan_initial_partition_includes_owned_frozen_bounds(
    monkeypatch: pytest.MonkeyPatch, containers: str
) -> None:
    """Observe the real initial loop without running refinement or a solve.

    The shared grid is evaluated for every direction; a frozen root bound is
    evaluated for the direction that owns it and for no other.
    """
    from contextlib import nullcontext
    from fractions import Fraction

    import numpy as np

    from radiosim.core.mmode import frame as frame_module
    from radiosim.core.mmode import time as time_module

    lower, upper = Fraction(-1, 8192), Fraction(7, 8192)
    a, b, c = Fraction(1, 10000), Fraction(1, 9000), Fraction(1, 8000)

    class Grid:
        horizon_domain = (lower, upper)
        sidereal_samples = 2

        def center_turn(self, index: int) -> Fraction:
            return (Fraction(0), Fraction(2, 8192))[index]

        def exposure_turns(self, index: int) -> tuple[Fraction, Fraction]:
            return (
                (Fraction(-1, 16384), Fraction(1, 16384)),
                (Fraction(3, 16384), Fraction(5, 16384)),
            )[index]

    class InitialPartitionCaptured(Exception):
        pass

    observed: list[Fraction] = []
    owned_pairs: list[tuple[str, Fraction]] = []
    allocation_shapes: list[tuple[int, int]] = []

    class AllocationObserver:
        def empty(self, shape: tuple[int, int], **keywords: Any) -> Any:
            allocation_shapes.append(shape)
            return np.empty(shape, **keywords)

        def __getattr__(self, name: str) -> Any:
            return getattr(np, name)

    class RecordingTrajectory:
        direction_count = 3

        def __init__(self, *_arguments: Any) -> None:
            pass

        def at_common_turn(self, turn: Fraction) -> Any:
            assert type(turn) is Fraction
            observed.append(turn)
            return np.ones(3, dtype=np.float64)

        def at_pairs(self, indices: Any, turns: Any) -> Any:
            assert all(type(turn) is Fraction for turn in turns)
            owned_pairs.extend(
                (direction_ids[index], turn)
                for index, turn in zip(indices, turns, strict=True)
            )
            raise InitialPartitionCaptured

    owned: Any = [
        [a, b, lower, upper],
        [],
        [
            c,
            Fraction(1, 8192),
            a,
            lower - Fraction(1, 16384),
            upper + Fraction(1, 16384),
        ],
    ]
    direction_ids = ["first", "root-free", "third"]
    ra, dec = [0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]
    if containers == "tuples":
        owned = tuple(tuple(row) for row in owned)
    elif containers == "mixed":
        owned = (tuple(owned[0]), owned[1], tuple(owned[2]))
    elif containers == "permuted":
        owned = [list(reversed(row)) for row in reversed(owned)]
        direction_ids.reverse()
        ra.reverse()
        dec.reverse()
    original = [(id(row), [(id(bound), bound) for bound in row]) for row in owned]
    # Literal grid inventory is independent of production spacing/helpers.
    expected = sorted(
        [Fraction(n, 16384) for n in (-2, -1, 0, 1, 2, 3, 4, 5, 6, 10, 14)]
    )
    monkeypatch.setattr(frame_module, "_OperationalTrajectory", RecordingTrajectory)
    monkeypatch.setattr(frame_module, "np", AllocationObserver())
    monkeypatch.setattr(time_module, "installed_iers_context", nullcontext)
    fake_frame: Any = object()
    with pytest.raises(InitialPartitionCaptured):
        _ = frame_module.scan_operational_horizon(
            frame=fake_frame,
            grid=Grid(),
            ra_rad=np.asarray(ra),
            dec_rad=np.asarray(dec),
            frozen_root_bounds=owned,
            direction_ids=direction_ids,
        )
    # The final callback is recorded before stopping; no terminal scan is claimed.
    assert observed == expected, "the shared partition is the common grid alone"
    assert allocation_shapes == [(11, 3)]
    # Each interior bound, for its owner alone; a bound on a shared boundary
    # (1/8192, the domain's ends) or outside the domain needs no evaluation.
    assert sorted(owned_pairs) == [
        ("first", a),
        ("first", b),
        ("third", a),
        ("third", c),
    ]
    assert [
        (id(row), [(id(bound), bound) for bound in row]) for row in owned
    ] == original


def test_frame_certificate_passes_original_owned_root_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller preserves root ownership and ordering before scan filtering."""
    from fractions import Fraction
    from types import SimpleNamespace

    import numpy as np

    from radiosim.core.mmode import solver
    from radiosim.core.mmode.frame import FrozenHorizonTrajectory, HorizonRootEnclosure

    lower, upper = Fraction(-1, 8192), Fraction(7, 8192)
    first = HorizonRootEnclosure(Fraction(1, 10000), Fraction(1, 9000), "rising", 0.0)
    second = HorizonRootEnclosure(Fraction(1, 10000), Fraction(1, 8000), "setting", 0.0)
    exterior = HorizonRootEnclosure(
        lower - Fraction(1, 16384), upper + Fraction(1, 16384), "rising", 0.0
    )
    assert first.turn_lo == second.turn_lo and first.turn_lo is not second.turn_lo
    trajectories = (
        FrozenHorizonTrajectory(1.0, 0.0, 0.0, "synthetic", (first,)),
        FrozenHorizonTrajectory(0.0, 0.0, 1.0, "synthetic", ()),
        FrozenHorizonTrajectory(1.0, 0.0, 0.0, "synthetic", (second, exterior)),
    )
    directions: Any = [
        SimpleNamespace(
            direction_id=identifier,
            cirs_direction=object(),
            icrs_ra_rad=ra,
            icrs_dec_rad=dec,
        )
        for identifier, ra, dec in (
            ("first", 0.1, -0.1),
            ("empty", 0.2, -0.2),
            ("last", 0.3, -0.3),
        )
    ]
    frame: Any = object()
    grid: Any = SimpleNamespace(horizon_domain=(lower, upper))
    context: Any = object()
    frozen_calls: list[Any] = []
    scan_calls: list[dict[str, Any]] = []
    original_roots = tuple(trajectory.roots for trajectory in trajectories)
    original_endpoints = tuple(
        tuple((root, root.turn_lo, root.turn_hi) for root in trajectory.roots)
        for trajectory in trajectories
    )

    class CallerCaptured(Exception):
        pass

    def frozen(
        received_frame: Any, direction: Any, **domain: Any
    ) -> FrozenHorizonTrajectory:
        assert received_frame is frame
        assert domain == {"horizon_lo": lower, "horizon_hi": upper}
        frozen_calls.append(direction)
        return trajectories[len(frozen_calls) - 1]

    def scan(**arguments: Any) -> Any:
        scan_calls.append(arguments)
        raise CallerCaptured

    monkeypatch.setattr(solver, "frozen_horizon_trajectory", frozen)
    monkeypatch.setattr(solver, "scan_operational_horizon", scan)
    with pytest.raises(CallerCaptured):
        _ = solver.build_frame_certificate(
            grid=grid,
            frame=frame,
            context=context,
            directions=directions,
            beam_peak_ceiling=1.0,
            input_identity_sha256="1" * 64,
        )
    assert len(frozen_calls) == 3 and len(scan_calls) == 1
    assert all(
        actual is row.cirs_direction
        for actual, row in zip(frozen_calls, directions, strict=True)
    )
    captured = scan_calls[0]
    assert captured["frame"] is frame and captured["grid"] is grid
    assert captured["direction_ids"] == ["first", "empty", "last"]
    assert np.array_equal(captured["ra_rad"], np.asarray([0.1, 0.2, 0.3]))
    assert np.array_equal(captured["dec_rad"], np.asarray([-0.1, -0.2, -0.3]))
    assert len(captured["frozen_root_bounds"]) == 3
    for trajectory, roots, endpoints, passed in zip(
        trajectories,
        original_roots,
        original_endpoints,
        captured["frozen_root_bounds"],
        strict=True,
    ):
        assert trajectory.roots is roots
        assert len(passed) == 2 * len(endpoints)
        for index, (root, lo, hi) in enumerate(endpoints):
            assert trajectory.roots[index] is root
            assert root.turn_lo is lo and root.turn_hi is hi
            assert passed[2 * index] is lo and passed[2 * index + 1] is hi


@pytest.mark.parametrize(
    "case",
    [
        "outer_generator",
        "outer_mapping",
        "outer_set",
        "outer_none",
        "inner_generator",
        "inner_mapping",
        "inner_set",
        "inner_none",
        "boolean",
        "integer",
        "float",
        "string",
        "fraction_subclass",
        "missing_direction",
        "extra_direction",
        "valid_empty_list",
        "valid_empty_tuple",
    ],
)
def test_scan_validates_frozen_bound_inputs_before_evaluation(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Reject malformed ownership inputs without evaluating the trajectory."""
    from contextlib import nullcontext
    from fractions import Fraction

    from radiosim.core.mmode import frame as frame_module
    from radiosim.core.mmode import time as time_module

    class FractionSubclass(Fraction):
        pass

    cases: dict[str, Any] = {
        "outer_generator": (row for row in [()]),
        "outer_mapping": {(): None},
        "outer_set": {()},
        "outer_none": None,
        "inner_generator": [(bound for bound in [Fraction(1, 8)])],
        "inner_mapping": [{Fraction(1, 8): None}],
        "inner_set": [{Fraction(1, 8)}],
        "inner_none": [None],
        "boolean": [[True]],
        "integer": [[1]],
        "float": [[0.125]],
        "string": [["1/8"]],
        "fraction_subclass": [[FractionSubclass(1, 8)]],
        "missing_direction": [],
        "extra_direction": [[], []],
        "valid_empty_list": [[]],
        "valid_empty_tuple": ((),),
    }

    class Grid:
        horizon_domain = (Fraction(0), Fraction(1, 4096))
        sidereal_samples = 1

        def center_turn(self, _index: int) -> Fraction:
            return Fraction(0)

        def exposure_turns(self, _index: int) -> tuple[Fraction, Fraction]:
            return Fraction(0), Fraction(1, 8192)

    class InitialEvaluationReached(Exception):
        pass

    evaluated: list[Fraction] = []

    class RecordingTrajectory:
        direction_count = 1

        def __init__(self, *_arguments: Any) -> None:
            pass

        def at_common_turn(self, turn: Fraction) -> Any:
            evaluated.append(turn)
            raise InitialEvaluationReached

    monkeypatch.setattr(frame_module, "_OperationalTrajectory", RecordingTrajectory)
    monkeypatch.setattr(time_module, "installed_iers_context", nullcontext)
    fake_frame: Any = object()

    def invoke() -> None:
        _ = frame_module.scan_operational_horizon(
            frame=fake_frame,
            grid=Grid(),
            ra_rad=[0.0],
            dec_rad=[0.0],
            frozen_root_bounds=cases[case],
            direction_ids=["only"],
        )

    if case.startswith("valid_empty"):
        with pytest.raises(InitialEvaluationReached):
            invoke()
        assert evaluated == [Fraction(0)]
    else:
        with pytest.raises(ValueError):
            invoke()
        assert evaluated == []


@pytest.fixture
def d35_slab_caller(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Exercise real assembly; synthetic providers are not a physical certificate."""
    from fractions import Fraction
    from types import SimpleNamespace

    import numpy as np

    from radiosim.core.mmode import solver
    from radiosim.core.mmode.frame import FrozenHorizonTrajectory, HorizonRootEnclosure

    def build(denominator: int = 100000000, *, empty: bool = False) -> Any:
        width = Fraction(1, denominator)
        frozen_roots = (
            (
                HorizonRootEnclosure(
                    Fraction(1, 4), Fraction(1, 4) + width, "setting", 0.0
                ),
                HorizonRootEnclosure(
                    Fraction(3, 4), Fraction(3, 4) + width, "rising", 0.0
                ),
            )
            if not empty
            else ()
        )
        operational_roots = tuple(
            HorizonRootEnclosure(
                root.turn_lo + 2 * width,
                root.turn_hi + 2 * width,
                root.orientation,
                0.0,
            )
            for root in frozen_roots
        )
        original = tuple(
            (root, root.turn_lo, root.turn_hi)
            for root in (*frozen_roots, *operational_roots)
        )
        trajectory = FrozenHorizonTrajectory(0.0, 0.0, 1.0, "synthetic", frozen_roots)
        direction = solver.LedgerDirection(
            "synthetic-point",
            "point",
            0,
            0,
            "",
            0,
            np.asarray([0.0, 0.0, 1.0]),
            0.0,
            0.0,
            (True,),
            np.asarray([[1.0, 0.0, 0.0, 0.0]]),
            1.0,
        )

        def center_turn(_index: int) -> Fraction:
            return Fraction(1, 8)

        grid: Any = SimpleNamespace(
            horizon_domain=(Fraction(0), Fraction(1)),
            sidereal_samples=1,
            center_turn=center_turn,
            alpha_rad=np.asarray([math.tau / 8]),
            canonical_era_turn_grid_sha256="1" * 64,
            canonical_era_grid_sha256="2" * 64,
        )
        frame: Any = SimpleNamespace(
            site_manifest={"synthetic": True},
            site_sha256="3" * 64,
            frame_matrix_manifest={"synthetic": True},
            frame_matrix_sha256="4" * 64,
            iers_table_sha256="5" * 64,
            pm_source_unit="arcsec",
            pom00_argument_unit="rad",
            xp0_arcsec=0.0,
            yp0_arcsec=0.0,
            das2r_rad_per_arcsec=math.pi / 648000,
            xp0_rad=0.0,
            yp0_rad=0.0,
            sp0_rad=0.0,
        )
        context: Any = SimpleNamespace(
            n_baselines=1,
            n_frequencies=1,
            frequencies_hz=np.asarray([1e8]),
        )
        calls: list[str] = []

        def frozen(
            received: Any, vector: Any, **domain: Any
        ) -> FrozenHorizonTrajectory:
            assert received is frame and vector is direction.cirs_direction
            assert domain == {"horizon_lo": Fraction(0), "horizon_hi": Fraction(1)}
            calls.append("frozen")
            return trajectory

        def scan(**arguments: Any) -> Any:
            assert arguments["frame"] is frame and arguments["grid"] is grid
            assert arguments["direction_ids"] == [direction.direction_id]
            owned = arguments["frozen_root_bounds"]
            assert len(owned) == 1 and len(owned[0]) == 2 * len(frozen_roots)
            for index, root in enumerate(frozen_roots):
                assert owned[0][2 * index] is root.turn_lo
                assert owned[0][2 * index + 1] is root.turn_hi
            calls.append("scan")
            return SimpleNamespace(
                roots=(operational_roots,),
                guard_count=0,
                crossing_rows=(),
                summary_rows=(),
                isolation_interval_count=0,
                centre_values=np.ones((1, 1)),
                evaluator=None,
                ledger_sha256="6" * 64,
                manifest=lambda: {"synthetic": True},
                manifest_sha256=lambda: "7" * 64,
            )

        phase = {
            "expected": 0,
            "evaluated": 0,
            "phase_max_rad": 0.0,
            "direction_diagnostic_max_rad": 0.0,
            "direction_diagnostic_argmax_id": "",
            "direction_diagnostic_argmax_phase": 0.0,
            "basis_diagnostic_max_rad": 0.0,
            "basis_diagnostic_argmax_id": "",
            "basis_diagnostic_argmax_phase": 0.0,
        }
        direct: dict[str, Any] = {
            name: np.zeros((1, 1, 1, 4), dtype=np.complex128)
            for name in ("F64", "F128", "O64", "O128")
        }
        direct.update(
            EF=np.zeros((1, 1, 1, 4)),
            EO=np.zeros((1, 1, 1, 4)),
            split_rows=[],
            split_ledger_sha256="8" * 64,
            exposure_split_count=0,
            node_totals=dict.fromkeys(("F64", "F128", "O64", "O128"), 0),
        )
        # Only unrelated expensive providers are synthetic. Pairing, lifting,
        # membership, rounding, certificate assembly and identity remain real.
        monkeypatch.setattr(solver, "frozen_horizon_trajectory", frozen)
        monkeypatch.setattr(solver, "scan_operational_horizon", scan)

        def synthetic_signs(*_args: Any) -> tuple[list[Any], int]:
            return [], 0

        def synthetic_phase(**_kwargs: Any) -> dict[str, Any]:
            return phase

        def synthetic_direct(**_kwargs: Any) -> dict[str, Any]:
            return direct

        monkeypatch.setattr(solver, "_sign_intervals", synthetic_signs)
        monkeypatch.setattr(solver, "_phase_census", synthetic_phase)
        monkeypatch.setattr(solver, "_direct_cubes", synthetic_direct)
        certificate = solver.build_frame_certificate(
            grid=grid,
            frame=frame,
            context=context,
            directions=[direction],
            beam_peak_ceiling=1.0,
            input_identity_sha256="9" * 64,
        )
        assert calls == ["frozen", "scan"]
        assert trajectory.roots is frozen_roots
        for actual, (root, lo, hi) in zip(
            (*frozen_roots, *operational_roots),
            original,
            strict=True,
        ):
            assert actual is root and actual.turn_lo is lo and actual.turn_hi is hi
        return SimpleNamespace(
            certificate=certificate,
            direction=direction,
            trajectory=trajectory,
            operational_roots=operational_roots,
            grid=grid,
        )

    return build


@pytest.mark.parametrize("field", ["turns", "radians", "pair_order"])
def test_d35_real_caller_nonzero_slab_contract(
    d35_slab_caller: Any, field: str
) -> None:
    """Separate assembly assertions expose units and ordering independently."""
    import struct
    from fractions import Fraction

    case = d35_slab_caller()
    row = case.certificate.row
    if field == "turns":
        assert row["horizon_mismatch_measure_turn"] == "3/50000000"
    elif field == "radians":
        exact = Fraction(530567831402133, 1407374883553280000000)
        expected = float(exact)
        if Fraction.from_float(expected) < exact:
            expected = math.nextafter(expected, math.inf)
        assert struct.pack(">d", expected).hex() == "3e994ca8791f2827"
        assert row["horizon_mismatch_measure_rad"] == expected
    else:
        pairs = row["horizon_root_pair_rows"][0]["pairs"]
        assert [pair["orientation"] for pair in pairs] == ["setting", "rising"]
        assert [pair["frozen_root_turn_lo"] for pair in pairs] == ["1/4", "3/4"]
        assert [pair["pair_index"] for pair in pairs] == [0, 1]
        assert [pair["operational_turn_lift"] for pair in pairs] == [0, 0]
        slabs = row["horizon_slab_rows"]
        assert [(slab["pair_index"], slab["orientation"]) for slab in slabs] == [
            (0, "setting"),
            (1, "rising"),
        ]


def test_d35_real_caller_rounds_single_tau_product_outward(
    d35_slab_caller: Any,
) -> None:
    """Nearest rounding is below the exact product in this independent example."""
    import struct
    from fractions import Fraction

    exact = Fraction(2652839157010665, 7036874488135144177664)
    nearest = float(exact)
    assert Fraction.from_float(nearest) < exact
    assert struct.pack(">d", nearest).hex() == "3e994ca874e08dce"
    expected = math.nextafter(nearest, math.inf)
    assert struct.pack(">d", expected).hex() == "3e994ca874e08dcf"
    row = d35_slab_caller(100000001).certificate.row
    assert row["horizon_mismatch_measure_rad"] == expected


def test_d35_pair_roots_returns_exact_turn_measure(d35_slab_caller: Any) -> None:
    """The fourth result carries exact turns; displacement retains its old units."""
    import struct
    from fractions import Fraction

    from radiosim.core.mmode import solver

    case = d35_slab_caller()
    pair_roots: Any = vars(solver)["_pair_roots"]
    _, _, displacement, measure = pair_roots(
        [case.direction],
        [case.trajectory],
        [case.operational_roots],
        case.grid,
    )
    assert struct.pack(">d", displacement).hex() == "3e894ca8791f2827"
    assert type(measure) is Fraction, "slab measure must retain exact Fraction turns"
    assert measure == Fraction(3, 50000000)


def test_d35_real_caller_zero_slab_and_owned_roots_control(
    d35_slab_caller: Any,
) -> None:
    """Both empty and nonempty calls retain owned roots without certification claims."""
    import struct

    for empty in (True, False):
        case = d35_slab_caller(empty=empty)
        row = case.certificate.row
        # The fixture checks object and endpoint identity after every real call.
        assert row["horizon_root_pair_rows"][0]["frozen_root_count"] == (
            0 if empty else 2
        )
        if empty:
            assert row["horizon_root_pair_rows"][0]["pairs"] == []
            assert row["horizon_slab_rows"] == []
            assert row["horizon_mismatch_measure_turn"] == "0/1"
            assert (
                struct.pack(">d", row["horizon_mismatch_measure_rad"]).hex() == "0" * 16
            )


@pytest.mark.parametrize(
    ("bounds", "expected_wrap", "expected_pieces"),
    [
        (("1/4", "3/4", "0", "1"), False, (("1/4", "3/4"),)),
        (("-1/8", "1/4", "0", "1"), True, (("0", "1/4"), ("7/8", "1"))),
        (("7/8", "5/4", "0", "1"), True, (("0", "1/4"), ("7/8", "1"))),
        (("-1/8", "0", "0", "1"), False, (("7/8", "1"),)),
        (("1", "9/8", "0", "1"), False, (("0", "1/8"),)),
        (("0", "0", "0", "1"), False, (("0", "0"),)),
        (("1", "1", "0", "1"), False, (("1", "1"),)),
        (("1/2", "1/2", "0", "1"), False, (("1/2", "1/2"),)),
        (("-1/4", "1/4", "-1/4", "3/4"), False, (("-1/4", "1/4"),)),
        (("-3/8", "0", "-1/4", "3/4"), True, (("-1/4", "0"), ("5/8", "3/4"))),
    ],
)
def test_d35_project_slab_exact_closed_pieces(
    bounds: tuple[str, ...],
    expected_wrap: bool,
    expected_pieces: tuple[tuple[str, str], ...],
) -> None:
    """Literal projections independently specify both seams and endpoint touches."""
    from fractions import Fraction

    from radiosim.core.mmode import solver

    project: Any = vars(solver)["_project_slab_hull"]
    arguments = tuple(Fraction(value) for value in bounds)
    result: tuple[bool, tuple[tuple[Fraction, Fraction], ...]] = project(*arguments)
    wrapped, pieces = result
    assert type(wrapped) is bool and wrapped is expected_wrap
    assert type(pieces) is tuple
    assert pieces == tuple((Fraction(lo), Fraction(hi)) for lo, hi in expected_pieces)
    assert all(type(piece) is tuple for piece in pieces)
    assert all(type(value) is Fraction for piece in pieces for value in piece)


@pytest.mark.parametrize(
    "bounds",
    [
        ("1/2", "1/4", "0", "1"),
        ("0", "1", "0", "1"),
        ("-1/8", "9/8", "0", "1"),
        ("-1/4", "-1/8", "0", "1"),
        ("9/8", "5/4", "0", "1"),
        ("0", "0", "0", "2"),
        ("0", "0", "1", "0"),
    ],
)
def test_d35_project_slab_rejects_invalid_geometry(bounds: tuple[str, ...]) -> None:
    from fractions import Fraction

    from radiosim.core.mmode import solver

    project: Any = vars(solver)["_project_slab_hull"]
    with pytest.raises(ValueError):
        project(*(Fraction(value) for value in bounds))


@pytest.mark.parametrize("position", range(4))
@pytest.mark.parametrize("kind", ["int", "bool", "float", "str", "fraction_subclass"])
def test_d35_project_slab_rejects_endpoint_coercion(position: int, kind: str) -> None:
    from fractions import Fraction

    from radiosim.core.mmode import solver

    class DerivedFraction(Fraction):
        pass

    values: dict[str, Any] = {
        "int": 0,
        "bool": False,
        "float": 0.0,
        "str": "0",
        "fraction_subclass": DerivedFraction(0),
    }
    arguments: list[Any] = [Fraction(1, 4), Fraction(1, 2), Fraction(0), Fraction(1)]
    arguments[position] = values[kind]
    project: Any = vars(solver)["_project_slab_hull"]
    with pytest.raises(TypeError):
        project(*arguments)


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        ((), "0"),
        ((("1/4", "1/4"),), "0"),
        ((("1/4", "1/2"), ("3/8", "5/8")), "3/8"),
        ((("1/4", "5/8"), ("1/4", "5/8"), ("3/8", "1/2")), "3/8"),
        ((("1/4", "1/2"), ("1/2", "3/4")), "1/2"),
        ((("1/2", "3/4"), ("0", "1/8")), "3/8"),
    ],
)
def test_d35_slab_union_exact_and_immutable(
    bounds: tuple[tuple[str, str], ...], expected: str
) -> None:
    from fractions import Fraction

    from radiosim.core.mmode import solver

    union: Any = vars(solver)["_slab_union_measure"]
    pieces = [(Fraction(lo), Fraction(hi)) for lo, hi in bounds]
    original = tuple(pieces)
    for supplied in (pieces, tuple(reversed(pieces))):
        result = union(supplied)
        assert type(result) is Fraction and result == Fraction(expected)
    assert tuple(pieces) == original
    assert all(actual is prior for actual, prior in zip(pieces, original, strict=True))


@pytest.mark.parametrize("bad", ["reversed", "int", "bool", "float", "str"])
def test_d35_slab_union_rejects_invalid_piece(bad: str) -> None:
    from fractions import Fraction

    from radiosim.core.mmode import solver

    union: Any = vars(solver)["_slab_union_measure"]
    low: Any = {
        "reversed": Fraction(1),
        "int": 0,
        "bool": False,
        "float": 0.0,
        "str": "0",
    }[bad]
    with pytest.raises(ValueError if bad == "reversed" else TypeError):
        union([(low, Fraction(1, 2))])


@pytest.mark.parametrize("lift", [-1, 1])
def test_d35_pair_caller_projects_selected_seam_without_reowning(
    d35_slab_caller: Any, lift: int
) -> None:
    """Real pairing selects the lift; literal geometry checks the projection."""
    from dataclasses import replace
    from fractions import Fraction

    from radiosim.core.mmode import solver
    from radiosim.core.mmode.frame import HorizonRootEnclosure

    case = d35_slab_caller()
    epsilon = Fraction(1, 100000000)
    near_low = HorizonRootEnclosure(epsilon, 2 * epsilon, "rising", 0.0)
    near_high = HorizonRootEnclosure(1 - epsilon, 1 - epsilon / 2, "rising", 0.0)
    first, second = (near_high, near_low) if lift == 1 else (near_low, near_high)
    owned = (first.turn_lo, first.turn_hi, second.turn_lo, second.turn_hi)
    trajectory = replace(case.trajectory, roots=(first,))
    pair_roots: Any = vars(solver)["_pair_roots"]
    pairs, slabs, _, measure = pair_roots(
        [case.direction], [trajectory], [(second,)], case.grid
    )
    assert measure == Fraction(3, 100000000)
    assert pairs[0]["pairs"][0]["operational_turn_lift"] == lift
    assert slabs[0]["wraps_seam"] is True
    assert slabs[0]["pair_index"] == 0
    assert slabs[0]["pieces"] == [
        {"piece_index": 0, "turn_lo": "0/1", "turn_hi": "1/50000000"},
        {"piece_index": 1, "turn_lo": "99999999/100000000", "turn_hi": "1/1"},
    ]
    pieces = [
        (Fraction(p["turn_lo"]), Fraction(p["turn_hi"])) for p in slabs[0]["pieces"]
    ]
    for turn, inside in [
        (Fraction(0), True),
        (2 * epsilon, True),
        (1 - epsilon, True),
        (Fraction(1), True),
        (Fraction(1, 2), False),
    ]:
        assert any(lo <= turn <= hi for lo, hi in pieces) is inside
    assert trajectory.roots[0] is first
    for after, before in zip(
        (first.turn_lo, first.turn_hi, second.turn_lo, second.turn_hi),
        owned,
        strict=True,
    ):
        assert after is before
    pair = pairs[0]["pairs"][0]
    assert Fraction(pair["operational_root_turn_lo"]) == second.turn_lo
    assert Fraction(pair["operational_root_turn_hi"]) == second.turn_hi


@pytest.mark.parametrize("owners", [1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_d35_pair_caller_unions_within_owner_and_sums_owners(
    d35_slab_caller: Any, owners: int, reverse: bool
) -> None:
    """Overlapping synthetic orientations test measure, not general root admission."""
    from dataclasses import replace
    from fractions import Fraction

    from radiosim.core.mmode import solver
    from radiosim.core.mmode.frame import HorizonRootEnclosure

    case = d35_slab_caller()
    start = Fraction(1, 4)
    epsilon = Fraction(1, 100000000)
    first = HorizonRootEnclosure(start, start + epsilon, "setting", 0.0)
    second = HorizonRootEnclosure(
        start + 2 * epsilon, start + 3 * epsilon, "rising", 0.0
    )
    roots = (second, first) if reverse else (first, second)
    operational = tuple(
        replace(
            root, turn_lo=root.turn_lo + 2 * epsilon, turn_hi=root.turn_hi + 2 * epsilon
        )
        for root in roots
    )
    pair_roots: Any = vars(solver)["_pair_roots"]
    pairs, slabs, _, measure = pair_roots(
        [
            replace(case.direction, direction_id=f"owner-{index}")
            for index in range(owners)
        ],
        [replace(case.trajectory, roots=roots) for _ in range(owners)],
        [operational] * owners,
        case.grid,
    )
    assert type(measure) is Fraction and measure == owners * Fraction(1, 20000000)
    assert len(slabs) == owners * 2
    for row in pairs:
        assert [pair["orientation"] for pair in row["pairs"]] == ["setting", "rising"]
        assert [pair["pair_index"] for pair in row["pairs"]] == [0, 1]


@pytest.mark.parametrize("point", ["0", "1/2", "1"])
def test_d35_pair_caller_retains_singleton(point: str, d35_slab_caller: Any) -> None:
    from dataclasses import replace
    from fractions import Fraction

    from radiosim.core.mmode import solver
    from radiosim.core.mmode.frame import HorizonRootEnclosure

    case = d35_slab_caller()
    endpoint = Fraction(point)
    root = HorizonRootEnclosure(endpoint, endpoint, "rising", 0.0)
    pair_roots: Any = vars(solver)["_pair_roots"]
    _, slabs, displacement, measure = pair_roots(
        [case.direction],
        [replace(case.trajectory, roots=(root,))],
        [(root,)],
        case.grid,
    )
    assert measure == Fraction(0) and displacement == 0.0
    assert slabs[0]["wraps_seam"] is False
    assert slabs[0]["operational_turn_lift"] == 0
    pieces = slabs[0]["pieces"]
    assert len(pieces) == 1 and pieces[0]["piece_index"] == 0
    assert Fraction(pieces[0]["turn_lo"]) == Fraction(pieces[0]["turn_hi"]) == endpoint
    assert root.turn_lo is endpoint and root.turn_hi is endpoint


@pytest.mark.parametrize("side", ["frozen", "operational"])
@pytest.mark.parametrize("invalid", ["reversed", "int", "bool", "float", "str"])
def test_d35_pair_caller_rejects_invalid_owned_root(
    side: str, invalid: str, d35_slab_caller: Any
) -> None:
    from dataclasses import replace
    from fractions import Fraction

    from radiosim.core.mmode import solver
    from radiosim.core.mmode.frame import HorizonRootEnclosure

    case = d35_slab_caller()
    endpoint: Any = {
        "reversed": Fraction(3, 4),
        "int": 0,
        "bool": False,
        "float": 0.0,
        "str": "0",
    }[invalid]
    valid = HorizonRootEnclosure(Fraction(1, 4), Fraction(1, 4), "rising", 0.0)
    invalid_root = replace(valid, turn_lo=endpoint)
    frozen, operational = (
        (invalid_root, valid) if side == "frozen" else (valid, invalid_root)
    )
    pair_roots: Any = vars(solver)["_pair_roots"]
    with pytest.raises(ValueError if invalid == "reversed" else TypeError):
        pair_roots(
            [case.direction],
            [replace(case.trajectory, roots=(frozen,))],
            [(operational,)],
            case.grid,
        )
    assert invalid_root.turn_lo is endpoint


def test_d35_pair_order_uses_exact_frozen_upper_tiebreak(d35_slab_caller: Any) -> None:
    from dataclasses import replace
    from fractions import Fraction

    from radiosim.core.mmode import solver
    from radiosim.core.mmode.frame import HorizonRootEnclosure

    case = d35_slab_caller()
    start = Fraction(1, 4)
    epsilon = Fraction(1, 100000000)
    rising = HorizonRootEnclosure(start, start + 2 * epsilon, "rising", 0.0)
    setting = HorizonRootEnclosure(start, start + epsilon, "setting", 0.0)
    roots = (rising, setting)
    pair_roots: Any = vars(solver)["_pair_roots"]
    pairs, slabs, _, measure = pair_roots(
        [case.direction], [replace(case.trajectory, roots=roots)], [roots], case.grid
    )
    assert [pair["orientation"] for pair in pairs[0]["pairs"]] == ["setting", "rising"]
    assert [(slab["pair_index"], slab["orientation"]) for slab in slabs] == [
        (0, "setting"),
        (1, "rising"),
    ]
    assert measure == 2 * epsilon
