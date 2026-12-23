"""The backend-parity harness for Jones evaluation.

The tolerance rule is applied per term:

===========  ===================================  ==============================
Backend      Tolerance vs NumPy                   Scope
===========  ===================================  ==============================
Dask         **bit-identical**                    full ``(T, B, F, 2, 2)`` cube
JAX-CPU      ``rtol=1e-12``, ``atol=0``           full cube
===========  ===================================  ==============================

This module owns the *harness*, not the per-term cases: :func:`assert_backend_parity`
runs one cube builder on every available backend and applies the rule, so a new
term adds a parity case in three lines rather than re-deriving the fixture.
A term whose parity fails is a defect in the term, not
a tolerance to widen.

The cases here cover the shared evaluator on the
point path, on the HEALPix path (scalar and polarized), and the extracted
geometric phase.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from radiosim.backends import get_backend
from radiosim.backends.base import BackendNotAvailableError
from radiosim.core.visibility import calculate_visibility
from radiosim.core.visibility_healpix import calculate_visibility_healpix
from tests.characterization.test_tier6_current_behavior import (
    _WORKLOAD_FREQS,
    WORKLOAD_LOCATION,
    WORKLOAD_TIME_GRID,
    _solver_components,
    _workload_healpix_model,
    _workload_point_sources,
)

#: The tolerance rule, as data.
PARITY_TOLERANCE: dict[str, dict[str, float]] = {
    "dask": {"rtol": 0.0, "atol": 0.0},
    "jax": {"rtol": 1e-12, "atol": 0.0},
}

#: Absolute floor for the JAX cases that need one, as a fraction of the cube's
#: largest element: one float64 epsilon.  The cross-hands of the ``az_za`` and
#: ``ludwig3`` HEALPix cases cancel to order 1e-16 beside parallel hands of 4.69, so they
#: are round-off of that sum with no digit of their own to compare.  The two
#: backends differ there by 1.8e-16 on linux-64; on osx-arm64 both cancel alike.
CANCELLED_CROSS_HAND_FLOOR = float(np.finfo(np.float64).eps)


def _optional_backend(name: str):
    if name == "jax":
        kwargs: dict[str, Any] = {"device": "cpu"}
    elif name == "dask":
        pytest.importorskip("dask")
        kwargs = {"mode": "cpu", "chunks": "whole_array"}
    else:
        kwargs = {}
    try:
        return get_backend(name, **kwargs)
    except BackendNotAvailableError as exc:
        pytest.skip(str(exc))


def assert_backend_parity(
    build_cube: Callable[[Any], Any],
    *,
    backend_name: str,
    jax_peak_floor: float = 0.0,
) -> None:
    """Assert the parity rule for one cube builder on one backend.

    Parameters
    ----------
    build_cube
        Callable taking an ``ArrayBackend`` and returning a ``(T, B, F, 2, 2)``
        cube.  A later slice's parity case is this callable with its own term
        enabled at a physically large value, so the term is what is being tested
        rather than the noise floor.
    backend_name
        ``"dask"`` or ``"jax"``.  NumPy is the reference and is always run.
    jax_peak_floor
        Absolute floor for JAX, as a fraction of the reference cube's largest
        element.  Zero unless the case has correlations that cancel to round-off;
        Dask stays bit-identical whatever is passed.
    """
    reference_backend = get_backend("numpy")
    reference = np.asarray(reference_backend.to_numpy(build_cube(reference_backend)))

    backend = _optional_backend(backend_name)
    actual = np.asarray(backend.to_numpy(build_cube(backend)))

    assert actual.shape == reference.shape
    tolerance = PARITY_TOLERANCE[backend_name]
    if tolerance["rtol"] == 0.0 and tolerance["atol"] == 0.0:
        np.testing.assert_array_equal(actual, reference)
    else:
        floor = jax_peak_floor * float(np.max(np.abs(reference)))
        np.testing.assert_allclose(
            actual,
            reference,
            rtol=tolerance["rtol"],
            atol=tolerance["atol"] + floor,
        )


# ---------------------------------------------------------------------------
# The foundational chain cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
@pytest.mark.parametrize("polarized", [False, True])
def test_point_path_jones_evaluation_parity(
    tmp_path,
    backend_name: str,
    polarized: bool,
) -> None:
    """The shared evaluator on the point path, unpolarized and polarized."""
    instrument, beam_system, receptors = _solver_components(tmp_path)
    sources = _workload_point_sources(polarized=polarized, gaussian=False)

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=_WORKLOAD_FREQS,
            backend=backend,
            receptors=receptors,
        )

    assert_backend_parity(build, backend_name=backend_name)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
@pytest.mark.parametrize("polarized", [False, True])
def test_healpix_path_jones_evaluation_parity(
    tmp_path,
    backend_name: str,
    polarized: bool,
) -> None:
    """The same evaluator on the diffuse path -- the half that had none before."""
    instrument, beam_system, receptors = _solver_components(tmp_path)
    sky = _workload_healpix_model(polarized=polarized)

    def build(backend):
        return calculate_visibility_healpix(
            sky,
            instrument=instrument,
            beam_system=beam_system,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=_WORKLOAD_FREQS,
            backend=backend,
            receptors=receptors,
            include_polarization=polarized,
            pixel_measure="catalogue_flux",
        )

    assert_backend_parity(build, backend_name=backend_name)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_point_path_parity_with_a_circular_receptor(
    tmp_path,
    backend_name: str,
) -> None:
    """A non-identity ``C`` and ``H``, so parity tests the chain product.

    The default unrotated linear receptor has ``C=P`` and ``H=I2``. A rotated
    circular receptor reported in a linear basis makes both factors
    non-trivial and non-commuting.
    """
    instrument, beam_system, receptors = _solver_components(
        tmp_path,
        receptors={
            "default": {"basis": "circular", "feed_rotation_deg": 23.0},
            "output_basis": "linear",
        },
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=_WORKLOAD_FREQS,
            backend=backend,
            receptors=receptors,
        )

    assert_backend_parity(build, backend_name=backend_name)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_healpix_path_parity_with_a_circular_receptor(
    tmp_path,
    backend_name: str,
) -> None:
    """The diffuse path with the same non-identity receptor factors."""
    instrument, beam_system, receptors = _solver_components(
        tmp_path,
        receptors={
            "default": {"basis": "circular", "feed_rotation_deg": 23.0},
            "output_basis": "linear",
        },
    )
    sky = _workload_healpix_model(polarized=True)

    def build(backend):
        return calculate_visibility_healpix(
            sky,
            instrument=instrument,
            beam_system=beam_system,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=_WORKLOAD_FREQS,
            backend=backend,
            receptors=receptors,
            include_polarization=True,
            pixel_measure="catalogue_flux",
        )

    assert_backend_parity(build, backend_name=backend_name)


# ---------------------------------------------------------------------------
# The beam-squint case: native-feed beam squint composes E = C^dagger D_b C
# ---------------------------------------------------------------------------
#
# ``E`` is generally full when squint is enabled, including for a rotated linear
# receptor, so this reuses the established rotated-receptor recipe above rather
# than the default unrotated one -- a diagonal ``E`` would exercise the same
# array plumbing every no-squint case already covers.  ``15deg`` at the
# resolved reference frequency keeps the two displaced feed samples inside the
# main lobe at both workload channels while still being a physically large
# native-feed squint, and a term's own parity case is deliberately large.

_PARITY_SQUINT_BEAMS: dict[str, Any] = {
    "mode": "analytic",
    "model": {
        "kind": "circular_aperture",
        "taper": {"kind": "gaussian", "edge_taper_db": 10.0},
    },
    "squint": {
        "default": {
            "convention": "differential_pointing_exact_v1",
            "reference_frequency_hz": 1.0e8,
            "per_feed_offset_deg_at_reference": 15.0,
            "mechanical_feed_position_angle_deg": 40.0,
            "positive_native_feed": "x",
        }
    },
}

_PARITY_SQUINT_FREQS = np.array([1.0e8, 1.01e8], dtype=np.float64)

_PARITY_SQUINT_RECEPTORS: dict[str, Any] = {
    "default": {"basis": "linear", "feed_rotation_deg": 23.0},
}


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_point_path_parity_with_beam_squint(
    tmp_path,
    backend_name: str,
) -> None:
    """The composed squinted ``E`` on the point path.

    The default fixed-mount antenna (no ``beams.pointing``) keeps the
    boresight at the topocentric zenith, which is safe for
    a non-rotating mount -- the ``eta_p == 0`` case supplies exactly ``0.0``
    for the parallactic angle regardless of altitude, so this stays a small,
    fast workload without touching the rotating-mount zenith rejection.
    """
    instrument, beam_system, receptors = _solver_components(
        tmp_path,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": list(_PARITY_SQUINT_FREQS),
            "channel_widths_hz": [1.0e6, 1.0e6],
        },
        beams=_PARITY_SQUINT_BEAMS,
        receptors=_PARITY_SQUINT_RECEPTORS,
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=_PARITY_SQUINT_FREQS,
            backend=backend,
            receptors=receptors,
        )

    assert_backend_parity(build, backend_name=backend_name)


# ---------------------------------------------------------------------------
# The full-efield case: a full efield BeamFITS file composes E = C^dagger J
# ---------------------------------------------------------------------------
#
# Point and HEALPix solvers consume the same complete ``_ResolvedBeamJones``
# batch.  NumPy and Dask must be byte-identical, and JAX must agree at the
# existing float64 tolerance after the host matrix is transferred.  At least one
# full-efield case runs with the ``float64``/``complex128`` pair; the harness
# above already runs NumPy as the reference on every call, and the
# standard-precision fixture resolves to exactly that dtype pair.
#
# The quadrupolar science is the fixture family's generally full one, so the
# composed ``E`` has non-zero off-diagonals at the workload directions and the
# parity case measures the full-efield composition rather than the array plumbing
# every scalar case already covers.  No tolerance is widened.


def _efield_beams_block(tmp_path) -> dict[str, Any]:
    """Write one accepted full-efield transport and name it in a beams block."""
    from tests.fixtures.beamfits import (
        EfieldScienceVariant,
        write_efield_beamfits,
    )

    written = write_efield_beamfits(
        tmp_path / "efield-parity",
        science=EfieldScienceVariant.QUADRUPOLAR,
    )
    return {
        "mode": "shared_fits",
        "beam": {
            "kind": "fits",
            "angular_interpolation": "bilinear",
            "path": str(written.path),
            "normalization": "uvbeam_peak_common_v1",
            "time_convention": "exp_plus_i_omega_t",
        },
    }


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_point_path_parity_with_a_full_efield_beam(
    tmp_path,
    backend_name: str,
) -> None:
    """The composed ``E = C^dagger J_native`` on the point path."""
    instrument, beam_system, receptors = _solver_components(
        tmp_path,
        beams=_efield_beams_block(tmp_path),
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=_WORKLOAD_FREQS,
            backend=backend,
            receptors=receptors,
        )

    reference = np.asarray(get_backend("numpy").to_numpy(build(get_backend("numpy"))))
    # A diagonal ``E`` would make this case indistinguishable from the accepted
    # scalar ones, so the non-scalar structure is asserted rather than assumed.
    assert float(np.max(np.abs(reference[..., 0, 1]))) > 0.0
    assert float(np.max(np.abs(reference[..., 1, 0]))) > 0.0

    assert_backend_parity(build, backend_name=backend_name)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_healpix_path_parity_with_a_full_efield_beam(
    tmp_path,
    backend_name: str,
) -> None:
    """The diffuse path consuming the same complete full-efield batch."""
    instrument, beam_system, receptors = _solver_components(
        tmp_path,
        beams=_efield_beams_block(tmp_path),
    )
    sky = _workload_healpix_model(polarized=True)

    def build(backend):
        return calculate_visibility_healpix(
            sky,
            instrument=instrument,
            beam_system=beam_system,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=_WORKLOAD_FREQS,
            backend=backend,
            receptors=receptors,
            include_polarization=True,
            pixel_measure="catalogue_flux",
        )

    assert_backend_parity(build, backend_name=backend_name)


# ---------------------------------------------------------------------------
# One case per implemented term, at a large parameter value
# ---------------------------------------------------------------------------
#
# Each term gets a parity case with **that term alone** enabled at a large
# value.  Large, deliberately: a 1% gain error would
# leave the term's own contribution near the floating-point noise floor, and a
# parity test that passes because nothing happened is a parity test of nothing.


_PARITY_GAIN = {
    "value_convention": "casa_disk",
    "G": {
        "amplitude_error": 0.35,
        "phase_error_rad": 0.8,
        "per_antenna": [{"antenna": 1, "feed": 0, "amplitude_error": -0.4}],
        "time_model": {"kind": "sinusoidal", "depth": 0.3, "period_hours": 0.5},
    },
}

_PARITY_BANDPASS = {
    "value_convention": "casa_disk",
    "B": {
        "model": {
            "kind": "polynomial",
            "coefficients": [[1.0, 0.0], [0.4, 0.2], [-0.3, 0.0]],
        },
        "per_antenna": [
            {
                "antenna": 0,
                "feed": 1,
                "model": {"kind": "polynomial", "coefficients": [0.5, -0.25]},
            }
        ],
    },
}


# The delay and reflection cases follow the same rule: one case per term, alone, at a large
# value.  ``D``'s leakages are 20-40 per cent rather than the physical 1-5, and
# the delays are tens of nanoseconds rather than one, because a parity test that
# passes because the term barely moved the numbers is a parity test of nothing.

_PARITY_LEAKAGE = {
    "value_convention": "casa_disk",
    "D": {
        "d_terms": {"kind": "explicit", "d0": [0.3, 0.15], "d1": [-0.2, 0.25]},
        "per_antenna": [
            {
                "antenna": 1,
                "feed": 0,
                "d_term": {"kind": "frequency_polynomial", "coefficients": [0.4, 0.2]},
            }
        ],
    },
}

_PARITY_CROSSHAND = {
    "value_convention": "casa_disk",
    "X": {
        "reference_frequency_hz": 0.0,
        "phase_rad": 1.1,
        "delay_s": 3.0e-8,
        "per_antenna": [{"antenna": 1, "phase_rad": -0.7}],
    },
}

_PARITY_DELAY = {
    "Kd": {
        "reference_frequency_hz": 0.0,
        "delay_s": 2.5e-8,
        "per_antenna": [{"antenna": 0, "feed": 1, "delay_s": -4.0e-8}],
    }
}

_PARITY_REFLECTION = {
    "Rc": {
        "amplitude": 0.45,
        "cable_delay_s": 1.5e-7,
        "phase_rad": 0.9,
        "per_antenna": [{"antenna": 1, "feed": 1, "amplitude": -0.3}],
    }
}

_PARITY_ALL_TERMS = {
    **_PARITY_GAIN,
    **_PARITY_BANDPASS,
    **_PARITY_REFLECTION,
    **_PARITY_DELAY,
    **_PARITY_CROSSHAND,
    **_PARITY_LEAKAGE,
}


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
@pytest.mark.parametrize(
    ("label", "jones"),
    [
        ("G", _PARITY_GAIN),
        ("B", _PARITY_BANDPASS),
        ("G+B", {**_PARITY_GAIN, **_PARITY_BANDPASS}),
        ("D", _PARITY_LEAKAGE),
        ("X", _PARITY_CROSSHAND),
        ("Kd", _PARITY_DELAY),
        ("Rc", _PARITY_REFLECTION),
        ("all", _PARITY_ALL_TERMS),
    ],
)
def test_point_path_parity_with_a_configured_term(
    tmp_path,
    backend_name: str,
    label: str,
    jones: dict[str, Any],
) -> None:
    """Each gain and bandpass term alone, and both together, on the point path."""
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones)
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=receptors,
            jones_terms=jones_terms,
        )

    assert_backend_parity(build, backend_name=backend_name)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
@pytest.mark.parametrize(
    ("label", "jones"),
    [
        ("G", _PARITY_GAIN),
        ("B", _PARITY_BANDPASS),
        ("D", _PARITY_LEAKAGE),
        ("X", _PARITY_CROSSHAND),
        ("Kd", _PARITY_DELAY),
        ("Rc", _PARITY_REFLECTION),
        ("all", _PARITY_ALL_TERMS),
    ],
)
def test_healpix_path_parity_with_a_configured_term(
    tmp_path,
    backend_name: str,
    label: str,
    jones: dict[str, Any],
) -> None:
    """The same terms on the diffuse path, through the one shared evaluator."""
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones)
    )
    sky = _workload_healpix_model(polarized=True, frequencies=frequencies)

    def build(backend):
        return calculate_visibility_healpix(
            sky,
            instrument=instrument,
            beam_system=beam_system,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=receptors,
            jones_terms=jones_terms,
            include_polarization=True,
            pixel_measure="catalogue_flux",
        )

    assert_backend_parity(build, backend_name=backend_name)


# ---------------------------------------------------------------------------
# The ``P`` case: the receptor frame, built by the solver
# ---------------------------------------------------------------------------
#
# ``P`` is set by ``receptors.frame`` rather than by ``jones:``.  ``az_za`` is
# the former parallactic rotation and applies on every non-equatorial mount;
# ``ludwig3`` on an alt-az array needs a parked feed angle at the zenith.

_FRAME_CASES: tuple[tuple[str, dict[str, Any] | None, dict[str, Any], Any], ...] = (
    (
        "az_za",
        None,
        {
            "frame": "az_za",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        },
        "alt-az",
    ),
    (
        "az_za-nasmyth",
        None,
        {
            "frame": "az_za",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        },
        ("alt-az+nasmyth-l", "alt-az+nasmyth-r"),
    ),
    (
        "az_za-mixed",
        None,
        {
            "frame": "az_za",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        },
        ("alt-az", "equatorial"),
    ),
    (
        "ludwig3",
        None,
        {
            "frame": "ludwig3",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        },
        "fixed",
    ),
    (
        "ludwig3-parked",
        None,
        {
            "frame": "ludwig3",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
            "default": {"parked_feed_angle_deg": 23.0},
        },
        ("alt-az", "alt-az+nasmyth-r"),
    ),
    (
        "all+az_za",
        _PARITY_ALL_TERMS,
        {
            "frame": "az_za",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        },
        "alt-az",
    ),
)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
@pytest.mark.parametrize(
    ("label", "jones", "receptors", "mount_types"),
    _FRAME_CASES,
    ids=[case[0] for case in _FRAME_CASES],
)
def test_point_path_parity_with_the_receptor_frame(
    tmp_path,
    backend_name: str,
    label: str,
    jones: dict[str, Any] | None,
    receptors: dict[str, Any],
    mount_types: Any,
) -> None:
    """Each frame alone, both Nasmyth signs, a heterogeneous array, everything."""
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, resolved_receptors, jones_terms, frequencies = (
        solver_components_with_jones(
            tmp_path, jones, mount_types=mount_types, receptors=receptors
        )
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=resolved_receptors,
            jones_terms=jones_terms,
        )

    assert_backend_parity(build, backend_name=backend_name)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
@pytest.mark.parametrize(
    ("label", "jones", "receptors", "mount_types"),
    [_FRAME_CASES[0], _FRAME_CASES[3], _FRAME_CASES[5]],
    ids=[_FRAME_CASES[index][0] for index in (0, 3, 5)],
)
def test_healpix_path_parity_with_the_receptor_frame(
    tmp_path,
    backend_name: str,
    label: str,
    jones: dict[str, Any] | None,
    receptors: dict[str, Any],
    mount_types: Any,
) -> None:
    """The same term on the diffuse path, where the batch is every pixel."""
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, resolved_receptors, jones_terms, frequencies = (
        solver_components_with_jones(
            tmp_path, jones, mount_types=mount_types, receptors=receptors
        )
    )
    sky = _workload_healpix_model(polarized=True, frequencies=frequencies)

    def build(backend):
        return calculate_visibility_healpix(
            sky,
            instrument=instrument,
            beam_system=beam_system,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=resolved_receptors,
            jones_terms=jones_terms,
            pixel_measure="catalogue_flux",
        )

    assert_backend_parity(
        build,
        backend_name=backend_name,
        jax_peak_floor=(
            CANCELLED_CROSS_HAND_FLOOR if label in {"az_za", "ludwig3"} else 0.0
        ),
    )


# ---------------------------------------------------------------------------
# The ``T`` and ``Z`` cases, the two direction-dependent propagation terms
# ---------------------------------------------------------------------------
#
# Each term is run alone at a large parameter value.  These two are
# large in the way that matters for a *propagation* term: 60 TECU is a disturbed
# daytime ionosphere rather than a quiet night, the rotation measure is an order
# of magnitude above a typical mid-latitude one, and the tropospheric opacity is
# a wet millimetre-band value rather than a low-frequency one.  A parity case at
# quiet values would be a parity test of the noise floor.
#
# ``minimum_elevation_deg`` is ``0`` in every case here, deliberately: the
# HEALPix workload's direction batch is every visible pixel, including pixels a
# fraction of a degree above the horizon, and the low-elevation guard would refuse the whole run at
# any positive floor.  That is the guard working, not a tolerance being widened.

#: A humid, warm site with both Saastamoinen delays computed from the weather,
#: and a chromatic per-channel opacity carried by the wet mapping function.
_PARITY_SURFACE_METEOROLOGY: dict[str, Any] = {
    "pressure_hpa": 1013.25,
    "temperature_k": 300.0,
    "relative_humidity_percent": 85.0,
    "saturation_vapour_pressure": "itu_r_p453_water",
    "temperature_lapse_rate_k_per_km": 6.5,
}

_PARITY_TROPOSPHERE: dict[str, Any] = {
    "T": {
        "zenith_delay": {"kind": "saastamoinen", "wet_model": "saastamoinen"},
        "surface_meteorology": _PARITY_SURFACE_METEOROLOGY,
        "geoid_undulation_m": 25.0,
        "mapping_function": "niell",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_delay_m": 1e-3, "slant_opacity": 1e-3},
        "minimum_elevation_deg": 0.0,
        "opacity": {
            "model": "per_channel",
            "zenith_opacity": [0.4, 0.43, 0.46],
            "mapping_component": "wet",
        },
    }
}

#: ITU-R P.676 opacity needs channels inside 1-350 GHz and a 5 degree floor,
#: which the HEALPix workload's every-pixel batch would refuse, so this case
#: runs on the point path only.
_PARITY_TROPOSPHERE_P676: dict[str, Any] = {
    "T": {
        "zenith_delay": {"kind": "saastamoinen", "wet_model": "saastamoinen"},
        "surface_meteorology": _PARITY_SURFACE_METEOROLOGY,
        "geoid_undulation_m": 25.0,
        "mapping_function": "niell",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_delay_m": 1e-3, "slant_opacity": 1e-3},
        "minimum_elevation_deg": 5.0,
        "opacity": {"model": "itu_r_p676_12_annex2", "water_vapour": "surface_density"},
    }
}
#: Channels at 1.4, 21.4 and 41.4 GHz: the second near the 22 GHz water line
#: (0.84 GHz from it, outside Annex 2's 0.5 GHz exclusion).
_PARITY_P676_FREQUENCY: dict[str, Any] = {
    "mode": "grid",
    "starting_frequency": 1.4,
    "frequency_interval": 20.0,
    "frequency_bandwidth": 40.0,
    "channel_width": 0.001,
    "frequency_unit": "GHz",
}

_PARITY_TROPOSPHERE_SIMPLE: dict[str, Any] = {
    "T": {
        "zenith_delay": {
            "kind": "explicit",
            "zenith_hydrostatic_delay_m": 2.4,
            "zenith_wet_delay_m": 0.3,
        },
        "mapping_function": "simple",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_delay_m": 1e-3},
        "minimum_elevation_deg": 0.0,
    }
}

_PARITY_IONOSPHERE: dict[str, Any] = {
    "Z": {
        "tec": {"kind": "constant", "vertical_tec_tecu": 60.0},
        "shell_height_km": 350.0,
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        "minimum_elevation_deg": 0.0,
        "faraday": {
            "rotation_measure_rad_m2": 2.5,
            "per_antenna": [{"antenna": 1, "rotation_measure_rad_m2": -1.5}],
        },
    }
}

_PARITY_IONOSPHERE_GRADIENT: dict[str, Any] = {
    "Z": {
        "tec": {
            "kind": "gradient",
            "vertical_tec_tecu": 40.0,
            "gradient_east_tecu_per_km": 0.5,
            "gradient_north_tecu_per_km": -0.3,
            "evaluated_at": "pierce_point_shell",
        },
        "shell_height_km": 250.0,
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        "minimum_elevation_deg": 0.0,
    }
}

#: A seeded turbulent screen drifting with frozen flow: the screen's column
#: is computed on the host and must reach every backend unchanged.
_PARITY_IONOSPHERE_TURBULENT: dict[str, Any] = {
    "Z": {
        "tec": {
            "kind": "turbulent",
            "vertical_tec_tecu": 25.0,
            "strength": {"kind": "r0", "r0_m": 600.0, "reference_frequency_hz": 1.5e8},
            "outer_scale": {"kind": "von_karman", "outer_scale_m": 20000.0},
            "screen_plane": "shell",
            "seed": 20261211,
            "drift": {
                "velocity": {
                    "kind": "east_north",
                    "east_m_per_s": 180.0,
                    "north_m_per_s": -60.0,
                },
                "reference_epoch_utc": "2024-12-31T23:00:00",
            },
        },
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        "minimum_elevation_deg": 0.0,
    }
}

#: A rotation measure derived from the column and the IGRF: one angle per
#: antenna and direction, computed on the host.
_PARITY_IONOSPHERE_DERIVED_FARADAY: dict[str, Any] = {
    "Z": {
        "tec": {"kind": "constant", "vertical_tec_tecu": 60.0},
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        "minimum_elevation_deg": 0.0,
        "faraday_from_tec": {
            "field_model": "igrf14",
            "field_epoch": {"kind": "observation_time"},
            "pierce_point_coordinates": "geodetic",
            "field_height": {"kind": "screen_height"},
        },
    }
}

#: The two baseline-dependent terms.  ``M`` carries a full 2x2 -- every
#: entry different, and the cross-hand entries not zero -- so a parity failure
#: in the Hadamard multiply cannot hide in a diagonal; ``Q`` has no parameter to
#: enlarge, because both its scales come from the observation.
#: The array-wide entries reach the two autocorrelations the shipped selection
#: carries, so its *parallel-hand* values are real while its cross-hands
#: are not; the per-baseline override on the one cross baseline is complex
#: throughout, which is where a Hadamard transposition would show.
_PARITY_CLOSURE_ERROR: dict[str, Any] = {
    "value_convention": "casa_disk",
    "M": {
        "matrix": [[[1.3, 0.0], [0.9, -0.1]], [[0.9, 0.1], [0.7, 0.0]]],
        "per_baseline": [
            {
                "antennas": [0, 1],
                "matrix": [[[0.4, -0.6], [1.2, 0.3]], [[0.8, 0.15], [1.5, -0.2]]],
            }
        ],
    },
}
_PARITY_SMEARING: dict[str, Any] = {
    "Q": {"bandwidth_smearing": True, "time_smearing": True}
}

_PARITY_EVERY_TERM = {
    **_PARITY_ALL_TERMS,
    **_PARITY_TROPOSPHERE,
    **_PARITY_IONOSPHERE,
    **_PARITY_CLOSURE_ERROR,
    # The feeds of ``Kd`` differ and ``X`` and ``Rc`` are there, so ``Q`` is one
    # complex factor per product of two feeds.
    "Q": {
        **_PARITY_SMEARING["Q"],
        "bandwidth_delay_terms": ["Rc", "Kd", "X", "T", "Z"],
    },
}

_PARITY_7H_CASES = [
    ("M", _PARITY_CLOSURE_ERROR),
    ("Q", _PARITY_SMEARING),
    ("M+Q", {**_PARITY_CLOSURE_ERROR, **_PARITY_SMEARING}),
    (
        "Q-delays",
        {
            "Kd": {
                "reference_frequency_hz": 0.0,
                "per_antenna": [
                    {"antenna": 1, "feed": 0, "delay_s": 3.0e-7},
                    {"antenna": 1, "feed": 1, "delay_s": 3.0e-7},
                ],
            },
            **_PARITY_IONOSPHERE_GRADIENT,
            "Q": {**_PARITY_SMEARING["Q"], "bandwidth_delay_terms": ["Kd", "Z"]},
        },
    ),
    (
        "Q-feed-delays",
        {
            "Rc": {"amplitude": 0.4, "cable_delay_s": 7.0e-7},
            "Kd": {
                "reference_frequency_hz": 0.0,
                "per_antenna": [{"antenna": 1, "feed": 0, "delay_s": 3.0e-7}],
            },
            "X": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-7},
            "Q": {
                **_PARITY_SMEARING["Q"],
                "bandwidth_delay_terms": ["Rc", "Kd", "X"],
            },
        },
    ),
]

_PARITY_7G_CASES = [
    ("T", _PARITY_TROPOSPHERE),
    ("T-simple", _PARITY_TROPOSPHERE_SIMPLE),
    ("Z", _PARITY_IONOSPHERE),
    ("Z-gradient", _PARITY_IONOSPHERE_GRADIENT),
    ("Z-turbulent", _PARITY_IONOSPHERE_TURBULENT),
    ("Z-faraday-from-tec", _PARITY_IONOSPHERE_DERIVED_FARADAY),
    ("T+Z", {**_PARITY_TROPOSPHERE, **_PARITY_IONOSPHERE}),
]


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
@pytest.mark.parametrize(("label", "jones"), _PARITY_7G_CASES)
def test_point_path_parity_with_a_propagation_term(
    tmp_path,
    backend_name: str,
    label: str,
    jones: dict[str, Any],
) -> None:
    """``T`` and ``Z`` alone, both mapping functions, both TEC models."""
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones)
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=receptors,
            jones_terms=jones_terms,
        )

    assert_backend_parity(build, backend_name=backend_name)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
@pytest.mark.parametrize(("label", "jones"), _PARITY_7G_CASES)
def test_healpix_path_parity_with_a_propagation_term(
    tmp_path,
    backend_name: str,
    label: str,
    jones: dict[str, Any],
) -> None:
    """The same terms on the diffuse path, where the batch is every pixel.

    This is the first parity case in which a *scalar* direction-dependent factor
    multiplies every pixel of the map: ``T``'s delay and opacity vary across the
    whole visible hemisphere, not only across a primary beam.
    """
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones)
    )
    sky = _workload_healpix_model(polarized=True, frequencies=frequencies)

    def build(backend):
        return calculate_visibility_healpix(
            sky,
            instrument=instrument,
            beam_system=beam_system,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=receptors,
            jones_terms=jones_terms,
            include_polarization=True,
            pixel_measure="catalogue_flux",
        )

    assert_backend_parity(build, backend_name=backend_name)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_point_path_parity_with_itu_r_p676_opacity(
    tmp_path,
    backend_name: str,
) -> None:
    """``T`` with ITU-R P.676 opacity, at three channels from 1.4 to 41.4 GHz."""
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(
            tmp_path, _PARITY_TROPOSPHERE_P676, obs_frequency=_PARITY_P676_FREQUENCY
        )
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=receptors,
            jones_terms=jones_terms,
        )

    numpy_backend = get_backend("numpy")
    reference = np.asarray(numpy_backend.to_numpy(build(numpy_backend)))
    assert float(np.max(np.abs(reference))) > 0.0
    assert_backend_parity(build, backend_name=backend_name)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_point_path_parity_with_every_implemented_term(
    tmp_path,
    backend_name: str,
) -> None:
    """Every configurable term at once, plus the ``az_za`` receptor frame.

    A parity failure that only appears when the whole chain composes would
    otherwise go unnoticed until every term is exercised together, so the
    all-terms case is run here as well as with each term alone.
    """
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(
            tmp_path,
            _PARITY_EVERY_TERM,
            mount_types="alt-az",
            receptors={
                "frame": "az_za",
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"frame_angle_rad": 1e-3},
            },
        )
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)
    assert jones_terms.baseline_letters == ("M", "Q")
    assert jones_terms.configured_letters == (
        "G",
        "B",
        "Rc",
        "Kd",
        "X",
        "D",
        "T",
        "Z",
    )

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=receptors,
            jones_terms=jones_terms,
        )

    assert_backend_parity(build, backend_name=backend_name)


# ---------------------------------------------------------------------------
# The baseline-dependent Hadamard path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
@pytest.mark.parametrize(("label", "jones"), _PARITY_7H_CASES)
def test_point_path_parity_with_a_baseline_term(
    tmp_path,
    backend_name: str,
    label: str,
    jones: dict[str, Any],
) -> None:
    """``M`` and ``Q``, the two factors that are not in the chain at all.

    These are the first parity cases for arithmetic that happens *outside*
    ``evaluate_antenna_jones``: one elementwise complex multiply on the kernel's
    output and one real envelope multiplied into the kernel's input.  A backend
    whose ``sinc`` or whose broadcasting differed would show up here and nowhere
    else.
    """
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones)
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=receptors,
            jones_terms=jones_terms,
        )

    assert_backend_parity(build, backend_name=backend_name)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
@pytest.mark.parametrize(("label", "jones"), _PARITY_7H_CASES)
def test_healpix_path_parity_with_a_baseline_term(
    tmp_path,
    backend_name: str,
    label: str,
    jones: dict[str, Any],
) -> None:
    """The same two on the diffuse path, where ``Q`` varies over every pixel.

    The point workload's sources sit within a degree of zenith, so its residual
    delays are tiny; a HEALPix map spans the whole visible hemisphere, and the
    smearing envelope there runs from exactly one at the phase centre down to a
    real decorrelation at the horizon.  That is the case worth checking across
    backends.
    """
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones)
    )
    sky = _workload_healpix_model(polarized=True, frequencies=frequencies)

    def build(backend):
        return calculate_visibility_healpix(
            sky,
            instrument=instrument,
            beam_system=beam_system,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=receptors,
            jones_terms=jones_terms,
            include_polarization=True,
            pixel_measure="catalogue_flux",
        )

    assert_backend_parity(build, backend_name=backend_name)
