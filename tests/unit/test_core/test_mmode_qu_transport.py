"""m-mode carries catalogue Q/U from ICRS into the frozen CIRS(t0) basis (D13, R2).

The spin expansion is taken in the Celestial Intermediate Reference System
frozen at the run's start, so a catalogue's ICRS Stokes Q and U are rotated by
the position angle of ICRS North there before the expansion, the direction
ledger, the certificate's direct oracle and the input identity read them.  The
angle -- the physical rotation of the basis, the rotation part of the tangent
map -- is checked against Richardson central differences of Astropy positions
(:func:`tests.support.mmode_oracle.cirs_north_angle`), and its sign by the run
itself: the opposite rotation misses an independent direct sum.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tests.support import mmode_oracle as oracle
from tests.unit.test_core.test_mmode_receptor_frames import (
    MACHINE_LIMIT,
    POINTS,
    SHORT_DIPOLE,
    oracle_sources,
    solve_request,
)

#: Richardson differences with a 1e-4 rad step agree with the analytic
#: derivative to about 1e-11 rad; measured 1.3e-11 rad over 404 directions.
ANGLE_LIMIT_RAD = 5e-11


def test_the_vectorised_angle_matches_astropy_differences() -> None:
    from astropy.coordinates import CIRS
    from astropy.time import Time

    from radiosim.core.mmode.time import installed_iers_context
    from radiosim.core.polarization_transport import icrs_to_cirs_tangent_angle

    rng = np.random.default_rng(3)
    ra = np.r_[rng.uniform(0.0, 2 * math.pi, 200), np.deg2rad([30.0, 60.0, 150.0])]
    dec = np.r_[
        np.arcsin(rng.uniform(-0.999, 0.999, 200)), np.deg2rad([-25.0, -75.0, -30.0])
    ]
    frame = CIRS(obstime=Time("2025-01-01T00:00:00", scale="utc"))
    with installed_iers_context():
        angle = icrs_to_cirs_tangent_angle(ra, dec, frame)

    class _Frame:
        cirs_frame = type("A", (), {"astropy_frame": frame})()

    expected, _ = oracle.cirs_north_angle(_Frame(), oracle.icrs_vectors(ra, dec))
    assert np.max(np.abs(np.angle(np.exp(1j * (angle - expected))))) < ANGLE_LIMIT_RAD
    # At (RA 30, Dec -25), 2025-01-01: 266.0910 arcsec; the image of North
    # alone, the audit's rule, gave 266.0895 (owner decision R2).
    assert abs(math.degrees(angle[-3]) * 3600.0 - 266.0910) < 2e-4


def test_the_resolved_point_stokes_are_the_transported_catalogue_stokes(
    tmp_path: Path,
) -> None:
    from radiosim.core.mmode import solver

    request = solve_request(tmp_path, frame="celestial")
    _grid, frame, context = oracle.frozen_setup(request)
    _cirs, stokes, _icrs = solver._resolve_point_component(  # pyright: ignore[reportPrivateUsage]
        request, frame, context, lmax=16
    )
    vectors = oracle.icrs_vectors(
        [math.radians(row[1]) for row in POINTS],
        [math.radians(row[2]) for row in POINTS],
    )
    angle, _ = oracle.cirs_north_angle(frame, vectors)
    catalogue = np.array([[row[4], row[5]] for row in POINTS])
    expected = (catalogue[:, 0] + 1j * catalogue[:, 1]) * np.exp(2j * angle)
    resolved = stokes[:, 0, 1] + 1j * stokes[:, 0, 2]
    assert np.max(np.abs(resolved - expected)) < 1e-10
    # Stokes I and V do not rotate.
    assert np.array_equal(stokes[:, 0, 0], [row[3] for row in POINTS])
    assert np.array_equal(stokes[:, 0, 3], [row[6] for row in POINTS])
    # The rotation is not negligible: 2 * 7.7e-3 rad at Dec -75.
    assert np.max(np.abs(resolved - catalogue[:, 0] - 1j * catalogue[:, 1])) > 1e-3


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_transported_run_matches_the_direct_sum_and_the_sign_is_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sign: float
) -> None:
    """The short-dipole polarized run against the oracle with each sign."""
    request = solve_request(tmp_path, beams=SHORT_DIPOLE)
    cube, info = oracle.mmode_horizon_free_cube(request, lmax=24, nside=16)
    true_angle = oracle.cirs_north_angle
    monkeypatch.setattr(
        oracle,
        "cirs_north_angle",
        lambda frame, vectors, step=1e-4: (
            sign * true_angle(frame, vectors, step)[0],
            true_angle(frame, vectors, step)[1],
        ),
    )
    expected = oracle.direct_oracle_cube(
        request,
        info["grid"],
        info["frame"],
        sources=oracle_sources(),
        receptor_frame="celestial",
        beam_kind="dipole",
    )
    error = oracle.relative(cube, expected)
    if sign > 0:
        assert error < MACHINE_LIMIT
    else:
        assert error > 1e-4


def test_fixed_polarization_rows_keep_their_jy_under_mmode(tmp_path: Path) -> None:
    """A BBS row read with ``polarization_spectrum: fixed`` keeps Q, U and V in
    Jy while Stokes I follows its power law (the rule the direct solver uses)."""
    from radiosim import Simulator
    from radiosim.core.mmode import solver
    from tests.unit.test_core.test_mmode_receptor_frames import mmode_mapping

    sky = tmp_path / "fixed.bbs"
    sky.write_text(
        "# (Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency='60000000.0', "
        "SpectralIndex='[]') = format\n\n"
        "F0, POINT, 60.0deg, -75.0deg, 2.0, 0.3, -0.2, 0.05, , [-0.8]\n"
    )
    mapping = mmode_mapping(tmp_path, frame="celestial")
    mapping["sky_model"] = {
        "flux_unit": "Jy",
        "sources": [
            {
                "kind": "bbs",
                "filename": str(sky),
                "polarization_spectrum": "fixed",
                "tangent_polarization_frame": mapping["sky_model"]["sources"][0][
                    "tangent_polarization_frame"
                ],
            }
        ],
    }
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    request = simulator.build_solve_request()
    assert bool(np.all(request.source_arrays["fixed_polarization_mask"]))
    _grid, frame, context = oracle.frozen_setup(request)
    _cirs, stokes, _icrs = solver._resolve_point_component(  # pyright: ignore[reportPrivateUsage]
        request, frame, context, lmax=16
    )
    angle, _ = oracle.cirs_north_angle(
        frame, oracle.icrs_vectors([math.radians(60.0)], [math.radians(-75.0)])
    )
    assert abs(stokes[0, 0, 0] - 2.0 * (50.0 / 60.0) ** -0.8) < 1e-14
    assert (
        abs(
            stokes[0, 0, 1]
            + 1j * stokes[0, 0, 2]
            - (0.3 - 0.2j) * np.exp(2j * angle[0])
        )
        < 1e-10
    )
    assert stokes[0, 0, 3] == 0.05


def test_fixed_polarization_mmode_matches_the_independent_direct_sum(
    tmp_path: Path,
) -> None:
    """Two channels, spectral index -0.8: Stokes I scales, Q/U/V stay in Jy."""
    from radiosim import Simulator
    from tests.unit.test_core.test_mmode_receptor_frames import (
        CANONICAL_TANGENT_FRAME,
        mmode_mapping,
    )

    sky = tmp_path / "fixed.bbs"
    sky.write_text(
        "# (Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency='60000000.0', "
        "SpectralIndex='[]') = format\n\n"
        "F0, POINT, 60.0deg, -75.0deg, 2.0, 0.3, -0.2, 0.05, , [-0.8]\n"
        "F1, POINT, 200.0deg, -62.0deg, 1.0, -0.1, 0.25, -0.03, , [-0.8]\n"
    )
    mapping = mmode_mapping(tmp_path, beams=SHORT_DIPOLE)
    mapping["obs_frequency"] = {
        "mode": "explicit",
        "channel_frequencies_hz": [50e6, 70e6],
        "channel_widths_hz": [1e6, 1e6],
    }
    mapping["sky_model"] = {
        "flux_unit": "Jy",
        "sources": [
            {
                "kind": "bbs",
                "filename": str(sky),
                "polarization_spectrum": "fixed",
                "tangent_polarization_frame": CANONICAL_TANGENT_FRAME,
            }
        ],
    }
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    request = simulator.build_solve_request()
    cube, info = oracle.mmode_horizon_free_cube(request, lmax=24, nside=16)
    sources = []
    for ra, dec, values in (
        (60.0, -75.0, (2.0, 0.3, -0.2, 0.05)),
        (200.0, -62.0, (1.0, -0.1, 0.25, -0.03)),
    ):
        stokes = np.array([[*values], [*values]])
        stokes[:, 0] = values[0] * (np.array([50e6, 70e6]) / 60e6) ** -0.8
        sources.append(
            {
                "ra": math.radians(ra),
                "dec": math.radians(dec),
                "stokes": stokes,
                "gauss": None,
            }
        )
    expected = oracle.direct_oracle_cube(
        request,
        info["grid"],
        info["frame"],
        sources=sources,
        receptor_frame="celestial",
        beam_kind="dipole",
    )
    assert oracle.relative(cube, expected) < MACHINE_LIMIT
    # Scaling Q, U and V with Stokes I instead misses by far more.
    scaled = [dict(source) for source in sources]
    for source in scaled:
        factor = (np.array([50e6, 70e6]) / 60e6) ** -0.8
        source["stokes"] = source["stokes"].copy()
        source["stokes"][:, 1:] *= factor[:, None]
    wrong = oracle.direct_oracle_cube(
        request,
        info["grid"],
        info["frame"],
        sources=scaled,
        receptor_frame="celestial",
        beam_kind="dipole",
    )
    assert oracle.relative(cube, wrong) > 1e-3
