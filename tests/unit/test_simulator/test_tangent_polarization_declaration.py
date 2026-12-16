"""A declared ``sky_model.sources[].tangent_polarization_frame`` is applied.

The declaration names the convention a source's loader writes ``Q``/``U`` in.
``position_angle: north_through_west`` (HEALPix/CMB) must be converted to the
canonical IAU north-through-east sense -- ``U`` negated, ``Q`` untouched --
before combination and before either solver sees the payload, and a declared
``coordinate_frame`` that is not the payload's own frame is rejected.

Oracle.  With no optional Jones terms the forward model is
``V = K H C E B E^H C^H H^H`` with a scalar beam ``E = e I2``, ``H = I2`` and
``C = P = [[0, 1], [1, 0]]`` for the default linear array (``X`` = East,
``Y`` = North), and ``B`` is the IAU coherency in the ``(North, East)`` basis::

    B = 1 / 2[[I + Q, U + iV], [U - iV, I - Q]]

so for any single direction, and for any sky whose fractional polarization is
the same everywhere, ``XX + YY = e^2 I`` and::

    (YY - XX) / (XX + YY) = Q / I
    XY / (XX + YY)        = (U - iV) / (2 I)
    YX / (XX + YY)        = (U + iV) / (2 I)

The ratios are written here from that formula, not taken from RadioSim.  The
direct solver transports catalogue Q/U from the ICRS tangent basis into its
apparent North/East basis per source and time (a basis rotation of a few
arcseconds here; see "Direct-RIME catalogue polarization transport" in the
migration guide), so the comparison carries an absolute tolerance
of ``2e-4`` on fractions of order ``0.1``; the ``north_through_west`` flip moves
``U / I`` by ``0.69`` (point) and ``0.6`` (HEALPix).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pytest

from radiosim.api import Simulator
from tests.fixtures.configs import valid_config_mapping, visibility_section

CANONICAL_FRAME: dict[str, str] = {
    "schema_version": "radiosim.sky-tangent-polarization.v1",
    "coordinate_frame": "icrs",
    "axes": "north_east",
    "position_angle": "north_through_east",
    "linear_complex": "q_plus_i_u",
    "stokes_v": "iau_incoming_r_minus_l",
}

#: A start time at which RA = 0 sits within a few degrees of the zenith of the
#: fixture site (longitude 21.4283 deg, latitude -30.72152 deg).
NEAR_TRANSIT_START = "2025-01-01T15:50:00"
FREQUENCY_HZ = 100e6
ORACLE_ATOL = 2e-4


def _frame(**changes: str) -> dict[str, str]:
    return {**CANONICAL_FRAME, **changes}


def _run(
    tmp_path: Path,
    source: dict[str, Any],
    *,
    sky_representation: str = "point_sources",
    correlations: str = "all",
) -> tuple[Simulator, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(
        tmp_path,
        obs_time={
            "start_time": NEAR_TRANSIT_START,
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [FREQUENCY_HZ],
            "channel_widths_hz": [1e6],
        },
        baseline_selection={"correlations": correlations},
        sky_model={"sources": [source]},
        visibility=visibility_section(sky_representation),
    )
    # A rime run whose result the receptor frame can change names it; ``celestial``
    # is the frame these values were pinned under.
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    return simulator, simulator.run(progress=False)


def _assert_iau_oracle(
    visibilities: np.ndarray,
    correlations: tuple[str, ...],
    *,
    q_over_i: float,
    u_over_i: float,
    v_over_i: float,
) -> None:
    assert correlations == ("XX", "XY", "YX", "YY")
    xx, xy, yx, yy = (visibilities[..., index] for index in range(4))
    total = xx + yy
    assert np.all(np.abs(total) > 0.0)
    np.testing.assert_allclose((yy - xx) / total, q_over_i, rtol=0, atol=ORACLE_ATOL)
    np.testing.assert_allclose(
        xy / total, (u_over_i - 1j * v_over_i) / 2, rtol=0, atol=ORACLE_ATOL
    )
    np.testing.assert_allclose(
        yx / total, (u_over_i + 1j * v_over_i) / 2, rtol=0, atol=ORACLE_ATOL
    )


# --------------------------------------------------------------------------- #
# Point sources (test_sources)
# --------------------------------------------------------------------------- #

POL_FRACTION = 0.4
POL_ANGLE_DEG = 30.0
V_FRACTION = 0.1


def _point_source(angle_deg: float, frame: dict[str, str] | None) -> dict[str, Any]:
    source: dict[str, Any] = {
        "kind": "test_sources",
        "num_sources": 1,
        "dec_deg": -30.72152,
        "polarization_fraction": POL_FRACTION,
        "polarization_angle_deg": angle_deg,
        "stokes_v_fraction": V_FRACTION,
    }
    if frame is not None:
        source["tangent_polarization_frame"] = frame
    return source


def test_point_north_through_west_declaration_negates_u(tmp_path: Path) -> None:
    west_sim, west = _run(
        tmp_path / "west",
        _point_source(POL_ANGLE_DEG, _frame(position_angle="north_through_west")),
    )
    east_sim, east = _run(
        tmp_path / "east",
        _point_source(-POL_ANGLE_DEG, _frame()),
    )
    _, undeclared = _run(tmp_path / "none", _point_source(POL_ANGLE_DEG, None))

    # The loader wrote U = p I sin(2 chi) measured North through West; the IAU
    # value is its negative.  The test_sources angle at -chi writes exactly that.
    np.testing.assert_allclose(west.visibilities, east.visibilities, rtol=1e-12)
    assert not np.allclose(west.visibilities, undeclared.visibilities, atol=1e-3)
    assert west.scientific_sha256 != undeclared.scientific_sha256
    assert west.scientific_sha256 == east.scientific_sha256

    chi = np.deg2rad(POL_ANGLE_DEG)
    _assert_iau_oracle(
        west.visibilities,
        west.correlations,
        q_over_i=POL_FRACTION * np.cos(2 * chi),
        u_over_i=-POL_FRACTION * np.sin(2 * chi),
        v_over_i=V_FRACTION,
    )
    # The undeclared source is read as IAU already: U keeps its sign.
    _assert_iau_oracle(
        undeclared.visibilities,
        undeclared.correlations,
        q_over_i=POL_FRACTION * np.cos(2 * chi),
        u_over_i=POL_FRACTION * np.sin(2 * chi),
        v_over_i=V_FRACTION,
    )

    # Provenance records the declaration the document made.
    declared = west.resolved_config["sky_model"]["sources"][0][
        "tangent_polarization_frame"
    ]
    assert declared["position_angle"] == "north_through_west"
    assert west.provenance_sha256 != east.provenance_sha256

    # The stored payload is the converted one; Q and V are untouched.
    west_point = west_sim._sky_model.point
    east_point = east_sim._sky_model.point
    assert west_point is not None and east_point is not None
    np.testing.assert_array_equal(west_point.stokes_u, east_point.stokes_u)
    np.testing.assert_array_equal(west_point.stokes_q, east_point.stokes_q)
    np.testing.assert_array_equal(west_point.stokes_v, east_point.stokes_v)


def test_point_galactic_declaration_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"sky_model\.sources\[0\] \(test_sources\)"):
        _run(
            tmp_path,
            _point_source(POL_ANGLE_DEG, _frame(coordinate_frame="galactic")),
        )
    with pytest.raises(ValueError, match="ICRS tangent basis of its RA/Dec"):
        _run(
            tmp_path / "again",
            _point_source(POL_ANGLE_DEG, _frame(coordinate_frame="galactic")),
        )


def test_mmode_consumes_the_converted_point_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m-mode reads the same converted sky the direct solver does."""
    from radiosim.core.mmode import solver

    captured: list[Any] = []

    class _Stop(Exception):
        pass

    def sentinel(request: Any) -> None:
        captured.append(request)
        raise _Stop

    monkeypatch.setattr(solver, "_mmode_pipeline", sentinel)

    def request_for(frame: dict[str, str], directory: str) -> Any:
        path = tmp_path / directory
        path.mkdir()
        mapping = valid_config_mapping(
            path,
            execution={
                "simulator": "mmode",
                "sky_loading": {"executor": "thread", "max_workers": 1},
                "mmode": {
                    "convention": "radiosim.mmode-forward.v1",
                    "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
                    "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
                    "lmax": 4,
                    "mmax": 4,
                    "quadrature_nside": 8,
                    "working_memory_bytes": 1073741824,
                    "deficit_tolerance": "recorded_only",
                },
            },
            sky_model={"sources": [_point_source(POL_ANGLE_DEG, frame)]},
        )
        mapping["receptors"] = {
            **(mapping.get("receptors") or {}),
            "frame": "celestial",
        }
        mapping["obs_time"] = {
            "mode": "full_sidereal",
            "start_time": "2025-01-01T00:00:00",
            "sidereal_samples": 97,
            "integration_fraction": 1.0,
        }
        simulator = Simulator.from_mapping(mapping, base_dir=path)
        captured.clear()
        with pytest.raises(_Stop):
            simulator.run(progress=False)
        assert len(captured) == 1
        return captured[0]

    west = request_for(_frame(position_angle="north_through_west"), "west")
    east = request_for(_frame(), "east")
    chi = np.deg2rad(POL_ANGLE_DEG)
    for request, sign in ((west, -1.0), (east, 1.0)):
        point = request.sky_model.point
        np.testing.assert_allclose(
            point.stokes_u / point.flux, sign * POL_FRACTION * np.sin(2 * chi)
        )
        np.testing.assert_allclose(
            point.stokes_q / point.flux, POL_FRACTION * np.cos(2 * chi)
        )


# --------------------------------------------------------------------------- #
# HEALPix maps (pyradiosky_file)
# --------------------------------------------------------------------------- #

NSIDE = 64  # the Simulator's default HEALPix grid when no source names one
Q_FRACTION, U_FRACTION, V_FRACTION_HPX = 0.2, -0.3, 0.05


def _write_skyh5(path: Path, *, u_sign: float, frame: str = "icrs") -> None:
    from pyradiosky import SkyModel as PyRadioSkyModel

    npix = 12 * NSIDE**2
    intensity = 10.0 + np.arange(npix, dtype=np.float64) / npix
    stokes = np.zeros((4, 1, npix), dtype=np.float64)
    stokes[0, 0] = intensity
    stokes[1, 0] = Q_FRACTION * intensity
    stokes[2, 0] = u_sign * U_FRACTION * intensity
    stokes[3, 0] = V_FRACTION_HPX * intensity
    PyRadioSkyModel(
        component_type="healpix",
        nside=NSIDE,
        hpx_order="ring",
        hpx_inds=np.arange(npix),
        spectral_type="full",
        freq_array=np.array([FREQUENCY_HZ]) * u.Hz,
        stokes=stokes * u.K,
        frame=frame,
    ).write_skyh5(str(path), clobber=True)


def _healpix_source(
    tmp_path: Path, *, u_sign: float, frame: dict[str, str] | None
) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "sky.skyh5"
    _write_skyh5(path, u_sign=u_sign)
    source: dict[str, Any] = {"kind": "pyradiosky_file", "filename": str(path)}
    if frame is not None:
        source["tangent_polarization_frame"] = frame
    return source


def test_healpix_north_through_west_declaration_negates_u(tmp_path: Path) -> None:
    def run(name: str, u_sign: float, frame: dict[str, str] | None):
        directory = tmp_path / name
        return _run(
            directory,
            _healpix_source(directory, u_sign=u_sign, frame=frame),
            sky_representation="healpix_map",
            correlations="auto",
        )

    west_sim, west = run("west", 1.0, _frame(position_angle="north_through_west"))
    east_sim, east = run("east", -1.0, _frame())
    _, undeclared = run("none", 1.0, None)

    np.testing.assert_allclose(west.visibilities, east.visibilities, rtol=1e-12)
    assert not np.allclose(west.visibilities, undeclared.visibilities, rtol=1e-3)
    assert west.scientific_sha256 != undeclared.scientific_sha256

    _assert_iau_oracle(
        west.visibilities,
        west.correlations,
        q_over_i=Q_FRACTION,
        u_over_i=-U_FRACTION,
        v_over_i=V_FRACTION_HPX,
    )
    _assert_iau_oracle(
        undeclared.visibilities,
        undeclared.correlations,
        q_over_i=Q_FRACTION,
        u_over_i=U_FRACTION,
        v_over_i=V_FRACTION_HPX,
    )

    # The converted polarized map carries the canonical frame, attached through
    # the container's stored-native identity rather than as a bare label.
    for simulator in (west_sim, east_sim):
        healpix = simulator._sky_model.healpix
        assert healpix is not None
        assert healpix.tangent_polarization_frame is not None
        assert healpix.tangent_polarization_frame.as_mapping() == CANONICAL_FRAME
        assert healpix.polarization_materialization is not None


def test_healpix_coordinate_frame_mismatch_is_rejected(tmp_path: Path) -> None:
    source = _healpix_source(
        tmp_path, u_sign=1.0, frame=_frame(coordinate_frame="galactic")
    )
    with pytest.raises(
        ValueError,
        match=(
            r"sky_model\.sources\[0\] \(pyradiosky_file\): "
            r"tangent_polarization_frame\.coordinate_frame is 'galactic', but the "
            r"loaded HEALPix payload is in the 'icrs' frame"
        ),
    ):
        _run(
            tmp_path,
            source,
            sky_representation="healpix_map",
            correlations="auto",
        )
