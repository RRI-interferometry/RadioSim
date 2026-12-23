"""Polarized BeamFITS files beyond the two original subsets (row 28, part B).

Supported: ``solid_angle`` files, one-feed files, two-feed files read by a
single-feed antenna, and feeds stored in either order.  Refused with a reason:
power beams, HEALPix and orthoslant grids, phased arrays, three-component
fields, mixed feed pairs.

The expected response is the fixtures' analytic quadrupolar E-field, projected
and rotated by the oracles of ``test_sci005_full_efield`` (its own Ludwig-3 map
and vector-built sky-to-beam rotation), never a call of the code under test.
"""

from __future__ import annotations

import contextlib
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.core.beam.errors import (
    BeamNormalizationError,
    UnsupportedBeamCoordinateError,
    UnsupportedBeamFeedError,
    UnsupportedBeamTypeError,
)
from radiosim.core.receptor import UnsupportedFeedGeometryError
from tests.fixtures.beamfits import (
    EfieldScienceVariant,
    UnsupportedEfieldVariant,
    build_efield_uvbeam,
    build_efield_variant,
    quadrupolar_native_jones,
)
from tests.fixtures.configs import backend_execution, valid_config_mapping
from tests.unit.test_core.test_sci005_full_efield import (
    ANT0,
    ANT1,
    PROBE_ALTITUDE_RAD,
    PROBE_AZIMUTH_RAD,
    chain_from_ludwig3,
    evaluate,
    load_efield_system,
    radiosim_azimuth_rad,
    receptors_block,
    sky_to_beam_rotation,
)

FULL = "uvbeam_peak_common_v1"
_SLOT = {"x": 0, "y": 1, "r": 0, "l": 1}


def _beam(**kwargs: Any) -> Any:
    return build_efield_uvbeam(science=EfieldScienceVariant.QUADRUPOLAR, **kwargs)


def _write(beam: Any, directory: Path, name: str = "beam.beamfits") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    beam.write_beamfits(path, clobber=True)
    return path


def _beams(path: Path, **options: Any) -> dict[str, Any]:
    return {
        "mode": "shared_fits",
        "beam": {
            "kind": "fits",
            "angular_interpolation": "bilinear",
            "path": str(path),
            "normalization": FULL,
            "frequency_interpolation": "linear",
            # The quadrupolar field is complex, in RadioSim's own convention.
            "time_convention": "exp_plus_i_omega_t",
            **options,
        },
    }


def _single(
    label: str, orientation: float, ellipticity: float, handedness: str = "iau"
) -> dict[str, Any]:
    return {
        "label": label,
        "handedness": handedness,
        "orientation_deg": orientation,
        "ellipticity_deg": ellipticity,
    }


def _one_single(single: dict[str, Any], basis: str = "linear", rotation: float = 0.0):
    """Antenna 0 has the single feed, antenna 1 the ideal pair."""
    return receptors_block(
        basis=basis,
        feed_rotation_deg=rotation,
        overrides=[{"antenna": {"kind": "number", "number": 0}, "single_feed": single}],
    )


def _all_single(single: dict[str, Any]) -> dict[str, Any]:
    return {"default": {"single_feed": single}}


def _load(tmp_path: Path, path: Path, receptors: dict[str, Any], **options: Any) -> Any:
    system, _receptors, _state = load_efield_system(
        tmp_path / "doc", beams=_beams(path, **options), receptors=receptors
    )
    return system


def _expected_native() -> np.ndarray:
    """``J_native R(psi)`` at the probes: the file's feeds in the sky's basis."""
    frame = sky_to_beam_rotation(PROBE_ALTITUDE_RAD, PROBE_AZIMUTH_RAD)
    rows = []
    for probe in range(PROBE_ALTITUDE_RAD.size):
        zenith_angle = float(np.pi / 2.0 - PROBE_ALTITUDE_RAD[probe])
        azimuth_uv = float((np.pi / 2.0 - PROBE_AZIMUTH_RAD[probe]) % (2.0 * np.pi))
        ludwig3 = np.asarray(
            quadrupolar_native_jones(
                azimuth_uv_rad=azimuth_uv, zenith_angle_rad=zenith_angle
            ),
            dtype=np.complex128,
        )
        native = chain_from_ludwig3(ludwig3, float(radiosim_azimuth_rad(azimuth_uv)))
        rows.append(native @ frame[probe])
    return np.array(rows)


def _ideal_row(label: str, orientation_deg: float) -> np.ndarray:
    """The ideal feed's response row in ``(North, East)``, written out."""
    t = math.radians(orientation_deg)
    if label in "xy":
        return np.array([math.cos(t), math.sin(t)], dtype=np.complex128)
    sign = 1.0 if label == "r" else -1.0
    return np.exp(-1j * sign * t) * np.array([1.0, sign * 1j]) / math.sqrt(2.0)


# --- solid_angle ------------------------------------------------------------------


def _solid_angle_beam() -> Any:
    """The peak beam divided, per channel, by its own ``integral |E|^2 dOmega``."""
    beam = _beam()
    zenith = np.asarray(beam.axis2_array)
    azimuth = np.asarray(beam.axis1_array)
    weight = np.sin(zenith)[:, None] * (zenith[1] - zenith[0])
    weight = weight * (azimuth[1] - azimuth[0])
    power = np.sum(np.abs(beam.data_array) ** 2, axis=(0, 1))
    omega = np.sum(power * weight, axis=(1, 2)) * np.array([1.0, 1.3, 0.7, 2.1])
    beam.data_array = beam.data_array / omega[None, None, :, None, None]
    beam.data_normalization = "solid_angle"
    beam.bandpass_array = np.array([1.0, 2.0, 3.0, 4.0])
    return beam


def test_a_solid_angle_file_gives_the_peak_files_response(tmp_path: Path) -> None:
    receptors = receptors_block()
    peak = evaluate(_load(tmp_path / "p", _write(_beam(), tmp_path / "p"), receptors))
    path = _write(_solid_angle_beam(), tmp_path / "s")
    system = _load(tmp_path / "s", path, receptors, file_normalization="solid_angle")
    np.testing.assert_allclose(evaluate(system), peak, rtol=0, atol=2e-15)
    state = system.state.handlers[0]
    assert state.file is not None and state.file.file_normalization == "solid_angle"


def test_a_solid_angle_file_needs_the_setting_of_its_own_name(tmp_path: Path) -> None:
    path = _write(_solid_angle_beam(), tmp_path / "s")
    with pytest.raises(
        BeamNormalizationError, match="Set file_normalization: solid_angle"
    ):
        _load(tmp_path, path, receptors_block())
    with pytest.raises(BeamNormalizationError, match="expected 'physical'"):
        _load(tmp_path, path, receptors_block(), file_normalization="physical")


# --- feed order -------------------------------------------------------------------


@pytest.mark.parametrize("pair", [("x", "y"), ("r", "l")])
def test_rows_are_matched_by_label_in_either_order(
    tmp_path: Path, pair: tuple[str, str]
) -> None:
    receptors = receptors_block(
        basis="linear" if pair == ("x", "y") else "circular", feed_rotation_deg=20.0
    )
    forward = _beam(feed_array=pair, feed_rotation_rad=math.radians(20.0))
    reversed_ = forward.copy()
    reversed_.data_array = forward.data_array[:, ::-1].copy()
    reversed_.feed_array = forward.feed_array[::-1].copy()
    reversed_.feed_angle = forward.feed_angle[::-1].copy()
    responses = [
        evaluate(_load(tmp_path / n, _write(beam, tmp_path / n), receptors))
        for n, beam in (("f", forward), ("r", reversed_))
    ]
    np.testing.assert_array_equal(responses[0], responses[1])
    # The label decides: the same rows under swapped labels are another beam.
    relabelled = forward.copy()
    relabelled.feed_array = forward.feed_array[::-1].copy()
    relabelled.feed_angle = forward.feed_angle[::-1].copy()
    other = evaluate(
        _load(tmp_path / "o", _write(relabelled, tmp_path / "o"), receptors)
    )
    assert np.max(np.abs(other - responses[0])) > 0.1


# --- one feed ---------------------------------------------------------------------

#: label, receptor orientation, declared ellipticity, handedness, pair rotation.
_SINGLE_CASES = [
    ("x", 90.0, 0.0, "iau", 0.0),
    ("y", 0.0, 0.0, "iau", 0.0),
    ("x", 121.0, 0.0, "optics", 31.0),
    ("r", 31.0, 45.0, "iau", 31.0),
    ("l", 31.0, 45.0, "optics", 31.0),
]


@pytest.mark.parametrize("stored", ["one-feed file", "two-feed file"])
@pytest.mark.parametrize(
    ("label", "orientation", "ellipticity", "handedness", "rotation"), _SINGLE_CASES
)
def test_a_single_feed_antenna_reads_its_own_row_of_the_file(
    tmp_path: Path,
    label: str,
    orientation: float,
    ellipticity: float,
    handedness: str,
    rotation: float,
    stored: str,
) -> None:
    """``c E = j R``: the composed response is the file's row for that label."""
    pair = ("x", "y") if label in "xy" else ("r", "l")
    beam = _beam(feed_array=pair, feed_rotation_rad=math.radians(rotation))
    if stored == "one-feed file":
        beam = beam.select(feeds=[label], inplace=False)
        assert beam.Nfeeds == 1 and beam.data_array.shape[1] == 1
    single = _single(label, orientation, ellipticity, handedness)
    system = _load(tmp_path, _write(beam, tmp_path), _all_single(single))
    response = evaluate(system)
    c = _ideal_row(label, orientation)
    expected = _expected_native()[:, _SLOT[label]]
    np.testing.assert_allclose(c @ response, expected, rtol=0, atol=1e-14)
    # ``E`` has rank one: the polarization the feed does not see is not invented.
    orthogonal = np.array([-c[1].conjugate(), c[0].conjugate()])
    np.testing.assert_allclose(orthogonal @ response, 0.0, atol=1e-14)
    record = system.state.handlers[0].file
    assert record is not None
    assert record.feed_array == ((label,) if stored == "one-feed file" else pair)


def test_r_and_l_antennas_on_one_file_have_different_keys(tmp_path: Path) -> None:
    """One file, one basis, one orientation: only the label tells them apart."""
    receptors = {
        "default": {"single_feed": _single("r", 31.0, 45.0)},
        "overrides": [
            {
                "antenna": {"kind": "number", "number": 1},
                "single_feed": _single("l", 31.0, -45.0),
            }
        ],
    }
    beam = _beam(feed_array=("r", "l"), feed_rotation_rad=math.radians(31.0))
    system = _load(tmp_path, _write(beam, tmp_path), receptors)
    assert np.max(np.abs(evaluate(system, ANT0) - evaluate(system, ANT1))) > 0.1
    assert system.response_key(ANT0) != system.response_key(ANT1)


@pytest.mark.parametrize(
    ("feeds", "receptors", "message"),
    [
        (["x"], receptors_block(), "does not equal the resolved receptor feeds"),
        (["x"], _all_single(_single("y", 0.0, 0.0)), "does not equal the resolved"),
        (["x"], _all_single(_single("r", 0.0, 45.0)), "does not equal the resolved"),
        (["x"], _all_single(_single("x", 91.0, 0.0)), "feed angles"),
        (None, _all_single(_single("x", 91.0, 0.0)), "feed angles"),
    ],
)
def test_a_file_and_a_receptor_that_disagree_are_refused(
    tmp_path: Path, feeds: list[str] | None, receptors: dict[str, Any], message: str
) -> None:
    beam = _beam()
    if feeds is not None:
        beam = beam.select(feeds=feeds, inplace=False)
    with pytest.raises(UnsupportedBeamFeedError, match=message):
        _load(tmp_path, _write(beam, tmp_path), receptors)


@pytest.mark.parametrize(
    "single",
    [
        _single("x", 90.0, 1.0),
        _single("r", 0.0, 45.0, "optics"),
        {
            **_single("x", 90.0, 0.0),
            "orientation_deg": [90.0, 90.0],
            "frequency_table": {
                "frequencies_hz": [1.0e8, 1.02e8],
                "interpolation": "linear_angles",
            },
        },
    ],
    ids=["elliptical x", "left-handed r", "tabulated"],
)
def test_an_ellipse_the_file_would_override_is_refused(
    tmp_path: Path, single: dict[str, Any]
) -> None:
    with pytest.raises(UnsupportedFeedGeometryError, match="never be read"):
        _load(tmp_path, _write(_beam(), tmp_path), _all_single(single))


def test_the_short_dipole_still_refuses_a_single_feed(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedFeedGeometryError, match="short_dipole"):
        load_efield_system(
            tmp_path,
            beams={"mode": "analytic", "model": {"kind": "short_dipole"}},
            receptors=_all_single(_single("x", 90.0, 0.0)),
        )


# --- the public run ---------------------------------------------------------------


def _run(
    work: Path,
    beams: dict[str, Any],
    receptors: dict[str, Any],
    backend: str = "numpy",
) -> tuple[Any, Any]:
    from radiosim.api import Simulator

    work.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(work, beams=beams)
    mapping["sky_model"]["sources"][0].update(
        {"polarization_fraction": 0.3, "stokes_v_fraction": 0.1}
    )
    mapping["receptors"] = receptors
    mapping["execution"].update(backend_execution(backend))
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        simulator = Simulator.from_mapping(mapping, base_dir=work)
        simulator.setup()
        return simulator, simulator.run(progress=False)


def test_a_mixed_run_reproduces_the_dual_run_on_every_formed_product(
    tmp_path: Path,
) -> None:
    beams = _beams(_write(_beam(), tmp_path / "file"))
    _, dual = _run(tmp_path / "d", beams, receptors_block())
    _, mixed = _run(tmp_path / "m", beams, _one_single(_single("x", 90.0, 0.0)))
    formed = ~np.asarray(mixed.flags)
    # Baselines (0, 0), (0, 1), (1, 1): one, two and four products.
    assert formed[0, :, 0].sum(axis=-1).tolist() == [1, 2, 4]
    scale = np.max(np.abs(dual.visibilities))
    np.testing.assert_allclose(
        mixed.visibilities[formed],
        dual.visibilities[formed],
        rtol=0,
        atol=1e-14 * scale,
    )
    assert np.all(np.isnan(mixed.visibilities[~formed]))
    # And the file's polarized response matters: a scalar beam gives another cube.
    scalar = {
        "mode": "analytic",
        "model": {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
    }
    _, other = _run(
        tmp_path / "s",
        scalar,
        {
            "frame": "az_za",
            "antenna_geometry": "per_antenna",
            **_one_single(_single("x", 90.0, 0.0)),
        },
    )
    difference = np.abs(other.visibilities[formed] - mixed.visibilities[formed])
    assert np.max(difference) > 1e-2 * scale


@pytest.mark.parametrize("backend", ["dask", "jax"])
def test_backend_parity_for_a_one_feed_file(tmp_path: Path, backend: str) -> None:
    if backend == "jax":
        pytest.importorskip("jax")
    beam = _beam().select(feeds=["y"], inplace=False)
    beams = _beams(_write(beam, tmp_path / "file"))
    receptors = _all_single(_single("y", 0.0, 0.0))
    _, reference = _run(tmp_path / "n", beams, receptors)
    _, other = _run(tmp_path / "o", beams, receptors, backend)
    np.testing.assert_array_equal(other.flags, reference.flags)
    formed = ~np.asarray(reference.flags)
    assert np.max(np.abs(reference.visibilities[formed])) > 0
    if backend == "dask":
        assert other.visibilities.tobytes() == reference.visibilities.tobytes()
    else:
        np.testing.assert_allclose(
            other.visibilities[formed], reference.visibilities[formed], rtol=1e-12
        )


def test_a_one_feed_file_run_round_trips_through_hdf5(tmp_path: Path) -> None:
    from radiosim.io.hdf5 import load_result_hdf5

    beam = _beam().select(feeds=["x"], inplace=False)
    simulator, result = _run(
        tmp_path / "w",
        _beams(_write(beam, tmp_path / "file")),
        _all_single(_single("x", 90.0, 0.0)),
    )
    loaded = load_result_hdf5(simulator.save(tmp_path / "w" / "o.h5"))
    assert loaded.scientific_sha256 == result.scientific_sha256
    assert loaded.provenance_sha256 == result.provenance_sha256
    assert loaded.visibilities.tobytes() == result.visibilities.tobytes()


# --- refusals, and the measurements behind two of them ----------------------------


@pytest.mark.parametrize(
    ("variant", "error", "reason"),
    [
        (
            UnsupportedEfieldVariant.POWER_BEAM,
            UnsupportedBeamTypeError,
            "up to a unitary matrix",
        ),
        (
            UnsupportedEfieldVariant.PHASED_ARRAY_ANTENNA,
            UnsupportedBeamTypeError,
            "beamforming weights",
        ),
        (
            UnsupportedEfieldVariant.HEALPIX_PIXELS,
            UnsupportedBeamCoordinateError,
            "wrong at any nside",
        ),
        (
            UnsupportedEfieldVariant.FEED_PAIR,
            UnsupportedBeamFeedError,
            "no one receptor basis",
        ),
    ],
)
def test_a_refused_variant_says_why(
    tmp_path: Path,
    variant: UnsupportedEfieldVariant,
    error: type[Exception],
    reason: str,
) -> None:
    beam = build_efield_variant(variant).beam
    with pytest.raises(error, match=reason):
        load_efield_system(tmp_path, beam=beam, receptors=receptors_block())


def test_an_orthoslant_grid_is_refused(tmp_path: Path) -> None:
    beam = build_efield_uvbeam()
    beam.pixel_coordinate_system = "orthoslant_zenith"
    with pytest.raises(UnsupportedBeamCoordinateError, match="no interpolation"):
        load_efield_system(tmp_path, beam=beam, receptors=receptors_block())


def test_one_power_beam_belongs_to_different_polarized_responses() -> None:
    """``J`` and ``J U`` share ``J J^H`` and part on a polarized coherency."""
    za, az, turn = math.radians(40.0), math.radians(25.0), math.radians(30.0)
    j = np.array(
        [
            [math.cos(za) * math.sin(az), math.cos(az)],
            [math.cos(za) * math.cos(az), -math.sin(az)],
        ]
    )
    k = j @ np.array(
        [[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]]
    )
    np.testing.assert_allclose(j @ j.T, k @ k.T, rtol=0, atol=1e-15)
    unpolarized, polarized = 0.5 * np.eye(2), 0.5 * np.diag([1.3, 0.7])
    np.testing.assert_allclose(
        j @ unpolarized @ j.T, k @ unpolarized @ k.T, rtol=0, atol=1e-15
    )
    assert np.max(np.abs(j @ polarized @ j.T - k @ polarized @ k.T)) > 0.1
    # Nor does it serve an unpolarized sky between two different antennas.
    assert np.max(np.abs(j @ unpolarized @ j.T - j @ unpolarized @ k.T)) > 0.1


def test_pyuvdatas_healpix_efield_interpolation_fails_at_the_zenith() -> None:
    """The refusal's measurement; if this stops failing, revisit the refusal."""
    from pyuvdata.analytic_beam import ShortDipoleBeam

    dipole = ShortDipoleBeam(feed_array=["x", "y"])
    frequency = np.array([1.0e8])
    beam = dipole.to_uvbeam(
        freq_array=frequency,
        beam_type="efield",
        pixel_coordinate_system="healpix",
        nside=32,
    )
    azimuth = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    zenith_angle = np.full(azimuth.size, math.radians(0.2))
    sampled = beam.interp(
        az_array=azimuth,
        za_array=zenith_angle,
        freq_array=frequency,
        interpolation_function="healpix_simple",
    )[0]
    exact = dipole.efield_eval(
        az_array=azimuth, za_array=zenith_angle, freq_array=frequency
    )
    assert np.max(np.abs(exact)) <= 1.0
    assert np.max(np.abs(sampled - exact)) > 0.5
