"""The time convention of complex BeamFITS samples (row 90).

A BeamFITS file does not say whether its phases are ``exp(+i omega t)`` or
``exp(-i omega t)`` phasors, and the two give different visibilities, so a
document must state it for a file with complex samples.

The oracle of the two public runs has no phasor convention of its own and calls
no RadioSim code.  It draws the source's electric field as real waveforms in
three dimensions, projects them on an east-west and a north-south dipole,
delays the dipole outputs in time, and correlates the two antennas' real
voltages with one discrete Fourier transform.  Both files describe those same
delays, one in each convention.
"""

from __future__ import annotations

import contextlib
import io
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from radiosim.core.beam import BeamTimeConventionError
from radiosim.io.beam_config import FITSBeamSourceConfig
from tests.fixtures.beamfits import (
    EfieldScienceVariant,
    build_efield_uvbeam,
    build_scalar_efield_uvbeam,
    canonical_frequency_grid,
)
from tests.fixtures.configs import valid_config_mapping
from tests.unit.test_core.test_sci005_full_efield import (
    ANT0,
    ANT1,
    evaluate,
    load_efield_system,
    receptors_block,
)

PLUS = "exp_plus_i_omega_t"
MINUS = "exp_minus_i_omega_t"
FULL = "uvbeam_peak_common_v1"
FREQUENCIES_HZ = canonical_frequency_grid()
SPEED_OF_LIGHT = 299792458.0


def _write(beam: Any, path: Path, samples: np.ndarray | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if samples is not None:
        beam.data_array = np.array(samples)
    beam.write_beamfits(path, clobber=True)
    return path


def _source(path: Path, normalization: str, **options: Any) -> dict[str, Any]:
    return {
        "kind": "fits",
        "angular_interpolation": "bilinear",
        "path": str(path),
        "normalization": normalization,
        "frequency_interpolation": "linear",
        **options,
    }


def _shared(path: Path, normalization: str, **options: Any) -> dict[str, Any]:
    return {"mode": "shared_fits", "beam": _source(path, normalization, **options)}


def _per_antenna(*sources: dict[str, Any]) -> dict[str, Any]:
    return {
        "mode": "per_antenna_fits",
        "assignments": [
            {"antenna": {"kind": "number", "number": number}, "beam": source}
            for number, source in enumerate(sources)
        ],
    }


def _load(tmp_path: Path, beams: dict[str, Any], receptors: Any = None) -> Any:
    system, _receptors, _state = load_efield_system(
        tmp_path, beams=beams, receptors=receptors or receptors_block()
    )
    return system


_COMPLEX: dict[str, Callable[[], Any]] = {
    "peak": build_scalar_efield_uvbeam,
    FULL: lambda: build_efield_uvbeam(science=EfieldScienceVariant.QUADRUPOLAR),
}


def _real(normalization: str) -> Any:
    if normalization == FULL:
        return build_efield_uvbeam(science=EfieldScienceVariant.CROSSED_IDEAL_DIPOLE)
    beam = build_scalar_efield_uvbeam()
    beam.data_array = np.abs(beam.data_array).astype(np.complex128)
    return beam


# --- when the field is needed -----------------------------------------------------


@pytest.mark.parametrize("normalization", ["peak", FULL])
def test_a_complex_file_is_refused_without_it_and_both_readings_are_named(
    tmp_path: Path, normalization: str
) -> None:
    path = _write(_COMPLEX[normalization](), tmp_path / "b.beamfits")
    with pytest.raises(BeamTimeConventionError) as error:
        _load(tmp_path, _shared(path, normalization))
    assert f"time_convention: {PLUS}" in str(error.value)
    assert f"time_convention: {MINUS}" in str(error.value)


@pytest.mark.parametrize("normalization", ["peak", FULL])
@pytest.mark.parametrize("convention", [PLUS, MINUS])
def test_a_real_file_needs_none_and_refuses_one(
    tmp_path: Path, normalization: str, convention: str
) -> None:
    path = _write(_real(normalization), tmp_path / "b.beamfits")
    handler = _load(tmp_path / "a", _shared(path, normalization)).state.handlers[0]
    assert handler.file.time_convention is None
    assert "time_convention" not in handler.to_snapshot()["file"]
    with pytest.raises(BeamTimeConventionError, match="every sample .* is real"):
        _load(tmp_path / "b", _shared(path, normalization, time_convention=convention))


def test_one_complex_sample_in_an_unobserved_channel_is_enough(tmp_path: Path) -> None:
    """The question is asked of the file, not of the channels a run observes."""
    beam = _real("peak")
    samples = np.array(beam.data_array)
    samples[0, 0, 3, 2, 1] *= np.exp(1e-6j)
    samples[1, 1, 3, 2, 1] = samples[0, 0, 3, 2, 1]
    path = _write(beam, tmp_path / "b.beamfits", samples)
    # The fixture document observes 100 to 102 MHz; channel 3 is 130 MHz.
    with pytest.raises(BeamTimeConventionError, match="complex samples"):
        _load(tmp_path, _shared(path, "peak"))


def test_the_config_accepts_only_the_two_literals() -> None:
    for value in (PLUS, MINUS):
        source = FITSBeamSourceConfig.model_validate(
            {
                "kind": "fits",
                "angular_interpolation": "bilinear",
                "path": "b.beamfits",
                "time_convention": value,
            }
        )
        assert source.model_dump()["time_convention"] == value
    unstated = FITSBeamSourceConfig.model_validate(
        {"kind": "fits", "angular_interpolation": "bilinear", "path": "b.beamfits"}
    )
    assert "time_convention" not in unstated.model_dump()
    for value in ("exp_plus", "", True, 1):
        with pytest.raises(ValidationError):
            FITSBeamSourceConfig.model_validate(
                {
                    "kind": "fits",
                    "angular_interpolation": "bilinear",
                    "path": "b.beamfits",
                    "time_convention": value,
                }
            )


# --- the two readings are one conjugation -------------------------------------------


def _solid_angle(beam: Any) -> Any:
    beam.data_normalization = "solid_angle"
    beam.data_array = beam.data_array * np.array([0.3, 0.5, 0.7, 1.1])[:, None, None]
    return beam


def _swapped(beam: Any) -> Any:
    beam.feed_array = beam.feed_array[::-1].copy()
    beam.feed_angle = beam.feed_angle[::-1].copy()
    beam.data_array = beam.data_array[:, ::-1].copy()
    return beam


@pytest.mark.parametrize(
    ("normalization", "prepare", "options", "receptors"),
    [
        ("peak", lambda beam: beam, {}, None),
        (FULL, lambda beam: beam, {}, None),
        (FULL, _solid_angle, {"file_normalization": "solid_angle"}, None),
        (FULL, _swapped, {}, None),
        (FULL, lambda beam: beam, {"zenith_row_tolerance": 1e-3}, None),
        (
            FULL,
            lambda beam: beam.select(feeds=["y"], inplace=False),
            {},
            {
                "default": {
                    "single_feed": {
                        "label": "y",
                        "handedness": "iau",
                        "orientation_deg": 0.0,
                        "ellipticity_deg": 0.0,
                    }
                }
            },
        ),
    ],
    ids=["scalar", "full", "solid angle", "y first", "zenith mean", "one feed"],
)
def test_the_minus_reading_conjugates_every_accepted_variant(
    tmp_path: Path,
    normalization: str,
    prepare: Callable[[Any], Any],
    options: dict[str, Any],
    receptors: dict[str, Any] | None,
) -> None:
    """A file and its conjugate, each under its own convention, are one beam."""
    beam = prepare(_COMPLEX[normalization]())
    path = _write(beam, tmp_path / "plus.beamfits")
    conjugate = _write(beam, tmp_path / "minus.beamfits", np.conj(beam.data_array))

    def response(name: str, file: Path, convention: str) -> np.ndarray:
        beams = _shared(file, normalization, time_convention=convention, **options)
        return evaluate(
            _load(tmp_path / name, beams, receptors), ANT0, frequency_hz=115e6
        )

    plus = response("a", path, PLUS)
    minus = response("b", conjugate, MINUS)
    misread = response("c", path, MINUS)
    np.testing.assert_allclose(minus, plus, rtol=0, atol=1e-15)
    assert np.max(np.abs(misread - plus)) > 1e-2


# --- two public runs against waveforms ----------------------------------------------

_POSITIONS = np.array([[7.0, -2.0, 0.4], [0.0, 0.0, 0.0]])
_STOKES = (3.0, 0.6, -0.5, 0.4)
_RA_DEG, _DEC_DEG = 80.0, -20.0
_LOCATION = (21.4283, -30.72152, 1051.69)
_START = "2024-12-31T20:00:00"

#: Feed outputs as ``(gain, delay in s)`` of the east and the north dipole.
_FEEDS = {
    "x": {"east": (1.0, 0.0), "north": (0.25, 0.9e-9)},
    "y": {"east": (-0.35, 0.4e-9), "north": (0.9, 1.7e-9)},
}


def _run(work: Path, beams: dict[str, Any], *, polarized: bool) -> np.ndarray:
    from radiosim.api import Simulator

    work.mkdir(parents=True, exist_ok=True)
    stokes = _STOKES if polarized else (_STOKES[0], 0.0, 0.0, 0.0)
    sky = work / "sky.bbs"
    sky.write_text(
        "# (Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency='1.0e8', "
        "SpectralIndex='[]') = format\n\n"
        f"S0, POINT, {_RA_DEG}deg, {_DEC_DEG}deg, "
        + ", ".join(str(value) for value in stokes)
        + ", , [0.0]\n"
    )
    source: dict[str, Any] = {"kind": "bbs", "filename": str(sky)}
    if polarized:
        source["tangent_polarization_frame"] = {
            "schema_version": "radiosim.sky-tangent-polarization.v1",
            "coordinate_frame": "icrs",
            "axes": "north_east",
            "position_angle": "north_through_east",
            "linear_complex": "q_plus_i_u",
            "stokes_v": "iau_incoming_r_minus_l",
        }
    mapping = valid_config_mapping(work, beams=beams, sky_sources=[source])
    rows = "".join(
        f"ANT{number} {number} 0 {east} {north} {up} 14.0\n"
        for number, (east, north, up) in enumerate(_POSITIONS)
    )
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n" + rows
    )
    mapping["obs_time"].update({"start_time": _START, "duration_seconds": 1.0})
    mapping["obs_frequency"] = {
        "mode": "explicit",
        "channel_frequencies_hz": FREQUENCIES_HZ.tolist(),
        "channel_widths_hz": [1e6] * FREQUENCIES_HZ.size,
    }
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        simulator = Simulator.from_mapping(mapping, base_dir=work)
        simulator.setup()
        result = simulator.run(progress=False)
    # Baselines (0, 0), (0, 1), (1, 1).
    return np.asarray(result.visibilities)[0, 1]


def _direction_and_tangents() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The source and its north and east tangents in east-north-up axes."""
    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time

    longitude, latitude, height = _LOCATION
    frame = AltAz(
        obstime=Time(_START, scale="utc"),
        location=EarthLocation.from_geodetic(longitude, latitude, height),
    )

    def vector(dec_deg: float) -> np.ndarray:
        horizontal = SkyCoord(_RA_DEG * u.deg, dec_deg * u.deg).transform_to(frame)
        altitude, azimuth = horizontal.alt.rad, horizontal.az.rad
        return np.array(
            [
                math.cos(altitude) * math.sin(azimuth),
                math.cos(altitude) * math.cos(azimuth),
                math.sin(altitude),
            ]
        )

    direction = vector(_DEC_DEG)
    north = vector(_DEC_DEG + 0.01) - vector(_DEC_DEG - 0.01)
    north -= direction * (north @ direction)
    north /= np.linalg.norm(north)
    # Looking at the sky, east is to the left of north: north x direction.
    return direction, north, np.cross(north, direction)


def _waveform_visibility(
    frequency_hz: float,
    feeds: list[dict[str, dict[str, tuple[float, float]]]],
    stokes: tuple[float, float, float, float],
) -> np.ndarray:
    """``<v_p v_q*>`` of real voltages, products in the order xx, xy, yx, yy."""
    direction, north, east = _direction_and_tangents()
    time = np.arange(64) / 64 / frequency_hz
    omega = 2.0 * math.pi * frequency_hz

    # Real fields (north, east) as functions of time.  In the last one the
    # vector turns from north through east at the antenna: IAU Stokes V > 0.
    half = math.sqrt(0.5)
    fields: dict[str, Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]] = {
        "north": lambda t: (np.cos(omega * t), 0.0 * t),
        "east": lambda t: (0.0 * t, np.cos(omega * t)),
        "diagonal": lambda t: (half * np.cos(omega * t), half * np.cos(omega * t)),
        "turning": lambda t: (half * np.cos(omega * t), half * np.sin(omega * t)),
    }

    def voltage_phasors(name: str, antenna: int) -> np.ndarray:
        # The visibilities are phased to the zenith: the correlator takes out the
        # arrival delay a zenith source would have.
        path = _POSITIONS[antenna] @ (direction - np.array([0.0, 0.0, 1.0]))
        lead = float(path) / SPEED_OF_LIGHT
        dipoles = {"east": np.array([1.0, 0, 0]), "north": np.array([0, 1.0, 0])}
        phasors = []
        for feed in ("x", "y"):
            voltage = np.zeros(time.size)
            for dipole, (gain, delay) in feeds[antenna][feed].items():
                along_north, along_east = fields[name](time + lead - delay)
                voltage += gain * (
                    along_north * (north @ dipoles[dipole])
                    + along_east * (east @ dipoles[dipole])
                )
            phasors.append(np.fft.fft(voltage)[1] * 2.0 / time.size)
        return np.array(phasors)

    part = {
        name: np.outer(voltage_phasors(name, 0), np.conj(voltage_phasors(name, 1)))
        for name in fields
    }
    unpolarized = 0.5 * (part["north"] + part["east"])
    total, q, u, v = stokes
    return (
        total * unpolarized
        + q * 0.5 * (part["north"] - part["east"])
        + u * (part["diagonal"] - unpolarized)
        + v * (part["turning"] - unpolarized)
    ).reshape(4)


def _delay_samples(delay_s: float, convention: str) -> np.ndarray:
    sign = -1.0 if convention == PLUS else 1.0
    return np.exp(sign * 2j * np.pi * FREQUENCIES_HZ * delay_s)[:, None, None]


def _dipole_file(path: Path, convention: str) -> tuple[Path, np.ndarray]:
    """Two delayed, leaky dipoles on a one-degree grid, and each channel's peak."""
    azimuth = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    zenith = np.linspace(0.0, np.pi / 2.0, 91)
    ones = np.ones((zenith.size, azimuth.size))
    cosine = np.cos(zenith)[:, None]
    # Components along the azimuth and the zenith-angle unit vectors.
    dipoles = {
        "east": np.array([-np.sin(azimuth) * ones, cosine * np.cos(azimuth)]),
        "north": np.array([np.cos(azimuth) * ones, cosine * np.sin(azimuth)]),
    }
    samples = np.zeros((2, 2, FREQUENCIES_HZ.size, *ones.shape), dtype=np.complex128)
    for row, feed in enumerate(("x", "y")):
        for dipole, (gain, delay) in _FEEDS[feed].items():
            samples[:, row] += (
                gain * _delay_samples(delay, convention) * dipoles[dipole][:, None]
            )
    peak = np.abs(samples).max(axis=(0, 1, 3, 4))
    beam = build_efield_uvbeam(
        zenith_angle_rad=zenith,
        azimuth_uv_rad=azimuth,
        data_array=samples / peak[:, None, None],
    )
    return _write(beam, path), peak


def test_a_cross_polar_delayed_file_gives_the_waveform_visibilities(
    tmp_path: Path,
) -> None:
    """Full efield, polarized source, different delays on every dipole."""
    cubes = {}
    for convention in (PLUS, MINUS):
        path, peak = _dipole_file(tmp_path / f"{convention}.beamfits", convention)
        cubes[convention] = _run(
            tmp_path / convention,
            _shared(path, FULL, time_convention=convention),
            polarized=True,
        )
    expected = np.array(
        [
            _waveform_visibility(frequency, [_FEEDS, _FEEDS], _STOKES) / scale**2
            for frequency, scale in zip(FREQUENCIES_HZ, peak, strict=True)
        ]
    )
    largest = np.max(np.abs(expected))
    # Bilinear interpolation on the one-degree grid leaves 6.6e-5.
    for cube in cubes.values():
        assert np.max(np.abs(cube - expected)) < 1e-4 * largest

    misread = _run(
        tmp_path / "misread", _shared(path, FULL, time_convention=PLUS), polarized=True
    )
    assert np.max(np.abs(misread - expected)) > 0.2 * largest


def test_a_delayed_scalar_antenna_gives_the_waveform_visibilities(
    tmp_path: Path,
) -> None:
    """Scalar ``peak``: antenna 0's beam is delayed, antenna 1's is real."""
    delay = 1.7e-9
    real_beam = _real("peak")
    real = np.array(real_beam.data_array)
    real_file = _write(real_beam, tmp_path / "real.beamfits")
    undelayed = _run(
        tmp_path / "undelayed",
        _per_antenna(_source(real_file, "peak"), _source(real_file, "peak")),
        polarized=False,
    )

    def waveform(tau: float) -> np.ndarray:
        feeds = {"x": {"east": (1.0, tau)}, "y": {"north": (1.0, tau)}}
        still = {"x": {"east": (1.0, 0.0)}, "y": {"north": (1.0, 0.0)}}
        stokes = (1.0, 0.0, 0.0, 0.0)
        return np.array(
            [
                _waveform_visibility(frequency, [feeds, still], stokes)[0]
                for frequency in FREQUENCIES_HZ
            ]
        )

    # The fringe itself has the waveforms' sign, so the delay can be held to it.
    np.testing.assert_allclose(
        np.exp(1j * np.angle(undelayed[:, 0])),
        np.exp(1j * np.angle(waveform(0.0))),
        rtol=0,
        atol=1e-3,
    )
    expected = undelayed[:, 0] * waveform(delay) / waveform(0.0)
    for convention, sign in ((PLUS, 1.0), (MINUS, -1.0)):
        beam = _real("peak")
        path = _write(
            beam,
            tmp_path / f"{convention}.beamfits",
            real * _delay_samples(delay, convention),
        )
        for stated, holds in ((convention, True), ((PLUS, MINUS)[sign > 0], False)):
            cube = _run(
                tmp_path / f"{convention}-{stated}",
                _per_antenna(
                    _source(path, "peak", time_convention=stated),
                    _source(real_file, "peak"),
                ),
                polarized=False,
            )
            error = np.max(np.abs(cube[:, 0] - expected)) / np.max(np.abs(expected))
            assert error < 1e-13 if holds else error > 0.5


# --- identity, records and the m-mode solver ----------------------------------------


def test_one_file_under_two_conventions_is_two_beams(tmp_path: Path) -> None:
    path = _write(build_scalar_efield_uvbeam(), tmp_path / "b.beamfits")
    system = _load(
        tmp_path,
        _per_antenna(
            _source(path, "peak", time_convention=PLUS),
            _source(path, "peak", time_convention=MINUS),
        ),
    )
    first, second = system.state.handlers
    assert (first.file.time_convention, second.file.time_convention) == (PLUS, MINUS)
    assert first.file.sha256 == second.file.sha256
    assert first.scientific_fingerprint != second.scientific_fingerprint
    assert first.definition_fingerprint != second.definition_fingerprint
    assert system.response_key(ANT0) != system.response_key(ANT1)
    np.testing.assert_array_equal(evaluate(system, ANT1), np.conj(evaluate(system)))


def test_the_convention_reaches_the_mmode_kernel_through_beam_loading(
    tmp_path: Path,
) -> None:
    """``mmode`` reads the same loaded beam, so nothing there states a sign."""
    from radiosim import Simulator
    from radiosim.core.mmode import solver
    from tests.support import mmode_oracle
    from tests.unit.test_core.test_mmode_receptor_frames import mmode_mapping

    beam = _COMPLEX[FULL]()
    path = _write(beam, tmp_path / "plus.beamfits")
    conjugate = _write(beam, tmp_path / "minus.beamfits", np.conj(beam.data_array))
    altitude = np.radians([80.0, 55.0, 30.0])
    azimuth = np.radians([20.0, 130.0, 290.0])
    enu = np.stack(
        [
            np.cos(altitude) * np.sin(azimuth),
            np.cos(altitude) * np.cos(azimuth),
            np.sin(altitude),
        ],
        axis=-1,
    )

    def kernel(name: str, file: Path, convention: str) -> np.ndarray:
        mapping = mmode_mapping(
            tmp_path / name, beams=_shared(file, FULL, time_convention=convention)
        )
        mapping["obs_frequency"]["channel_frequencies_hz"] = [100e6]
        simulator = Simulator.from_mapping(mapping, base_dir=tmp_path / name)
        simulator.setup()
        _grid, _frame, context = mmode_oracle.frozen_setup(
            simulator.build_solve_request()
        )
        fields = solver.section6_kernel(
            context, enu, stokes_fields=("I", "Q", "U", "V")
        )
        return np.stack([fields[field] for field in ("I", "Q", "U", "V")])

    plus = kernel("a", path, PLUS)
    np.testing.assert_allclose(kernel("b", conjugate, MINUS), plus, rtol=0, atol=1e-15)
    assert np.max(np.abs(kernel("c", path, MINUS) - plus)) > 1e-2


def test_the_stated_convention_is_recorded_and_survives_hdf5(tmp_path: Path) -> None:
    from radiosim.api import Simulator
    from radiosim.io.hdf5 import load_result_hdf5

    path = _write(_COMPLEX[FULL](), tmp_path / "b.beamfits")
    results = {}
    for convention in (PLUS, MINUS):
        mapping = valid_config_mapping(
            tmp_path, beams=_shared(path, FULL, time_convention=convention)
        )
        simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
        results[convention] = simulator.run(progress=False)
        loaded = load_result_hdf5(simulator.save(tmp_path / f"{convention}.h5"))
        assert loaded.scientific_sha256 == results[convention].scientific_sha256
        assert loaded.beam_snapshot["handlers"][0]["file"]["time_convention"] == (
            convention
        )
    assert results[PLUS].scientific_sha256 != results[MINUS].scientific_sha256
    beam = results[MINUS].resolved_config["beams"]["beam"]
    assert beam["time_convention"] == MINUS
