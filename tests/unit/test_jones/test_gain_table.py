"""Complex gains read from a file into ``G``: CSV and pyuvdata ``UVCal``.

Expected values are the numbers written into the file, or the written
interpolation formula evaluated by hand; the end-to-end case is the closed
form ``V -> |g|^2 V`` for a real common gain.
"""

from __future__ import annotations

import cmath
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.core.jones_errors import IdentityJonesTermError, InvalidJonesConfigError
from radiosim.io.config_resolution import ConfigSchemaError
from tests.unit.test_core.test_jones_resolution import resolve_for, simulator_for
from tests.unit.test_jones.test_backend_parity import assert_backend_parity
from tests.unit.test_jones.test_stochastic_terms import _cube, _term

_HEADER = "antenna_number,feed,time_mjd,frequency_hz,gain_real,gain_imag\n"
#: The fixture band: 100, 101 and 102 MHz.
_FREQUENCIES = (1.00e8, 1.01e8, 1.02e8)


def _run_times(tmp_path: Path) -> np.ndarray:
    simulator = simulator_for(tmp_path, None)
    return np.asarray(
        simulator._resolved.observation.time_grid.as_astropy().mjd, dtype=np.float64
    )


def _table_block(path: Path, **fields: Any) -> dict[str, Any]:
    return {
        "G": {
            "table": {
                "format": "csv",
                "unused_antennas": "ignore",
                "path": str(path),
                **fields,
            }
        }
    }


def _full_grid_csv(
    tmp_path: Path,
) -> tuple[Path, dict[tuple[int, int, int, int], complex]]:
    """Every antenna, feed, run time and channel, with distinct values."""
    times = _run_times(tmp_path)
    values: dict[tuple[int, int, int, int], complex] = {}
    lines = [_HEADER]
    for antenna in (0, 1):
        for feed in (0, 1):
            for t_index, time in enumerate(times):
                for f_index, frequency in enumerate(_FREQUENCIES):
                    value = complex(
                        1.0 + 0.1 * antenna + 0.01 * feed + 0.001 * t_index,
                        0.2 * f_index - 0.05 * antenna,
                    )
                    values[(antenna, feed, t_index, f_index)] = value
                    lines.append(
                        f"{antenna},{feed},{float(time)!r},{frequency!r},"
                        f"{value.real!r},{value.imag!r}\n"
                    )
    path = tmp_path / "gains.csv"
    path.write_text("".join(lines))
    return path, values


@pytest.mark.parametrize("convention", ["casa_disk", "pyuvdata"])
def test_an_exact_table_gives_the_file_values(tmp_path, convention: str) -> None:
    path, values = _full_grid_csv(tmp_path)
    term = _term(
        resolve_for(
            tmp_path,
            _table_block(
                path,
                value_convention=convention,
                time_interpolation="exact",
                frequency_interpolation="exact",
            ),
        ),
        "G",
    )
    assert term.is_time_dependent
    assert term.is_frequency_dependent
    times = _run_times(tmp_path)
    for (antenna, feed, t_index, f_index), value in values.items():
        got = term.gains_at_time(float(times[t_index]), _FREQUENCIES[f_index])[
            antenna, feed
        ]
        expected = value if convention == "casa_disk" else value.conjugate()
        assert got == expected


def test_a_table_multiplies_the_rest_of_g(tmp_path) -> None:
    path = tmp_path / "g.csv"
    path.write_text(_HEADER + "*,*,*,*,0.5,0.5\n")
    term = _term(
        resolve_for(
            tmp_path,
            {
                "G": {
                    "amplitude_error": 0.2,
                    "phase_error_rad": 0.3,
                    "table": {
                        "format": "csv",
                        "unused_antennas": "ignore",
                        "path": str(path),
                        "value_convention": "casa_disk",
                    },
                },
                "value_convention": "casa_disk",
            },
        ),
        "G",
    )
    expected = 1.2 * cmath.exp(0.3j) * complex(0.5, 0.5)
    got = term.gains_at_time(_run_times(tmp_path)[0])
    np.testing.assert_allclose(got, np.full((2, 2), expected), rtol=1e-15)
    assert not term.is_time_dependent
    assert not term.is_frequency_dependent


def test_a_real_common_table_gain_scales_the_cube_by_its_square(tmp_path) -> None:
    """``V_pq -> g^2 V_pq`` for a real gain ``g`` on every feed."""
    path = tmp_path / "g.csv"
    path.write_text(_HEADER + "*,*,*,*,1.25,0.0\n")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    baseline = _cube(tmp_path / "a", None)
    scaled = _cube(
        tmp_path / "b",
        _table_block(path, value_convention="casa_disk"),
    )
    np.testing.assert_allclose(scaled, baseline * 1.25**2, rtol=1e-13, atol=0.0)


def _two_node_csv(tmp_path: Path, left: complex, right: complex) -> Path:
    path = tmp_path / "two.csv"
    path.write_text(
        _HEADER
        + f"*,*,*,0.995e8,{left.real!r},{left.imag!r}\n"
        + f"*,*,*,1.025e8,{right.real!r},{right.imag!r}\n"
    )
    return path


def test_linear_real_imaginary_interpolation_follows_its_formula(tmp_path) -> None:
    left, right = complex(1.0, 0.5), complex(0.0, -1.5)
    path = _two_node_csv(tmp_path, left, right)
    term = _term(
        resolve_for(
            tmp_path,
            _table_block(
                path,
                value_convention="casa_disk",
                frequency_interpolation="linear",
                complex_interpolation="real_imaginary",
            ),
        ),
        "G",
    )
    for frequency in _FREQUENCIES:
        weight = (frequency - 0.995e8) / (1.025e8 - 0.995e8)
        expected = left + weight * (right - left)
        got = term.gains_at_time(_run_times(tmp_path)[0], frequency)[0, 0]
        assert abs(got - expected) < 1e-15


def test_linear_amplitude_phase_takes_the_shorter_arc(tmp_path) -> None:
    """Phases +3.0 and -3.0 rad: the short way crosses pi, not zero."""
    left, right = 2.0 * cmath.exp(3.0j), 1.0 * cmath.exp(-3.0j)
    path = _two_node_csv(tmp_path, left, right)
    term = _term(
        resolve_for(
            tmp_path,
            _table_block(
                path,
                value_convention="casa_disk",
                frequency_interpolation="linear",
                complex_interpolation="amplitude_phase",
            ),
        ),
        "G",
    )
    for frequency in _FREQUENCIES:
        weight = (frequency - 0.995e8) / (1.025e8 - 0.995e8)
        amplitude = 2.0 + weight * (1.0 - 2.0)
        phase = 3.0 + weight * (2.0 * math.pi - 6.0)
        expected = amplitude * cmath.exp(1j * phase)
        got = term.gains_at_time(_run_times(tmp_path)[0], frequency)[0, 0]
        assert abs(got - expected) < 1e-14


def test_a_table_is_never_extrapolated(tmp_path) -> None:
    path = tmp_path / "short.csv"
    path.write_text(_HEADER + "*,*,*,1.0e8,1.0,0.1\n*,*,*,1.01e8,1.0,0.2\n")
    with pytest.raises(InvalidJonesConfigError, match="never extrapolated"):
        resolve_for(
            tmp_path,
            _table_block(
                path,
                value_convention="casa_disk",
                frequency_interpolation="linear",
                complex_interpolation="real_imaginary",
            ),
        )


def test_an_exact_table_refuses_a_channel_it_does_not_hold(tmp_path) -> None:
    path = tmp_path / "short.csv"
    path.write_text(_HEADER + "*,*,*,1.0e8,1.0,0.1\n*,*,*,1.01e8,1.0,0.2\n")
    with pytest.raises(InvalidJonesConfigError, match="no frequency_hz node equals"):
        resolve_for(
            tmp_path,
            _table_block(
                path, value_convention="casa_disk", frequency_interpolation="exact"
            ),
        )


@pytest.mark.parametrize(
    ("rows", "fields", "message"),
    [
        ("*,*,*,1.0e8,1.0,0.1\n", {}, "explicit frequency nodes"),
        ("*,*,*,*,1.0,0.1\n", {"frequency_interpolation": "exact"}, "remove"),
        ("0,*,*,*,1.0,0.1\n", {}, "antenna 1 feed 0 has no row"),
        ("*,*,*,*,1.0,0.1\n*,*,*,*,2.0,0.1\n", {}, "repeated row"),
        ("*,*,*,*,1.0,0.1\n*,*,*,1.0e8,1.0,0.1\n", {}, "mixes a \\* frequency_hz"),
        ("*,2,*,*,1.0,0.1\n", {}, "feed must be 0, 1 or \\*"),
    ],
)
def test_malformed_or_incomplete_tables_are_refused(
    tmp_path, rows: str, fields: dict[str, Any], message: str
) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(_HEADER + rows)
    with pytest.raises(InvalidJonesConfigError, match=message):
        resolve_for(
            tmp_path, _table_block(path, value_convention="casa_disk", **fields)
        )


def test_a_wrong_header_is_refused(tmp_path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("antenna,feed,time,frequency,re,im\n*,*,*,*,1.0,0.0\n")
    with pytest.raises(InvalidJonesConfigError, match="first row must be exactly"):
        resolve_for(tmp_path, _table_block(path, value_convention="casa_disk"))


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (
            {"format": "csv", "unused_antennas": "ignore", "path": "g.csv"},
            "needs value_convention",
        ),
        (
            {
                "format": "csv",
                "unused_antennas": "ignore",
                "path": "g.csv",
                "value_convention": "casa_disk",
                "feed_jones": [-5, -6],
            },
            "feed_jones applies to a uvcal table only",
        ),
        (
            {"format": "uvcal", "unused_antennas": "ignore", "path": "g.calh5"},
            "needs feed_jones",
        ),
        (
            {
                "format": "uvcal",
                "unused_antennas": "ignore",
                "path": "g.calh5",
                "feed_jones": [-5, -6],
                "value_convention": "pyuvdata",
            },
            "remove value_convention",
        ),
        (
            {
                "format": "uvcal",
                "unused_antennas": "ignore",
                "path": "g.calh5",
                "feed_jones": [-5, -5],
            },
            "two different jones codes",
        ),
        (
            {
                "format": "csv",
                "unused_antennas": "ignore",
                "path": "g.csv",
                "value_convention": "casa_disk",
                "frequency_interpolation": "linear",
            },
            "complex_interpolation .* is required",
        ),
        (
            {
                "format": "csv",
                "unused_antennas": "ignore",
                "path": "g.csv",
                "value_convention": "casa_disk",
                "complex_interpolation": "real_imaginary",
            },
            "applies only when an axis interpolates linearly",
        ),
    ],
)
def test_the_required_and_refused_table_fields(tmp_path, table, message) -> None:
    (tmp_path / "g.csv").write_text(_HEADER + "*,*,*,*,1.0,0.1\n")
    (tmp_path / "g.calh5").write_bytes(b"")
    with pytest.raises(ConfigSchemaError, match=message):
        resolve_for(tmp_path, {"G": {"table": table}})


def test_an_all_unity_table_is_the_identity(tmp_path) -> None:
    path = tmp_path / "one.csv"
    path.write_text(_HEADER + "*,*,*,*,1.0,0.0\n")
    with pytest.raises(IdentityJonesTermError):
        resolve_for(tmp_path, _table_block(path, value_convention="casa_disk"))


@pytest.mark.parametrize(
    "rest",
    [
        {"amplitude_error": 0.1},
        {"scatter": {"seed": 1, "amplitude_sigma": 0.1}},
    ],
)
def test_an_all_unity_table_is_refused_whatever_else_g_holds(tmp_path, rest) -> None:
    """Like a zero-variance draw, a table of ones is refused on its own merits."""
    path = tmp_path / "one.csv"
    path.write_text(_HEADER + "*,*,*,*,1.0,0.0\n")
    block = _table_block(path, value_convention="casa_disk")
    block["G"].update(rest)
    with pytest.raises(IdentityJonesTermError, match="every value of the table"):
        resolve_for(tmp_path, block)


def test_a_table_of_ones_for_the_run_antennas_is_refused(tmp_path) -> None:
    """Only the values the run uses count: antenna 99 is not in the run."""
    path = tmp_path / "one.csv"
    path.write_text(_HEADER + "*,*,*,*,1.0,0.0\n99,*,*,*,7.0,0.0\n")
    block = _table_block(path, value_convention="casa_disk")
    block["G"]["amplitude_error"] = 0.1
    with pytest.raises(IdentityJonesTermError, match="every value of the table"):
        resolve_for(tmp_path, block)


def test_an_antenna_absent_from_the_run_is_ignored(tmp_path) -> None:
    path = tmp_path / "extra.csv"
    path.write_text(_HEADER + "*,*,*,*,1.5,0.0\n99,*,*,*,7.0,0.0\n")
    term = _term(
        resolve_for(tmp_path, _table_block(path, value_convention="casa_disk")), "G"
    )
    np.testing.assert_array_equal(
        term.gains_at_time(_run_times(tmp_path)[0]), np.full((2, 2), 1.5 + 0.0j)
    )


def test_the_fingerprint_follows_the_file_content_not_its_path(tmp_path) -> None:
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    for folder in ("x", "y"):
        (tmp_path / folder / "g.csv").write_text(_HEADER + "*,*,*,*,1.5,0.0\n")
    one = resolve_for(
        tmp_path, _table_block(tmp_path / "x" / "g.csv", value_convention="casa_disk")
    )
    two = resolve_for(
        tmp_path, _table_block(tmp_path / "y" / "g.csv", value_convention="casa_disk")
    )
    assert one.provenance.jones_sha256 == two.provenance.jones_sha256
    snapshot = one.provenance.term_snapshots["G"]
    assert "path" not in snapshot["table"]
    assert len(snapshot["table_file_sha256"]) == 64
    (tmp_path / "y" / "g.csv").write_text(_HEADER + "*,*,*,*,1.6,0.0\n")
    three = resolve_for(
        tmp_path, _table_block(tmp_path / "y" / "g.csv", value_convention="casa_disk")
    )
    assert three.provenance.jones_sha256 != one.provenance.jones_sha256


def test_a_relative_path_resolves_against_the_document(tmp_path) -> None:
    (tmp_path / "g.csv").write_text(_HEADER + "*,*,*,*,1.5,0.0\n")
    simulator = simulator_for(
        tmp_path,
        {
            "G": {
                "table": {
                    "format": "csv",
                    "unused_antennas": "ignore",
                    "path": "g.csv",
                    "value_convention": "casa_disk",
                }
            }
        },
    )
    assert simulator._resolved.jones.G.table.path == (tmp_path / "g.csv").resolve()


# ---------------------------------------------------------------------------
# pyuvdata UVCal
# ---------------------------------------------------------------------------


def _write_uvcal(
    tmp_path: Path,
    *,
    gain_convention: str,
    gains: np.ndarray,
    flagged: bool = False,
    time_range_jd: list[list[float]] | None = None,
) -> Path:
    from astropy.coordinates import EarthLocation
    from pyuvdata import Telescope
    from pyuvdata.uvcal.initializers import new_uvcal

    times_jd = _run_times(tmp_path) + 2400000.5
    telescope = Telescope.new(
        name="TEST",
        location=EarthLocation.from_geodetic(21.4, -30.7, 1051.69),
        antenna_positions=np.array(
            [[0.0, 0.0, 0.0], [14.0, 0.0, 0.0], [7.0, 12.0, 0.0]]
        ),
        antenna_names=["ANT0", "ANT1", "ANT2"],
        antenna_numbers=np.array([0, 1, 2]),
        mount_type="fixed",
        feed_array=np.array([["x", "y"]] * 3),
        feed_angle=np.array([[np.pi / 2, 0.0]] * 3),
    )
    calibration = new_uvcal(
        cal_style="redundant",
        gain_convention=gain_convention,
        jones_array=np.array([-5, -6]),
        telescope=telescope,
        **(
            {"time_array": times_jd, "integration_time": 1.0}
            if time_range_jd is None
            else {
                "time_range": np.asarray(time_range_jd),
                "integration_time": np.array(
                    [86400.0 * (high - low) for low, high in time_range_jd]
                ),
            }
        ),
        freq_array=np.asarray(_FREQUENCIES),
        channel_width=1.0e6,
        cal_type="gain",
        ant_array=np.array([0, 1, 2]),
        update_telescope_from_known=False,
    )
    calibration.gain_array = gains
    calibration.flag_array = np.full(gains.shape, flagged)
    path = tmp_path / "gains.calh5"
    calibration.write_calh5(str(path))
    return path


def _uvcal_gains() -> np.ndarray:
    shape = (3, len(_FREQUENCIES), 2, 2)  # (ants, freqs, times, jones)
    index = np.indices(shape)
    return (1.0 + 0.1 * index[0] + 0.01 * index[3]) * np.exp(
        1j * (0.3 * index[1] - 0.2 * index[2] + 0.05 * index[3])
    )


@pytest.mark.parametrize("gain_convention", ["multiply", "divide"])
def test_a_uvcal_file_gives_the_conjugated_multiply_gains(
    tmp_path, gain_convention: str
) -> None:
    gains = _uvcal_gains()
    path = _write_uvcal(tmp_path, gain_convention=gain_convention, gains=gains)
    term = _term(
        resolve_for(
            tmp_path,
            {
                "G": {
                    "table": {
                        "format": "uvcal",
                        "unused_antennas": "ignore",
                        "path": str(path),
                        "feed_jones": [-6, -5],
                        "time_interpolation": "exact",
                        "frequency_interpolation": "exact",
                    }
                }
            },
        ),
        "G",
    )
    times = _run_times(tmp_path)
    multiply = gains if gain_convention == "multiply" else 1.0 / gains
    for t_index, time in enumerate(times):
        for f_index, frequency in enumerate(_FREQUENCIES):
            got = term.gains_at_time(float(time), frequency)
            for antenna in (0, 1):
                # feed 0 is jones -6 (column 1), feed 1 is jones -5 (column 0).
                expected = np.conj(multiply[antenna, f_index, t_index, [1, 0]])
                np.testing.assert_array_equal(got[antenna], expected)


def test_a_flagged_uvcal_gain_is_refused(tmp_path) -> None:
    path = _write_uvcal(
        tmp_path, gain_convention="multiply", gains=_uvcal_gains(), flagged=True
    )
    with pytest.raises(InvalidJonesConfigError, match="flagged"):
        resolve_for(
            tmp_path,
            {
                "G": {
                    "table": {
                        "format": "uvcal",
                        "unused_antennas": "ignore",
                        "path": str(path),
                        "feed_jones": [-5, -6],
                        "time_interpolation": "exact",
                        "frequency_interpolation": "exact",
                    }
                }
            },
        )


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_a_table_gain_has_backend_parity(tmp_path, backend_name: str) -> None:
    path, _ = _full_grid_csv(tmp_path)
    jones = _table_block(
        path,
        value_convention="casa_disk",
        time_interpolation="exact",
        frequency_interpolation="exact",
    )

    def build(backend):
        return _cube(tmp_path, jones, backend=backend)

    assert_backend_parity(build, backend_name=backend_name)


def test_a_table_gain_changes_the_visibilities(tmp_path) -> None:
    path, _ = _full_grid_csv(tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    baseline = _cube(tmp_path / "a", None)
    perturbed = _cube(
        tmp_path / "b",
        _table_block(
            path,
            value_convention="casa_disk",
            time_interpolation="exact",
            frequency_interpolation="exact",
        ),
    )
    scale = float(np.max(np.abs(baseline)))
    assert float(np.max(np.abs(perturbed - baseline))) / scale > 1e-3


def _uvcal_block(path: Path, **fields: Any) -> dict[str, Any]:
    return {
        "G": {
            "table": {
                "format": "uvcal",
                "unused_antennas": "ignore",
                "path": str(path),
                "feed_jones": [-5, -6],
                **fields,
            }
        }
    }


def _one_solution_gains() -> np.ndarray:
    return _uvcal_gains()[:, :, :1, :]  # (ants, freqs, 1 time, jones)


def test_a_uvcal_time_range_solution_is_constant_over_the_run(tmp_path) -> None:
    """pyuvdata 3.2.1 sets time_range or time_array, never both; read it back."""
    from pyuvdata import UVCal

    times = _run_times(tmp_path)
    start_jd = float(times[0]) + 2400000.5
    gains = _one_solution_gains()
    path = _write_uvcal(
        tmp_path,
        gain_convention="multiply",
        gains=gains,
        time_range_jd=[[start_jd - 1.0, start_jd + 1.0]],
    )
    written = UVCal()
    written.read(str(path))
    assert written.time_array is None
    assert written.time_range is not None
    term = _term(
        resolve_for(tmp_path, _uvcal_block(path, frequency_interpolation="exact")),
        "G",
    )
    for time in times:
        for f_index, frequency in enumerate(_FREQUENCIES):
            got = term.gains_at_time(float(time), frequency)
            for antenna in (0, 1):
                expected = np.conj(gains[antenna, f_index, 0, [0, 1]])
                np.testing.assert_array_equal(got[antenna], expected)


def test_a_uvcal_time_range_solution_takes_no_time_interpolation(tmp_path) -> None:
    start_jd = float(_run_times(tmp_path)[0]) + 2400000.5
    path = _write_uvcal(
        tmp_path,
        gain_convention="multiply",
        gains=_one_solution_gains(),
        time_range_jd=[[start_jd - 1.0, start_jd + 1.0]],
    )
    with pytest.raises(InvalidJonesConfigError, match="remove time_interpolation"):
        resolve_for(
            tmp_path,
            _uvcal_block(
                path, time_interpolation="exact", frequency_interpolation="exact"
            ),
        )


def test_a_uvcal_time_range_that_misses_a_run_time_is_refused(tmp_path) -> None:
    start_jd = float(_run_times(tmp_path)[0]) + 2400000.5
    path = _write_uvcal(
        tmp_path,
        gain_convention="multiply",
        gains=_one_solution_gains(),
        time_range_jd=[[start_jd + 1.0, start_jd + 2.0]],
    )
    with pytest.raises(InvalidJonesConfigError, match="never extrapolated"):
        resolve_for(tmp_path, _uvcal_block(path, frequency_interpolation="exact"))


def test_several_uvcal_time_range_solutions_are_refused(tmp_path) -> None:
    start_jd = float(_run_times(tmp_path)[0]) + 2400000.5
    path = _write_uvcal(
        tmp_path,
        gain_convention="multiply",
        gains=_uvcal_gains(),
        time_range_jd=[
            [start_jd - 1.0, start_jd],
            [start_jd, start_jd + 1.0],
        ],
    )
    with pytest.raises(InvalidJonesConfigError, match="time_range solution"):
        resolve_for(tmp_path, _uvcal_block(path, frequency_interpolation="exact"))


def test_a_uvcal_time_range_ending_on_the_last_run_time_covers_it(tmp_path) -> None:
    """Row 59: the JD round trip moves the end by up to 2.3e-10 day.

    Before row 59 the ends were compared with no tolerance, so a file whose
    ``time_range`` ends exactly at the last run time was refused as an
    extrapolation.  It now uses the table's one time tolerance, ``1e-9`` day.
    """
    times = _run_times(tmp_path)
    start_jd = float(times[0]) + 2400000.5
    end_jd = float(times[-1]) + 2400000.5
    assert end_jd - 2400000.5 != float(times[-1])
    gains = _one_solution_gains()
    path = _write_uvcal(
        tmp_path,
        gain_convention="multiply",
        gains=gains,
        time_range_jd=[[start_jd - 1.0, end_jd]],
    )
    term = _term(
        resolve_for(tmp_path, _uvcal_block(path, frequency_interpolation="exact")),
        "G",
    )
    got = term.gains_at_time(float(times[-1]), _FREQUENCIES[0])
    np.testing.assert_array_equal(got[0], np.conj(gains[0, 0, 0, [0, 1]]))


# ---------------------------------------------------------------------------
# Row 59 (owner question Q13): an antenna the run does not use is a required choice
# ---------------------------------------------------------------------------


def _unused_antenna_csv(tmp_path: Path) -> Path:
    path = tmp_path / "unused.csv"
    path.write_text(
        "antenna_number,feed,time_mjd,frequency_hz,gain_real,gain_imag\n"
        "*,*,*,*,1.1,0.0\n"
        "9,0,*,*,0.8,0.0\n"
    )
    return path


def test_a_gain_table_without_unused_antennas_is_refused(tmp_path) -> None:
    path = _unused_antenna_csv(tmp_path)
    with pytest.raises(ConfigSchemaError, match="unused_antennas"):
        resolve_for(
            tmp_path,
            {
                "G": {
                    "table": {
                        "format": "csv",
                        "path": str(path),
                        "value_convention": "casa_disk",
                    }
                }
            },
        )


def test_refuse_stops_a_csv_table_that_lists_an_antenna_outside_the_run(
    tmp_path,
) -> None:
    path = _unused_antenna_csv(tmp_path)
    block = {
        "format": "csv",
        "path": str(path),
        "value_convention": "casa_disk",
        "unused_antennas": "refuse",
    }
    with pytest.raises(InvalidJonesConfigError, match=r"antenna\(s\) \[9\]"):
        resolve_for(tmp_path, {"G": {"table": block}})
    ignored = _term(
        resolve_for(tmp_path, {"G": {"table": {**block, "unused_antennas": "ignore"}}}),
        "G",
    )
    np.testing.assert_array_equal(
        ignored.gains_at_time(60676.0), np.full((2, 2), 1.1 + 0.0j)
    )


def test_refuse_stops_a_uvcal_table_with_an_antenna_outside_the_run(tmp_path) -> None:
    """The fixture file holds antennas 0, 1 and 2; the run uses 0 and 1."""
    start_jd = float(_run_times(tmp_path)[0]) + 2400000.5
    path = _write_uvcal(
        tmp_path,
        gain_convention="multiply",
        gains=_one_solution_gains(),
        time_range_jd=[[start_jd - 1.0, start_jd + 1.0]],
    )
    block = _uvcal_block(path, frequency_interpolation="exact")
    block["G"]["table"]["unused_antennas"] = "refuse"
    with pytest.raises(InvalidJonesConfigError, match=r"antenna\(s\) \[2\]"):
        resolve_for(tmp_path, block)


def test_unused_antennas_enters_the_fingerprint(tmp_path) -> None:
    path = _unused_antenna_csv(tmp_path)
    path.write_text(
        "antenna_number,feed,time_mjd,frequency_hz,gain_real,gain_imag\n"
        "*,*,*,*,1.1,0.0\n"
    )
    digests = set()
    for choice in ("ignore", "refuse"):
        resolved = resolve_for(
            tmp_path,
            {
                "G": {
                    "table": {
                        "format": "csv",
                        "path": str(path),
                        "value_convention": "casa_disk",
                        "unused_antennas": choice,
                    }
                }
            },
        )
        assert resolved.provenance.term_snapshots["G"]["table"]["unused_antennas"] == (
            choice
        )
        digests.add(resolved.provenance.jones_sha256)
    assert len(digests) == 2
