"""The Measurement Set and UVFITS export convention, ``sum`` or ``avg``.

RadioSim's coherency carries the factor 1/2, so its visibilities satisfy
``XX + YY = I`` (pyuvdata's ``sum`` convention).  CASA, AIPS and WSClean form
``I = (XX + YY) / 2`` (``avg``).  An MS or UVFITS export must state which of
the two its file stores; ``avg`` multiplies every correlation by exactly 2, and
the file declares the choice through pyuvdata's ``pol_convention`` (UVFITS
``POLCONV``, Measurement Set main-table keyword ``pyuvdata_polconv``).

The oracles do not come from RadioSim's writer:

* the expected products are written out from the source's Stokes parameters
  (pyradiosky's coherency, ``X`` = east, ``Y`` = north, with the local rotation
  of ICRS north measured by Astropy), for a source on the phase centre at the
  first time sample, where the peak-normalised beam is 1;
* the raw file values are read by pyuvdata, the header by Astropy and the
  Measurement Set keyword by casacore.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import ICRS, AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from click.testing import CliRunner

from radiosim import ResultFormat
from radiosim.api.simulator import Simulator
from radiosim.cli.main import cli
from radiosim.io.measurement_set import read_measurement_set
from radiosim.io.result_errors import FormatRepresentationError, UnsafeResultInputError
from radiosim.io.standard_visibility import (
    PROJECTION_HISTORY_PREFIX,
    apply_export_pol_convention,
    project_simulation_result,
    projection_record_from_history,
    scale_by_power_of_two,
)
from radiosim.io.uvfits import read_uvfits
from tests.fixtures.configs import valid_config_mapping, write_config_yaml
from tests.support.celestial_pole import celestial_pole_enu

pyuvdata = pytest.importorskip("pyuvdata")
casacore_tables = pytest.importorskip("casacore.tables")

LONGITUDE_DEG = 21.4283
LATITUDE_DEG = -30.72152
HEIGHT_M = 1051.69
START_ISO = "2025-01-01T00:00:00"
STOKES_IQUV = (2.0, 0.6, 0.4, -0.2)
LOCATION = EarthLocation.from_geodetic(
    LONGITUDE_DEG * u.deg, LATITUDE_DEG * u.deg, HEIGHT_M * u.m
)
START = Time(START_ISO, scale="utc")
#: The factor each convention puts on every stored correlation.
FACTOR = {"sum": 1.0, "avg": 2.0}
#: Each file as written below: the format and the UVFITS choices it states.
FILES = {
    "ms": (ResultFormat.MS, {}),
    "uvfits": (
        ResultFormat.UVFITS,
        {"uvfits_antenna_numbers": "keep", "uvfits_precision": "float64"},
    ),
}


@pytest.fixture(autouse=True, scope="module")
def _offline_iers():
    previous = iers.conf.auto_download
    iers.conf.auto_download = False
    yield
    iers.conf.auto_download = previous


def _sexagesimal(degrees: float, *, hours: bool) -> str:
    sign = "-" if degrees < 0 and not hours else ("" if hours else "+")
    value = (degrees % 360.0) / 15.0 if hours else abs(degrees)
    whole = int(value)
    minutes = int((value - whole) * 60.0)
    seconds = ((value - whole) * 60.0 - minutes) * 60.0
    separator = ":" if hours else "."
    return f"{sign}{whole:02d}{separator}{minutes:02d}{separator}{seconds:012.9f}"


def _first_zenith() -> SkyCoord:
    return SkyCoord(
        alt=90.0 * u.deg,
        az=0.0 * u.deg,
        frame=AltAz(obstime=START, location=LOCATION),
    ).transform_to(ICRS())


def _enu(coordinate: SkyCoord) -> np.ndarray:
    altaz = coordinate.transform_to(AltAz(obstime=START, location=LOCATION))
    altitude, azimuth = float(altaz.alt.rad), float(altaz.az.rad)
    return np.array(
        [
            math.cos(altitude) * math.sin(azimuth),
            math.cos(altitude) * math.cos(azimuth),
            math.sin(altitude),
        ]
    )


def _expected_sum_products(source: SkyCoord) -> dict[int, complex]:
    """The ``sum``-convention products, by pyuvdata polarization code.

    pyradiosky's coherency in the source's (north, east) frame is
    ``(1/2) [[I+Q, U-iV], [U+iV, I-Q]]``; with ``X`` = east and ``Y`` = north
    that is ``XX = (I-Q')/2``, ``XY = (U'+iV)/2``, ``YX = (U'-iV)/2``,
    ``YY = (I+Q')/2``, where ``Q' + iU' = (Q + iU) exp(2i PA)`` and ``PA`` is
    the local position angle of ICRS north, measured here from Astropy.
    """
    step = 1e-7
    north = SkyCoord(ra=source.ra, dec=source.dec + step * u.rad, frame="icrs")
    here, there = _enu(source), _enu(north)
    delta = there - here
    delta -= here * float(np.dot(delta, here))
    # North and East of the run's basis point to and across from the pole of date.
    pole = celestial_pole_enu(START, LOCATION)
    local_north = pole - here * float(np.dot(pole, here))
    local_east = np.cross(local_north, here)
    angle = math.atan2(
        float(np.dot(delta, local_east)), float(np.dot(delta, local_north))
    )
    stokes_i, stokes_q, stokes_u, stokes_v = STOKES_IQUV
    rotated = (stokes_q + 1j * stokes_u) * np.exp(2j * angle)
    q_local, u_local = float(rotated.real), float(rotated.imag)
    return {
        -5: (stokes_i - q_local) / 2.0,
        -7: (u_local + 1j * stokes_v) / 2.0,
        -8: (u_local - 1j * stokes_v) / 2.0,
        -6: (stokes_i + q_local) / 2.0,
    }


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """One polarised source on the first-time zenith; three antennas."""
    work = tmp_path_factory.mktemp("pol-convention")
    source = _first_zenith()
    layout = work / "layout.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        "A0 0 0 0.0 0.0 0.0 1.0\n"
        "A1 1 0 40.0 0.0 3.0 1.0\n"
        "A2 2 0 0.0 30.0 7.0 1.0\n",
        encoding="utf-8",
    )
    sky = work / "sky.skymodel"
    sky.write_text(
        "# (Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency='120e6', "
        "SpectralIndex='[]') = format\n"
        f"src, POINT, {_sexagesimal(float(source.ra.deg), hours=True)}, "
        f"{_sexagesimal(float(source.dec.deg), hours=False)}, "
        + ", ".join(str(value) for value in STOKES_IQUV)
        + ", 120e6, [0.0]\n",
        encoding="utf-8",
    )
    simulator = Simulator.from_mapping(
        {
            # A sky with Stokes Q and U must name the receptor frame.
            "receptors": {"frame": "celestial"},
            "instrument": {
                "source": {
                    "kind": "layout_file",
                    "path": str(layout),
                    "format": "radiosim",
                    "telescope_name": "ConventionArray",
                },
                "location": {
                    "longitude_deg": LONGITUDE_DEG,
                    "latitude_deg": LATITUDE_DEG,
                    "height_m": HEIGHT_M,
                },
            },
            "baseline_selection": {"correlations": "all"},
            "obs_time": {
                "start_time": START_ISO,
                "duration_seconds": 400.0,
                "time_step_seconds": 200.0,
                "exposure_rule": "full_cadence",
            },
            "obs_frequency": {
                "mode": "explicit",
                "channel_frequencies_hz": [120.0e6, 120.1e6],
                "channel_widths_hz": [0.1e6, 0.1e6],
            },
            "sky_model": {"sources": [{"kind": "bbs", "filename": str(sky)}]},
            "execution": {"backend": "numpy", "simulator": "rime", "offline": True},
        },
        base_dir=work,
    )
    simulator.run(progress=False)
    return SimpleNamespace(
        simulator=simulator,
        work=work,
        expected=_expected_sum_products(source),
        written={},
    )


def _written(run: SimpleNamespace, name: str, convention: str) -> Path:
    """Write (once) and return the ``name`` file under ``convention``."""
    key = (name, convention)
    if key not in run.written:
        result_format, choices = FILES[name]
        run.written[key] = run.simulator.save(
            run.work / f"{convention}.{name}",
            format=result_format,
            export_pol_convention=convention,
            export_feed_label_order="x_east",
            **choices,
        )
    return run.written[key]


def _pyuvdata(path: Path) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pyuvdata.UVData.from_file(str(path))


def _radiosim_reader(path: Path) -> Any:
    return read_measurement_set(path) if path.suffix == ".ms" else read_uvfits(path)


# ---------------------------------------------------------------------------
# 1. What each choice stores and declares
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("convention", ["sum", "avg"])
@pytest.mark.parametrize("name", ["ms", "uvfits"])
def test_the_file_stores_the_stokes_products_of_its_declared_convention(
    run: SimpleNamespace, name: str, convention: str
) -> None:
    uvdata = _pyuvdata(_written(run, name, convention))
    assert uvdata.pol_convention == convention
    first = np.asarray(uvdata.time_array) == np.min(uvdata.time_array)
    codes = [int(code) for code in uvdata.polarization_array]
    data = np.asarray(uvdata.data_array)[first]
    for slot, code in enumerate(codes):
        expected = FACTOR[convention] * run.expected[code]
        # The MS stores complex64, each part rounded to half a step (1.2e-7 at 2.6).
        half_step = 0.5 * float(np.spacing(np.float32(abs(expected))))
        np.testing.assert_allclose(
            data[:, :, slot], expected, rtol=0.0, atol=half_step + 1e-8
        )
    # Stokes I as each convention defines it gives the source's I = 2 Jy.
    parallel = data[:, :, codes.index(-5)] + data[:, :, codes.index(-6)]
    stokes_i = parallel if convention == "sum" else parallel / 2.0
    np.testing.assert_allclose(np.real(stokes_i), STOKES_IQUV[0], rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("name", ["ms", "uvfits"])
def test_avg_stores_exactly_twice_the_sum_file_in_every_cell(
    run: SimpleNamespace, name: str
) -> None:
    summed = np.asarray(_pyuvdata(_written(run, name, "sum")).data_array)
    averaged = np.asarray(_pyuvdata(_written(run, name, "avg")).data_array)
    assert np.count_nonzero(summed) == summed.size
    assert averaged.dtype == summed.dtype
    np.testing.assert_array_equal(np.real(averaged), 2.0 * np.real(summed))
    np.testing.assert_array_equal(np.imag(averaged), 2.0 * np.imag(summed))


@pytest.mark.parametrize("convention", ["sum", "avg"])
def test_the_flag_is_in_the_uvfits_header_and_the_ms_main_table(
    run: SimpleNamespace, convention: str
) -> None:
    with fits.open(_written(run, "uvfits", convention)) as handle:
        assert handle[0].header["POLCONV"] == convention
    table = casacore_tables.table(str(_written(run, "ms", convention)), ack=False)
    try:
        assert table.getkeyword("pyuvdata_polconv") == convention
    finally:
        table.close()


@pytest.mark.parametrize("name", ["ms", "uvfits"])
def test_the_history_and_projection_record_name_the_convention(
    run: SimpleNamespace, name: str
) -> None:
    for convention, line in (
        ("sum", "export_pol_convention=sum;stokes_i=XX+YY;stored=as_computed"),
        ("avg", "export_pol_convention=avg;stokes_i=(XX+YY)/2;stored=2*as_computed"),
    ):
        history = str(_pyuvdata(_written(run, name, convention)).history)
        assert line in [entry.strip() for entry in history.splitlines()]
        record, _ = projection_record_from_history(history)
        assert record["export_pol_convention"] == convention


# ---------------------------------------------------------------------------
# 2. Round trip: RadioSim's readers undo the recorded convention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ms", "uvfits"])
def test_both_choices_read_back_to_the_same_sum_visibilities(
    run: SimpleNamespace, name: str
) -> None:
    summed = _radiosim_reader(_written(run, name, "sum"))
    averaged = _radiosim_reader(_written(run, name, "avg"))
    assert summed.export_pol_convention == "sum"
    assert averaged.export_pol_convention == "avg"
    assert averaged.visibilities.dtype == summed.visibilities.dtype
    np.testing.assert_array_equal(averaged.visibilities, summed.visibilities)
    # The view is the sum convention: the source's products, unscaled.
    first = summed.visibilities[0]
    for slot, code in enumerate((-5, -7, -8, -6)):
        np.testing.assert_allclose(
            first[..., slot], run.expected[code], rtol=0.0, atol=5e-8
        )


def test_the_public_projection_stays_sum_and_declares_it(run: SimpleNamespace) -> None:
    result = run.simulator.result
    projections = {
        convention: project_simulation_result(
            result,
            format="ms",
            export_pol_convention=convention,
            export_feed_label_order="x_east",
        )
        for convention in ("sum", "avg")
    }
    for convention, projected in projections.items():
        assert projected.uvdata.pol_convention == "sum"
        assert projected.data.export_pol_convention == convention
    np.testing.assert_array_equal(
        projections["avg"].uvdata.data_array, projections["sum"].uvdata.data_array
    )
    first = np.asarray(projections["sum"].uvdata.data_array)[:6]
    codes = [int(code) for code in projections["sum"].uvdata.polarization_array]
    for slot, code in enumerate(codes):
        np.testing.assert_allclose(
            first[:, :, slot], run.expected[code], rtol=0.0, atol=5e-8
        )


# ---------------------------------------------------------------------------
# 3. A file without the flag, or with a flag its record contradicts
# ---------------------------------------------------------------------------


def _uvfits_copy_with_polconv(
    run: SimpleNamespace, tmp_path: Path, value: str | None
) -> Path:
    target = tmp_path / "edited.uvfits"
    with fits.open(_written(run, "uvfits", "avg")) as handle:
        if value is None:
            del handle[0].header["POLCONV"]
        else:
            handle[0].header["POLCONV"] = value
        handle.writeto(target)
    return target


def test_the_uvfits_reader_refuses_a_file_that_declares_no_convention(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    with pytest.raises(FormatRepresentationError, match="declares no pol_convention"):
        _ = read_uvfits(_uvfits_copy_with_polconv(run, tmp_path, None))


def test_the_uvfits_reader_refuses_a_flag_its_record_contradicts(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    with pytest.raises(UnsafeResultInputError, match="export_pol_convention='avg'"):
        _ = read_uvfits(_uvfits_copy_with_polconv(run, tmp_path, "sum"))


def _ms_copy_with_keyword(
    run: SimpleNamespace, tmp_path: Path, value: str | None
) -> Path:
    import shutil

    target = tmp_path / "edited.ms"
    shutil.copytree(_written(run, "ms", "avg"), target)
    table = casacore_tables.table(str(target), readonly=False, ack=False)
    try:
        if value is None:
            table.removekeyword("pyuvdata_polconv")
        else:
            table.putkeyword("pyuvdata_polconv", value)
    finally:
        table.close()
    return target


def test_the_ms_reader_refuses_a_main_table_without_the_keyword(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    with pytest.raises(FormatRepresentationError, match="declares no pol_convention"):
        _ = read_measurement_set(_ms_copy_with_keyword(run, tmp_path, None))


@pytest.mark.parametrize("value", ["foo", "", "AVG"])
def test_an_unknown_flag_is_refused_by_name_in_either_format(
    run: SimpleNamespace, tmp_path: Path, value: str
) -> None:
    # pyuvdata refuses most such values itself, but only with a general error;
    # RadioSim's header check names the keyword and the accepted values.
    with pytest.raises(
        FormatRepresentationError, match="POLCONV must be 'sum' or 'avg'"
    ):
        _ = read_uvfits(_uvfits_copy_with_polconv(run, tmp_path, value))
    with pytest.raises(
        FormatRepresentationError, match="pyuvdata_polconv must be 'sum' or 'avg'"
    ):
        _ = read_measurement_set(_ms_copy_with_keyword(run, tmp_path, value))


def test_a_record_written_before_the_convention_was_required_is_refused(
    run: SimpleNamespace,
) -> None:
    history = str(_pyuvdata(_written(run, "uvfits", "sum")).history)
    record, _ = projection_record_from_history(history)
    del record["export_pol_convention"]
    older = PROJECTION_HISTORY_PREFIX + json.dumps(record, separators=(",", ":"))
    with pytest.raises(FormatRepresentationError, match="no export_pol_convention"):
        _ = projection_record_from_history(older)


# ---------------------------------------------------------------------------
# 4. The choice is required for MS and UVFITS, and only there
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ms", "uvfits"])
def test_saving_without_the_choice_is_refused_by_name(
    run: SimpleNamespace, tmp_path: Path, name: str
) -> None:
    result_format, choices = FILES[name]
    with pytest.raises(
        FormatRepresentationError, match="export_pol_convention is required"
    ):
        run.simulator.check_result_format(result_format, **choices)
    with pytest.raises(
        FormatRepresentationError, match="export_pol_convention is required"
    ):
        run.simulator.save(
            tmp_path / f"missing.{name}", format=result_format, **choices
        )
    assert not (tmp_path / f"missing.{name}").exists()
    with pytest.raises(FormatRepresentationError, match="'sum' or 'avg', not 'half'"):
        run.simulator.save(
            tmp_path / f"odd.{name}",
            format=result_format,
            export_pol_convention="half",  # type: ignore[arg-type]
            **choices,
        )


@pytest.mark.parametrize(
    "result_format", [ResultFormat.HDF5, ResultFormat.SUMMARY_JSON]
)
def test_the_choice_is_refused_for_formats_that_hold_the_result_as_computed(
    run: SimpleNamespace, tmp_path: Path, result_format: ResultFormat
) -> None:
    with pytest.raises(FormatRepresentationError, match="ms and uvfits result formats"):
        run.simulator.check_result_format(
            result_format, export_pol_convention="sum", export_feed_label_order="x_east"
        )
    with pytest.raises(ValueError, match="ms and uvfits result formats"):
        run.simulator.save(
            tmp_path / "result",
            format=result_format,
            export_pol_convention="avg",
            export_feed_label_order="x_east",
        )


def test_the_workflow_requires_the_choice_for_ms_and_refuses_it_elsewhere(
    tmp_path: Path,
) -> None:
    from pydantic import ValidationError

    from radiosim.io.config import CliWorkflowConfig

    mapping = valid_config_mapping(
        tmp_path,
        workflow={
            "save_results": True,
            "result_format": "ms",
            "output_dir": str(tmp_path / "out"),
        },
    )
    config = write_config_yaml(tmp_path, mapping, name="missing.yaml")
    runner = CliRunner()
    validated = runner.invoke(cli, ["validate", str(config)])
    configured = runner.invoke(cli, ["--config", str(config)])
    for outcome in (validated, configured):
        assert outcome.exit_code == 1
        assert "export_pol_convention is required" in " ".join(outcome.output.split())
    assert not (tmp_path / "out").exists()

    with pytest.raises(ValidationError, match="ms or uvfits only, not hdf5"):
        CliWorkflowConfig(
            result_format=ResultFormat.HDF5,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
        )
    assert "export_pol_convention" not in CliWorkflowConfig().model_dump()


def test_simulate_refuses_the_missing_choice_before_the_run(tmp_path: Path) -> None:
    layout = tmp_path / "layout.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\nA1 1 0 0 0 0 14\nA2 2 0 30 0 0 14\n",
        encoding="utf-8",
    )
    target = tmp_path / "result.ms"
    options = [
        "simulate",
        "--antenna-layout",
        str(layout),
        "--telescope-name",
        "Convention Array",
        "--frequencies",
        "100",
        "--channel-widths-mhz",
        "1",
        "--latitude",
        "-30.7",
        "--longitude",
        "21.4",
        "--height",
        "1051.69",
        "--start-time",
        START_ISO,
        "--exposure-rule",
        "full_cadence",
        "--format",
        "ms",
        "--output",
        str(target),
    ]
    refused = CliRunner().invoke(cli, options)
    flat = " ".join(refused.output.split())
    assert refused.exit_code == 1
    assert "Output refused before the simulation" in flat
    assert "--export-pol-convention" in flat
    assert not target.exists()

    stated = CliRunner().invoke(
        cli,
        [
            *options,
            "--export-pol-convention",
            "avg",
            "--export-feed-label-order",
            "x_east",
        ],
    )
    assert stated.exit_code == 0, stated.output
    assert read_measurement_set(target).export_pol_convention == "avg"


# ---------------------------------------------------------------------------
# 5. The choice stays out of the scientific fingerprint
# ---------------------------------------------------------------------------


def test_the_choice_leaves_the_scientific_fingerprint_unchanged(tmp_path: Path) -> None:
    from radiosim.io.hdf5 import load_result_hdf5

    recorded: dict[str, str] = {}
    for label, workflow in (
        ("hdf5", {"result_format": "hdf5"}),
        (
            "sum",
            {
                "result_format": "ms",
                "export_pol_convention": "sum",
                "export_feed_label_order": "x_east",
            },
        ),
        (
            "avg",
            {
                "result_format": "ms",
                "export_pol_convention": "avg",
                "export_feed_label_order": "x_east",
            },
        ),
    ):
        work = tmp_path / label
        work.mkdir()
        mapping = valid_config_mapping(
            work,
            workflow={
                **workflow,
                "save_results": True,
                "output_dir": str(work / "out"),
            },
        )
        configured = CliRunner().invoke(
            cli, ["--config", str(write_config_yaml(work, mapping))]
        )
        assert configured.exit_code == 0, configured.output
        if label == "hdf5":
            (written,) = sorted((work / "out").rglob("*.h5"))
            recorded[label] = load_result_hdf5(written).scientific_sha256
        else:
            (written,) = sorted((work / "out").rglob("*.ms"))
            loaded = read_measurement_set(written)
            assert loaded.export_pol_convention == label
            assert loaded.source_scientific_sha256 is not None
            recorded[label] = loaded.source_scientific_sha256
    assert recorded["sum"] == recorded["avg"] == recorded["hdf5"]


# ---------------------------------------------------------------------------
# 6. The scaling itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_power_of_two_scaling_is_exact_and_keeps_signed_zeros(dtype: Any) -> None:
    parts = np.array([0.0, -0.0, 1.5, -3.25e-30, 7.0e30, -1.0e-40], dtype=np.float64)
    data = (parts[:, None] + 1j * parts[None, :]).astype(dtype)
    doubled = scale_by_power_of_two(data, 2.0)
    assert doubled.dtype == data.dtype
    # ldexp multiplies by 2**1 exactly, part by part, sign of zero included.
    np.testing.assert_array_equal(np.real(doubled), np.ldexp(np.real(data), 1))
    np.testing.assert_array_equal(np.imag(doubled), np.ldexp(np.imag(data), 1))
    assert np.array_equal(np.signbit(np.real(doubled)), np.signbit(np.real(data)))
    assert np.array_equal(np.signbit(np.imag(doubled)), np.signbit(np.imag(data)))
    restored = scale_by_power_of_two(doubled, 0.5)
    assert restored.tobytes() == data.tobytes()
    with pytest.raises(ValueError, match="power of two"):
        _ = scale_by_power_of_two(data, 3.0)


def test_avg_refuses_a_cube_it_would_overflow() -> None:
    largest = np.finfo(np.float32).max
    uvdata = SimpleNamespace(
        data_array=np.array([[[largest + 0j]]], dtype=np.complex64),
        pol_convention="sum",
    )
    with pytest.raises(FormatRepresentationError, match="overflows"):
        apply_export_pol_convention(uvdata, "avg", weights_meaning="sample_count")
    assert uvdata.pol_convention == "sum"


@pytest.mark.parametrize(
    ("meaning", "factor"), [("sample_count", 1.0), ("inverse_variance", 0.25)]
)
def test_avg_quarters_inverse_variance_weights_only(
    meaning: str, factor: float
) -> None:
    weights = np.array([[[1.0, 3.0, 0.5, 1.0e6]]], dtype=np.float32)
    uvdata = SimpleNamespace(
        data_array=np.ones((1, 1, 4), dtype=np.complex64),
        nsample_array=weights.copy(),
        pol_convention="sum",
    )
    apply_export_pol_convention(uvdata, "avg", weights_meaning=meaning)
    assert uvdata.pol_convention == "avg"
    assert uvdata.nsample_array.dtype == np.float32
    np.testing.assert_array_equal(uvdata.nsample_array, weights * np.float32(factor))


# ---------------------------------------------------------------------------
# 7. Native HDF5 declares the sum convention
# ---------------------------------------------------------------------------


def _hdf5(run: SimpleNamespace, tmp_path: Path) -> Path:
    from radiosim.io.hdf5 import write_result_hdf5

    return write_result_hdf5(run.simulator.result, tmp_path / "native.h5")


def test_native_hdf5_declares_the_sum_convention(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    import h5py

    from radiosim.io.hdf5 import load_result_hdf5

    path = _hdf5(run, tmp_path)
    with h5py.File(path, "r") as handle:
        assert bytes(handle.attrs["pol_convention"]).decode() == "sum"
        assert bytes(handle.attrs["schema_version"]).decode() == "8.0.0"
        stored = np.asarray(handle["data/visibilities"])
    # The stored cube is the result as computed, unscaled.
    loaded = load_result_hdf5(path)
    assert loaded.scientific_sha256 == run.simulator.result.scientific_sha256
    np.testing.assert_array_equal(stored, run.simulator.result.visibilities)


def test_the_in_memory_result_declares_the_sum_convention(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    """The live and the loaded result declare what HDF5 and ``UVData`` declare."""
    import h5py

    from radiosim.io.hdf5 import load_result_hdf5

    result = run.simulator.result
    assert result.pol_convention == "sum"
    path = _hdf5(run, tmp_path)
    with h5py.File(path, "r") as handle:
        stored = bytes(handle.attrs["pol_convention"]).decode()
    loaded = load_result_hdf5(path)
    assert loaded.pol_convention == stored == result.pol_convention
    projected = project_simulation_result(
        result,
        format="ms",
        export_pol_convention="avg",
        export_feed_label_order="x_east",
    )
    assert projected.uvdata.pol_convention == result.pol_convention
    # A declaration, not a field: it is in neither fingerprint.
    assert loaded.scientific_sha256 == result.scientific_sha256
    assert "pol_convention" not in type(result).__dataclass_fields__


def test_the_hdf5_reader_refuses_a_file_without_the_declaration(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    import h5py

    from radiosim.io.hdf5 import load_result_hdf5

    path = _hdf5(run, tmp_path)
    with h5py.File(path, "r+") as handle:
        assert bytes(handle.attrs["pol_convention"]).decode() == "sum"
        del handle.attrs["pol_convention"]
    with pytest.raises(
        UnsafeResultInputError, match="pol_convention root attribute is missing"
    ):
        _ = load_result_hdf5(path)


def test_the_hdf5_reader_refuses_a_convention_other_than_sum(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    import h5py

    from radiosim.io.hdf5 import load_result_hdf5

    path = _hdf5(run, tmp_path)
    with h5py.File(path, "r+") as handle:
        assert bytes(handle.attrs["pol_convention"]).decode() == "sum"
        del handle.attrs["pol_convention"]
        handle.attrs.create(
            "pol_convention",
            np.bytes_(b"avg"),
            shape=(),
            dtype=h5py.string_dtype(encoding="utf-8", length=3),
        )
    with pytest.raises(UnsafeResultInputError, match="must be 'sum'"):
        _ = load_result_hdf5(path)


def test_a_4_0_0_file_without_the_declaration_is_refused_as_superseded(
    run: SimpleNamespace, tmp_path: Path
) -> None:
    import h5py

    from radiosim.io.hdf5 import load_result_hdf5
    from radiosim.io.result_errors import UnsupportedSchemaVersionError

    path = _hdf5(run, tmp_path)
    with h5py.File(path, "r+") as handle:
        if "pol_convention" in handle.attrs:
            del handle.attrs["pol_convention"]
        del handle.attrs["schema_version"]
        handle.attrs.create(
            "schema_version",
            np.bytes_(b"4.0.0"),
            shape=(),
            dtype=h5py.string_dtype(encoding="utf-8", length=5),
        )
    with pytest.raises(UnsupportedSchemaVersionError) as caught:
        _ = load_result_hdf5(path)
    message = str(caught.value)
    assert "pol_convention" in message
    assert "re-run the simulation" in message
