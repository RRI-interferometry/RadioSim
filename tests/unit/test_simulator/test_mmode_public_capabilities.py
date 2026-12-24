"""Public m-mode requests reject inputs its numerical path cannot consume.

The expensive pipeline is replaced by a sentinel, not by a simulated result.
Every rejection must therefore happen before numerical work and leave the
public result unpublished. Configuration, setup, sky materialization, and beam
resolution remain production paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyModel
from radiosim.core.sky.containers import (
    PointPolarization,
    PointSourceData,
    PointSpectrum,
)
from radiosim.core.sky.containers.point import (
    PointPiecewiseSpectrum,
    PointPolarizationTable,
)
from radiosim.io.config_resolution import UnsupportedConfigError
from tests.fixtures.configs import valid_config_mapping


class PipelineReached(Exception):
    """Witness that a supported public request reached numerical work."""


@pytest.fixture
def pipeline_sentinel(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    from radiosim.core.mmode import solver

    calls: list[Any] = []

    def sentinel(request: Any) -> None:
        calls.append(request)
        raise PipelineReached

    monkeypatch.setattr(solver, "_mmode_pipeline", sentinel)
    return calls


def _mapping(tmp_path: Path) -> dict[str, Any]:
    mapping = valid_config_mapping(
        tmp_path,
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
    )
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": "2025-01-01T00:00:00",
        "sidereal_samples": 97,
        "integration_fraction": 1.0,
    }
    # Polarized m-mode runs, like rime ones, must name the receptor frame.
    mapping["receptors"] = {**(mapping.get("receptors") or {}), "frame": "celestial"}
    return mapping


def _sky(spectrum_kind: str) -> SkyModel:
    kwargs: dict[str, Any] = {}
    q = np.array([0.0])
    u = np.array([0.0])
    v = np.array([0.0])
    if spectrum_kind.startswith("sampled"):
        sampled: dict[str, Any] = {
            "flux": np.array([[1.0], [2.0], [3.0]]),
            "frequencies": np.array([100e6, 101e6, 102e6]),
        }
        if spectrum_kind in {"sampled_q", "sampled_u"}:
            sampled["stokes_q"] = np.full(
                (3, 1), 0.1 if spectrum_kind == "sampled_q" else 0.0
            )
            sampled["stokes_u"] = np.full(
                (3, 1), 0.2 if spectrum_kind == "sampled_u" else 0.0
            )
        if spectrum_kind == "sampled_v":
            sampled["stokes_v"] = np.full((3, 1), 0.3)
        if spectrum_kind == "sampled_zero":
            sampled["flux"] = np.zeros((3, 1))
        kwargs["spectrum"] = PointSpectrum(**sampled)
    elif spectrum_kind == "polynomial":
        kwargs["spectral_coeffs"] = np.array([[-0.7, 0.2]])
    elif spectrum_kind == "zero_polynomial":
        kwargs["spectral_coeffs"] = np.zeros((1, 2))
    elif spectrum_kind == "ordinary_polynomial":
        kwargs["spectral_coeffs"] = np.array([[1.0, -0.2]])
        kwargs["ordinary_polynomial_mask"] = np.array([True])
    elif spectrum_kind == "one_coefficient_power_law":
        kwargs["spectral_coeffs"] = np.array([[-0.7]])
    elif spectrum_kind in {"rotation_measure", "zero_rotation_measure"}:
        kwargs["polarization"] = PointPolarization(
            rotation_measure=np.array(
                [1.0 if spectrum_kind == "rotation_measure" else 0.0]
            )
        )
        q = np.array([0.1])
    elif spectrum_kind == "constant_stokes":
        q, u, v = np.array([0.1]), np.array([0.2]), np.array([0.3])
    elif spectrum_kind == "piecewise":
        # The reference 100 MHz lies in the middle segment, index -0.7.
        kwargs["piecewise"] = PointPiecewiseSpectrum.from_rows(
            [[80e6, 120e6]], [[-0.3, -0.7, -1.1]]
        )
        q = np.array([0.1])
    elif spectrum_kind == "validity_bounds":
        kwargs["piecewise"] = PointPiecewiseSpectrum.from_rows(
            [[]], [[]], lower_bound_hz=[50e6], upper_bound_hz=[300e6]
        )
    elif spectrum_kind == "polarization_table":
        kwargs["polarization_table"] = PointPolarizationTable.from_rows(
            [[50e6, 300e6]], [[0.1, 0.2]], [[0.0, 0.1]], [[0.0, 0.0]], ["intrinsic"]
        )
        kwargs["polarization"] = PointPolarization(rotation_measure=np.array([2.0]))
    else:
        assert spectrum_kind == "power_law"
    return SkyModel(
        point=PointSourceData(
            ra_rad=np.deg2rad(np.array([20.0])),
            dec_rad=np.deg2rad(np.array([-75.0])),
            flux=np.array([5.0]),
            spectral_index=np.array([-0.7]),
            stokes_q=q,
            stokes_u=u,
            stokes_v=v,
            ref_freq=np.array([100e6]),
            **kwargs,
        ),
        reference_frequency=100e6,
        precision=PrecisionConfig.double(),
    )


def _load_sky(monkeypatch: pytest.MonkeyPatch, sky: SkyModel) -> None:
    """Supply a real payload at the loader boundary, retaining preparation."""
    from radiosim.core.sky.operations import parallel

    def load(method_name: str, kwargs: dict[str, Any], offline: bool) -> SkyModel:
        assert method_name == "test_sources"
        assert offline is True
        return sky

    monkeypatch.setattr(parallel, "_run_one_loader", load)


def _assert_rejected(
    simulator: Simulator,
    pipeline_calls: list[Any],
    *,
    code: str,
    path: str,
) -> None:
    with pytest.raises(UnsupportedConfigError) as raised:
        simulator.run(progress=False)
    matching = [issue for issue in raised.value.issues if issue.code == code]
    assert matching
    assert all(issue.stage == "unsupported" for issue in matching)
    assert any(issue.path.startswith(path) for issue in matching)
    assert all("rime" in issue.message for issue in matching)
    assert pipeline_calls == []
    assert simulator.result is None


_TURBULENT = {
    "kind": "turbulent",
    "vertical_tec_tecu": 10.0,
    "seed": 7,
    "screen_plane": "ground_projected",
    "strength": {
        "kind": "differential_tec_rms",
        "rms_tecu": 0.1,
        "separation_m": 10000.0,
    },
    "outer_scale": {"kind": "von_karman", "outer_scale_m": 100000.0},
}

_FIELD = {
    "field_model": "igrf14",
    "field_height": {"kind": "screen_height"},
    "pierce_point_coordinates": "geocentric",
}

_JONES_CASES: dict[str, dict[str, Any]] = {
    "G": {"amplitude_error": 0.02},
    "B": {"model": {"kind": "polynomial", "coefficients": [1.0, 0.0, -0.05]}},
    "Rc": {"amplitude": 0.02, "cable_delay_s": 1.5e-7},
    "Kd": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-9},
    "X": {"reference_frequency_hz": 0.0, "phase_rad": 0.35},
    "D": {"d_terms": {"kind": "explicit", "d0": [0.02, 0.0], "d1": [0.0, 0.02]}},
    "T": {
        "zenith_delay": {
            "kind": "saastamoinen",
            "wet_model": "explicit",
            "zenith_wet_delay_m": 0.1,
        },
        "surface_meteorology": {
            "pressure_hpa": 1013.25,
            "temperature_k": 288.15,
            "relative_humidity_percent": 0.0,
            "saturation_vapour_pressure": "itu_r_p453_water",
            "temperature_lapse_rate_k_per_km": 6.5,
        },
        "geoid_undulation_m": 0.0,
        "mapping_function": "niell",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_delay_m": 1e-3},
        "minimum_elevation_deg": 1.0,
    },
    "Z": {
        "tec": {"kind": "constant", "vertical_tec_tecu": 12.0},
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        "minimum_elevation_deg": 1.0,
    },
    "M": {"matrix": [[[1.04, 0.0], [0.98, 0.02]], [[0.98, -0.02], [0.96, 0.0]]]},
    "Q": {"bandwidth_smearing": True, "time_smearing": False},
}


#: Every other stationary kind of the ``jones:`` surface; each reaches the solver.
#: The ten terms above are its simplest members.
_STATIC_VARIANTS: dict[str, dict[str, Any]] = {
    "G-elevation-curve": {"G": {"elevation_curve": [0.9, 0.001]}},
    "G-per-antenna": {
        "G": {"per_antenna": [{"antenna": 1, "feed": 0, "phase_error_rad": 0.2}]}
    },
    "G-scatter": {"G": {"scatter": {"seed": 3, "amplitude_sigma": 0.02}}},
    "B-tabulated": {
        "B": {
            "model": {
                "kind": "tabulated",
                "node_frequencies_hz": [50e6, 90e6, 130e6, 200e6],
                "gains": [1.0, 1.2, 1.1, 1.0],
            }
        }
    },
    "B-scatter": {
        "B": {
            "model": {"kind": "polynomial", "coefficients": [1.0, 0.1]},
            "scatter": {
                "seed": 3,
                "draw": "complex",
                "coefficient_sigmas": [0.02, 0.01],
                "reference_frequency_hz": 100e6,
                "scale_frequency_hz": 100e6,
            },
        }
    },
    "Kd-scatter": {
        "Kd": {
            "reference_frequency_hz": 0.0,
            "scatter": {"seed": 3, "delay_sigma_s": 1e-9},
        }
    },
    "X-delay": {"X": {"reference_frequency_hz": 0.0, "delay_s": 1e-9}},
    "D-ixr": {"D": {"d_terms": {"kind": "ixr", "ixr_db": 25.0, "phase_rad": 0.4}}},
    "T-simple-opacity": {
        "T": {
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_delay_m": 1e-3, "slant_opacity": 1e-3},
            "zenith_delay": {
                "kind": "explicit",
                "zenith_hydrostatic_delay_m": 2.3,
                "zenith_wet_delay_m": 0.1,
            },
            "opacity": {
                "model": "per_channel",
                "zenith_opacity": [0.01, 0.01, 0.01],
                "mapping_component": "wet",
            },
            "mapping_function": "simple",
            "minimum_elevation_deg": 1.0,
        }
    },
    "Z-gradient-and-rm": {
        "Z": {
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "tec": {
                "kind": "gradient",
                "vertical_tec_tecu": 12.0,
                "gradient_east_tecu_per_km": 0.1,
                "evaluated_at": "antenna",
            },
            "faraday": {"rotation_measure_rad_m2": 0.5},
        }
    },
    "Z-turbulent": {
        "Z": {
            "tec": _TURBULENT,
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        }
    },
    "Z-field-fixed-epoch": {
        "Z": {
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "tec": {"kind": "constant", "vertical_tec_tecu": 12.0},
            "faraday_from_tec": {
                **_FIELD,
                "field_epoch": {"kind": "fixed", "decimal_year": 2025.0},
            },
        }
    },
    "M-per-baseline": {
        "M": {
            "per_baseline": [
                {"antennas": [0, 1], "matrix": [[1.1, 1.0], [1.0, [0.9, 0.1]]]}
            ]
        }
    },
}

_DRIFT = {
    "velocity": {"kind": "east_north", "east_m_per_s": 100.0, "north_m_per_s": 0.0},
    "reference_epoch_utc": "2025-01-01T00:00:00",
}

#: Every kind of the surface that moves in the frozen frame: section, code, path.
_VARYING_CASES: dict[str, tuple[dict[str, Any], str, str]] = {
    "Z-turbulent-drift": (
        {
            "Z": {
                "tec": {**_TURBULENT, "drift": _DRIFT},
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            }
        },
        "mmode_ionosphere_drift",
        "jones.Z.tec.drift",
    ),
    "Z-gradient-drift": (
        {
            "Z": {
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
                "tec": {
                    "kind": "gradient",
                    "vertical_tec_tecu": 12.0,
                    "gradient_east_tecu_per_km": 0.1,
                    "evaluated_at": "pierce_point_shell",
                    "drift": _DRIFT,
                },
                "faraday_from_tec": {
                    **_FIELD,
                    "field_epoch": {"kind": "fixed", "decimal_year": 2025.0},
                },
            }
        },
        "mmode_ionosphere_drift",
        "jones.Z.tec.drift",
    ),
    "Z-field-observation-epoch": (
        {
            "Z": {
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
                "tec": {"kind": "constant", "vertical_tec_tecu": 12.0},
                "faraday_from_tec": {
                    **_FIELD,
                    "field_epoch": {"kind": "observation_time"},
                },
            }
        },
        "mmode_ionosphere_field_epoch",
        "jones.Z.faraday_from_tec.field_epoch",
    ),
}


def _jones_mapping(tmp_path: Path, jones: dict[str, Any]) -> dict[str, Any]:
    mapping = _mapping(tmp_path)
    mapping["jones"] = dict(jones)
    if "Z" in jones:
        mapping["jones"]["Z"] = {"minimum_elevation_deg": 1.0, **jones["Z"]}
    if (
        "phase_rad" in str(jones)
        or "phase_error_rad" in str(jones)
        or ({"D", "M"} & set(jones))
    ):
        mapping["jones"]["value_convention"] = "casa_disk"
    return mapping


@pytest.mark.parametrize(
    "jones",
    [{term: block} for term, block in _JONES_CASES.items()]
    + list(_STATIC_VARIANTS.values()),
    ids=[*_JONES_CASES, *_STATIC_VARIANTS],
)
def test_mmode_takes_each_stationary_jones_term_on_the_public_path(
    tmp_path: Path,
    pipeline_sentinel: list[Any],
    jones: dict[str, Any],
) -> None:
    """Every static kind reaches the solver, in the request it will be read from."""
    simulator = Simulator.from_mapping(
        _jones_mapping(tmp_path, jones), base_dir=tmp_path
    )
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    (request,) = pipeline_sentinel
    inventory = request.jones
    terms = inventory.chain_terms + inventory.baseline_terms
    assert [term.name for term in terms] == list(jones)


@pytest.mark.parametrize("case", _VARYING_CASES)
def test_mmode_refuses_each_unsupported_jones_kind_by_its_own_reason(
    tmp_path: Path, pipeline_sentinel: list[Any], case: str
) -> None:
    jones, code, path = _VARYING_CASES[case]
    mapping = _jones_mapping(tmp_path, jones)
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    _assert_rejected(simulator, pipeline_sentinel, code=code, path=path)
    # ``validate`` decides it without a run.
    report = Simulator.from_mapping(mapping, base_dir=tmp_path).preflight()
    (failure,) = report.failures
    assert code in [issue.code for issue in failure.error.issues]


@pytest.mark.parametrize("moving", [False, True])
def test_a_gain_table_is_refused_only_with_a_time_axis(
    tmp_path: Path, pipeline_sentinel: list[Any], moving: bool
) -> None:
    """The document cannot show a file's axes, so this is judged at setup."""
    rows = ["antenna_number,feed,time_mjd,frequency_hz,gain_real,gain_imag"]
    for feed in (0, 1):
        for time, gain in ((60676.0, 1.1), (60677.5, 1.2)) if moving else (("*", 1.1),):
            rows.append(f"*,{feed},{time},*,{gain},0.0")
    table = tmp_path / "gains.csv"
    table.write_text("\n".join(rows) + "\n")
    block: dict[str, Any] = {
        "format": "csv",
        "path": str(table),
        "value_convention": "casa_disk",
        "unused_antennas": "ignore",
    }
    if moving:
        block |= {
            "time_interpolation": "linear",
            "complex_interpolation": "real_imaginary",
        }
    simulator = Simulator.from_mapping(
        _jones_mapping(tmp_path, {"G": {"table": block}}), base_dir=tmp_path
    )
    if moving:
        _assert_rejected(
            simulator,
            pipeline_sentinel,
            code="mmode_static_gain",
            path="jones.G.table",
        )
        return
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)


@pytest.mark.parametrize(
    ("same", "interpolation", "accepted"),
    [
        (True, "linear", True),
        (True, "nearest", True),
        (True, "rotated_linear", False),
        (False, "linear", False),
        (False, "nearest", False),
    ],
)
def test_ionex_maps_are_accepted_only_where_they_do_not_change(
    tmp_path: Path,
    pipeline_sentinel: list[Any],
    same: bool,
    interpolation: str,
    accepted: bool,
) -> None:
    from tests.unit.test_jones.test_ionosphere_ionex import (
        _LATS,
        _LONS,
        write_ionex,
    )

    grid = np.full((_LATS.size, _LONS.size), 120)
    path = write_ionex(
        tmp_path / "maps.25i",
        [grid, grid if same else grid + 10],
        epochs=[(2024, 12, 31, 0, 0, 0), (2025, 1, 3, 0, 0, 0)],
    )
    jones = {
        "Z": {
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "tec": {
                "kind": "ionex",
                "file": str(path),
                "time_interpolation": interpolation,
                "spatial_interpolation": "bilinear",
                "slant_mapping": {"kind": "thin_shell"},
            },
        }
    }
    simulator = Simulator.from_mapping(
        _jones_mapping(tmp_path, jones), base_dir=tmp_path
    )
    if accepted:
        with pytest.raises(PipelineReached):
            simulator.run(progress=False)
        return
    _assert_rejected(
        simulator, pipeline_sentinel, code="mmode_ionosphere_ionex", path="jones.Z.tec"
    )


def test_a_jones_term_without_a_stationarity_rule_is_refused(tmp_path: Path) -> None:
    """The accepted classes are listed; a term added later is refused, not assumed."""
    from types import SimpleNamespace

    from radiosim.core.jones.delay import DelayJones
    from radiosim.core.mmode import solver

    class LaterTerm(DelayJones):
        pass

    later = LaterTerm(
        delays_s=np.zeros((2, 2)),
        reference_frequency_hz=0.0,
    )
    issues = solver._jones_stationarity_issues(  # pyright: ignore[reportPrivateUsage]
        SimpleNamespace(chain_terms=(later,), baseline_terms=())
    )
    assert [issue.code for issue in issues] == ["mmode_public_jones"]


@pytest.mark.parametrize(
    "spectrum_kind",
    [
        "power_law",
        "one_coefficient_power_law",
        "zero_rotation_measure",
        "rotation_measure",
        "constant_stokes",
        "piecewise",
        "validity_bounds",
        "polarization_table",
        "sampled_i",
        "sampled_q",
        "sampled_u",
        "sampled_v",
        "sampled_zero",
        "polynomial",
        "zero_polynomial",
        "ordinary_polynomial",
    ],
)
def test_mmode_keeps_supported_point_spectra_and_stokes_on_the_public_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_sentinel: list[Any],
    spectrum_kind: str,
) -> None:
    _load_sky(monkeypatch, _sky(spectrum_kind))
    simulator = Simulator.from_mapping(_mapping(tmp_path), base_dir=tmp_path)
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(pipeline_sentinel) == 1
    assert simulator.result is None


_SQUINT = {
    "default": {
        "convention": "differential_pointing_exact_v1",
        "reference_frequency_hz": 100e6,
        "per_feed_offset_deg_at_reference": 0.5,
        "mechanical_feed_position_angle_deg": 90.0,
        "positive_native_feed": "x",
    }
}

_POINTING = {
    "default": {
        "form": "azimuth_tilt",
        "azimuth_offset_deg": 20.0,
        "elevation_offset_deg": 2.0,
    }
}


@pytest.mark.parametrize(
    "displacement",
    [{"squint": _SQUINT}, {"pointing": _POINTING}],
    ids=["squint", "pointing"],
)
def test_mmode_takes_displaced_beams_on_the_public_path(
    tmp_path: Path, pipeline_sentinel: list[Any], displacement: dict[str, Any]
) -> None:
    mapping = _mapping(tmp_path)
    mapping["beams"].update(displacement)
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(pipeline_sentinel) == 1


@pytest.mark.parametrize("variant", ["shared_fits", "per_antenna_fits", "mixed"])
def test_mmode_takes_full_efield_fits_beams_on_the_public_path(
    tmp_path: Path,
    pipeline_sentinel: list[Any],
    variant: str,
) -> None:
    from tests.fixtures.beamfits import (
        FULL_EFIELD_NORMALIZATION,
        fits_beams_block,
        write_efield_beamfits,
    )

    mapping = _mapping(tmp_path)
    written = write_efield_beamfits(tmp_path / "beam")
    mapping["beams"] = _fits_assignments(
        variant,
        fits_beams_block(written.path, normalization=FULL_EFIELD_NORMALIZATION),
    )
    if variant == "mixed":
        # A scalar antenna beside full-efield ones is rotated unlike them, so
        # the receptor frame must be named even for an unpolarized sky.
        mapping["receptors"] = {**mapping.get("receptors", {}), "frame": "celestial"}
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(pipeline_sentinel) == 1


def _fits_assignments(mode: str, shared: dict[str, Any]) -> dict[str, Any]:
    if mode == "shared_fits":
        return shared
    return {
        "mode": mode,
        "assignments": [
            {
                "antenna": {"kind": "number", "number": number},
                "beam": (
                    {"kind": "analytic"}
                    if mode == "mixed" and number == 0
                    else shared["beam"]
                ),
            }
            for number in (0, 1)
        ],
    }


@pytest.mark.parametrize("mode", ["shared_fits", "per_antenna_fits", "mixed"])
def test_mmode_keeps_scalar_fits_beams_on_the_public_path(
    tmp_path: Path, pipeline_sentinel: list[Any], mode: str
) -> None:
    from tests.fixtures.beamfits import fits_beams_block, write_scalar_efield_beamfits

    written = write_scalar_efield_beamfits(tmp_path / "beam")
    mapping = _mapping(tmp_path)
    mapping["beams"] = _fits_assignments(
        mode,
        fits_beams_block(
            written.path,
            normalization="peak",
            time_convention="exp_plus_i_omega_t",
        ),
    )
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(pipeline_sentinel) == 1
    assert simulator.result is None


@pytest.mark.parametrize("method", ["bilinear", "bicubic"])
def test_mmode_evaluates_a_fits_beam_with_the_stated_interpolation(
    tmp_path: Path, pipeline_sentinel: list[Any], method: str
) -> None:
    """The m-mode solver reads the beam through the shared ``BeamSystem``.

    ``evaluate_jones`` and ``voltage_operator_ceiling`` are the solver's only
    entries to a FITS beam, and both dispatch to the evaluator built from the
    document's ``angular_interpolation``.
    """
    from tests.fixtures.beamfits import fits_beams_block, write_scalar_efield_beamfits

    written = write_scalar_efield_beamfits(tmp_path / "beam")
    mapping = _mapping(tmp_path)
    mapping["beams"] = fits_beams_block(
        written.path, normalization="peak", time_convention="exp_plus_i_omega_t"
    )
    mapping["beams"]["beam"]["angular_interpolation"] = method
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    runtime = simulator.beam_system._BeamSystem__runtime  # pyright: ignore[reportAttributeAccessIssue]
    evaluators = list(runtime.evaluator_by_handler_id.values())
    assert evaluators
    assert {evaluator._angular_interpolation for evaluator in evaluators} == {method}


def test_mmode_aggregates_unsupported_inputs_before_computation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_sentinel: list[Any],
) -> None:
    _load_sky(monkeypatch, _sky("polynomial"))
    mapping = _mapping(tmp_path)
    mapping["jones"] = {
        "Z": {
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "tec": {**_TURBULENT, "drift": _DRIFT},
            "faraday_from_tec": {**_FIELD, "field_epoch": {"kind": "observation_time"}},
            "minimum_elevation_deg": 1.0,
        }
    }
    mapping["beams"] = {
        "mode": "analytic",
        "model": {
            "kind": "circular_aperture",
            "taper": {"kind": "uniform"},
            "offset_reflector": {
                "convention": "adatia_rudge_squint_equivalent_v1",
                "system": "single_offset",
                "focal_length_m": 14.0,
                "feed_tilt_deg": 31.67,
                "aperture_centre_offset_m": 8.4,
                "offset_direction_position_angle_deg": 30.0,
            },
        },
    }
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with pytest.raises(UnsupportedConfigError) as raised:
        simulator.run(progress=False)
    # A log-polynomial spectrum is not refused, so only the beam and the two
    # moving parts of the ionosphere remain.
    assert {(issue.path, issue.code) for issue in raised.value.issues} == {
        ("beams", "mmode_offset_reflector"),
        ("jones.Z.tec.drift", "mmode_ionosphere_drift"),
        ("jones.Z.faraday_from_tec.field_epoch", "mmode_ionosphere_field_epoch"),
    }
    assert all(issue.stage == "unsupported" for issue in raised.value.issues)
    assert pipeline_sentinel == []
    assert simulator.result is None


@pytest.mark.parametrize("spectrum_kind", ["sampled_i", "rotation_measure"])
def test_rime_still_consumes_richer_spectra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_sentinel: list[Any],
    spectrum_kind: str,
) -> None:
    _load_sky(monkeypatch, _sky(spectrum_kind))
    mapping = valid_config_mapping(
        tmp_path,
        execution={"sky_loading": {"executor": "thread", "max_workers": 1}},
    )
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    result = simulator.run(progress=False)
    assert result is simulator.result
    assert np.any(np.abs(result.visibilities) > 0.0)
    assert pipeline_sentinel == []
