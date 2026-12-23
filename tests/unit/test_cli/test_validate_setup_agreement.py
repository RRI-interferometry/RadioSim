"""``radiosim validate`` and a run agree wherever the document alone decides.

Each row is one document.  It goes through ``radiosim validate`` and through
``Simulator.from_mapping(...).run()``; for ``execution.simulator: mmode`` the
numerical pipeline is replaced by a sentinel, so the run covers setup and the
pre-solve rejections and stops where computation would begin.  The two must
agree on accept or reject, and a rejection must carry the run's own message,
so a document-only check added to setup or to the m-mode pre-solve gate
without ``validate`` fails here.

Rows whose rejection depends on loaded data (a catalogue's spectra, a beam
file's contents) do not belong in this table: ``validate`` lists those as not
checked rather than deciding them.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from radiosim import Simulator
from radiosim.cli.main import cli
from radiosim.io.config_resolution import (
    ConfigResolutionError,
)
from tests.fixtures.configs import (
    HYBRID_SKY_SOURCES,
    valid_config_mapping,
    write_config_yaml,
)


class PipelineReached(Exception):
    """The run passed every pre-solve check and reached numerical work."""


_SQUINT = {
    "default": {
        "convention": "differential_pointing_exact_v1",
        "reference_frequency_hz": 100e6,
        "per_feed_offset_deg_at_reference": 0.5,
        "mechanical_feed_position_angle_deg": 90.0,
        "positive_native_feed": "x",
    }
}


def _rime(tmp_path: Path, **sections: Any) -> dict[str, Any]:
    return valid_config_mapping(tmp_path, **sections)


def _mmode(tmp_path: Path, **sections: Any) -> dict[str, Any]:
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
                "working_memory_bytes": 1 << 30,
                "deficit_tolerance": "recorded_only",
            },
        },
        **sections,
    )
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": "2025-01-01T00:00:00",
        "sidereal_samples": 97,
        "integration_fraction": 1.0,
    }
    return mapping


def _with(mapping: dict[str, Any], **updates: Any) -> dict[str, Any]:
    mapping.update(updates)
    return mapping


def _healpix_sky() -> dict[str, Any]:
    return {
        "flux_unit": "Jy",
        "sources": [
            {
                "kind": "test_sources",
                "representation": "healpix_map",
                "nside": 8,
                "num_sources": 2,
                "distribution": "uniform",
                "seed": 3,
            }
        ],
    }


def _fits_beams(tmp_path: Path, *, full_efield: bool) -> dict[str, Any]:
    from tests.fixtures.beamfits import (
        FULL_EFIELD_NORMALIZATION,
        fits_beams_block,
        write_efield_beamfits,
        write_scalar_efield_beamfits,
    )

    if full_efield:
        written = write_efield_beamfits(tmp_path / "beam")
        return fits_beams_block(written.path, normalization=FULL_EFIELD_NORMALIZATION)
    written = write_scalar_efield_beamfits(tmp_path / "beam")
    return fits_beams_block(
        written.path, normalization="peak", time_convention="exp_plus_i_omega_t"
    )


def _squint(
    *, feed: str = "x", reference_frequency_hz: float = 100e6, offset_deg: float = 0.5
) -> dict[str, Any]:
    return {
        "default": {
            **_SQUINT["default"],
            "positive_native_feed": feed,
            "reference_frequency_hz": reference_frequency_hz,
            "per_feed_offset_deg_at_reference": offset_deg,
        }
    }


def _aperture_beams(*, legs: bool = False, surface: bool = False) -> dict[str, Any]:
    """A uniform circular pupil with ``beams.aperture_physics``."""
    aperture: dict[str, Any] = {
        "normalization": "unmodified_ideal_aperture_v1",
        "blockage": {
            "central_diameter_ratio": 0.15,
            "support_legs": (
                [
                    {"position_angle_deg": 0.0, "width_m": 0.3},
                    {"position_angle_deg": 180.0, "width_m": 0.3},
                ]
                if legs
                else []
            ),
        },
    }
    if surface:
        aperture["zernike_surface"] = {
            "convention": "radiosim.real_unit_rms_disk_surface_height.v1",
            "modes": [{"n": 2, "m": 0, "surface_height_coefficient_m": 0.0005}],
        }
    return {
        "mode": "analytic",
        "model": {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
        "aperture_physics": aperture,
    }


def _drifting_screen() -> dict[str, Any]:
    """A ``jones:`` section m-mode refuses: a screen that drifts over the array."""
    return {
        "Z": {
            "antenna_geometry": "per_antenna",
            "tec": {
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
                "drift": {
                    "velocity": {
                        "kind": "east_north",
                        "east_m_per_s": 100.0,
                        "north_m_per_s": 0.0,
                    },
                    "reference_epoch_utc": "2025-01-01T00:00:00",
                },
            },
            "minimum_elevation_deg": 1.0,
        }
    }


def _offset_reflector_beams() -> dict[str, Any]:
    """An offset reflector, the beam subset m-mode still refuses."""
    return {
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


def _rime_squint(tmp_path: Path, **sections: Any) -> dict[str, Any]:
    squint = sections.pop("squint")
    mapping = _rime(tmp_path, **sections)
    mapping["beams"] = {**mapping["beams"], "squint": squint}
    return mapping


def _mmode_healpix(tmp_path: Path, **sections: Any) -> dict[str, Any]:
    mapping = _mmode(
        tmp_path,
        visibility={
            "sky_representation": "healpix_map",
            "pixel_sum_accuracy": 0.01,
            "healpix_pixel_measure": "catalogue_flux",
        },
        **sections,
    )
    mapping["sky_model"] = _healpix_sky()
    return mapping


Builder = Callable[[Path], dict[str, Any]]

#: (document builder, expected verdict).  ``True`` means both accept.
_CASES: dict[str, tuple[Builder, bool]] = {
    "rime_minimal": (_rime, True),
    "rime_jones_G_identity": (lambda p: _rime(p, jones={"G": {}}), False),
    "rime_jones_G_nonidentity": (
        lambda p: _rime(p, jones={"G": {"amplitude_error": 0.02}}),
        True,
    ),
    "rime_receptor_override_unknown_antenna": (
        lambda p: _rime(
            p,
            receptors={
                "default": {"basis": "linear"},
                "overrides": [
                    {"antenna": {"kind": "number", "number": 7}, "basis": "circular"}
                ],
            },
        ),
        False,
    ),
    "rime_diameter_override_unknown_antenna": (
        lambda p: _rime(
            p,
            instrument={
                "diameter_overrides": [
                    {"antenna": {"kind": "number", "number": 7}, "diameter_m": 10.0}
                ]
            },
        ),
        False,
    ),
    "rime_length_filter_selects_nothing": (
        lambda p: _rime(
            p,
            baseline_selection={
                "correlations": "cross",
                "length_filter": {
                    "mode": "ranges",
                    "ranges_m": [{"min_m": 100.0, "max_m": 200.0}],
                },
            },
        ),
        False,
    ),
    "rime_squint_circular_receptor_linear_feed": (
        lambda p: _rime_squint(
            p, receptors={"default": {"basis": "circular"}}, squint=_squint(feed="x")
        ),
        False,
    ),
    "rime_squint_offset_outside_cotton_uson_domain": (
        # (300 MHz / 100 MHz) * sin(30 deg) = 1.5: no real feed displacement.
        lambda p: _rime_squint(
            p, squint=_squint(reference_frequency_hz=300e6, offset_deg=30.0)
        ),
        False,
    ),
    "rime_squint_inside_domain": (
        lambda p: _rime_squint(p, squint=_squint()),
        True,
    ),
    "mmode_jones_identity_with_healpix_sky": (
        lambda p: _mmode_healpix(p, jones={"G": {}}),
        False,
    ),
    "mmode_point_power_law": (_mmode, True),
    "mmode_healpix_sky": (
        lambda p: _with(
            _mmode(
                p,
                visibility={
                    "sky_representation": "healpix_map",
                    "pixel_sum_accuracy": 0.01,
                    "healpix_pixel_measure": "catalogue_flux",
                },
            ),
            sky_model=_healpix_sky(),
        ),
        True,
    ),
    "mmode_hybrid_sky": (
        lambda p: _with(
            _mmode(
                p,
                visibility={
                    "sky_representation": "hybrid",
                    "pixel_sum_accuracy": 0.01,
                    "healpix_pixel_measure": "catalogue_flux",
                },
            ),
            sky_model={
                "flux_unit": "Jy",
                # The fixture's two payloads are disjoint by construction;
                # without the flag the run stops at the data-dependent
                # disjointness check before the m-mode gate.
                "assume_disjoint": True,
                "sources": [dict(source) for source in HYBRID_SKY_SOURCES],
            },
        ),
        True,
    ),
    "mmode_optional_jones": (
        lambda p: _mmode(p, jones={"G": {"amplitude_error": 0.02}}),
        True,
    ),
    "mmode_moving_ionosphere": (
        lambda p: _mmode(p, jones=_drifting_screen()),
        False,
    ),
    "mmode_jones_identity": (lambda p: _mmode(p, jones={"G": {}}), False),
    "mmode_squint": (
        lambda p: _with(
            _mmode(p),
            beams={**_mmode(p)["beams"], "squint": _SQUINT},
        ),
        True,
    ),
    "mmode_full_efield_fits_beam": (
        lambda p: _mmode(p, beams=_fits_beams(p, full_efield=True)),
        True,
    ),
    "mmode_scalar_fits_beam": (
        lambda p: _mmode(p, beams=_fits_beams(p, full_efield=False)),
        True,
    ),
    "mmode_aperture_support_legs": (
        lambda p: _mmode(p, beams=_aperture_beams(legs=True)),
        True,
    ),
    "mmode_aperture_zernike_surface": (
        lambda p: _mmode(p, beams=_aperture_beams(surface=True)),
        True,
    ),
    "mmode_aperture_central_blockage": (
        lambda p: _mmode(p, beams=_aperture_beams()),
        True,
    ),
    "rime_aperture_support_legs_and_surface": (
        lambda p: _rime(p, beams=_aperture_beams(legs=True, surface=True)),
        True,
    ),
}


#: Rows whose run stops at its first rejection although the document carries
#: more.  The builder is the same document with that first rejection removed:
#: whatever its run raises is a rejection the document already decides, so
#: validate must have reported it on the original document too.
_FOLLOW_UPS: dict[str, Builder] = {}


@pytest.fixture
def pipeline_sentinel(monkeypatch: pytest.MonkeyPatch) -> None:
    from radiosim.core.mmode import solver

    def sentinel(request: Any) -> None:
        raise PipelineReached

    monkeypatch.setattr(solver, "_mmode_pipeline", sentinel)


def _run_messages(error: BaseException) -> list[str]:
    if isinstance(error, ConfigResolutionError):
        return [issue.message for issue in error.issues]
    return [str(error).splitlines()[0]]


def _run_rejection(mapping: dict[str, Any], base_dir: Path) -> BaseException | None:
    try:
        Simulator.from_mapping(mapping, base_dir=base_dir).run(progress=False)
    except PipelineReached:
        return None
    except Exception as error:  # every other exception is a rejection
        return error
    return None


@pytest.mark.parametrize("case", sorted(_CASES))
def test_validate_and_run_agree_on_document_only_rejections(
    tmp_path: Path,
    pipeline_sentinel: None,
    case: str,
) -> None:
    build, expected_accept = _CASES[case]
    mapping = build(tmp_path)
    config_path = write_config_yaml(tmp_path, mapping, name="agreement.yaml")

    validated = CliRunner().invoke(cli, ["validate", str(config_path)])
    validate_accepts = validated.exit_code == 0

    run_error = _run_rejection(mapping, tmp_path)
    run_accepts = run_error is None

    assert validate_accepts is run_accepts, (
        f"validate {'accepted' if validate_accepts else 'rejected'} but the run "
        f"{'accepted' if run_accepts else f'rejected: {run_error!r}'}\n"
        f"{validated.output}"
    )
    assert run_accepts is expected_accept, repr(run_error)
    if run_error is None:
        assert "Configuration is valid as a document" in validated.output
        assert "Not checked" in validated.output
    else:
        assert validated.exit_code == 1
        flattened = " ".join(validated.output.split())
        for message in _run_messages(run_error):
            assert " ".join(message.split()) in flattened, validated.output
        follow_up = _FOLLOW_UPS.get(case)
        if follow_up is not None:
            later = tmp_path / "follow-up"
            later.mkdir()
            later_error = _run_rejection(follow_up(later), later)
            assert later_error is not None
            for message in _run_messages(later_error):
                assert " ".join(message.split()) in flattened, validated.output


def test_validate_reports_every_independent_setup_rejection_at_once(
    tmp_path: Path,
) -> None:
    jones = _drifting_screen()
    jones["Z"]["faraday_from_tec"] = {
        "field_model": "igrf14",
        "field_height": {"kind": "screen_height"},
        "pierce_point_coordinates": "geocentric",
        "field_epoch": {"kind": "observation_time"},
    }
    mapping = _mmode(
        tmp_path,
        jones=jones,
        receptors={
            "default": {"basis": "linear"},
            "overrides": [
                {"antenna": {"kind": "number", "number": 7}, "basis": "circular"}
            ],
        },
        visibility={
            "sky_representation": "healpix_map",
            "pixel_sum_accuracy": 0.01,
            "healpix_pixel_measure": "catalogue_flux",
        },
    )
    mapping["beams"] = _offset_reflector_beams()
    mapping["sky_model"] = _healpix_sky()
    config_path = write_config_yaml(tmp_path, mapping, name="many.yaml")

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 1
    assert "4 issue(s)" in result.output
    assert "receptors.overrides[0] references antenna number 7" in result.output
    # A HEALPix sky, squint and static Jones terms are no longer refused.
    for code_message in (
        "does not support beams.model.offset_reflector",
        "requires an ionospheric screen fixed to the ground",
        "requires a geomagnetic field that is constant in time",
    ):
        assert code_message in result.output


@pytest.mark.parametrize(
    ("workflow", "precision", "message"),
    [
        (
            {"plot_results": True, "plotting_backend": "matplotlib"},
            None,
            "only the bokeh result renderer is implemented",
        ),
        (
            {
                "save_results": True,
                "result_format": "uvfits",
                "export_pol_convention": "sum",
            },
            {"output": "float128"},
            "result format uvfits cannot store complex256 visibilities",
        ),
        (
            {"save_results": True, "result_format": "hdf5"},
            {"preset": "extended"},
            "result format hdf5 cannot store complex256 visibilities",
        ),
    ],
    ids=["plot_renderer", "result_format_precision", "hdf5_extended_precision"],
)
def test_validate_and_config_mode_agree_on_workflow_rejections(
    tmp_path: Path,
    workflow: dict[str, Any],
    precision: dict[str, Any] | None,
    message: str,
) -> None:
    mapping = valid_config_mapping(tmp_path, workflow=workflow)
    if precision is not None:
        mapping["execution"]["precision"] = precision
    config_path = write_config_yaml(tmp_path, mapping, name="workflow.yaml")
    runner = CliRunner()

    validated = runner.invoke(cli, ["validate", str(config_path)])
    configured = runner.invoke(cli, ["--config", str(config_path)])

    assert validated.exit_code == configured.exit_code == 1
    assert message in validated.output
    assert message in configured.output


def test_check_workflow_document_reports_plot_and_format_rejections_together(
    tmp_path: Path,
) -> None:
    from radiosim.cli.workflow import check_workflow_document
    from radiosim.io.config import load_config

    mapping = valid_config_mapping(
        tmp_path,
        workflow={
            "plot_results": True,
            "plotting_backend": "matplotlib",
            "save_results": True,
            "result_format": "uvfits",
            "export_pol_convention": "sum",
        },
    )
    mapping["execution"]["precision"] = {"output": "float128"}
    bundle = load_config(write_config_yaml(tmp_path, mapping, name="both.yaml"))

    rejections = check_workflow_document(bundle.workflow, runtime=bundle.runtime)

    messages = [str(error) for error in rejections]
    assert len(messages) == 2
    assert messages[0] == (
        "only the bokeh result renderer is implemented; "
        "workflow.plotting_backend='matplotlib'"
    )
    # The output-precision rule moved from the CLI's own Measurement Set and
    # UVFITS check into the shared writer rules, which cover every format.
    assert messages[1].startswith(
        "result format uvfits cannot store complex256 visibilities"
    )


@pytest.mark.parametrize("source_format", ["uvfits", "measurement_set"])
def test_validate_leaves_dataset_instrument_sources_to_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_format: str,
) -> None:
    import importlib

    if source_format == "uvfits":
        (tmp_path / "obs.uvfits").write_bytes(b"not read by validate")
        dataset = "obs.uvfits"
    else:
        (tmp_path / "obs.ms").mkdir()
        dataset = "obs.ms"
    mapping = valid_config_mapping(tmp_path)
    mapping["instrument"]["source"] = {
        "kind": "layout_file",
        "path": dataset,
        "format": source_format,
    }
    config_path = write_config_yaml(tmp_path, mapping, name="dataset.yaml")

    def dataset_read(*args: Any, **kwargs: Any) -> None:
        pytest.fail("validate resolved a dataset instrument source")

    resolution = importlib.import_module("radiosim.core.instrument_resolution")
    monkeypatch.setattr(resolution, "resolve_instrument", dataset_read)

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 0, result.output
    assert f"({source_format} " in result.output
    assert "the dataset is read at setup" in result.output
    assert "Checked: instrument" not in result.output
    assert (
        "baseline selection, receptors, Jones terms, beam assignments and the "
        "beam plans (squint, full-efield receptors): the instrument source is "
        "read at setup"
    ) in result.output


def test_validate_names_checks_a_failed_step_withheld(tmp_path: Path) -> None:
    mapping = _mmode(
        tmp_path,
        jones={"G": {}},
        visibility={
            "sky_representation": "healpix_map",
            "pixel_sum_accuracy": 0.01,
            "healpix_pixel_measure": "catalogue_flux",
        },
    )
    mapping["sky_model"] = _healpix_sky()
    config_path = write_config_yaml(tmp_path, mapping, name="withheld.yaml")

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 1
    assert "1 issue(s)" in result.output
    assert "Not checked because a step they need failed:" in result.output
    assert (
        "m-mode public scope, Jones rule: needs the Jones inventory, which did "
        "not resolve"
    ) in result.output


def test_validate_says_a_skipped_instrument_source_did_not_fail(
    tmp_path: Path,
) -> None:
    (tmp_path / "obs.uvfits").write_bytes(b"not read by validate")
    mapping = _mmode_healpix(tmp_path)
    mapping["instrument"]["source"] = {
        "kind": "layout_file",
        "path": "obs.uvfits",
        "format": "uvfits",
    }
    config_path = write_config_yaml(tmp_path, mapping, name="skipped.yaml")

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    # The HEALPix sky is accepted, so nothing fails; the deferral is still named.
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    first = (
        "    - baseline selection, receptors, Jones terms, beam assignments and "
        "the beam plans (squint, full-efield receptors): the instrument source "
        "is read at setup"
    )
    # With nothing failed, the deferrals are listed under "Not checked".
    start = lines.index(first)
    assert "  Not checked (needs data or the run environment):" in lines[:start]
    assert lines[start : start + 3] == [
        "    - baseline selection, receptors, Jones terms, beam assignments and "
        "the beam plans (squint, full-efield receptors): the instrument source "
        "is read at setup",
        "    - m-mode public scope, Jones rule: the instrument source is read at setup",
        "    - m-mode public scope, beams rule: the instrument source is read at setup",
    ]


def test_validate_names_the_beam_plans_a_failed_receptor_step_withheld(
    tmp_path: Path,
) -> None:
    mapping = _rime(
        tmp_path,
        receptors={
            "default": {"basis": "linear"},
            "overrides": [
                {"antenna": {"kind": "number", "number": 7}, "basis": "circular"}
            ],
        },
    )
    config_path = write_config_yaml(tmp_path, mapping, name="receptors.yaml")

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 1
    assert result.output.splitlines()[-2:] == [
        "  Not checked because a step they need failed:",
        "    - beam plans (squint, full-efield receptors): receptors did not resolve",
    ]


def test_mmode_beams_rule_is_withheld_when_the_beam_assignments_fail(
    tmp_path: Path,
) -> None:
    from tests.fixtures.beamfits import write_scalar_efield_beamfits

    written = write_scalar_efield_beamfits(tmp_path / "beam")
    mapping = _mmode(
        tmp_path,
        beams={
            "mode": "per_antenna_fits",
            "assignments": [
                {
                    "antenna": {"kind": "number", "number": 7},
                    "beam": {
                        "kind": "fits",
                        "angular_interpolation": "bilinear",
                        "path": str(written.path),
                        "normalization": "peak",
                    },
                }
            ],
        },
    )
    config_path = write_config_yaml(tmp_path, mapping, name="assignments.yaml")

    report = Simulator.from_yaml(config_path).preflight()
    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert [failure.stage for failure in report.failures] == ["beams"]
    assert "m-mode public scope (components, Jones)" in report.checked
    assert report.deferred == ()
    assert report.withheld == (
        "beam plans (squint, full-efield receptors): beam assignments did not resolve",
        "m-mode public scope, beams rule: needs the beam assignments, which did "
        "not resolve",
    )
    assert result.exit_code == 1
    assert "1 issue(s)" in result.output
    for line in report.withheld:
        assert f"    - {line}\n" in result.output


def test_validate_headline_claims_the_listed_checks_and_no_more(
    tmp_path: Path,
) -> None:
    config_path = write_config_yaml(tmp_path, _rime(tmp_path), name="headline.yaml")

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 0
    assert result.output.splitlines()[0] == (
        "Configuration is valid as a document: it passed the data-free checks "
        "listed below"
    )
    assert "every" not in result.output


def test_validate_states_what_a_mmode_run_still_reads(tmp_path: Path) -> None:
    config_path = write_config_yaml(tmp_path, _mmode(tmp_path), name="m.yaml")

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "Checked: m-mode public scope (components, Jones, beams)" in result.output
    assert "Checked: beam plans (squint, full-efield receptors)" in result.output
    assert "beam evaluators: built at setup" in result.output
    assert "the m-mode elevation checks of jones.T and jones.Z" in result.output
    assert "truncation gate" in result.output
    assert "A run can still fail on what was not checked." in result.output
