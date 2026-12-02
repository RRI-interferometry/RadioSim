"""m-mode refuses Gaussian point sources until it models them (D14 stopgap).

The m-mode solver has no Gaussian envelope: before this stopgap a source with a
positive major axis ran as a delta function without any message.  The public
``Simulator.run()`` path now refuses it with ``mmode_point_morphology``, and a
shape that is neither a point nor a Gaussian with
``mmode_point_morphology_malformed``, before any solver computation.

The trigger follows rime's own rule for a Gaussian (major axis > 0); a nonzero
position angle on a zero-size source is not a trigger, and an all-zero
morphology block still runs.  The expensive pipeline is replaced by a sentinel
wherever only the gate is under test; the all-zero case runs the real solver.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner

from radiosim import Simulator
from radiosim.cli.main import cli
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyModel
from radiosim.core.sky.containers import (
    PointMetadata,
    PointMorphology,
    PointSourceData,
)
from radiosim.io.config_resolution import UnsupportedConfigError
from tests.fixtures.configs import valid_config_mapping, write_config_yaml
from tests.unit.test_simulator.test_mmode_public_capabilities import (
    PipelineReached,
    _mapping,  # pyright: ignore[reportPrivateUsage]
)

#: Written out here, not imported, so a reworded production message fails.
GAUSSIAN_CODE = "mmode_point_morphology"
GAUSSIAN_MESSAGE = (
    "execution.simulator='mmode' does not yet support Gaussian point-source "
    "morphology; use rime or remove the morphology."
)
MALFORMED_CODE = "mmode_point_morphology_malformed"
MALFORMED_MESSAGE = (
    "execution.simulator='mmode' refuses a malformed point-source shape: a "
    "positive minor axis with a zero major axis, a negative axis, or a "
    "non-finite axis is neither a point nor a Gaussian; correct the shape."
)


@pytest.fixture
def pipeline_sentinel(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    from radiosim.core.mmode import solver

    calls: list[Any] = []

    def sentinel(request: Any) -> None:
        calls.append(request)
        raise PipelineReached

    monkeypatch.setattr(solver, "_mmode_pipeline", sentinel)
    return calls


def _sky(
    major: list[float] | None,
    minor: list[float] | None = None,
    pa: list[float] | None = None,
    *,
    names: list[str] | None = None,
    ids: list[str] | None = None,
) -> SkyModel:
    """Return a circumpolar point sky; ``major=None`` means no morphology block."""
    n = 3 if major is None else len(major)
    morphology = None
    if major is not None:
        morphology = PointMorphology(
            major_arcsec=np.asarray(major, dtype=np.float64),
            minor_arcsec=np.asarray(
                [0.0] * n if minor is None else minor, dtype=np.float64
            ),
            pa_deg=np.asarray([0.0] * n if pa is None else pa, dtype=np.float64),
        )
    metadata = None
    if names is not None or ids is not None:
        metadata = PointMetadata(
            source_name=None if names is None else np.asarray(names),
            source_id=None if ids is None else np.asarray(ids),
        )
    return SkyModel(
        point=PointSourceData(
            ra_rad=np.deg2rad(np.linspace(20.0, 60.0, n)),
            dec_rad=np.deg2rad(np.full(n, -75.0)),
            flux=np.full(n, 5.0),
            spectral_index=np.full(n, -0.7),
            stokes_q=np.zeros(n),
            stokes_u=np.zeros(n),
            stokes_v=np.zeros(n),
            ref_freq=np.full(n, 100e6),
            morphology=morphology,
            metadata=metadata,
        ),
        reference_frequency=100e6,
        precision=PrecisionConfig.standard(),
    )


def _load_sky(monkeypatch: pytest.MonkeyPatch, sky: SkyModel) -> None:
    """Supply a real payload at the loader boundary, retaining preparation."""
    from radiosim.core.sky.operations import parallel

    def load(method_name: str, kwargs: dict[str, Any], offline: bool) -> SkyModel:
        assert method_name == "test_sources"
        return sky

    monkeypatch.setattr(parallel, "_run_one_loader", load)


def _refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calls: list[Any],
    sky: SkyModel,
    mapping: dict[str, Any] | None = None,
) -> UnsupportedConfigError:
    _load_sky(monkeypatch, sky)
    simulator = Simulator.from_mapping(
        _mapping(tmp_path) if mapping is None else mapping, base_dir=tmp_path
    )
    with pytest.raises(UnsupportedConfigError) as raised:
        simulator.run(progress=False)
    assert calls == []
    assert simulator.result is None
    return raised.value


def _only(error: UnsupportedConfigError, code: str) -> Any:
    matching = [issue for issue in error.issues if issue.code == code]
    assert len(matching) == 1, [issue.code for issue in error.issues]
    issue = matching[0]
    assert issue.path == "sky_model"
    assert issue.stage == "unsupported"
    return issue


def test_a_gaussian_source_is_refused_by_name_before_computation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_sentinel: list[Any]
) -> None:
    sky = _sky(
        [0.0, 120.0, 0.0],
        [0.0, 60.0, 0.0],
        [0.0, 30.0, 0.0],
        names=["A", "B", "C"],
        ids=["a1", "b2", "c3"],
    )
    error = _refused(tmp_path, monkeypatch, pipeline_sentinel, sky)
    issue = _only(error, GAUSSIAN_CODE)
    assert issue.message == GAUSSIAN_MESSAGE
    assert issue.hint == (
        "1 point source with major axis > 0: row 1 (name 'B', id 'b2')."
    )
    assert [i.code for i in error.issues] == [GAUSSIAN_CODE]
    assert "rime" in str(error)


@pytest.mark.parametrize(
    ("major", "minor", "pa"),
    [
        (120.0, 0.0, 0.0),  # a needle: minor axis zero
        (120.0, 120.0, 0.0),
        (120.0, 60.0, 95.0),
        (60.0, 120.0, 0.0),  # minor larger than major is still a Gaussian
        (5e-324, 0.0, 0.0),  # the smallest positive binary64 major axis
    ],
)
def test_the_gaussian_trigger_is_a_positive_major_axis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_sentinel: list[Any],
    major: float,
    minor: float,
    pa: float,
) -> None:
    sky = _sky([0.0, major], [0.0, minor], [0.0, pa])
    error = _refused(tmp_path, monkeypatch, pipeline_sentinel, sky)
    issue = _only(error, GAUSSIAN_CODE)
    assert issue.hint == "1 point source with major axis > 0: row 1."


def test_a_minor_axis_without_a_major_axis_is_refused_as_malformed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_sentinel: list[Any]
) -> None:
    sky = _sky([0.0, 0.0], [60.0, 0.0], [10.0, 0.0], names=["needle", "plain"])
    error = _refused(tmp_path, monkeypatch, pipeline_sentinel, sky)
    issue = _only(error, MALFORMED_CODE)
    assert issue.message == MALFORMED_MESSAGE
    assert issue.hint == "1 point source with a malformed shape: row 0 (name 'needle')."
    assert [i.code for i in error.issues] == [MALFORMED_CODE]


@pytest.mark.parametrize(
    ("major", "minor"),
    [
        (float("nan"), 0.0),
        (0.0, float("nan")),
        (120.0, float("nan")),
        (float("inf"), float("inf")),
        (-120.0, 0.0),
        (120.0, -60.0),
        (0.0, -60.0),
    ],
)
def test_non_finite_and_negative_axes_are_refused_as_malformed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_sentinel: list[Any],
    major: float,
    minor: float,
) -> None:
    sky = _sky([major, 0.0], [minor, 0.0])
    error = _refused(tmp_path, monkeypatch, pipeline_sentinel, sky)
    issue = _only(error, MALFORMED_CODE)
    assert issue.hint == "1 point source with a malformed shape: row 0."
    assert [i.code for i in error.issues] == [MALFORMED_CODE]


def test_gaussian_and_malformed_rows_are_reported_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_sentinel: list[Any]
) -> None:
    sky = _sky([120.0, 0.0, 0.0], [60.0, 30.0, 0.0], ids=["g", "m", "p"])
    error = _refused(tmp_path, monkeypatch, pipeline_sentinel, sky)
    assert [i.code for i in error.issues] == [GAUSSIAN_CODE, MALFORMED_CODE]
    assert _only(error, GAUSSIAN_CODE).hint == (
        "1 point source with major axis > 0: row 0 (id 'g')."
    )
    assert _only(error, MALFORMED_CODE).hint == (
        "1 point source with a malformed shape: row 1 (id 'm')."
    )


def test_a_large_gaussian_catalogue_names_five_rows_and_counts_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_sentinel: list[Any]
) -> None:
    major = [0.0] + [25.0] * 11
    sky = _sky(major, [0.0] * 12, names=[f"S{i}" for i in range(12)])
    error = _refused(tmp_path, monkeypatch, pipeline_sentinel, sky)
    assert _only(error, GAUSSIAN_CODE).hint == (
        "11 point sources with major axis > 0: row 1 (name 'S1'), "
        "row 2 (name 'S2'), row 3 (name 'S3'), row 4 (name 'S4'), "
        "row 5 (name 'S5'), and 6 more."
    )


def test_the_gaussian_refusal_joins_the_other_public_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_sentinel: list[Any]
) -> None:
    mapping = _mapping(tmp_path)
    mapping["jones"] = {"G": {"amplitude_error": 0.02}}
    error = _refused(
        tmp_path, monkeypatch, pipeline_sentinel, _sky([120.0]), mapping=mapping
    )
    assert [i.code for i in error.issues] == ["mmode_public_jones", GAUSSIAN_CODE]


@pytest.mark.parametrize(
    "shape",
    [
        "no_morphology",
        "all_zero",
        "zero_axes_nonzero_position_angle",
        "negative_zero_axes",
    ],
)
def test_point_shapes_still_reach_the_solver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_sentinel: list[Any],
    shape: str,
) -> None:
    sky = {
        "no_morphology": _sky(None),
        "all_zero": _sky([0.0, 0.0, 0.0]),
        "zero_axes_nonzero_position_angle": _sky(
            [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [45.0, -170.0, float("nan")]
        ),
        "negative_zero_axes": _sky([-0.0, 0.0], [0.0, -0.0]),
    }[shape]
    _load_sky(monkeypatch, sky)
    simulator = Simulator.from_mapping(_mapping(tmp_path), base_dir=tmp_path)
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(pipeline_sentinel) == 1


def test_the_validator_does_not_treat_a_position_angle_alone_as_a_gaussian() -> None:
    from radiosim.simulator import MModeSimulator

    simulator = MModeSimulator()
    simulator.validate_point_morphology(major_arcsec=0.0, minor_arcsec=0.0, pa_deg=30.0)
    with pytest.raises(UnsupportedConfigError) as raised:
        simulator.validate_point_morphology(
            major_arcsec=0.0, minor_arcsec=60.0, pa_deg=0.0
        )
    assert [i.code for i in raised.value.issues] == [MALFORMED_CODE]


_BBS_GAUSSIAN = (
    "Format = Name, Type, Ra, Dec, I, MajorAxis, MinorAxis, Orientation, "
    "SpectralIndex, ReferenceFrequency='100e6'\n"
    "pointA, POINT, 20.0deg, -75.0deg, 5.0, 0, 0, 0, [-0.7]\n"
    "blobB, GAUSSIAN, 40.0deg, -75.0deg, 2.0, 120, 60, 30, [-0.7]\n"
)


def _bbs_mmode_config(tmp_path: Path) -> Path:
    sky_file = tmp_path / "gauss.skymodel"
    sky_file.write_text(_BBS_GAUSSIAN)
    mapping = _mapping(tmp_path)
    mapping["sky_model"] = {
        "flux_unit": "Jy",
        "sources": [{"kind": "bbs", "filename": str(sky_file)}],
    }
    return write_config_yaml(tmp_path, mapping, name="gauss.yaml")


def test_the_cli_run_refuses_a_gaussian_bbs_source_by_name(
    tmp_path: Path,
    pipeline_sentinel: list[Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path = _bbs_mmode_config(tmp_path)
    with caplog.at_level(logging.ERROR, logger="radiosim.cli"):
        result = CliRunner().invoke(cli, ["--config", str(config_path)])
    assert result.exit_code == 1
    assert pipeline_sentinel == []
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert GAUSSIAN_MESSAGE in logged
    assert "row 1 (name 'blobB', id 'blobB')" in logged


def test_validate_lists_the_source_shape_check_as_not_checked(
    tmp_path: Path,
) -> None:
    result = CliRunner().invoke(cli, ["validate", str(_bbs_mmode_config(tmp_path))])
    assert result.exit_code == 0, result.output
    assert "the m-mode source-shape check (Gaussian or malformed axes)" in (
        result.output
    )


# --- the real solver: point shapes are unchanged ----------------------------------

#: ``scientific_sha256`` of the point-only run below, measured on the parent
#: commit ``abc1517`` (before the stopgap).  A morphology block of zero axes
#: gives the same cube; the stopgap must change neither.
POINT_ONLY_SCIENTIFIC_SHA256 = (
    "ae648cc823d9a428f32c39e13feaa2b4fc6bcf2ead4b52732382664639286032"
)


def _compact_mmode_mapping(tmp_path: Path) -> dict[str, Any]:
    """The qualified compact m-mode geometry of ``tests/integration``."""
    mapping = valid_config_mapping(tmp_path)
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0.0 0.0 0.0 2.5\n"
        "ANT1 1 0 4.0 0.0 0.0 2.5\n"
    )
    mapping["instrument"]["default_diameter_m"] = 2.5
    mapping["obs_frequency"] = {
        "mode": "grid",
        "starting_frequency": 50.0,
        "frequency_interval": 1.0,
        "frequency_bandwidth": 2.0,
        "channel_width": 1.0,
        "frequency_unit": "MHz",
    }
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": "2025-01-01T00:00:00",
        "sidereal_samples": 49,
        "integration_fraction": 1.0,
    }
    mapping["execution"] = {
        **mapping["execution"],
        "simulator": "mmode",
        "sky_loading": {"executor": "thread", "max_workers": 1},
        "mmode": {
            "convention": "radiosim.mmode-forward.v1",
            "frame_model": "radiosim.frozen-cirs-rigid-era.v1",
            "harmonic_convention": "radiosim.shaw-polarized-harmonics.v1",
            "lmax": 16,
            "mmax": 16,
            "quadrature_nside": 8,
            "working_memory_bytes": 1073741824,
        },
    }
    return mapping


@pytest.mark.integration
@pytest.mark.parametrize("shape", ["no_morphology", "all_zero"])
def test_a_point_only_mmode_run_keeps_its_scientific_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    sky = _sky(None) if shape == "no_morphology" else _sky([0.0, 0.0, 0.0])
    _load_sky(monkeypatch, sky)
    result = Simulator.from_mapping(
        _compact_mmode_mapping(tmp_path), base_dir=tmp_path
    ).run(progress=False)
    assert result.scientific_sha256 == POINT_ONLY_SCIENTIFIC_SHA256
