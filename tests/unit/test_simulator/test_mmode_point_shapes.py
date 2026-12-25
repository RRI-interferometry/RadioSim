"""m-mode point-source shapes: points and Gaussians run, malformed shapes do not.

The m-mode solver integrates a Gaussian source (major axis > 0, rime's own
rule) as a quadrature cloud (owner decision D14;
``tests/unit/test_core/test_mmode_gaussian_sources.py`` holds its accuracy).
A shape that is neither a point nor a Gaussian is refused with
``mmode_point_morphology_malformed`` before any solver computation.  A nonzero
position angle on a zero-size source is a point.  The expensive pipeline is
replaced by a sentinel wherever only the gate is under test; the all-zero case
runs the real solver.
"""

from __future__ import annotations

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
from tests.support.digest_cells import assert_digest_in_cell
from tests.unit.test_simulator.test_mmode_public_capabilities import (
    PipelineReached,
    _mapping,  # pyright: ignore[reportPrivateUsage]
)

#: Written out here, not imported, so a reworded production message fails.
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
        precision=PrecisionConfig.double(),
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


@pytest.mark.parametrize(
    ("major", "minor", "pa"),
    [
        (120.0, 60.0, 30.0),
        (120.0, 0.0, 0.0),  # a needle: minor axis zero
        (120.0, 120.0, 0.0),
        (60.0, 120.0, 0.0),  # minor larger than major is still a Gaussian
        (5e-324, 0.0, 0.0),  # the smallest positive binary64 major axis
    ],
)
def test_a_gaussian_source_reaches_the_solver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_sentinel: list[Any],
    major: float,
    minor: float,
    pa: float,
) -> None:
    _load_sky(monkeypatch, _sky([0.0, major], [0.0, minor], [0.0, pa]))
    simulator = Simulator.from_mapping(_mapping(tmp_path), base_dir=tmp_path)
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(pipeline_sentinel) == 1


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


def test_only_the_malformed_rows_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_sentinel: list[Any]
) -> None:
    sky = _sky([120.0, 0.0, 0.0], [60.0, 30.0, 0.0], ids=["g", "m", "p"])
    error = _refused(tmp_path, monkeypatch, pipeline_sentinel, sky)
    assert [i.code for i in error.issues] == [MALFORMED_CODE]
    assert _only(error, MALFORMED_CODE).hint == (
        "1 point source with a malformed shape: row 1 (id 'm')."
    )


def test_a_large_malformed_catalogue_names_five_rows_and_counts_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_sentinel: list[Any]
) -> None:
    sky = _sky(
        [120.0] + [0.0] * 11, [0.0] + [25.0] * 11, names=[f"S{i}" for i in range(12)]
    )
    error = _refused(tmp_path, monkeypatch, pipeline_sentinel, sky)
    assert _only(error, MALFORMED_CODE).hint == (
        "11 point sources with a malformed shape: row 1 (name 'S1'), "
        "row 2 (name 'S2'), row 3 (name 'S3'), row 4 (name 'S4'), "
        "row 5 (name 'S5'), and 6 more."
    )


def test_the_malformed_refusal_joins_the_other_public_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_sentinel: list[Any]
) -> None:
    mapping = _mapping(tmp_path)
    mapping["jones"] = {
        "Z": {
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "tec": {"kind": "constant", "vertical_tec_tecu": 5.0},
            "faraday_from_tec": {
                "field_model": "igrf14",
                "field_epoch": {"kind": "observation_time"},
                "field_height": {"kind": "screen_height"},
                "pierce_point_coordinates": "geocentric",
            },
            "minimum_elevation_deg": 1.0,
        }
    }
    error = _refused(
        tmp_path, monkeypatch, pipeline_sentinel, _sky([0.0], [30.0]), mapping=mapping
    )
    assert [i.code for i in error.issues] == [
        "mmode_ionosphere_field_epoch",
        MALFORMED_CODE,
    ]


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
        "sources": [
            {
                "kind": "bbs",
                "filename": str(sky_file),
                "gaussian_shape_frame": "source",
            }
        ],
    }
    return write_config_yaml(tmp_path, mapping, name="gauss.yaml")


def test_validate_lists_the_source_shape_check_as_not_checked(
    tmp_path: Path,
) -> None:
    result = CliRunner().invoke(cli, ["validate", str(_bbs_mmode_config(tmp_path))])
    assert result.exit_code == 0, result.output
    assert "the m-mode source-shape check (malformed axes, Gaussian extent)" in (
        " ".join(result.output.split())
    )


# --- the real solver: point shapes are unchanged ----------------------------------

#: ``scientific_sha256`` of the point-only run below.  Re-measured on
#: 2026-12-04 after the governed m-mode change of queue row 103, which moved
#: it through the m-mode modules' own source bytes (the Stokes-I family cube of
#: ``tests/characterization`` stayed bit-identical); it was ``ae648cc8...`` on
#: the parent ``1bd0ae4``, ``d7617fc6...`` after the change's stage A and
#: ``8b448309...`` after stage B and ``87801519...`` after the truncation
#: gate's tier 1c, before its residual bound, and ``d96dda52...`` before both
#: tier-1c limits became relative, and ``f15675a7...`` before two changes made
#: on separate branches: the analytic beam taking ``sin(theta)`` from
#: ``cos(alt)`` (queue row 62, item b; ``b16d878a...`` with that alone) and
#: queue rows 31 and 64 (HEALPix and hybrid skies, every point spectrum, the
#: harmonic fixes; ``062c0879...`` with those alone); with both merged it was
#: ``c2f8129e...``.  Queue rows 32 to 34 (Jones terms, squint and pointing in
#: the kernel) moved it to ``a971cc68...`` through the governed source bytes
#: alone.  Queue rows 35 to 37 and 65 moved it on 2026-12-13,
#: and the cube with it: the sources stay up, so the unresolved horizon step is
#: gone, the frozen frame changed, and the snapshot holds the gate record
#: (``1634860c...``).  A static turbulent screen and a continued troposphere moved
#: it to the value below through the governed source bytes alone.  On the lane the
#: osx-arm64 Python 3.11 value was ``76450ea7...`` and Python 3.12 gave
#: ``a6abe988...``.  A
#: morphology block of zero axes gives the same cube.
#: One value per cell (queue row 47): the digest hashes the SHA-256 of the
#: packaged IERS table, which the two locked Python environments carry in
#: different ``astropy-iers-data`` releases, and the cube's platform round-off.
#: It moved when the resolved site became the configured one (queue row 71:
#: the latitude and height are hashed, the cube stayed bit-identical) and when
#: the test site went from 1073 m to HERA's registry height, 1051.69 m (row A3).
#: Those rows were measured without rows 47 and 62; every cell was re-measured
#: on the merged tree at checkpoint 2, after row 69 and A7 (the receptor
#: fingerprint without its rule, the gate record out of the digest, and the
#: governed sources' docstring and advice, which the frame certificate hashes).
#: The checkpoint 2 repair (``Q``'s per-feed smearing in the m-mode kernel)
#: moved every cell through the governed source bytes alone, the cube
#: bit-identical in all four cells; osx-arm64 Python 3.11 was ``ff1cf86b...``.
#: Queue rows F07, N1 and N2 changed the governed ``solver.py`` again and moved
#: every cell the same way, the cube bit-identical in all four cells to
#: ``f4e26a4f``'s; osx-arm64 Python 3.11 was ``ddba9760...``.
#: The osx-64 cells were harvested (queue row 10) from the failure logs of
#: GitHub-hosted CI run 50844355261 at ``5af78083``, jobs
#: ``osx-64 / Python 3.11`` and ``osx-64 / Python 3.12`` (``macos-15-intel``, an
#: Intel Core i7-8700B, under the test session's CPU pin).  Both parametrized
#: shapes printed the same value in each job.  The log gives only the digest,
#: so no osx-64 cube was compared.
#: Queue row M1 (gate ``v6``, compiled dense leaves, ``Q`` at the chain's
#: instant) changed the governed ``solver.py`` and moved every cell through those
#: bytes alone; no item of the row changes a published cube.  osx-arm64 Python
#: 3.11 was ``32b3ab70...``; osx-arm64 measured on an M1 Pro, linux-64 on
#: ``compute04``.  Its repair 1 changed ``solver.py`` again (the same bytes-only
#: move; osx-arm64 Python 3.11 was ``0138ca92...``); the osx-64 cells
#: come from the failure logs of CI run 51743408743 at ``9a0de8f0``.
POINT_ONLY_SCIENTIFIC_SHA256 = {
    "osx-arm64-py311": (
        "bd47d8d7bbf60a05a8c17cab37e1ff51ea990971575b3d6b6c370c8968eea9e7"
    ),
    "osx-arm64-py312": (
        "1c868aa9bccb8114dc2a619ada779a41488172c82e9b04ffbd86931786d296b9"
    ),
    "linux-64-py311": (
        "ae2715a1858dac81ac1667fd819033e15185d01354e18979487df69873027c5f"
    ),
    "linux-64-py312": (
        "08becebf0e40c7591d546d76f6bf6c12ec7db62d50a997e485e7818fbefea678"
    ),
    "osx-64-py311": (
        "1f53ecff5825df10d90bb53ca21f24b0b73c3da299f0ad70078cfb0772c7856a"
    ),
    "osx-64-py312": (
        "fb70d77907e9321612f18522e57477bc56a4ba8a9bf179301737150f4ca3849a"
    ),
}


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
            "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
            "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
            "lmax": 16,
            "mmax": 15,
            "quadrature_nside": 8,
            "working_memory_bytes": 1073741824,
            "deficit_tolerance": "recorded_only",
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
    assert_digest_in_cell(
        POINT_ONLY_SCIENTIFIC_SHA256, "point-only m-mode run", result.scientific_sha256
    )
