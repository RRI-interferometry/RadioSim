"""The self-contained result viewer page (``radiosim view``).

Every page here is built from a real run saved to HDF5 and read back with
``load_result_hdf5``.  The checks are against the result object itself: the
header numbers, the embedded explorer cube and the flag counts are compared
with the loaded arrays and records, never with a second call of the viewer.
"""

from __future__ import annotations

import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner

from radiosim.api import Simulator
from radiosim.io.hdf5 import load_result_hdf5
from radiosim.visualization.result_viewer import (
    ResultViewerContextError,
    ResultViewerInputError,
    ResultViewerOutputError,
    ViewerLimits,
    build_result_view,
    render_result_view,
    resolve_viewer_source,
    write_result_view,
)
from tests.fixtures.configs import (
    frame_section,
    hybrid_config_mapping,
    valid_config_mapping,
    write_config_yaml,
)

_TIME = {
    "start_time": "2025-01-01T00:00:00",
    "duration_seconds": 3.0,
    "time_step_seconds": 1.0,
    "exposure_rule": "full_cadence",
}
_FREQUENCY = {
    "mode": "explicit",
    "channel_frequencies_hz": [100e6, 101.5e6, 103e6],
    "channel_widths_hz": [1e6, 0.5e6, 1e6],
}
_NOISE = {
    "seed": 20261208,
    "generator": "radiosim.philox4x32-10.box-muller.v1",
    "model": "independent",
    "receiver": {"sefd_per_receptor_jy": 400.0},
    "sky_temperature": "excluded",
    "autocorrelations": "noise_and_receiver_bias",
    "store_noiseless": True,
    "weights_export": "sample_count",
}
_SINGLE_X = {
    "label": "x",
    "handedness": "iau",
    "orientation_deg": 90.0,
    "ellipticity_deg": 0.0,
}
_BBS_POINT = (
    "Format = Name, Type, Ra, Dec, I, SpectralIndex, ReferenceFrequency='100e6'\n"
    "pointA, POINT, 20.0deg, -75.0deg, 5.0, [-0.7]\n"
)


def _point(tmp: Path) -> dict[str, Any]:
    return valid_config_mapping(tmp, obs_time=_TIME, frequency=_FREQUENCY)


def _healpix(tmp: Path) -> dict[str, Any]:
    return hybrid_config_mapping(tmp, component="healpix")


def _hybrid(tmp: Path) -> dict[str, Any]:
    return hybrid_config_mapping(tmp)


def _polarized_single_feed(tmp: Path) -> dict[str, Any]:
    mapping = valid_config_mapping(tmp)
    mapping["sky_model"]["sources"][0].update(
        {"polarization_fraction": 0.3, "stokes_v_fraction": 0.1}
    )
    mapping["receptors"] = {
        **frame_section("az_za"),
        "overrides": [
            {"antenna": {"kind": "number", "number": 0}, "single_feed": _SINGLE_X}
        ],
    }
    return mapping


def _noisy(tmp: Path) -> dict[str, Any]:
    mapping = valid_config_mapping(tmp, obs_time=_TIME)
    mapping["noise"] = dict(_NOISE)
    return mapping


def _mmode_real(tmp: Path) -> dict[str, Any]:
    """A compact, real m-mode run: one source that stays up all day.

    The geometry and truncation are those of the qualified compact m-mode
    fixture (2.5 m dishes 4 m apart at 50 MHz, ``lmax`` 16 on 49 samples).
    """
    sky_file = tmp / "point.skymodel"
    sky_file.write_text(_BBS_POINT)
    mapping = valid_config_mapping(tmp)
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0.0 0.0 0.0 2.5\n"
        "ANT1 1 0 4.0 0.0 0.0 2.5\n"
    )
    mapping["instrument"]["default_diameter_m"] = 2.5
    mapping["obs_frequency"] = {
        "mode": "explicit",
        "channel_frequencies_hz": [50e6],
        "channel_widths_hz": [1e6],
    }
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": "2025-01-01T00:00:00",
        "sidereal_samples": MMODE_SAMPLES,
        "integration_fraction": 1.0,
    }
    mapping["sky_model"] = {
        "flux_unit": "Jy",
        "sources": [{"kind": "bbs", "filename": str(sky_file)}],
    }
    mapping["execution"] = {
        **mapping["execution"],
        "simulator": "mmode",
        "sky_loading": {"executor": "thread", "max_workers": 1},
        "mmode": {
            "convention": "radiosim.mmode-forward.v1",
            "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
            "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
            "lmax": MMODE_LMAX,
            "mmax": MMODE_LMAX - 1,
            "quadrature_nside": 8,
            "working_memory_bytes": 1073741824,
            "deficit_tolerance": "recorded_only",
        },
    }
    return mapping


MMODE_LMAX = 16
MMODE_SAMPLES = 49

_KINDS = {
    "point": _point,
    "healpix": _healpix,
    "hybrid": _hybrid,
    "polarized_single_feed": _polarized_single_feed,
    "noisy": _noisy,
}


def _save(tmp: Path, kind: str) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    if kind == "mmode":
        # The canonical m-mode result of the output tests: built through
        # build_simulation_result with the m-mode solver arm and a gate record,
        # on a real full-sidereal grid, without the minutes-long solve (the
        # real solve is test_a_real_mmode_run_shows_its_gate_record, slow).
        from radiosim.io.hdf5 import write_result_hdf5
        from tests.unit.test_io.test_standard_visibility import build_mmode_result

        return write_result_hdf5(build_mmode_result(tmp), tmp / "result.h5")
    simulator = Simulator.from_mapping(_KINDS[kind](tmp), base_dir=tmp)
    simulator.run(progress=False)
    return simulator.save(tmp / "result.h5")


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory):
    cache: dict[str, Path] = {}

    def get(kind: str) -> Path:
        if kind not in cache:
            cache[kind] = _save(tmp_path_factory.mktemp(kind), kind)
        return cache[kind]

    return get


class _Markup(HTMLParser):
    """Collect every resource reference and every table of the page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.references: list[tuple[str, str, str]] = []
        self.tags: list[str] = []
        self.sections: dict[str, str] = {}
        self.tables: dict[str, dict[str, str]] = {}
        self._table: str | None = None
        self._field: str | None = None
        self._in_td = False
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        self.tags.append(tag)
        for name in ("src", "href", "data", "srcset", "action", "poster"):
            if name in values:
                self.references.append((tag, name, values[name]))
        if tag == "section":
            self.sections[values["id"]] = values["data-status"]
        if tag == "table" and "data-table" in values:
            self._table = values["data-table"]
            self.tables[self._table] = {}
        if tag == "tr" and self._table is not None:
            self._field = values.get("data-field")
        if tag == "td" and self._field is not None:
            self._in_td = True
            self._text = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "td" and self._in_td and self._table and self._field:
            self.tables[self._table][self._field] = "".join(self._text).strip()
            self._in_td = False
        if tag == "table":
            self._table = None

    def handle_data(self, data: str) -> None:
        if self._in_td:
            self._text.append(data)


def _parse(page: str) -> _Markup:
    parser = _Markup()
    parser.feed(page)
    return parser


def _assert_self_contained(page: str) -> None:
    markup = _parse(page)
    assert "script" in markup.tags
    for tag, name, value in markup.references:
        if tag == "a" and name == "href":
            assert value.startswith("#"), value
        else:
            assert value.startswith("data:"), (tag, name, value[:80])
    assert "link" not in markup.tags
    assert "iframe" not in markup.tags
    for match in re.finditer(r"<style>(.*?)</style>", page, flags=re.S):
        assert "@import" not in match.group(1)
        assert "url(" not in match.group(1)
    # BokehJS loads MathJax from a CDN only for TeX text ($$...$$): the
    # document's own models (the script after the page body) carry none.
    assert "$$" not in page.split("</main>", 1)[1]


def _shown(value: object) -> str:
    """The text the page shows for one scalar record value."""
    if value is None:
        return "none"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _explorer_cube(view) -> dict[str, np.ndarray]:
    root = view.section("explorer").roots[0]
    cube = root.select_one({"name": "explorer_cube"})
    assert cube is not None
    return {key: np.asarray(value) for key, value in cube.data.items()}


# --- self-contained page, sections and numbers, per result kind ---------------


@pytest.mark.parametrize("kind", [*_KINDS, "mmode"])
def test_every_kind_builds_a_self_contained_page_matching_the_result(
    saved, kind: str
) -> None:
    path = saved(kind)
    result = load_result_hdf5(path)
    view = build_result_view(path, context="result_only")
    page = render_result_view(view)

    _assert_self_contained(page)
    markup = _parse(page)
    for key in (
        "source",
        "run",
        "cube",
        "config",
        "records",
        "flags",
        "explorer",
        "plot-antenna",
        "plot-visibility",
        "plot-heatmap",
        "plot-frequency",
    ):
        assert markup.sections[key] == "shown", key
    # result_only states why it draws neither, and draws nothing in their place.
    assert markup.sections["observability"] == "omitted"
    assert markup.sections["sky"] == "omitted"
    assert view.section("observability").roots == ()

    identity = markup.tables["identity"]
    assert identity["scientific_sha256"] == result.scientific_sha256
    assert identity["provenance_sha256"] == result.provenance_sha256
    assert identity["radiosim_version (producer)"] == result.radiosim_version
    backend = markup.tables["backend"]
    assert backend["actual_backend"] == result.backend_snapshot["actual_backend"]
    assert backend["result_dtype"] == result.visibilities.dtype.name
    assert markup.tables["solver"]["solver"] == result.solver_snapshot["solver"]
    cube = markup.tables["cube"]
    assert cube["shape (time, baseline, channel, correlation)"] == str(
        list(result.visibilities.shape)
    )
    assert cube["lowest channel (Hz)"] == repr(float(result.frequencies_hz[0]))
    assert cube["highest channel (Hz)"] == repr(float(result.frequencies_hz[-1]))
    assert cube["first time (MJD UTC)"] == repr(float(result.time_grid.to_mjd()[0]))
    assert cube["correlations"] == str(list(result.correlations)).replace("'", '"')

    flags = np.asarray(result.flags, dtype=bool)
    nan = np.isnan(result.visibilities.real) | np.isnan(result.visibilities.imag)
    for index, label in enumerate(result.correlations):
        assert markup.tables["flags"][label] == (
            f"flagged {int(flags[..., index].sum())} of {flags[..., 0].size}; "
            f"NaN {int(nan[..., index].sum())}; "
            f"zero weight {int((result.weights[..., index] == 0).sum())}"
        )

    embedded = _explorer_cube(view)
    for index in range(4):
        values = result.visibilities[..., index]
        np.testing.assert_array_equal(embedded[f"re{index}"], values.real.ravel())
        np.testing.assert_array_equal(embedded[f"im{index}"], values.imag.ravel())
        np.testing.assert_array_equal(
            embedded[f"fl{index}"], flags[..., index].astype(np.int8).ravel()
        )


def test_the_noise_record_is_shown_with_the_result_values(saved) -> None:
    path = saved("noisy")
    result = load_result_hdf5(path)
    summary = result.to_summary_snapshot()["noise"]
    table = _parse(render_result_view(build_result_view(path, context="result_only")))
    noise = table.tables["noise"]
    assert noise["seed"] == str(summary["seed"])
    assert noise["generator"] == summary["generator"]
    assert noise["model"] == summary["model"]
    assert noise["sigma_minimum_jy"] == repr(summary["sigma_minimum_jy"])
    assert noise["sigma_maximum_jy"] == repr(summary["sigma_maximum_jy"])
    assert (
        noise["noiseless_scientific_sha256"] == (summary["noiseless_scientific_sha256"])
    )


def test_a_result_without_noise_says_so(saved) -> None:
    page = render_result_view(build_result_view(saved("point"), context="result_only"))
    assert "noise" not in _parse(page).tables
    assert "No thermal noise record: the run added no noise." in page


def test_the_mmode_gate_record_is_shown_with_the_result_values(saved) -> None:
    path = saved("mmode")
    result = load_result_hdf5(path)
    gate = dict(result.solver_snapshot["direct_gate"])
    table = _parse(
        render_result_view(build_result_view(path, context="result_only"))
    ).tables["gate"]
    for key in ("pass", "deficit_tolerance", "deficit_max_jy", "truncation_lmax"):
        assert table[key] == _shown(gate[key]), key


def test_single_feed_impossible_products_are_listed(saved) -> None:
    path = saved("polarized_single_feed")
    result = load_result_hdf5(path)
    markup = _parse(render_result_view(build_result_view(path, context="result_only")))
    flagged = markup.tables["flagged-baselines"]
    flags = np.asarray(result.flags, dtype=bool)
    pairs = [tuple(pair) for pair in result.selection_snapshot["selected_ids"]]
    expected = {
        f"baseline {pair}": ", ".join(
            label
            for c, label in enumerate(result.correlations)
            if flags[:, b, :, c].all()
        )
        for b, pair in enumerate(pairs)
        if flags[:, b, :, :].all(axis=(0, 1)).any()
    }
    assert expected, "the single-feed fixture must flag a product"
    assert flagged == expected
    assert np.isnan(result.visibilities[flags]).all()


# --- size limits are stated, never silent ---------------------------------------


def test_a_cube_over_the_explorer_limit_is_strided_and_labelled(saved) -> None:
    path = saved("point")
    result = load_result_hdf5(path)
    limits = ViewerLimits(max_explorer_values=12, max_renderer_baselines=1)
    view = build_result_view(path, context="result_only", limits=limits)
    page = render_result_view(view)
    markup = _parse(page)

    assert "data-decimated='true'" in page
    indices = view.explorer_indices
    kept = indices["time"].size * indices["baseline"].size * indices["channel"].size
    assert kept * 4 <= 12
    explorer = markup.tables["explorer"]
    n_time, n_baseline, n_channel, _ = result.visibilities.shape
    assert explorer["embedded complex values"] == str(kept * 4)
    for axis, label, total in (
        ("time", "time samples", n_time),
        ("baseline", "baselines", n_baseline),
        ("channel", "channels", n_channel),
    ):
        assert explorer[label].startswith(f"{indices[axis].size} of {total} (every ")
    embedded = _explorer_cube(view)
    subset = result.visibilities[
        np.ix_(indices["time"], indices["baseline"], indices["channel"])
    ]
    np.testing.assert_array_equal(embedded["re0"], subset[..., 0].real.ravel())

    for key in ("plot-visibility", "plot-heatmap", "plot-frequency"):
        assert markup.sections[key] == "omitted"
        reason = view.section(key).omitted_reason
        assert reason is not None
        assert f"{n_baseline} baselines" in reason
        assert "max_renderer_baselines is 1" in reason
    assert "max_explorer_values <code>12</code>" in page


def test_the_whole_cube_is_embedded_when_it_fits(saved) -> None:
    page = render_result_view(build_result_view(saved("point"), context="result_only"))
    assert "data-decimated" not in page
    assert "The whole cube is embedded; nothing was left out." in page


# --- rebuilt context: observability plan and sky-model plots --------------------


@pytest.mark.parametrize("kind", ["point", "healpix", "hybrid"])
def test_rebuild_inputs_draws_the_plan_and_sky_after_checking_the_config(
    saved, kind: str
) -> None:
    path = saved(kind)
    result = load_result_hdf5(path)
    channel = 0 if result.frequencies_hz.size > 1 else None
    view = build_result_view(
        path, context="rebuild_inputs", observability_channel=channel
    )
    page = render_result_view(view)
    _assert_self_contained(page)
    markup = _parse(page)
    assert markup.sections["observability"] == "shown"
    assert markup.sections["sky"] == "shown"
    assert markup.tables["observability"]["frequency (Hz)"] == repr(
        float(result.frequencies_hz[0])
    )
    images = [value for tag, _name, value in markup.references if tag == "img"]
    assert images and all(
        value.startswith("data:image/png;base64,") for value in images
    )
    sky = markup.tables["sky"]
    if kind in ("point", "hybrid"):
        assert "point sources" in sky
    if kind in ("healpix", "hybrid"):
        assert "HEALPix nside" in sky


def test_a_multichannel_plan_without_a_channel_is_omitted_with_the_reason(
    saved,
) -> None:
    view = build_result_view(saved("point"), context="rebuild_inputs")
    reason = view.section("observability").omitted_reason
    assert reason is not None
    assert "--observability-channel" in reason
    assert view.section("sky").omitted_reason is None


def test_a_changed_input_file_stops_the_rebuild(tmp_path: Path) -> None:
    path = _save(tmp_path / "run", "point")
    antenna_file = tmp_path / "run" / "antennas.txt"
    antenna_file.write_text(antenna_file.read_text().replace("14.0", "12.0"))
    view = build_result_view(path, context="rebuild_inputs", observability_channel=0)
    for key in ("observability", "sky"):
        reason = view.section(key).omitted_reason
        assert reason is not None
        assert "resolves to a different instrument" in reason


def test_the_footprint_step_is_passed_to_the_planner_and_stated(saved) -> None:
    import inspect

    path = saved("point")
    stated = _parse(
        render_result_view(
            build_result_view(
                path,
                context="rebuild_inputs",
                observability_channel=0,
                observability_footprint_step_seconds=1.0,
            )
        )
    ).tables["observability"]
    assert stated["footprint step (s)"] == "1.0"
    default = (
        inspect.signature(Simulator.plan_observability)
        .parameters["footprint_step_seconds"]
        .default
    )
    defaulted = _parse(
        render_result_view(
            build_result_view(path, context="rebuild_inputs", observability_channel=0)
        )
    ).tables["observability"]
    assert defaulted["footprint step (s)"] == (
        f"{default!r} (the plot_observability default)"
    )
    with pytest.raises(ResultViewerContextError, match="rebuild_inputs"):
        build_result_view(
            path, context="result_only", observability_footprint_step_seconds=60.0
        )
    with pytest.raises(ResultViewerContextError, match="positive finite"):
        build_result_view(
            path,
            context="rebuild_inputs",
            observability_footprint_step_seconds=0.0,
        )


def test_the_observability_channel_is_refused_under_result_only(saved) -> None:
    with pytest.raises(ResultViewerContextError, match="rebuild_inputs"):
        build_result_view(
            saved("point"), context="result_only", observability_channel=0
        )
    with pytest.raises(ResultViewerContextError, match="out of range"):
        build_result_view(
            saved("point"), context="rebuild_inputs", observability_channel=3
        )
    with pytest.raises(ResultViewerContextError, match="context must be"):
        build_result_view(saved("point"), context="everything")  # type: ignore[arg-type]


# --- staged run directories: read, never written --------------------------------


def _staged_run(tmp_path: Path, result_format: str = "hdf5") -> Path:
    from radiosim.cli.main import cli

    mapping = valid_config_mapping(tmp_path, obs_time=_TIME, frequency=_FREQUENCY)
    mapping["workflow"].update({"save_results": True, "result_format": result_format})
    config = write_config_yaml(tmp_path, mapping)
    outcome = CliRunner().invoke(cli, ["--config", str(config)])
    assert outcome.exit_code == 0, outcome.output
    return tmp_path / "output" / "run"


def _tree_digest(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_a_run_directory_is_read_and_never_written(tmp_path: Path) -> None:
    run = _staged_run(tmp_path)
    before = _tree_digest(run)
    source = resolve_viewer_source(run)
    assert source.kind == "run_directory"
    assert source.result_path == run / "visibilities.h5"
    view = build_result_view(run, context="result_only")
    written = write_result_view(view, tmp_path / "page.html")
    page = written.read_text(encoding="utf-8")
    _assert_self_contained(page)
    manifest = _parse(page).tables["manifest"]
    assert set(manifest) == {path for path, _kind, _digest in source.manifest_artifacts}
    with pytest.raises(ResultViewerOutputError, match="inside the run directory"):
        write_result_view(view, run / "page.html")
    assert _tree_digest(run) == before


def test_a_run_saved_in_another_format_is_refused_with_the_reason(
    tmp_path: Path,
) -> None:
    run = _staged_run(tmp_path, result_format="summary_json")
    with pytest.raises(ResultViewerInputError, match="viewer reads only hdf5"):
        resolve_viewer_source(run)


def test_an_altered_run_directory_is_refused(tmp_path: Path) -> None:
    run = _staged_run(tmp_path)
    with (run / "resolved-config.yaml").open("a", encoding="utf-8") as stream:
        stream.write("# edited\n")
    with pytest.raises(ResultViewerInputError, match="manifest verification"):
        resolve_viewer_source(run)


def test_an_existing_page_is_kept_unless_overwrite(saved, tmp_path: Path) -> None:
    view = build_result_view(saved("point"), context="result_only")
    target = write_result_view(view, tmp_path / "page.html")
    with pytest.raises(ResultViewerOutputError, match="already exists"):
        write_result_view(view, target)
    assert write_result_view(view, target, overwrite=True) == target


# --- the command -----------------------------------------------------------------


def test_the_view_command_writes_the_page_and_names_what_it_omitted(
    saved, tmp_path: Path
) -> None:
    from radiosim.cli.main import cli

    target = tmp_path / "page.html"
    outcome = CliRunner().invoke(
        cli,
        ["view", str(saved("point")), "-o", str(target), "--context", "result_only"],
    )
    assert outcome.exit_code == 0, outcome.output
    assert f"Wrote {target.resolve()}" in outcome.output
    assert "Omitted (reasons on the page): Observability plan; Sky model" in (
        outcome.output
    )
    _assert_self_contained(target.read_text(encoding="utf-8"))


def test_the_view_command_requires_the_context(saved, tmp_path: Path) -> None:
    from radiosim.cli.main import cli

    outcome = CliRunner().invoke(
        cli, ["view", str(saved("point")), "-o", str(tmp_path / "page.html")]
    )
    assert outcome.exit_code == 2
    assert "--context" in outcome.output


def test_the_view_command_reports_a_refusal(tmp_path: Path) -> None:
    from radiosim.cli.main import cli

    other = tmp_path / "result.uvfits"
    other.write_bytes(b"")
    outcome = CliRunner().invoke(
        cli,
        [
            "view",
            str(other),
            "-o",
            str(tmp_path / "p.html"),
            "--context",
            "result_only",
        ],
    )
    assert outcome.exit_code == 1
    assert "not a result HDF5 file" in outcome.output


@pytest.mark.slow
@pytest.mark.integration
def test_a_real_mmode_run_shows_its_gate_record(tmp_path: Path) -> None:
    simulator = Simulator.from_mapping(_mmode_real(tmp_path), base_dir=tmp_path)
    simulator.run(progress=False)
    path = simulator.save(tmp_path / "result.h5")
    result = load_result_hdf5(path)
    page = render_result_view(build_result_view(path, context="result_only"))
    _assert_self_contained(page)
    markup = _parse(page)
    gate = dict(result.solver_snapshot["direct_gate"])
    assert markup.tables["gate"]["pass"] == str(gate["pass"])
    assert markup.tables["gate"]["deficit_max_jy"] == repr(
        float(gate["deficit_max_jy"])
    )
    assert markup.tables["gate"]["reference_max_jy"] == repr(
        float(gate["reference_max_jy"])
    )
    assert markup.tables["solver"]["solver"] == "mmode"
    assert markup.tables["solver"]["mmode.lmax"] == str(MMODE_LMAX)
