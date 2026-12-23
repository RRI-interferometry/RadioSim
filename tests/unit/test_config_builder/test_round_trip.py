"""The page's own reader and writer, run under node, against ``load_config``.

For every example in ``configs/``: the page reads the same tree as
RadioSim's YAML loader, binds every value into the builder's model, and
writes a document that ``load_config`` resolves to the same runtime inputs.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from radiosim.io.config import ObsTimeConfig, load_config
from radiosim.io.config_resolution import ConfigResolutionError
from radiosim.io.yaml_loader import safe_load
from radiosim.visualization.config_builder.yaml_tree import document_tree, tree_json

from .conftest import CONFIG_EXAMPLES, REPO

#: Scalars whose reading differs between YAML loaders, and layout forms.
READER_CASES = (
    "a: 0x1F\nb: 0b101\nc: 1_000\nd: 010\ne: 1e9\nf: 1.0e+9\ng: -.inf\nh: .NaN\n",
    "a: yes\nb: Off\nc: ~\nd:\ne: null\nf: 'yes'\ng: \"x\\ty\\u00e9\"\nh: 21:25\n",
    "t: 2025-01-01T00:00:00\nu: '2025-01-01T00:00:00'\nv: 2025-01-01\n",
    "list: [1, 2.5, x, 'a, b']\nmap: {k: v, n: 3}\nnested:\n- - 1\n  - 2\n- [3, 4]\n",
    "s:\n  - kind: a  # comment\n    v: 'it''s # not a comment'\n  -\n    kind: b\n",
    "keys:\n  0: zero\n  '1': one\n  x y: two\ndup: 1\ndup: 2\n",
    "---\nseq_at_key_indent:\n- 1\n- 2\nend: true\n...\n",
)

UNSUPPORTED = (
    ("a: &anchor 1\nb: *anchor\n", "anchors, aliases and tags"),
    ("a: |\n  text\n", "block scalars"),
    ("a: !!str 5\n", "anchors, aliases and tags"),
    ("a: plain\n  continued\n", "continued on the next line"),
    ("a: 1\n---\nb: 2\n", "more than one YAML document"),
    ("base: &b {x: 1}\nother:\n  <<: *b\n", "anchors"),
)


def test_reader_matches_the_loader(run_core) -> None:
    texts = [path.read_text(encoding="utf-8") for path in CONFIG_EXAMPLES]
    texts.extend(READER_CASES)
    results = run_core([{"op": "parse", "text": text} for text in texts])
    for text, result in zip(texts, results, strict=True):
        assert "error" not in result, (text, result)
        assert result["tree"] == tree_json(document_tree(text)), text


@pytest.mark.parametrize(("text", "reason"), UNSUPPORTED)
def test_reader_refuses_what_it_cannot_keep(run_core, text: str, reason: str) -> None:
    (result,) = run_core([{"op": "parse", "text": text}])
    assert reason in result["error"]
    assert "radiosim config-builder --load FILE" in result["error"]


def test_the_loader_path_reads_anchors_and_block_scalars() -> None:
    tree = document_tree("a: &x 1\nb: *x\nc: |\n  two\n  lines\n")
    assert tree_json(tree) == {
        "map": [
            [{"tag": "str", "text": "a"}, {"tag": "int", "text": "1"}],
            [{"tag": "str", "text": "b"}, {"tag": "int", "text": "1"}],
            [{"tag": "str", "text": "c"}, {"tag": "str", "text": "two\nlines\n"}],
        ]
    }


def _issues(error: ConfigResolutionError) -> list[tuple[str, str]]:
    return [(issue.path, issue.code) for issue in error.issues]


def _resolve(path: Path) -> Any:
    try:
        return load_config(path)
    except ConfigResolutionError as error:
        return _issues(error)


def test_every_example_round_trips(
    run_core, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts = [path.read_text(encoding="utf-8") for path in CONFIG_EXAMPLES]
    results = run_core([{"op": "roundtrip", "text": text} for text in texts])
    # Same relative layout as the repository, so relative paths resolve alike.
    configs = tmp_path / "configs"
    configs.mkdir()
    (tmp_path / "antenna_layout_examples").symlink_to(REPO / "antenna_layout_examples")
    monkeypatch.chdir(tmp_path)
    resolved_both = 0
    for source, result in zip(CONFIG_EXAMPLES, results, strict=True):
        assert "error" not in result, (source.name, result)
        assert result["unbound"] == [], source.name
        assert result["again"] == result["emitted"], source.name
        original = configs / source.name
        shutil.copyfile(source, original)
        written = configs / f"builder-{source.name}"
        written.write_text(result["emitted"], encoding="utf-8")
        before = _resolve(original)
        after = _resolve(written)
        if isinstance(before, list):
            # The example itself is refused: the written one gets the same
            # refusal (no structure is lost or invented on the way).
            assert after == before, source.name
            continue
        assert not isinstance(after, list), (source.name, after)
        assert after.runtime == before.runtime, source.name
        assert after.workflow == before.workflow, source.name
        assert after.provenance.input_snapshot == before.provenance.input_snapshot
        resolved_both += 1
    assert resolved_both >= 4


def test_a_value_that_fits_no_field_is_kept(run_core) -> None:
    text = (REPO / "configs" / "config.yaml").read_text(encoding="utf-8")
    text = text.replace(
        "  default_diameter_m: 14.0\n",
        "  default_diameter_m: 14.0\n  bogus_key: [1, 2]\n",
    )
    text = text.replace(
        "  exposure_rule: full_cadence\n", "  exposure_rule: half_cadence\n"
    )
    (result,) = run_core([{"op": "roundtrip", "text": text}])
    assert "instrument.bogus_key" in result["unbound"]
    assert "bogus_key: [1, 2]" in result["emitted"]
    assert "exposure_rule: half_cadence" in result["emitted"]
    paths = {problem["path"] for problem in result["problems"]}
    assert "instrument.bogus_key" in paths


def _at(result: dict[str, Any], level: str) -> list[str]:
    return [
        p["message"]
        for p in result["problems"]
        if p["path"] == "obs_time.duration_seconds" and p["level"] == level
    ]


def test_number_spelling_is_checked_as_the_loader_reads_it(run_core) -> None:
    """A number RadioSim's YAML loader reads as text is a note, not a problem:
    Pydantic's lax mode converts it in most number fields (measured here on
    ``obs_time.duration_seconds``), but the page cannot tell which fields
    refuse it.  Text that is no number at all is a problem."""
    text = (REPO / "configs" / "config.yaml").read_text(encoding="utf-8")
    results = run_core(
        [
            {"op": "check_number", "text": text, "number": "1e9"},
            {"op": "check_number", "text": text, "number": "1.0e+9"},
            {"op": "check_number", "text": text, "number": "-5"},
            {"op": "check_number", "text": text, "number": "1.0e9"},
            {"op": "check_number", "text": text, "number": "ten"},
        ]
    )
    as_text, as_float, negative, unsigned, words = results
    assert _at(as_text, "problem") == []
    (message,) = _at(as_text, "note")
    assert "read as text" in message and "1.0e+9" in message
    # Written as typed: the loader reads text, the model converts it.
    assert "duration_seconds: 1e9\n" in as_text["emitted"]
    loaded = safe_load(as_text["emitted"])["obs_time"]
    assert loaded["duration_seconds"] == "1e9"
    assert ObsTimeConfig.model_validate(loaded).duration_seconds == 1.0e9
    # YAML 1.1, as RadioSim's loader reads it: an unsigned exponent is text.
    assert safe_load(unsigned["emitted"])["obs_time"]["duration_seconds"] == "1.0e9"
    assert len(_at(unsigned, "note")) == 1
    assert _at(as_float, "problem") == [] and _at(as_float, "note") == []
    assert "duration_seconds: 1.0e+9\n" in as_float["emitted"]
    assert safe_load(as_float["emitted"])["obs_time"]["duration_seconds"] == 1.0e9
    assert any("greater than 0" in m for m in _at(negative, "problem"))
    assert _at(words, "problem") == ['"ten" is not a number']


def test_an_empty_document_lists_what_is_required(run_core) -> None:
    (result,) = run_core([{"op": "fresh"}])
    paths = {problem["path"] for problem in result["problems"]}
    assert {
        "instrument.source",
        "sky_model.sources",
        "obs_time",
        "obs_frequency",
    } <= paths
    # Nothing is chosen for the user.
    assert "obs_time" not in result["emitted"]
    assert "exposure_rule" not in result["emitted"]
