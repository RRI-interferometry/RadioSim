"""The written page and the ``radiosim config-builder`` command."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

from click.testing import CliRunner

from radiosim.cli.main import cli
from radiosim.visualization.config_builder.page import asset_text, render_page
from radiosim.visualization.config_builder.yaml_tree import document_tree

from .conftest import REPO

_ASSETS = ("page.html.in", "style.css", "core.js", "ui.js")


def _embedded(page: str, element_id: str) -> object:
    match = re.search(
        rf'<script type="application/json" id="{element_id}">(.*?)</script>',
        page,
        re.S,
    )
    assert match is not None
    return json.loads(match.group(1))


def test_the_page_makes_no_external_request(spec) -> None:
    page = render_page(spec=spec)
    match = re.search(
        r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', page
    )
    assert match is not None
    policy = html.unescape(match.group(1))
    assert "default-src 'none'" in policy
    assert "connect-src" not in policy
    for name in _ASSETS:
        text = asset_text(name)
        assert not re.search(r"https?://", text), name
        assert "fetch(" not in text and "XMLHttpRequest" not in text, name
        assert "localStorage" not in text and "sendBeacon" not in text, name
    assert not re.search(r"<(script|link|img|iframe)[^>]+(src|href)=", page)


def test_the_page_never_calls_a_document_valid() -> None:
    for name in _ASSETS:
        assert not re.search(r"\bvalid\b", asset_text(name), re.I), name


def test_the_page_carries_the_spec_and_no_document(spec) -> None:
    page = render_page(spec=spec)
    assert _embedded(page, "builder-spec") == spec
    assert _embedded(page, "builder-document") is None


def test_command_writes_the_page_with_a_loaded_document(tmp_path: Path) -> None:
    output = tmp_path / "builder.html"
    source = REPO / "configs" / "receptor_circular_example.yaml"
    result = CliRunner().invoke(
        cli, ["config-builder", "--output", str(output), "--load", str(source)]
    )
    assert result.exit_code == 0, result.output
    assert "radiosim validate" in result.output
    page = output.read_text(encoding="utf-8")
    embedded = _embedded(page, "builder-document")
    assert embedded == {
        "tree": document_tree(source.read_text(encoding="utf-8")),
        "label": source.name,
    }


def test_command_refuses_a_document_it_cannot_read(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [1, 2\n", encoding="utf-8")
    result = CliRunner().invoke(
        cli,
        ["config-builder", "--output", str(tmp_path / "x.html"), "--load", str(bad)],
    )
    assert result.exit_code == 1
    assert "could not read" in result.output
    assert not (tmp_path / "x.html").exists()
