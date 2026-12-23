"""Assemble the builder's single static HTML file.

The page is one file: the stylesheet, the two scripts (``core.js``, the
document model and YAML reader/writer the tests also run, and ``ui.js``, the
form) and the form spec compiled from the config models are inlined.  A
Content-Security-Policy meta tag allows inline script and style only, so the
browser itself refuses any network request the page might make.
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

from radiosim.visualization.config_builder.spec import build_spec
from radiosim.visualization.config_builder.yaml_tree import document_tree

_ASSETS = "radiosim.visualization.config_builder"


def asset_text(name: str) -> str:
    """The text of one of the page's asset files."""
    return resources.files(_ASSETS).joinpath("assets", name).read_text(encoding="utf-8")


def asset_path(name: str) -> Path:
    """The path of one of the page's asset files (for running ``core.js``)."""
    with resources.as_file(resources.files(_ASSETS).joinpath("assets", name)) as path:
        return Path(path)


def _script_json(value: Any) -> str:
    """JSON safe inside a ``<script>`` element (no ``</`` and no ``<!--``)."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text.replace("</", "<\\/").replace("<!--", "<\\!--")


def _inline(text: str, closing: str) -> str:
    if closing in text.lower():
        raise ValueError(f"an inlined asset contains {closing!r}")
    return text


def render_page(
    *,
    document_text: str | None = None,
    document_label: str | None = None,
    spec: dict[str, Any] | None = None,
) -> str:
    """The builder page as one HTML string.

    ``document_text``, if given, is a YAML document read by RadioSim's own
    loader (:func:`.yaml_tree.document_tree`) and opened in the page.
    """
    compiled = build_spec() if spec is None else spec
    embedded: dict[str, Any] | None = None
    if document_text is not None:
        embedded = {
            "tree": document_tree(document_text),
            "label": document_label or "the loaded document",
        }
    template = asset_text("page.html.in")
    replacements = {
        "__STYLE__": _inline(asset_text("style.css"), "</style"),
        "__SPEC__": _script_json(compiled),
        "__DOCUMENT__": _script_json(embedded),
        "__CORE__": _inline(asset_text("core.js"), "</script"),
        "__UI__": _inline(asset_text("ui.js"), "</script"),
    }
    page = template
    for marker, value in replacements.items():
        if page.count(marker) != 1:
            raise ValueError(f"page template must contain {marker} once")
        page = page.replace(marker, value)
    return page


def write_page(
    output: str | Path,
    *,
    document: str | Path | None = None,
) -> Path:
    """Write the builder page to ``output`` and return its path.

    ``document`` is an existing YAML document to open in the page.
    """
    target = Path(output)
    text = None
    label = None
    if document is not None:
        source = Path(document)
        text = source.read_text(encoding="utf-8")
        label = source.name
    page = render_page(document_text=text, document_label=label)
    _ = target.write_text(page, encoding="utf-8")
    return target


__all__ = ["asset_path", "asset_text", "render_page", "write_page"]
