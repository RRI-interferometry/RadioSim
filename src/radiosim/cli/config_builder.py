"""``radiosim config-builder``: write the static config builder page."""

from __future__ import annotations

import sys
from pathlib import Path

import click


@click.command("config-builder")
@click.option(
    "-o",
    "--output",
    default="radiosim-config-builder.html",
    show_default=True,
    type=click.Path(dir_okay=False),
    help="Where to write the page (one self-contained HTML file).",
)
@click.option(
    "--load",
    "document",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help=(
        "A YAML document to open in the page. It is read by RadioSim's own "
        "YAML loader, so anchors, tags and block scalars that the page's own "
        "reader refuses are accepted here."
    ),
)
@click.option(
    "--open",
    "open_page",
    is_flag=True,
    default=False,
    help="Open the written page in the default web browser.",
)
def config_builder(output: str, document: str | None, open_page: bool) -> None:
    """Write a page that helps write a RadioSim YAML document.

    The page is generated from the configuration models of this RadioSim
    version, works offline from disk, and sends nothing anywhere. It checks a
    document's structure as you type; the authoritative check stays
    ``radiosim validate`` on the saved file.
    """
    sys.exit(run_config_builder(output=output, document=document, open_page=open_page))


def run_config_builder(*, output: str, document: str | None, open_page: bool) -> int:
    """Write the page; return the process exit status."""
    import yaml

    from radiosim.visualization.config_builder import write_page
    from radiosim.visualization.config_builder.yaml_tree import YamlTreeError

    try:
        path = write_page(output, document=document)
    except (yaml.YAMLError, YamlTreeError) as error:
        click.echo(f"Error: could not read {document}: {error}", err=True)
        return 1
    except (OSError, UnicodeError) as error:
        click.echo(f"Error: could not write the config builder: {error}", err=True)
        return 1
    resolved = Path(path).resolve()
    click.echo(f"Config builder written to {resolved}")
    click.echo(
        "Open it in a web browser; check a saved document with: radiosim validate FILE"
    )
    if open_page:
        import webbrowser

        _ = webbrowser.open(resolved.as_uri())
    return 0


__all__ = ["config_builder", "run_config_builder"]
