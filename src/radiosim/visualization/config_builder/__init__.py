"""The config builder: a static page generated from the config models.

``radiosim config-builder`` writes one self-contained HTML file that helps
write a RadioSim YAML document.  The form is compiled from the Pydantic config
models every time the page is built (:mod:`.spec`), so it cannot drift from
them; the authoritative check of a document stays ``radiosim validate``.
"""

from radiosim.visualization.config_builder.page import render_page, write_page
from radiosim.visualization.config_builder.spec import (
    SPEC_FORMAT,
    BuilderSchemaError,
    build_spec,
    uncovered_fields,
)

__all__ = [
    "SPEC_FORMAT",
    "BuilderSchemaError",
    "build_spec",
    "render_page",
    "uncovered_fields",
    "write_page",
]
