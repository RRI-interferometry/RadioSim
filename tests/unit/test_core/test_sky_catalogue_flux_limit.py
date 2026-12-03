"""``flux_limit`` is required, with no default, on every catalogue load (row 74).

The registry's ``default_flux_limit`` is gone (nothing read it but the
factory-built loaders' signatures, and the MALS DR2 value 0.001 was never
used); a load without a limit is refused before any request, naming the
column the cut applies to, its frequency and, where measured, the faintest
value the catalogue lists.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.loaders.vizier import racs as racs_module
from radiosim.core.sky.registry import (
    VIZIER_POINT_CATALOGS,
    VizierCatalogEntry,
    loader_registry,
)
from tests.support.catalogue_conventions import former_flux, former_selection, stated

VIZIER_HOST = "vizier.example.invalid"
PRECISION = PrecisionConfig.standard()


@pytest.fixture
def no_request(monkeypatch):
    def refuse(**_kwargs: Any) -> None:
        raise AssertionError("a request was made")

    monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", refuse)
    monkeypatch.setattr(racs_module, "require_service", refuse)


@pytest.mark.parametrize("key", sorted(VIZIER_POINT_CATALOGS))
def test_a_vizier_load_without_flux_limit_is_refused_before_any_request(
    key, no_request
):
    """The parent loaded with 1.0 Jy, or the registry's default_flux_limit."""
    info = VIZIER_POINT_CATALOGS[key]
    column = former_flux(key).column
    freq = info.resolve_freq_mhz(former_selection(key))
    with pytest.raises(
        ValueError, match="flux_limit is required, with no default"
    ) as raised:
        vizier_core._load_from_vizier_catalog(
            key,
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            allow_full_catalog=True,
            **stated(key),
            row_selection=former_selection(key),
        )
    message = str(raised.value)
    assert f"on {column} at {freq:g} MHz" in message


@pytest.mark.parametrize("band", ["low", "mid", "high"])
def test_a_racs_load_without_flux_limit_is_refused_before_any_request(band, no_request):
    with pytest.raises(ValueError, match="flux_limit is required, with no default"):
        loader_registry.loader("racs")(
            band,
            precision=PRECISION,
            **stated(f"racs_{band}"),
        )


def test_no_catalogue_loader_has_a_default_flux_limit():
    for name in (
        "gleam",
        "mals",
        "lotss",
        "racs",
        "vlssr",
        "tgss",
        "wenss",
        "sumss",
        "nvss",
        "3c",
        "vlass",
    ):
        loader = loader_registry.loader(name)
        default = inspect.signature(loader).parameters["flux_limit"].default
        assert default is None, name
    assert "default_flux_limit" not in VizierCatalogEntry.model_fields


def test_the_message_names_the_catalogue_depth_where_it_was_measured(no_request):
    """The smallest positive WENSS Speak is 4 mJy/beam (CfA, 2026-12-03)."""
    with pytest.raises(ValueError, match=r"smallest positive Speak is 4 mJy/beam"):
        vizier_core._load_from_vizier_catalog(
            "wenss",
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            row_selection="sources",
            allow_full_catalog=True,
            flux_quantity="peak",
        )
