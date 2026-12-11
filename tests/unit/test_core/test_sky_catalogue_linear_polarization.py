"""NVSS linear polarization loads as stated or not at all (cmp-design-2).

NVSS publishes an integrated linearly polarized flux density (``polFlux``) and
the position angle of its electric vector (``polPA``); the parent never asked
for them and loaded every source with Q = U = 0.
``linear_polarization: catalogue | none`` is now required for NVSS.

The oracle builds Q and U from the electric vector itself: with ``n`` and
``e`` its components to the north and east, ``Q = P (n^2 - e^2)`` and
``U = 2 P n e`` (IAU).
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest
from astropy.coordinates import Angle, SkyCoord
from astropy.table import MaskedColumn, Table
from pydantic import ValidationError

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.registry import (
    VIZIER_POINT_CATALOGS,
    CatalogPolarization,
    loader_registry,
)
from radiosim.io.config import parse_sky_source_config
from tests.support.catalogue_conventions import former_selection, stated

VIZIER_HOST = "vizier.example.invalid"
PRECISION = PrecisionConfig.double()

#: Rows VizieR served for a cone at (150, +2) deg on 2026-11-18
#: (vizier.cfa.harvard.edu): RA, Dec, S1.4, polFlux (mJy), polPA (deg, None
#: where blank). 77 of the cone's 179 rows have a negative polFlux, and every
#: one of them, as the 2 rows at zero, a blank polPA.
NVSS_ROWS = [
    ("10 02 42.97", "+01 59 41.4", 58.7, 5.26, -21.0),
    ("09 58 21.79", "+02 26 01.9", 53.7, 4.36, -25.1),
    ("10 03 39.20", "+01 55 46.4", 50.3, 4.06, 6.4),
    ("09 57 40.88", "+01 51 23.2", 43.2, 4.04, 54.3),
    ("09 59 21.98", "+01 29 02.5", 3.8, 0.0, None),
    ("10 02 29.81", "+02 32 26.1", 8.2, -0.53, None),
    ("10 01 08.99", "+01 32 35.4", 3.2, -0.48, None),
    ("09 59 21.60", "+01 18 01.2", 488.2, 2.73, 75.2),
]


def _table(rows: list[tuple[str, str, float, float | None, float | None]]) -> Table:
    def masked(column: int) -> MaskedColumn:
        values = [row[column] for row in rows]
        return MaskedColumn(
            [0.0 if v is None else v for v in values], mask=[v is None for v in values]
        )

    return Table(
        {
            "RAJ2000": [row[0] for row in rows],
            "DEJ2000": [row[1] for row in rows],
            "S1.4": [row[2] for row in rows],
            "polFlux": masked(3),
            "polPA": masked(4),
        }
    )


@pytest.fixture
def served(monkeypatch):
    asked: list[tuple[str, ...]] = []

    def install(table: Table) -> list[tuple[str, ...]]:
        def fetch(**kwargs: Any) -> Table:
            asked.append(tuple(kwargs["extra_columns"]))
            return table

        monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", fetch)
        return asked

    return install


@pytest.fixture
def no_request(monkeypatch):
    def refuse(**_kwargs: Any) -> None:
        raise AssertionError("a request was made")

    monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", refuse)


def _load(key: str = "nvss", **options: Any):
    return vizier_core._load_from_vizier_catalog(
        key,
        0.0,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        allow_full_catalog=True,
        **{"row_selection": former_selection(key), **stated(key), **options},
    )


def _expected_qu(rows: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    flux = np.array([max(row[3] or 0.0, 0.0) * 1e-3 for row in rows])
    chi = np.deg2rad([row[4] or 0.0 for row in rows])
    north, east = np.cos(chi), np.sin(chi)
    return flux * (north**2 - east**2), 2.0 * flux * north * east


def test_the_choice_is_required_before_any_request(no_request):
    with pytest.raises(
        ValueError, match="linear_polarization is required, with no default"
    ):
        _load(linear_polarization=None)
    with pytest.raises(ValueError, match="linear_polarization must be one of"):
        _load(linear_polarization="half")


@pytest.mark.parametrize("key", [k for k in VIZIER_POINT_CATALOGS if k != "nvss"])
def test_the_choice_is_refused_without_polarization_columns(key, no_request):
    with pytest.raises(ValueError, match="publishes no linear polarization"):
        _load(key, linear_polarization="none")


def test_only_the_nvss_loader_offers_the_option():
    for kind in ("nvss", "sumss", "tgss", "vlssr", "vlass", "lotss", "gleam", "mals"):
        offered = (
            "linear_polarization"
            in inspect.signature(loader_registry.loader(kind)).parameters
        )
        assert offered is (kind == "nvss"), kind
        fields = loader_registry.definition(kind).config_fields
        assert ("linear_polarization" in fields) is (kind == "nvss"), kind


def test_none_asks_for_no_polarization_column_and_loads_none(served):
    asked = served(_table(NVSS_ROWS))
    sky = _load(linear_polarization="none")
    assert asked == [()]
    assert not np.any(sky.point.stokes_q) and not np.any(sky.point.stokes_u)
    assert "linear_polarization=none" in sky.provenance.notes


def test_catalogue_loads_q_and_u_from_the_published_flux_and_angle(served):
    asked = served(_table(NVSS_ROWS))
    sky = _load(linear_polarization="catalogue")
    assert asked == [("polFlux", "polPA")]
    stokes_q, stokes_u = _expected_qu(NVSS_ROWS)
    np.testing.assert_allclose(
        np.asarray(sky.point.stokes_q), stokes_q, rtol=0, atol=1e-18
    )
    np.testing.assert_allclose(
        np.asarray(sky.point.stokes_u), stokes_u, rtol=0, atol=1e-18
    )
    assert not np.any(sky.point.stokes_v)
    detected = sum((row[3] or 0.0) > 0.0 for row in NVSS_ROWS)
    assert 0 < detected < len(NVSS_ROWS)
    notes = sky.provenance.notes
    assert "linear_polarization=catalogue" in notes
    assert (
        f"linear polarization: {detected} of {len(NVSS_ROWS)} rows polarized, "
        f"{len(NVSS_ROWS) - detected} with a zero or negative polFlux and 0 with "
        "none loaded unpolarized, 0 above their Stokes I, angles as measured at "
        "1400 MHz with no rotation measure"
    ) in notes


def test_the_quarter_turns_of_the_electric_vector(served):
    """North: +Q. North-east: +U. East: -Q. North-west: -U (IAU)."""
    rows = [("10 00 00.00", "+02 00 00.0", 10.0, 1.0, a) for a in (0, 45, 90, -45)]
    served(_table(rows))
    sky = _load(linear_polarization="catalogue")
    qu = np.stack([np.asarray(sky.point.stokes_q), np.asarray(sky.point.stokes_u)])
    np.testing.assert_allclose(
        qu, 1e-3 * np.array([[1, 0, -1, 0], [0, 1, 0, -1]]), rtol=0, atol=1e-18
    )


def test_a_blank_polarized_flux_loads_unpolarized_and_is_counted(served):
    served(_table([*NVSS_ROWS[:1], ("10 00 00.00", "+02 00 00.0", 10.0, None, None)]))
    sky = _load(linear_polarization="catalogue")
    assert float(sky.point.stokes_q[1]) == float(sky.point.stokes_u[1]) == 0.0
    assert "1 with none loaded unpolarized" in sky.provenance.notes


def test_a_detection_without_an_angle_is_refused(served):
    served(_table([("10 00 00.00", "+02 00 00.0", 10.0, 1.0, None)]))
    with pytest.raises(ValueError, match="blank polPA.*not read as 0 deg"):
        _load(linear_polarization="catalogue")


def test_a_polarized_flux_above_stokes_i_is_loaded_and_counted(served):
    served(_table([("10 00 00.00", "+02 00 00.0", 2.0, 2.5, 30.0)]))
    sky = _load(linear_polarization="catalogue")
    assert np.hypot(sky.point.stokes_q[0], sky.point.stokes_u[0]) == pytest.approx(
        2.5e-3, rel=1e-15
    )
    assert "1 above their Stokes I" in sky.provenance.notes


def test_fk5_turns_the_electric_vector_with_the_positions(served):
    """The electric vector keeps its direction on the sky: a point 1 deg along
    it, placed in FK5 and read in ICRS, gives the angle from ICRS north. At
    Dec +89.9 the two norths differ by 0.01 deg."""
    rows = [
        ("03 00 00.00", "+89 54 00.0", 10.0, 1.0, 20.0),
        ("15 00 00.00", "-35 00 00.0", 10.0, 1.0, -70.0),
    ]
    served(_table(rows))
    sky = _load(linear_polarization="catalogue", position_frame="fk5")
    start = SkyCoord(
        [row[0] for row in rows],
        [row[1] for row in rows],
        unit=("hourangle", "deg"),
        frame="fk5",
    )
    end = start.directional_offset_by(Angle([20.0, -70.0], "deg"), Angle(1.0, "deg"))
    chi = start.icrs.position_angle(end.icrs).rad
    np.testing.assert_allclose(
        np.asarray(sky.point.stokes_q), 1e-3 * np.cos(2 * chi), rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        np.asarray(sky.point.stokes_u), 1e-3 * np.sin(2 * chi), rtol=0, atol=1e-15
    )
    unturned = 1e-3 * np.cos(2 * np.deg2rad(20.0))
    assert abs(float(sky.point.stokes_q[0]) - unturned) > 1e-8


def test_the_registry_refuses_an_unknown_unit():
    with pytest.raises(ValidationError, match="unknown flux_unit"):
        CatalogPolarization(
            flux_col="P", unit="furlong", angle_col="PA", description="x"
        )


def test_a_yaml_source_states_the_choice():
    options = {
        "vizier_host": VIZIER_HOST,
        "flux_limit": 0.01,
        "flux_quantity": "integrated",
        "position_frame": "icrs",
        "source_sizes": "none",
        "spectral_index": "fixed",
        "fixed_spectral_index": -0.7,
    }
    with pytest.raises(ValueError, match="linear_polarization is required"):
        parse_sky_source_config({"kind": "nvss", "options": options})
    for choice in ("catalogue", "none"):
        config = parse_sky_source_config(
            {"kind": "nvss", "options": options | {"linear_polarization": choice}}
        )
        assert config.to_loader_request()[1]["linear_polarization"] == choice
