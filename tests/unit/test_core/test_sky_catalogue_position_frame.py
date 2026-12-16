"""The frame a VizieR J2000 table's positions are read in (audit finding F30).

VizieR declares ``RAJ2000``/``DEJ2000`` as FK5 (``<COOSYS system="eq_FK5">``)
on every J2000 table RadioSim loads, while the survey papers say J2000 at most.
The parent read them as ICRS without saying so. ``position_frame: fk5 | icrs``
is now required, with no default.

The oracle is the FK5-to-ICRS rotation written out here from the frame bias
of Hilton & Hohenkerk (2004), as three elementary rotations on unit vectors.
"""

from __future__ import annotations

import inspect
import re
from typing import Any

import numpy as np
import pytest
from astropy.table import Table

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS, loader_registry
from radiosim.io.config import parse_sky_source_config
from tests.fixtures.vizier_answers import answer_bytes
from tests.support.catalogue_conventions import former_selection, stated

VIZIER_HOST = "vizier.example.invalid"
PRECISION = PrecisionConfig.double()
J2000_CATALOGS = tuple(k for k in VIZIER_POINT_CATALOGS if k != "3c")
MAS = np.pi / (180.0 * 3600.0 * 1000.0)


def _axis_rotation(angle: float, axis: int) -> np.ndarray:
    """Rotation of the coordinate axes by ``angle`` about ``axis`` (0, 1, 2)."""
    c, s = np.cos(angle), np.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    matrix = np.eye(3)
    matrix[i, i] = matrix[j, j] = c
    matrix[i, j], matrix[j, i] = s, -s
    return matrix


#: v_fk5 = R1(-eta0) R2(xi0) R3(da0) v_icrs with (eta0, xi0, da0) =
#: (-19.9, 9.1, -22.9) mas.
ICRS_TO_FK5 = (
    _axis_rotation(19.9 * MAS, 0)
    @ _axis_rotation(9.1 * MAS, 1)
    @ _axis_rotation(-22.9 * MAS, 2)
)


def _vectors(ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            np.cos(dec_rad) * np.cos(ra_rad),
            np.cos(dec_rad) * np.sin(ra_rad),
            np.sin(dec_rad),
        ],
        axis=-1,
    )


def _basis(ra_rad: np.ndarray, dec_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors to the north and to the east at each position."""
    north = np.stack(
        [
            -np.sin(dec_rad) * np.cos(ra_rad),
            -np.sin(dec_rad) * np.sin(ra_rad),
            np.cos(dec_rad),
        ],
        axis=-1,
    )
    east = np.stack([-np.sin(ra_rad), np.cos(ra_rad), np.zeros_like(ra_rad)], axis=-1)
    return north, east


@pytest.fixture
def served(monkeypatch):
    def install(table: Table) -> None:
        monkeypatch.setattr(
            vizier_core, "_fetch_vizier_catalog", lambda **_kwargs: table
        )

    return install


@pytest.fixture
def no_request(monkeypatch):
    def refuse(**_kwargs: Any) -> None:
        raise AssertionError("a request was made")

    monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", refuse)


def _load(key: str, **options: Any):
    return vizier_core._load_from_vizier_catalog(
        key,
        0.0,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        allow_full_catalog=True,
        **{"row_selection": former_selection(key), **stated(key), **options},
    )


# ---------------------------------------------------------------------------
# Required, with no default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", J2000_CATALOGS)
def test_a_load_without_position_frame_is_refused_before_any_request(key, no_request):
    with pytest.raises(ValueError, match="position_frame is required, with no default"):
        _load(key, position_frame=None)


@pytest.mark.parametrize("key", J2000_CATALOGS)
def test_vizier_declares_the_positions_fk5(key):
    """The recorded answers: the reading ``fk5`` stands for is the server's."""
    text = answer_bytes(key).decode()
    assert re.findall(r"<COOSYS ([^>]*)/>", text) == [
        'ID="J2000" system="eq_FK5" equinox="J2000"'
    ]
    entry = VIZIER_POINT_CATALOGS[key]
    for column in (entry.ra_col, entry.dec_col):
        assert re.search(rf'<FIELD name="{column}"[^>]* ref="J2000"', text)


def test_position_frame_is_refused_where_there_is_one_reading(no_request):
    with pytest.raises(ValueError, match=r"one reading \(fk4\)"):
        _load("3c", position_frame="fk5")


def test_an_unknown_frame_is_refused(no_request):
    with pytest.raises(ValueError, match="position_frame must be one of"):
        _load("sumss", position_frame="galactic")


@pytest.mark.parametrize("kind", ["gleam", "mals", "lotss", "nvss", "3c"])
def test_each_loader_offers_the_option_where_it_applies(kind):
    applies = kind != "3c"
    parameters = inspect.signature(loader_registry.loader(kind)).parameters
    assert ("position_frame" in parameters) is applies
    fields = loader_registry.definition(kind).config_fields
    assert ("position_frame" in fields) is applies


# ---------------------------------------------------------------------------
# Both readings
# ---------------------------------------------------------------------------


def _all_sky(n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(30)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    dec[:4] = [89.9999, -89.9999, 89.0, 0.0]
    return rng.uniform(0.0, 360.0, n), dec


def test_icrs_takes_the_printed_positions_as_they_stand(served):
    ra, dec = _all_sky()
    served(Table({"RAJ2000": ra, "DEJ2000": dec, "St": np.full(ra.size, 100.0)}))
    sky = _load("sumss", position_frame="icrs")
    np.testing.assert_allclose(
        np.asarray(sky.point.ra_rad), np.deg2rad(ra), rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        np.asarray(sky.point.dec_rad), np.deg2rad(dec), rtol=0, atol=1e-15
    )
    assert "position_frame=icrs" in sky.provenance.notes


def test_fk5_rotates_the_positions_to_icrs(served):
    ra, dec = _all_sky()
    served(Table({"RAJ2000": ra, "DEJ2000": dec, "St": np.full(ra.size, 100.0)}))
    sky = _load("sumss", position_frame="fk5")
    loaded = _vectors(np.asarray(sky.point.ra_rad), np.asarray(sky.point.dec_rad))
    printed = _vectors(np.deg2rad(ra), np.deg2rad(dec))
    expected = printed @ ICRS_TO_FK5  # the transpose, applied to row vectors
    assert np.abs(loaded - expected).max() < 1e-15
    shift_mas = np.linalg.norm(loaded - printed, axis=1) / MAS
    assert shift_mas.max() < 32.0  # the bound the documentation states
    assert 24.0 < shift_mas.mean() < 26.0
    assert "position_frame=fk5" in sky.provenance.notes


def test_fk5_turns_a_position_angle_with_its_north(served):
    """A major axis keeps its direction on the sky: its tangent vector,
    written in each frame's north and east, is one vector. Near the pole the
    two norths differ by degrees (their poles are 22 mas apart)."""
    ra, dec = _all_sky()
    angle = np.linspace(0.0, 179.0, ra.size)
    served(
        Table(
            {
                "RAJ2000": ra,
                "DEJ2000": dec,
                "St": np.full(ra.size, 100.0),
                "dMajAxis": np.full(ra.size, 60.0),
                "dMinAxis": np.full(ra.size, 20.0),
                "dPA": angle,
            }
        )
    )
    sky = _load("sumss", position_frame="fk5", source_sizes="intrinsic")
    north, east = _basis(np.deg2rad(ra), np.deg2rad(dec))
    chi = np.deg2rad(angle)[:, None]
    expected = (np.cos(chi) * north + np.sin(chi) * east) @ ICRS_TO_FK5
    north, east = _basis(np.asarray(sky.point.ra_rad), np.asarray(sky.point.dec_rad))
    chi = np.deg2rad(np.asarray(sky.point.morphology.pa_deg, dtype=float))[:, None]
    loaded = np.cos(chi) * north + np.sin(chi) * east
    # Within 0.4 arcsec of the pole the angle is conditioned by 1/cos(dec).
    tolerance = 5e-15 / np.cos(np.deg2rad(dec))
    assert np.all(np.abs(loaded - expected).max(axis=1) < tolerance)


# ---------------------------------------------------------------------------
# Rules written in the catalogue's own positions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("frame", ["fk5", "icrs"])
def test_the_wenss_overlap_rows_are_dropped_in_either_frame(served, frame):
    """The 638 main-survey rows the polar survey supplies are named by their
    printed positions (0.01 s, 0.1 arcsec) at Dec +74.5 to +75.8, where 32
    mas is nearly 0.01 s: compared after the rotation, some would load."""
    (main, _polar) = VIZIER_POINT_CATALOGS["wenss"].survey_parts.parts
    listed = np.array(main.superseded_rows, dtype=np.int64)
    assert listed.shape == (638, 3)

    def sexagesimal(value: int, per_second: int) -> str:
        whole, fraction = divmod(int(value), per_second)
        digits = len(str(per_second)) - 1
        minutes, seconds = divmod(whole, 60)
        return (
            f"{minutes // 60:02d} {minutes % 60:02d} "
            f"{seconds:02d}.{fraction:0{digits}d}"
        )

    table = Table(
        {
            "RAJ2000": [
                *(sexagesimal(v, 100) for v in listed[:, 0]),
                "12 00 00.00",
            ],
            "DEJ2000": [
                *("+" + sexagesimal(v, 10) for v in listed[:, 1]),
                "+40 00 00.0",
            ],
            "Sint": np.array([*listed[:, 2], 500], dtype=np.int32),
            "Frame": ["WNH70_001"] * 639,
            "flg1": ["S"] * 639,
        }
    )
    served(table)
    sky = _load("wenss", position_frame=frame, row_selection="sources")
    np.testing.assert_allclose(np.asarray(sky.point.flux), [0.5], rtol=1e-15)


@pytest.mark.parametrize("frame", ["fk5", "icrs"])
def test_the_mals_image_edge_does_not_move_with_the_frame(served, frame):
    """Images are named by their centres in the catalogue's positions, so a
    row 5 mas inside a nearer image's edge is covered, and one 5 mas outside
    is not, although the FK5 reading moves the row by about 20 mas."""
    entry = VIZIER_POINT_CATALOGS["mals_dr1"]
    repeats = entry.resolve_repeat_detections("spw2")
    from radiosim.core.sky.registry import j2000_name_position_deg

    names = list(repeats.image_centres)
    noise = dict(zip(names, repeats.image_noise, strict=True))
    east, _north = repeats.image_semi_axes_arcsec
    # What reading the row as FK5 adds to its ICRS position, in rad.
    moved = 1e-7 if frame == "fk5" else 0.0
    covered = []
    for offset_mas in (-5.0, 5.0):
        ra0, dec0 = j2000_name_position_deg(names[0])
        l_coord = np.deg2rad((east + offset_mas / 1000.0) / 3600.0)
        ra = ra0 + np.degrees(np.arcsin(l_coord / np.cos(np.deg2rad(dec0))))
        # The point at m = 0 on the SIN plane: solve the declination.
        dra = np.deg2rad(ra - ra0)
        dec = np.degrees(np.arctan(np.tan(np.deg2rad(dec0)) * np.cos(dra)))
        ra = ra0 + np.degrees(np.arcsin(l_coord / np.cos(np.deg2rad(dec))))
        # An image whose centre is farther away, quiet enough to lose.
        other = max(names, key=lambda n: noise[n])
        sources = vizier_core._VizierSources(
            ra_rad=np.deg2rad(np.array([ra])) + moved,
            dec_rad=np.deg2rad(np.array([dec])) + moved,
            flux_jy=np.ones(1),
            spectral_index=np.zeros(1),
            ref_freq_hz=np.full(1, 1e9),
            source_name=None,
            source_id=None,
            major_arcsec=None,
            minor_arcsec=None,
            pa_deg=None,
            image=np.array([other]),
            preference=np.ones(1),
            match_radius_arcsec=np.full(1, 6.0),
            extras={
                "catalog_ra_rad": np.deg2rad(np.array([ra])),
                "catalog_dec_rad": np.deg2rad(np.array([dec])),
            },
        )
        kept, _ = vizier_core._keep_one_detection(
            catalog_key="mals_dr1", repeats=repeats, sources=sources
        )
        covered.append(kept.n_sources == 0)
    assert covered == [True, False]


# ---------------------------------------------------------------------------
# YAML
# ---------------------------------------------------------------------------


def _typed(**options: Any) -> dict[str, Any]:
    return {
        "kind": "gleam",
        "vizier_host": VIZIER_HOST,
        "flux_limit": 1.0,
        "flux_quantity": "peak",
        "spectral_index": "catalogue",
        "missing_spectral_index": -0.8,
        **options,
    }


def test_yaml_sources_state_the_frame():
    with pytest.raises(ValueError, match="position_frame"):
        parse_sky_source_config(_typed())
    _name, kwargs = parse_sky_source_config(
        _typed(position_frame="fk5")
    ).to_loader_request()
    assert kwargs["position_frame"] == "fk5"
    options = _typed(source_sizes="none", flux_quantity="integrated")
    for name in ("kind", "missing_spectral_index"):
        del options[name]
    options.update(spectral_index="fixed", fixed_spectral_index=-0.7)
    with pytest.raises(ValueError, match="position_frame is required"):
        parse_sky_source_config({"kind": "sumss", "options": options})
    with pytest.raises(ValueError, match="position_frame"):
        parse_sky_source_config(
            {"kind": "sumss", "options": options | {"position_frame": "b1950"}}
        )
    _name, kwargs = parse_sky_source_config(
        {"kind": "sumss", "options": options | {"position_frame": "icrs"}}
    ).to_loader_request()
    assert kwargs["position_frame"] == "icrs"


def test_a_recipe_s_bright_catalogue_states_the_frame():
    bright = _typed()
    for name in ("kind", "flux_limit"):
        del bright[name]
    recipe = {
        "kind": "realistic_foreground",
        "diffuse_kwargs": {
            "output_frame": "icrs",
            "haslam_spectral_index": -2.6,
            "cmb_brightness": "thermodynamic",
        },
        "bright_catalog_flux_min_jy": 0.9,
        "bright_catalog_spectral_index_range": [-2.5, 1.0],
        "bright_catalog_kwargs": bright,
    }
    with pytest.raises(ValueError, match="position_frame is required"):
        parse_sky_source_config(recipe)
    bright["position_frame"] = "fk5"
    _ = parse_sky_source_config(recipe)
