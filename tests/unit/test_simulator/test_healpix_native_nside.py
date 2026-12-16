"""A HEALPix run uses its maps' own NSIDE unless the document requests one.

Before this rule the Simulator handed ``prepare_sky_model`` a hard-coded
``nside=64`` whenever no source wrote one, so every ``pyradiosky_file`` /
``skyh5_multifile`` map at another NSIDE -- loaders that have no ``nside``
option -- failed after loading with "requested nside=64", a value the user
never wrote, and the ``gsm2008`` family (which loads at 32 by default) failed
the same way.

Oracles.  The maps are written here with pyradiosky at a chosen NSIDE, so the
expected NSIDE and pixel values are the file's own (an independent library's
output), not anything RadioSim computes; the diffuse oracle is the loader's own
documented default NSIDE and its own output at that NSIDE.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from radiosim.api import Simulator
from radiosim.cli.main import cli
from radiosim.core.healpix_nside import (
    DEFAULT_MATERIALIZATION_NSIDE,
    HealpixNsideConflictError,
    NsideInput,
    decide_healpix_nside,
)
from radiosim.core.precision import PrecisionConfig
from radiosim.io.config_resolution import ConfigSemanticError
from tests.fixtures.configs import valid_config_mapping, visibility_section

FREQUENCIES_HZ = (100e6, 101e6)


def _intensity_k(nside: int, frequency_hz: float) -> np.ndarray:
    npix = hp.nside2npix(nside)
    return (10.0 + np.arange(npix, dtype=np.float64) / npix) * (frequency_hz / 1e8)


def _write_skyh5(path: Path, nside: int, frequencies_hz: tuple[float, ...]) -> None:
    from pyradiosky import SkyModel as PyRadioSkyModel

    npix = hp.nside2npix(nside)
    stokes = np.zeros((4, len(frequencies_hz), npix), dtype=np.float64)
    for index, frequency in enumerate(frequencies_hz):
        stokes[0, index] = _intensity_k(nside, frequency)
    PyRadioSkyModel(
        component_type="healpix",
        nside=nside,
        hpx_order="ring",
        hpx_inds=np.arange(npix),
        spectral_type="full",
        freq_array=np.asarray(frequencies_hz) * u.Hz,
        stokes=stokes * u.K,
        frame="icrs",
    ).write_skyh5(str(path), clobber=True)


def _mapping(
    tmp_path: Path,
    sources: list[dict[str, Any]],
    *,
    sky_representation: str = "healpix_map",
    executor: str | None = None,
) -> dict[str, Any]:
    # Several tests combine a full-sky file with another source; the file
    # declares no monopole convention, so the combination is allowed
    # explicitly rather than refused for that unrelated reason.
    overrides: dict[str, Any] = {}
    if executor is not None:
        overrides["execution"] = {"sky_loading": {"executor": executor}}
    return valid_config_mapping(
        tmp_path,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": list(FREQUENCIES_HZ),
            "channel_widths_hz": [1e6, 1e6],
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        baseline_selection={"correlations": "auto"},
        sky_model={"sources": sources, "mixed_model_policy": "allow"},
        visibility=visibility_section(sky_representation),
        **overrides,
    )


# --------------------------------------------------------------------------- #
# (a) a file's native NSIDE is used, unchanged
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("nside", [16, 128])
def test_pyradiosky_file_runs_at_its_native_nside(tmp_path: Path, nside: int) -> None:
    path = tmp_path / "sky.skyh5"
    _write_skyh5(path, nside, FREQUENCIES_HZ)
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, [{"kind": "pyradiosky_file", "filename": str(path)}]),
        base_dir=tmp_path,
    )

    result = simulator.run(progress=False)

    healpix = simulator._sky_model.healpix
    assert healpix is not None
    assert healpix.nside == nside
    assert healpix.ordering == "ring"
    maps = np.asarray(healpix.maps, dtype=np.float64)
    assert maps.shape == (len(FREQUENCIES_HZ), hp.nside2npix(nside))
    for index, frequency in enumerate(FREQUENCIES_HZ):
        np.testing.assert_allclose(
            maps[index], _intensity_k(nside, frequency), rtol=1e-6, atol=0.0
        )
    assert np.all(np.isfinite(result.visibilities))
    assert np.any(result.visibilities != 0.0)


def test_skyh5_multifile_runs_at_its_native_nside(tmp_path: Path) -> None:
    nside = 32
    filenames = []
    for frequency in FREQUENCIES_HZ:
        path = tmp_path / f"cube_{int(frequency)}.skyh5"
        _write_skyh5(path, nside, (frequency,))
        filenames.append(str(path))
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, [{"kind": "skyh5_multifile", "filenames": filenames}]),
        base_dir=tmp_path,
    )

    result = simulator.run(progress=False)

    healpix = simulator._sky_model.healpix
    assert healpix is not None
    assert healpix.nside == nside
    maps = np.asarray(healpix.maps, dtype=np.float64)
    for index, frequency in enumerate(FREQUENCIES_HZ):
        np.testing.assert_allclose(
            maps[index], _intensity_k(nside, frequency), rtol=1e-6, atol=0.0
        )
    assert np.all(np.isfinite(result.visibilities))


def test_hybrid_run_keeps_the_file_nside(tmp_path: Path) -> None:
    path = tmp_path / "sky.skyh5"
    _write_skyh5(path, 16, FREQUENCIES_HZ)
    simulator = Simulator.from_mapping(
        _mapping(
            tmp_path,
            [
                {"kind": "pyradiosky_file", "filename": str(path)},
                {
                    "kind": "test_sources",
                    "representation": "point_sources",
                    "num_sources": 1,
                    "seed": 3,
                },
            ],
            sky_representation="hybrid",
        ),
        base_dir=tmp_path,
    )

    simulator.setup()

    assert simulator._sky_model.healpix is not None
    assert simulator._sky_model.healpix.nside == 16


# --------------------------------------------------------------------------- #
# (b) a diffuse alias with no nside loads at its own default, not at 64
# --------------------------------------------------------------------------- #


class _FakeDiffuseModel:
    """pygdsm stand-in: ``generate`` returns a deterministic NSIDE-64 map."""

    def __init__(self, **_kwargs: object) -> None:
        pass

    def generate(self, frequency_hz: float) -> np.ndarray:
        npix = hp.nside2npix(64)
        return np.linspace(1.0, 2.0, npix) * (frequency_hz / 1e8)


@pytest.fixture
def offline_diffuse(monkeypatch: pytest.MonkeyPatch) -> None:
    from radiosim.core.sky.loaders import diffuse as diffuse_module

    monkeypatch.setattr(
        diffuse_module,
        "_resolve_model_class",
        lambda _path: _FakeDiffuseModel,
    )
    monkeypatch.setattr(diffuse_module, "require_service", lambda *a, **k: None)
    # The stand-in reads no data file, so an offline run must not look for one.
    monkeypatch.setattr(
        diffuse_module, "_offline_pygdsm_note", lambda _model: "offline: stand-in"
    )


def _direct_diffuse(nside: int):
    from radiosim.core.sky.loaders.diffuse import load_diffuse_sky

    return load_diffuse_sky(
        output_frame="icrs",
        model="gsm2008",
        nside=nside,
        frequencies=np.asarray(FREQUENCIES_HZ),
        precision=PrecisionConfig.double(),
    )


@pytest.mark.usefixtures("offline_diffuse")
def test_diffuse_alias_without_nside_runs_at_its_default_32(tmp_path: Path) -> None:
    import inspect

    from radiosim.core.sky.loaders.diffuse import load_diffuse_sky

    documented_default = inspect.signature(load_diffuse_sky).parameters["nside"].default
    assert documented_default == 32
    simulator = Simulator.from_mapping(
        _mapping(
            tmp_path,
            [{"kind": "gsm2008", "options": {"output_frame": "icrs"}}],
            executor="thread",
        ),
        base_dir=tmp_path,
    )

    simulator.setup()

    healpix = simulator._sky_model.healpix
    assert healpix is not None
    assert healpix.nside == documented_default
    expected = _direct_diffuse(documented_default).healpix
    assert expected is not None
    np.testing.assert_array_equal(healpix.maps, expected.maps)


# --------------------------------------------------------------------------- #
# (c) inputs at different NSIDEs and no request: typed, actionable error
# --------------------------------------------------------------------------- #


def test_two_files_at_different_native_nsides_fail_naming_both(tmp_path: Path) -> None:
    low = tmp_path / "low.skyh5"
    high = tmp_path / "high.skyh5"
    _write_skyh5(low, 16, FREQUENCIES_HZ)
    _write_skyh5(high, 32, FREQUENCIES_HZ)
    simulator = Simulator.from_mapping(
        _mapping(
            tmp_path,
            [
                {"kind": "pyradiosky_file", "filename": str(low)},
                {"kind": "pyradiosky_file", "filename": str(high)},
            ],
        ),
        base_dir=tmp_path,
    )

    with pytest.raises(HealpixNsideConflictError) as caught:
        simulator.setup()

    message = str(caught.value)
    assert "sky_model.sources[0] (pyradiosky_file) at its native NSIDE 16" in message
    assert "sky_model.sources[1] (pyradiosky_file) at its native NSIDE 32" in message
    assert "none is requested" in message
    assert "nside=64" not in message
    assert "regrid" in message


@pytest.mark.usefixtures("offline_diffuse")
def test_file_and_diffuse_alias_conflict_names_the_key_to_set(tmp_path: Path) -> None:
    path = tmp_path / "sky.skyh5"
    _write_skyh5(path, 16, FREQUENCIES_HZ)
    simulator = Simulator.from_mapping(
        _mapping(
            tmp_path,
            [
                {"kind": "pyradiosky_file", "filename": str(path)},
                {"kind": "gsm2008", "options": {"output_frame": "icrs"}},
            ],
            executor="thread",
        ),
        base_dir=tmp_path,
    )

    with pytest.raises(HealpixNsideConflictError) as caught:
        simulator.setup()

    message = str(caught.value)
    assert "native NSIDE 16" in message
    assert "NSIDE 32 (the default of sky_model.sources[1].options.nside" in message
    assert "Set sky_model.sources[1].options.nside to 16" in message


@pytest.mark.usefixtures("offline_diffuse")
def test_matching_nside_option_resolves_the_conflict(tmp_path: Path) -> None:
    path = tmp_path / "sky.skyh5"
    _write_skyh5(path, 16, FREQUENCIES_HZ)
    simulator = Simulator.from_mapping(
        _mapping(
            tmp_path,
            [
                {"kind": "pyradiosky_file", "filename": str(path)},
                {"kind": "gsm2008", "options": {"nside": 16, "output_frame": "icrs"}},
            ],
            executor="thread",
        ),
        base_dir=tmp_path,
    )

    simulator.setup()

    assert simulator._sky_model.healpix is not None
    assert simulator._sky_model.healpix.nside == 16


def test_statically_known_conflict_is_reported_by_validate(tmp_path: Path) -> None:
    # gsm2008 loads at 32 and diffuse_sky at 64 when neither writes nside: the
    # document alone fixes both NSIDEs, so validation rejects it before any
    # loader runs.
    mapping = _mapping(
        tmp_path,
        [
            {"kind": "gsm2008", "options": {"output_frame": "icrs"}},
            {"kind": "diffuse_sky", "output_frame": "icrs"},
        ],
    )
    with pytest.raises(ConfigSemanticError) as caught:
        Simulator.from_mapping(mapping, base_dir=tmp_path)
    message = str(caught.value)
    assert "healpix_nside_conflict" in repr(caught.value.issues) or (
        "different NSIDEs" in message
    )
    assert "sky_model.sources[0].options.nside" in message
    assert "sky_model.sources[1].nside" in message

    config_path = tmp_path / "conflict.yaml"
    config_path.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")
    outcome = CliRunner().invoke(cli, ["validate", str(config_path)])
    assert outcome.exit_code != 0
    assert "different NSIDEs" in outcome.output


def test_conflicting_explicit_requests_are_reported_by_validate(tmp_path: Path) -> None:
    mapping = _mapping(
        tmp_path,
        [
            {"kind": "gsm2008", "options": {"nside": 16, "output_frame": "icrs"}},
            {"kind": "pysm3", "nside": 32, "output_frame": "icrs"},
        ],
    )
    with pytest.raises(ConfigSemanticError, match="Conflicting HEALPix NSIDE"):
        Simulator.from_mapping(mapping, base_dir=tmp_path)


def test_explicit_request_against_a_file_names_the_request_key(tmp_path: Path) -> None:
    path = tmp_path / "sky.skyh5"
    _write_skyh5(path, 16, FREQUENCIES_HZ)
    simulator = Simulator.from_mapping(
        _mapping(
            tmp_path,
            [
                {"kind": "pyradiosky_file", "filename": str(path)},
                {
                    "kind": "test_sources",
                    "representation": "healpix_map",
                    "nside": 8,
                    "num_sources": 1,
                    "seed": 2,
                },
            ],
        ),
        base_dir=tmp_path,
    )

    with pytest.raises(HealpixNsideConflictError) as caught:
        simulator.setup()

    message = str(caught.value)
    assert "sky_model.sources[1].nside requests HEALPix NSIDE 8" in message
    assert "native NSIDE 16" in message
    assert "Set sky_model.sources[1].nside to 16" in message


# --------------------------------------------------------------------------- #
# (d) an explicit request is honoured exactly as before
# --------------------------------------------------------------------------- #


@pytest.mark.usefixtures("offline_diffuse")
def test_explicit_diffuse_request_loads_exactly_at_the_request(tmp_path: Path) -> None:
    simulator = Simulator.from_mapping(
        _mapping(
            tmp_path,
            [{"kind": "gsm2008", "options": {"nside": 16, "output_frame": "icrs"}}],
            executor="thread",
        ),
        base_dir=tmp_path,
    )

    simulator.setup()

    healpix = simulator._sky_model.healpix
    assert healpix is not None
    assert healpix.nside == 16
    # The loader's own resampling of the NSIDE-64 source map to the request,
    # with nothing added or changed afterwards: rotated Galactic -> ICRS at the
    # source's NSIDE (each ICRS pixel centre carried into Galactic by astropy's
    # own frame transform, the map read there bilinearly), then averaged down.
    from astropy.coordinates import SkyCoord

    theta, phi = hp.pix2ang(64, np.arange(hp.nside2npix(64)))
    galactic = SkyCoord(
        ra=phi, dec=np.pi / 2 - theta, unit="rad", frame="icrs"
    ).galactic
    for index, frequency in enumerate(FREQUENCIES_HZ):
        source_map = _FakeDiffuseModel().generate(frequency)
        rotated = hp.get_interp_val(
            source_map, np.pi / 2 - galactic.b.rad, galactic.l.rad
        )
        expected = hp.ud_grade(rotated, nside_out=16, order_in="RING", order_out="RING")
        np.testing.assert_allclose(
            np.asarray(healpix.maps[index], dtype=np.float64),
            expected,
            rtol=1e-6,  # float32 map storage under the standard preset
            atol=0.0,
        )


def test_explicit_request_matching_the_file_is_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "sky.skyh5"
    _write_skyh5(path, 8, FREQUENCIES_HZ)
    simulator = Simulator.from_mapping(
        _mapping(
            tmp_path,
            [
                {"kind": "pyradiosky_file", "filename": str(path)},
                {
                    "kind": "test_sources",
                    "representation": "healpix_map",
                    "nside": 8,
                    "num_sources": 1,
                    "seed": 2,
                },
            ],
        ),
        base_dir=tmp_path,
    )

    simulator.setup()

    assert simulator._sky_model.healpix is not None
    assert simulator._sky_model.healpix.nside == 8


# --------------------------------------------------------------------------- #
# The rule itself
# --------------------------------------------------------------------------- #


def _input(nside: int, option_path: str | None, origin: str) -> NsideInput:
    return NsideInput(f"src({nside})", nside, option_path, origin)  # type: ignore[arg-type]


def test_rule_point_only_sky_uses_the_documented_default() -> None:
    decision = decide_healpix_nside(
        sky_representation="healpix_map", requests=(), inputs=()
    )
    assert decision.nside == DEFAULT_MATERIALIZATION_NSIDE == 64
    assert decision.origin == "default"


def test_rule_point_sources_mode_never_conflicts() -> None:
    decision = decide_healpix_nside(
        sky_representation="point_sources",
        requests=(),
        inputs=(_input(16, None, "native"), _input(32, None, "native")),
    )
    assert decision.nside in {16, 32}


def test_rule_hybrid_ignores_a_request_against_inputs_as_before() -> None:
    decision = decide_healpix_nside(
        sky_representation="hybrid",
        requests=(_input(8, "sky_model.sources[0].nside", "requested"),),
        inputs=(_input(16, None, "native"),),
    )
    assert decision.nside == 8
