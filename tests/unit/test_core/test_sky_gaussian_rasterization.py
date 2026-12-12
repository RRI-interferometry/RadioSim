"""Reject Gaussian-to-pixel conversion while preserving supported sky paths."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    SkyModel,
    create_from_arrays,
    materialize_healpix_model,
    prepare_sky_model,
)
from radiosim.core.sky.combine import healpix as combine_module
from radiosim.core.sky.containers._polarization_materialization import (
    complete_model_native_identity,
)
from radiosim.core.sky.containers.point import TangentPolarizationFrame
from radiosim.core.sky.operations import operations as operations_module
from tests.fixtures.configs import valid_config_mapping

FREQUENCIES_HZ = np.array([150e6])
NSIDE = 8
PRECISION = PrecisionConfig.double().with_overrides(
    sky_model={"healpix_maps": "float64"}
)


def _point_sky(major: float | None = None, minor: float | None = None) -> SkyModel:
    morphology = {}
    if major is not None and minor is not None:
        morphology = {
            "major_arcsec": np.array([0.0, major]),
            "minor_arcsec": np.array([0.0, minor]),
            "pa_deg": np.array([0.0, 35.0]),
        }
    return create_from_arrays(
        ra_rad=np.array([0.5, 2.0]),
        dec_rad=np.array([0.1, -0.2]),
        flux=np.array([1.0, 2.0]),
        spectral_index=np.zeros(2),
        reference_frequency=150e6,
        precision=PRECISION,
        **morphology,
    )


def _diffuse_sky() -> SkyModel:
    return SkyModel(
        healpix=HealpixData(
            maps=np.ones((1, 12 * NSIDE**2)),
            nside=NSIDE,
            frequencies=FREQUENCIES_HZ.copy(),
            coordinate_frame="icrs",
        ),
        reference_frequency=150e6,
        precision=PRECISION,
    )


def _assert_gaussian_rejection(action: Callable[[], object]) -> None:
    with pytest.raises(ValueError) as caught:
        action()
    message = str(caught.value).lower()
    assert "gaussian" in message
    assert "healpix" in message
    assert "hybrid" in message


@pytest.mark.parametrize(
    ("major", "minor"), [(7200.0, 3600.0), (36.0, 0.0), (0.0, 36.0), (1e-12, 0.0)]
)
@pytest.mark.parametrize("clear_other", [True, False])
def test_materialization_rejects_any_extended_axis_in_a_mixed_catalog(
    major: float, minor: float, clear_other: bool
) -> None:
    sky = _point_sky(major, minor)
    _assert_gaussian_rejection(
        lambda: materialize_healpix_model(
            sky,
            nside=NSIDE,
            frequencies=FREQUENCIES_HZ,
            clear_other=clear_other,
        )
    )
    assert sky.point is not None and sky.point.morphology is not None
    np.testing.assert_array_equal(sky.point.morphology.major_arcsec, [0.0, major])
    np.testing.assert_array_equal(sky.point.morphology.minor_arcsec, [0.0, minor])
    assert sky.healpix is None


@pytest.mark.parametrize(
    "route",
    [
        "single",
        "point_combination",
        "point_plus_map",
        "single_hybrid",
        "hybrid_plus_map",
    ],
)
def test_public_preparation_rejects_gaussian_healpix_targets(route: str) -> None:
    gaussian = _point_sky(7200.0, 3600.0)
    models = [gaussian]
    if route == "point_combination":
        models.append(_point_sky())
    elif route == "point_plus_map":
        models.append(_diffuse_sky())
    elif route in {"single_hybrid", "hybrid_plus_map"}:
        diffuse = _diffuse_sky()
        models = [gaussian.replace(healpix=diffuse.healpix)]
        if route == "hybrid_plus_map":
            models.append(diffuse)
    _assert_gaussian_rejection(
        lambda: prepare_sky_model(
            models,
            representation="healpix_map",
            nside=NSIDE,
            frequencies=FREQUENCIES_HZ,
            mixed_model_policy="allow",
        )
    )


def test_materialization_rejects_before_binning_or_creating_scratch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("Gaussian rejection must precede point-to-pixel binning")

    monkeypatch.setattr(operations_module, "point_sources_to_healpix_maps", forbidden)
    scratch = tmp_path / "uncreated-materialization"
    _assert_gaussian_rejection(
        lambda: materialize_healpix_model(
            _point_sky(7200.0, 3600.0),
            nside=NSIDE,
            frequencies=FREQUENCIES_HZ,
            memmap_path=str(scratch),
        )
    )
    assert not scratch.exists()


@pytest.mark.parametrize("hybrid_input", [False, True])
def test_low_level_combination_rejects_before_binning_or_creating_scratch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hybrid_input: bool
) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("Gaussian rejection must precede combination pixel indexing")

    monkeypatch.setattr(combine_module, "_point_source_healpix_indices", forbidden)
    scratch = tmp_path / "uncreated-combination"
    gaussian = _point_sky(7200.0, 3600.0)
    diffuse = _diffuse_sky()
    if hybrid_input:
        gaussian = gaussian.replace(healpix=diffuse.healpix)
    _assert_gaussian_rejection(
        lambda: combine_module.combine_healpix(
            [gaussian, diffuse],
            ref_nside=NSIDE,
            ref_freqs=FREQUENCIES_HZ,
            precision=PRECISION,
            memmap_path=str(scratch),
        )
    )
    assert not scratch.exists()


@pytest.mark.parametrize("route", ["materialize", "combination"])
def test_zero_size_morphology_and_delta_sources_still_convert(route: str) -> None:
    def convert(sky: SkyModel) -> SkyModel:
        if route == "materialize":
            return materialize_healpix_model(
                sky, nside=NSIDE, frequencies=FREQUENCIES_HZ
            )
        return prepare_sky_model(
            [sky, _point_sky()],
            representation="healpix_map",
            nside=NSIDE,
            frequencies=FREQUENCIES_HZ,
            mixed_model_policy="allow",
        )

    explicit_zero = convert(_point_sky(0.0, 0.0))
    delta = convert(_point_sky())
    assert explicit_zero.healpix is not None and delta.healpix is not None
    np.testing.assert_array_equal(explicit_zero.healpix.maps, delta.healpix.maps)
    assert np.any(explicit_zero.healpix.maps != 0)


@pytest.mark.parametrize("already_hybrid", [False, True])
def test_default_mixed_preparation_preserves_gaussians_as_hybrid(
    already_hybrid: bool,
) -> None:
    gaussian = _point_sky(7200.0, 3600.0)
    diffuse = _diffuse_sky()
    first = gaussian.replace(healpix=diffuse.healpix) if already_hybrid else gaussian
    combined = prepare_sky_model([first, diffuse], mixed_model_policy="allow")
    assert combined.point is not None and combined.point.morphology is not None
    assert combined.healpix is not None and diffuse.healpix is not None
    np.testing.assert_array_equal(combined.point.morphology.major_arcsec, [0.0, 7200.0])
    np.testing.assert_array_equal(combined.point.morphology.minor_arcsec, [0.0, 3600.0])
    np.testing.assert_array_equal(combined.point.morphology.pa_deg, [0.0, 35.0])
    np.testing.assert_array_equal(
        combined.healpix.maps, diffuse.healpix.maps * (2 if already_hybrid else 1)
    )


def test_point_only_combination_preserves_gaussian_morphology() -> None:
    combined = prepare_sky_model(
        [_point_sky(7200.0, 3600.0), _point_sky()],
        representation="point_sources",
        mixed_model_policy="allow",
    )
    assert combined.point is not None and combined.point.morphology is not None
    assert combined.healpix is None
    np.testing.assert_array_equal(
        combined.point.morphology.major_arcsec, [0.0, 7200.0, 0.0, 0.0]
    )
    np.testing.assert_array_equal(
        combined.point.morphology.minor_arcsec, [0.0, 3600.0, 0.0, 0.0]
    )
    np.testing.assert_array_equal(
        combined.point.morphology.pa_deg, [0.0, 35.0, 0.0, 0.0]
    )


def test_native_attached_hybrid_preserves_gaussians_and_polarized_maps() -> None:
    diffuse = _diffuse_sky()
    assert diffuse.healpix is not None
    owner = diffuse.healpix.replace(
        q_maps=np.full_like(diffuse.healpix.maps, 0.25),
        u_maps=np.full_like(diffuse.healpix.maps, -0.5),
        v_maps=np.full_like(diffuse.healpix.maps, 0.125),
    )
    hybrid = complete_model_native_identity(
        _point_sky(36.0, 18.0).replace(healpix=owner),
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=TangentPolarizationFrame.canonical("icrs"),
    )
    assert hybrid.healpix is not None
    evidence = hybrid.healpix.polarization_materialization
    assert evidence is not None

    combined = prepare_sky_model([hybrid, diffuse], mixed_model_policy="allow")

    assert combined.point is not None and combined.point.morphology is not None
    np.testing.assert_array_equal(combined.point.morphology.major_arcsec, [0.0, 36.0])
    np.testing.assert_array_equal(combined.point.morphology.minor_arcsec, [0.0, 18.0])
    np.testing.assert_array_equal(combined.point.morphology.pa_deg, [0.0, 35.0])
    assert combined.healpix is not None
    np.testing.assert_array_equal(
        combined.healpix.maps, owner.maps + diffuse.healpix.maps
    )
    for name in ("q_maps", "u_maps", "v_maps"):
        np.testing.assert_array_equal(
            getattr(combined.healpix, name), getattr(owner, name)
        )
    combined.healpix.validate_polarization_materialization(
        brightness_conversion=combined.brightness_conversion
    )
    assert hybrid.healpix.polarization_materialization is evidence
    assert hybrid.point is not None and hybrid.point.morphology is not None
    np.testing.assert_array_equal(hybrid.point.morphology.major_arcsec, [0.0, 36.0])


def test_simulator_lossy_rasterization_opt_in_does_not_allow_gaussian_loss(
    tmp_path: Path,
) -> None:
    catalog = tmp_path / "gaussian.skymodel"
    catalog.write_text(
        "Format = Name, Type, Ra, Dec, I, ReferenceFrequency='150000000', "
        "SpectralIndex, MajorAxis, MinorAxis, Orientation\n"
        "extended, GAUSSIAN, 180deg, -30deg, 2.5, , [-0.7], 7200, 3600, 35\n"
    )
    mapping = valid_config_mapping(
        tmp_path,
        sky_sources=[
            {
                "kind": "bbs",
                "filename": str(catalog),
                "gaussian_shape_frame": "source",
            }
        ],
        visibility={
            "sky_representation": "healpix_map",
            "allow_lossy_point_rasterization": True,
        },
    )
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    _assert_gaussian_rejection(simulator.setup)
    assert simulator.result is None
