"""General receptor feed pairs: elliptical and non-orthogonal feeds (row 26).

Oracles are written here, independently of the production row formula: a
feed's response row is the canonical ellipse ``(cos eps, i s sin eps)`` at
orientation zero, carried to orientation ``t`` by the matrix product with the
rotation ``[[cos t, sin t], [-sin t, cos t]]`` (production evaluates the trig
expansion directly).  The visibility oracle is the textbook single-baseline
response ``V = g C_p B C_q^H`` with ``g = e_p e_q*`` for a scalar beam.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from radiosim.api import Simulator
from radiosim.backends import get_backend
from radiosim.core.instrument import AntennaId
from radiosim.core.instrument_adapters import SolverInstrumentView
from radiosim.core.jones.receptor import (
    BasisTransformJones,
    ReceptorConfigJones,
    receptor_matrix,
    resolved_basis_transform_matrix,
)
from radiosim.core.receptor import (
    MIN_FEED_PAIR_DETERMINANT,
    DegenerateFeedPairError,
    InvalidReceptorConfigError,
    UnsupportedBasisTransformError,
    UnsupportedFeedGeometryError,
    resolve_receptors,
)
from radiosim.io.receptor_config import ReceptorsConfig
from tests.fixtures.configs import valid_config_mapping
from tests.unit.test_core.test_receptor_resolution import _instrument
from tests.unit.test_core.test_receptor_solver import (
    _solver_components,
    plan_coherency,
)

STOKES = (2.0, 0.3, -0.25, 0.15)


def oracle_row(theta_deg: float, eps_deg: float, sign: int = 1) -> np.ndarray:
    """The canonical ellipse at orientation zero, rotated to ``theta``."""
    eps = math.radians(eps_deg)
    theta = math.radians(theta_deg)
    canonical = np.array([math.cos(eps), 1j * sign * math.sin(eps)])
    rotation = np.array(
        [[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]]
    )
    return canonical @ rotation


def oracle_c(first: tuple[float, float], second: tuple[float, float], sign: int = 1):
    return np.array([oracle_row(*first, sign), oracle_row(*second, sign)])


def pair(
    labels: str,
    first: tuple[float, float],
    second: tuple[float, float],
    handedness: str = "iau",
) -> dict[str, object]:
    return {
        "labels": labels,
        "handedness": handedness,
        "first": {"orientation_deg": first[0], "ellipticity_deg": first[1]},
        "second": {"orientation_deg": second[0], "ellipticity_deg": second[1]},
    }


def _resolved(tmp_path: Path, document: dict[str, object]):
    return resolve_receptors(
        ReceptorsConfig.model_validate(document), _instrument(tmp_path)
    )


def _first_c(receptors) -> np.ndarray:
    from radiosim.core.jones.receptor import resolved_receptor_matrix

    return resolved_receptor_matrix(next(iter(receptors.receptor_by_antenna.values())))


# --- configuration ---------------------------------------------------------------


def test_handedness_and_labels_are_required() -> None:
    for missing in ("handedness", "labels"):
        document = pair("linear", (90.0, 0.0), (0.0, 0.0))
        del document[missing]
        with pytest.raises(ValidationError) as error:
            ReceptorsConfig.model_validate({"default": {"feeds": document}})
        assert missing in str(error.value)


def test_both_ellipse_fields_are_required() -> None:
    document = pair("linear", (90.0, 0.0), (0.0, 0.0))
    del document["first"]["ellipticity_deg"]  # type: ignore[index]
    with pytest.raises(ValidationError, match="ellipticity_deg"):
        ReceptorsConfig.model_validate({"default": {"feeds": document}})


@pytest.mark.parametrize("value", [45.0001, -46.0, math.inf])
def test_ellipticity_outside_plus_minus_45_is_refused(value: float) -> None:
    with pytest.raises(ValidationError):
        ReceptorsConfig.model_validate(
            {"default": {"feeds": pair("linear", (90.0, value), (0.0, 0.0))}}
        )


@pytest.mark.parametrize("field", ["basis", "feed_rotation_deg"])
def test_feeds_cannot_be_mixed_with_the_ideal_form(field: str) -> None:
    value = "linear" if field == "basis" else 0.0
    with pytest.raises(ValidationError, match="either 'feeds' or the ideal"):
        ReceptorsConfig.model_validate(
            {"default": {field: value, "feeds": pair("linear", (90.0, 0), (0.0, 0))}}
        )
    with pytest.raises(ValidationError, match="either 'feeds' or the ideal"):
        ReceptorsConfig.model_validate(
            {
                "overrides": [
                    {
                        "antenna": {"kind": "number", "number": 1},
                        field: value,
                        "feeds": pair("linear", (90.0, 0.0), (0.0, 0.0)),
                    }
                ]
            }
        )


def test_an_absent_pair_is_left_out_of_the_dump_and_a_present_one_is_kept() -> None:
    ideal = ReceptorsConfig.model_validate({"default": {"basis": "circular"}})
    assert "feeds" not in ideal.model_dump()["default"]
    general = ReceptorsConfig.model_validate(
        {
            "default": {"feeds": pair("linear", (90.0, 1.0), (0.0, -1.0))},
            "overrides": [
                {"antenna": {"kind": "number", "number": 1}, "feed_rotation_deg": 3.0}
            ],
        }
    )
    dumped = general.model_dump()
    assert dumped["default"]["feeds"]["handedness"] == "iau"
    assert "feeds" not in dumped["overrides"][0]


def test_an_override_leaving_a_general_pair_must_give_basis_and_rotation(
    tmp_path: Path,
) -> None:
    document = {
        "default": {"feeds": pair("linear", (90.0, 0.0), (0.0, 0.0))},
        "overrides": [
            {"antenna": {"kind": "number", "number": 1}, "feed_rotation_deg": 3.0}
        ],
    }
    with pytest.raises(InvalidReceptorConfigError, match="no default to inherit"):
        _resolved(tmp_path, document)
    document["overrides"] = [
        {
            "antenna": {"kind": "number", "number": 1},
            "basis": "linear",
            "feed_rotation_deg": 3.0,
        }
    ]
    receptors = _resolved(tmp_path, document)
    rows = list(receptors.receptor_by_antenna.values())
    assert rows[0].feed_pair is not None
    assert rows[1].feed_pair is None


# --- resolution -----------------------------------------------------------------


@pytest.mark.parametrize("chi_deg", [0.0, 17.0, -123.5, 180.0])
@pytest.mark.parametrize("handedness", ["ieee", "iau"])
def test_ideal_equivalent_ellipses_reproduce_the_ideal_receptor_matrix(
    tmp_path: Path, chi_deg: float, handedness: str
) -> None:
    """Ellipticity 0 is the linear feed and +-45 the circular feed (IAU sense)."""
    chi = math.radians(chi_deg)
    linear = _first_c(
        _resolved(
            tmp_path,
            {
                "default": {
                    "feeds": pair(
                        "linear", (90.0 + chi_deg, 0.0), (chi_deg, 0.0), handedness
                    )
                }
            },
        )
    )
    circular = _first_c(
        _resolved(
            tmp_path,
            {
                "default": {
                    "feeds": pair(
                        "circular", (chi_deg, 45.0), (chi_deg, -45.0), handedness
                    )
                }
            },
        )
    )
    np.testing.assert_allclose(
        linear, receptor_matrix("linear", chi), rtol=0, atol=4e-16
    )
    np.testing.assert_allclose(
        circular, receptor_matrix("circular", chi), rtol=0, atol=4e-16
    )


def test_the_optics_reading_is_the_opposite_handedness(tmp_path: Path) -> None:
    optics = _first_c(
        _resolved(
            tmp_path,
            {"default": {"feeds": pair("circular", (0, -45.0), (0, 45.0), "optics")}},
        )
    )
    np.testing.assert_allclose(
        optics, receptor_matrix("circular", 0.0), rtol=0, atol=4e-16
    )


@pytest.mark.parametrize(
    ("first", "second", "handedness"),
    [
        ((80.0, 3.0), (0.0, -2.0), "iau"),
        ((95.0, 12.0), (-4.0, 7.5), "optics"),
        ((30.0, 44.0), (30.0, -30.0), "ieee"),
    ],
)
def test_general_rows_equal_the_rotated_canonical_ellipse(
    tmp_path: Path, first, second, handedness: str
) -> None:
    sign = -1 if handedness == "optics" else 1
    resolved = _first_c(
        _resolved(
            tmp_path, {"default": {"feeds": pair("linear", first, second, handedness)}}
        )
    )
    np.testing.assert_allclose(
        resolved, oracle_c(first, second, sign), rtol=0, atol=4e-16
    )


@pytest.mark.parametrize(
    ("first", "second", "labels"),
    [
        ((10.0, 0.0), (10.0, 0.0), "linear"),
        ((10.0, 0.0), (-170.0, 0.0), "linear"),
        ((0.0, 45.0), (33.0, 45.0), "circular"),
        ((25.0, 20.0), (25.0, 20.0), "linear"),
    ],
)
def test_a_degenerate_pair_is_refused(tmp_path: Path, first, second, labels) -> None:
    with pytest.raises(DegenerateFeedPairError, match="same polarization"):
        _resolved(tmp_path, {"default": {"feeds": pair(labels, first, second)}})


def test_a_nearly_parallel_pair_above_the_bound_is_kept(tmp_path: Path) -> None:
    receptors = _resolved(
        tmp_path, {"default": {"feeds": pair("linear", (0.001, 0.0), (0.0, 0.0))}}
    )
    c = _first_c(receptors)
    # The explicit 2x2 formula: ``numpy.linalg.det`` on a complex 2x2 raised a
    # spurious divide-by-zero RuntimeWarning on this platform.
    determinant = abs(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0])
    assert MIN_FEED_PAIR_DETERMINANT < determinant < 1e-4


def test_a_general_pair_is_reported_only_under_its_own_labels(tmp_path: Path) -> None:
    feeds = pair("linear", (80.0, 3.0), (0.0, -2.0))
    with pytest.raises(UnsupportedBasisTransformError, match="natively"):
        _resolved(tmp_path, {"default": {"feeds": feeds}, "output_basis": "circular"})
    receptors = _resolved(tmp_path, {"default": {"feeds": feeds}})
    assert receptors.output_basis == "linear_xy"
    receptor = next(iter(receptors.receptor_by_antenna.values()))
    np.testing.assert_array_equal(
        resolved_basis_transform_matrix(receptor, "linear_xy"), np.eye(2)
    )
    with pytest.raises(UnsupportedBasisTransformError):
        resolved_basis_transform_matrix(receptor, "circular_rl")


def test_the_pair_enters_the_receptor_fingerprint_only_when_present(
    tmp_path: Path,
) -> None:
    ideal = _resolved(tmp_path, {"default": {"basis": "linear"}})
    equivalent = _resolved(
        tmp_path, {"default": {"feeds": pair("linear", (90.0, 0.0), (0.0, 0.0))}}
    )
    tilted = _resolved(
        tmp_path, {"default": {"feeds": pair("linear", (90.0, 0.5), (0.0, 0.0))}}
    )
    optics = _resolved(
        tmp_path,
        {"default": {"feeds": pair("linear", (90.0, 0.5), (0.0, 0.0), "optics")}},
    )
    for row in ideal.to_snapshot()["receptors"]:
        assert "feed_pair" not in row
    hashes = {
        receptors.provenance.receptor_sha256
        for receptors in (ideal, equivalent, tilted, optics)
    }
    assert len(hashes) == 4
    row = equivalent.to_snapshot()["receptors"][0]
    assert row["feed_pair"]["handedness"] == "iau"
    assert row["feed_angle_rad"] == [math.pi / 2.0, 0.0]
    assert row["feed_rotation_rad"] == 0.0


def test_c_reports_unitarity_from_its_matrices(tmp_path: Path) -> None:
    def terms(document):
        receptors = _resolved(tmp_path / "set", document)
        instrument = SolverInstrumentView(
            antenna_numbers=tuple(a.number for a in receptors.receptor_by_antenna),
            antenna_names=tuple(a.name for a in receptors.receptor_by_antenna),
            positions_enu_m=np.zeros((len(receptors.receptor_by_antenna), 3)),
            diameters_m=np.full(len(receptors.receptor_by_antenna), 14.0),
            row_index_by_number={
                a.number: i for i, a in enumerate(receptors.receptor_by_antenna)
            },
            selected_pairs=((0, 1),),
            baseline_vectors_enu_m=np.zeros((1, 3)),
        )
        return (
            ReceptorConfigJones(receptors=receptors, instrument=instrument),
            BasisTransformJones(receptors=receptors, instrument=instrument),
        )

    assert terms({"default": {"basis": "circular"}})[0].is_unitary() is True
    orthogonal_elliptical = pair("linear", (90.0, -10.0), (0.0, 10.0))
    assert terms({"default": {"feeds": orthogonal_elliptical}})[0].is_unitary() is True
    non_orthogonal, transform = terms(
        {"default": {"feeds": pair("linear", (80.0, 0.0), (0.0, 0.0))}}
    )
    assert non_orthogonal.is_unitary() is False
    assert transform.is_scalar() is True


# --- the forward model: textbook single-baseline response --------------------------


def _two_pair_document() -> dict[str, object]:
    """Different general pairs on the two antennas of the baseline."""
    return {
        "default": {"feeds": pair("linear", (80.0, 3.0), (-5.0, -2.0))},
        "overrides": [
            {
                "antenna": {"kind": "number", "number": 1},
                "feeds": pair("linear", (97.0, -11.0), (12.0, 8.0), "optics"),
            }
        ],
    }


_ORACLE_C = {
    0: oracle_c((80.0, 3.0), (-5.0, -2.0)),
    1: oracle_c((97.0, -11.0), (12.0, 8.0), sign=-1),
}


class _ZenithSkyCoord:
    """Every source at the zenith, where the analytic beam is exactly 1."""

    def __init__(self, **_kwargs):
        pass

    def transform_to(self, _frame):
        return SimpleNamespace(
            az=SimpleNamespace(rad=np.array([0.0])),
            alt=SimpleNamespace(rad=np.array([np.pi / 2.0])),
        )


class _ZenithPixel(_ZenithSkyCoord):
    def __len__(self) -> int:
        return 1


def _zenith_solve(
    path: str,
    view,
    beam_system,
    receptors,
    stokes,
    monkeypatch: pytest.MonkeyPatch,
    backend_name: str = "numpy",
) -> np.ndarray:
    """One zenith source or pixel, unit beam, no tangent transport (angle 0)."""
    import radiosim.core.visibility as point_visibility
    import radiosim.core.visibility_healpix as healpix_visibility
    from radiosim.core.visibility import calculate_visibility
    from radiosim.core.visibility_healpix import calculate_visibility_healpix
    from tests.unit.test_core.test_receptor_solver import (
        FREQUENCIES,
        LOCATION,
        TIME_GRID,
        _healpix_sky,
        _source_arrays,
    )

    backend = (
        get_backend("dask", chunks="whole_array")
        if backend_name == "dask"
        else get_backend(backend_name, device="cpu")
    )
    zero_angle = lambda ra, *_a, **_k: np.zeros(len(ra))  # noqa: E731
    monkeypatch.setattr(point_visibility, "icrs_tangent_basis_angle", zero_angle)
    monkeypatch.setattr(
        healpix_visibility,
        "tangent_basis_angle",
        lambda *_a, **_k: np.zeros(1),
    )
    if path == "point":
        monkeypatch.setattr(point_visibility, "SkyCoord", _ZenithSkyCoord)
        cube = calculate_visibility(
            instrument=view,
            beam_system=beam_system,
            source_arrays=_source_arrays(stokes),
            location=LOCATION,
            time_grid=TIME_GRID,
            frequencies=FREQUENCIES,
            backend=backend,
            receptors=receptors,
        )
    else:
        monkeypatch.setattr(
            healpix_visibility, "rayleigh_jeans_factor", lambda *_, dtype: 1.0
        )
        sky = _healpix_sky(stokes, polarized=True)
        sky.healpix.pixel_coords = _ZenithPixel()
        cube = calculate_visibility_healpix(
            sky_model=sky,
            instrument=view,
            beam_system=beam_system,
            location=LOCATION,
            time_grid=TIME_GRID,
            frequencies=FREQUENCIES,
            backend=backend,
            output_units="Jy",
            include_polarization=True,
            receptors=receptors,
            pixel_measure="catalogue_flux",
        )
    return np.asarray(backend.to_numpy(cube))


def _zenith_beam_is_unit(beam_system, view) -> None:
    for number, name in zip(view.antenna_numbers, view.antenna_names, strict=True):
        jones = np.asarray(
            beam_system.evaluate_jones(
                AntennaId(number, name),
                altitude_rad=np.array([np.pi / 2.0]),
                azimuth_rad=np.array([0.0]),
                frequency_hz=1.0e8,
                time_mjd=60310.0,
            )
        )[0]
        np.testing.assert_array_equal(jones, np.eye(2))


@pytest.mark.parametrize("path", ["point", "healpix"])
def test_both_solvers_match_the_textbook_response_for_general_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """Oracle (a): ``V = C_p B C_q^H`` for a polarized source at the zenith."""
    view, beam_system, receptors = _solver_components(tmp_path, _two_pair_document())
    _zenith_beam_is_unit(beam_system, view)
    computed = _zenith_solve(path, view, beam_system, receptors, STOKES, monkeypatch)
    ant1, ant2 = view.selected_pairs[0]
    expected = _ORACLE_C[ant1] @ plan_coherency(*STOKES) @ _ORACLE_C[ant2].conj().T
    np.testing.assert_allclose(computed[0, 0, 0], expected, rtol=0, atol=2e-15)


def test_an_elliptical_feed_responds_to_stokes_v(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pure V source: ``V_aa = (I + sin(2 eps) V) / 2`` for ellipticity ``eps``."""
    eps = 20.0
    view, beam_system, receptors = _solver_components(
        tmp_path, {"default": {"feeds": pair("linear", (90.0, eps), (0.0, -eps))}}
    )
    computed = _zenith_solve(
        "point", view, beam_system, receptors, (1.0, 0.0, 0.0, 1.0), monkeypatch
    )[0, 0, 0]
    sine = math.sin(math.radians(2.0 * eps))
    np.testing.assert_allclose(computed[0, 0], (1.0 + sine) / 2.0, rtol=0, atol=2e-16)
    np.testing.assert_allclose(computed[1, 1], (1.0 - sine) / 2.0, rtol=0, atol=2e-16)


@pytest.mark.parametrize("path", ["point", "healpix"])
@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_backend_parity_for_general_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: str, path: str
) -> None:
    if backend_name == "jax":
        pytest.importorskip("jax")
    view, beam_system, receptors = _solver_components(tmp_path, _two_pair_document())
    reference = _zenith_solve(path, view, beam_system, receptors, STOKES, monkeypatch)
    other = _zenith_solve(
        path, view, beam_system, receptors, STOKES, monkeypatch, backend_name
    )
    if backend_name == "dask":
        np.testing.assert_array_equal(other, reference)
    else:
        np.testing.assert_allclose(other, reference, rtol=1e-12, atol=0)


# --- beams ----------------------------------------------------------------------


def _beam_system(
    tmp_path: Path, beams: dict[str, object], receptors: dict[str, object]
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(
        tmp_path,
        beams=beams,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [1.5e8],
            "channel_widths_hz": [1e6],
        },
    )
    mapping["receptors"] = receptors
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator._ensure_instrument_state()
    simulator._ensure_receptor_set()
    simulator._ensure_beam_system()
    return simulator


def test_a_squinted_beam_composes_with_the_inverse_of_a_general_c(
    tmp_path: Path,
) -> None:
    """``C E C^-1`` is the diagonal native-feed response: ``C E = D_b C``."""
    beams = {
        "mode": "analytic",
        "model": {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
        "squint": {
            "default": {
                "convention": "differential_pointing_exact_v1",
                "reference_frequency_hz": 1.5e8,
                "per_feed_offset_deg_at_reference": 2.0,
                "mechanical_feed_position_angle_deg": 35.0,
                "positive_native_feed": "x",
            }
        },
    }
    first, second = (80.0, 6.0), (-3.0, -4.0)
    simulator = _beam_system(
        tmp_path, beams, {"default": {"feeds": pair("linear", first, second)}}
    )
    altitude = np.pi / 2.0 - np.array([0.0, 0.02, 0.035, 0.05])
    azimuth = np.array([0.0, 0.4, 2.1, 3.6])
    jones = np.asarray(
        simulator.beam_system.evaluate_jones(
            AntennaId(0, "ANT0"),
            altitude_rad=altitude,
            azimuth_rad=azimuth,
            frequency_hz=1.5e8,
            time_mjd=60000.0,
        )
    )
    c = oracle_c(first, second)
    native = c @ jones @ np.linalg.inv(c)
    scale = np.max(np.abs(native))
    assert np.max(np.abs(native[:, 0, 1])) <= 1e-14 * scale
    assert np.max(np.abs(native[:, 1, 0])) <= 1e-14 * scale
    # The two feeds see different displaced beams off the boresight.
    assert np.max(np.abs(native[1:, 0, 0] - native[1:, 1, 1])) > 1e-6 * scale


def test_a_full_efield_beam_refuses_a_general_pair(tmp_path: Path) -> None:
    beams = {"mode": "analytic", "model": {"kind": "short_dipole"}}
    with pytest.raises(UnsupportedFeedGeometryError, match="full-efield"):
        _beam_system(
            tmp_path,
            beams,
            {
                "default": {"feeds": pair("linear", (90.0, 0.0), (0.0, 0.0))},
                "frame": "celestial",
            },
        )


# --- refusals elsewhere --------------------------------------------------------------


def test_the_mmode_strategy_refuses_a_general_pair_before_any_work(
    tmp_path: Path,
) -> None:
    from radiosim.simulator.mmode import MModeSimulator

    receptors = _resolved(
        tmp_path, {"default": {"feeds": pair("linear", (90.0, 1.0), (0.0, 0.0))}}
    )
    request = SimpleNamespace(receptors=receptors)
    with pytest.raises(UnsupportedFeedGeometryError, match="mmode"):
        MModeSimulator().solve(request)  # type: ignore[arg-type]


def test_pyuvdata_exports_refuse_a_general_pair(tmp_path: Path) -> None:
    from radiosim.io.standard_visibility import export_feed_failures

    simulator = _beam_system(
        tmp_path,
        {
            "mode": "analytic",
            "model": {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
        },
        {"default": {"feeds": pair("linear", (90.0, 1.0), (0.0, 0.0))}},
    )
    with pytest.raises(UnsupportedFeedGeometryError, match="pyuvdata"):
        export_feed_failures(
            instrument=simulator.instrument,
            receptors=simulator.receptors,
            beam_assignments=simulator._beam_assignments,
        )


def test_a_general_pair_run_round_trips_through_hdf5(tmp_path: Path) -> None:
    """The full public path: setup, run, HDF5 save and load keep both digests."""
    from radiosim.io.hdf5 import load_result_hdf5

    mapping = valid_config_mapping(tmp_path)
    mapping["sky_model"]["sources"][0].update(
        {"polarization_fraction": 0.3, "stokes_v_fraction": 0.1}
    )
    mapping["receptors"] = {
        **_two_pair_document(),
        "frame": "az_za",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"frame_angle_rad": 1e-3},
    }
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    result = simulator.run()
    assert result.correlations == ("XX", "XY", "YX", "YY")
    path = simulator.save(tmp_path / "general.h5")
    loaded = load_result_hdf5(path)
    assert loaded.scientific_sha256 == result.scientific_sha256
    assert loaded.provenance_sha256 == result.provenance_sha256
    np.testing.assert_array_equal(loaded.visibilities, result.visibilities)

    (tmp_path / "ideal").mkdir()
    ideal_mapping = valid_config_mapping(tmp_path / "ideal")
    ideal_mapping["sky_model"] = mapping["sky_model"]
    ideal_mapping["receptors"] = {
        "frame": "az_za",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"frame_angle_rad": 1e-3},
    }
    ideal = Simulator.from_mapping(ideal_mapping, base_dir=tmp_path / "ideal")
    ideal.setup()
    assert ideal.run().scientific_sha256 != result.scientific_sha256
