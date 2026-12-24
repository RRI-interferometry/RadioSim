"""Single-feed antennas: one receptor and a reduced correlation set (row 27).

Oracles are written here, independently of production: a feed's response row is
the canonical ellipse ``(cos eps, i s sin eps)`` at orientation zero carried to
orientation ``t`` by a rotation-matrix product (production evaluates the trig
expansion), placed in the label's slot of a 2x2 ``C`` with a zero row in the
other.  The visibility oracle is ``V = C_p B C_q^H`` with the coherency written
out from Stokes; an absent product is checked as flagged, zero-weight and NaN.
"""

from __future__ import annotations

import contextlib
import io
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from radiosim.api import Simulator
from radiosim.core.instrument import AntennaId
from radiosim.core.jones.receptor import (
    resolved_basis_transform_matrix,
    resolved_receptor_matrix,
)
from radiosim.core.jones_errors import InvalidJonesConfigError
from radiosim.core.receptor import (
    AmbiguousOutputBasisError,
    DegenerateFeedPairError,
    InvalidReceptorConfigError,
    SingleFeedTermError,
    UnsupportedBasisTransformError,
    UnsupportedFeedGeometryError,
    resolve_receptors,
)
from radiosim.io.receptor_config import ReceptorsConfig
from tests.fixtures.configs import frame_section, valid_config_mapping
from tests.unit.test_core.test_receptor_feed_pairs import (
    _zenith_beam_is_unit,
    _zenith_solve,
    oracle_row,
    pair,
)
from tests.unit.test_core.test_receptor_resolution import _instrument
from tests.unit.test_core.test_receptor_solver import (
    _solver_components,
    plan_coherency,
)

STOKES = (2.0, 0.3, -0.25, 0.15)
_SLOT = {"x": 0, "y": 1, "r": 0, "l": 1}
_NAN = complex(math.nan, math.nan)


def single(
    label: str, orientation: float, ellipticity: float, handedness: str = "iau"
) -> dict[str, object]:
    return {
        "label": label,
        "handedness": handedness,
        "orientation_deg": orientation,
        "ellipticity_deg": ellipticity,
    }


def oracle_single_c(
    label: str, orientation: float, ellipticity: float, sign: int = 1
) -> np.ndarray:
    c = np.zeros((2, 2), dtype=np.complex128)
    c[_SLOT[label]] = oracle_row(orientation, ellipticity, sign)
    return c


def _override(number: int, **fields: object) -> dict[str, object]:
    return {"antenna": {"kind": "number", "number": number}, **fields}


def _resolved(tmp_path: Path, document: dict[str, object]):
    return resolve_receptors(
        ReceptorsConfig.model_validate(document), _instrument(tmp_path)
    )


def _quiet(call: Any) -> Any:
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        return call()


# --- configuration ---------------------------------------------------------------


@pytest.mark.parametrize(
    "missing", ["label", "handedness", "orientation_deg", "ellipticity_deg"]
)
def test_every_single_feed_field_is_required(missing: str) -> None:
    document = single("x", 90.0, 0.0)
    del document[missing]
    with pytest.raises(ValidationError, match=missing):
        ReceptorsConfig.model_validate({"default": {"single_feed": document}})


def test_a_label_outside_x_y_r_l_is_refused() -> None:
    with pytest.raises(ValidationError, match="label"):
        ReceptorsConfig.model_validate({"default": {"single_feed": single("z", 0, 0)}})


@pytest.mark.parametrize(
    ("other", "message"),
    [
        ({"basis": "linear"}, "either 'single_feed' or the ideal"),
        ({"feed_rotation_deg": 0.0}, "either 'single_feed' or the ideal"),
        (
            {
                "feeds": {
                    "labels": "linear",
                    "handedness": "iau",
                    "first": {"orientation_deg": 90.0, "ellipticity_deg": 0.0},
                    "second": {"orientation_deg": 0.0, "ellipticity_deg": 0.0},
                }
            },
            "either two feeds or one",
        ),
    ],
)
def test_single_feed_excludes_the_other_forms(
    other: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ReceptorsConfig.model_validate(
            {"default": {"single_feed": single("x", 90.0, 0.0), **other}}
        )
    with pytest.raises(ValidationError, match=message):
        ReceptorsConfig.model_validate(
            {"overrides": [_override(1, single_feed=single("x", 90.0, 0.0), **other)]}
        )


def test_an_absent_single_feed_is_left_out_of_the_dump() -> None:
    ideal = ReceptorsConfig.model_validate(
        {"overrides": [_override(1, feed_rotation_deg=3.0)]}
    ).model_dump()
    assert "single_feed" not in ideal["default"]
    assert "single_feed" not in ideal["overrides"][0]
    kept = ReceptorsConfig.model_validate(
        {"default": {"single_feed": single("y", 0.0, 0.0)}}
    ).model_dump()
    assert kept["default"]["single_feed"]["label"] == "y"


# --- resolution -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "orientation", "ellipticity", "handedness"),
    [
        ("x", 90.0, 0.0, "iau"),
        ("y", 0.0, 0.0, "ieee"),
        ("r", 17.0, 45.0, "iau"),
        ("l", -40.0, -45.0, "iau"),
        ("x", 63.0, 12.5, "optics"),
        ("l", 151.0, -31.0, "optics"),
    ],
)
def test_c_holds_the_feed_row_in_its_slot_and_a_zero_row(
    tmp_path: Path, label: str, orientation: float, ellipticity: float, handedness: str
) -> None:
    receptors = _resolved(
        tmp_path,
        {
            "default": {
                "single_feed": single(label, orientation, ellipticity, handedness)
            }
        },
    )
    receptor = next(iter(receptors.receptor_by_antenna.values()))
    sign = -1 if handedness == "optics" else 1
    np.testing.assert_allclose(
        resolved_receptor_matrix(receptor),
        oracle_single_c(label, orientation, ellipticity, sign),
        rtol=0,
        atol=4e-16,
    )
    other = 1 - _SLOT[label]
    assert np.all(resolved_receptor_matrix(receptor)[other] == 0)
    assert receptor.feed_array == (label,)
    assert receptor.feed_angle_rad == (math.radians(orientation),)
    expected_basis = "linear" if label in "xy" else "circular"
    assert receptor.basis == expected_basis


def test_ideal_single_feeds_equal_rows_of_the_ideal_pair(tmp_path: Path) -> None:
    """``x`` at 90 and ``y`` at 0 are the rows of the unrotated ``P``."""
    pair_c = resolved_receptor_matrix(
        next(iter(_resolved(tmp_path, {}).receptor_by_antenna.values()))
    )
    for label, orientation in (("x", 90.0), ("y", 0.0)):
        receptor = next(
            iter(
                _resolved(
                    tmp_path,
                    {"default": {"single_feed": single(label, orientation, 0.0)}},
                ).receptor_by_antenna.values()
            )
        )
        row = resolved_receptor_matrix(receptor)[_SLOT[label]]
        np.testing.assert_allclose(row, pair_c[_SLOT[label]], rtol=0, atol=1e-16)


def test_a_single_feed_is_reported_only_in_its_labels_basis(tmp_path: Path) -> None:
    feed = single("x", 90.0, 0.0)
    with pytest.raises(UnsupportedBasisTransformError, match="single feed"):
        _resolved(
            tmp_path, {"default": {"single_feed": feed}, "output_basis": "circular"}
        )
    receptors = _resolved(tmp_path, {"default": {"single_feed": feed}})
    receptor = next(iter(receptors.receptor_by_antenna.values()))
    np.testing.assert_array_equal(
        resolved_basis_transform_matrix(receptor, "linear_xy"), np.eye(2)
    )
    with pytest.raises(UnsupportedBasisTransformError, match="single feed"):
        resolved_basis_transform_matrix(receptor, "circular_rl")


def test_auto_counts_a_single_feed_as_its_labels_basis(tmp_path: Path) -> None:
    document = {
        "default": {"basis": "circular"},
        "overrides": [_override(0, single_feed=single("x", 90.0, 0.0))],
    }
    with pytest.raises(AmbiguousOutputBasisError):
        _resolved(tmp_path, document)
    receptors = _resolved(tmp_path, {**document, "output_basis": "linear"})
    assert receptors.output_basis == "linear_xy"


def test_an_override_leaving_a_single_feed_must_give_basis_and_rotation(
    tmp_path: Path,
) -> None:
    document: dict[str, object] = {
        "default": {"single_feed": single("x", 90.0, 0.0)},
        "overrides": [_override(1, feed_rotation_deg=3.0)],
    }
    with pytest.raises(InvalidReceptorConfigError, match="no default to inherit"):
        _resolved(tmp_path, document)
    document["overrides"] = [_override(1, basis="linear", feed_rotation_deg=3.0)]
    rows = list(_resolved(tmp_path, document).receptor_by_antenna.values())
    assert rows[0].single_feed is not None
    assert rows[1].single_feed is None


def test_the_single_feed_enters_the_fingerprint_only_when_present(
    tmp_path: Path,
) -> None:
    ideal = _resolved(tmp_path, {})
    for row in ideal.to_snapshot()["receptors"]:
        assert "single_feed" not in row
    x = _resolved(tmp_path, {"default": {"single_feed": single("x", 90.0, 0.0)}})
    y = _resolved(tmp_path, {"default": {"single_feed": single("y", 90.0, 0.0)}})
    hashes = {r.provenance.receptor_sha256 for r in (ideal, x, y)}
    assert len(hashes) == 3
    row = x.to_snapshot()["receptors"][0]
    assert row["single_feed"]["label"] == "x"
    assert row["feed_array"] == ["x"]


def test_the_presence_mask_follows_the_slots_of_both_antennas(tmp_path: Path) -> None:
    """Row-major ``aa, ab, ba, bb``: present when both slots carry a receptor."""
    receptors = _resolved(
        tmp_path,
        {
            "overrides": [
                _override(0, single_feed=single("x", 90.0, 0.0)),
                _override(1, single_feed=single("y", 0.0, 0.0)),
            ]
        },
    )
    ids = list(receptors.receptor_by_antenna)
    baselines = [
        SimpleNamespace(ant1=ids[p], ant2=ids[q])
        for p, q in ((0, 0), (0, 1), (1, 1), (0, 2), (2, 1), (2, 2))
    ]
    expected = [
        [1, 0, 0, 0],  # x - x
        [0, 1, 0, 0],  # x - y
        [0, 0, 0, 1],  # y - y
        [1, 1, 0, 0],  # x - dual
        [0, 1, 0, 1],  # dual - y
        [1, 1, 1, 1],  # dual - dual
    ]
    np.testing.assert_array_equal(
        receptors.correlation_presence(baselines), np.array(expected, dtype=bool)
    )
    assert receptors.has_single_feed
    assert not _resolved(tmp_path, {}).has_single_feed


# --- the forward model: hand-written response -------------------------------------

_SOLVER_CASES = {
    "all x, ideal": (
        {"default": {"single_feed": single("x", 90.0, 0.0)}},
        {0: ("x", 90.0, 0.0, 1), 1: ("x", 90.0, 0.0, 1)},
    ),
    "x and y, general optics": (
        {
            "default": {"single_feed": single("x", 90.0, 0.0)},
            "overrides": [_override(1, single_feed=single("y", 3.0, -7.0, "optics"))],
        },
        {0: ("x", 90.0, 0.0, 1), 1: ("y", 3.0, -7.0, -1)},
    ),
    "circular r, elliptical": (
        {"default": {"single_feed": single("r", 20.0, 40.0)}},
        {0: ("r", 20.0, 40.0, 1), 1: ("r", 20.0, 40.0, 1)},
    ),
    "single l with a dual circular": (
        {
            "default": {"basis": "circular"},
            "overrides": [_override(0, single_feed=single("l", -30.0, -44.0))],
        },
        {0: ("l", -30.0, -44.0, 1), 1: None},
    ),
}

#: The ideal circular pair at zero rotation, IAU ``(R, L)``: ``S`` written out.
_S = np.array([[1.0, 1.0j], [1.0, -1.0j]]) / math.sqrt(2.0)


@pytest.mark.parametrize("path", ["point", "healpix"])
@pytest.mark.parametrize("case", list(_SOLVER_CASES))
def test_both_solvers_match_the_hand_written_single_feed_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, path: str
) -> None:
    """``V = C_p B C_q^H`` with one-row ``C``, a polarized source at the zenith."""
    document, rows = _SOLVER_CASES[case]
    view, beam_system, receptors = _solver_components(tmp_path, document)
    _zenith_beam_is_unit(beam_system, view)
    computed = _zenith_solve(path, view, beam_system, receptors, STOKES, monkeypatch)
    ant1, ant2 = view.selected_pairs[0]

    def c(antenna: int) -> np.ndarray:
        row = rows[antenna]
        return _S if row is None else oracle_single_c(*row)

    expected = c(ant1) @ plan_coherency(*STOKES) @ c(ant2).conj().T
    np.testing.assert_allclose(computed[0, 0, 0], expected, rtol=0, atol=2e-15)


def test_an_ideal_x_feed_measures_i_minus_q_over_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X is East: ``XX = (I - Q)/2`` exactly, with ``B`` in ``(North, East)``."""
    view, beam_system, receptors = _solver_components(
        tmp_path, {"default": {"single_feed": single("x", 90.0, 0.0)}}
    )
    computed = _zenith_solve(
        "point", view, beam_system, receptors, STOKES, monkeypatch
    )[0, 0, 0]
    assert computed[0, 0] == pytest.approx((STOKES[0] - STOKES[1]) / 2.0, abs=1e-15)
    assert np.all(computed.ravel()[1:] == 0)


@pytest.mark.parametrize("path", ["point", "healpix"])
@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_backend_parity_for_single_feeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: str, path: str
) -> None:
    if backend_name == "jax":
        pytest.importorskip("jax")
    document = _SOLVER_CASES["x and y, general optics"][0]
    view, beam_system, receptors = _solver_components(tmp_path, document)
    reference = _zenith_solve(path, view, beam_system, receptors, STOKES, monkeypatch)
    other = _zenith_solve(
        path, view, beam_system, receptors, STOKES, monkeypatch, backend_name
    )
    if backend_name == "dask":
        np.testing.assert_array_equal(other, reference)
    else:
        np.testing.assert_allclose(other, reference, rtol=1e-12, atol=0)


# --- the public run: result model and HDF5 ----------------------------------------


def _mapping(
    tmp_path: Path, receptors: dict[str, object], **sections: Any
) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(tmp_path)
    mapping["sky_model"]["sources"][0].update(
        {"polarization_fraction": 0.3, "stokes_v_fraction": 0.1}
    )
    mapping["receptors"] = {
        **frame_section(str(receptors.get("frame", "az_za"))),
        **receptors,
    }
    for key, value in sections.items():
        mapping[key] = value
    return mapping


def _run(tmp_path: Path, receptors: dict[str, object], **sections: Any):
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, receptors, **sections), base_dir=tmp_path
    )
    _quiet(simulator.setup)
    return simulator, _quiet(simulator.run)


_MIXED = {"overrides": [_override(0, single_feed=single("x", 90.0, 0.0))]}
#: Baselines (0, 0), (0, 1), (1, 1) of the two-antenna fixture: x-x, x-dual, dual.
_MIXED_PRESENCE = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=bool)


def test_absent_products_are_flagged_zero_weight_nan(tmp_path: Path) -> None:
    simulator, result = _run(tmp_path, _MIXED)
    selection = simulator._instrument_state.selection
    pairs = [(b.ant1.number, b.ant2.number) for b in selection.baselines]
    assert pairs == [(0, 0), (0, 1), (1, 1)]
    present = np.broadcast_to(
        _MIXED_PRESENCE[None, :, None, :], result.visibilities.shape
    )
    np.testing.assert_array_equal(result.flags, ~present)
    np.testing.assert_array_equal(result.weights, present.astype(result.weights.dtype))
    assert np.all(np.isnan(result.visibilities[~present]))
    assert np.all(np.isfinite(result.visibilities[present]))
    # Stokes I is not measured by an X feed alone, so the sum is NaN there.
    assert np.all(np.isnan(result.stokes_i()[:, :2]))
    assert np.all(np.isfinite(result.stokes_i()[:, 2]))
    assert result.scientifically_equal(result)


def test_the_dual_products_of_a_mixed_run_equal_an_all_dual_run(
    tmp_path: Path,
) -> None:
    """Present products are the ones a dual array computes at the same cells.

    The dual-dual baseline is bit-identical.  The single ``x`` feed is declared
    as an ellipse at 90 degrees, whose row ``(cos 90, sin 90)`` carries
    ``cos 90 = 6.1e-17`` where the ideal pair's permutation has an exact zero,
    so its products agree to round-off only.
    """
    _, mixed = _run(tmp_path / "mixed", _MIXED)
    _, dual = _run(tmp_path / "dual", {})
    assert not np.any(dual.flags)
    np.testing.assert_array_equal(mixed.visibilities[:, 2], dual.visibilities[:, 2])
    present = np.broadcast_to(_MIXED_PRESENCE[None, :, None, :], mixed.flags.shape)
    scale = np.max(np.abs(dual.visibilities))
    np.testing.assert_allclose(
        mixed.visibilities[present],
        dual.visibilities[present],
        rtol=0,
        atol=1e-15 * scale,
    )


def test_a_single_feed_run_round_trips_through_hdf5(tmp_path: Path) -> None:
    from radiosim.io.hdf5 import load_result_hdf5

    receptors = {
        "default": {"single_feed": single("y", 5.0, 9.0, "optics")},
        "overrides": [
            _override(
                1,
                feeds={
                    "labels": "linear",
                    "handedness": "iau",
                    "first": {"orientation_deg": 80.0, "ellipticity_deg": 3.0},
                    "second": {"orientation_deg": -5.0, "ellipticity_deg": -2.0},
                },
            )
        ],
    }
    simulator, result = _run(tmp_path, receptors)
    loaded = load_result_hdf5(_quiet(lambda: simulator.save(tmp_path / "s.h5")))
    assert loaded.scientific_sha256 == result.scientific_sha256
    assert loaded.provenance_sha256 == result.provenance_sha256
    assert loaded.visibilities.tobytes() == result.visibilities.tobytes()
    np.testing.assert_array_equal(loaded.flags, result.flags)
    np.testing.assert_array_equal(loaded.weights, result.weights)
    assert result.scientifically_equal(loaded)
    rows = loaded.receptors["receptors"]
    assert rows[0]["single_feed"]["label"] == "y"
    assert rows[0]["single_feed"]["handedness"] == "optics"
    assert len(rows[0]["feed_angle_rad"]) == 1
    # Row 26 finding: the pair's ellipses are now in the table as well.
    assert rows[1]["feed_pair"]["first"]["ellipticity_rad"] == math.radians(3.0)


def test_an_ideal_file_has_no_geometry_dataset(tmp_path: Path) -> None:
    import h5py

    simulator, _ = _run(tmp_path, {})
    path = _quiet(lambda: simulator.save(tmp_path / "ideal.h5"))
    with h5py.File(path, "r") as handle:
        assert "feed_geometry_json" not in handle["receptors"]


def test_the_summary_names_the_formed_correlations(tmp_path: Path) -> None:
    import json

    from radiosim.io.result_format import ResultFormat

    simulator, _ = _run(tmp_path, _MIXED)
    path = _quiet(
        lambda: simulator.save(
            tmp_path / "s.summary.json", format=ResultFormat.SUMMARY_JSON
        )
    )
    block = json.loads(path.read_text())["receptors"]
    assert block["single_feed_antenna_count"] == 1
    assert block["formed_correlations"] == ["XX", "XY", "YX", "YY"]
    _, all_x = _run(
        tmp_path / "x", {"default": {"single_feed": single("x", 90.0, 0.0)}}
    )
    from radiosim.io.summary_json import _receptor_summary

    assert _receptor_summary(all_x)["formed_correlations"] == ["XX"]


# --- Jones terms ----------------------------------------------------------------

_GAIN_STATIC = {
    "value_convention": "casa_disk",
    "G": {"amplitude_error": 0.35, "phase_error_rad": 0.8},
}
_DELAY = {
    "Kd": {
        "reference_frequency_hz": 0.0,
        "delay_s": 2.5e-8,
        # Antenna 0's one feed and antenna 1's x feed differ, so (0, 1) moves.
        "per_antenna": [{"antenna": 0, "feed": 0, "delay_s": 1.3e-9}],
    }
}


def test_g_scales_the_one_feed_by_its_own_gain(tmp_path: Path) -> None:
    """``V'(0,0) = |g|^2 V`` on the present product, for slot 0 and slot 1."""
    for label, orientation, feed in (("x", 90.0, 0), ("y", 0.0, 1)):
        receptors = {"default": {"single_feed": single(label, orientation, 0.0)}}
        base = tmp_path / label
        _, plain = _run(base / "plain", receptors)
        gain = {
            "G": {
                "amplitude_error": 0.35,
                "per_antenna": [{"antenna": 0, "feed": feed, "amplitude_error": -0.4}],
            },
        }
        _, scaled = _run(base / "gain", receptors, jones=gain)
        product = 3 * feed  # XX or YY
        np.testing.assert_allclose(
            scaled.visibilities[:, 0, :, product],
            0.6**2 * plain.visibilities[:, 0, :, product],
            rtol=1e-14,
        )
        assert np.all(np.isnan(scaled.visibilities[:, 0, :, 1:3]))


def _parity_terms() -> dict[str, dict[str, Any]]:
    from tests.unit.test_jones import test_backend_parity as parity

    bandpass = {**parity._PARITY_BANDPASS["B"]}
    bandpass.pop("per_antenna")
    return {
        "G": _GAIN_STATIC,
        "B": {"value_convention": "casa_disk", "B": bandpass},
        "Rc": parity._PARITY_REFLECTION,
        "Kd": _DELAY,
        "T": parity._PARITY_TROPOSPHERE,
        "Z": parity._PARITY_IONOSPHERE,
        "Q": parity._PARITY_SMEARING,
        "M": {
            "value_convention": "casa_disk",
            "M": {
                # Every baseline forms XX; (0, 1) also XY, (1, 1) all four.  An
                # autocorrelation's parallel hands are real by construction.
                "matrix": [[1.3, 1.0], [1.0, 1.0]],
                "per_baseline": [
                    {
                        "antennas": [0, 1],
                        "matrix": [[[0.7, 0.2], [0.9, -0.3]], [1.0, 1.0]],
                    },
                    {
                        "antennas": [1, 1],
                        # Positive semidefinite: |0.5 + 0.3i|^2 < 0.9 * 1.5.
                        "matrix": [[0.9, [0.5, 0.3]], [[0.5, -0.3], 1.5]],
                    },
                ],
            },
        },
    }


@pytest.mark.parametrize("letter", ["G", "B", "Rc", "Kd", "T", "Z", "M", "Q"])
def test_each_accepted_term_changes_the_present_products(
    tmp_path: Path, letter: str
) -> None:
    jones = _parity_terms()[letter]
    _, plain = _run(tmp_path / "plain", _MIXED)
    _, with_term = _run(tmp_path / letter, _MIXED, jones=jones)
    present = ~plain.flags
    np.testing.assert_array_equal(with_term.flags, plain.flags)
    assert np.all(np.isnan(with_term.visibilities[~present]))
    # The single-feed antenna's own products move, not only the dual's.
    single_products = present[:, :2]
    difference = np.abs(
        with_term.visibilities[:, :2][single_products]
        - plain.visibilities[:, :2][single_products]
    )
    assert np.max(difference) > 1e-6 * np.max(np.abs(plain.visibilities[present]))


def test_p_rotates_a_single_feed(tmp_path: Path) -> None:
    """``az_za`` rotates the feed relative to ``celestial``, for a polarized sky."""
    receptors = {"default": {"single_feed": single("x", 90.0, 0.0)}}
    _, rotated = _run(tmp_path / "az", receptors)
    _, fixed = _run(tmp_path / "cel", {**receptors, "frame": "celestial"})
    assert np.max(np.abs(rotated.visibilities[..., 0] - fixed.visibilities[..., 0])) > 0


@pytest.mark.parametrize("letter", ["D", "X"])
def test_d_and_x_are_refused_with_a_single_feed(tmp_path: Path, letter: str) -> None:
    from tests.unit.test_jones import test_backend_parity as parity

    jones = {"D": parity._PARITY_LEAKAGE, "X": parity._PARITY_CROSSHAND}[letter]
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, _MIXED, jones=jones), base_dir=tmp_path
    )
    with pytest.raises(SingleFeedTermError, match=f"jones.{letter} is enabled"):
        _quiet(simulator.setup)


@pytest.mark.parametrize("letter", ["G", "B", "Rc", "Kd"])
def test_an_override_of_the_absent_feed_is_refused(tmp_path: Path, letter: str) -> None:
    jones = dict(_parity_terms()[letter])
    block = dict(jones[letter])
    entry: dict[str, Any] = {"antenna": 0, "feed": 1}
    entry.update(
        {
            "G": {"amplitude_error": 0.2},
            "B": {"model": {"kind": "polynomial", "coefficients": [0.5]}},
            "Rc": {"amplitude": 0.2},
            "Kd": {"delay_s": 1.0e-8},
        }[letter]
    )
    block["per_antenna"] = [entry]
    jones[letter] = block
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, _MIXED, jones=jones), base_dir=tmp_path
    )
    with pytest.raises(SingleFeedTermError, match="never be read"):
        _quiet(simulator.setup)


def test_an_m_entry_on_an_absent_product_is_refused(tmp_path: Path) -> None:
    jones = {
        "M": {
            "per_baseline": [
                {"antennas": [0, 0], "matrix": [[1.0, 1.1], [1.0, 1.0]]},
            ]
        }
    }
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, _MIXED, jones=jones), base_dir=tmp_path
    )
    with pytest.raises(SingleFeedTermError, match="does not form"):
        _quiet(simulator.setup)


@pytest.mark.parametrize(("factor", "accepted"), [(0.7, True), (-0.7, False)])
def test_m_on_a_single_feed_autocorrelation_is_one_power(
    tmp_path: Path, factor: float, accepted: bool
) -> None:
    """A single feed's autocorrelation is ``XX`` alone, so any non-negative
    factor is physical; the ``2x2`` condition ``|m01|^2 <= m00 m11`` of a feed
    pair would refuse 0.7 because of the entries of products it does not form."""
    jones = {
        "M": {
            "per_baseline": [
                {"antennas": [0, 0], "matrix": [[factor, 1.0], [1.0, 1.0]]},
            ]
        }
    }
    if not accepted:
        simulator = Simulator.from_mapping(
            _mapping(tmp_path, _MIXED, jones=jones), base_dir=tmp_path
        )
        with pytest.raises(InvalidJonesConfigError, match="negative parallel-hand"):
            _quiet(simulator.setup)
        return
    _, plain = _run(tmp_path / "plain", _MIXED)
    _, scaled = _run(tmp_path / "scaled", _MIXED, jones=jones)
    np.testing.assert_allclose(
        scaled.visibilities[:, 0, :, 0],
        factor * plain.visibilities[:, 0, :, 0],
        rtol=1e-15,
        atol=0,
    )


# --- beams ----------------------------------------------------------------------

_SQUINT = {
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


def _beam_simulator(
    tmp_path: Path,
    beams: dict[str, object],
    receptors: dict[str, object],
    precision: str = "double",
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
    mapping["execution"]["precision"] = {"preset": precision}
    mapping["receptors"] = receptors
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator._ensure_instrument_state()
    simulator._ensure_receptor_set()
    simulator._ensure_beam_system()
    return simulator


@pytest.mark.parametrize(("label", "orientation"), [("x", 90.0), ("y", 0.0)])
def test_a_squinted_single_feed_sees_its_own_displaced_beam(
    tmp_path: Path, label: str, orientation: float
) -> None:
    """``E = d_label I2``: the feed's own sample of the ideal pair's native beams."""
    simulator = _beam_simulator(
        tmp_path,
        _SQUINT,
        {"overrides": [_override(0, single_feed=single(label, orientation, 0.0))]},
    )
    altitude = np.pi / 2.0 - np.array([0.0, 0.02, 0.035, 0.05])
    azimuth = np.array([0.0, 0.4, 2.1, 3.6])

    def jones(number: int) -> np.ndarray:
        return np.asarray(
            simulator.beam_system.evaluate_jones(
                AntennaId(number, f"ANT{number}"),
                altitude_rad=altitude,
                azimuth_rad=azimuth,
                frequency_hz=1.5e8,
                time_mjd=60000.0,
            )
        )

    single_e = jones(0)
    # The ideal unrotated linear pair: ``P E P^T`` is diag(d_x, d_y).
    permutation = np.array([[0.0, 1.0], [1.0, 0.0]])
    native = permutation @ jones(1) @ permutation.T
    d = native[:, _SLOT[label], _SLOT[label]]
    np.testing.assert_array_equal(single_e[:, 0, 1], 0)
    np.testing.assert_array_equal(single_e[:, 1, 0], 0)
    np.testing.assert_allclose(single_e[:, 0, 0], d, rtol=0, atol=1e-15)
    np.testing.assert_allclose(single_e[:, 1, 1], d, rtol=0, atol=1e-15)
    # Off the boresight the x and y feeds see different displaced beams.
    other = native[:, 1 - _SLOT[label], 1 - _SLOT[label]]
    assert np.max(np.abs(d[1:] - other[1:])) > 1e-6


@pytest.mark.parametrize(
    "receptors",
    [
        {
            "default": {"feeds": pair("linear", (80.0, 3.0), (-5.0, -2.0))},
            "overrides": [
                _override(1, feeds=pair("linear", (97.0, 20.0), (-5.0, -2.0)))
            ],
        },
        {
            "default": {"feeds": pair("linear", (80.0, 3.0), (-5.0, -2.0))},
            "overrides": [
                _override(1, feeds=pair("linear", (80.0, 3.0), (-5.0, -30.0)))
            ],
        },
        {
            "default": {"single_feed": single("x", 30.0, 0.0)},
            "overrides": [_override(1, single_feed=single("y", 30.0, 0.0))],
        },
    ],
    ids=[
        "pairs-sharing-the-second-feed",
        "pairs-differing-only-in-the-second-ellipticity",
        "x-and-y-at-one-orientation",
    ],
)
def test_squinted_antennas_with_different_receptors_have_different_response_keys(
    tmp_path: Path, receptors: dict[str, object]
) -> None:
    """The solver caches ``E`` by this key, so equal keys must mean equal ``E``."""
    beams = _beam_simulator(tmp_path, _SQUINT, receptors).beam_system
    responses = [
        np.asarray(
            beams.evaluate_jones(
                AntennaId(number, f"ANT{number}"),
                altitude_rad=np.pi / 2.0 - np.array([0.0, 0.02, 0.05]),
                azimuth_rad=np.array([0.0, 0.4, 2.1]),
                frequency_hz=1.5e8,
                time_mjd=60000.0,
            )
        )
        for number in (0, 1)
    ]
    assert np.max(np.abs(responses[0] - responses[1])) > 0.1
    keys = [beams.response_key(AntennaId(n, f"ANT{n}")) for n in (0, 1)]
    assert keys[0] != keys[1]


def test_a_full_efield_beam_refuses_a_single_feed(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedFeedGeometryError, match="single feed"):
        _beam_simulator(
            tmp_path,
            {"mode": "analytic", "model": {"kind": "short_dipole"}},
            {
                "overrides": [_override(1, single_feed=single("x", 90.0, 0.0))],
                "frame": "celestial",
            },
        )


def test_the_squint_inverse_bound_scales_with_the_beam_precision(
    tmp_path: Path,
) -> None:
    """Row 26 finding: ``|det C| = sin 10 deg`` passes double and fails single."""
    pair = {
        "feeds": {
            "labels": "linear",
            "handedness": "iau",
            "first": {"orientation_deg": 10.0, "ellipticity_deg": 0.0},
            "second": {"orientation_deg": 0.0, "ellipticity_deg": 0.0},
        }
    }
    _beam_simulator(tmp_path / "double", _SQUINT, {"default": pair})
    with pytest.raises(DegenerateFeedPairError, match="complex64"):
        _beam_simulator(tmp_path / "single", _SQUINT, {"default": pair}, "single")


# --- noise ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "model", ["independent", "baseline_covariance", "array_covariance"]
)
def test_noise_has_the_radiometer_variance_on_present_products(
    tmp_path: Path, model: str
) -> None:
    """``E|n|^2 = P_pa P_qb / (dnu tau)``; absent products carry no noise."""
    from radiosim.core.noise import NOISE_GENERATOR

    sefd = 400.0
    noise = {
        "seed": 20261211,
        "generator": NOISE_GENERATOR,
        "model": model,
        "receiver": {"sefd_per_receptor_jy": sefd},
        "sky_temperature": "run_autocorrelations",
        "autocorrelations": "noise_and_receiver_bias",
        "store_noiseless": True,
        "weights_export": "sample_count",
    }
    _, result = _run(
        tmp_path,
        _MIXED,
        noise=noise,
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 300.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        obs_frequency={
            "mode": "grid",
            "starting_frequency": 100.0,
            "frequency_interval": 1.0,
            "frequency_bandwidth": 20.0,
            "channel_width": 1.0,
            "frequency_unit": "MHz",
        },
    )
    noiseless = result.noiseless_visibilities
    assert noiseless is not None and result.noise_sigma is not None
    present = np.broadcast_to(
        _MIXED_PRESENCE[None, :, None, :], result.visibilities.shape
    )
    np.testing.assert_array_equal(result.flags, ~present)
    assert np.all(np.isnan(result.noise_sigma[~present]))
    assert np.all(np.isnan(result.visibilities[~present]))
    # Independent sigma from the noiseless autocorrelations: P = SEFD/2 + auto.
    tau = 1.0
    width = 1.0e6
    power_x0 = sefd / 2 + noiseless[:, 0, :, 0].real
    power_1 = {a: sefd / 2 + noiseless[:, 2, :, 3 * a].real for a in (0, 1)}
    for product, (pa, qb) in {
        0: (power_x0, power_1[0]),
        1: (power_x0, power_1[1]),
    }.items():
        expected_sigma = np.sqrt(pa * qb / (width * tau))
        np.testing.assert_allclose(
            result.noise_sigma[:, 1, :, product], expected_sigma, rtol=1e-12
        )
        drawn = result.visibilities[:, 1, :, product] - noiseless[:, 1, :, product]
        ratio = np.abs(drawn) ** 2 / expected_sigma**2
        # |n|^2 / sigma^2 is Exp(1) for complex noise: mean 1, sd 1/sqrt(N).
        assert abs(float(np.mean(ratio)) - 1.0) < 5.0 / math.sqrt(ratio.size)
    # The single feed's one auto product: real noise of the same variance.
    expected_auto = np.sqrt(power_x0 * power_x0 / (width * tau))
    np.testing.assert_allclose(
        result.noise_sigma[:, 0, :, 0], expected_auto, rtol=1e-12
    )
    drawn = result.visibilities[:, 0, :, 0] - noiseless[:, 0, :, 0] - sefd / 2
    assert np.all(drawn.imag == 0)
    ratio = drawn.real**2 / expected_auto**2
    # Real normal: (n/sigma)^2 is chi-square(1), mean 1, sd sqrt(2/N).
    assert abs(float(np.mean(ratio)) - 1.0) < 5.0 * math.sqrt(2.0 / ratio.size)


def _beam_area_run(root: Path, receptors: dict[str, object], model: str):
    from radiosim.core.noise import NOISE_GENERATOR

    noise = {
        "seed": 3,
        "generator": NOISE_GENERATOR,
        "model": model,
        "receiver": {"t_rx_k": 100.0, "effective_area_m2": "from_beam_solid_angle"},
        "sky_temperature": "excluded",
        "autocorrelations": "noise_and_receiver_bias",
        "store_noiseless": False,
        "weights_export": "sample_count",
    }
    _, result = _run(root, receptors, beams=_SQUINT, noise=noise)
    return np.array(result.noise["receiver"]["effective_area_m2"])


@pytest.mark.parametrize("model", ["independent", "baseline_covariance"])
def test_the_beam_derived_area_uses_each_antennas_own_receptor_matrix(
    tmp_path: Path, model: str
) -> None:
    """Under squint ``C E = D_b C``: receptor ``a`` sees displaced beam ``a``.

    Its power pattern is ``|e_a|^2 |c_a|^2`` and every receptor row ``c_a`` has
    unit norm, so the solid angle, and the area, are those of an ideal pair
    with the same squint whatever the orientation and ellipticity of the feeds.
    A single feed has the area of the one displaced beam it sees.
    """
    ideal = _beam_area_run(
        tmp_path / "i",
        {"default": {"basis": "linear", "feed_rotation_deg": 0.0}},
        model,
    )
    feeds = {
        "labels": "linear",
        "handedness": "iau",
        "first": {"orientation_deg": 90.0, "ellipticity_deg": 0.0},
        "second": {"orientation_deg": 30.0, "ellipticity_deg": 10.0},
    }
    general = _beam_area_run(tmp_path / "g", {"default": {"feeds": feeds}}, model)
    np.testing.assert_allclose(general, ideal, rtol=1e-9, atol=0)
    for label, slot in (("x", 0), ("y", 1)):
        one = _beam_area_run(
            tmp_path / label,
            {"default": {"single_feed": single(label, 70.0, 5.0)}},
            model,
        )
        np.testing.assert_allclose(one[..., slot], ideal[..., slot], rtol=1e-9, atol=0)


def test_a_receptor_pair_value_on_a_single_feed_antenna_is_refused(
    tmp_path: Path,
) -> None:
    """A value for the feed the antenna lacks would never be read."""
    from radiosim.core.noise import NOISE_GENERATOR, NoiseResolutionError

    noise = {
        "seed": 3,
        "generator": NOISE_GENERATOR,
        "model": "independent",
        "receiver": {"sefd_per_receptor_jy": {"x": 300.0, "y": 400.0}},
        "sky_temperature": "excluded",
        "autocorrelations": "noise_and_receiver_bias",
        "store_noiseless": False,
        "weights_export": "sample_count",
    }
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, _MIXED, noise=noise), base_dir=tmp_path
    )
    with pytest.raises(NoiseResolutionError, match=r"has receptors \['x'\]"):
        _quiet(simulator.setup)


# --- refusals elsewhere ---------------------------------------------------------


def test_the_mmode_strategy_refuses_a_single_feed_before_any_work(
    tmp_path: Path,
) -> None:
    from radiosim.io.config_resolution import UnsupportedConfigError
    from radiosim.simulator.mmode import MMODE_SINGLE_FEED_CODE, MModeSimulator

    receptors = _resolved(
        tmp_path, {"default": {"single_feed": single("x", 90.0, 0.0)}}
    )
    request = SimpleNamespace(receptors=receptors)
    with pytest.raises(UnsupportedConfigError) as error:
        MModeSimulator().solve(request)  # type: ignore[arg-type]
    assert error.value.issues[0].code == MMODE_SINGLE_FEED_CODE


@pytest.mark.parametrize("format_name", ["uvfits", "ms"])
def test_pyuvdata_exports_refuse_a_single_feed(
    tmp_path: Path, format_name: str
) -> None:
    from radiosim.io.result_format import ResultFormat

    simulator, _ = _run(tmp_path, _MIXED)
    options: dict[str, Any] = {
        "export_pol_convention": "sum",
        "export_feed_label_order": "x_east",
    }
    if format_name == "uvfits":
        options.update(uvfits_antenna_numbers="add_one", uvfits_precision="float64")
    with pytest.raises(UnsupportedFeedGeometryError, match="single feed"):
        _quiet(
            lambda: simulator.save(
                tmp_path / f"out.{format_name}",
                format=ResultFormat(format_name),
                **options,
            )
        )
    assert not (tmp_path / f"out.{format_name}").exists()
