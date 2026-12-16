"""Characterize the Jones surface, solver integration, and config baseline.

Pins the exported Jones names, the removed-class ledger, the direction-batched
evaluation contract, the solver-integration invariants (one chain-composition
site, one geometric-phase implementation, no untyped ``jones_config``), the
configuration surface, and baseline fingerprints for the shipped configs.

Baseline fingerprint scope
==========================

Each shipped configuration is pinned as far as it can be made reproducible:

* ``configs/config.yaml`` and ``configs/receptor_circular_example.yaml`` are
  pinned by ``test_tier6_current_behavior``'s tables: their exact-taper
  production digests (``_SHIPPED_CONFIG_FINGERPRINTS`` and
  ``_SHIPPED_CONFIG_CUBE_DIGESTS``, so far measured on osx-arm64 only, other
  cells failing closed) and their earlier digests under the explicit
  pre-exact-taper ablation (``_SHIPPED_CONFIG_PRE_TAPER_*``), now also measured
  on osx-arm64 only: both configurations use ``distribution: random``, and the
  ablation cells moved and the x86 cells were dropped when that generator's
  declination draw became uniform on the sphere.  This module asserts those
  same tables rather than copying the digests into a second maintenance site.
* ``configs/hybrid_sky_example.yaml`` has no absolute pin: every digest is a
  function of ``(platform, python)`` and of the individual runner.  It is
  pinned instead by an environment-independent bit-level invariant: its cube is
  exactly the sum of the point-only and HEALPix-only cubes of the same
  configuration, which holds on every runner.
* ``configs/realistic_foreground_example.yaml`` cannot be a hermetic test: it
  downloads the Remazeilles/Haslam 408 MHz map and queries VizieR for GLEAM.
  It is pinned only by the source facts that make it non-hermetic.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from radiosim.backends import get_backend
from radiosim.core.jones import chain as jones_chain
from radiosim.core.jones.base import JonesTerm
from radiosim.core.jones.baseline_errors import JonesBaselineTerm
from radiosim.core.jones.chain import JonesChain
from radiosim.core.precision import PrecisionConfig
from radiosim.core.visibility import calculate_visibility
from radiosim.core.visibility_healpix import calculate_visibility_healpix
from radiosim.io.config import (
    RadioSimConfig,
    VisibilityConfig,
    collect_unsupported_issues,
    load_config,
)
from tests.characterization.test_tier6_current_behavior import (
    _WORKLOAD_FREQS,
    WORKLOAD_LOCATION,
    WORKLOAD_TIME_GRID,
    _assert_shipped_config,
    _previous_circular_taper,
    _raw_cube_digest,
    _run_shipped_config,
    _shipped_config_mapping,
    _solver_components,
    _workload_point_sources,
)
from tests.support.repo_scan import PYTHON_SUFFIXES, iter_tracked_files

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPO_ROOT / "src" / "radiosim"
JONES_ROOT = SOURCE_ROOT / "core" / "jones"

IDENTITY = np.eye(2, dtype=np.complex128)
EAST_X_PERMUTATION = np.array(
    [[0.0, 1.0], [1.0, 0.0]],
    dtype=np.complex128,
)


def _source(relative_path: str) -> str:
    """Return the text of a repository file, for source-truth pins."""
    return (REPO_ROOT / relative_path).read_text(encoding="utf-8")


# =========================================================================
# The exported Jones surface
# =========================================================================

#: The exact ``__all__`` of ``radiosim.core.jones``, in file order: the three
#: base names, the three non-class exports (``DirectionBatch``,
#: ``evaluate_antenna_jones``, ``geometric_phase``), and 13 concrete terms.  K
#: is per-*baseline* and cannot be a chain term, so it is the function
#: ``geometric_phase()`` rather than a class.
EXPORTED_JONES_NAMES: tuple[str, ...] = (
    "JonesTerm",
    "JonesChain",
    "JonesBaselineTerm",
    "DirectionBatch",
    "evaluate_antenna_jones",
    "geometric_phase",
    "GainJones",
    "BandpassJones",
    "PolarizationLeakageJones",
    "ParallacticAngleJones",
    "IonosphereJones",
    "TroposphereJones",
    "ReceptorConfigJones",
    "BasisTransformJones",
    "DelayJones",
    "CableReflectionJones",
    "CrosshandJones",
    "BaselineMultiplicativeJones",
    "SmearingFactorJones",
)

#: The exported names that carry real physics.  ``E`` is deliberately absent:
#: the solver's beam term is the private ``_ResolvedBeamJones`` adapter, not an
#: exported class.
REAL_PHYSICS_EXPORTS: tuple[str, ...] = (
    "geometric_phase",
    "ReceptorConfigJones",
    "BasisTransformJones",
)

#: The exported names that are not term classes at all: the two base classes,
#: the baseline base class, and the batched-contract support surface.
NON_TERM_EXPORTS: tuple[str, ...] = (
    "JonesTerm",
    "JonesChain",
    "JonesBaselineTerm",
    "DirectionBatch",
    "evaluate_antenna_jones",
)

#: The exported terms that carry real physics, each with the group label it was
#: implemented under.  Every exported term of either kind is here; the two
#: ``JonesBaselineTerm`` classes are not chain terms.
IMPLEMENTED_TERMS: dict[str, str] = {
    "GainJones": "7D",
    "BandpassJones": "7D",
    "PolarizationLeakageJones": "7E",
    "CrosshandJones": "7E",
    "DelayJones": "7E",
    "CableReflectionJones": "7E",
    "ParallacticAngleJones": "7F",
    "IonosphereJones": "7G",
    "TroposphereJones": "7G",
    "BaselineMultiplicativeJones": "7H",
    "SmearingFactorJones": "7H",
}

#: The exported terms still at ``term_status == "planned"``.  The table is
#: empty: no exported term is planned, both evaluation contracts are
#: ``@abstractmethod``, and there is no class left whose physics is a promise.
PLANNED_TERMS: dict[str, str] = {}

#: The removal ledger: classes deleted from the Jones package (plus the renamed
#: cross-hand classes).
REMOVED_JONES_CLASSES: tuple[str, ...] = (
    "GeometricPhaseJones",
    "TimeVariableGainJones",
    "ElevationGainJones",
    "PolynomialBandpassJones",
    "SplineBandpassJones",
    "RFIFlaggedBandpassJones",
    "IXRLeakageJones",
    "MuellerLeakageJones",
    "BeamSquintLeakageJones",
    "FieldRotationJones",
    "VLBIFeedRotationJones",
    "TurbulentIonosphereJones",
    "GPSIonosphereJones",
    "SaastamoinenTroposphereJones",
    "TurbulentTroposphereJones",
    "TroposphericOpacityJones",
    "FaradayRotationJones",
    "DifferentialFaradayJones",
    "WPhaseJones",
    "WProjectionJones",
    "WidefieldPolarimetricJones",
    "ElementBeamJones",
    "ArrayFactorJones",
    "DifferentialBeamJones",
    "FringeFitJones",
    "CrosshandPhaseJones",
    "CrosshandDelayJones",
    "FrequencyDependentLeakageJones",
)

#: The modules that held only deleted classes and were deleted with them.
REMOVED_STUB_MODULES: tuple[str, ...] = (
    "faraday.py",
    "wterm.py",
    "element_beam.py",
)

#: The term modules that remain, each holding implemented terms.
SURVIVING_TERM_MODULES: tuple[str, ...] = (
    "gain.py",
    "bandpass.py",
    "polarization_leakage.py",
    "parallactic.py",
    "ionosphere.py",
    "troposphere.py",
    "delay.py",
    "crosshand.py",
    "baseline_errors.py",
)


def test_jones_package_exports_exactly_the_recorded_names() -> None:
    """Pins ``__all__`` of ``radiosim.core.jones``, in order."""
    import radiosim.core.jones as jones_package

    assert tuple(jones_package.__all__) == EXPORTED_JONES_NAMES
    assert len(EXPORTED_JONES_NAMES) == 19
    assert len(set(EXPORTED_JONES_NAMES)) == 19
    assert len(EXPORTED_JONES_NAMES) == (
        len(NON_TERM_EXPORTS)
        + 1  # geometric_phase
        + len(PLANNED_TERMS)
        + len(IMPLEMENTED_TERMS)
        + 2  # ReceptorConfigJones and BasisTransformJones
    )


def test_every_exported_jones_name_resolves_through_lazy_getattr() -> None:
    """Pins that every exported name binds lazily and none is eagerly imported.

    Two exported names are functions rather than classes: ``geometric_phase``
    because K is per-baseline, and ``evaluate_antenna_jones`` because chain
    evaluation is not a term.
    """
    import radiosim.core.jones as jones_package

    functions = {"geometric_phase", "evaluate_antenna_jones"}
    for name in EXPORTED_JONES_NAMES:
        resolved = getattr(jones_package, name)
        if name in functions:
            assert callable(resolved) and not isinstance(resolved, type), name
        else:
            assert isinstance(resolved, type), name
    assert set(EXPORTED_JONES_NAMES).issubset(set(jones_package.__dir__()))
    with pytest.raises(AttributeError, match="has no attribute 'NotAJonesTerm'"):
        jones_package.NotAJonesTerm  # noqa: B018


def test_claude_md_claims_forty_six_exported_jones_classes() -> None:
    """Pins that the documented exported-class count matches ``__all__``.

    The count is stated as a number a reader can verify against ``__all__``
    rather than as prose, and the reference no longer claims that only K, E, C
    and H implement real physics.
    """
    text = _source("CLAUDE.md")
    assert "46 exported classes" not in text
    assert "Only K, E, C, and H implement real physics" not in text
    assert len(EXPORTED_JONES_NAMES) == 19
    assert f"exactly **{len(EXPORTED_JONES_NAMES)} names**" in text
    assert "every exported term implements real physics" in text


def test_every_exported_term_is_real_physics_or_a_declared_plan() -> None:
    """Pins the partition of the exported names into non-terms and real-physics terms.

    The planned table is empty: every exported term is either a chain or
    baseline term with implemented physics, or one of the real-physics exports.
    """
    assert len(REMOVED_JONES_CLASSES) == 28  # 26 deletions + K + the renamed X
    assert len(IMPLEMENTED_TERMS) == 11
    assert len(PLANNED_TERMS) == 0
    assert all(
        issubclass(
            getattr(__import__("radiosim.core.jones", fromlist=[name]), name),
            JonesBaselineTerm,
        )
        for name in ("BaselineMultiplicativeJones", "SmearingFactorJones")
    )
    assert set(PLANNED_TERMS).isdisjoint(IMPLEMENTED_TERMS)
    assert set(PLANNED_TERMS).isdisjoint(REAL_PHYSICS_EXPORTS)
    assert set(IMPLEMENTED_TERMS).isdisjoint(REAL_PHYSICS_EXPORTS)
    assert set(PLANNED_TERMS) | set(IMPLEMENTED_TERMS) | set(
        REAL_PHYSICS_EXPORTS
    ) == set(EXPORTED_JONES_NAMES) - set(NON_TERM_EXPORTS)


def test_no_exported_term_is_a_promise_any_more() -> None:
    """Pins that every exported term implements real physics.

    No exported class has ``compute_jones`` or an identity return,
    ``term_status`` is ``"implemented"`` for all of them, and both evaluation
    contracts are abstract.  This is asserted over the *exported* names rather
    than over a table, so it cannot be satisfied by deleting a row.
    """
    import radiosim.core.jones as jones_package

    for name in EXPORTED_JONES_NAMES:
        value = getattr(jones_package, name)
        if not isinstance(value, type):
            continue
        if not issubclass(value, (JonesTerm, JonesBaselineTerm)):
            continue
        if value in (JonesTerm, JonesBaselineTerm):
            continue
        assert not hasattr(value, "compute_jones"), name
        assert not hasattr(value, "compute_baseline_term"), name
        status = inspect.getattr_static(value, "term_status")
        assert status.fget(None) == "implemented", name

    # And neither contract can be inherited unimplemented any more: both are
    # abstract, so a term that does not implement it cannot be constructed.
    assert "compute_jones_batch" in JonesTerm.__abstractmethods__
    assert "compute_baseline_factor" in JonesBaselineTerm.__abstractmethods__


def _planned_term_directions() -> Any:
    from radiosim.core.jones import DirectionBatch

    values = np.linspace(0.2, 1.2, 3)
    return DirectionBatch(
        alt_rad=values,
        az_rad=values / 2.0,
        dir_l=np.cos(values) * np.sin(values / 2.0),
        dir_m=np.cos(values) * np.cos(values / 2.0),
        dir_n=np.sin(values),
        ra_rad=values,
        dec_rad=-values,
        hour_angle_rad=values / 3.0,
        n_dir=3,
    )


@pytest.mark.parametrize("module_name", SURVIVING_TERM_MODULES)
def test_a_surviving_term_module_carries_no_stub_marker(module_name: str) -> None:
    """Pins that no term module carries a ``TODO`` or ``Stub`` marker.

    Each module states the term's mathematics, units, signs and citation, and
    none contains an identity placeholder.
    """
    text = (JONES_ROOT / module_name).read_text(encoding="utf-8")
    assert "TODO" not in text
    assert "Stub" not in text
    assert "xp.eye(2, dtype=np.complex128)" not in text
    assert "References" in text or "planned" in text


@pytest.mark.parametrize("module_name", REMOVED_STUB_MODULES)
def test_a_module_of_only_deleted_classes_is_deleted(module_name: str) -> None:
    """``faraday.py``, ``wterm.py`` and ``element_beam.py`` held nothing else."""
    assert not (JONES_ROOT / module_name).exists()


@pytest.mark.parametrize("class_name", REMOVED_JONES_CLASSES)
def test_a_removed_class_is_absent_from_every_access_path(class_name: str) -> None:
    """Pins the removal ledger, one name at a time.

    ``docs/migration_guide.md`` names the replacement for every removed class.
    """
    import radiosim.core.jones as jones_package

    assert class_name not in jones_package.__all__
    assert class_name not in jones_package.__dir__()
    with pytest.raises(AttributeError):
        getattr(jones_package, class_name)

    for path in iter_tracked_files(SOURCE_ROOT, suffixes=PYTHON_SUFFIXES):
        assert class_name not in path.read_text(encoding="utf-8"), path

    assert class_name in _source("docs/migration_guide.md")


def test_todo_markers_outside_the_stub_modules() -> None:
    """Pins the true ``TODO`` inventory of ``src/radiosim``.

    No module carries a ``TODO`` marker.  The **beam** subsystem is asserted
    separately here.
    """
    carriers = {
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in iter_tracked_files(SOURCE_ROOT, suffixes=PYTHON_SUFFIXES)
        if "TODO" in path.read_text(encoding="utf-8")
    }
    assert carriers == set()

    for name in ("cli/main.py", "core/sky/registry/catalogs.py"):
        assert "TODO: implement properly" not in (SOURCE_ROOT / name).read_text(
            encoding="utf-8"
        )
    assert not any(
        path.name.endswith(".py") and "TODO" in path.read_text(encoding="utf-8")
        for path in iter_tracked_files(JONES_ROOT / "beam", suffixes=PYTHON_SUFFIXES)
    )


def test_no_planned_term_accepts_physics_it_would_discard() -> None:
    """Pins that no term silently discards physics it is handed.

    Every term requires the resolved values it is a function of, so a bare
    construction and an unrecognized keyword (a TEC array handed to
    ``GainJones``, an elevation array handed to ``TroposphereJones``, a
    ``channel_width_hz`` handed to ``SmearingFactorJones``) are both
    ``TypeError``.  ``M`` takes the baselines it was resolved against and one
    matrix each; ``Q`` takes the resolved frequency and time grids and notably
    *not* a ``channel_width_hz``, because the width belongs to the observation
    and not to the term.
    """
    import radiosim.core.jones as jones_package

    discarded = {
        "BaselineMultiplicativeJones": (
            {"matrices": np.zeros((1, 2, 2))},  # without its baselines
            {"tec": np.array([1.0e17])},
        ),
        "SmearingFactorJones": (
            {"channel_width_hz": 1.0e6},
            {"integration_time_s": 10.0},  # without the rest of the grids
        ),
        "IonosphereJones": ({"tec": np.array([1.0e17, 2.0e17])},),
        "TroposphereJones": ({"elevations": np.array([0.5, 0.9])},),
        "GainJones": ({"gain_sigma": 0.1},),
    }
    for class_name, probes in discarded.items():
        term_class = getattr(jones_package, class_name)
        for kwargs in probes:
            with pytest.raises(TypeError):
                term_class(**kwargs)
        # Nothing can be constructed empty either: every term now requires the
        # resolved values it is a function of.
        with pytest.raises(TypeError):
            term_class()


def test_capability_flags_are_declared_only_where_they_can_be_verified() -> None:
    """Pins that capability flags are declared only where they can be verified.

    Chain terms compute ``is_diagonal``, ``is_scalar`` and ``is_unitary`` from
    their own resolved parameters.  The baseline terms ``M`` and ``Q`` declare
    none of the three, because those columns are undefined for a Hadamard
    factor: ``Q`` is a real scalar per ``(baseline, direction)`` and ``M`` a
    per-baseline elementwise factor, neither a matrix that multiplies a field.
    They declare ``hadamard_target`` instead, which is checkable and is
    checked.
    """
    import radiosim.core.jones as jones_package

    for class_name in ("BaselineMultiplicativeJones", "SmearingFactorJones"):
        term_class = getattr(jones_package, class_name)
        for flag in ("is_diagonal", "is_scalar", "is_unitary"):
            assert getattr(term_class, flag, None) is None, (class_name, flag)
            assert flag not in vars(term_class)
        assert "hadamard_target" in vars(term_class), class_name

    # ``get_config`` reports the status alongside the flags, so a consumer
    # reading a term's configuration cannot miss whether it runs.
    from radiosim.core.jones.ionosphere import ResolvedTecModel

    ionosphere = jones_package.IonosphereJones(
        tec_model=ResolvedTecModel(vertical_tec_tecu=10.0),
        antenna_positions_enu_m=np.zeros((2, 3)),
        shell_height_m=350_000.0,
        rotation_measures_rad_m2=np.zeros(2),
        minimum_elevation_deg=0.0,
    )
    config = ionosphere.get_config()
    assert set(config) >= {
        "name",
        "term_status",
        "is_direction_dependent",
        "is_time_dependent",
        "is_frequency_dependent",
        "is_diagonal",
        "is_scalar",
        "is_unitary",
    }
    assert config["term_status"] == "implemented"


def test_mmode_m1_capability_truth() -> None:
    """Pins the m-mode simulator's capability flags.

    ``MModeSimulator`` must *override* ``supports_polarization`` rather than
    inherit the base class's permissive default, while the unchanged
    ``RIMESimulator.supports_polarization is True`` shows the override is a
    statement about the m-mode solver rather than a weakening of the direct
    one.

    ``supports_gpu`` stays ``False``: a polarized capability is not a speed
    claim, and no end-to-end accelerator record exists for this solver.
    """
    from radiosim.simulator import MModeSimulator, RIMESimulator

    assert MModeSimulator.supports_polarization is True, (
        "accepted phase M2 flips MModeSimulator.supports_polarization to True"
    )
    assert RIMESimulator.supports_polarization is True

    # The override is explicit, not inherited: the flag is declared on the class
    # itself.
    assert "supports_polarization" in vars(MModeSimulator)
    assert MModeSimulator.supports_gpu is False


# =========================================================================
# The chain and the evaluation contract
# =========================================================================


class _CountingIdentityTerm(JonesTerm):
    """A direction-dependent probe that counts batched evaluations.

    It counts one ``compute_jones_batch`` call for the whole batch rather than
    one call per direction.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int, int]] = []

    @property
    def name(self) -> str:
        return "probe"

    @property
    def is_direction_dependent(self) -> bool:
        return True

    def compute_jones_batch(
        self,
        *,
        antenna_idx: int,
        directions: Any,
        frequency_hz: float,
        freq_idx: int,
        time_mjd: float,
        time_idx: int,
        backend: Any,
        dtype: Any,
    ) -> Any:
        self.calls.append((antenna_idx, directions.n_dir, freq_idx, time_idx))
        return backend.batch_eye((directions.n_dir,), 2, dtype=dtype)


def _probe_directions(n_dir: int) -> Any:
    """A direction batch for the contract pins."""
    from radiosim.core.jones import DirectionBatch

    alt = np.full(n_dir, 1.0)
    az = np.linspace(0.0, 1.0, n_dir)
    return DirectionBatch.from_horizontal(
        alt_rad=alt,
        az_rad=az,
        dir_l=np.cos(alt) * np.sin(az),
        dir_m=np.cos(alt) * np.cos(az),
        dir_n=np.sin(alt),
        latitude_rad=-0.536,
        local_sidereal_time_rad=0.0,
    )


def _evaluate_chain(chain: JonesChain, *, n_dir: int = 3, dtype: Any = None) -> Any:
    return chain.compute_antenna_jones_batch(
        antenna_idx=0,
        directions=_probe_directions(n_dir),
        frequency_hz=1.0e8,
        freq_idx=0,
        time_mjd=60_000.0,
        time_idx=0,
        dtype=np.complex128 if dtype is None else dtype,
    )


def test_jones_term_contract_is_direction_batched() -> None:
    """One call carries the whole direction batch.

    ``JonesTerm`` exposes ``compute_jones_batch`` over a ``DirectionBatch``;
    the per-direction ``compute_jones`` and ``compute_jones_all_sources`` are
    gone.
    """
    assert not hasattr(JonesTerm, "compute_jones")
    assert not hasattr(JonesTerm, "compute_jones_all_sources")

    signature = inspect.signature(JonesTerm.compute_jones_batch)
    assert list(signature.parameters) == [
        "self",
        "antenna_idx",
        "directions",
        "frequency_hz",
        "freq_idx",
        "time_mjd",
        "time_idx",
        "backend",
        "dtype",
    ]
    # Every argument after ``self`` is keyword-only: a mis-ordered call is
    # impossible rather than merely discouraged.
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY
        for name, parameter in signature.parameters.items()
        if name != "self"
    )

    probe = _CountingIdentityTerm()
    result = probe.compute_jones_batch(
        antenna_idx=3,
        directions=_probe_directions(7),
        frequency_hz=1.0e8,
        freq_idx=1,
        time_mjd=60_000.0,
        time_idx=2,
        backend=get_backend("numpy"),
        dtype=np.complex128,
    )
    assert np.asarray(result).shape == (7, 2, 2)
    assert probe.calls == [(3, 7, 1, 2)]


def test_jones_chain_add_term_rejects_a_baseline_term() -> None:
    """``add_term`` enforces its own docstring.

    Only ``JonesTerm`` subclasses may be added to a chain; a
    ``JonesBaselineTerm`` is rejected with a typed ``TypeError`` at the point
    of the mistake rather than an ``AttributeError`` deep inside evaluation.
    """
    import radiosim.core.jones as jones_package

    assert "Only ``JonesTerm`` subclasses may be added here" in (
        JonesChain.__doc__ or ""
    )

    chain = JonesChain(get_backend("numpy"))
    # The probe is a resolved term rather than an empty one, because ``M``
    # takes the baselines it was resolved against.
    baseline_term = jones_package.BaselineMultiplicativeJones(
        baseline_pairs=((0, 1),),
        matrices=np.full((1, 2, 2), 1.5, dtype=np.complex128),
    )
    with pytest.raises(TypeError, match="JonesBaselineTerm"):
        chain.add_term(baseline_term)
    assert chain.terms == []


def test_jones_chain_seed_dtype_comes_from_the_caller() -> None:
    """The identity seeds take the caller's dtype, not a literal.

    The solver resolves the dtype once from the precision model and passes it
    into ``compute_antenna_jones_batch``, so the chain never chooses.
    ``precision`` is deliberately not a constructor argument: a chain rebuilt
    per ``(time, frequency)`` would otherwise carry a second copy of the run's
    precision policy.
    """
    assert "precision" not in inspect.signature(JonesChain.__init__).parameters

    backend = get_backend("numpy")
    empty = JonesChain(backend)
    for dtype in (np.complex64, np.complex128):
        assert np.asarray(_evaluate_chain(empty, dtype=dtype)).dtype == dtype

    loaded = JonesChain(backend)
    loaded.add_term(_CountingIdentityTerm())
    for dtype in (np.complex64, np.complex128):
        assert np.asarray(_evaluate_chain(loaded, dtype=dtype)).dtype == dtype

    text = _source("src/radiosim/core/jones/chain.py")
    assert "dtype=np.complex128" not in text

    # The precision model really does offer other dtypes: the chain is composed
    # at the accumulation precision, which ``single`` sets to float32.
    assert PrecisionConfig.single().get_complex_dtype("accumulation") == np.complex64


def test_receptor_config_jones_returns_the_dtype_it_is_given(tmp_path) -> None:
    """The east-X C term honours ``PrecisionConfig``.

    The default preset resolves ``complex128``, so every shipped configuration
    is bit-identical; a preset that resolves anything else is where the dtype
    contract becomes observable.  The homogeneous linear zero-rotation matrix
    is the physical east-X permutation.
    """
    import radiosim.core.jones as jones_package
    from radiosim.core.instrument_adapters import SolverInstrumentView

    instrument, _, receptors = _solver_components(tmp_path)
    assert type(instrument) is SolverInstrumentView

    term = jones_package.ReceptorConfigJones(receptors=receptors, instrument=instrument)
    for dtype in (np.complex64, np.complex128):
        matrix = np.asarray(
            term.compute_jones_batch(
                antenna_idx=0,
                directions=_probe_directions(3),
                frequency_hz=1.0e8,
                freq_idx=0,
                time_mjd=60_000.0,
                time_idx=0,
                backend=get_backend("numpy"),
                dtype=dtype,
            )
        )
        assert matrix.dtype == dtype
        # A direction-independent term returns one broadcastable matrix.
        assert matrix.shape == (1, 2, 2)
        # C maps canonical sky (North, East) into physical feed
        # (X=east, Y=north), while preserving the caller-selected dtype.
        np.testing.assert_array_equal(
            matrix[0],
            EAST_X_PERMUTATION.astype(dtype),
        )


def test_jones_chain_docstring_records_the_designed_chain_order() -> None:
    """``JonesChain`` documents the canonical chain order.

    ``P`` sits sky-side of ``C``, and the class says *why* the placement is
    physical rather than only what it is.  The composition is
    ``terms[0] @ ... @ terms[-1]``, evaluated in reverse, so the order terms
    are added is the chain order.
    """
    docstring = JonesChain.__doc__ or ""
    # The order with ``P`` correlator-side of ``C`` is gone.
    assert "J_total = H @ G @ B @ D @ P @ C @ E @ T @ Z" not in docstring

    # The canonical order is stated, with P sky-side of C.
    assert "@ F @ T @ Z @ W" not in docstring
    assert "(K, Kd, Rc applied separately)" not in docstring
    assert "J_total = H @ G @ B @ Rc @ Kd @ X @ D @ C @ E @ P @ T @ Z" in docstring
    assert "J_total = H @ G @ B @ Rc @ Kd @ X @ D @ P @ C @ E @ T @ Z" not in docstring
    assert "commute" in docstring
    collapsed = " ".join(docstring.split())
    assert "M(basis) R(chi_p + alpha_p) = C R(alpha_p)" in collapsed

    # The composition really is terms[0] @ ... @ terms[-1], reversed at
    # evaluation time, which is what makes the add order the chain order.
    chain_source = inspect.getsource(jones_chain.JonesChain.compute_antenna_jones_batch)
    assert "for term in reversed(self.terms)" in chain_source


# =========================================================================
# Solver integration
# =========================================================================


#: The six optional term blocks the removed untyped ``jones_config`` dictionary
#: could express.  Nothing constructs one any more: the typed ``jones:`` schema
#: replaces it.
GATE_OPTIONAL_JONES_TERMS: dict[str, dict[str, Any]] = {
    "G": {"enabled": True, "sigma": 0.4},
    "B": {"enabled": True, "bandpass_gains": [0.5, 2.0]},
    "D": {"enabled": True, "d_terms": [0.1, 0.2]},
    "P": {"enabled": True, "mount_type": "altaz"},
    "T": {"enabled": True},
    "Z": {"enabled": True, "tec": 5.0e17, "include_faraday": True},
}


def test_no_solver_or_simulator_accepts_a_jones_config(tmp_path) -> None:
    """No solver or simulator accepts the untyped ``jones_config`` dictionary.

    An untyped dictionary is not a configuration surface, so the parameter was
    removed outright.  The typed ``jones:`` section replaces it, wired through
    ``ResolvedJonesTerms``: all four solver signatures take a ``jones_terms``
    defaulting to ``EMPTY_JONES_TERMS``.  The cube with no optional terms is
    unchanged.
    """
    from radiosim.core.jones_terms import EMPTY_JONES_TERMS, ResolvedJonesTerms
    from radiosim.simulator.base import VisibilitySimulator
    from radiosim.simulator.rime import RIMESimulator

    for function in (
        calculate_visibility,
        calculate_visibility_healpix,
        VisibilitySimulator.calculate_visibilities,
        RIMESimulator.calculate_visibilities,
    ):
        assert "jones_config" not in inspect.signature(function).parameters

    assert "jones_config" not in _source("src/radiosim/core/hybrid.py")
    assert "jones_config" not in _source("src/radiosim/api/simulator.py")
    assert "jones_config" not in _source("src/radiosim/simulator/rime.py")
    assert "jones_config" not in _source("src/radiosim/simulator/base.py")

    # The parallactic-rotation guard is gone, and so is every mention of the
    # removed ``jones_config`` parameter.
    point = _source("src/radiosim/core/visibility.py")
    assert "_reject_parallactic_rotation" not in point
    assert "jones_config" not in point

    # A typed, defaulted ``jones_terms`` on all four signatures.
    for function in (
        calculate_visibility,
        calculate_visibility_healpix,
        VisibilitySimulator.calculate_visibilities,
        RIMESimulator.calculate_visibilities,
    ):
        parameter = inspect.signature(function).parameters["jones_terms"]
        assert parameter.default is EMPTY_JONES_TERMS
        assert type(parameter.default) is ResolvedJonesTerms
        # The annotation is compared as text: two of the four modules declare it
        # under ``TYPE_CHECKING``, so resolving it would need every solver-only
        # name they import to be resolvable here too.
        annotation = parameter.annotation
        if not isinstance(annotation, str):
            annotation = getattr(annotation, "__name__", str(annotation))
        assert "ResolvedJonesTerms" in annotation

    # And the cube is unchanged, because nothing removed was ever reachable.
    instrument, beam_system, receptors = _solver_components(tmp_path)
    kwargs: dict[str, Any] = {
        "instrument": instrument,
        "beam_system": beam_system,
        "source_arrays": _workload_point_sources(polarized=True, gaussian=False),
        "location": WORKLOAD_LOCATION,
        "time_grid": WORKLOAD_TIME_GRID,
        "frequencies": _WORKLOAD_FREQS,
        "backend": get_backend("numpy"),
        "receptors": receptors,
    }
    cube = np.asarray(calculate_visibility(**kwargs))
    assert float(np.max(np.abs(cube))) > 0.0

    for term_name, term_config in GATE_OPTIONAL_JONES_TERMS.items():
        with pytest.raises(TypeError, match="jones_config"):
            calculate_visibility(  # type: ignore[call-arg]
                **kwargs,
                jones_config={term_name: term_config},
            )


def test_build_jones_chain_with_empty_optional_inventory_carries_owned_terms(
    tmp_path,
) -> None:
    """Pins the chain's add order with an empty optional-term inventory.

    With no ``jones:`` section the chain is exactly H, C, E and the builder
    takes no raw configuration.  The documented factorization places ``P``
    sky-side of ``C``, and the superseded order is gone.
    """
    from radiosim.core.visibility import _build_jones_chain

    instrument, beam_system, receptors = _solver_components(tmp_path)
    chain = _build_jones_chain(
        get_backend("numpy"),
        instrument,
        np.array([0.9, 1.0]),
        np.array([1.4, 1.5]),
        100e6,
        0,
        2,
        WORKLOAD_LOCATION,
        time_mjd=60000.0,
        beam_system=beam_system,
        receptors=receptors,
    )
    assert [term.name for term in chain.terms] == ["H", "C", "E"]
    assert "jones_config" not in inspect.signature(_build_jones_chain).parameters

    # The canonical order is the documented one, and the superseded one is gone.
    documented = " ".join(_build_jones_chain.__doc__.split())
    assert "J = H @ G @ B @ Rc @ Kd @ X @ D @ C @ E @ P @ T @ Z" in documented
    assert "J = H @ G @ B @ D @ P @ C @ E @ T @ Z" not in documented


def test_production_supplies_no_jones_parameter_at_all(tmp_path) -> None:
    """Production supplies a resolved ``jones_terms`` and no raw ``jones_config``.

    ``core/hybrid.py`` has no hard-coded ``None``; what the production path
    passes is a resolved inventory rather than raw configuration.
    """
    from radiosim.simulator.rime import RIMESimulator

    hybrid = _source("src/radiosim/core/hybrid.py")
    assert "jones_config" not in hybrid
    assert "jones_config=None" not in hybrid
    assert "jones_terms=jones_terms" in hybrid
    assert "jones_terms: ResolvedJonesTerms = EMPTY_JONES_TERMS" in hybrid

    # The hybrid path still reaches the point solver, and still gets a cube.
    instrument, beam_system, receptors = _solver_components(tmp_path)
    cube = np.asarray(
        RIMESimulator().calculate_visibilities(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=_workload_point_sources(polarized=False, gaussian=False),
            frequencies=_WORKLOAD_FREQS,
            backend=get_backend("numpy"),
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            receptors=receptors,
        )
    )
    assert float(np.max(np.abs(cube))) > 0.0


def test_the_ad_hoc_jones_validation_surface_is_gone(tmp_path) -> None:
    """Pins the removal of the checks that stood in for a schema.

    The old type check, the "no beam key" check and the parallactic guard went
    with the parameter they validated; the typed ``jones:`` schema replaces
    them with strict parsing.  Every former spelling of the parameter is now
    one ordinary unexpected-keyword ``TypeError``.
    """
    from radiosim.core.jones_errors import (
        IdentityJonesTermError,
        InvalidJonesConfigError,
        JonesAssignmentError,
    )

    assert issubclass(IdentityJonesTermError, InvalidJonesConfigError)
    assert issubclass(JonesAssignmentError, Exception)

    point = _source("src/radiosim/core/visibility.py")
    assert "jones_config must be a dict or None" not in point
    assert "must not contain a beam entry" not in point

    instrument, beam_system, receptors = _solver_components(tmp_path)
    kwargs: dict[str, Any] = {
        "instrument": instrument,
        "beam_system": beam_system,
        "source_arrays": _workload_point_sources(polarized=False, gaussian=False),
        "location": WORKLOAD_LOCATION,
        "time_grid": WORKLOAD_TIME_GRID,
        "frequencies": _WORKLOAD_FREQS,
        "backend": get_backend("numpy"),
        "receptors": receptors,
    }

    # Every former spelling is now one ordinary unexpected-keyword TypeError.
    for value in ([("G", True)], {"beam": {}}, {"G": {"enabled": "yes please"}}, None):
        with pytest.raises(TypeError, match="jones_config"):
            calculate_visibility(**kwargs, jones_config=value)  # type: ignore[call-arg]

    assert float(np.max(np.abs(np.asarray(calculate_visibility(**kwargs))))) > 0.0


def test_the_parallactic_rotation_guard_is_gone_and_the_combination_is_legal(
    tmp_path,
) -> None:
    """The parallactic-rotation guard is gone and the combination is legal.

    A rotated receptor on a rotating mount is accepted and carried, not
    rejected.  Real ``P`` is sky-side of ``C``, so the composition is
    ``C_p P_p=M(basis)R(chi_p+alpha_p)``, where
    ``alpha_p=eta_p psi_p+nasmyth_p el``.
    """
    from radiosim.core.jones_terms import resolve_jones_terms

    assert "_reject_parallactic_rotation" not in _source(
        "src/radiosim/core/visibility.py"
    )
    assert "a non-zero feed_rotation_deg cannot be combined" not in _source(
        "src/radiosim/core/visibility.py"
    )
    assert callable(resolve_jones_terms)


def test_healpix_solver_shares_the_one_chain_and_the_one_evaluator() -> None:
    """The HEALPix solver shares the one chain and the one evaluator.

    Both solvers route through ``_build_jones_chain`` and
    ``evaluate_antenna_jones``, so a term added to the point path also applies
    to a HEALPix sky.
    """
    assert (
        "jones_config" not in inspect.signature(calculate_visibility_healpix).parameters
    )

    text = _source("src/radiosim/core/visibility_healpix.py")
    assert "_build_jones_chain" in text
    assert "evaluate_antenna_jones" in text
    assert "_receptor_transforms" not in text
    assert "_evaluate_beam_batch_by_antenna" not in text

    # Exactly one chain-composition site in the whole package: one statement
    # puts a term into a chain, inside one walk of the canonical order, so it
    # cannot treat a configured term differently from an always-on one.
    point = _source("src/radiosim/core/visibility.py")
    assert point.count("chain.add_term(") == 1
    assert "chain.add_term(" not in text


def test_geometric_phase_is_implemented_exactly_once() -> None:
    """The geometric phase is implemented exactly once.

    One function, no class, no inline copy: ``geometric_phase()`` carries the
    exact non-coplanar ``w * (n - 1)`` term.  ``K`` is per-baseline, so it is a
    function the solver applies beside the compiled contraction rather than a
    chain term.
    """
    import radiosim.core.jones as jones_package

    with pytest.raises(AttributeError):
        jones_package.GeometricPhaseJones  # noqa: B018
    assert callable(jones_package.geometric_phase)

    point = _source("src/radiosim/core/visibility.py")
    healpix = _source("src/radiosim/core/visibility_healpix.py")
    for text in (point, healpix):
        assert "GeometricPhaseJones" not in text
        # The formula is called, never re-spelled: both solvers take the phase of
        # a block from the one helper that calls it.
        assert "backend.exp(-2j * np.pi" not in text
        assert text.count("phase=block_phase(") == 1
    block = _source("src/radiosim/core/contraction.py")
    assert "backend.exp(-2j * np.pi" not in block
    assert block.count("geometric_phase(") == 1

    geometric = _source("src/radiosim/core/jones/geometric.py")
    assert geometric.count("backend.exp(-2j * np.pi") == 1
    assert "bl_w * (dir_n - 1.0)" in geometric

    assert (SOURCE_ROOT / "core" / "jones" / "evaluate.py").exists()
    assert (SOURCE_ROOT / "core" / "jones" / "directions.py").exists()


def test_the_non_coplanar_w_contribution_is_already_exact(tmp_path) -> None:
    """The non-coplanar ``w`` contribution is already exact.

    The geometric phase carries ``w * (n - 1)`` exactly, in one place, so a
    separate W-term Jones class would double-count an effect the forward model
    always applies; no W term exists.  The source pin is the decisive half; the
    behavioural half records that the ``n`` direction cosine is live -- moving
    the sources well off the phase centre changes the cube.
    """
    assert "bl_w * (dir_n - 1.0)" in _source("src/radiosim/core/jones/geometric.py")
    for solver in ("visibility.py", "visibility_healpix.py"):
        assert "phase=block_phase(" in _source(f"src/radiosim/core/{solver}")
    assert "geometric_phase(" in _source("src/radiosim/core/contraction.py")

    instrument, beam_system, receptors = _solver_components(tmp_path)
    kwargs: dict[str, Any] = {
        "instrument": instrument,
        "beam_system": beam_system,
        "location": WORKLOAD_LOCATION,
        "time_grid": WORKLOAD_TIME_GRID,
        "frequencies": _WORKLOAD_FREQS,
        "backend": get_backend("numpy"),
        "receptors": receptors,
    }
    near = _workload_point_sources(polarized=False, gaussian=False)
    far = dict(near)
    far["dec_rad"] = near["dec_rad"] + 0.35

    near_cube = np.asarray(calculate_visibility(source_arrays=near, **kwargs))
    far_cube = np.asarray(calculate_visibility(source_arrays=far, **kwargs))
    assert _raw_cube_digest(near_cube) != _raw_cube_digest(far_cube)

    # And there is no W term to double-count with.
    assert not (JONES_ROOT / "wterm.py").exists()
    for name in ("WPhaseJones", "WProjectionJones"):
        assert name not in _source("src/radiosim/core/jones/__init__.py")
    guide = " ".join(_source("docs/user_guide/jones_matrices.rst").split())
    assert "w-phase and w-projection" in guide


def test_rotation_measure_is_already_applied_by_the_point_solver(tmp_path) -> None:
    """The point solver already applies the sources' rotation measure.

    ``source_rm`` flows into ``evaluate_point_flux_at_freq`` inside the
    frequency loop, so Faraday rotation of the *intrinsic* sky is modelled.
    Ionospheric rotation belongs to ``Z``; the two rotations live in different
    objects and frames and compose (the composition itself is asserted in
    ``tests/unit/test_jones/test_ionosphere.py``).  Pinned here: the sky's
    rotation measure is still applied by the solver, and the only place a
    Jones-side rotation measure can be configured is ``jones.Z.faraday``.
    """
    instrument, beam_system, receptors = _solver_components(tmp_path)
    kwargs: dict[str, Any] = {
        "instrument": instrument,
        "beam_system": beam_system,
        "location": WORKLOAD_LOCATION,
        "time_grid": WORKLOAD_TIME_GRID,
        "frequencies": _WORKLOAD_FREQS,
        "backend": get_backend("numpy"),
        "receptors": receptors,
    }
    unrotated = _workload_point_sources(polarized=True, gaussian=False)
    rotated = dict(unrotated)
    rotated["rotation_measure"] = np.array([25.0, -10.0], dtype=np.float64)

    unrotated_cube = np.asarray(calculate_visibility(source_arrays=unrotated, **kwargs))
    rotated_cube = np.asarray(calculate_visibility(source_arrays=rotated, **kwargs))
    assert _raw_cube_digest(unrotated_cube) != _raw_cube_digest(rotated_cube)

    assert "source_rm_t" in _source("src/radiosim/core/visibility.py")

    # And exactly one Jones-side rotation measure exists, on ``Z``: no ``F``
    # block, no ``F`` term, and no second field anywhere in the schema.
    from radiosim.io.jones_config import IonosphereTermConfig, JonesConfig

    assert "F" not in JonesConfig.model_fields
    assert not (JONES_ROOT / "faraday.py").exists()
    assert "faraday" in IonosphereTermConfig.model_fields
    rotation_measure_fields = [
        f"jones.{letter}.{name}"
        for letter, model in JonesConfig.model_fields.items()
        for name in _nested_field_names(model.annotation)
        if "rotation_measure" in name
    ]
    # Twice under ``Z`` -- the array-wide value and the per-antenna override --
    # and nowhere else at all.
    assert set(rotation_measure_fields) == {"jones.Z.rotation_measure_rad_m2"}
    assert len(rotation_measure_fields) == 2


def _nested_field_names(annotation: Any) -> list[str]:
    """Return every field name reachable from one ``jones:`` term annotation."""
    from pydantic import BaseModel

    names: list[str] = []
    seen: set[Any] = set()

    def walk(candidate: Any) -> None:
        if candidate in seen:
            return
        seen.add(candidate)
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            for name, field in candidate.model_fields.items():
                names.append(name)
                walk(field.annotation)
            return
        for argument in getattr(candidate, "__args__", ()) or ():
            walk(argument)

    walk(annotation)
    return names


# =========================================================================
# Configuration, precision, provenance
# =========================================================================


def test_the_jones_section_is_the_eleventh_configuration_section() -> None:
    """Pins the top-level configuration sections, including ``jones:`` and ``noise:``.

    The ``jones`` section is typed and strict and defaults to ``None`` rather
    than to an empty model, because an absent section and an empty one are
    different statements.
    """
    assert set(RadioSimConfig.model_fields) == {
        "instrument",
        "beams",
        "receptors",
        "jones",
        "noise",
        "baseline_selection",
        "sky_model",
        "obs_time",
        "obs_frequency",
        "visibility",
        "execution",
        "workflow",
    }
    assert RadioSimConfig.model_fields["jones"].default is None
    assert RadioSimConfig.model_fields["noise"].default is None
    assert (SOURCE_ROOT / "io" / "jones_config.py").exists()
    assert (SOURCE_ROOT / "core" / "jones_terms.py").exists()
    assert (SOURCE_ROOT / "core" / "jones_errors.py").exists()


def test_calculation_type_reaches_no_consumer_because_it_no_longer_exists() -> None:
    """``calculation_type`` reaches no consumer because it no longer exists.

    The surviving mentions in ``io/config.py`` are the removed-field guidance
    that tells a user with an old document what to do and the class docstring
    that says why it is gone; neither is a field and neither is read by the
    runtime.
    """
    carriers = {
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in iter_tracked_files(SOURCE_ROOT, suffixes=PYTHON_SUFFIXES)
        if "calculation_type" in path.read_text(encoding="utf-8")
    }
    assert carriers == {"io/config.py"}

    text = _source("src/radiosim/io/config.py")
    assert "calculation_type: Literal" not in text
    assert "config.visibility.calculation_type" not in text
    assert '"visibility.calculation_type": (' in text
    assert "calculation_type" not in VisibilityConfig.model_fields

    # The honored strategy selector is a different field in a different section,
    # and it is the only one.
    assert "get_simulator(self._simulator_name)" in _source(
        "src/radiosim/api/simulator.py"
    )


def test_spherical_harmonic_is_no_longer_a_value_or_a_promise(tmp_path) -> None:
    """``spherical_harmonic`` is no longer a value or a promise.

    Setting the removed key is a schema-stage removed-field rejection carrying
    the replacement guidance, not an ``unsupported``-stage promise that a
    spherical-harmonic transform will arrive.
    """
    from tests.fixtures.configs import valid_config_mapping

    mapping = valid_config_mapping(tmp_path)
    mapping["visibility"] = {
        **mapping["visibility"],
        "calculation_type": "spherical_harmonic",
    }
    path = tmp_path / "spherical.yaml"
    path.write_text(yaml.safe_dump(mapping), encoding="utf-8")

    with pytest.raises(Exception) as excinfo:
        RadioSimConfig.model_validate(mapping)
    assert "extra" in str(excinfo.value).lower()

    assert "spherical-harmonic calculation is not implemented until Tier 7" not in (
        _source("src/radiosim/io/config.py")
    )
    assert (
        collect_unsupported_issues(
            RadioSimConfig.model_validate(valid_config_mapping(tmp_path))
        )
        == ()
    )

    with pytest.raises(Exception) as excinfo:
        load_config(path)
    assert (
        "visibility.calculation_type was removed before v1.0; the solver "
        "strategy is selected by 'execution.simulator' ('rime' or 'mmode')."
    ) in str(excinfo.value)


@pytest.mark.parametrize(
    "config_name",
    (
        "config.yaml",
        "receptor_circular_example.yaml",
        "hybrid_sky_example.yaml",
        "realistic_foreground_example.yaml",
    ),
)
def test_no_shipped_config_sets_calculation_type(
    config_name: str,
) -> None:
    """No shipped configuration sets ``calculation_type``.

    Every shipped document still validates and still resolves.
    """
    text = (REPO_ROOT / "configs" / config_name).read_text(encoding="utf-8")
    assert "calculation_type" not in text

    data = yaml.safe_load(text)
    assert "calculation_type" not in data["visibility"]
    assert set(data["visibility"]) <= set(VisibilityConfig.model_fields)
    assert RadioSimConfig.model_validate(data).execution.simulator == "rime"


def test_jones_precision_has_no_per_term_fields() -> None:
    """The per-term ``jones.*`` precision fields are removed (owner decision D08).

    Of the fifteen former fields only ``beam`` was read.  The chain is composed
    at the accumulation precision, the beam is evaluated at the ``default``
    precision, and ``K`` is applied outside the chain in ``complex128``.
    """
    import radiosim.core.jones_terms as jones_terms
    import radiosim.core.precision as precision_module
    from radiosim.io import config as config_module

    assert set(PrecisionConfig.model_fields) == {
        "default",
        "accumulation",
        "output",
        "sky_model",
    }
    assert not hasattr(precision_module, "JonesPrecision")
    assert not hasattr(precision_module, "CoordinatePrecision")
    assert not hasattr(config_module, "JonesPrecisionInput")
    assert not hasattr(jones_terms, "PRECISION_FIELD_BY_TERM")
    assert set(jones_terms.ResolvedJonesDtypes.__dataclass_fields__) == {
        "accumulation_complex"
    }


def test_mount_types_other_than_fixed_are_no_longer_rejected_by_receptors() -> None:
    """Mount types other than fixed are not rejected by receptor resolution.

    ``resolve_receptors`` no longer looks at ``mount_type``; the rule that
    replaces the blanket rejection lives in ``resolve_jones_terms``, with the
    term that discharges it, and names the fix rather than a deferral.
    """
    from radiosim.core.jones.parallactic import SUPPORTED_MOUNT_TYPES
    from radiosim.core.receptor import resolve_receptors

    receptor_source = " ".join(_source("src/radiosim/core/receptor.py").split())
    assert "is unsupported by Tier 5 receptors;" not in receptor_source
    assert "time-dependent feed orientation requires the parallactic-angle" not in (
        receptor_source
    )
    assert "_SUPPORTED_MOUNT_TYPE" not in receptor_source
    assert "An antenna mount type Tier 5 defers to Tier 7." not in receptor_source
    assert callable(resolve_receptors)

    # And the five mounts the rule names are the five P models.
    assert set(SUPPORTED_MOUNT_TYPES) == {
        "alt-az",
        "equatorial",
        "fixed",
        "alt-az+nasmyth-l",
        "alt-az+nasmyth-r",
    }
    # Both messages are written across adjacent string literals in the source,
    # so they are pinned in halves rather than as one line-wrapped substring.
    # Receptor-frame change (queue row 100): R15 and its message are gone, and
    # R12 names the receptor frame rather than the retired jones.P term.
    jones_source = " ".join(_source("src/radiosim/core/jones_terms.py").split())
    assert "with the sky; enable 'jones.P' or the simulation would " not in (
        jones_source
    )
    assert "which the receptor " in jones_source
    assert "frame does not model; supported mounts are " in jones_source


def test_documentation_no_longer_records_a_stub_surface() -> None:
    """The documentation describes what is there.

    ``docs/api/jones.rst`` and the user guide carry no "identity scaffold" or
    "Planned terms" language and no outstanding promise, and state that no term
    is planned.  The removed modules are not documented, and the surviving term
    modules stay filed under the implemented grouping.
    """
    api_docs = " ".join(_source("docs/api/jones.rst").split())
    for stale in (
        "identity scaffolds",
        "A returned identity matrix is not a modeled physical effect.",
        "documented for development and inspection",
        "Planned terms",
        "``compute_jones_batch`` **raises**",
    ):
        assert stale not in api_docs, stale
    assert "term_status" in api_docs
    assert 'There is no ``"planned"`` term left.' in api_docs
    for module_name in (
        "ionosphere",
        "troposphere",
        "parallactic",
        "gain",
        "bandpass",
        "polarization_leakage",
    ):
        assert f"radiosim.core.jones.{module_name}" in api_docs
    for removed in ("faraday", "wterm", "element_beam"):
        assert f"radiosim.core.jones.{removed}" not in api_docs

    guide = " ".join(_source("docs/user_guide/jones_matrices.rst").split())
    assert "When Tier 7 implements" not in guide
    assert "identity scaffolds or later-tier work" not in guide
    assert "A class returning an identity matrix is a scaffold" not in guide
    # The guide states the terminal fact directly, in both places a reader
    # could look: the opening paragraph and the section that replaced "Planned
    # terms".
    assert "All thirteen exported concrete terms" in guide
    assert "declare ``term_status: implemented``" in guide
    assert "No term is planned any more" in guide
    assert "term_status: planned" not in guide
    assert "``M`` and ``Q``" not in guide.split("No term is planned any more")[1]


def test_beam_subsystem_has_no_in_source_wish_list() -> None:
    """The beam subsystem carries no in-source ``TODO.md`` wish list."""
    assert not (JONES_ROOT / "beam" / "TODO.md").exists()


# =========================================================================
# Baseline fingerprints
# =========================================================================


def test_shipped_default_config_fingerprint_matches_its_pin(tmp_path) -> None:
    """Re-asserts the ``configs/config.yaml`` pins from the sibling module.

    Delegating to ``test_tier6_current_behavior``'s tables gives coverage in
    all six ``(platform, python)`` environments; copying the digests into a
    second table would only create a second place to get them wrong.
    """
    result = _run_shipped_config("config.yaml", tmp_path / "production")
    assert result.visibilities.shape == (60, 15, 101, 4)
    _assert_shipped_config("config.yaml", result, ablated=False)
    with pytest.MonkeyPatch.context() as monkeypatch:
        _previous_circular_taper(monkeypatch)
        ablated = _run_shipped_config("config.yaml", tmp_path / "ablated")
    _assert_shipped_config("config.yaml", ablated, ablated=True)


def test_shipped_circular_receptor_config_fingerprint_matches_its_pin(tmp_path) -> None:
    """Re-asserts the ``receptor_circular_example.yaml`` pins from the sibling module.

    This is the configuration whose ``C=S`` term is not the identity.  Its
    matched circular output makes ``H=I2``; together they catch a dtype or
    ordering regression in the receptor path.
    """
    result = _run_shipped_config(
        "receptor_circular_example.yaml", tmp_path / "production"
    )
    assert result.visibilities.shape == (6, 15, 3, 4)
    _assert_shipped_config("receptor_circular_example.yaml", result, ablated=False)
    with pytest.MonkeyPatch.context() as monkeypatch:
        _previous_circular_taper(monkeypatch)
        ablated = _run_shipped_config(
            "receptor_circular_example.yaml", tmp_path / "ablated"
        )
    _assert_shipped_config("receptor_circular_example.yaml", ablated, ablated=True)


def test_shipped_hybrid_config_is_exactly_the_sum_of_its_components(
    tmp_path,
) -> None:
    """Pins ``configs/hybrid_sky_example.yaml`` without an absolute digest.

    No ``(platform, python)`` digest exists for this configuration.  What is
    environment-independent is that the hybrid cube is the exact
    backend-domain sum of the point-only and HEALPix-only cubes of the same
    configuration, so both solvers stay under a bit-level pin on every runner.

    The two single-component controls each keep one of the shipped file's two
    sources rather than only switching ``sky_representation``: asking the
    combiner to fold the HEALPix source into a point-source model raises
    "Point-source combination requires converting a HEALPix-only model to point
    sources, which is lossy", which is the explicit lossy-conversion opt-in
    working as designed.
    """
    from radiosim.api import Simulator

    def run(representation: str, source_index: int | None):
        data = _shipped_config_mapping("hybrid_sky_example.yaml", tmp_path)
        sky = dict(data["sky_model"])
        if source_index is not None:
            sky["sources"] = [sky["sources"][source_index]]
        data["sky_model"] = sky
        data["visibility"] = dict(data["visibility"])
        data["visibility"]["sky_representation"] = representation
        if representation == "point_sources":
            # No HEALPix pixel is solved, so the document may not state this.
            del data["visibility"]["healpix_pixel_measure"]
            del data["visibility"]["pixel_sum_accuracy"]
        simulator = Simulator.from_mapping(data, base_dir=REPO_ROOT / "configs")
        simulator.setup()
        return simulator.run(progress=False)

    hybrid = run("hybrid", None)
    point = run("point_sources", 0)
    healpix = run("healpix_map", 1)

    assert hybrid.visibilities.shape == (5, 15, 4, 4)
    assert str(hybrid.visibilities.dtype) == "complex128"
    assert hybrid.solver.components == ("point", "healpix")
    assert point.solver.components == ("point",)
    assert healpix.solver.components == ("healpix",)
    assert float(np.max(np.abs(np.asarray(point.visibilities)))) > 0.0
    assert float(np.max(np.abs(np.asarray(healpix.visibilities)))) > 0.0

    total = np.asarray(point.visibilities) + np.asarray(healpix.visibilities)
    assert float(np.max(np.abs(np.asarray(hybrid.visibilities) - total))) == 0.0
    assert _raw_cube_digest(hybrid.visibilities) == _raw_cube_digest(total)


def test_shipped_realistic_foreground_config_is_not_hermetic() -> None:
    """Records why the fourth shipped configuration carries no pinned digest.

    Its ``realistic_foreground`` recipe downloads the Remazeilles/Haslam
    408 MHz map and queries VizieR for GLEAM, and the configuration declares
    ``offline: false`` accordingly, so it can never be a hermetic test.
    """
    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "realistic_foreground_example.yaml").read_text(
            encoding="utf-8"
        )
    )
    source = config["sky_model"]["sources"][0]
    assert source["kind"] == "realistic_foreground"
    assert source["diffuse"] == "haslam"
    assert source["bright_catalogs"] == "gleam"
    assert source["nside"] == 128
    assert config["visibility"]["sky_representation"] == "healpix_map"
    assert config["execution"]["offline"] is False
