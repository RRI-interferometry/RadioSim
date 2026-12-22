"""Characterization pins for the m-mode solver families.

Four families are pinned through the public solve path:

.. code-block:: text

    mmode_single_scalar_mode
    mmode_point_stokes_i
    mmode_point_full_stokes
    mmode_circular_receptor

Each family records the raw cube, ``scientific_sha256``, solver snapshot,
ERA/UTC grid, harmonic index table, and input identity.  The grid and
input-identity digests use the namespaced domains
``radiosim.sci004.characterization-time.v1`` and
``radiosim.sci004.characterization-input.v1``, computed from the retained
``SimulationResult`` exactly as the strict validator re-derives them; the
solver-internal domains do not apply to a result-derived record.

The public solve path supports point, Gaussian, HEALPix and hybrid skies
with scalar and full-efield beams, squint, pointing offsets and every Jones
term fixed to the ground; a term that moves is refused with a typed issue before
any solver work.  The rejection oracle at the end of the file pins those codes
and messages, and HEALPix-bearing and squinted family configurations are shown
to reach the solver.  A family fixture must also run to completion, not merely resolve:
a configuration that resolves but yields an identically zero cube would pass
the truncation gate vacuously, so the end-to-end control runs one family.

The family oracles import ``radiosim.core.result.mmode_characterization_record``
first, so a missing record builder fails immediately instead of after a full
m-mode solve.

**Why the pins are observation sets, not bare digests.** The initial harvest
binds the platform/Python cells it was run on; every other cell and every newly
observed NumPy/OpenBLAS dispatch class enters afterwards by admission.  A digest
is therefore never a pin by itself, and this module requires the pin surface to
*be* an observation set.  Each family run compares its ``scientific_sha256``
with the observations of its own cell; until 2026-12-12 nothing did, and the
stored values had gone stale through four merged changes without a failure.

**Why the family dimensions are lmax = 16, mmax = 15 with 49 samples.** The
every-run two-tier truncation gate is unforgiving, and ``lmax = 16`` is the
truncation the m-mode integration fixture was qualified at rather than chosen
for convenience.  The same geometry at ``lmax = mmax = 8``,
``quadrature_nside = 4`` and ``33`` sidereal samples fails the tier-1a
horizon-free shell at ``3.480803e-06`` Jy against its ``2.261455e-08`` Jy
limit (measured under the pre-2026-11-05 Gaussian taper formula; the exact
transform moves the single-scalar limit to ``2.327e-08`` Jy), so the family fixtures use ``49`` samples, ``lmax = 16`` and
``quadrature_nside = 8``.  ``mmax`` was ``16`` until 2026-12-11: the
quadrature's ``4 * 8`` equally spaced azimuths cannot tell ``m = 16`` from
``m = -16``, so ``mmax`` must stay below ``2 * quadrature_nside``
(``mmode_quadrature_azimuth``) and the families moved to ``mmax = 15``.
The three point families qualified at ``mmax = 16`` with
dimensions with four to five orders of margin on tier 1a and convergence
factors between ``5.157`` and ``6.090`` against the ``2.0`` floor;
``mmode_circular_receptor`` must be qualified by the same protocol before it
is pinned.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

#: The four characterized families, in print order. Production must declare
#: exactly this tuple.
SECTION_11_FAMILIES: tuple[str, ...] = (
    "mmode_single_scalar_mode",
    "mmode_point_stokes_i",
    "mmode_point_full_stokes",
    "mmode_circular_receptor",
)

#: The exact v1 and v2 family record key orders.
FAMILY_RECORD_V1_KEYS: tuple[str, ...] = (
    "family_id",
    "raw_cube_sha256",
    "scientific_sha256",
    "solver_snapshot",
    "era_utc_grid_sha256",
    "harmonic_index_table_sha256",
    "input_identity_sha256",
)
FAMILY_RECORD_V2_KEYS: tuple[str, ...] = (
    "family_id",
    "raw_cube_sha256",
    "scientific_sha256",
    "solver_snapshot",
    "characterization_time_manifest",
    "era_utc_grid_sha256",
    "harmonic_index_table_sha256",
    "characterization_input_manifest",
    "input_identity_sha256",
)

#: The exact scalar-family layout document, including its final LF.
FINGERPRINT_RED_LAYOUT_BYTES = (
    b"Name Number BeamID E N U Diameter\n"
    b"ANT0 0 0 0.0 0.0 0.0 2.5\n"
    b"ANT1 1 0 4.0 0.0 0.0 2.5\n"
)

#: The namespaced characterization domains.
CHARACTERIZATION_TIME_DOMAIN = "radiosim.sci004.characterization-time.v1"
CHARACTERIZATION_INPUT_DOMAIN = "radiosim.sci004.characterization-input.v1"
CHARACTERIZATION_INPUT_V2_DOMAIN = "radiosim.sci004.characterization-input.v2"

#: The qualified truncation and geometry shared by every family.
FAMILY_SIDEREAL_SAMPLES = 49
FAMILY_LMAX = 16
FAMILY_MMAX = 15
FAMILY_QUADRATURE_NSIDE = 8
FAMILY_BASELINE_EAST_M = 4.0
FAMILY_DISH_DIAMETER_M = 2.5
FAMILY_SOURCE_DEC_DEG = -75.0
FAMILY_FREQUENCY_HZ = 50e6
FAMILY_CHANNEL_WIDTH_HZ = 1e6
FAMILY_WORKING_MEMORY_BYTES = 1 << 30

MMODE_CONVENTION = "radiosim.mmode-forward.v1"
MMODE_FRAME_MODEL = "radiosim.frozen-cirs-rigid-era.v2"
MMODE_HARMONIC_CONVENTION = "radiosim.shaw-polarized-harmonics.v2"
TANGENT_FRAME_SCHEMA = "radiosim.sky-tangent-polarization.v1"

#: The exact six-key canonical tangent-polarization block. A polarized
#: m-mode input is rejected without it, so every full-Stokes family declares it.
CANONICAL_TANGENT_FRAME: dict[str, str] = {
    "schema_version": TANGENT_FRAME_SCHEMA,
    "coordinate_frame": "icrs",
    "axes": "north_east",
    "position_angle": "north_through_east",
    "linear_complex": "q_plus_i_u",
    "stokes_v": "iau_incoming_r_minus_l",
}

#: The exact codes and messages of the stationarity refusals.  The rejection
#: oracle compares against these literally.
STATIONARITY_REJECTIONS: dict[str, str] = {
    "mmode_public_jones": (
        "execution.simulator='mmode' has no stationarity rule for this Jones term; "
        "use execution.simulator='rime' or remove the term."
    ),
    "mmode_static_gain": (
        "execution.simulator='mmode' requires a gain that is constant in time: a "
        "time-varying gain multiplies the visibilities of one sample only and has "
        "no transfer function; use execution.simulator='rime'."
    ),
    "mmode_time_smearing": (
        "execution.simulator='mmode' integrates each exposure exactly; "
        "jones.Q.time_smearing must be false, and bandwidth_smearing may stay true."
    ),
    "mmode_ionosphere_drift": (
        "execution.simulator='mmode' requires an ionospheric screen fixed to the "
        "ground; a screen that drifts over the array has no transfer function. "
        "Remove jones.Z.tec.drift or use execution.simulator='rime'."
    ),
    "mmode_ionosphere_ionex": (
        "execution.simulator='mmode' requires an ionosphere that is constant in "
        "time; these IONEX maps differ between epochs or are rotated with the Sun. "
        "Use execution.simulator='rime'."
    ),
    "mmode_ionosphere_field_epoch": (
        "execution.simulator='mmode' requires a geomagnetic field that is constant "
        "in time; jones.Z.faraday_from_tec.field_epoch kind 'observation_time' reads "
        "the field at each sample's date. Use kind 'fixed' with a decimal_year, or "
        "execution.simulator='rime'."
    ),
    "mmode_troposphere_horizon": (
        "execution.simulator='mmode' supports jones.T only for a sky that stays "
        "above the horizon: a source here sets or comes within about 0.1 degrees of "
        "the horizon, where the mapping function diverges and its harmonic "
        "expansion does not converge; use execution.simulator='rime' or a "
        "circumpolar sky."
    ),
}


def _point_source(
    *,
    seed: int,
    num_sources: int,
    polarized: bool,
) -> dict[str, Any]:
    source: dict[str, Any] = {
        "kind": "test_sources",
        "representation": "point_sources",
        "num_sources": num_sources,
        "distribution": "uniform",
        "seed": seed,
        "dec_deg": FAMILY_SOURCE_DEC_DEG,
        "dec_range_deg": 0.0,
        "spectral_index": 0.0,
        "polarization_fraction": 0.2 if polarized else 0.0,
        "stokes_v_fraction": 0.1 if polarized else 0.0,
    }
    if polarized:
        source["tangent_polarization_frame"] = CANONICAL_TANGENT_FRAME
    return source


#: Each family's sky payload. The geometry, truncation and time grid are
#: shared, so a family is exactly its input identity.
_FAMILY_SKY: dict[str, dict[str, Any]] = {
    "mmode_single_scalar_mode": {
        "sources": [_point_source(seed=1, num_sources=1, polarized=False)]
    },
    "mmode_point_stokes_i": {
        "sources": [_point_source(seed=2, num_sources=3, polarized=False)]
    },
    "mmode_point_full_stokes": {
        "sources": [_point_source(seed=4, num_sources=3, polarized=True)]
    },
    "mmode_circular_receptor": {
        "sources": [_point_source(seed=4, num_sources=3, polarized=True)]
    },
}

#: ``mmode_circular_receptor`` is the full-Stokes point fixture under the
#: circular receptor basis: the sky is the full-Stokes one, and the receptor
#: declaration is what distinguishes the family. The two families whose sky
#: carries Stokes Q and U name ``receptors.frame: ludwig3``, which a polarized
#: run must name (owner decision D01). They named ``celestial`` until the
#: truncation gate's tier 1c (owner decision R6-1): their sources lie 15 deg
#: from the celestial pole, which is inside the beam, and under ``celestial``
#: the horizon-free sum misses its direct sum by 0.167 and 0.181 Jy at
#: ``lmax = 16``, falling only 3.56 and 2.78 times to ``lcheck``, so the gate
#: refuses them; under ``ludwig3`` the residual is 5.1e-5 Jy and falls 493 and
#: 455 times. The scalar families take the shipped default, which is already
#: east-X, and need no frame.
_FAMILY_RECEPTORS: dict[str, dict[str, Any]] = {
    "mmode_point_full_stokes": {
        "frame": "ludwig3",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"frame_angle_rad": 1e-3},
    },
    "mmode_circular_receptor": {
        "frame": "ludwig3",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        "default": {"basis": "circular"},
    },
}


def family_mapping(tmp_path: Path, family_id: str) -> dict[str, Any]:
    """Return one family's complete configuration mapping."""
    if family_id not in SECTION_11_FAMILIES:
        raise KeyError(family_id)
    tmp_path.mkdir(parents=True, exist_ok=True)
    layout = tmp_path / f"{family_id}-antennas.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        f"ANT0 0 0 0.0 0.0 0.0 {FAMILY_DISH_DIAMETER_M}\n"
        f"ANT1 1 0 {FAMILY_BASELINE_EAST_M} 0.0 0.0 {FAMILY_DISH_DIAMETER_M}\n",
        encoding="utf-8",
    )
    mapping: dict[str, Any] = {
        "instrument": {
            "source": {
                "kind": "layout_file",
                "path": str(layout),
                "format": "radiosim",
                "telescope_name": "SCI-004 M3 family array",
            },
            "location": {
                "longitude_deg": 21.4,
                "latitude_deg": -30.7,
                "height_m": 1000.0,
            },
            "default_diameter_m": FAMILY_DISH_DIAMETER_M,
        },
        "baseline_selection": {"correlations": "all"},
        "beams": {
            "mode": "analytic",
            "model": {
                "kind": "circular_aperture",
                "taper": {"kind": "gaussian", "edge_taper_db": 10.0},
            },
        },
        "obs_time": {
            "mode": "full_sidereal",
            "start_time": "2025-01-01T00:00:00",
            "sidereal_samples": FAMILY_SIDEREAL_SAMPLES,
            "integration_fraction": 1.0,
        },
        "obs_frequency": {
            "mode": "explicit",
            "channel_frequencies_hz": [FAMILY_FREQUENCY_HZ],
            "channel_widths_hz": [FAMILY_CHANNEL_WIDTH_HZ],
        },
        "sky_model": {"flux_unit": "Jy", **_FAMILY_SKY[family_id]},
        "visibility": {"sky_representation": "point_sources"},
        "execution": {
            "backend": "numpy",
            "offline": True,
            "simulator": "mmode",
            "mmode": {
                "convention": MMODE_CONVENTION,
                "frame_model": MMODE_FRAME_MODEL,
                "harmonic_convention": MMODE_HARMONIC_CONVENTION,
                "lmax": FAMILY_LMAX,
                "mmax": FAMILY_MMAX,
                "quadrature_nside": FAMILY_QUADRATURE_NSIDE,
                "working_memory_bytes": FAMILY_WORKING_MEMORY_BYTES,
                "deficit_tolerance": "recorded_only",
            },
        },
    }
    receptors = _FAMILY_RECEPTORS.get(family_id)
    if receptors is not None:
        mapping["receptors"] = receptors
    return mapping


def _family_result_and_phase_input_manifest(
    root: Path,
    family_id: str = "mmode_single_scalar_mode",
    *,
    retain_phase_input_manifest: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Run one family and independently retain its path-free phase preimage."""
    from radiosim.api.simulator import Simulator
    from radiosim.core.result import MMODE_CHARACTERIZATION_INPUT_DOMAIN

    mapping = family_mapping(root, family_id)
    layout = Path(str(mapping["instrument"]["source"]["path"]))
    assert layout.read_bytes() == FINGERPRINT_RED_LAYOUT_BYTES
    simulator = Simulator.from_mapping(mapping, base_dir=root)
    result = simulator.run(progress=False)
    if not retain_phase_input_manifest and MMODE_CHARACTERIZATION_INPUT_DOMAIN == (
        "radiosim.sci004.characterization-input.v1"
    ):
        return result, {}

    from radiosim.core.mmode.solver import build_m1_evidence

    bundle = build_m1_evidence(simulator.build_solve_request())
    manifest = dict(bundle["input_identity_manifest"])
    assert bundle["input_identity_sha256"]
    return result, manifest


def _characterization_record_for_active_domain(
    result: Any,
    phase_input_identity_manifest: dict[str, Any],
    *,
    family_id: str = "mmode_single_scalar_mode",
) -> dict[str, Any]:
    """Call exactly the production signature selected by its domain literal."""
    from radiosim.core.result import (
        MMODE_CHARACTERIZATION_INPUT_DOMAIN,
        mmode_characterization_record,
    )

    if MMODE_CHARACTERIZATION_INPUT_DOMAIN == (
        "radiosim.sci004.characterization-input.v1"
    ):
        return mmode_characterization_record(result, family_id=family_id)
    if MMODE_CHARACTERIZATION_INPUT_DOMAIN == (
        "radiosim.sci004.characterization-input.v2"
    ):
        return mmode_characterization_record(
            result,
            family_id=family_id,
            phase_input_identity_manifest=phase_input_identity_manifest,
        )
    raise AssertionError(
        "unknown SCI-004 characterization input domain "
        f"{MMODE_CHARACTERIZATION_INPUT_DOMAIN!r}"
    )


def _relocated_family_records(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct the scalar family independently under two filesystem roots."""
    from radiosim.core.mmode.types import array_digest

    observations: list[dict[str, Any]] = []
    for label in ("ROOT-A", "ROOT-B"):
        result, manifest = _family_result_and_phase_input_manifest(
            root / label,
            retain_phase_input_manifest=False,
        )
        cube = np.asarray(result.visibilities)
        observations.append(
            {
                "record": _characterization_record_for_active_domain(result, manifest),
                "scientific_sha256": result.scientific_sha256,
                "raw_cube_sha256": array_digest(
                    "radiosim.mmode-visibility-cube.v1",
                    "visibility_cube",
                    ["time", "baseline", "frequency", "correlation"],
                    "Jy",
                    cube,
                    dtype=(
                        "complex64-be" if cube.dtype.itemsize == 8 else "complex128-be"
                    ),
                ),
            }
        )
    return observations[0], observations[1]


def _semantic_layout_mutation(
    root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Change one antenna coordinate at the same layout pathname."""
    result, manifest = _family_result_and_phase_input_manifest(
        root,
        retain_phase_input_manifest=False,
    )
    baseline = _characterization_record_for_active_domain(result, manifest)

    layout = root / "mmode_single_scalar_mode-antennas.txt"
    assert layout.read_bytes() == FINGERPRINT_RED_LAYOUT_BYTES
    layout.write_bytes(
        FINGERPRINT_RED_LAYOUT_BYTES.replace(
            b"ANT1 1 0 4.0 0.0 0.0 2.5\n",
            b"ANT1 1 0 5.0 0.0 0.0 2.5\n",
        )
    )

    from radiosim.api.simulator import Simulator
    from radiosim.core.result import MMODE_CHARACTERIZATION_INPUT_DOMAIN

    mapping = family_mapping(root, "mmode_single_scalar_mode")
    layout.write_bytes(
        FINGERPRINT_RED_LAYOUT_BYTES.replace(
            b"ANT1 1 0 4.0 0.0 0.0 2.5\n",
            b"ANT1 1 0 5.0 0.0 0.0 2.5\n",
        )
    )
    simulator = Simulator.from_mapping(mapping, base_dir=root)
    mutated_result = simulator.run(progress=False)
    mutated_manifest: dict[str, Any] = {}
    if MMODE_CHARACTERIZATION_INPUT_DOMAIN == (
        "radiosim.sci004.characterization-input.v2"
    ):
        from radiosim.core.mmode.solver import build_m1_evidence

        mutated_manifest = dict(
            build_m1_evidence(simulator.build_solve_request())[
                "input_identity_manifest"
            ]
        )
    mutated = _characterization_record_for_active_domain(
        mutated_result,
        mutated_manifest,
    )
    return baseline, mutated


def healpix_bearing_mapping(tmp_path: Path) -> dict[str, Any]:
    """Return a public m-mode configuration whose sky carries a HEALPix payload.

    ``mmode_public_components`` refused this input until 2026-12-11, when the
    HEALPix component reached the public path.  Before that refusal existed
    the run completed and published an identically zero cube whose
    ``component_element_counts`` was ``[0]``, because the pipeline ignored the
    map; the HEALPix oracles of ``tests/unit/test_core/test_mmode_healpix_sky.py``
    measure the cube it integrates now.
    """
    mapping = family_mapping(tmp_path, "mmode_point_stokes_i")
    mapping["visibility"] = {
        "sky_representation": "healpix_map",
        "pixel_sum_accuracy": 0.01,
        "healpix_pixel_measure": "catalogue_flux",
    }
    mapping["sky_model"] = {
        "flux_unit": "Jy",
        "sources": [
            {
                "kind": "test_sources",
                "representation": "healpix_map",
                "num_sources": 3,
                "distribution": "uniform",
                "seed": 3,
                "nside": 16,
                "dec_deg": FAMILY_SOURCE_DEC_DEG,
                "dec_range_deg": 0.0,
                "spectral_index": 0.0,
                "polarization_fraction": 0.0,
                "stokes_v_fraction": 0.0,
            }
        ],
    }
    return mapping


def squinted_beam_mapping(tmp_path: Path) -> dict[str, Any]:
    """Return a public m-mode configuration whose beam is squinted."""
    mapping = family_mapping(tmp_path, "mmode_point_stokes_i")
    mapping["beams"] = {
        **mapping["beams"],
        "squint": {
            "default": {
                "convention": "differential_pointing_exact_v1",
                "reference_frequency_hz": FAMILY_FREQUENCY_HZ,
                "per_feed_offset_deg_at_reference": 0.5,
                "mechanical_feed_position_angle_deg": 90.0,
                "positive_native_feed": "x",
            }
        },
    }
    return mapping


#: The exact retained bytes of the family inventory.
FAMILY_INVENTORY_BYTES = ("\n".join(SECTION_11_FAMILIES) + "\n").encode("utf-8")

#: The exact retained bytes of the performance product: the three point-family
#: groups crossed with the three backends.
PERFORMANCE_PRODUCT_BYTES = (
    b"fixtures: mmode_single_scalar_mode, mmode_point_stokes_i, "
    b"mmode_point_full_stokes\n"
    b"backends: numpy, jax, dask\n"
    b"workload_count: 9\n"
    b"sky_representation: point\n"
)

#: The exact retained bytes of the backend-axis row schema.  ``dense_execution``
#: is the same literal on every row because the dense path is
#: backend-invariant; ``kernel_backend_block`` is where the two kernel stages
#: carry their real JAX or Dask measurement.
WORKLOAD_ROW_SCHEMA_BYTES = (
    b"row_key_count: 35\n"
    b"row_key_tail: direct_comparison, backend_comparison, dense_execution, "
    b"kernel_backend_block, claims_not_licensed\n"
    b"dense_execution: numpy_host_v1\n"
    b"kernel_backend_block_status: not_applicable|measured\n"
    b"kernel_stages: per_m_contraction, synthesis\n"
    b"claims_not_licensed: general_speedup, gpu_or_accelerator_support, "
    b"mmode_end_to_end_backend_execution, perf001_evidence_or_closure, "
    b"performance_regression_gate, unmeasured_workloads\n"
)


# --- green controls -----------------------------------------------------------


@pytest.mark.parametrize("family_id", SECTION_11_FAMILIES)
def test_every_family_configuration_resolves_to_the_mmode_strategy(
    tmp_path: Path,
    family_id: str,
) -> None:
    """The four family fixtures are valid m-mode inputs.

    This is necessary but not sufficient: a fixture that resolves may still be
    unable to *run*.  The end-to-end control below covers that.
    """
    from radiosim.api.simulator import Simulator

    simulator = Simulator.from_mapping(
        family_mapping(tmp_path, family_id), base_dir=tmp_path
    )

    assert simulator.config.execution.simulator == "mmode"
    assert simulator.config.execution.mmode is not None
    assert simulator.config.execution.mmode.lmax == FAMILY_LMAX
    assert simulator.config.execution.mmode.mmax == FAMILY_MMAX
    assert len(simulator.config.observation.time_grid) == FAMILY_SIDEREAL_SAMPLES


def test_one_point_family_runs_to_completion_through_the_public_path(
    tmp_path: Path,
) -> None:
    """One family runs end to end, so a fixture that cannot run cannot pass.

    This is deliberately the expensive kind of control.  Stopping at
    configuration resolution would let a family that publishes an identically
    zero cube pass.  Running a family proves the harness end to end: the solver
    produces a contributing point component, the truncation gate passes on real
    numbers rather than on the exact-zero corner, and the published cube is
    finite and non-zero.
    """
    from radiosim.api.simulator import Simulator

    result = Simulator.from_mapping(
        family_mapping(tmp_path, "mmode_point_stokes_i"), base_dir=tmp_path
    ).run(progress=False)
    cube = np.asarray(result.visibilities)
    gate = result.solver.direct_gate.as_mapping()

    snapshot = result.solver.as_mapping()

    assert result.solver.solver == "mmode"
    assert result.solver.sky_representation == "point_sources"
    # Read the solved components from the solver snapshot mapping rather than
    # the typed attribute form.
    assert tuple(snapshot["components"]) == ("point",)
    assert all(int(count) > 0 for count in snapshot["component_element_counts"])
    assert cube.shape == (
        FAMILY_SIDEREAL_SAMPLES,
        len(result.selection.baselines),
        1,
        4,
    )
    assert np.all(np.isfinite(cube))
    assert float(np.max(np.abs(cube))) > 0.0
    assert gate["pass"] is True
    # Not the exact-zero corner: a vacuous pin is the defect this control exists
    # to make impossible.
    assert gate["deficit_max_jy"] > 0.0
    assert gate["convergence_factor"] >= 2.0
    assert (
        gate["deficit_max_quarter_jy"]
        > gate["deficit_max_half_jy"]
        > gate["deficit_max_jy"]
    )


# --- family oracles -----------------------------------------------------------


def test_production_declares_exactly_the_four_section_11_families() -> None:
    """Production declares four characterized families, and only four."""
    from radiosim.core.result import (  # noqa: F401
        MMODE_CHARACTERIZATION_FAMILIES,
        mmode_characterization_record,
    )

    assert tuple(MMODE_CHARACTERIZATION_FAMILIES) == SECTION_11_FAMILIES
    assert len(set(MMODE_CHARACTERIZATION_FAMILIES)) == 4


@pytest.mark.parametrize("family_id", SECTION_11_FAMILIES)
def test_every_new_family_records_its_six_section_11_parts(
    tmp_path: Path,
    family_id: str,
) -> None:
    """Each family records the raw cube, ``scientific_sha256``, solver
    snapshot, ERA/UTC grid, harmonic index table, and input identity.

    The record's digests are required to join the result they came from, so a
    family pin cannot quietly describe a different run: the scientific
    fingerprint is the result's own, the snapshot is the exact twenty-key
    m-mode arm, and the two derived digests carry the namespaced
    characterization domains.
    """
    from radiosim.core.result import (
        MMODE_CHARACTERIZATION_INPUT_DOMAIN,
        MMODE_SOLVER_SNAPSHOT_KEYS,
    )

    result, phase_manifest = _family_result_and_phase_input_manifest(
        tmp_path,
        family_id,
        retain_phase_input_manifest=False,
    )
    record = _characterization_record_for_active_domain(
        result,
        phase_manifest,
        family_id=family_id,
    )

    if MMODE_CHARACTERIZATION_INPUT_DOMAIN == (
        "radiosim.sci004.characterization-input.v1"
    ):
        assert tuple(record) == FAMILY_RECORD_V1_KEYS
        assert "characterization_time_manifest" not in record
        assert "characterization_input_manifest" not in record
    elif MMODE_CHARACTERIZATION_INPUT_DOMAIN == (
        "radiosim.sci004.characterization-input.v2"
    ):
        assert tuple(record) == FAMILY_RECORD_V2_KEYS
        assert (
            record["characterization_input_manifest"]["phase_input_identity_manifest"]
            == phase_manifest
        )
        assert record["characterization_time_manifest"]
    else:
        raise AssertionError(
            "unknown SCI-004 characterization input domain "
            f"{MMODE_CHARACTERIZATION_INPUT_DOMAIN!r}"
        )
    assert record["family_id"] == family_id
    assert record["scientific_sha256"] == result.scientific_sha256
    snapshot = record["solver_snapshot"]
    assert tuple(snapshot) == MMODE_SOLVER_SNAPSHOT_KEYS
    assert snapshot["solver"] == "mmode"
    assert snapshot["lmax"] == FAMILY_LMAX
    assert snapshot["mmax"] == FAMILY_MMAX
    assert snapshot["sidereal_samples"] == FAMILY_SIDEREAL_SAMPLES
    for field in (
        "raw_cube_sha256",
        "era_utc_grid_sha256",
        "harmonic_index_table_sha256",
        "input_identity_sha256",
    ):
        value = record[field]
        assert isinstance(value, str) and len(value) == 64, field
        assert all(character in "0123456789abcdef" for character in value), field
    # A family record is deterministic: the same result yields the same pin.
    assert (
        _characterization_record_for_active_domain(
            result,
            phase_manifest,
            family_id=family_id,
        )
        == record
    )
    _require_recorded_observation(family_id, result.scientific_sha256)


def test_a_cell_without_an_observation_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No platform passes, or skips, on a digest nobody has measured there."""
    import sys

    module = sys.modules[__name__]
    # Every locked cell holds observations (osx-64 since queue row 10), so the
    # check uses cells outside the locked matrix.
    for cell in ("linux-aarch64-py311", "osx-arm64-py313"):
        monkeypatch.setattr(module, "_environment_cell", lambda cell=cell: cell)
        for family_id in SECTION_11_FAMILIES:
            with pytest.raises(pytest.fail.Exception, match=f"recorded for {cell}"):
                _require_recorded_observation(family_id, "0" * 64)


def _environment_cell() -> str:
    """Return this run's ``<platform>-py<version>`` observation cell."""
    import platform
    import sys

    system = {"Darwin": "osx", "Linux": "linux"}[platform.system()]
    machine = {"arm64": "arm64", "aarch64": "aarch64", "x86_64": "64"}[
        platform.machine()
    ]
    return f"{system}-{machine}-py{sys.version_info.major}{sys.version_info.minor}"


def _require_recorded_observation(family_id: str, measured: str) -> None:
    """Compare one run with the stored observations of its environment cell.

    A cell without observations fails, and the failure prints the value for a
    reviewer to admit: a run nothing was compared with is not a pass.  A value
    missing from a recorded cell fails too: either the results moved, and the
    table in ``radiosim.core.result`` is refreshed with the reason, or the
    change was not meant to move them.
    """
    from radiosim.core.result import mmode_characterization_observation_set

    cell = _environment_cell()
    recorded = mmode_characterization_observation_set(family_id)
    if not recorded.get(cell):
        pytest.fail(
            f"{family_id}: no scientific_sha256 has been recorded for {cell}; "
            f"measured {measured}"
        )
    assert measured in recorded[cell], (
        f"{family_id}: scientific_sha256 is not among the observations of {cell}.\n"
        f"  measured: {measured}\n  recorded: {recorded[cell]}"
    )


def test_characterization_input_preimage_is_retained_and_reconstructible(
    tmp_path: Path,
) -> None:
    """The v2 row retains the complete path-free preimage beside its digest."""
    from radiosim.core.result import MMODE_CHARACTERIZATION_INPUT_DOMAIN

    result, phase_manifest = _family_result_and_phase_input_manifest(tmp_path)
    record = _characterization_record_for_active_domain(result, phase_manifest)
    assert (
        MMODE_CHARACTERIZATION_INPUT_DOMAIN
        == "radiosim.sci004.characterization-input.v2"
        and "characterization_input_manifest" in record
    ), "characterization input manifest is absent from the family record"

    manifest = record["characterization_input_manifest"]
    instrument = {
        "schema_version": "radiosim.sci004.characterization-instrument.v1",
        "site_manifest": phase_manifest["site_manifest"],
        "antenna_rows": phase_manifest["antenna_rows"],
        "baseline_rows": phase_manifest["baseline_rows"],
    }
    receptors = {
        "schema_version": "radiosim.sci004.characterization-receptors.v1",
        "receptor_rows": phase_manifest["receptor_rows"],
    }
    loaded_beam = {
        "schema_version": "radiosim.sci004.characterization-loaded-beam.v1",
        "beam_rows": phase_manifest["beam_rows"],
    }
    phase_payload = json.dumps(
        phase_manifest,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    expected = {
        "schema_version": "radiosim.sci004.characterization-input.v2",
        "family_id": "mmode_single_scalar_mode",
        "fixture_id": "mmode_single_scalar_mode",
        "phase_input_identity_manifest": phase_manifest,
        "phase_input_identity_sha256": hashlib.sha256(
            b"radiosim.mmode-input-identity.v1\x00"
            + len(phase_payload).to_bytes(8, "big")
            + phase_payload
        ).hexdigest(),
        "instrument_manifest": instrument,
        "instrument_sha256": "",
        "receptor_manifest": receptors,
        "receptor_sha256": "",
        "loaded_beam_manifest": loaded_beam,
        "beam_loaded_fingerprint": "",
        "correlations": list(result.correlations),
        "polarization_basis": str(result.polarization_basis),
        "frequencies_hz_f64be": [
            row["center_hz_f64be"] for row in phase_manifest["frequency_rows"]
        ],
    }
    assert tuple(manifest) == tuple(expected)
    for manifest_key, digest_key, domain in (
        (
            "instrument_manifest",
            "instrument_sha256",
            "radiosim.sci004.characterization-instrument.v1",
        ),
        (
            "receptor_manifest",
            "receptor_sha256",
            "radiosim.sci004.characterization-receptors.v1",
        ),
        (
            "loaded_beam_manifest",
            "beam_loaded_fingerprint",
            "radiosim.sci004.characterization-loaded-beam.v1",
        ),
    ):
        subpayload = json.dumps(
            expected[manifest_key],
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        expected[digest_key] = hashlib.sha256(
            domain.encode("ascii")
            + b"\x00"
            + len(subpayload).to_bytes(8, "big")
            + subpayload
        ).hexdigest()
    assert manifest == expected
    payload = json.dumps(
        expected,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    assert (
        record["input_identity_sha256"]
        == hashlib.sha256(
            b"radiosim.sci004.characterization-input.v2\x00"
            + len(payload).to_bytes(8, "big")
            + payload
        ).hexdigest()
    )
    forbidden_suffixes = (
        "path",
        "_path",
        "_paths",
        "_file",
        "_files",
        "_dir",
        "_directory",
        "_root",
        "_uri",
    )
    pending: list[Any] = [manifest]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            assert not any(
                str(key).lower() == "path"
                or str(key).lower().endswith(forbidden_suffixes[1:])
                for key in value
            )
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)


def test_characterization_input_identity_is_equal_under_distinct_layout_roots(
    tmp_path: Path,
) -> None:
    """Filesystem relocation is not a scientific characterization input."""
    first, second = _relocated_family_records(tmp_path)

    assert first["scientific_sha256"] == second["scientific_sha256"]
    assert first["raw_cube_sha256"] == second["raw_cube_sha256"]
    assert (
        first["record"]["era_utc_grid_sha256"]
        == second["record"]["era_utc_grid_sha256"]
    )
    assert (
        first["record"]["input_identity_sha256"]
        == second["record"]["input_identity_sha256"]
    ), "characterization input identity changed under filesystem relocation"


def test_distinct_layout_roots_preserve_scientific_and_cube_identities(
    tmp_path: Path,
) -> None:
    """The relocation fixture preserves independently derived result science."""
    first, second = _relocated_family_records(tmp_path)

    assert first["scientific_sha256"] == second["scientific_sha256"]
    assert first["raw_cube_sha256"] == second["raw_cube_sha256"]


def test_characterization_input_identity_changes_for_semantic_instrument_content(
    tmp_path: Path,
) -> None:
    """A real antenna-coordinate change remains characterization-significant."""
    baseline, mutated = _semantic_layout_mutation(tmp_path)

    assert baseline["input_identity_sha256"] != mutated["input_identity_sha256"]


def test_a_family_pin_is_a_ci001_observation_set_not_a_bare_digest() -> None:
    """The initial harvest binds exactly the platform/Python cells it runs on;
    every other cell and every newly observed NumPy/OpenBLAS dispatch class
    enters afterwards by admission.

    A single-machine digest is therefore not a pin, and the surface that holds
    the pins must say so in its own shape: an observation set keyed by
    environment cell, never one string.  The two namespaced domains are checked
    here too, because a record whose derived digests silently used a
    solver-internal domain would join nothing the validator re-derives.
    """
    from radiosim.core.result import (
        MMODE_CHARACTERIZATION_FAMILIES,
        MMODE_CHARACTERIZATION_INPUT_DOMAIN,
        MMODE_CHARACTERIZATION_TIME_DOMAIN,
        mmode_characterization_observation_set,
    )

    assert MMODE_CHARACTERIZATION_TIME_DOMAIN == CHARACTERIZATION_TIME_DOMAIN
    if MMODE_CHARACTERIZATION_INPUT_DOMAIN == CHARACTERIZATION_INPUT_DOMAIN:
        assert MMODE_CHARACTERIZATION_INPUT_DOMAIN == CHARACTERIZATION_INPUT_DOMAIN
        assert FAMILY_RECORD_V1_KEYS == (
            "family_id",
            "raw_cube_sha256",
            "scientific_sha256",
            "solver_snapshot",
            "era_utc_grid_sha256",
            "harmonic_index_table_sha256",
            "input_identity_sha256",
        )
        assert "characterization_time_manifest" not in FAMILY_RECORD_V1_KEYS
        assert "characterization_input_manifest" not in FAMILY_RECORD_V1_KEYS
    elif MMODE_CHARACTERIZATION_INPUT_DOMAIN == CHARACTERIZATION_INPUT_V2_DOMAIN:
        assert CHARACTERIZATION_INPUT_DOMAIN == (
            "radiosim.sci004.characterization-input.v1"
        )
        assert FAMILY_RECORD_V2_KEYS == (
            "family_id",
            "raw_cube_sha256",
            "scientific_sha256",
            "solver_snapshot",
            "characterization_time_manifest",
            "era_utc_grid_sha256",
            "harmonic_index_table_sha256",
            "characterization_input_manifest",
            "input_identity_sha256",
        )
        assert tuple(
            key for key in FAMILY_RECORD_V2_KEYS if key not in FAMILY_RECORD_V1_KEYS
        ) == (
            "characterization_time_manifest",
            "characterization_input_manifest",
        )
    else:
        raise AssertionError(
            "unknown SCI-004 characterization input domain "
            f"{MMODE_CHARACTERIZATION_INPUT_DOMAIN!r}"
        )
    for family_id in MMODE_CHARACTERIZATION_FAMILIES:
        observations = mmode_characterization_observation_set(family_id)
        assert isinstance(observations, dict)
        assert observations, family_id
        for cell, digests in observations.items():
            assert isinstance(cell, str) and cell
            assert isinstance(digests, tuple)
            assert digests, cell
            for digest in digests:
                assert isinstance(digest, str) and len(digest) == 64


# --- public-path rejection oracles --------------------------------------------


def test_a_healpix_bearing_sky_reaches_the_solver_with_its_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A HEALPix-bearing family document is no longer refused.

    The pipeline is replaced by a witness, so this costs setup only: the run
    passes the public-capability rules and hands the solver a request that
    carries the non-zero map.
    """
    import numpy as np

    from radiosim.api.simulator import Simulator
    from radiosim.core.mmode import solver

    reached: list[Any] = []

    def witness(request: Any) -> None:
        reached.append(request)
        raise RuntimeError("witness")

    monkeypatch.setattr(solver, "_mmode_pipeline", witness)
    simulator = Simulator.from_mapping(
        healpix_bearing_mapping(tmp_path), base_dir=tmp_path
    )
    with pytest.raises(RuntimeError, match="witness"):
        simulator.run(progress=False)
    assert len(reached) == 1
    request = reached[0]
    assert request.sky_representation == "healpix_map"
    healpix = request.sky_model.healpix
    assert healpix is not None and healpix.nside == 16
    assert np.any(np.asarray(healpix.maps) != 0.0)


def test_a_squinted_beam_reaches_the_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``beams.squint`` was refused (``mmode_public_beam``) until 2026-12-12."""
    from radiosim.api.simulator import Simulator
    from radiosim.core.mmode import solver

    def witness(_request: Any) -> None:
        raise RuntimeError("witness")

    monkeypatch.setattr(solver, "_mmode_pipeline", witness)
    with pytest.raises(RuntimeError, match="witness"):
        Simulator.from_mapping(squinted_beam_mapping(tmp_path), base_dir=tmp_path).run(
            progress=False
        )


def test_the_stationarity_refusals_keep_their_codes_and_messages() -> None:
    """The refusals of the solver, read from its own constants."""
    from radiosim.core.mmode import solver

    names = [
        name.removesuffix("_CODE")
        for name in vars(solver)
        if name.startswith("MMODE_") and name.endswith("_CODE")
    ]
    assert {
        getattr(solver, f"{name}_CODE"): getattr(solver, f"{name}_MESSAGE")
        for name in names
    } == STATIONARITY_REJECTIONS
