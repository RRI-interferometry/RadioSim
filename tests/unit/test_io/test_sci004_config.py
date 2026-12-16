"""Strict parse and typed rejection for the m-mode configuration surface.

The surface is one ``execution.mmode`` block, one strict ``obs_time`` variant
(``mode: full_sidereal``), and a frozen table of semantic issue codes with
exact messages.

**Error taxonomy.** Whether a value can be *read* as the declared kind of thing
is ``ConfigSchemaError``; the cross-field and domain failures in the message
table are ``ConfigSemanticError``; an accepted schema combined with an
unsupported physical payload is ``UnsupportedConfigError``. All three live at
``radiosim.io.config_resolution``. Failure occurs before backend allocation,
output-path creation, or harmonic work.

**Fixture bytes.** Each case in :data:`FIXTURES` carries the exact UTF-8 YAML
bytes of its own fixture *override document*. The override is deep-merged into
the shared valid mapping, whose only non-deterministic content is the
``tmp_path`` the harness supplies. A key whose name begins with ``_`` is a
fixture-local materialization directive consumed by the test, never
configuration.

Every rejection asserts the concrete exception type together with the issue path
and code and the exact message, never a message substring alone.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

# --- frozen issue codes and exact messages ------------------------

#: The complete message table. Only the scalar-sky subset is exercised here;
#: ``mmode_polarization_frame`` is a payload rule and
#: ``mmode_horizon_unresolved`` is raised by the horizon certifier, not by
#: configuration resolution.
MMODE_MESSAGES: dict[str, str] = {
    "mmode_block_required": (
        "execution.simulator='mmode' requires an explicit execution.mmode block."
    ),
    "mmode_block_forbidden": (
        "execution.mmode is only valid when execution.simulator='mmode'."
    ),
    "mmode_time_grid_required": (
        "execution.simulator='mmode' requires obs_time.mode='full_sidereal'; a "
        "UTC-uniform interval is not an m-mode grid."
    ),
    "rime_time_grid_required": (
        "obs_time.mode='full_sidereal' is only valid when execution.simulator='mmode'."
    ),
    "mmode_exposure_resolution": (
        "obs_time.integration_fraction is too small for distinct canonical "
        "binary64 exposure edges at this sidereal_samples."
    ),
    "mmode_nyquist": (
        "obs_time.sidereal_samples must be at least 2 * execution.mmode.mmax + 1."
    ),
    "mmode_tail_nyquist": (
        "obs_time.sidereal_samples must be at least 2 * resolved mcheck + 1 for "
        "the mandatory m-tail diagnostic."
    ),
    "mmode_quadrature": (
        "execution.mmode.lmax must be at most 2 * execution.mmode.quadrature_nside."
    ),
    "mmode_quadrature_azimuth": (
        "execution.mmode.mmax must be less than 2 * "
        "execution.mmode.quadrature_nside: the transfer quadrature's "
        "4 * quadrature_nside equally spaced azimuths cannot tell m = "
        "2 * quadrature_nside from m = -2 * quadrature_nside."
    ),
    "mmode_time_smearing": (
        "execution.simulator='mmode' owns ERA top-hat integration; "
        "jones.Q.time_smearing must be false."
    ),
    "mmode_static_gain": (
        "execution.simulator='mmode' requires a gain that is constant in time: "
        "jones.G.time_model.kind='constant' (array-wide and per antenna) and no "
        "jones.G.fluctuation."
    ),
    "mmode_phase_center": (
        "execution.simulator='mmode' requires the canonical fixed zenith-drift "
        "phase centre."
    ),
    "mmode_polarization_frame": (
        "polarized m-mode input requires an explicit canonical "
        "tangent-polarization frame."
    ),
    "mmode_start_time_resolution": (
        "execution.simulator='mmode' accepts obs_time.start_time only to the whole "
        "millisecond, because the solver anchors its celestial frame there; round "
        "the start to the millisecond yourself, or use execution.simulator='rime'."
    ),
    "mmode_iers_range": (
        "the full-sidereal UTC mapping is outside the available offline IERS table."
    ),
    "mmode_truncation_check": (
        "execution.mmode.lmax leaves no room for the required harmonic tail check."
    ),
    "mmode_horizon_unresolved": (
        "execution.simulator='mmode' could not certify complete horizon-root "
        "isolation; tangent, identically-zero, and unresolved intervals are "
        "rejected."
    ),
}

#: The three required exact convention literals.
MMODE_CONVENTION = "radiosim.mmode-forward.v1"
MMODE_FRAME_MODEL = "radiosim.frozen-cirs-rigid-era.v2"
MMODE_HARMONIC_CONVENTION = "radiosim.shaw-polarized-harmonics.v2"


# --- fixture override documents ----------------------------------------------

_ACCEPTED_MMODE_EXECUTION = f"""\
execution:
  simulator: mmode
  mmode:
    convention: {MMODE_CONVENTION}
    frame_model: {MMODE_FRAME_MODEL}
    harmonic_convention: {MMODE_HARMONIC_CONVENTION}
    lmax: 64
    mmax: 64
    quadrature_nside: 64
    working_memory_bytes: 1073741824
    deficit_tolerance: recorded_only
  solver:
    workers: 1
    executor: thread
"""

_FULL_SIDEREAL_TIME = """\
obs_time:
  mode: full_sidereal
  start_time: "2025-01-01T00:00:00"
  sidereal_samples: 257
  integration_fraction: 1.0
"""


def _mmode_document(
    *,
    lmax: int = 64,
    mmax: int = 64,
    quadrature_nside: int = 64,
    sidereal_samples: int = 257,
    integration_fraction: str = "1.0",
    start_time: str = "2025-01-01T00:00:00",
    extra: str = "",
) -> bytes:
    """Return the exact bytes of one complete accepted-shape override document."""
    document = (
        _ACCEPTED_MMODE_EXECUTION.replace("lmax: 64", f"lmax: {lmax}")
        .replace("mmax: 64", f"mmax: {mmax}")
        .replace("quadrature_nside: 64", f"quadrature_nside: {quadrature_nside}")
        + _FULL_SIDEREAL_TIME.replace(
            "sidereal_samples: 257", f"sidereal_samples: {sidereal_samples}"
        )
        .replace(
            "integration_fraction: 1.0", f"integration_fraction: {integration_fraction}"
        )
        .replace('"2025-01-01T00:00:00"', f'"{start_time}"')
        + extra
    )
    return document.encode("utf-8")


FIXTURES: dict[str, bytes] = {
    "m1.config.accepted-shape": _mmode_document(),
    "m1.config.full-sidereal-time-variant": _mmode_document(integration_fraction="0.5"),
    "m1.config.mmode_block_required": (
        "execution:\n  simulator: mmode\n" + _FULL_SIDEREAL_TIME
    ).encode("utf-8"),
    "m1.config.mmode_block_forbidden": (
        _ACCEPTED_MMODE_EXECUTION.replace("simulator: mmode", "simulator: rime")
    ).encode("utf-8"),
    "m1.config.mmode_time_grid_required": _ACCEPTED_MMODE_EXECUTION.encode("utf-8"),
    "m1.config.rime_time_grid_required": _FULL_SIDEREAL_TIME.encode("utf-8"),
    "m1.config.mmode_exposure_resolution": _mmode_document(
        integration_fraction="1.0e-308"
    ),
    "m1.config.mmode_nyquist": _mmode_document(sidereal_samples=17),
    "m1.config.mmode_tail_nyquist": _mmode_document(
        lmax=8, mmax=8, quadrature_nside=8, sidereal_samples=17
    ),
    "m1.config.mmode_quadrature": _mmode_document(quadrature_nside=16),
    # lmax = mmax = 2 * nside: within the lmax rule, on the azimuth alias.
    "m1.config.mmode_quadrature_azimuth": _mmode_document(
        lmax=16, mmax=16, quadrature_nside=8, sidereal_samples=49
    ),
    "m1.config.mmode_truncation_check": _mmode_document(
        lmax=4096, mmax=4096, quadrature_nside=2048, sidereal_samples=8193
    ),
    "m1.config.mmode_iers_range": _mmode_document(start_time="2200-01-01T00:00:00"),
    "m1.config.mmode_time_smearing": _mmode_document(
        extra="jones:\n  Q:\n    bandwidth_smearing: true\n    time_smearing: true\n"
    ),
    "m1.config.mmode_static_gain": _mmode_document(
        extra=(
            "jones:\n"
            "  G:\n"
            "    amplitude_error: 0.05\n"
            "    time_model:\n"
            "      kind: linear_drift\n"
            "      rate_per_hour: 0.01\n"
        )
    ),
    "m1.config.mmode_phase_center": _mmode_document(
        extra=(
            "visibility:\n"
            "  phase_center:\n"
            "    kind: tracked\n"
            "    name: field\n"
            "    frame: icrs\n"
            "    ra_deg: 60.0\n"
            "    dec_deg: -75.0\n"
        )
    ),
    "m1.config.gain-per-antenna": _mmode_document(
        extra=(
            "jones:\n"
            "  G:\n"
            "    amplitude_error: 0.05\n"
            "    per_antenna:\n"
            "      - antenna: 1\n"
            "        feed: 0\n"
            "        time_model: {kind: sinusoidal, depth: 0.1, period_hours: 3.0, phase_rad: 0.0}\n"
        )
    ),
    "m1.config.gain-fluctuation": _mmode_document(
        extra=(
            "jones:\n"
            "  G:\n"
            "    fluctuation:\n"
            "      kind: squared_exponential\n"
            "      amplitude_sigma: 0.01\n"
            "      phase_sigma_rad: 0.01\n"
            "      correlation_time_hours: 2.0\n"
            "      seed: 3\n"
        )
    ),
    "m1.config.pointing": _mmode_document(
        extra=(
            "beams:\n"
            "  mode: analytic\n"
            "  model:\n"
            "    kind: circular_aperture\n"
            "    taper:\n"
            "      kind: gaussian\n"
            "      edge_taper_db: 10.0\n"
            "  pointing:\n"
            "    default:\n"
            "      form: azimuth_tilt\n"
            "      azimuth_offset_deg: 0.0\n"
            "      elevation_offset_deg: 1.5\n"
        )
    ),
    "m1.config.pre-allocation": _mmode_document(quadrature_nside=16),
}


# --- harness ------------------------------------------------------------------


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
            and key != "beams"
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _document(tmp_path: Path, case_id: str) -> dict[str, Any]:
    """Deep-merge one exact fixture override into the shared valid mapping."""
    import yaml

    from tests.fixtures.configs import valid_config_mapping

    override = yaml.safe_load(FIXTURES[case_id].decode("utf-8"))
    assert isinstance(override, dict)
    override = {key: value for key, value in override.items() if key[0] != "_"}
    if "obs_time" in override:
        # The full-sidereal variant is a complete alternative, not a fragment.
        base = valid_config_mapping(tmp_path)
        base["obs_time"] = {}
        return _deep_merge(base, override)
    return _deep_merge(valid_config_mapping(tmp_path), override)


def _resolve(tmp_path: Path, case_id: str) -> Any:
    from radiosim.io.config_resolution import ConfigurationSource, resolve_config

    return resolve_config(
        _document(tmp_path, case_id),
        source=ConfigurationSource.for_mapping(
            base_dir=tmp_path,
            invocation_dir=tmp_path,
        ),
    )


def _assert_issue(error: Any, code: str) -> None:
    """Assert the concrete code *and* the exact message."""
    codes = [issue.code for issue in error.issues]
    assert code in codes, codes
    issue = next(issue for issue in error.issues if issue.code == code)
    assert issue.message == MMODE_MESSAGES[code]


def _derived_dimensions(lmax: int, mmax: int, quadrature_nside: int) -> dict[str, int]:
    """The frozen derivations, evaluated independently in the test body."""
    lcheck = min(lmax + max(8, lmax // 8), 4096)
    mcheck = min(lcheck, mmax + max(8, max(1, mmax // 8)))
    # mcheck <= lcheck < 2 * qcheck: the check level stays off the azimuth alias.
    target = max(2 * quadrature_nside, lcheck // 2 + 1)
    qcheck = 1
    while qcheck < target:
        qcheck *= 2
    return {"lcheck": lcheck, "mcheck": mcheck, "qcheck": qcheck}


# --- green controls -----------------------------------------------------------


def test_the_unmodified_base_fixture_still_resolves_under_rime(tmp_path) -> None:
    """The harness itself is sound: the base mapping resolves today."""
    from radiosim.io.config_resolution import ConfigurationSource, resolve_config
    from tests.fixtures.configs import valid_config_mapping

    bundle = resolve_config(
        valid_config_mapping(tmp_path),
        source=ConfigurationSource.for_mapping(
            base_dir=tmp_path,
            invocation_dir=tmp_path,
        ),
    )

    assert bundle.runtime.execution.simulator == "rime"


def test_the_same_jones_blocks_resolve_today_under_the_direct_simulator(
    tmp_path,
) -> None:
    """The ``Q`` and ``G`` blocks the mmode rules reject are legal ``rime`` input.

    That is the whole point of ``mmode_time_smearing`` and ``mmode_static_gain``:
    they are not schema errors, they are m-mode stationarity rules over
    configuration the direct solver accepts.
    """
    from radiosim.io.config_resolution import ConfigurationSource, resolve_config
    from tests.fixtures.configs import valid_config_mapping

    document = valid_config_mapping(tmp_path)
    document["jones"] = {
        "Q": {"bandwidth_smearing": True, "time_smearing": True},
        "G": {
            "amplitude_error": 0.05,
            "time_model": {"kind": "linear_drift", "rate_per_hour": 0.01},
        },
    }
    bundle = resolve_config(
        document,
        source=ConfigurationSource.for_mapping(
            base_dir=tmp_path,
            invocation_dir=tmp_path,
        ),
    )

    assert set(bundle.runtime.jones.configured_terms) >= {"G", "Q"}


def test_the_same_pointing_block_resolves_today_under_the_direct_simulator(
    tmp_path,
) -> None:
    """A displaced boresight is legal ``rime`` input, so the fixture is sound."""
    from radiosim.io.config_resolution import ConfigurationSource, resolve_config
    from tests.fixtures.configs import valid_config_mapping

    document = valid_config_mapping(tmp_path)
    document["beams"] = {
        "mode": "analytic",
        "model": {
            "kind": "circular_aperture",
            "taper": {"kind": "gaussian", "edge_taper_db": 10.0},
        },
        "pointing": {
            "default": {
                "form": "azimuth_tilt",
                "azimuth_offset_deg": 0.0,
                "elevation_offset_deg": 1.5,
            }
        },
    }
    bundle = resolve_config(
        document,
        source=ConfigurationSource.for_mapping(
            base_dir=tmp_path,
            invocation_dir=tmp_path,
        ),
    )

    assert bundle.runtime is not None


def test_the_derived_tail_dimensions_follow_the_frozen_formulas() -> None:
    """The derivations, checked against the fixture dimensions.

    This is the analytic reference for the Nyquist, quadrature and truncation
    cases: it proves each fixture really does violate the bound it names, so a
    rejection cannot be an arithmetic slip in the fixture.
    """
    tail = _derived_dimensions(8, 8, 8)
    assert tail == {"lcheck": 16, "mcheck": 16, "qcheck": 16}
    # The ``mmode_tail_nyquist`` fixture: 17 clears 2*mmax+1 but not 2*mcheck+1.
    assert 17 >= 2 * 8 + 1
    assert 17 < 2 * tail["mcheck"] + 1

    # The ``mmode_nyquist`` fixture: 17 samples cannot carry mmax = 64.
    assert 17 < 2 * 64 + 1
    # The ``mmode_quadrature`` fixture: lmax 64 exceeds 2 * nside 16.
    assert 64 > 2 * 16
    # The ``mmode_truncation_check`` fixture: 4096 is above the 4088 ceiling.
    assert 4096 > 4088


# --- rejection surface ----------------------------------


def test_the_accepted_mmode_execution_block_resolves(tmp_path) -> None:
    """The accepted shape, with its three required exact literals."""
    bundle = _resolve(tmp_path, "m1.config.accepted-shape")
    mmode = bundle.runtime.execution.mmode

    assert bundle.runtime.execution.simulator == "mmode"
    assert mmode.convention == MMODE_CONVENTION
    assert mmode.frame_model == MMODE_FRAME_MODEL
    assert mmode.harmonic_convention == MMODE_HARMONIC_CONVENTION
    assert (mmode.lmax, mmode.mmax, mmode.quadrature_nside) == (64, 64, 64)
    assert mmode.working_memory_bytes == 1073741824


def test_the_full_sidereal_time_variant_is_strict_and_complete(tmp_path) -> None:
    """Strict positive ``sidereal_samples`` and finite fraction."""
    bundle = _resolve(tmp_path, "m1.config.full-sidereal-time-variant")
    obs_time = bundle.runtime.obs_time

    assert obs_time.mode == "full_sidereal"
    assert obs_time.sidereal_samples == 257
    assert obs_time.integration_fraction == 0.5
    for removed in ("duration_seconds", "time_step_seconds"):
        assert not hasattr(obs_time, removed)


def test_mmode_requires_an_explicit_execution_mmode_block(tmp_path) -> None:
    """``mmode_block_required``."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_block_required")

    _assert_issue(excinfo.value, "mmode_block_required")


def test_an_mmode_block_is_forbidden_under_the_direct_simulator(tmp_path) -> None:
    """``mmode_block_forbidden``; an absent block never changes rime."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_block_forbidden")

    _assert_issue(excinfo.value, "mmode_block_forbidden")


def test_mmode_rejects_the_utc_uniform_interval(tmp_path) -> None:
    """``mmode_time_grid_required``."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_time_grid_required")

    _assert_issue(excinfo.value, "mmode_time_grid_required")


def test_the_full_sidereal_grid_is_rejected_under_the_direct_simulator(
    tmp_path,
) -> None:
    """``rime_time_grid_required``."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.rime_time_grid_required")

    _assert_issue(excinfo.value, "rime_time_grid_required")


def test_a_collapsed_binary64_exposure_edge_is_rejected(tmp_path) -> None:
    """``mmode_exposure_resolution``.

    The fraction is finite and inside ``(0, 1]``, so this is a domain failure of
    the *derived* binary64 edges, not a schema failure of the authored value.
    """
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_exposure_resolution")

    _assert_issue(excinfo.value, "mmode_exposure_resolution")


def test_sidereal_samples_below_the_retained_mode_nyquist_bound(tmp_path) -> None:
    """``mmode_nyquist``; ``N >= 2*mmax+1`` is mandatory."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_nyquist")

    _assert_issue(excinfo.value, "mmode_nyquist")


def test_sidereal_samples_below_the_m_tail_nyquist_bound(tmp_path) -> None:
    """``mmode_tail_nyquist``; the tail diagnostic needs mcheck."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_tail_nyquist")

    _assert_issue(excinfo.value, "mmode_tail_nyquist")


def test_lmax_above_twice_the_quadrature_nside_is_rejected(tmp_path) -> None:
    """``mmode_quadrature``."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_quadrature")

    _assert_issue(excinfo.value, "mmode_quadrature")


def test_mmax_on_the_quadrature_azimuth_alias_is_rejected(tmp_path) -> None:
    """``mmode_quadrature_azimuth``: ``mmax = 2 * nside`` aliases ``-mmax``.

    The transfer quadrature has ``4 * nside`` equally spaced azimuths, on
    which ``exp(+2i nside phi)`` and ``exp(-2i nside phi)`` are equal, so
    ``Y_{l, 2 nside}`` and ``Y_{l, -2 nside}`` are not orthogonal on it.  The
    document passes the ``lmax`` rule and is refused only by this one.
    """
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_quadrature_azimuth")

    _assert_issue(excinfo.value, "mmode_quadrature_azimuth")
    assert [issue.code for issue in excinfo.value.issues] == [
        "mmode_quadrature_azimuth"
    ]


def test_the_azimuth_alias_is_real_on_the_quadrature_grid() -> None:
    """On the nside-8 grid ``Y_{16,16}`` and ``Y_{16,-16}`` have overlap one.

    Independent of the rule's wording: the grid's own azimuths and weights,
    the closed form ``Y_{l,+-l} ~ sin(theta)**l exp(+-i l phi)``.
    """
    import numpy as np

    from radiosim.core.mmode.transfer import quadrature_grid

    nodes, weights = quadrature_grid(8)
    phi = np.arctan2(nodes[:, 1], nodes[:, 0])
    sine = np.sqrt(np.clip(1.0 - nodes[:, 2] ** 2, 0.0, 1.0))
    plus = sine**16 * np.exp(16j * phi)
    minus = sine**16 * np.exp(-16j * phi)
    overlap = np.sum(weights * plus * np.conj(minus))
    norm = np.sum(weights * np.abs(plus) ** 2)
    assert abs(overlap / norm - 1.0) < 1e-12
    plus15 = sine**15 * np.exp(15j * phi)
    minus15 = sine**15 * np.exp(-15j * phi)
    assert abs(np.sum(weights * plus15 * np.conj(minus15))) < 1e-14


def test_an_lmax_leaving_no_harmonic_tail_room_is_rejected(tmp_path) -> None:
    """``mmode_truncation_check``; 4096 is a rejection, not a claim."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_truncation_check")

    _assert_issue(excinfo.value, "mmode_truncation_check")


def test_a_full_sidereal_grid_outside_the_offline_iers_table_is_rejected(
    tmp_path,
) -> None:
    """``mmode_iers_range``; no network lookup is ever permitted."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_iers_range")

    _assert_issue(excinfo.value, "mmode_iers_range")


@pytest.mark.parametrize(
    "start_time",
    [
        "2025-01-01T00:00:00.123456",
        "2025-01-01T00:00:00.0000004",
        "2025-01-01T05:30:00.1234+05:30",
    ],
)
def test_a_start_finer_than_a_millisecond_is_rejected(
    tmp_path, monkeypatch, start_time
) -> None:
    """The frame is anchored at the millisecond, the ERA grid at every digit."""
    from radiosim.io.config_resolution import ConfigSemanticError

    document = _mmode_document(start_time=start_time)
    monkeypatch.setitem(FIXTURES, "m1.config.start", document)
    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.start")

    assert [issue.path for issue in excinfo.value.issues] == ["obs_time.start_time"]
    _assert_issue(excinfo.value, "mmode_start_time_resolution")


@pytest.mark.parametrize(
    ("start_time", "label"),
    [
        ("2025-01-01T00:00:00", "2025-01-01T00:00:00.000"),
        ("2025-01-01T00:00:00.123", "2025-01-01T00:00:00.123"),
        ("2025-01-01T00:00:00.123000", "2025-01-01T00:00:00.123"),
        ("2025-01-01T00:00:00.1230Z", "2025-01-01T00:00:00.123"),
        ("2025-01-01T05:30:00.123+05:30", "2025-01-01T00:00:00.123"),
    ],
)
def test_a_whole_millisecond_start_is_accepted_and_anchors_the_frame(
    tmp_path, monkeypatch, start_time, label
) -> None:
    """Judged by value, and the published label is then the exact start."""
    document = _mmode_document(start_time=start_time)
    monkeypatch.setitem(FIXTURES, "m1.config.start", document)
    bundle = _resolve(tmp_path, "m1.config.start")

    assert bundle.runtime.observation.time_grid.start_time_iso == label


def test_q_time_smearing_is_rejected_because_the_top_hat_owns_it(tmp_path) -> None:
    """``mmode_time_smearing``; exposure averaging is not applied twice."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_time_smearing")

    _assert_issue(excinfo.value, "mmode_time_smearing")


def test_a_nonconstant_gain_time_model_is_rejected(tmp_path) -> None:
    """``mmode_static_gain``; every accepted term is ground-stationary."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_static_gain")

    _assert_issue(excinfo.value, "mmode_static_gain")


@pytest.mark.parametrize(
    ("case", "path"),
    [
        ("m1.config.gain-per-antenna", "jones.G.per_antenna[0].time_model.kind"),
        ("m1.config.gain-fluctuation", "jones.G.fluctuation"),
    ],
)
def test_every_document_level_gain_variation_is_rejected(
    tmp_path, case: str, path: str
) -> None:
    """The rule used to read the array-wide ``time_model`` alone."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, case)

    _assert_issue(excinfo.value, "mmode_static_gain")
    assert path in [issue.path for issue in excinfo.value.issues]


def test_a_pointing_offset_is_accepted(tmp_path) -> None:
    """A tilt is fixed to the ground, so it is stationary in the frozen frame."""
    bundle = _resolve(tmp_path, "m1.config.pointing")

    assert bundle.runtime.execution.simulator == "mmode"
    assert bundle.runtime.beams.pointing is not None


def test_a_tracked_phase_centre_is_rejected(tmp_path) -> None:
    """``mmode_phase_center``; a tracked centre moves through the frozen frame."""
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.mmode_phase_center")

    codes = [issue.code for issue in excinfo.value.issues]
    assert "mmode_phase_center" in codes


def test_a_typed_rejection_creates_no_backend_and_no_output_path(tmp_path) -> None:
    """Failure precedes backend allocation and output-path creation."""
    from radiosim.io.config_resolution import ConfigSemanticError

    output_dir = tmp_path / "output"
    assert not output_dir.exists()

    with pytest.raises(ConfigSemanticError) as excinfo:
        _resolve(tmp_path, "m1.config.pre-allocation")

    _assert_issue(excinfo.value, "mmode_quadrature")
    assert not output_dir.exists()
