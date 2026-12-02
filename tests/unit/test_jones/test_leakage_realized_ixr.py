"""``D`` against oracles that share nothing with its implementation.

Three gates, each run through the public configuration path
(``Simulator.from_mapping`` -> ``setup`` / ``run``):

* **The realized IXR of ``kind: ixr``.**  Carozzi & Woan (2011), "A
  fundamental figure of merit for radio polarimeters", IEEE Trans.
  Antennas Propag. 59, 2058, define the intrinsic cross-polarization ratio of a
  Jones matrix from its singular values: with ``kappa = sigma_max /
  sigma_min``, ``IXR = ((kappa + 1)/(kappa - 1))^2``.  The oracle below is that
  definition, evaluated with ``numpy.linalg.svd`` on the matrix the resolved
  term hands the solver.  A scaled-unitary ``D`` (``kappa = 1``) has infinite
  IXR, which is what the old ``ixr`` realization produced.
* **The instrumental polarization an unpolarized sky acquires.**  For an array
  whose every antenna has the same Hermitian ``D = [[1, d], [d^*, 1]]`` and
  ``IXR = 1/|d|^2``, an unpolarized cell ``c I2`` becomes ``c D D^H``:
  ``XX = YY = c (1 + |d|^2)`` and ``XY = 2 c d``, so
  ``|XY / XX| = 2 sqrt(IXR) / (1 + IXR)`` -- written here from the IXR alone.
* **CASA-style explicit D-terms.**  The documented form is the CASA ``D``
  table's ``[[1, d_X], [d_Y, 1]]`` (Conway & Kronberg 1969; Thompson, Moran &
  Swenson 2017, Chapter 4).  For an unpolarized source its response is the
  classic ``XY = c (d_Xp + d_Yq^*)``, ``YX = c (d_Yp + d_Xq^*)``,
  ``XX = c (1 + d_Xp d_Xq^*)``, ``YY = c (1 + d_Yp d_Yq^*)``, written out
  scalar by scalar below rather than built from any RadioSim matrix.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from radiosim.api.simulator import Simulator
from radiosim.backends import get_backend
from radiosim.core.jones.directions import DirectionBatch
from radiosim.core.jones_errors import InvalidJonesConfigError
from tests.fixtures.configs import valid_config_mapping

_BACKEND = get_backend("numpy")


def carozzi_woan_ixr(matrix: np.ndarray) -> float:
    """``IXR = ((kappa + 1)/(kappa - 1))^2`` from the singular values (linear)."""
    singular = np.linalg.svd(np.asarray(matrix, dtype=np.complex128), compute_uv=False)
    kappa = float(singular[0] / singular[1])
    if kappa == 1.0:
        return math.inf
    return ((kappa + 1.0) / (kappa - 1.0)) ** 2


def _directions() -> DirectionBatch:
    zeros = np.zeros(1, dtype=np.float64)
    return DirectionBatch(
        alt_rad=zeros,
        az_rad=zeros,
        dir_l=zeros,
        dir_m=zeros,
        dir_n=zeros,
        ra_rad=zeros,
        dec_rad=zeros,
        hour_angle_rad=zeros,
        n_dir=1,
    )


def _simulator(tmp_path, jones: dict[str, Any] | None) -> Simulator:
    data = valid_config_mapping(tmp_path)
    if jones is not None:
        data["jones"] = jones
    return Simulator.from_mapping(data, base_dir=tmp_path)


def _resolved_d_matrices(tmp_path, jones: dict[str, Any]) -> list[np.ndarray]:
    """Return every antenna row's ``2x2`` ``D`` as the solver would receive it."""
    simulator = _simulator(tmp_path, jones)
    simulator.setup()
    term = simulator.jones_terms.term("D")
    assert term is not None
    rows = term.d_terms_at_frequency(1.0e8).shape[0]
    return [
        np.asarray(
            term.compute_jones_batch(
                antenna_idx=row,
                directions=_directions(),
                frequency_hz=1.0e8,
                freq_idx=0,
                time_mjd=60000.0,
                time_idx=0,
                backend=_BACKEND,
                dtype=np.complex128,
            )
        )[0]
        for row in range(rows)
    ]


def _run(tmp_path, jones: dict[str, Any] | None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    result = _simulator(tmp_path, jones).run(progress=False)
    assert tuple(result.correlations) == ("XX", "XY", "YX", "YY")
    pairs = [(b.ant1.number, b.ant2.number) for b in result.selection.baselines]
    return np.asarray(result.visibilities), pairs


# ---------------------------------------------------------------------------
# kind: ixr realizes the configured ratio
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ixr_db", "phase_rad"),
    [(20.0, 0.0), (30.0, 0.0), (30.0, 0.7), (10.0, -2.3), (40.0, 1.3)],
)
def test_an_ixr_block_realizes_the_configured_ratio_on_every_antenna(
    tmp_path, ixr_db: float, phase_rad: float
) -> None:
    """The singular-value IXR of every resolved ``D`` equals ``ixr_db``.

    The comparison is made in linear units (``10^(ixr_db/10)``) and in dB; a
    scaled-unitary ``D`` would give an infinite ratio and fail both.
    """
    matrices = _resolved_d_matrices(
        tmp_path,
        {
            # A zero ixr phase is a real leakage, which needs no value convention.
            **({"value_convention": "casa_disk"} if phase_rad != 0.0 else {}),
            "D": {"d_terms": {"kind": "ixr", "ixr_db": ixr_db, "phase_rad": phase_rad}},
        },
    )

    assert len(matrices) >= 2
    for matrix in matrices:
        realized = carozzi_woan_ixr(matrix)
        assert math.isfinite(realized)
        assert realized == pytest.approx(10.0 ** (ixr_db / 10.0), rel=1e-10)
        assert 10.0 * math.log10(realized) == pytest.approx(ixr_db, abs=1e-9)
        # And it is a genuine leakage, not a scaled unitary: D D^H is not a
        # multiple of the identity.
        product = matrix @ matrix.conj().T
        assert abs(product[0, 1]) > 1e-3


def test_a_per_antenna_ixr_override_realizes_its_own_ratio(tmp_path) -> None:
    """An antenna overridden on both feeds realizes its override, the rest the default."""
    override = {"kind": "ixr", "ixr_db": 18.0, "phase_rad": 0.4}
    matrices = _resolved_d_matrices(
        tmp_path,
        {
            "value_convention": "casa_disk",
            "D": {
                "d_terms": {"kind": "ixr", "ixr_db": 32.0},
                "per_antenna": [
                    {"antenna": 1, "feed": feed, "d_term": override} for feed in (0, 1)
                ],
            },
        },
    )

    assert 10.0 * math.log10(carozzi_woan_ixr(matrices[0])) == pytest.approx(
        32.0, abs=1e-9
    )
    assert 10.0 * math.log10(carozzi_woan_ixr(matrices[1])) == pytest.approx(
        18.0, abs=1e-9
    )


def test_an_ixr_antenna_whose_feeds_disagree_is_refused(tmp_path) -> None:
    """A split specification cannot realize any one configured IXR (R18)."""
    with pytest.raises(InvalidJonesConfigError, match="intrinsic cross-polarization"):
        _resolved_d_matrices(
            tmp_path,
            {
                "D": {
                    "d_terms": {"kind": "ixr", "ixr_db": 25.0},
                    "per_antenna": [
                        {
                            "antenna": 0,
                            "feed": 0,
                            "d_term": {"kind": "explicit", "d": [0.01, 0.0]},
                        }
                    ],
                }
            },
        )


@pytest.mark.parametrize(("ixr_db", "phase_rad"), [(20.0, 0.0), (30.0, 0.7)])
def test_an_unpolarized_sky_acquires_the_instrumental_polarization_of_its_ixr(
    tmp_path, ixr_db: float, phase_rad: float
) -> None:
    """``XY / XX = 2 d / (1 + |d|^2)`` with ``|d| = IXR^(-1/2)``, end to end.

    Run through ``Simulator.run`` with only ``D`` enabled.  The shipped
    fixture's ``test_sources`` sky is unpolarized, which the clean run's zero
    cross hands confirm, so every clean cell is ``c I2`` and the leaked cell is
    ``c D D^H``.  At 20 dB the expected ``|XY / XX|`` is ``0.198`` (about
    ``0.10`` of Stokes I per cross hand, ``XX + YY = 2.02 c``); the old
    scaled-rotation realization gave exactly zero.
    """
    clean, pairs = _run(tmp_path / "clean", None)
    leaked, leaked_pairs = _run(
        tmp_path / "leaked",
        {
            # A zero ixr phase is a real leakage, which needs no value convention.
            **({"value_convention": "casa_disk"} if phase_rad != 0.0 else {}),
            "D": {"d_terms": {"kind": "ixr", "ixr_db": ixr_db, "phase_rad": phase_rad}},
        },
    )
    assert pairs == leaked_pairs
    scale = float(np.max(np.abs(clean)))
    assert scale > 0.0
    np.testing.assert_allclose(clean[..., 1:3], 0.0, rtol=0.0, atol=1e-15 * scale)

    ixr_linear = 10.0 ** (ixr_db / 10.0)
    magnitude = 1.0 / math.sqrt(ixr_linear)
    d = magnitude * complex(math.cos(phase_rad), math.sin(phase_rad))
    c = clean[..., 0]

    np.testing.assert_allclose(leaked[..., 0], c * (1.0 + magnitude**2), rtol=1e-12)
    np.testing.assert_allclose(leaked[..., 3], c * (1.0 + magnitude**2), rtol=1e-12)
    np.testing.assert_allclose(leaked[..., 1], c * 2.0 * d, rtol=1e-12)
    np.testing.assert_allclose(leaked[..., 2], c * 2.0 * d.conjugate(), rtol=1e-12)

    # The same statement, as a fraction written from the IXR alone.
    fraction = np.abs(leaked[..., 1]) / np.abs(leaked[..., 0])
    np.testing.assert_allclose(
        fraction, 2.0 * math.sqrt(ixr_linear) / (1.0 + ixr_linear), rtol=1e-12
    )
    assert float(np.min(fraction)) > 0.05


# ---------------------------------------------------------------------------
# CASA-style explicit D-terms map without sign or conjugate
# ---------------------------------------------------------------------------


def test_casa_style_explicit_d_terms_give_the_classic_unpolarized_response(
    tmp_path,
) -> None:
    """``d0 = d_X`` and ``d1 = d_Y`` of the CASA ``[[1, d_X], [d_Y, 1]]`` form.

    Each antenna gets its own complex ``(d_X, d_Y)`` with non-zero imaginary
    parts, so a missing conjugate, a stray minus sign or swapped feeds all
    change at least one of the four correlations.
    """
    casa_d_terms = {
        0: (0.031 + 0.017j, -0.012 + 0.024j),
        1: (-0.022 + 0.009j, 0.015 - 0.028j),
    }
    jones = {
        "value_convention": "casa_disk",
        "D": {
            "d_terms": {"kind": "explicit", "d0": 0.0, "d1": 0.0},
            "per_antenna": [
                {
                    "antenna": antenna,
                    "feed": feed,
                    "d_term": {"kind": "explicit", "d": [value.real, value.imag]},
                }
                for antenna, values in casa_d_terms.items()
                for feed, value in enumerate(values)
            ],
        },
    }

    clean, pairs = _run(tmp_path / "clean", None)
    leaked, _ = _run(tmp_path / "leaked", jones)
    scale = float(np.max(np.abs(clean)))
    np.testing.assert_allclose(clean[..., 1:3], 0.0, rtol=0.0, atol=1e-15 * scale)

    for baseline, (number_p, number_q) in enumerate(pairs):
        dx_p, dy_p = casa_d_terms[number_p]
        dx_q, dy_q = casa_d_terms[number_q]
        c = clean[:, baseline, :, 0]
        expected = {
            0: c * (1.0 + dx_p * dx_q.conjugate()),
            1: c * (dx_p + dy_q.conjugate()),
            2: c * (dy_p + dx_q.conjugate()),
            3: c * (1.0 + dy_p * dy_q.conjugate()),
        }
        for correlation, value in expected.items():
            np.testing.assert_allclose(
                leaked[:, baseline, :, correlation], value, rtol=1e-12, atol=0.0
            )
