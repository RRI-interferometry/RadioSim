"""The m-mode forward-simulator core.

The m-mode solver is a second **complete forward model**, not a Jones term, a point-source optimization, a map maker, or
a new name for the existing direct sum.  It consumes one resolved ``SkyModel``,
forms sky and instrument harmonic representations, evaluates independent forward
matrix-vector products for each ``m``, and synthesizes the existing time-domain
visibility result.

The observing regime is deliberately narrow: the array, beams,
receptors and instrumental terms are fixed in the terrestrial frame;
the phase centre and boresight are the existing fixed zenith; the sky is
sidereal and fixed over one Earth rotation; sample centres are a complete,
unflagged, uniformly spaced Earth Rotation Angle cycle with no duplicated
endpoint; and the output remains a simulated visibility cube.

This package implements **full Stokes**.
``MModeSimulator.supports_polarization`` is explicitly ``True``, a payload with
non-zero ``Q``, ``U`` or ``V`` takes the polarized execution path, and no
speed claim or accelerator claim is made anywhere: a polarized capability is a
statement about which sky the solver integrates, never a performance one.

Modules
-------
``types``
    The canonical digest vocabulary plus the frozen packed-harmonic
    containers, which are inseparable from their value buffers.
``time``
    The exact-turn ``CanonicalEraGrid``, the bundled-IERS context, the
    normalized transform pair and exposure ``sinc``, and the certified
    rational-interval trigonometric kernel.
``frame``
    The frozen-CIRS rigid-ERA frame, the public-Astropy Richardson
    tangent-transport oracle, and the frozen analytic horizon
    oracle.
``harmonics``
    The orthonormal Condon-Shortley scalar harmonics and packed block
    table.
``sky``
    The analytic point-delta, HEALPix solid-angle and hybrid
    coefficient constructions.
``transfer``
    The scalar baseline transfer ``B_lm`` built from the reference RIME
    kernel, its fringe, and the rigid-rotation law.
``solver``
    The whole-``SkyModel`` forward solve and the every-run
    complete frozen-direct gate.
"""

from radiosim.core.mmode.types import (
    FIELD_ORDER,
    MMODE_CONVENTION,
    MMODE_EXECUTION_POLICY,
    MMODE_FRAME_MODEL,
    MMODE_HARMONIC_CONVENTION,
    MMODE_QUADRATURE_POLICY,
    MMODE_STOKES_BRIDGE,
    MMODE_TANGENT_FRAME_M1,
    MMODE_TIME_GRID_CONVENTION,
    MMODE_TRUNCATION_POLICY,
    SPIN_ORDER,
    MModeDimensions,
    ScalarHarmonicCoefficients,
    ScalarPackedCube,
    ScalarPackedTable,
    derive_mmode_dimensions,
)

__all__ = [
    "FIELD_ORDER",
    "MMODE_CONVENTION",
    "MMODE_EXECUTION_POLICY",
    "MMODE_FRAME_MODEL",
    "MMODE_HARMONIC_CONVENTION",
    "MMODE_QUADRATURE_POLICY",
    "MMODE_STOKES_BRIDGE",
    "MMODE_TANGENT_FRAME_M1",
    "MMODE_TIME_GRID_CONVENTION",
    "MMODE_TRUNCATION_POLICY",
    "SPIN_ORDER",
    "MModeDimensions",
    "ScalarHarmonicCoefficients",
    "ScalarPackedCube",
    "ScalarPackedTable",
    "derive_mmode_dimensions",
]
