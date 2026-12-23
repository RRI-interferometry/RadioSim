"""Analytic invariants for the full efield Jones response.

A *second accepted subset* of the same pyuvdata ``beam_type == "efield"`` file
is selected by exactly one authored literal on the FITS source block::

    beams.beam.normalization: uvbeam_peak_common_v1

Its files carry a generally full complex ``data_array`` and a full-stored-grid
unit peak; the ``peak`` subset keeps its identity basis, equal diagonals,
cross-hand-free science, and visible-row peak. The physics is one fixed real
orthogonal conversion per direction and one receptor factorization:

.. math::

    T(\\varphi)=
    \\begin{pmatrix}\\sin\\varphi & -\\cos\\varphi\\\\
    \\cos\\varphi & \\sin\\varphi\\end{pmatrix},
    \\qquad
    J_{\\rm native}[f,c]=\\sum_a \\mathrm{data}[a,f]\\,T(\\varphi)[a,c],

.. math::

    E=C^{\\dagger}J_{\\rm native}\\,R_{\\rm sky}(s),\\qquad
    C\\,E=J_{\\rm native}\\,R_{\\rm sky}(s),

where :math:`R_{\\rm sky}(s)` is the per-direction rotation from the celestial
``(North, East)`` tangent basis into the beam-frame pair, built in the tests
from vectors (:func:`sky_to_beam_rotation`).

**Independent oracles.** Every expectation below is built in the test body from
a published closed form, never by importing the production helper under test:

* the crossed-ideal-dipole file's stored components are bit-identical to
  pyuvdata 3.2.1's own ``ShortDipoleBeam._efield_eval`` -- an independent
  published implementation of the same model -- while the expected
  ``J_native`` is assembled here from the ``(East, North, Up)`` triad, the
  spherical pair :math:`(\\hat\\theta,\\hat\\varphi)`, and Ludwig's third
  definition :math:`\\hat e_{\\rm co}=\\hat\\theta\\cos\\varphi-
  \\hat\\varphi\\sin\\varphi`, :math:`\\hat e_{\\rm cross}=
  \\hat\\theta\\sin\\varphi+\\hat\\varphi\\cos\\varphi`. The two halves are
  written in different coordinates, so a sign, transpose, or row-order mistake
  in :math:`T(\\varphi)` cannot cancel between them;
* the quadrupolar oracle is ``epsilon(theta) = epsilon_0 (theta /
  theta_ref)**2``, ``cross = epsilon(theta) sin(2 phi)``, assembled as
  ``[[co, cross], [-cross, co]]`` -- and never becomes a public production
  model;
* the receptor matrix is rebuilt from the formulas
  ``C = M(basis) @ R(chi)``, ``R(chi) = [[cos chi, sin chi], [-sin chi,
  cos chi]]``, ``M(linear) = [[0, 1], [1, 0]]``, ``M(circular) =
  (1/sqrt(2)) * [[1, i], [1, -i]]`` -- deliberately not imported from
  :mod:`radiosim.core.jones.receptor`, which is the production side; and
* IXR is computed here from the singular values by a total, deterministic,
  fixed-relative-tolerance rule. There is no public production method, public
  dataclass, ``core/beam/__init__.py`` export, or configuration field for it,
  so the diagnostic lives only in these tests.

**Tolerances.** No new tolerance is introduced: every predicate reuses a
constant the accepted code already fixes -- ``_BASIS_TOLERANCE`` and
``_FEED_ANGLE_TOLERANCE_RAD`` of ``1e-12``, the dtype-derived
``normalization_absolute_tolerance``, and the dtype-derived
``scalar_absolute_tolerance`` / ``scalar_relative_tolerance`` pair in the
combined form ``atol + rtol * scale``. The IXR classification tolerance is the
same ``1e-12``, applied relatively. The separation bound
``max(1e-3, 1024 * atol)`` is the only negative control threshold used here.
Nothing below is authorable in YAML.

**Binding.** The subset is selected on ``FITSBeamSourceConfig.normalization``
alone and adds no new production name except the accepted-subset version
literal ``sci005-stage3-full-efield-v1``. This module therefore binds the
subset exclusively through the authored document and through
``load_beam_system``'s ``receptors`` keyword, so no assertion depends on a
private signature.

**The stored basis is validated, never composed.**
``UVBeam._prepare_basis_vector_array`` raises a bare untyped
``NotImplementedError`` for any stored basis with a strictly positive
off-diagonal entry and otherwise *discards* the stored array, rebuilding the
exact native identity per interpolation point, so a stored non-identity basis
either crashes evaluation outside every typed rejection or is silently
replaced. The stored array must therefore be **exactly** the native identity
-- ``1.0`` diagonals and ``0.0`` off-diagonals, at a real floating stored
dtype judged by kind and width with both widths accepted -- under the
precedence *non-finite, then dtype kind, then identity*. There is no
``B = basis * T`` composition: ``J_native[f,c] = sum_a data[a,f] T(phi)[a,c]``
is applied to the native components, and the evaluator keeps
``return_basis_vector=True`` in order to **verify** that the returned array is
the identity, a violated pinned-dependency contract being an internal failure
raised as ``UnsupportedBeamBasisError``. The transpose- and
conjugation-observability is supplied by ``T(phi)`` itself -- real,
non-identity, non-symmetric, and direction-dependent, so it cannot be absorbed
into any constant relabelling -- evaluated against complex efield samples. The
pinned dependency behaviour behind all of this is measured in
``tests/unit/test_core/test_beam_pyuvdata_contract.py``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.core.instrument import AntennaId
from tests.fixtures.beamfits import (
    NON_IDENTITY_STORED_BASES,
    EfieldScienceVariant,
    UnsupportedEfieldVariant,
    build_efield_uvbeam,
    build_efield_variant,
    canonical_azimuth_grid,
    canonical_zenith_angle_grid,
    constant_basis_vector_array,
    crossed_ideal_dipole_components,
    forge_interpolation_basis,
    native_identity_basis_vector_array,
    quadrupolar_native_jones,
    scalar_voltage_reference,
    write_efield_beamfits,
    write_scalar_efield_beamfits,
)
from tests.fixtures.configs import valid_config_mapping

# --- frozen literals ----------------------------------------------------------

#: The one new authored ``normalization`` literal.
FULL_EFIELD_NORMALIZATION = "uvbeam_peak_common_v1"

#: The accepted-subset version literals, one per accepted literal.
SCALAR_SUBSET_VERSION = "tier3-scalar-v1"
FULL_EFIELD_SUBSET_VERSION = "sci005-stage3-full-efield-v1"

#: The four full-efield ``scientific_conventions`` literals.
EFIELD_NORMALIZATION_CONVENTION = "uvbeam_peak_common_v1"
BASIS_CONVERSION_CONVENTION = "uvbeam_theta_phi_chain_tangent_v1"
ZENITH_LIMIT_CONVENTION = "north_east_tangent_limit_v1"
FACTORIZATION_CONVENTION = "receptor_conjugated_celestial_native_efield_v2"

#: The retained structural tolerances, both exactly ``1e-12``.
BASIS_TOLERANCE = 1e-12
FEED_ANGLE_TOLERANCE_RAD = 1e-12

#: The fixed relative classification tolerance, the same constant.
IXR_CLASSIFICATION_TOLERANCE = 1e-12

#: The dtype-derived converted-matrix pair, at ``complex128``.
_EPS = float(np.finfo(np.float64).eps)
ATOL = max(1e-12, 32.0 * _EPS)
RTOL = max(1e-10, 32.0 * _EPS)
NORMALIZATION_ATOL = max(1e-12, 32.0 * _EPS)

#: The separation bound for a negative control.
SEPARATION_BOUND = max(1e-3, 1024.0 * ATOL)

#: The one byte-frozen load-stage message.
FLOAT128_MESSAGE_TEMPLATE = (
    "BeamFITS {path}: beam precision 'float128' would require complex256, but "
    "accepted files and pyuvdata interpolation provide at most complex128; "
    "use a precision whose default is float32 or float64 (the single, mixed or "
    "double preset)."
)

#: The frozen ``exception_type`` per rejected ``probe_kind``. The
#: values are imported per case rather than at module scope, so that a missing error
#: class can never take collection down and hide this module's green controls.
REJECTION_EXCEPTION_BY_PROBE_KIND: dict[str, str] = {
    "power_beam": "UnsupportedBeamTypeError",
    "phased_array_antenna": "UnsupportedBeamTypeError",
    "healpix_pixels": "UnsupportedBeamCoordinateError",
    "zenith_single_valued": "UnsupportedBeamCoordinateError",
    "wrap_continuity": "UnsupportedBeamCoordinateError",
    "grid_coverage": "BeamAngularDomainError",
    "vector_dimension": "UnsupportedBeamBasisError",
    "basis_vector_not_identity": "UnsupportedBeamBasisError",
    "basis_vector_complex": "UnsupportedBeamBasisError",
    "feed_pair": "UnsupportedBeamFeedError",
    "feed_pair_receptor_mismatch": "UnsupportedBeamFeedError",
    "feed_angle": "UnsupportedBeamFeedError",
    "derived_orientation": "UnsupportedBeamFeedError",
    "mount": "UnsupportedBeamFeedError",
    "data_dtype": "UnsupportedBeamPrecisionError",
    "extended_precision": "UnsupportedBeamPrecisionError",
    "basis_vector_non_finite": "NonFiniteBeamResponseError",
    "data_non_finite": "NonFiniteBeamResponseError",
    "data_normalization": "BeamNormalizationError",
    "bandpass": "BeamNormalizationError",
    "visible_only_peak": "BeamNormalizationError",
}

# --- the shipped fixture ------------------------------------------------------

ANT0 = AntennaId(0, "ANT0")
ANT1 = AntennaId(1, "ANT1")

#: A rotated linear receptor: a ``linear`` row with non-zero
#: ``feed_rotation_deg``.
ROTATED_FEED_ROTATION_DEG = 31.0

#: Probe directions, all of them **stored-grid** nodes of the shipped fixture.
#:
#: Every conversion, factorization, and oracle comparison held to a fixed
#: tolerance is evaluated at stored-grid directions -- directions that lie
#: exactly on the file's own ``axis1_array`` and ``axis2_array`` nodes --
#: because that is where the accepted ``az_za_simple`` bilinear interpolation
#: is exact and where the conversion law is therefore the only thing under
#: test. An off-grid probe on this coarse fixture measures the interpolator, whose bilinear error is
#: of order ``1e-1`` there, not the conversion.
#:
#: The first entry is the zenith itself, where the North/East tangent limit
#: lives. The azimuth-uv node ``pi/4`` is included because the quadrupolar
#: cross-hand ``sin(2 phi)`` vanishes on the principal planes and a probe set
#: made only of those would make every cross-hand assertion vacuous.
_PROBE_ZENITH_ANGLE_UV_RAD = np.array(
    [0.0, np.pi / 8.0, np.pi / 4.0, 3.0 * np.pi / 8.0, np.pi / 4.0],
    dtype=np.float64,
)
_PROBE_AZIMUTH_UV_RAD = np.array(
    [
        np.pi / 2.0,
        np.pi / 4.0,
        3.0 * np.pi / 4.0,
        5.0 * np.pi / 4.0,
        7.0 * np.pi / 4.0,
    ],
    dtype=np.float64,
)
PROBE_ALTITUDE_RAD = np.pi / 2.0 - _PROBE_ZENITH_ANGLE_UV_RAD
PROBE_AZIMUTH_RAD = (np.pi / 2.0 - _PROBE_AZIMUTH_UV_RAD) % (2.0 * np.pi)


# --- oracles, written here rather than imported -------------------


#: The conversion: the **constant** real
#: orthogonal ``M`` with ``det M = +1`` and ``M^T = -M``. It carries the native
#: ``(azimuth, zenith-angle)`` components into the chain's own sky tangent
#: pair, the mixed-sign ``(-e_theta, +e_az_uv)`` that the accepted ``P`` term
#: delivers, giving ``J_native[f,0] = -E_theta`` and
#: ``J_native[f,1] = +E_az_uv``.
CHAIN_CONVERSION = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)

#: The wrap-continuity margin factor.
WRAP_SECOND_DIFFERENCE_FACTOR = 8.0


def chain_conversion() -> np.ndarray:
    """Return the constant ``(2, 2)`` conversion ``M``."""
    return np.array(CHAIN_CONVERSION, copy=True)


def ludwig3_map(phi_rad: Any) -> np.ndarray:
    """Return the chain-basis-to-Ludwig-3 map ``S(phi)``, shape ``(..., 2, 2)``.

    Ludwig's third definition is used for **diagnostics and oracles** only.
    In matrix form it is right-multiplication of the chain-basis pair by
    ``S(phi) = [[-cos phi, -sin phi], [sin phi, -cos phi]]``, a **proper**
    rotation with ``det S = +1``. The conversion ``T(phi)`` is
    ``M @ S(phi)``, the Ludwig-3 matrix expressed in the chain basis.
    """
    phi = np.asarray(phi_rad, dtype=np.float64)
    matrix = np.empty(phi.shape + (2, 2), dtype=np.float64)
    matrix[..., 0, 0] = -np.cos(phi)
    matrix[..., 0, 1] = -np.sin(phi)
    matrix[..., 1, 0] = np.sin(phi)
    matrix[..., 1, 1] = -np.cos(phi)
    return matrix


def despin_rotation(angle_rad: Any) -> np.ndarray:
    """Return the zenith de-spin ``R(x)``.

    ``R(x) = [[cos x, sin x], [-sin x, cos x]]``, the rotation the
    zenith predicate ``J(az_uv) = J(az_ref) R(az_uv - az_ref)`` is stated with.
    """
    angle = np.asarray(angle_rad, dtype=np.float64)
    matrix = np.empty(angle.shape + (2, 2), dtype=np.float64)
    matrix[..., 0, 0] = np.cos(angle)
    matrix[..., 0, 1] = np.sin(angle)
    matrix[..., 1, 0] = -np.sin(angle)
    matrix[..., 1, 1] = np.cos(angle)
    return matrix


def radiosim_azimuth_rad(azimuth_uv_rad: Any) -> np.ndarray:
    """Invert the accepted ``az_uv = (pi/2 - az_radiosim) mod 2*pi`` mapping."""
    return np.asarray((np.pi / 2.0 - np.asarray(azimuth_uv_rad)) % (2.0 * np.pi))


def convert_native_jones(
    data: np.ndarray,
    matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``J_native`` for one direction.

    ``J_native[f,c] = sum_a data[a,f] M[a,c]``, with no conjugation and no
    implicit transpose anywhere, and with no intermediate composed basis.
    ``data`` is indexed ``[vector_axis, feed]``, vector axis ``0`` being the
    azimuth component and ``1`` the zenith-angle component. ``matrix``
    defaults to the frozen ``M`` and is a parameter only so the observability
    control can substitute a deliberately corrupted one.
    """
    conversion = chain_conversion() if matrix is None else matrix
    return np.einsum(
        "af,ac->fc",
        np.asarray(data, dtype=np.complex128),
        np.asarray(conversion, dtype=np.float64),
    )


def chain_from_ludwig3(jones_l3: np.ndarray, phi_rad: float) -> np.ndarray:
    """Map a Ludwig-3-stated oracle into the chain basis.

    Each analytic oracle is stated in Ludwig-3 co/cross terms and mapped into
    the chain basis by ``S(phi)`` before comparison with production. Since ``J_chain S(phi) = J_L3`` and ``S`` is
    orthogonal, the map is right-multiplication by ``S(phi)^T``.
    """
    return np.asarray(jones_l3, dtype=np.complex128) @ ludwig3_map(phi_rad).T


def receptor_matrix(basis: str, chi_rad: float) -> np.ndarray:
    """Return the ``C = M(basis) @ R(chi)`` at ``complex128``."""
    rotation = np.array(
        [
            [math.cos(chi_rad), math.sin(chi_rad)],
            [-math.sin(chi_rad), math.cos(chi_rad)],
        ],
        dtype=np.complex128,
    )
    if basis == "linear":
        leading = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    elif basis == "circular":
        leading = (1.0 / math.sqrt(2.0)) * np.array(
            [[1.0, 1.0j], [1.0, -1.0j]],
            dtype=np.complex128,
        )
    else:  # pragma: no cover - the vocabulary has exactly two members
        raise AssertionError(f"unknown receptor basis {basis!r}")
    return leading @ rotation


#: The shipped fixture instrument's geodetic latitude
#: (``tests.fixtures.configs.valid_config_mapping``).
FIXTURE_LATITUDE_RAD = math.radians(-30.72152)


def sky_to_beam_rotation(
    altitude_rad: Any,
    azimuth_rad: Any,
    latitude_rad: float = FIXTURE_LATITUDE_RAD,
) -> np.ndarray:
    """Return ``T[c, k] = t_c . u_k`` per direction, shape ``(..., 2, 2)``.

    Built from vectors in ``(East, North, Up)``, never from an angle formula:
    ``u = (N, E)`` is the celestial pair at ``s`` -- ``N`` the normalized
    projection of the site pole ``(0, cos lat, sin lat)`` onto the tangent
    plane, ``E = N x s`` -- and ``t = (-e_theta, +e_az_uv)`` is the
    beam-frame pair the frozen conversion delivers, with
    ``e_theta = (sin a sin A, sin a cos A, -cos a)`` and
    ``e_az_uv = (-cos A, sin A, 0)``. A field ``e_N N + e_E E`` then has
    tangent components ``T @ (e_N, e_E)``, so ``E = C^dagger J_native T``.
    """
    altitude = np.asarray(altitude_rad, dtype=np.float64)
    azimuth = np.asarray(azimuth_rad, dtype=np.float64)
    shape = np.broadcast_shapes(altitude.shape, azimuth.shape)
    altitude = np.broadcast_to(altitude, shape).reshape(-1)
    azimuth = np.broadcast_to(azimuth, shape).reshape(-1)
    pole = np.array([0.0, math.cos(latitude_rad), math.sin(latitude_rad)])
    rotation = np.empty((altitude.size, 2, 2), dtype=np.float64)
    for index, (alt, az) in enumerate(zip(altitude, azimuth, strict=True)):
        direction = np.array(
            [math.cos(alt) * math.sin(az), math.cos(alt) * math.cos(az), math.sin(alt)]
        )
        north = pole - (pole @ direction) * direction
        north /= np.linalg.norm(north)
        east = np.cross(north, direction)
        theta_hat = np.array(
            [math.sin(alt) * math.sin(az), math.sin(alt) * math.cos(az), -math.cos(alt)]
        )
        az_uv_hat = np.array([-math.cos(az), math.sin(az), 0.0])
        for row, tangent in enumerate((-theta_hat, az_uv_hat)):
            rotation[index, row, 0] = tangent @ north
            rotation[index, row, 1] = tangent @ east
    return rotation.reshape(shape + (2, 2))


def ludwig3_tangent_pair(
    azimuth_uv_rad: float,
    zenith_angle_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(e_co, e_cross)`` as ``(East, North, Up)`` unit vectors.

    Written from the geometry rather than from ``T``: the spherical pair about
    the zenith with ``phi`` measured North through East is
    ``theta_hat = (cos(theta) sin(phi), cos(theta) cos(phi), -sin(theta))`` and
    ``phi_hat = (cos(phi), -sin(phi), 0)``, and Ludwig's third definition
    combines them with ``cos(phi)`` and ``sin(phi)``.
    """
    phi = float(radiosim_azimuth_rad(azimuth_uv_rad))
    theta = float(zenith_angle_rad)
    theta_hat = np.array(
        [
            math.cos(theta) * math.sin(phi),
            math.cos(theta) * math.cos(phi),
            -math.sin(theta),
        ],
        dtype=np.float64,
    )
    phi_hat = np.array([math.cos(phi), -math.sin(phi), 0.0], dtype=np.float64)
    e_co = theta_hat * math.cos(phi) - phi_hat * math.sin(phi)
    e_cross = theta_hat * math.sin(phi) + phi_hat * math.cos(phi)
    return e_co, e_cross


def crossed_dipole_expected_jones(
    azimuth_uv_rad: float,
    zenith_angle_rad: float,
) -> np.ndarray:
    """Return the independent Ludwig-3 projection of two crossed dipoles.

    An infinitesimal dipole along ``p`` has a far field proportional to the
    transverse projection of ``p``, so the voltage it delivers along a tangent
    unit vector is exactly the Euclidean inner product. The ``x`` feed is the
    East-aligned dipole and the ``y`` feed the North-aligned one, which is what
    the file's ``feed_angle`` pair ``(pi/2, 0)`` -- pyuvdata's own "measured
    from north" convention -- declares.
    """
    e_co, e_cross = ludwig3_tangent_pair(azimuth_uv_rad, zenith_angle_rad)
    east = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    north = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    expected = np.zeros((2, 2), dtype=np.complex128)
    expected[0, 0] = east @ e_co
    expected[0, 1] = east @ e_cross
    expected[1, 0] = north @ e_co
    expected[1, 1] = north @ e_cross
    return expected


def ixr_state(sigma_max: float, sigma_min: float) -> str:
    """Return the state by its exact precedence, first match winning."""
    if sigma_max == 0.0 or sigma_min <= IXR_CLASSIFICATION_TOLERANCE * sigma_max:
        return "singular"
    if sigma_max - sigma_min <= IXR_CLASSIFICATION_TOLERANCE * sigma_max:
        return "unitary_scaled"
    return "nonsingular"


def ixr_row(matrix: np.ndarray) -> dict[str, Any]:
    """Return one IXR diagnostic row for a 2x2 complex matrix.

    The singular values are computed in binary64 from the converted matrix
    promoted once to ``complex128``, as the IXR rule requires.
    """
    singular = np.linalg.svd(
        np.asarray(matrix, dtype=np.complex128),
        compute_uv=False,
    )
    sigma_max = float(singular[0])
    sigma_min = float(singular[-1])
    state = ixr_state(sigma_max, sigma_min)
    row: dict[str, Any] = {
        "state": state,
        "sigma_max": sigma_max,
        "sigma_min": sigma_min,
        "condition_number": None,
        "ixr_linear": None,
        "ixr_db": None,
        "leakage_magnitude": None,
    }
    if state == "singular":
        return row
    condition_number = sigma_max / sigma_min
    row["condition_number"] = condition_number
    if state == "unitary_scaled":
        return row
    ixr_linear = ((condition_number + 1.0) / (condition_number - 1.0)) ** 2
    row["ixr_linear"] = ixr_linear
    row["ixr_db"] = 10.0 * math.log10(ixr_linear)
    row["leakage_magnitude"] = 1.0 / math.sqrt(ixr_linear)
    return row


def combined_bound(*matrices: np.ndarray) -> float:
    """Return the ``atol + rtol * scale`` for compared matrices."""
    scale = max(float(np.max(np.abs(np.asarray(item)))) for item in matrices)
    return ATOL + RTOL * scale


# --- document builders and the load seam --------------------------------------


def _stated(time_convention: str | None) -> dict[str, str]:
    """``time_convention`` for a complex file, nothing for a real one."""
    return {} if time_convention is None else {"time_convention": time_convention}


def fits_beams(
    path: Path,
    *,
    normalization: str = FULL_EFIELD_NORMALIZATION,
    frequency_interpolation: str = "cubic",
    time_convention: str | None = None,
) -> dict[str, Any]:
    """One ``shared_fits`` beams block naming this transport and literal."""
    return {
        "mode": "shared_fits",
        "beam": {
            "kind": "fits",
            "angular_interpolation": "bilinear",
            "path": str(path),
            "normalization": normalization,
            "frequency_interpolation": frequency_interpolation,
            **_stated(time_convention),
        },
    }


def per_antenna_fits_beams(
    paths: dict[int, Path],
    *,
    normalization: str = FULL_EFIELD_NORMALIZATION,
    frequency_interpolation: str = "cubic",
    time_convention: str | None = None,
) -> dict[str, Any]:
    """One ``per_antenna_fits`` beams block, one authored transport per antenna.

    Two antennas whose composed ``E`` differs need two **different** files,
    or two per-antenna definitions, each of whose metadata matches its own
    antenna's receptor, which is exactly what this mode expresses and what a single ``shared_fits`` source cannot.
    """
    return {
        "mode": "per_antenna_fits",
        "assignments": [
            {
                "antenna": {"kind": "number", "number": number},
                "beam": {
                    "kind": "fits",
                    "angular_interpolation": "bilinear",
                    "path": str(path),
                    "normalization": normalization,
                    "frequency_interpolation": frequency_interpolation,
                    **_stated(time_convention),
                },
            }
            for number, path in sorted(paths.items())
        ],
    }


def receptors_block(
    *,
    basis: str = "linear",
    feed_rotation_deg: float = 0.0,
    output_basis: str = "auto",
    overrides: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """One strict ``receptors:`` section in the accepted Tier-5 spelling."""
    block: dict[str, Any] = {
        "default": {"basis": basis, "feed_rotation_deg": feed_rotation_deg},
        "output_basis": output_basis,
    }
    if overrides is not None:
        block["overrides"] = overrides
    return block


class _MemoryLoader:
    """Return one already-built dependency object at the injectable seam."""

    def __init__(self, beam: Any) -> None:
        self.beam = beam
        self.paths: list[Path] = []

    def read(self, path: Path) -> Any:
        self.paths.append(Path(path))
        return self.beam


def resolve_document(
    tmp_path: Path,
    beams: dict[str, Any],
    *,
    receptors: dict[str, Any] | None = None,
    beam_precision: str | None = None,
) -> Any:
    """Resolve one document against the shipped two-antenna fixture."""
    from radiosim.io.config_resolution import ConfigurationSource, resolve_config

    tmp_path.mkdir(parents=True, exist_ok=True)
    overrides: dict[str, Any] = {"beams": beams}
    if receptors is not None:
        overrides["receptors"] = receptors
    data = valid_config_mapping(tmp_path, **overrides)
    if beam_precision is not None:
        data["execution"]["precision"] = {"default": beam_precision}
    return resolve_config(
        data,
        source=ConfigurationSource.for_mapping(
            base_dir=tmp_path,
            invocation_dir=tmp_path,
        ),
    )


def load_efield_system(
    tmp_path: Path,
    *,
    beam: Any = None,
    path: Path | None = None,
    beams: dict[str, Any] | None = None,
    normalization: str = FULL_EFIELD_NORMALIZATION,
    time_convention: str | None = None,
    receptors: dict[str, Any] | None = None,
    beam_precision: str | None = None,
    pass_receptors: bool = True,
    pass_latitude: bool = True,
) -> tuple[Any, Any, Any]:
    """Return ``(system, receptor_set, resolved_beam_state)`` for one document.

    ``beam`` injects an already-built dependency object through the private
    loader seam ``core/beam/runtime._load_beam_system`` already exposes, which
    is how the accepted suite reaches states pyuvdata refuses to write. When it
    is ``None`` the real transport at ``path`` is read by the production
    loader. ``beams`` overrides the whole beams block for the modes a single
    ``shared_fits`` source cannot express.

    The receptor half of the feed checks happens at beam-system load and
    reuses ``load_beam_system``'s ``receptors`` keyword, so that keyword is the only widened surface this module binds.
    """
    from radiosim.core.beam.resolution import resolve_beam_assignments
    from radiosim.core.beam.runtime import (
        _load_beam_system,  # pyright: ignore[reportPrivateUsage]
        _ProductionUVBeamLoader,  # pyright: ignore[reportPrivateUsage]
    )
    from radiosim.core.instrument_resolution import resolve_instrument
    from radiosim.core.receptor import resolve_receptors

    tmp_path.mkdir(parents=True, exist_ok=True)
    if beams is None:
        if path is None:
            path = tmp_path / "efield.beamfits"
            if not path.exists():
                path.write_bytes(b"injected dependency transport for a probe")
        beams = fits_beams(
            path, normalization=normalization, time_convention=time_convention
        )
    bundle = resolve_document(
        tmp_path,
        beams,
        receptors=receptors,
        beam_precision=beam_precision,
    )
    runtime = bundle.runtime
    instrument = resolve_instrument(runtime.instrument)
    receptor_set = resolve_receptors(runtime.receptors, instrument)
    state = resolve_beam_assignments(runtime.beams, instrument)
    loader = _ProductionUVBeamLoader() if beam is None else _MemoryLoader(beam)
    system = _load_beam_system(
        state,
        observation_frequencies_hz=runtime.frequency.channel_frequencies_hz,
        precision=runtime.execution.precision,
        loader=loader,
        receptors=receptor_set if pass_receptors else None,
        site_latitude_rad=(
            math.radians(instrument.location.latitude_deg) if pass_latitude else None
        ),
    )
    return system, receptor_set, state


def evaluate(
    system: Any,
    antenna_id: AntennaId = ANT0,
    *,
    frequency_hz: float = 100e6,
    altitude_rad: np.ndarray = PROBE_ALTITUDE_RAD,
    azimuth_rad: np.ndarray = PROBE_AZIMUTH_RAD,
    time_mjd: float = 60000.0,
) -> np.ndarray:
    """Evaluate one antenna's composed ``E`` batch.

    ``evaluate_jones`` gains no parameter: an efield antenna carries no squint,
    so both squint boresight keywords remain ``None`` for it.
    """
    return np.asarray(
        system.evaluate_jones(
            antenna_id,
            altitude_rad=altitude_rad,
            azimuth_rad=azimuth_rad,
            frequency_hz=frequency_hz,
            time_mjd=time_mjd,
        )
    )


# ==============================================================================
# Green controls: the fixtures and the oracles, with no full-efield surface involved
# ==============================================================================


def test_the_crossed_dipole_fixture_reproduces_pyuvdatas_short_dipole_beam() -> None:
    """The stored components are an independent published model, not our own.

    ``pyuvdata.analytic_beam.ShortDipoleBeam._efield_eval`` documents "The
    first dimension is for [azimuth, zenith angle] in that order, the second
    dimension is for feed [e, n] in that order", which is the vector-axis
    convention the conversion assumes. Agreement here is what makes every sign
    assertion in this module a statement about RadioSim rather than about the
    fixture.
    """
    from pyuvdata.analytic_beam import ShortDipoleBeam

    azimuth = canonical_azimuth_grid()
    zenith_angle = np.full(azimuth.size, 0.37)
    reference = ShortDipoleBeam()
    evaluated = reference.efield_eval(
        az_array=azimuth,
        za_array=zenith_angle,
        freq_array=np.array([100e6], dtype=np.float64),
    )

    assert tuple(reference.feed_array) == ("x", "y")
    fixture = crossed_ideal_dipole_components(
        azimuth_uv_rad=azimuth,
        zenith_angle_rad=zenith_angle,
    )
    np.testing.assert_array_equal(evaluated[:, :, 0, :], fixture)


def test_the_frozen_conversion_matrix_is_constant_orthogonal_and_antisymmetric() -> (
    None
):
    """The conversion ``M``.

    ``M`` is real, constant, orthogonal with ``M^T M = I_2``, and
    **antisymmetric** with ``M^T = -M``; it preserves total field power
    exactly, by construction rather than by measurement, and being a proper
    rotation it introduces no reflection into the chain. Its realized
    orthogonality residual is exactly zero, ``M`` being a constant
    permutation, so the fixed ``_BASIS_TOLERANCE`` bounds it with room to
    spare.
    """
    matrix = chain_conversion()

    assert matrix.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(matrix, np.array([[0.0, 1.0], [-1.0, 0.0]]))
    assert float(np.linalg.det(matrix)) == 1.0
    np.testing.assert_array_equal(matrix.T @ matrix, np.eye(2))
    assert float(np.max(np.abs(matrix.T @ matrix - np.eye(2)))) <= BASIS_TOLERANCE
    # Antisymmetry is what makes the orientation of ``M`` directly observable.
    np.testing.assert_array_equal(matrix.T, -matrix)
    # Power preservation is then a corollary rather than a second measurement.
    vectors = np.array([[0.3, -0.8], [1.4, 0.2], [-0.5, -0.5]], dtype=np.float64)
    rotated = vectors @ matrix
    assert (
        float(np.max(np.abs(np.sum(rotated**2, axis=-1) - np.sum(vectors**2, axis=-1))))
        <= BASIS_TOLERANCE
    )


def test_the_ludwig3_map_is_a_proper_rotation_and_factors_the_shipped_matrix() -> None:
    """``S(phi)`` is **proper**, and ``T = M S``.

    ``T(phi) = M S(phi)`` is a statement about the beam in Ludwig-3 terms
    expressed in the chain basis; because ``S`` is proper, the two differ by a
    rotation rather than a reflection, so Stokes-``V`` physics is preserved.
    """
    phi = np.linspace(-3.0 * np.pi, 3.0 * np.pi, 97, dtype=np.float64)
    maps = ludwig3_map(phi)

    assert maps.dtype == np.dtype(np.float64)
    assert float(np.max(np.abs(np.linalg.det(maps) - 1.0))) <= BASIS_TOLERANCE
    products = np.einsum("nac,nab->ncb", maps, maps)
    assert float(np.max(np.abs(products - np.eye(2)))) <= BASIS_TOLERANCE

    shipped = np.empty(phi.shape + (2, 2), dtype=np.float64)
    shipped[..., 0, 0] = np.sin(phi)
    shipped[..., 0, 1] = -np.cos(phi)
    shipped[..., 1, 0] = np.cos(phi)
    shipped[..., 1, 1] = np.sin(phi)
    np.testing.assert_allclose(
        chain_conversion() @ maps, shipped, rtol=0.0, atol=BASIS_TOLERANCE
    )


def test_the_frozen_conversion_reproduces_the_s_mapped_dipole_oracle() -> None:
    """The crossed-ideal-dipole case "fixes signs,
    row/column order, and zenith limits", "stated in Ludwig-3 co/cross terms
    and mapped into the chain basis by ``S(phi)`` before comparison with
    production".

    The two sides are written in different coordinates: the stored components
    live in ``(azimuth, zenith angle)`` and the expectation in the
    ``(East, North, Up)`` triad through ``e_co`` and ``e_cross``, carried into
    the chain basis by ``S(phi)^T``. A transposed or sign-flipped ``M`` fails
    here even though both sides describe the same two dipoles.
    """
    azimuth = canonical_azimuth_grid()
    zenith_angle = canonical_zenith_angle_grid()

    worst = 0.0
    for az_value in azimuth:
        for za_value in zenith_angle:
            data = crossed_ideal_dipole_components(
                azimuth_uv_rad=az_value,
                zenith_angle_rad=za_value,
            )
            observed = convert_native_jones(data)
            expected = chain_from_ludwig3(
                crossed_dipole_expected_jones(float(az_value), float(za_value)),
                float(radiosim_azimuth_rad(az_value)),
            )
            worst = max(worst, float(np.max(np.abs(observed - expected))))
    assert worst <= ATOL + RTOL * 1.0


def test_the_crossed_dipole_zenith_row_satisfies_the_de_spin_predicate() -> None:
    """The zenith rule.

    Requiring the converted matrices of that row to be **equal** is wrong: the
    chain tangent pair spins with the azimuth coordinate at the pole while the
    physical response is one fixed map, so under any constant ``M`` the
    converted ``za = 0`` row spreads by the full response scale -- measured at
    exactly ``2.0`` -- and a perfectly valid file would be rejected. What is
    single-valued is the **de-spun** matrix, equivalently that
    ``J(az_uv) R(az_uv)^T`` is constant across the row.

    Both halves are asserted here, because the failure of the equality form is
    what makes the de-spun form necessary rather than stylistic.
    """
    azimuth = canonical_azimuth_grid()
    matrices = np.stack(
        [
            convert_native_jones(
                crossed_ideal_dipole_components(
                    azimuth_uv_rad=value,
                    zenith_angle_rad=0.0,
                ),
            )
            for value in azimuth
        ]
    )
    de_spun = np.stack(
        [
            matrices[index] @ despin_rotation(float(azimuth[index])).T
            for index in range(azimuth.size)
        ]
    )

    assert float(np.max(np.abs(de_spun - de_spun[0]))) <= combined_bound(de_spun)
    # The equality form fails on exactly this valid file.
    assert float(np.max(np.abs(matrices - matrices[0]))) >= SEPARATION_BOUND


def test_the_zenith_value_is_the_az_radiosim_zero_member_of_the_de_spun_row() -> None:
    """RadioSim uses the ``az_radiosim = 0`` member as the zenith value, where
    the chain pair is exactly ``-(N_hat, E_hat)`` -- a genuinely common sign at
    that one point, cancelling in ``V = J_p B J_q^dagger`` -- so the North/East
    tangent limit survives there.

    An East-aligned dipole at the zenith responds only along ``E_hat`` and a
    North-aligned one only along ``N_hat``, so against the ``-(N_hat, E_hat)``
    pair the converted matrix is exactly the negated exchange matrix.
    """
    azimuth_uv = float((np.pi / 2.0 - 0.0) % (2.0 * np.pi))
    matrix = convert_native_jones(
        crossed_ideal_dipole_components(
            azimuth_uv_rad=azimuth_uv,
            zenith_angle_rad=0.0,
        ),
    )

    negated_exchange = -np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    assert float(np.max(np.abs(matrix - negated_exchange))) <= combined_bound(matrix)


def test_the_quadrupolar_oracle_has_principal_plane_zeros_and_row_parity() -> None:
    """``beam_physics_scope.md``: the cross-polar term vanishes on the
    principal planes ``phi = 0, pi/2``, peaks at ``phi = pi/4``, and the two
    feed rows carry opposite parity, so the matrix is ``[[co, cross],
    [-cross, co]]`` rather than ``diag(co, co)``.
    """
    zenith_angle = 0.8
    principal = [
        np.pi / 2.0,
        0.0,
        -np.pi / 2.0,
        np.pi,
    ]  # az_uv where phi = 0, pi/2, ...
    for az_value in principal:
        jones = quadrupolar_native_jones(
            azimuth_uv_rad=az_value,
            zenith_angle_rad=zenith_angle,
        )
        assert abs(complex(jones[0, 1])) <= ATOL
        assert abs(complex(jones[1, 0])) <= ATOL

    peak = quadrupolar_native_jones(
        azimuth_uv_rad=np.pi / 4.0,
        zenith_angle_rad=zenith_angle,
    )
    assert abs(complex(peak[0, 1])) > SEPARATION_BOUND
    # Opposite parity: the two cross-hands are exact negatives of each other
    # up to the per-row phase the fixture applies.
    from tests.fixtures.beamfits import QUADRUPOLAR_ROW_PHASE_SLOPE

    phases = [
        np.exp(1j * slope * zenith_angle) for slope in QUADRUPOLAR_ROW_PHASE_SLOPE
    ]
    assert (
        abs(complex(peak[0, 1]) / phases[1] + complex(peak[1, 0]) / phases[0]) <= ATOL
    )
    # Genuinely complex, so a conjugation mistake in the conversion shows up.
    assert abs(complex(peak[0, 0]).imag) > SEPARATION_BOUND


def test_the_quadrupolar_zenith_row_is_single_valued_under_the_row_phase() -> None:
    """The deterministic row phase is a function of zenith angle alone, so the
    fixture satisfies the zenith rule while still being complex
    everywhere off the zenith."""
    azimuth = canonical_azimuth_grid()
    matrices = np.stack(
        [
            quadrupolar_native_jones(azimuth_uv_rad=value, zenith_angle_rad=0.0)
            for value in azimuth
        ]
    )
    assert float(np.max(np.abs(matrices - np.eye(2)))) <= ATOL


def test_the_frozen_conversion_is_continuous_across_the_azimuth_wrap() -> None:
    """The wrap witness: the converted difference across the seam
    is compared against the difference across the adjacent interior pair."""
    azimuth = canonical_azimuth_grid()
    zenith_angle = 0.42

    def converted(index: int) -> np.ndarray:
        value = float(azimuth[index])
        return convert_native_jones(
            crossed_ideal_dipole_components(
                azimuth_uv_rad=value,
                zenith_angle_rad=zenith_angle,
            ),
        )

    matrices = [converted(index) for index in range(azimuth.size)]
    wrap_delta = float(np.max(np.abs(matrices[-1] - matrices[0])))
    interior_delta = float(np.max(np.abs(matrices[-2] - matrices[-1])))
    assert wrap_delta <= interior_delta + combined_bound(*matrices)


def test_the_scalar_subset_file_is_not_zenith_single_valued_under_the_conversion() -> (
    None
):
    """An identity-basis scalar file generally fails exactly
    this predicate, which is the honest boundary between the two accepted
    subsets.

    The accepted scalar subset reads its diagonal directly and calls the result
    one direction-independent scalar; the full-efield subset reads the same
    bytes as azimuth and zenith-angle field components, which turns the same
    file into ``s * T(phi)``. The zenith row is then a family of different
    physical matrices, which is exactly what the rule rejects.
    """
    azimuth = canonical_azimuth_grid()
    matrices = []
    for value in azimuth:
        scalar = complex(
            scalar_voltage_reference(
                azimuth_uv_rad=value,
                zenith_angle_rad=0.0,
                frequency_index=0,
            )
        )
        data = np.zeros((2, 2), dtype=np.complex128)
        data[0, 0] = scalar
        data[1, 1] = scalar
        matrices.append(convert_native_jones(data))

    stacked = np.stack(matrices)
    de_spun = np.stack(
        [
            stacked[index] @ despin_rotation(float(azimuth[index])).T
            for index in range(azimuth.size)
        ]
    )
    spread = float(np.max(np.abs(de_spun - de_spun[0])))
    assert spread >= max(1e-3, 1024.0 * ATOL)


def test_the_scalar_reading_and_the_full_efield_conversion_of_one_file_diverge() -> (
    None
):
    """The ``scalar_subset_control`` row: the two accepted literals
    are two *interpretations* of the same bytes, not a repair of one another,
    and the retained witness is the measured divergence.
    """
    azimuth_uv = np.pi / 4.0
    zenith_angle = 0.31
    scalar = complex(
        scalar_voltage_reference(
            azimuth_uv_rad=azimuth_uv,
            zenith_angle_rad=zenith_angle,
            frequency_index=0,
        )
    )
    data = np.zeros((2, 2), dtype=np.complex128)
    data[0, 0] = scalar
    data[1, 1] = scalar

    scalar_reading = scalar * np.eye(2, dtype=np.complex128)
    full_efield_reading = convert_native_jones(data)
    residual = float(np.max(np.abs(scalar_reading - full_efield_reading)))
    assert residual >= max(1e-3, 1024.0 * ATOL)


@pytest.mark.parametrize(
    ("label", "matrix", "state"),
    [
        pytest.param(
            "rank_one",
            np.array([[1.0, 2.0], [0.5, 1.0]], dtype=np.complex128),
            "singular",
            id="singular_rank_one",
        ),
        pytest.param(
            "all_zero",
            np.zeros((2, 2), dtype=np.complex128),
            "singular",
            id="singular_all_zero",
        ),
        pytest.param(
            "scaled_identity",
            0.37 * np.eye(2, dtype=np.complex128),
            "unitary_scaled",
            id="unitary_scaled_identity",
        ),
        pytest.param(
            "generic",
            np.array([[1.0, 0.25j], [-0.1, 0.6]], dtype=np.complex128),
            "nonsingular",
            id="nonsingular_generic",
        ),
    ],
)
def test_the_ixr_classification_rule_assigns_each_state_by_precedence(
    label: str,
    matrix: np.ndarray,
    state: str,
) -> None:
    """The total, deterministic, fixed-relative-tolerance rule.

    The rank-one matrix is mathematically singular; depending on the
    platform's LAPACK its computed ``sigma_min`` is either an exact zero
    (linux-64 OpenBLAS) or a rounding remnant of order ``1e-16``
    (osx-arm64), and the frozen rule is insensitive to which: ``singular``
    holds whenever ``sigma_min <= 1e-12 * sigma_max``, which is exactly why
    an exact-tie rule is not used. The all-zero matrix is the
    degenerate overlap that rule 1's first clause settles.
    """
    row = ixr_row(matrix)

    assert row["state"] == state
    assert row["sigma_max"] >= row["sigma_min"] >= 0.0
    if label == "rank_one":
        assert (
            0.0 <= row["sigma_min"] <= IXR_CLASSIFICATION_TOLERANCE * row["sigma_max"]
        )


def test_a_receptor_conjugated_scaled_identity_is_unitary_scaled() -> None:
    """A matrix that is exactly ``b C^dagger C`` for unitary
    ``C`` returns a split of the same order, so the state must survive the
    realized floating split rather than demand an exact tie."""
    matrices = [
        receptor_matrix(basis, chi).conj().T
        @ (0.83 * np.eye(2, dtype=np.complex128))
        @ receptor_matrix(basis, chi)
        for basis, chi in (("linear", 0.0), ("circular", 0.54), ("linear", -1.1))
    ]
    # The skew leakage form ``[[1, d], [-conj(d), 1]]`` is the same state for
    # the same reason: ``D^H D = (1 + |d|**2) I`` exactly.
    matrices.append(np.array([[1.0, 0.2], [-0.2, 1.0]], dtype=np.complex128))
    matrices.append(np.array([[1.0, 0.3j], [0.3j, 1.0]], dtype=np.complex128))

    for matrix in matrices:
        row = ixr_row(matrix)
        assert row["state"] == "unitary_scaled"
        assert row["condition_number"] is not None
        assert 1.0 <= float(row["condition_number"]) <= 1.0 + 2e-12
        assert row["ixr_linear"] is None
        assert row["ixr_db"] is None
        assert row["leakage_magnitude"] is None


def test_the_ixr_derived_fields_are_null_or_finite_exactly_per_state() -> None:
    """The per-state field contract, and the cross-field
    rule that no infinite or ``NaN`` value is ever written."""
    singular = ixr_row(np.array([[1.0, 2.0], [0.5, 1.0]], dtype=np.complex128))
    assert singular["condition_number"] is None
    assert singular["ixr_linear"] is None
    assert singular["ixr_db"] is None
    assert singular["leakage_magnitude"] is None

    nonsingular = ixr_row(np.array([[1.0, 0.25j], [-0.1, 0.6]], dtype=np.complex128))
    for field in ("condition_number", "ixr_linear", "ixr_db", "leakage_magnitude"):
        value = nonsingular[field]
        assert value is not None
        assert math.isfinite(float(value))
    condition_number = float(nonsingular["condition_number"])
    assert condition_number - 1.0 > IXR_CLASSIFICATION_TOLERANCE
    assert condition_number < 1e12


def test_the_leakage_cross_check_inverts_the_scope_documents_relation() -> None:
    """``|d| = 1 / sqrt(IXR_J)`` on every ``nonsingular`` row, so that an
    inverted-formula regression cannot pass unnoticed.

    The two limits are: ``|d| -> 0`` as
    ``IXR_dB -> infinity`` and ``|d| = 1`` at ``IXR_dB = 0``, with
    ``IXR_dB = -20 log10 |d|``. The ``1 +/- |d|`` singular-value pair belongs
    to the **Hermitian** leakage form ``[[1, d], [conj(d), 1]]``; the
    skew form ``[[1, d], [-conj(d), 1]]`` satisfies
    ``D^H D = (1 + |d|**2) I`` exactly and is therefore ``unitary_scaled``
    with no finite IXR at all, which is why it is exercised as its own state
    witness in :func:`test_a_receptor_conjugated_scaled_identity_is_unitary_scaled`
    rather than here.
    """
    for leakage in (0.001, 0.01, 0.05, 0.2, 0.5):
        matrix = np.array([[1.0, leakage], [leakage, 1.0]], dtype=np.complex128)
        row = ixr_row(matrix)
        assert row["state"] == "nonsingular"
        assert abs(row["sigma_max"] - (1.0 + leakage)) <= 1e-12
        assert abs(row["sigma_min"] - (1.0 - leakage)) <= 1e-12
        assert abs(float(row["leakage_magnitude"]) - leakage) <= 1e-12
        assert abs(float(row["ixr_db"]) - (-20.0 * math.log10(leakage))) <= 1e-9
        # The two relations must agree in both directions.
        condition_number = float(row["condition_number"])
        assert abs(condition_number - (1.0 + leakage) / (1.0 - leakage)) <= 1e-12
        assert abs(
            float(row["ixr_linear"]) - 10.0 ** (float(row["ixr_db"]) / 10.0)
        ) <= 1e-9 * float(row["ixr_linear"])


def test_a_peak_document_keeps_todays_beam_provenance_snapshot_keys(
    tmp_path: Path,
) -> None:
    """Every new ``BeamFileProvenance`` field is declared with
    an exact ``None`` default and left ``None`` on the scalar path, and
    ``models._optional_block_fields`` then omits it "from both ``to_snapshot``
    and the canonical fingerprint payload", so "a ``peak`` document's beam
    snapshot, scientific digest, HDF5 ``provenance/beam_json``, and result
    bytes are byte-identical to today".

    This is the disabled-control half, pinned as a key
    set so that a widening which forgot the ``None`` default fails here rather
    than in a fingerprint diff.
    """
    written = write_scalar_efield_beamfits(tmp_path)
    system, _receptors, _state = load_efield_system(
        tmp_path,
        path=written.path,
        time_convention="exp_plus_i_omega_t",
        normalization="peak",
        receptors=receptors_block(),
    )

    snapshot = system.state.to_snapshot()
    handler = snapshot["handlers"][0]
    assert sorted(handler) == [
        "definition_fingerprint",
        "file",
        "handler_id",
        "kind",
        "scientific_fingerprint",
        "voltage_feature_scale_by_frequency",
    ]
    assert sorted(handler["file"]) == [
        "antenna_type",
        "azimuth_step_rad",
        "basis_tolerance",
        "beam_type",
        "data_normalization",
        "data_shape",
        "feed_array",
        "frequency_count",
        "frequency_max_hz",
        "frequency_min_hz",
        "mount_type",
        "native_dtype",
        "normalization_absolute_tolerance",
        "pixel_coordinate_system",
        "pyuvdata_version",
        "resolved_path",
        "scalar_absolute_tolerance",
        "scalar_relative_tolerance",
        "sha256",
        "size_bytes",
        # Present because this file's samples are complex; a real file has none.
        "time_convention",
        "x_orientation",
        "zenith_angle_max_rad",
        "zenith_angle_step_rad",
    ]
    assert handler["file"]["x_orientation"] == "east"
    assert handler["file"]["basis_tolerance"] == BASIS_TOLERANCE


def test_a_peak_document_still_evaluates_a_scalar_response_with_no_cross_hands(
    tmp_path: Path,
) -> None:
    """The accepted scalar subset is unchanged: its composed
    response stays ``e I2`` with exactly zero cross-hands and exactly equal
    diagonals (this gate changes no byte of the ``peak``
    path)."""
    written = write_scalar_efield_beamfits(tmp_path)
    system, _receptors, _state = load_efield_system(
        tmp_path,
        path=written.path,
        time_convention="exp_plus_i_omega_t",
        normalization="peak",
        receptors=receptors_block(),
    )

    response = evaluate(system)
    assert response.shape == (PROBE_ALTITUDE_RAD.size, 2, 2)
    np.testing.assert_array_equal(response[:, 0, 1], np.zeros(response.shape[0]))
    np.testing.assert_array_equal(response[:, 1, 0], np.zeros(response.shape[0]))
    np.testing.assert_array_equal(response[:, 0, 0], response[:, 1, 1])


def test_a_peak_document_response_key_is_still_exactly_the_handler_id(
    tmp_path: Path,
) -> None:
    """An antenna with no efield definition contributes no key
    at all and produces a byte-identical response key to today."""
    written = write_scalar_efield_beamfits(tmp_path)
    system, _receptors, _state = load_efield_system(
        tmp_path,
        path=written.path,
        time_convention="exp_plus_i_omega_t",
        normalization="peak",
        receptors=receptors_block(feed_rotation_deg=ROTATED_FEED_ROTATION_DEG),
    )

    handler_id = system.state.handlers[0].handler_id
    assert system.response_key(ANT0) == handler_id
    assert system.response_key(ANT1) == handler_id


# ==============================================================================
# The full-efield accepted subset
# ==============================================================================


def test_the_full_efield_literal_resolves_into_the_beam_definition(
    tmp_path: Path,
) -> None:
    """``FITSBeamSourceConfig.normalization`` widens from
    ``Literal["peak"]`` to ``Literal["peak", "uvbeam_peak_common_v1"]``,
    "keeping its ``"peak"`` default, and the resolved leaf
    ``ResolvedFITSBeamDefinition.normalization`` widens identically"."""
    written = write_efield_beamfits(tmp_path)
    bundle = resolve_document(
        tmp_path,
        fits_beams(written.path),
        receptors=receptors_block(),
    )

    beams = bundle.runtime.beams
    assert beams.mode == "shared_fits"
    # ``ResolvedSharedFITSBeamsInput`` exposes exactly one ``beam`` leaf; the
    # ``assignments`` tuple belongs to ``per_antenna_fits`` and ``mixed``
    # alone, which is the only spelling for each mode.
    definition = beams.beam
    assert definition.normalization == FULL_EFIELD_NORMALIZATION
    assert definition.kind == "fits"


def test_the_two_normalization_literals_never_share_a_definition_fingerprint(
    tmp_path: Path,
) -> None:
    """Because the resolved leaf's ``definition_fingerprint``
    payload already binds ``normalization``, and because the pre-load handler
    key already includes it, the two literals never share a loaded handler and
    a ``peak`` document's every fingerprint stays byte-identical."""
    written = write_efield_beamfits(tmp_path)
    scalar = resolve_document(
        tmp_path / "scalar",
        fits_beams(written.path, normalization="peak"),
        receptors=receptors_block(),
    )
    full = resolve_document(
        tmp_path / "full",
        fits_beams(written.path),
        receptors=receptors_block(),
    )

    scalar_definition = scalar.runtime.beams.beam
    full_definition = full.runtime.beams.beam
    assert scalar_definition.normalization == "peak"
    assert full_definition.normalization == FULL_EFIELD_NORMALIZATION
    assert (
        scalar_definition.definition_fingerprint
        != full_definition.definition_fingerprint
    )


def test_a_full_efield_file_loads_and_records_the_accepted_subset_version(
    tmp_path: Path,
) -> None:
    """The internal accepted-subset version literal is exactly
    ``tier3-scalar-v1`` for ``peak`` and exactly
    ``sci005-stage3-full-efield-v1`` for ``uvbeam_peak_common_v1``; it enters
    the handler pre-load key and the handler scientific fingerprint exactly
    where the scalar literal does today.

    The version literal is not a public field, so what is asserted here is the
    consequence that the same bytes under the two literals are
    two different loaded handlers with two different scientific fingerprints.
    """
    written = write_efield_beamfits(tmp_path)
    full_system, _receptors, _state = load_efield_system(
        tmp_path / "full",
        path=written.path,
        receptors=receptors_block(),
    )

    handler = full_system.state.handlers[0]
    assert handler.kind == "fits"
    assert handler.file is not None
    assert handler.file.sha256 == written.sha256
    assert handler.file.data_normalization == "peak"
    assert tuple(handler.file.feed_array) == ("x", "y")

    scalar_written = write_scalar_efield_beamfits(tmp_path / "scalar")
    scalar_system, _r, _s = load_efield_system(
        tmp_path / "scalar",
        path=scalar_written.path,
        time_convention="exp_plus_i_omega_t",
        normalization="peak",
        receptors=receptors_block(),
    )
    assert (
        handler.scientific_fingerprint
        != scalar_system.state.handlers[0].scientific_fingerprint
    )


def test_the_loaded_full_efield_response_is_a_generally_full_two_by_two(
    tmp_path: Path,
) -> None:
    """The full-efield subset accepts a generally full matrix -- the scalar
    subset would have rejected these same bytes for carrying cross-polar
    terms."""
    written = write_efield_beamfits(tmp_path, science=EfieldScienceVariant.QUADRUPOLAR)
    system, _receptors, _state = load_efield_system(
        tmp_path,
        path=written.path,
        time_convention="exp_plus_i_omega_t",
        receptors=receptors_block(),
    )

    response = evaluate(system)
    assert response.shape == (PROBE_ALTITUDE_RAD.size, 2, 2)
    assert np.all(np.isfinite(response))
    assert float(np.max(np.abs(response[:, 0, 1]))) > SEPARATION_BOUND
    assert float(np.max(np.abs(response[:, 1, 0]))) > SEPARATION_BOUND
    assert float(np.max(np.abs(response[:, 0, 0] - response[:, 1, 1]))) > 0.0


def test_the_composed_e_equals_the_independent_receptor_conjugated_oracle(
    tmp_path: Path,
) -> None:
    """``E = C^dagger J_native T`` and ``C E = J_native T``.

    ``J_native`` here is the independent Ludwig-3 projection of the crossed
    dipole pair, ``T`` the vector-built celestial-to-beam-frame rotation, and
    ``C`` is rebuilt from the formulas, so every factor of the production
    composition is checked at once: the factorization residual and the
    chain-order residual are exactly these two measurements.
    """
    written = write_efield_beamfits(tmp_path)
    system, receptor_set, _state = load_efield_system(
        tmp_path,
        path=written.path,
        receptors=receptors_block(feed_rotation_deg=0.0),
    )

    response = evaluate(system)
    receptor = receptor_set.receptor_by_antenna[ANT0]
    composed_receptor = receptor_matrix(receptor.basis, receptor.feed_rotation_rad)
    frame = sky_to_beam_rotation(PROBE_ALTITUDE_RAD, PROBE_AZIMUTH_RAD)

    for index in range(PROBE_ALTITUDE_RAD.size):
        zenith_angle = float(np.pi / 2.0 - PROBE_ALTITUDE_RAD[index])
        azimuth_uv = float((np.pi / 2.0 - PROBE_AZIMUTH_RAD[index]) % (2.0 * np.pi))
        native = chain_from_ludwig3(
            crossed_dipole_expected_jones(azimuth_uv, zenith_angle),
            float(radiosim_azimuth_rad(azimuth_uv)),
        )
        expected = composed_receptor.conj().T @ native @ frame[index]
        bound = combined_bound(expected, response[index])
        assert float(np.max(np.abs(response[index] - expected))) <= bound
        # ``C E = J_native T`` is the same statement read the other way.
        assert (
            float(
                np.max(
                    np.abs(composed_receptor @ response[index] - native @ frame[index])
                )
            )
            <= bound
        )


def test_the_factorization_holds_for_a_rotated_linear_and_a_circular_receptor(
    tmp_path: Path,
) -> None:
    """The cases cover a ``linear`` row with non-zero ``feed_rotation_deg``
    and rows for both receptor bases; the ``C`` inside ``E`` must be the same authority as the chain's own
    ``C``, so a rotated or circular receptor may never disagree.
    """
    cases = (
        ("linear", ROTATED_FEED_ROTATION_DEG, ("x", "y")),
        ("circular", 0.0, ("r", "l")),
        ("circular", ROTATED_FEED_ROTATION_DEG, ("r", "l")),
    )
    for index, (basis, rotation_deg, feeds) in enumerate(cases):
        root = tmp_path / f"case-{index}"
        written = write_efield_beamfits(
            root,
            science=EfieldScienceVariant.QUADRUPOLAR,
            feed_array=feeds,
            feed_rotation_rad=math.radians(rotation_deg),
        )
        system, receptor_set, _state = load_efield_system(
            root,
            path=written.path,
            time_convention="exp_plus_i_omega_t",
            receptors=receptors_block(basis=basis, feed_rotation_deg=rotation_deg),
        )

        response = evaluate(system)
        receptor = receptor_set.receptor_by_antenna[ANT0]
        assert receptor.basis == basis
        composed_receptor = receptor_matrix(basis, receptor.feed_rotation_rad)
        assert np.all(np.isfinite(response))
        frame = sky_to_beam_rotation(PROBE_ALTITUDE_RAD, PROBE_AZIMUTH_RAD)

        for probe in range(PROBE_ALTITUDE_RAD.size):
            zenith_angle = float(np.pi / 2.0 - PROBE_ALTITUDE_RAD[probe])
            azimuth_uv = float((np.pi / 2.0 - PROBE_AZIMUTH_RAD[probe]) % (2.0 * np.pi))
            # ``E = C^dagger J_native T`` makes ``C E`` the file's own native
            # matrix in the sky's basis, which is the physical model itself and
            # is therefore the same for every receptor built on the one file.
            native = chain_from_ludwig3(
                np.asarray(
                    quadrupolar_native_jones(
                        azimuth_uv_rad=azimuth_uv,
                        zenith_angle_rad=zenith_angle,
                    ),
                    dtype=np.complex128,
                ),
                float(radiosim_azimuth_rad(azimuth_uv)),
            )
            native = native @ frame[probe]
            expected = composed_receptor.conj().T @ native
            bound = combined_bound(expected, response[probe])
            assert float(np.max(np.abs(response[probe] - expected))) <= bound
            assert (
                float(np.max(np.abs(composed_receptor @ response[probe] - native)))
                <= bound
            )


def test_the_zenith_limit_is_the_phi_zero_north_east_member(tmp_path: Path) -> None:
    """RadioSim then uses the ``phi = 0`` member as the zenith
    value, whose tangent pair is exactly ``-(North, East)``.

    At the zenith the sky-to-beam rotation is ``R(A + pi)``, which turns that
    member's pair into the sky's own ``(North, East)``; the crossed dipoles then
    deliver ``X = e_E`` and ``Y = e_N``, the exchange matrix, so the composed
    ``E`` for an unrotated linear receptor -- whose ``C`` is that same exchange
    matrix -- is exactly the identity, from every azimuth the zenith can be
    labelled with.
    """
    written = write_efield_beamfits(tmp_path)
    system, _receptors, _state = load_efield_system(
        tmp_path,
        path=written.path,
        receptors=receptors_block(),
    )

    azimuths = np.array([0.0, 0.9, 2.4, 4.1], dtype=np.float64)
    zenith = evaluate(
        system,
        altitude_rad=np.full(azimuths.size, np.pi / 2.0),
        azimuth_rad=azimuths,
    )
    bound = combined_bound(zenith)
    for index in range(azimuths.size):
        assert float(np.max(np.abs(zenith[index] - np.eye(2)))) <= bound


def test_the_full_efield_subset_requires_the_resolved_receptor_set(
    tmp_path: Path,
) -> None:
    """``load_beam_system`` "requires its already-accepted
    ``receptors`` keyword whenever any resolved antenna is assigned a
    ``uvbeam_peak_common_v1`` definition, exactly as it already does for
    squint, and raises the same ``TypeError`` when it is absent"."""
    written = write_efield_beamfits(tmp_path)
    with pytest.raises(TypeError, match="receptor"):
        load_efield_system(
            tmp_path,
            path=written.path,
            receptors=receptors_block(),
            pass_receptors=False,
        )


def test_the_full_efield_subset_requires_the_site_latitude(tmp_path: Path) -> None:
    """The celestial pole that fixes ``R(psi(s))`` is the site's, so
    ``load_beam_system`` requires ``site_latitude_rad`` for a full-efield
    assignment and raises ``TypeError`` when it is absent."""
    written = write_efield_beamfits(tmp_path)
    with pytest.raises(TypeError, match="site_latitude_rad"):
        load_efield_system(
            tmp_path,
            path=written.path,
            receptors=receptors_block(),
            pass_latitude=False,
        )


def test_a_peak_document_neither_needs_nor_reads_the_site_latitude(
    tmp_path: Path,
) -> None:
    """The scalar subset loads with no latitude at all."""
    written = write_scalar_efield_beamfits(tmp_path)
    system, _receptors, _state = load_efield_system(
        tmp_path,
        path=written.path,
        time_convention="exp_plus_i_omega_t",
        normalization="peak",
        receptors=receptors_block(),
        pass_latitude=False,
    )
    response = evaluate(system)
    assert np.all(response[:, 0, 1] == 0.0)


def test_the_efield_response_key_differs_from_the_bare_handler_id(
    tmp_path: Path,
) -> None:
    """The efield response key differs from the bare ``handler_id`` for an
    antenna that carries a full-efield definition."""
    written = write_efield_beamfits(tmp_path)
    system, _receptors, _state = load_efield_system(
        tmp_path,
        path=written.path,
        receptors=receptors_block(),
    )

    handler_id = system.state.handlers[0].handler_id
    assert system.response_key(ANT0) != handler_id
    assert system.response_key(ANT1) != handler_id


def test_two_antennas_sharing_one_accepted_efield_file_share_one_response_key(
    tmp_path: Path,
) -> None:
    """Two antennas assigned one accepted file have identical ``C`` and
    identical composed ``E``, asserted rather than assumed.

    Loading requires the file's two ``feed_angle`` values to equal every
    assigned antenna's ``feed_angle_rad`` within ``1e-12`` modulo ``2*pi``. A
    single accepted file therefore pins the static rotation ``chi``, and it
    pins the basis too, because the two patterns can never coincide --
    equality would require ``pi/2 == 0``.

    This is the exact-vanishing companion of the difference witness below, in
    the same spirit as the circular-commutation identity: a scenario with two
    different composed responses from one file is unconstructible, and the
    honest statement is that both antennas coincide.
    """
    written = write_efield_beamfits(tmp_path)
    system, receptor_set, _state = load_efield_system(
        tmp_path,
        path=written.path,
        receptors=receptors_block(),
    )

    assert len(system.state.handlers) == 1
    first_receptor = receptor_set.receptor_by_antenna[ANT0]
    second_receptor = receptor_set.receptor_by_antenna[ANT1]
    assert first_receptor.basis == second_receptor.basis
    assert first_receptor.feed_rotation_rad == second_receptor.feed_rotation_rad
    assert system.response_key(ANT0) == system.response_key(ANT1)
    np.testing.assert_array_equal(evaluate(system, ANT0), evaluate(system, ANT1))


def test_two_per_antenna_efield_definitions_receive_different_response_keys(
    tmp_path: Path,
) -> None:
    """Two antennas whose composed ``E`` legitimately differs -- which
    requires two **different** files, or two per-antenna definitions, each of
    whose metadata matches its own antenna's receptor -- receive different
    keys.

    Each file below carries the ``feed_angle`` pair its own antenna's receptor
    resolves to, so the feed check is satisfied for both assignments and the two
    composed responses differ only through the static rotation ``chi``.
    """
    unrotated = write_efield_beamfits(
        tmp_path / "unrotated",
        science=EfieldScienceVariant.QUADRUPOLAR,
        feed_rotation_rad=0.0,
    )
    rotated = write_efield_beamfits(
        tmp_path / "rotated",
        science=EfieldScienceVariant.QUADRUPOLAR,
        feed_rotation_rad=math.radians(ROTATED_FEED_ROTATION_DEG),
    )
    system, receptor_set, _state = load_efield_system(
        tmp_path,
        beams=per_antenna_fits_beams(
            {0: unrotated.path, 1: rotated.path}, time_convention="exp_plus_i_omega_t"
        ),
        receptors=receptors_block(
            overrides=[
                {
                    "antenna": {"kind": "number", "number": 1},
                    "feed_rotation_deg": ROTATED_FEED_ROTATION_DEG,
                }
            ]
        ),
    )

    assert len(system.state.handlers) == 2
    assert receptor_set.receptor_by_antenna[ANT0].feed_rotation_rad == 0.0
    assert receptor_set.receptor_by_antenna[ANT1].feed_rotation_rad != 0.0
    assert system.response_key(ANT0) != system.response_key(ANT1)
    assert not np.array_equal(evaluate(system, ANT0), evaluate(system, ANT1))


def test_ixr_from_the_production_accepted_matrix_is_nonsingular_and_consistent(
    tmp_path: Path,
) -> None:
    """IXR is a pure function of the accepted ``J_native``, computed here from
    the accepted matrix.

    The quadrupolar fixture is deliberately non-degenerate off the principal
    planes, so the state there is ``nonsingular`` and every derived
    field is finite and mutually consistent.
    """
    written = write_efield_beamfits(tmp_path, science=EfieldScienceVariant.QUADRUPOLAR)
    system, receptor_set, _state = load_efield_system(
        tmp_path,
        path=written.path,
        time_convention="exp_plus_i_omega_t",
        receptors=receptors_block(),
    )

    receptor = receptor_set.receptor_by_antenna[ANT0]
    composed_receptor = receptor_matrix(receptor.basis, receptor.feed_rotation_rad)
    response = evaluate(
        system,
        altitude_rad=np.array([np.pi / 2.0 - 0.8], dtype=np.float64),
        azimuth_rad=np.array([np.pi / 4.0], dtype=np.float64),
    )
    native = composed_receptor @ response[0]
    row = ixr_row(native)

    assert row["state"] == "nonsingular"
    condition_number = float(row["condition_number"])
    assert condition_number > 1.0 + IXR_CLASSIFICATION_TOLERANCE
    assert math.isfinite(float(row["ixr_db"]))
    assert (
        abs(float(row["leakage_magnitude"]) - 1.0 / math.sqrt(float(row["ixr_linear"])))
        <= 1e-12
    )


# ==============================================================================
# The ordered load contract, one typed rejection per item
# ==============================================================================


def _beam_error(name: str) -> type[BaseException]:
    """Return one error class from the public beam error hierarchy.

    Imported per call rather than at module scope, so that the lookup stays
    local and keeps this module's green controls collectable.
    """
    from radiosim.core.beam import errors as beam_errors

    return getattr(beam_errors, name)


@pytest.mark.parametrize(
    "probe_kind",
    [variant.value for variant in UnsupportedEfieldVariant],
)
def test_the_ordered_load_contract_rejects_each_probe_with_its_frozen_type(
    tmp_path: Path,
    probe_kind: str,
) -> None:
    """The thirteen ordered items, and the
    ``exception_type`` per rejected ``probe_kind``.

    The concrete type and the stable identity are asserted, not a message
    substring; every load-stage message is named-fields rather than
    byte-frozen, so the resolved file path is asserted and
    the rendered bytes are not.
    """
    variant = UnsupportedEfieldVariant(probe_kind)
    expected = _beam_error(REJECTION_EXCEPTION_BY_PROBE_KIND[probe_kind])
    fixture = build_efield_variant(variant)

    with pytest.raises(expected) as error:
        load_efield_system(
            tmp_path,
            beam=fixture.beam,
            receptors=receptors_block(),
        )

    assert "efield.beamfits" in str(error.value)


def test_a_file_whose_feed_pair_matches_one_antenna_and_not_another_is_rejected(
    tmp_path: Path,
) -> None:
    """A shared file whose pair matches one assigned antenna and not another
    is ``UnsupportedBeamFeedError``."""
    written = write_efield_beamfits(tmp_path, feed_array=("x", "y"))
    expected = _beam_error("UnsupportedBeamFeedError")

    with pytest.raises(expected) as error:
        load_efield_system(
            tmp_path,
            path=written.path,
            receptors=receptors_block(
                # A mixed linear/circular array cannot resolve ``auto``: it
                # dies in ``resolve_receptors`` with ``AmbiguousOutputBasisError``
                # before any beam code runs, so the array-wide reporting basis
                # is authored explicitly here.
                output_basis="linear",
                overrides=[
                    {
                        "antenna": {"kind": "number", "number": 1},
                        "basis": "circular",
                    }
                ],
            ),
        )

    message = str(error.value)
    assert "ANT1" in message or "number=1" in message


def test_a_file_whose_feed_angles_match_one_antenna_and_not_another_is_rejected(
    tmp_path: Path,
) -> None:
    """The feed-angle check is per assigned antenna, and the message must name
    the canonical antenna number and name and both compared values, because
    those interpolate per-antenna state that no fixture can pin across
    arrays."""
    written = write_efield_beamfits(tmp_path, feed_rotation_rad=0.0)
    expected = _beam_error("UnsupportedBeamFeedError")

    with pytest.raises(expected) as error:
        load_efield_system(
            tmp_path,
            path=written.path,
            receptors=receptors_block(
                overrides=[
                    {
                        "antenna": {"kind": "number", "number": 1},
                        "feed_rotation_deg": ROTATED_FEED_ROTATION_DEG,
                    }
                ]
            ),
        )

    message = str(error.value)
    assert "ANT1" in message or "number=1" in message


def test_the_scalar_subset_file_is_rejected_under_the_full_efield_literal(
    tmp_path: Path,
) -> None:
    """A ``zenith_single_valued`` row's file is the
    identity-basis scalar file that is the honest boundary
    between the two accepted subsets, rejected as
    ``UnsupportedBeamCoordinateError`` -- the coordinate class rather than the
    basis class, because the failure is a degenerate row of the native
    ``az_za`` grid and not a defect of the Jones structure."""
    written = write_scalar_efield_beamfits(tmp_path)
    expected = _beam_error("UnsupportedBeamCoordinateError")

    with pytest.raises(expected):
        load_efield_system(
            tmp_path,
            path=written.path,
            receptors=receptors_block(),
        )


def test_extended_precision_keeps_its_existing_byte_frozen_rejection(
    tmp_path: Path,
) -> None:
    """``float128`` keeps its typed ``UnsupportedBeamPrecisionError`` and its
    exact message, the one byte-frozen load-stage message."""
    written = write_efield_beamfits(tmp_path)
    expected = _beam_error("UnsupportedBeamPrecisionError")

    with pytest.raises(expected) as error:
        load_efield_system(
            tmp_path,
            path=written.path,
            receptors=receptors_block(),
            beam_precision="float128",
        )

    assert str(error.value) == FLOAT128_MESSAGE_TEMPLATE.format(
        path=written.path.resolve(strict=False)
    )


# ==============================================================================
# The stored-basis contract and the T(phi) observability control
# ==============================================================================
#
# The stored basis must be exactly the native identity
# (``basis_vector_not_identity``), the seven new ``BeamFileProvenance`` fields
# are pinned by name, order, and annotation, and the transpose/conjugation
# control lives on ``T(phi)`` itself.

#: The exact seven-field extension, in its fixed order
#: after the twenty-three fields ``BeamFileProvenance`` already declares.
FROZEN_PROVENANCE_FIELD_ORDER: tuple[str, ...] = (
    "resolved_path",
    "size_bytes",
    "sha256",
    "pyuvdata_version",
    "beam_type",
    "antenna_type",
    "pixel_coordinate_system",
    "mount_type",
    "data_normalization",
    "feed_array",
    "x_orientation",
    "data_shape",
    "native_dtype",
    "frequency_min_hz",
    "frequency_max_hz",
    "frequency_count",
    "azimuth_step_rad",
    "zenith_angle_step_rad",
    "zenith_angle_max_rad",
    "basis_tolerance",
    "scalar_absolute_tolerance",
    "scalar_relative_tolerance",
    "normalization_absolute_tolerance",
    "accepted_subset_version",
    "radiosim_normalization",
    "resolved_feed_array",
    "derived_x_orientation_verdict",
    "basis_vector_convention",
    "factorization_convention",
    "stored_grid_peak_by_frequency",
    "file_normalization",
    "zenith_row_tolerance",
    "time_convention",
)

#: The ten appended names alone: the seven full-efield facts, the two authored
#: file-preparation settings and the time convention of complex samples.
STAGE3_PROVENANCE_FIELDS: tuple[str, ...] = FROZEN_PROVENANCE_FIELD_ORDER[23:]

#: A **stored-grid** direction at which ``T(phi)`` is both non-identity and
#: non-symmetric. ``T`` is symmetric only where ``cos(phi) == 0`` and is the
#: identity only at ``phi = pi/2``, so any node with a non-zero cosine serves;
#: the canonical azimuth node ``az_uv = pi/4`` gives ``phi = pi/4``, and
#: ``pi/4`` is likewise a node of the canonical zenith-angle axis
#: ``linspace(0, pi/2, 5)``. The comparison must be on-grid,
#: where the accepted bilinear interpolation is exact.
OBSERVABLE_AZIMUTH_UV_RAD = np.pi / 4.0
OBSERVABLE_ZENITH_ANGLE_RAD = np.pi / 4.0


def quadrupolar_components_at(
    azimuth_uv_rad: float,
    zenith_angle_rad: float,
) -> np.ndarray:
    """Return the quadrupolar stored components at one direction."""
    from tests.fixtures.beamfits import quadrupolar_components

    return np.asarray(
        quadrupolar_components(
            azimuth_uv_rad=azimuth_uv_rad,
            zenith_angle_rad=zenith_angle_rad,
        ),
        dtype=np.complex128,
    )


def corrupted_conversions() -> dict[str, np.ndarray]:
    """Return the three corrupted matrices.

    Three distinct corruptions each change the result measurably: replacing
    ``M`` by ``-M`` -- which is simultaneously the transposed and the negated
    matrix, since ``M^T = -M`` exactly, so those two are one corruption and not
    two; replacing ``M`` by ``|M|``, a symmetric swap; and transposing the feed
    and component indices to compute ``J[c,f]``.
    """
    matrix = chain_conversion()
    return {
        "negated_which_is_also_transposed": -matrix,
        "superseded_symmetric_swap": np.abs(matrix),
    }


def test_the_negated_and_transposed_conversions_are_one_corruption() -> None:
    """``M^T = -M`` exactly, so negation and transposition are one corruption
    and not two, and ``|M|`` is the symmetric swap."""
    matrix = chain_conversion()

    np.testing.assert_array_equal(matrix.T, -matrix)
    np.testing.assert_array_equal(np.abs(matrix), np.array([[0.0, 1.0], [1.0, 0.0]]))
    assert float(np.linalg.det(np.abs(matrix))) == -1.0


def test_the_conversion_is_observable_under_all_four_frozen_corruptions() -> None:
    """The conversion is observable under all four corruptions.

    The fixture has distinct feed rows, distinct native components, and complex
    efield samples, and each of the four corruptions is separately asserted to
    change ``J_native``, evaluated at directions where neither the co-polar nor
    the cross-polar content vanishes.

    The carrier is the **quadrupolar** fixture rather than the crossed-ideal
    dipole: the dipole oracle reproduces pyuvdata's own ``ShortDipoleBeam``
    bit-for-bit and is therefore purely real, so a stray conjugation is a
    no-op on it and the fourth check cannot fire there. The quadrupolar
    fixture carries a deterministic zenith-angle-only row phase and satisfies
    every clause of that requirement.
    """
    data = quadrupolar_components_at(
        OBSERVABLE_AZIMUTH_UV_RAD, OBSERVABLE_ZENITH_ANGLE_RAD
    )
    assert float(np.max(np.abs(data.imag))) >= SEPARATION_BOUND

    frozen = convert_native_jones(data)
    # Neither the co-polar nor the cross-polar content vanishes here.
    ludwig3 = frozen @ ludwig3_map(
        float(radiosim_azimuth_rad(OBSERVABLE_AZIMUTH_UV_RAD))
    )
    assert float(np.min(np.abs(np.diagonal(ludwig3)))) >= SEPARATION_BOUND
    assert float(np.min(np.abs([ludwig3[0, 1], ludwig3[1, 0]]))) >= SEPARATION_BOUND

    for label, corrupted in corrupted_conversions().items():
        observed = convert_native_jones(data, corrupted)
        assert float(np.max(np.abs(frozen - observed))) >= SEPARATION_BOUND, label
    index_transposed = np.einsum("fa,ac->fc", data, chain_conversion())
    assert float(np.max(np.abs(frozen - index_transposed))) >= SEPARATION_BOUND
    conjugated = convert_native_jones(np.conj(data))
    assert float(np.max(np.abs(frozen - conjugated))) >= SEPARATION_BOUND


def test_the_crossed_dipole_oracle_cannot_carry_the_conjugation_check() -> None:
    """The honest reason the carrier above is the quadrupolar fixture.

    The crossed-ideal-dipole oracle is the natural carrier of all four checks.
    Three of the four do fire on it, but
    the conjugation check cannot: the oracle reproduces
    ``pyuvdata.analytic_beam.ShortDipoleBeam._efield_eval`` bit-for-bit and
    that model is purely real, so conjugating its samples is exactly the
    identity. This control records that measurement rather than leaving the
    gap to be rediscovered.
    """
    data = np.asarray(
        crossed_ideal_dipole_components(
            azimuth_uv_rad=OBSERVABLE_AZIMUTH_UV_RAD,
            zenith_angle_rad=OBSERVABLE_ZENITH_ANGLE_RAD,
        ),
        dtype=np.complex128,
    )
    np.testing.assert_array_equal(data.imag, np.zeros_like(data.imag))

    frozen = convert_native_jones(data)
    np.testing.assert_array_equal(frozen, convert_native_jones(np.conj(data)))
    for corrupted in corrupted_conversions().values():
        assert (
            float(np.max(np.abs(frozen - convert_native_jones(data, corrupted))))
            >= SEPARATION_BOUND
        )
    index_transposed = np.einsum("fa,ac->fc", data, chain_conversion())
    assert float(np.max(np.abs(frozen - index_transposed))) >= SEPARATION_BOUND


def test_the_production_conversion_is_the_frozen_chain_matrix(
    tmp_path: Path,
) -> None:
    """The production side of the same control.

    ``C @ E`` recovers ``J_native``, which must equal the frozen ``M`` mapping
    of the file's own stored components and must differ from every corrupted
    variant, from the shipped ``T(phi) = M S(phi)``, and from the conjugated
    samples by more than the separation bound.
    """
    written = write_efield_beamfits(tmp_path, science=EfieldScienceVariant.QUADRUPOLAR)
    system, receptor_set, _state = load_efield_system(
        tmp_path,
        path=written.path,
        time_convention="exp_plus_i_omega_t",
        receptors=receptors_block(),
    )

    zenith_angle = OBSERVABLE_ZENITH_ANGLE_RAD
    azimuth_uv = OBSERVABLE_AZIMUTH_UV_RAD
    phi = float(radiosim_azimuth_rad(azimuth_uv))
    response = evaluate(
        system,
        altitude_rad=np.array([np.pi / 2.0 - zenith_angle], dtype=np.float64),
        azimuth_rad=np.array([phi], dtype=np.float64),
    )
    receptor = receptor_set.receptor_by_antenna[ANT0]
    frame = sky_to_beam_rotation(np.pi / 2.0 - zenith_angle, phi)
    native = (
        receptor_matrix(receptor.basis, receptor.feed_rotation_rad)
        @ response[0]
        @ frame.T
    )

    data = quadrupolar_components_at(azimuth_uv, zenith_angle)
    expected = convert_native_jones(data)

    assert float(np.max(np.abs(native - expected))) <= combined_bound(expected, native)
    for label, corrupted in corrupted_conversions().items():
        observed = convert_native_jones(data, corrupted)
        assert float(np.max(np.abs(native - observed))) >= SEPARATION_BOUND, label
    # The shipped conversion computed the Ludwig-3 matrix instead.
    shipped = expected @ ludwig3_map(phi)
    assert float(np.max(np.abs(native - shipped))) >= SEPARATION_BOUND
    conjugated = convert_native_jones(np.conj(data))
    assert float(np.max(np.abs(native - conjugated))) >= SEPARATION_BOUND


@pytest.mark.parametrize("label", sorted(NON_IDENTITY_STORED_BASES))
def test_a_stored_basis_that_is_not_exactly_the_native_identity_is_rejected(
    tmp_path: Path,
    label: str,
) -> None:
    """Any stored basis other than the exact identity -- including one
    pyuvdata itself would tolerate, such as ``0.5*I`` or a negative
    off-diagonal -- is ``UnsupportedBeamBasisError`` with the probe kind
    ``basis_vector_not_identity``.

    All four stored bases below pass ``UVBeam.check``; only RadioSim rejects
    them, which is exactly the point -- pyuvdata would otherwise either crash
    evaluation with an untyped ``NotImplementedError`` or silently substitute
    a different basis than the file declares.
    """
    expected = _beam_error("UnsupportedBeamBasisError")
    beam = build_efield_uvbeam(
        basis_vector_array=constant_basis_vector_array(NON_IDENTITY_STORED_BASES[label])
    )
    assert beam.check(check_extra=True, run_check_acceptability=True) is True

    with pytest.raises(expected):
        load_efield_system(tmp_path, beam=beam, receptors=receptors_block())


@pytest.mark.parametrize("stored_dtype", [np.float32, np.float64])
def test_both_stored_identity_widths_are_accepted(
    tmp_path: Path,
    stored_dtype: Any,
) -> None:
    """The stored dtype is judged by **kind and width**, never by a
    byte-order-qualified comparison, and both real floating widths are accepted
    because the identity values ``1.0`` and ``0.0`` are exactly representable
    and round-trip bit-exactly in each.

    A ``float32`` exact-identity file is therefore accepted.
    """
    root = tmp_path / np.dtype(stored_dtype).name
    written = write_efield_beamfits(
        root,
        basis_vector_array=native_identity_basis_vector_array(dtype=stored_dtype),
    )
    system, _receptors, _state = load_efield_system(
        root,
        path=written.path,
        receptors=receptors_block(),
    )

    handler = system.state.handlers[0]
    assert handler.file is not None
    assert handler.file.sha256 == written.sha256
    response = evaluate(system)
    assert response.shape == (PROBE_ALTITUDE_RAD.size, 2, 2)
    assert np.all(np.isfinite(response))


def test_the_stored_basis_precedence_is_non_finite_then_dtype_then_identity(
    tmp_path: Path,
) -> None:
    """The stored-basis rejection precedence.

    Each fixture below violates the identity predicate *as well as* its own
    one, so the reported type is decided by the precedence and by nothing
    else: a ``NaN`` basis reports non-finiteness rather than a dtype or
    identity failure, and a complex basis reports its dtype rather than
    non-identity.
    """
    matrix = NON_IDENTITY_STORED_BASES["half_identity"]

    non_finite = build_efield_uvbeam()
    basis = constant_basis_vector_array(matrix)
    basis[0, 0, 0, 0] = np.nan
    non_finite.basis_vector_array = basis
    with pytest.raises(_beam_error("NonFiniteBeamResponseError")):
        load_efield_system(
            tmp_path / "non-finite", beam=non_finite, receptors=receptors_block()
        )

    complex_basis = build_efield_uvbeam()
    complex_basis.basis_vector_array = np.array(
        constant_basis_vector_array(matrix), dtype=np.complex128
    )
    with pytest.raises(_beam_error("UnsupportedBeamBasisError")):
        load_efield_system(
            tmp_path / "complex", beam=complex_basis, receptors=receptors_block()
        )

    real_non_identity = build_efield_uvbeam(
        basis_vector_array=constant_basis_vector_array(matrix)
    )
    with pytest.raises(_beam_error("UnsupportedBeamBasisError")):
        load_efield_system(
            tmp_path / "identity", beam=real_non_identity, receptors=receptors_block()
        )


def test_a_returned_interpolation_basis_that_is_not_the_identity_is_an_internal_failure(
    tmp_path: Path,
) -> None:
    """The returned basis is requested in order to be **verified**, not
    composed, and an array that is not the identity means the pinned dependency
    contract has changed beneath RadioSim. It is therefore an **internal
    failure**, not a file rejection, and raises ``UnsupportedBeamBasisError``
    naming the pinned ``pyuvdata 3.2.1`` contract.

    No committed file can express that state, because pyuvdata builds the
    returned array from ``numpy.ones`` and ``numpy.zeros`` itself, so the probe
    is a dependency object that violates the pinned return contract on purpose
    while remaining an ordinary accepted file at load.
    """
    beam = forge_interpolation_basis(
        build_efield_uvbeam(science=EfieldScienceVariant.QUADRUPOLAR)
    )
    system, _receptors, _state = load_efield_system(
        tmp_path,
        beam=beam,
        time_convention="exp_plus_i_omega_t",
        receptors=receptors_block(),
    )

    with pytest.raises(_beam_error("UnsupportedBeamBasisError")) as error:
        evaluate(system)

    assert "3.2.1" in str(error.value)


def test_the_widened_provenance_field_order_is_exact(tmp_path: Path) -> None:
    """The appended ``BeamFileProvenance`` fields are pinned by name, order, and
    annotation.

    ``tests/unit/test_core/test_beam_fits.py`` pins the accepted field order;
    this is the statement of the same tuple including the appended fields.
    """
    import dataclasses

    from radiosim.core.beam import BeamFileProvenance

    observed = tuple(field.name for field in dataclasses.fields(BeamFileProvenance))
    assert observed == FROZEN_PROVENANCE_FIELD_ORDER
    annotations = {
        field.name: field for field in dataclasses.fields(BeamFileProvenance)
    }
    for name in STAGE3_PROVENANCE_FIELDS:
        assert annotations[name].default is None


def test_a_peak_document_leaves_every_new_provenance_field_none(
    tmp_path: Path,
) -> None:
    """Every appended field is annotated ``<type> | None = None`` and is left
    ``None`` on the accepted ``peak`` path, which is what keeps the
    ``None``-omission fingerprint mechanism above intact.

    The companion green control
    :func:`test_a_peak_document_keeps_todays_beam_provenance_snapshot_keys`
    asserts the observable consequence -- that the scalar snapshot's key set
    does not move -- and stays green.  ``time_convention`` is the exception: it
    belongs to both subsets, and this file's samples are complex.
    """
    written = write_scalar_efield_beamfits(tmp_path)
    system, _receptors, _state = load_efield_system(
        tmp_path,
        path=written.path,
        time_convention="exp_plus_i_omega_t",
        normalization="peak",
        receptors=receptors_block(),
    )

    provenance = system.state.handlers[0].file
    assert provenance is not None
    assert provenance.time_convention == "exp_plus_i_omega_t"
    for name in STAGE3_PROVENANCE_FIELDS:
        if name != "time_convention":
            assert getattr(provenance, name) is None


def test_the_full_efield_provenance_records_the_frozen_stage_three_facts(
    tmp_path: Path,
) -> None:
    """Each field's full-efield value is fixed exactly.

    ``derived_x_orientation_verdict`` renders an agreed ``None`` as the
    lower-case string ``none`` so the field stays a ``str | None`` whose
    ``None`` means 'scalar path' rather than 'circular receptor'; the
    unrotated linear fixture here agrees at ``east``.
    """
    written = write_efield_beamfits(tmp_path)
    system, _receptors, _state = load_efield_system(
        tmp_path,
        path=written.path,
        receptors=receptors_block(),
    )

    provenance = system.state.handlers[0].file
    assert provenance is not None
    assert provenance.accepted_subset_version == FULL_EFIELD_SUBSET_VERSION
    assert provenance.radiosim_normalization == FULL_EFIELD_NORMALIZATION
    assert provenance.resolved_feed_array == ("x", "y")
    assert provenance.derived_x_orientation_verdict == "east"
    assert provenance.basis_vector_convention == BASIS_CONVERSION_CONVENTION
    assert provenance.factorization_convention == FACTORIZATION_CONVENTION

    peaks = provenance.stored_grid_peak_by_frequency
    assert type(peaks) is tuple
    frequencies = [pair[0] for pair in peaks]
    assert frequencies == sorted(frequencies)
    assert len(set(frequencies)) == len(frequencies)
    for _frequency_hz, observed_peak in peaks:
        assert abs(float(observed_peak) - 1.0) <= NORMALIZATION_ATOL


def test_a_rotated_linear_receptor_records_the_none_orientation_verdict(
    tmp_path: Path,
) -> None:
    """``None`` is a legal, common result -- it is what that function returns
    for a rotated linear receptor -- and is rendered as the lower-case string
    ``none``."""
    written = write_efield_beamfits(
        tmp_path,
        feed_rotation_rad=math.radians(ROTATED_FEED_ROTATION_DEG),
    )
    system, _receptors, _state = load_efield_system(
        tmp_path,
        path=written.path,
        receptors=receptors_block(feed_rotation_deg=ROTATED_FEED_ROTATION_DEG),
    )

    provenance = system.state.handlers[0].file
    assert provenance is not None
    assert provenance.derived_x_orientation_verdict == "none"


# ==============================================================================
# The zenith de-spin and the wrap second difference
# ==============================================================================

#: The densities at which the second-difference ratio is exactly ``1.000000``,
#: which is the density independence the derivation predicts.
SECOND_DIFFERENCE_DENSITIES: tuple[int, ...] = (8, 32, 180, 360)


def second_difference_ratio(matrices: np.ndarray) -> tuple[float, float]:
    """Return ``(seam, interior_max)`` of the predicate.

    ``Delta^2_k = J_{k+1} - 2 J_k + J_{k-1}`` entrywise on a cyclically indexed
    azimuth row; ``Delta^2_0`` is centred on the seam sample and "the interior
    maximum excludes the two samples adjacent to the seam".
    """
    stacked = np.asarray(matrices)
    count = stacked.shape[0]
    second = np.stack(
        [
            stacked[(k + 1) % count] - 2.0 * stacked[k] + stacked[k - 1]
            for k in range(count)
        ]
    )
    seam = float(np.max(np.abs(second[0])))
    interior = float(np.max(np.abs(second[2 : count - 1])))
    return seam, interior


def converted_azimuth_row(
    science: EfieldScienceVariant,
    zenith_angle_rad: float,
    azimuth_count: int,
) -> np.ndarray:
    """Return one converted azimuth row of a science at that sampling."""
    from tests.fixtures.beamfits import efield_grid_axes, quadrupolar_components

    azimuth, _zenith = efield_grid_axes(azimuth_count, 5)
    component = (
        crossed_ideal_dipole_components
        if science is EfieldScienceVariant.CROSSED_IDEAL_DIPOLE
        else quadrupolar_components
    )
    return np.stack(
        [
            convert_native_jones(
                component(azimuth_uv_rad=value, zenith_angle_rad=zenith_angle_rad)
            )
            for value in azimuth
        ]
    )


@pytest.mark.parametrize("science", list(EfieldScienceVariant))
@pytest.mark.parametrize("azimuth_count", SECOND_DIFFERENCE_DENSITIES)
def test_the_second_difference_wrap_ratio_is_density_independent(
    science: EfieldScienceVariant,
    azimuth_count: int,
) -> None:
    """On the crossed-dipole and quadrupolar fixtures the ratio is exactly
    ``1.000000`` at 8, 32, 180, and 360 azimuth samples, which is the density
    independence the derivation predicts.

    For a twice-differentiable periodic row sampled at step ``h``, every
    ``Delta^2_k`` equals ``h^2 J''(xi_k)`` ... so seam and interior second
    differences are the same order for *every* sampling density and their
    ratio is bounded independently of ``h``.
    """
    for zenith_angle in (0.2, 0.8, 1.3):
        row = converted_azimuth_row(science, zenith_angle, azimuth_count)
        seam, interior = second_difference_ratio(row)
        assert interior > 0.0
        ratio = seam / interior
        assert abs(ratio - 1.0) <= 1e-6
        assert ratio <= WRAP_SECOND_DIFFERENCE_FACTOR


def test_the_first_difference_witness_is_not_density_independent() -> None:
    """The defect of a first-difference witness, measured rather than asserted.

    A first-difference witness is valid only when sampling symmetry makes the
    two differences equal -- true on the eight-azimuth fixture and false in
    general. The pair ``0.19134`` against ``0.16221`` at 32 by 17 shows it; the
    same smooth beam is reproduced here.
    """
    coarse = converted_azimuth_row(EfieldScienceVariant.CROSSED_IDEAL_DIPOLE, 0.8, 8)
    fine = converted_azimuth_row(EfieldScienceVariant.CROSSED_IDEAL_DIPOLE, 0.8, 32)

    def first_difference(row: np.ndarray) -> tuple[float, float]:
        return (
            float(np.max(np.abs(row[-1] - row[0]))),
            float(np.max(np.abs(row[-2] - row[-1]))),
        )

    coarse_seam, coarse_adjacent = first_difference(coarse)
    fine_seam, fine_adjacent = first_difference(fine)

    # Symmetric at eight samples -- which is why the fixture never exposed it.
    assert abs(coarse_seam - coarse_adjacent) <= combined_bound(coarse)
    # And genuinely asymmetric once the same beam is sampled more finely.
    assert fine_seam - fine_adjacent >= max(1e-3, 1024.0 * ATOL)


@pytest.mark.parametrize(
    ("azimuth_count", "zenith_count"),
    [(32, 17), (180, 91)],
)
def test_a_finer_sampling_of_the_same_smooth_beam_is_accepted(
    tmp_path: Path,
    azimuth_count: int,
    zenith_count: int,
) -> None:
    """Finer samplings of the *same smooth beam* are accepted, where a
    first-difference predicate rejected them: ``0.19134`` against ``0.16221``
    at 32 by 17, and ``0.034878`` against ``0.034708`` at 180 by 91.

    Nothing about these files is different in kind from the committed
    eight-azimuth fixture; only the sampling density changes. A predicate that
    rejects them is rejecting arithmetic, not physics.
    """
    from tests.fixtures.beamfits import efield_grid_axes

    azimuth, zenith_angle = efield_grid_axes(azimuth_count, zenith_count)
    root = tmp_path / f"{azimuth_count}x{zenith_count}"
    written = write_efield_beamfits(
        root,
        zenith_angle_rad=zenith_angle,
        azimuth_uv_rad=azimuth,
    )
    system, _receptors, _state = load_efield_system(
        root,
        path=written.path,
        receptors=receptors_block(),
    )

    response = evaluate(system)
    assert response.shape == (PROBE_ALTITUDE_RAD.size, 2, 2)
    assert np.all(np.isfinite(response))


def test_a_genuine_seam_discontinuity_is_still_rejected(tmp_path: Path) -> None:
    """The other half of the continuity contract, unchanged in outcome.

    The fixture carries a sawtooth azimuth ramp on every zenith-angle row but
    the first, so its zenith row still satisfies the de-spin predicate and the
    rejection is the wrap predicate's alone. Both halves are measured here from
    the frozen definitions before the load is attempted, so the control cannot
    silently become a zenith rejection wearing a wrap label.
    """
    from tests.fixtures.beamfits import build_seam_discontinuous_efield_uvbeam

    beam = build_seam_discontinuous_efield_uvbeam()
    stored = np.asarray(beam.data_array)
    azimuth = np.asarray(beam.axis1_array, dtype=np.float64)

    zenith_row = np.stack(
        [
            convert_native_jones(stored[:, :, 0, 0, index])
            for index in range(azimuth.size)
        ]
    )
    de_spun = np.stack(
        [
            zenith_row[index] @ despin_rotation(float(azimuth[index])).T
            for index in range(azimuth.size)
        ]
    )
    assert float(np.max(np.abs(de_spun - de_spun[0]))) <= combined_bound(de_spun)

    broken_row = np.stack(
        [
            convert_native_jones(stored[:, :, 0, 3, index])
            for index in range(azimuth.size)
        ]
    )
    seam, interior = second_difference_ratio(broken_row)
    assert seam > WRAP_SECOND_DIFFERENCE_FACTOR * interior + combined_bound(broken_row)

    with pytest.raises(_beam_error("UnsupportedBeamCoordinateError")):
        load_efield_system(tmp_path, beam=beam, receptors=receptors_block())


def test_the_production_zenith_row_satisfies_the_de_spin_predicate(
    tmp_path: Path,
) -> None:
    """The zenith predicate, through production.

    The solver is evaluated at the zenith from several azimuths, which is the
    same physical direction sampled at arbitrary ``az_uv``. Under the
    conversion the recovered ``J_native`` spins with the coordinate and its
    de-spun form is constant; the equality form is the one that
    fails there, and both halves are asserted so the de-spun form is a
    measurement rather than a restatement.
    """
    written = write_efield_beamfits(tmp_path)
    system, receptor_set, _state = load_efield_system(
        tmp_path,
        path=written.path,
        receptors=receptors_block(),
    )

    radiosim_azimuth = np.array([0.0, 0.9, 2.4, 4.1], dtype=np.float64)
    azimuth_uv = (np.pi / 2.0 - radiosim_azimuth) % (2.0 * np.pi)
    response = evaluate(
        system,
        altitude_rad=np.full(radiosim_azimuth.size, np.pi / 2.0),
        azimuth_rad=radiosim_azimuth,
    )
    receptor = receptor_set.receptor_by_antenna[ANT0]
    composed_receptor = receptor_matrix(receptor.basis, receptor.feed_rotation_rad)
    frame = sky_to_beam_rotation(
        np.full(radiosim_azimuth.size, np.pi / 2.0), radiosim_azimuth
    )
    # ``C E = J_native T`` and ``T`` is orthogonal, so ``J_native = C E T^T``.
    native = composed_receptor @ response @ np.swapaxes(frame, -1, -2)
    # The composed response itself is single valued at the zenith.
    assert float(np.max(np.abs(response - response[0]))) <= combined_bound(response)

    de_spun = np.stack(
        [
            native[index] @ despin_rotation(float(azimuth_uv[index])).T
            for index in range(azimuth_uv.size)
        ]
    )
    assert float(np.max(np.abs(de_spun - de_spun[0]))) <= combined_bound(de_spun)
    assert float(np.max(np.abs(native - native[0]))) >= SEPARATION_BOUND
