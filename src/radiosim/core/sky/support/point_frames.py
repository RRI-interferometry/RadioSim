"""Bring point-source file coordinates and linear polarization into ICRS.

A RadioSim point source stores ICRS right ascension and declination, and its
Stokes ``Q``/``U`` are IAU North-through-East components in the ICRS tangent
basis of that direction. A pyradiosky point file, however, may store its
components in any astropy frame (FK5 at any equinox, FK4, Galactic, ...).
:func:`point_frame_to_icrs` converts such a file's coordinates once, and the
returned :class:`IcrsPointFrame` rotates the file's ``Q``/``U`` into the ICRS
basis, so every pyradiosky-based point loader takes the same path.

Positions
    An ICRS file is read exactly as stored. Any other frame is transformed
    with :meth:`astropy.coordinates.SkyCoord.transform_to`, honouring every
    frame attribute the file stores (``equinox``, ``obstime``, ...). A frame
    astropy cannot transform to ICRS, or a time-dependent frame whose
    observation epoch is not stored, raises :class:`UnsupportedPointFrameError`.

Linear polarization
    ``Q + iU`` gains ``exp(2i chi)``, where ``chi`` is the position angle of
    the file frame's local North, measured North through East in the ICRS
    basis at the transformed position. ``chi`` is the direction of the exact
    pushforward of file North through astropy's transform, so it is exact (to
    float64 rounding) where that pushforward can be evaluated in closed form:

    - frames whose path to ICRS is a chain of matrix transforms (FK5 at any
      equinox, FK4NoETerms, Galactic, Supergalactic, and the barycentric
      ecliptic frames BarycentricMeanEcliptic, BarycentricTrueEcliptic and
      CustomBarycentricEcliptic): the tangent vector is pushed through the
      same linear map;
    - FK4: astropy's E-terms-of-aberration map is differentiated analytically,
      then pushed through the FK4NoETerms matrix chain.

    Any other frame (for example CIRS, GCRS, or the geocentric ecliptic
    frames, whose transforms include aberration and light deflection) has no
    closed-form pushforward here; a file in such a frame loads if every
    ``Q``/``U`` is zero and otherwise raises :class:`UnsupportedPointFrameError`.

Stokes ``I`` and ``V`` do not depend on the tangent basis.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Protocol, TypeVar

import numpy as np
import numpy.typing as npt

__all__ = [
    "IcrsPointFrame",
    "UnsupportedPointFrameError",
    "frame_label",
    "frame_north_position_angle",
    "point_frame_to_icrs",
]


class UnsupportedPointFrameError(ValueError):
    """A point file's frame cannot be brought into ICRS exactly.

    Raised for a frame astropy cannot transform to ICRS, for a time-dependent
    frame stored without its observation epoch, and for a linearly polarized
    file in a frame whose tangent-basis rotation has no exact evaluation.
    """


def _north_east_basis(
    lon_rad: npt.NDArray[np.float64], lat_rad: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return local North and East unit vectors, each shaped ``(N, 3)``."""
    north = np.stack(
        (
            -np.sin(lat_rad) * np.cos(lon_rad),
            -np.sin(lat_rad) * np.sin(lon_rad),
            np.cos(lat_rad),
        ),
        axis=-1,
    )
    east = np.stack(
        (-np.sin(lon_rad), np.cos(lon_rad), np.zeros_like(lon_rad)), axis=-1
    )
    return north, east


class _TransformGraph(Protocol):
    """The part of astropy's ``TransformGraph`` that :func:`_is_matrix_chain` uses."""

    def get_transform(self, fromsys: type, tosys: type) -> object: ...


class _TransformSteps(Protocol):
    """The part of astropy's ``CompositeTransform`` that lists its steps."""

    @property
    def transforms(self) -> Sequence[object]: ...


def _graph_transform(graph: _TransformGraph, fromsys: type, tosys: type) -> object:
    """Return ``graph``'s transform from ``fromsys`` to ``tosys`` (or ``None``)."""
    return graph.get_transform(fromsys, tosys)


def _composite_steps(composite: _TransformSteps) -> Sequence[object]:
    """Return the steps of an astropy ``CompositeTransform``, in order."""
    return composite.transforms


_TransformResult_co = TypeVar("_TransformResult_co", covariant=True)


class _Transformable(Protocol[_TransformResult_co]):
    """An astropy coordinate whose ``transform_to`` returns ``_TransformResult_co``."""

    def transform_to(self, frame: object) -> _TransformResult_co: ...


def _transform_to(
    coordinate: _Transformable[_TransformResult_co], frame: object
) -> _TransformResult_co:
    """Return ``coordinate.transform_to(frame)``."""
    return coordinate.transform_to(frame)


class _EpochFrame(Protocol):
    """An astropy frame's ``equinox`` and ``obstime`` frame attributes."""

    @property
    def equinox(self) -> object: ...

    @property
    def obstime(self) -> object: ...


def _frame_equinox(frame: _EpochFrame) -> object:
    """Return ``frame.equinox``."""
    return frame.equinox


def _frame_obstime(frame: _EpochFrame) -> object:
    """Return ``frame.obstime``."""
    return frame.obstime


def _cartesian_components(coordinate: Any) -> npt.NDArray[np.float64]:
    """Return an astropy coordinate's Cartesian components, shaped ``(N, 3)``."""
    return np.asarray(coordinate.cartesian.xyz.value, dtype=np.float64).T


def _frame_class(frame: object) -> type:
    """Return the class of an astropy frame."""
    return type(frame)


def _fk4_e_terms(equinox: object) -> npt.NDArray[np.float64]:
    """Return astropy's E-terms-of-aberration vector at an FK4 equinox."""
    fk4: Any = import_module("astropy.coordinates.builtin_frames.fk4")
    return np.asarray(fk4.fk4_e_terms(equinox), dtype=np.float64)


def _is_matrix_chain(from_frame_cls: type, to_frame_cls: type) -> bool:
    """Whether astropy's path between two frame classes is purely linear."""
    from astropy.coordinates import (
        CompositeTransform,
        DynamicMatrixTransform,
        StaticMatrixTransform,
        frame_transform_graph,
    )

    transform = _graph_transform(frame_transform_graph, from_frame_cls, to_frame_cls)
    if transform is None:
        return False
    steps = (
        _composite_steps(transform)
        if isinstance(transform, CompositeTransform)
        else [transform]
    )
    return all(
        isinstance(step, StaticMatrixTransform | DynamicMatrixTransform)
        for step in steps
    )


def frame_label(frame: Any) -> str:
    """Return an astropy frame's ``name (attr=value, ...)`` for error messages."""
    attributes = ", ".join(
        f"{name}={getattr(frame, name)}" for name in frame.frame_attributes
    )
    return f"{frame.name} ({attributes})" if attributes else str(frame.name)


def _pushed_position_angle(
    vectors: npt.NDArray[np.float64],
    vector_frame: Any,
    ra_rad: npt.NDArray[np.float64],
    dec_rad: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Push tangent ``vectors`` through a linear chain; return their ICRS PA.

    ``vectors`` (shape ``(N, 3)``) are Cartesian vectors in ``vector_frame``,
    whose path to ICRS must be a matrix chain, so astropy applies exactly the
    linear map ``M`` it applies to positions. The ICRS position is
    ``normalize(M r)``, and its differential along a tangent ``t`` is the
    component of ``M t`` perpendicular to it; the North/East projections below
    discard that radial part, and ``arctan2`` discards the scale.
    """
    from astropy.coordinates import ICRS, CartesianRepresentation, SkyCoord

    pushed = _transform_to(
        SkyCoord(vector_frame.realize_frame(CartesianRepresentation(vectors.T))),
        ICRS(),
    )
    pushed_xyz = _cartesian_components(pushed)
    icrs_north, icrs_east = _north_east_basis(ra_rad, dec_rad)
    return np.asarray(
        np.arctan2(
            np.sum(pushed_xyz * icrs_east, axis=-1),
            np.sum(pushed_xyz * icrs_north, axis=-1),
        ),
        dtype=np.float64,
    )


def frame_north_position_angle(
    frame: Any,
    ra_rad: npt.NDArray[np.float64],
    dec_rad: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64] | None, str | None]:
    """Return the ICRS position angle of a frame's local North.

    Parameters
    ----------
    frame : astropy coordinate frame with data
        The directions, stored in their own frame (FK5, FK4, Galactic, ...).
    ra_rad, dec_rad : ndarray
        The same directions in ICRS, radians, one per entry of ``frame``.

    Returns
    -------
    tuple
        ``(angle, None)``, where ``angle`` is the position angle of the
        frame's local North at each direction, measured North through East
        in the ICRS tangent basis (``Q + iU`` in the frame's basis gains
        ``exp(2i angle)`` in the ICRS basis); or ``(None, reason)`` when the
        frame's transform to ICRS has no exact pushforward (see the module
        docstring).
    """
    from astropy.coordinates import (
        FK4,
        ICRS,
        FK4NoETerms,
        UnitSphericalRepresentation,
    )

    spherical = frame.represent_as(UnitSphericalRepresentation)
    lon = np.atleast_1d(np.asarray(spherical.lon.rad, dtype=np.float64))
    lat = np.atleast_1d(np.asarray(spherical.lat.rad, dtype=np.float64))
    north, _ = _north_east_basis(lon, lat)

    if isinstance(frame, FK4):
        if not _is_matrix_chain(FK4NoETerms, ICRS):
            return None, "astropy's FK4NoETerms-to-ICRS path is not a matrix chain"

        # astropy maps a unit FK4 direction v to normalize(v - e + (e.v) v),
        # with e the E-terms vector of the frame's equinox. Its differential
        # along a tangent t is (1 + e.v) t + (e.t) v, before normalization.
        e_terms = _fk4_e_terms(_frame_equinox(frame))
        position = np.stack(
            (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)),
            axis=-1,
        )
        pushed = (1.0 + position @ e_terms)[:, None] * north + (north @ e_terms)[
            :, None
        ] * position
        no_e_terms = FK4NoETerms(
            equinox=_frame_equinox(frame), obstime=_frame_obstime(frame)
        )
        return _pushed_position_angle(pushed, no_e_terms, ra_rad, dec_rad), None

    if _is_matrix_chain(_frame_class(frame), ICRS):
        return _pushed_position_angle(north, frame, ra_rad, dec_rad), None

    return None, (
        "its transform to ICRS is not a chain of rotation matrices (it includes "
        "aberration or other direction-dependent terms), so RadioSim has no "
        "exact rotation of the Q/U tangent basis for it"
    )


@dataclass(frozen=True)
class IcrsPointFrame:
    """ICRS coordinates of a point file and its Q/U basis rotation.

    Attributes
    ----------
    ra_rad, dec_rad : ndarray
        ICRS right ascension and declination in radians, host float64.
    frame_label : str
        The file frame and its attributes, for messages.
    filename : str
        The file, named in every error.
    is_icrs : bool
        Whether the file was already ICRS; its coordinates are then read
        exactly as stored and ``Q``/``U`` are not touched.
    basis_angle_rad : ndarray or None
        Position angle of file North in the ICRS basis at each source, or
        ``None`` when the file is ICRS (no rotation) or the rotation is not
        available (see ``polarization_unsupported_reason``).
    polarization_unsupported_reason : str or None
        Why a linearly polarized file in this frame is rejected, or ``None``.
    """

    ra_rad: npt.NDArray[np.float64]
    dec_rad: npt.NDArray[np.float64]
    frame_label: str
    filename: str
    is_icrs: bool
    basis_angle_rad: npt.NDArray[np.float64] | None = None
    polarization_unsupported_reason: str | None = None

    def linear_polarization_to_icrs(
        self,
        stokes_q: np.ndarray,
        stokes_u: np.ndarray,
        *,
        filename: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Express file-basis ``Q``/``U`` in the ICRS tangent basis.

        The source axis is the last axis of both arrays (``(N,)`` or
        ``(n_freq, N)``). An ICRS file returns the inputs unchanged (the same
        objects); so does a file whose ``Q`` and ``U`` are all zero in a frame
        without an exact rotation. ``filename`` names the file the values came
        from in the error, when it is not the one this frame was read from.

        Raises
        ------
        UnsupportedPointFrameError
            If any ``Q`` or ``U`` is nonzero and this frame has no exact
            tangent-basis rotation.
        """
        if self.is_icrs:
            return stokes_q, stokes_u
        if self.basis_angle_rad is None:
            if np.any(np.asarray(stokes_q) != 0) or np.any(np.asarray(stokes_u) != 0):
                source_file = self.filename if filename is None else filename
                raise UnsupportedPointFrameError(
                    f"Point-source file {source_file!r} is linearly polarized "
                    f"(nonzero Stokes Q/U) and its coordinate frame is "
                    f"{self.frame_label}: {self.polarization_unsupported_reason}. "
                    "Convert the catalogue (positions and Q/U) to ICRS, FK5 or "
                    "Galactic before loading it."
                )
            return stokes_q, stokes_u
        from radiosim.core.polarization_transport import transport_linear_stokes

        q_icrs, u_icrs = transport_linear_stokes(
            np.asarray(stokes_q, dtype=np.float64),
            np.asarray(stokes_u, dtype=np.float64),
            self.basis_angle_rad,
            xp=np,
        )
        return np.asarray(q_icrs), np.asarray(u_icrs)


def point_frame_to_icrs(skycoord: Any, *, filename: str) -> IcrsPointFrame:
    """Convert a pyradiosky point file's ``skycoord`` to ICRS.

    Parameters
    ----------
    skycoord : astropy.coordinates.SkyCoord
        The file's component coordinates, in the frame the file stores.
    filename : str
        The file, named in every error.

    Returns
    -------
    IcrsPointFrame

    Raises
    ------
    UnsupportedPointFrameError
        If the frame is time-dependent but stores no observation epoch, or if
        astropy cannot transform it to ICRS.
    """
    from astropy.coordinates import FK4, ICRS, FK4NoETerms

    frame = skycoord.frame
    if frame.name == "icrs":
        return IcrsPointFrame(
            ra_rad=np.array(skycoord.ra.to_value("rad"), dtype=np.float64),
            dec_rad=np.array(skycoord.dec.to_value("rad"), dtype=np.float64),
            frame_label="icrs",
            filename=filename,
            is_icrs=True,
        )

    label = frame_label(frame)
    # FK4 and FK4NoETerms define a default obstime as the equinox; for every
    # other frame an unstored obstime is only astropy's placeholder.
    if (
        "obstime" in frame.frame_attributes
        and frame.is_frame_attr_default("obstime")
        and not isinstance(frame, FK4 | FK4NoETerms)
    ):
        raise UnsupportedPointFrameError(
            f"Point-source file {filename!r} stores coordinates in the "
            f"time-dependent frame {label} without an observation epoch "
            "(obstime), so its ICRS positions are undefined."
        )
    try:
        icrs = skycoord.transform_to(ICRS())
        ra_rad = np.array(icrs.ra.to_value("rad"), dtype=np.float64)
        dec_rad = np.array(icrs.dec.to_value("rad"), dtype=np.float64)
    except Exception as exc:  # astropy raises several unrelated types here
        raise UnsupportedPointFrameError(
            f"Point-source file {filename!r} stores coordinates in frame "
            f"{label}, which astropy cannot transform to ICRS: {exc}"
        ) from exc

    angle, reason = frame_north_position_angle(
        frame, np.atleast_1d(ra_rad), np.atleast_1d(dec_rad)
    )
    return IcrsPointFrame(
        ra_rad=ra_rad,
        dec_rad=dec_rad,
        frame_label=label,
        filename=filename,
        is_icrs=False,
        basis_angle_rad=angle,
        polarization_unsupported_reason=reason,
    )
