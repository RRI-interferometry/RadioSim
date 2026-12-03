"""Apply a declared source tangent-polarization convention to a loaded sky.

A ``sky_model.sources[]`` entry may declare the convention its loader's ``Q``/``U``
are written in (``tangent_polarization_frame``).  The declaration describes the
*loader's output*, and this module is the one place that turns it into the
canonical RadioSim convention before the payload is combined or solved:

* ``position_angle: north_through_west`` (the HEALPix/CMB, COSMO sense) is
  converted to IAU ``north_through_east`` by negating ``U`` alone, through
  :meth:`TangentPolarizationFrame.to_canonical`.  ``Q``, ``I``, ``V`` and any
  rotation measure (a physical quantity, independent of the angle convention)
  are unchanged.
* ``coordinate_frame`` must name the frame the payload's ``Q``/``U`` are
  actually written in.  Point-source ``Q``/``U`` live in the ICRS tangent basis
  of their RA/Dec, and a HEALPix payload's in the basis of its own
  ``coordinate_frame``.  A declaration naming any other frame is rejected: no
  spin-2 basis rotation is performed here, and relabelling would be a
  different sky.
* A linearly polarized HEALPix payload then carries the canonical frame through
  the container's own attachment API (the stored-native identity), so the
  frame is joined to the actual stored values rather than written as a label.
* A loader whose output already carries a canonical frame (for example the
  ``pysm3`` loader, which converts PySM's COSMO ``U`` itself) admits only the
  matching canonical declaration; a ``north_through_west`` declaration would
  apply the flip twice and is rejected.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from typing import Any

import numpy as np

from ..containers import TangentPolarizationFrame
from ..containers.healpix import HealpixData
from ..containers.model import SkyModel
from ..containers.point import (
    POSITION_ANGLE_NORTH_THROUGH_EAST,
    POSITION_ANGLE_NORTH_THROUGH_WEST,
    TANGENT_POLARIZATION_KEYS,
    PointSourceData,
    PointSpectrum,
)

__all__ = ["apply_tangent_polarization_declaration"]


def _declared_frame(
    declaration: Mapping[str, Any], *, label: str
) -> tuple[str, TangentPolarizationFrame]:
    """Return ``(declared position_angle, canonical frame)`` for a declaration."""
    if not isinstance(declaration, Mapping):
        raise ValueError(f"{label}: a tangent_polarization_frame must be a mapping")
    keys = set(declaration)
    expected = set(TANGENT_POLARIZATION_KEYS)
    if keys != expected:
        raise ValueError(
            f"{label}: tangent_polarization_frame must carry exactly the keys "
            f"{list(TANGENT_POLARIZATION_KEYS)}; got {sorted(keys)}"
        )
    position_angle = str(declaration["position_angle"])
    if position_angle not in (
        POSITION_ANGLE_NORTH_THROUGH_EAST,
        POSITION_ANGLE_NORTH_THROUGH_WEST,
    ):
        raise ValueError(
            f"{label}: tangent_polarization_frame.position_angle must be "
            "'north_through_east' or 'north_through_west'"
        )
    canonical = TangentPolarizationFrame.from_mapping(
        {
            **{key: str(declaration[key]) for key in TANGENT_POLARIZATION_KEYS},
            "position_angle": POSITION_ANGLE_NORTH_THROUGH_EAST,
        }
    )
    return position_angle, canonical


def _canonical_u(stokes_q: np.ndarray, stokes_u: np.ndarray, position_angle: str):
    _, converted = TangentPolarizationFrame.to_canonical(
        stokes_q=stokes_q, stokes_u=stokes_u, position_angle=position_angle
    )
    return np.ascontiguousarray(converted)


def _has_linear(*arrays: np.ndarray | None) -> bool:
    for array in arrays:
        if array is None:
            continue
        values = np.asarray(array)
        if values.size and bool(np.any(values[np.isfinite(values)] != 0.0)):
            return True
    return False


def _rebuild(instance: Any, **changes: Any) -> Any:
    """Rebuild a frozen container through its validating constructor."""
    data = {field.name: getattr(instance, field.name) for field in fields(instance)}
    data.update(changes)
    return type(instance)(**data)


def _apply_point(
    point: PointSourceData,
    *,
    position_angle: str,
    canonical: TangentPolarizationFrame,
    label: str,
) -> PointSourceData:
    if canonical.coordinate_frame != "icrs":
        raise ValueError(
            f"{label}: tangent_polarization_frame.coordinate_frame is "
            f"{canonical.coordinate_frame!r}, but a point-source payload's Q/U "
            "are defined in the ICRS tangent basis of its RA/Dec (coordinate "
            "frame 'icrs'). RadioSim does not rotate point-source Q/U between "
            "tangent bases; convert the catalogue's Q/U to the ICRS basis and "
            "declare coordinate_frame: icrs."
        )
    if position_angle == POSITION_ANGLE_NORTH_THROUGH_EAST:
        return point
    changes: dict[str, Any] = {
        "stokes_u": _canonical_u(point.stokes_q, point.stokes_u, position_angle)
    }
    spectrum = point.spectrum
    if spectrum is not None and spectrum.stokes_u is not None:
        changes["spectrum"] = _rebuild(
            spectrum,
            stokes_u=_canonical_u(spectrum.stokes_q, spectrum.stokes_u, position_angle),
        )
    table = point.polarization_table
    if table is not None:
        changes["polarization_table"] = _rebuild(
            table,
            stokes_u=np.asarray(
                _canonical_u(table.stokes_q, table.stokes_u, position_angle)
            ),
        )
    rebuilt = _rebuild(point, **changes)
    assert isinstance(rebuilt, PointSourceData)
    assert spectrum is None or isinstance(rebuilt.spectrum, PointSpectrum)
    return rebuilt


def _require_healpix_frame(
    healpix: HealpixData,
    *,
    position_angle: str,
    canonical: TangentPolarizationFrame,
    label: str,
) -> None:
    if healpix.coordinate_frame != canonical.coordinate_frame:
        raise ValueError(
            f"{label}: tangent_polarization_frame.coordinate_frame is "
            f"{canonical.coordinate_frame!r}, but the loaded HEALPix payload is in "
            f"the {healpix.coordinate_frame!r} frame, so its Q/U are defined in "
            f"the {healpix.coordinate_frame!r} tangent basis. RadioSim does not "
            "relabel a tangent basis; declare coordinate_frame: "
            f"{healpix.coordinate_frame} (the frame the loader actually returns)."
        )
    existing = healpix.tangent_polarization_frame
    if existing is None:
        return
    if existing != canonical or position_angle != POSITION_ANGLE_NORTH_THROUGH_EAST:
        raise ValueError(
            f"{label}: the loader already returns this HEALPix payload in the "
            f"canonical tangent frame {existing.as_mapping()}; the declaration "
            "describes the loader's output, so only that canonical frame "
            "(position_angle: north_through_east) may be declared. Declaring "
            "north_through_west here would flip U a second time."
        )


def apply_tangent_polarization_declaration(
    model: SkyModel,
    declaration: Mapping[str, Any] | None,
    *,
    label: str = "sky source",
) -> SkyModel:
    """Convert one loaded model from its declared convention to canonical IAU.

    Parameters
    ----------
    model : SkyModel
        One loader's output, before combination.
    declaration : mapping or None
        The six-key declared source convention, or ``None`` when the document
        declares none (the model is then returned unchanged).
    label : str
        Location used in error messages, e.g. ``"sky_model.sources[0] (pysm3)"``.

    Returns
    -------
    SkyModel
        A model whose ``Q``/``U`` are IAU north-through-east.  A linearly
        polarized HEALPix payload carries the canonical frame.

    Raises
    ------
    ValueError
        If the declaration names a coordinate frame other than the payload's,
        or contradicts a canonical frame the loader already attached.
    """
    if declaration is None:
        return model
    position_angle, canonical = _declared_frame(declaration, label=label)

    point = model.point
    healpix = model.healpix
    if healpix is not None:
        _require_healpix_frame(
            healpix, position_angle=position_angle, canonical=canonical, label=label
        )
    new_point = (
        _apply_point(
            point, position_angle=position_angle, canonical=canonical, label=label
        )
        if point is not None
        else None
    )

    if healpix is None or healpix.tangent_polarization_frame is not None:
        # A canonical attached HEALPix payload is already IAU and was checked
        # against the declaration above; only the point payload can change.
        if new_point is point:
            return model
        return model.replace(point=new_point)

    new_healpix = healpix
    if (
        position_angle != POSITION_ANGLE_NORTH_THROUGH_EAST
        and healpix.u_maps is not None
    ):
        assert healpix.q_maps is not None
        converted = _canonical_u(healpix.q_maps, healpix.u_maps, position_angle)
        new_healpix = healpix.replace(u_maps=converted.astype(healpix.u_maps.dtype))
    resolved = model.replace(point=new_point, healpix=new_healpix)
    if not _has_linear(new_healpix.q_maps, new_healpix.u_maps):
        return resolved

    from ..containers._polarization_materialization import (
        complete_model_native_identity,
    )

    return complete_model_native_identity(
        resolved,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=canonical,
    )
