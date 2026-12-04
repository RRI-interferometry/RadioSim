"""Strict, frozen receptor and polarization-basis input models.

These models own the *receiving receptor* vocabulary — ``basis``, ``feed``, and
``feed_rotation``.  Aperture *illumination* is a disjoint concept owned by the
beam subsystem under ``beams.model.illumination`` and must never be configured
here.

Antenna tagging reuses the :data:`AntennaReference` discriminated union
rather than redefining antenna identity.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from radiosim.io.instrument_config import (
    AntennaNameReference,
    AntennaNumberReference,
    AntennaReference,
)
from radiosim.io.model_base import StrictFrozenModel

ReceptorBasis = Literal["linear", "circular"]
OutputBasisRequest = Literal["auto", "linear", "circular"]
#: The three receptor frames of a beam that carries no feed orientation of its
#: own (a scalar beam, or a squinted one built from it).  There is no default;
#: see :class:`ReceptorsConfig`.
ReceptorFrameName = Literal["celestial", "az_za", "ludwig3"]

_StrictFiniteFloat = Annotated[
    float,
    Field(strict=True, allow_inf_nan=False),
]


def _reference_identity(reference: AntennaReference) -> tuple[str, int | str]:
    """Return the normalized comparison key for one tagged antenna reference."""
    if type(reference) is AntennaNumberReference:
        return ("number", reference.number)
    if type(reference) is AntennaNameReference:
        return ("name", reference.name)
    raise ValueError("antenna must be an exact AntennaReference")


class ReceptorDefinitionConfig(StrictFrozenModel):
    """The receptor pair shared by every antenna without an override.

    Parameters
    ----------
    basis
        ``linear`` for an ``x``/``y`` pair or ``circular`` for an ``r``/``l``
        pair.  Both feeds of an antenna are ideal, orthogonal, and share the
        basis.
    feed_rotation_deg
        One rotation offset from the nominal orientation of the selected basis,
        in degrees, in the topocentric horizontal frame.  It is normalized into
        ``(-180, 180]`` at resolution.
    parked_feed_angle_deg
        The rotation of a parked rotating dish's feed frame about the zenith,
        in degrees, measured in the same sense as ``feed_rotation_deg`` (North
        through East), and added to it.  It is required, with no default, for
        every antenna on an ``alt-az`` or Nasmyth mount whose boresight is
        exactly the zenith when ``receptors.frame`` is ``ludwig3``: such a dish
        has no azimuth, so nothing else fixes which way its feeds point.  It is
        rejected wherever it would not be read.
    """

    basis: ReceptorBasis = "linear"
    feed_rotation_deg: _StrictFiniteFloat = 0.0
    parked_feed_angle_deg: _StrictFiniteFloat | None = None


class ReceptorOverrideConfig(StrictFrozenModel):
    """One partial per-antenna receptor override.

    Parameters
    ----------
    antenna
        Exactly one tagged antenna reference.
    basis
        Optional replacement basis; ``None`` keeps the default.
    feed_rotation_deg
        Optional replacement rotation offset; ``None`` keeps the default.
    parked_feed_angle_deg
        Optional replacement parked feed angle; ``None`` keeps the default.
    """

    antenna: AntennaReference
    basis: ReceptorBasis | None = None
    feed_rotation_deg: _StrictFiniteFloat | None = None
    parked_feed_angle_deg: _StrictFiniteFloat | None = None


class ReceptorsConfig(StrictFrozenModel):
    """Frozen receptor input before any instrument resolution.

    Parameters
    ----------
    default
        The receptor definition applied to every antenna first.
    overrides
        Ordered, immutable partial per-antenna overrides.
    output_basis
        The requested common output basis for the whole array.  ``auto``
        follows a homogeneous array and rejects a mixed one.
    frame
        Which way the receptors of a beam that carries no feed orientation of
        its own -- a scalar beam ``E = e I2``, or a squinted beam built from
        one -- point on the sky, on ``fixed``, unspecified, ``alt-az`` and
        Nasmyth mounts.  One array-wide value, with no default:

        * ``celestial`` -- the receptors follow the celestial ``(North, East)``
          pair at every direction (``X`` is celestial East).  On a rotating
          mount this describes an equatorial mount, not a parked dish.
        * ``az_za`` -- the receptors follow each direction's own vertical
          circle: the per-direction parallactic rotation of pyuvsim, matvis,
          WODEN and OSKAR.  Undefined at the zenith, so a source exactly there
          is rejected.
        * ``ludwig3`` -- the ground-fixed frame: Ludwig's third definition
          about the antenna's boresight, an orthonormal rotation at every
          direction that equals the receptors' ground orientation at the
          boresight.

        The frame is required only when it can change the result: when the
        sky carries Stokes ``Q`` or ``U``, or when the array's antennas would
        not all be rotated alike.  A run that needs it and omits it is
        rejected before the solver runs.  ``equatorial`` antennas (feeds that
        track the sky) and full-efield beams (which carry their own feed
        frame) are never rotated by it.  The ``mmode`` solver accepts only
        ``celestial`` in this release.

    Notes
    -----
    The default instance resolves every antenna as linear with zero feed
    rotation and a ``linear_xy`` output basis.  Under the declared east-X
    convention its receptor matrix is the North/East-to-X/Y permutation, not
    the historical identity matrix.
    """

    default: ReceptorDefinitionConfig = Field(default_factory=ReceptorDefinitionConfig)
    overrides: tuple[ReceptorOverrideConfig, ...] = ()
    output_basis: OutputBasisRequest = "auto"
    frame: ReceptorFrameName | None = None

    @model_validator(mode="after")
    def require_override_content(self) -> Self:
        for index, override in enumerate(self.overrides):
            if (
                override.basis is None
                and override.feed_rotation_deg is None
                and override.parked_feed_angle_deg is None
            ):
                raise ValueError(
                    f"receptors.overrides[{index}] must set at least one of "
                    "'basis', 'feed_rotation_deg' or 'parked_feed_angle_deg'"
                )
        return self

    @model_validator(mode="after")
    def require_ludwig3_for_parked_feed_angles(self) -> Self:
        named: list[str] = []
        if self.default.parked_feed_angle_deg is not None:
            named.append("receptors.default.parked_feed_angle_deg")
        named.extend(
            f"receptors.overrides[{index}].parked_feed_angle_deg"
            for index, override in enumerate(self.overrides)
            if override.parked_feed_angle_deg is not None
        )
        if named and self.frame != "ludwig3":
            raise ValueError(
                f"{named[0]} is set, but receptors.frame is "
                f"{self.frame!r}. A parked feed angle fixes the feed frame of a "
                "rotating dish parked at the zenith and is read only under "
                "receptors.frame: ludwig3; remove it or set the frame."
            )
        return self

    @model_validator(mode="after")
    def reject_repeated_override_references(self) -> Self:
        seen: dict[tuple[str, int | str], int] = {}
        for index, override in enumerate(self.overrides):
            identity = _reference_identity(override.antenna)
            previous = seen.get(identity)
            if previous is not None:
                raise ValueError(
                    f"receptors.overrides[{index}] repeats the antenna reference "
                    f"already used by receptors.overrides[{previous}]"
                )
            seen[identity] = index
        return self


__all__ = [
    "OutputBasisRequest",
    "ReceptorBasis",
    "ReceptorFrameName",
    "ReceptorDefinitionConfig",
    "ReceptorOverrideConfig",
    "ReceptorsConfig",
]
