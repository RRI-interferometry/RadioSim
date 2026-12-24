"""Strict, frozen input models for beam configuration.

This module owns only user-authored beam shape.  It performs no path
resolution, file access, assignment resolution, dependency import, or runtime
activation.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from pydantic import (
    BeforeValidator,
    Field,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic_core import PydanticCustomError

from radiosim.io.instrument_config import (
    AntennaNameReference,
    AntennaNumberReference,
    AntennaReference,
)
from radiosim.io.model_base import StrictFrozenModel

_ENVIRONMENT_PATH = re.compile(r"\$(?:\{[^}]+\}|[A-Za-z_][A-Za-z0-9_]*)")

_StrictPositiveFiniteFloat = Annotated[
    float,
    Field(strict=True, gt=0.0, allow_inf_nan=False),
]
_StrictNonNegativeFiniteFloat = Annotated[
    float,
    Field(strict=True, ge=0.0, allow_inf_nan=False),
]


def _reject_bool_and_int(value: Any) -> Any:
    """Reject ``bool`` and ``int`` where an exact finite float is required.

    Integers are not silently accepted as strict floats, but strict Pydantic
    floats do *not* deliver that: they accept a Python ``int`` as a lossless
    widening.  Bools are already rejected by strict float validation;
    rejecting both here, uniformly, keeps every aperture-physics float
    field reporting Pydantic's own ``float_type`` issue code.
    """
    if isinstance(value, (bool, int)):
        raise PydanticCustomError("float_type", "Input should be a valid number")
    return value


_Stage1Float = Annotated[
    float,
    BeforeValidator(_reject_bool_and_int),
    Field(strict=True, allow_inf_nan=False),
]
_StrictExactInt = Annotated[int, Field(strict=True)]


def _validate_beam_path(value: Any) -> Any:
    """Validate authored path syntax without touching the filesystem."""
    if not isinstance(value, (str, Path)):
        raise ValueError("path must be a string or Path")
    raw = str(value)
    if not raw.strip() or raw == ".":
        raise ValueError("path must be a nonempty path")
    if _ENVIRONMENT_PATH.search(raw):
        raise ValueError("environment-variable syntax is not allowed in path")
    return value


class _BeamInputModel(StrictFrozenModel, frozen=True):
    """Private final-class boundary for canonical beam input values."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if any(
            base is not _BeamInputModel and issubclass(base, _BeamInputModel)
            for base in cls.__bases__
        ):
            raise TypeError("beam input models do not support subclassing")


class UniformTaperConfig(_BeamInputModel, frozen=True):
    """Uniform direct circular-aperture illumination."""

    kind: Literal["uniform"] = "uniform"


class GaussianTaperConfig(_BeamInputModel, frozen=True):
    """Gaussian direct circular-aperture illumination."""

    kind: Literal["gaussian"] = "gaussian"
    edge_taper_db: _StrictNonNegativeFiniteFloat = 10.0


class ParabolicTaperConfig(_BeamInputModel, frozen=True):
    """Parabolic direct circular-aperture illumination."""

    kind: Literal["parabolic"] = "parabolic"
    edge_taper_db: _StrictNonNegativeFiniteFloat = 10.0


class ParabolicSquaredTaperConfig(_BeamInputModel, frozen=True):
    """Parabolic-squared direct circular-aperture illumination."""

    kind: Literal["parabolic_squared"] = "parabolic_squared"
    edge_taper_db: _StrictNonNegativeFiniteFloat = 10.0


class CosineTaperConfig(_BeamInputModel, frozen=True):
    """Cosine direct circular-aperture illumination."""

    kind: Literal["cosine"] = "cosine"


DirectTaperConfig = Annotated[
    UniformTaperConfig
    | GaussianTaperConfig
    | ParabolicTaperConfig
    | ParabolicSquaredTaperConfig
    | CosineTaperConfig,
    Field(discriminator="kind"),
]


class DerivedGaussianTaperConfig(_BeamInputModel, frozen=True):
    """Gaussian profile whose edge taper is derived from illumination."""

    kind: Literal["gaussian"] = "gaussian"


class DerivedParabolicTaperConfig(_BeamInputModel, frozen=True):
    """Parabolic profile whose edge taper is derived from illumination."""

    kind: Literal["parabolic"] = "parabolic"


class DerivedParabolicSquaredTaperConfig(_BeamInputModel, frozen=True):
    """Parabolic-squared profile with a derived edge taper."""

    kind: Literal["parabolic_squared"] = "parabolic_squared"


FeedDerivedTaperConfig = Annotated[
    DerivedGaussianTaperConfig
    | DerivedParabolicTaperConfig
    | DerivedParabolicSquaredTaperConfig,
    Field(discriminator="kind"),
]


#: The reading of an illumination formula; required, no default (owner
#: decision D17).  ``feed``: the formula is the radiation pattern of the element
#: at the focus, and the dish field adds the paraboloid space attenuation
#: ``(1 + cos psi)/2``.  ``aperture``: the formula already is the field on the
#: dish, as a function of the focal angle ``psi``, and nothing is added.
IlluminationPatternConfig = Literal["feed", "aperture"]

#: A dipole half a wavelength or more above its ground plane has a null on axis.
_DipoleHeightWavelengths = Annotated[
    float,
    Field(strict=True, gt=0.0, lt=0.5, allow_inf_nan=False),
]


class CorrugatedHornIlluminationConfig(_BeamInputModel, frozen=True):
    """Corrugated-horn illumination parameters."""

    kind: Literal["corrugated_horn"] = "corrugated_horn"
    pattern: IlluminationPatternConfig
    focal_ratio: _StrictPositiveFiniteFloat = 0.4
    q: _StrictPositiveFiniteFloat = 1.15


class OpenWaveguideIlluminationConfig(_BeamInputModel, frozen=True):
    """Open-waveguide illumination parameters.

    ``form`` is required, with no default (row 62): ``te10_ground_plane_bor1_v1``
    is the TE10 aperture on a ground plane (Balanis section 12.5.2) reduced to
    the BOR1 co-polar mean ``(E + H)/2`` and needs ``narrow_wall_over_lambda``;
    ``geometric_mean_te10_v1`` is the earlier ``sqrt(|E| |H|)`` form with an
    E-plane ``cos psi`` and refuses ``narrow_wall_over_lambda``.
    ``b_over_lambda`` is the broad wall, the H-plane dimension.  Both widths are
    in wavelengths at every channel, so the feed is achromatic: its pattern does
    not narrow with frequency as that of a waveguide of fixed size does.
    """

    kind: Literal["open_waveguide"] = "open_waveguide"
    pattern: IlluminationPatternConfig
    form: Literal["te10_ground_plane_bor1_v1", "geometric_mean_te10_v1"]
    focal_ratio: _StrictPositiveFiniteFloat = 0.4
    b_over_lambda: _StrictPositiveFiniteFloat = 0.7
    narrow_wall_over_lambda: _StrictPositiveFiniteFloat | None = None

    @model_validator(mode="after")
    def _narrow_wall_belongs_to_its_form(self) -> OpenWaveguideIlluminationConfig:
        if self.form == "te10_ground_plane_bor1_v1":
            if self.narrow_wall_over_lambda is None:
                raise ValueError(
                    "form te10_ground_plane_bor1_v1 needs narrow_wall_over_lambda, "
                    "the waveguide's E-plane (narrow-wall) width in wavelengths"
                )
        elif self.narrow_wall_over_lambda is not None:
            raise ValueError(
                "narrow_wall_over_lambda belongs to form te10_ground_plane_bor1_v1; "
                "form geometric_mean_te10_v1 has no E-plane width"
            )
        return self


class DipoleGroundPlaneIlluminationConfig(_BeamInputModel, frozen=True):
    """Dipole-over-ground-plane illumination parameters.

    ``height_wavelengths`` lies in ``(0, 0.5)``: at half a wavelength the
    pattern has a null on axis, so it has no on-axis normalization.  The height
    is in wavelengths at every channel, so the feed is achromatic.
    """

    kind: Literal["dipole_ground_plane"] = "dipole_ground_plane"
    pattern: IlluminationPatternConfig
    #: Required, no default (row 62): ``short_dipole_bor1_v1`` reduces the
    #: short dipole's E-plane (``cos psi``) and H-plane (``1``) factors to the
    #: BOR1 co-polar mean; ``e_plane_element_v1`` applies the E-plane factor in
    #: every plane, the earlier form.
    form: Literal["short_dipole_bor1_v1", "e_plane_element_v1"]
    focal_ratio: _StrictPositiveFiniteFloat = 0.4
    height_wavelengths: _DipoleHeightWavelengths = 0.25


IlluminationConfig = Annotated[
    CorrugatedHornIlluminationConfig
    | OpenWaveguideIlluminationConfig
    | DipoleGroundPlaneIlluminationConfig,
    Field(discriminator="kind"),
]


class PrimeFocusReflectorConfig(_BeamInputModel, frozen=True):
    """Prime-focus reflector selection."""

    kind: Literal["prime_focus"] = "prime_focus"


class CassegrainReflectorConfig(_BeamInputModel, frozen=True):
    """Cassegrain reflector parameters.

    ``magnification`` maps the pair to its equivalent paraboloid of focal
    length ``magnification * F``.  ``secondary_diameter_m`` is the diameter of
    the second mirror; it is required, and its central shadow turns the lit
    primary into a ring.  It must be smaller than every assigned antenna's
    diameter, which beam-assignment resolution checks.
    """

    kind: Literal["cassegrain"] = "cassegrain"
    magnification: Annotated[
        float,
        Field(strict=True, gt=1.0, allow_inf_nan=False),
    ]
    secondary_diameter_m: _StrictPositiveFiniteFloat


ReflectorConfig = Annotated[
    PrimeFocusReflectorConfig | CassegrainReflectorConfig,
    Field(discriminator="kind"),
]


#: The one closed form the offset-reflector block selects: the
#: squint-equivalent cross-polarization of an offset paraboloid with a balanced
#: feed, ``sin(delta) = lambda sin(theta_0) / (4 pi F)`` (Duan and Rahmat-Samii
#: 1991, as printed in Uson and Cotton 2008 Eq. 1; the literal names Adatia and
#: Rudge 1975, whose text was not read).
OffsetReflectorConvention = Literal["adatia_rudge_squint_equivalent_v1"]


class OffsetReflectorConfig(_BeamInputModel, frozen=True):
    """The cross-polarization of an offset paraboloid (owner decision D18, L3).

    Every field is required.  ``system`` states what ``focal_length_m`` and
    ``feed_tilt_deg`` describe: the parent paraboloid of a single offset
    reflector, or the equivalent paraboloid of an offset dual-reflector system
    (Rusch et al. 1990).  The two readings use the same closed form.
    ``feed_tilt_deg`` is the angle between the feed axis and the parent axis,
    positive toward the aperture centre; zero is the identity and is rejected.
    ``aperture_centre_offset_m`` is the distance of the projected aperture
    centre from the parent axis.  ``offset_direction_position_angle_deg`` is the
    direction from the parent axis toward the aperture centre in the aperture
    plane, North through East in the dish body frame, seen looking out along the
    boresight.
    """

    convention: OffsetReflectorConvention
    system: Literal["single_offset", "dual_offset_equivalent_paraboloid"]
    focal_length_m: _StrictPositiveFiniteFloat
    feed_tilt_deg: _Stage1Float
    aperture_centre_offset_m: _StrictNonNegativeFiniteFloat
    offset_direction_position_angle_deg: _Stage1Float

    @model_validator(mode="after")
    def _nonzero_tilt_inside_the_half_turn(self) -> OffsetReflectorConfig:
        if self.feed_tilt_deg == 0.0:
            raise ValueError(
                "offset_reflector.feed_tilt_deg is 0, which makes the block the "
                "identity (an untilted balanced feed adds no cross-polarization); "
                "remove the block"
            )
        if not -90.0 < self.feed_tilt_deg < 90.0:
            raise ValueError(
                "offset_reflector.feed_tilt_deg must lie strictly between -90 and "
                f"90 degrees, got {self.feed_tilt_deg!r}"
            )
        if not -360.0 <= self.offset_direction_position_angle_deg <= 360.0:
            raise ValueError(
                "offset_reflector.offset_direction_position_angle_deg must lie in "
                f"[-360, 360] degrees, got {self.offset_direction_position_angle_deg!r}"
            )
        return self


class CircularApertureBeamModelConfig(_BeamInputModel, frozen=True):
    """Circular aperture using each resolved antenna diameter.

    ``offset_reflector`` adds the cross-polarization of an offset paraboloid to
    the authored scalar pattern; without it the beam is the scalar ``e I2``.
    """

    kind: Literal["circular_aperture"] = "circular_aperture"
    taper: DirectTaperConfig = Field(default_factory=GaussianTaperConfig)
    offset_reflector: OffsetReflectorConfig | None = None

    @model_serializer(mode="wrap")
    def _omit_unauthored_offset_reflector(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        # A document without the block keeps its snapshot and digests.
        dumped = cast(dict[str, Any], handler(self))
        if self.offset_reflector is None:
            dumped.pop("offset_reflector", None)
        return dumped


class RectangularApertureBeamModelConfig(_BeamInputModel, frozen=True):
    """Rectangular aperture with explicit north/east dimensions."""

    kind: Literal["rectangular_aperture"] = "rectangular_aperture"
    north_length_m: _StrictPositiveFiniteFloat
    east_length_m: _StrictPositiveFiniteFloat


class EllipticalApertureBeamModelConfig(_BeamInputModel, frozen=True):
    """Elliptical aperture with explicit north/east diameters."""

    kind: Literal["elliptical_aperture"] = "elliptical_aperture"
    north_diameter_m: _StrictPositiveFiniteFloat
    east_diameter_m: _StrictPositiveFiniteFloat


def _require_effective_edge_angle_below_90_deg(
    illumination: CorrugatedHornIlluminationConfig
    | OpenWaveguideIlluminationConfig
    | DipoleGroundPlaneIlluminationConfig,
    reflector: PrimeFocusReflectorConfig | CassegrainReflectorConfig,
) -> None:
    """Reject an effective edge angle at or beyond 90 degrees.

    The edge angle is ``psi_e = 2 atan(1 / (4 M f/D))`` with ``M = 1`` for
    prime focus and the Cassegrain magnification otherwise, so the bound is on
    the effective focal ratio ``M f/D > 1/4``, not on the authored primary
    ``f/D``: a deep Cassegrain primary with a shallow equivalent paraboloid is
    accepted.
    """
    magnification = (
        reflector.magnification
        if isinstance(reflector, CassegrainReflectorConfig)
        else 1.0
    )
    if not 4.0 * magnification * illumination.focal_ratio > 1.0:
        raise ValueError(
            "the reflector edge must lie below 90 degrees from the axis as seen "
            "from the focus: the effective focal ratio "
            "(Cassegrain magnification times focal_ratio, or focal_ratio for "
            f"prime focus) is {magnification * illumination.focal_ratio!r}, and "
            "it must exceed 0.25"
        )


class AnalyticalIlluminationBeamModelConfig(_BeamInputModel, frozen=True):
    """Analytically derived circular-aperture illumination.

    An approximation: it takes one number from the illumination formula (the
    dish field at the rim) and assumes ``taper_profile`` in between.  The
    loaded handler reports the gap to the true dish field; see
    ``numerical_illumination`` for the model faithful to the formula.
    """

    kind: Literal["analytical_illumination"] = "analytical_illumination"
    illumination: IlluminationConfig
    taper_profile: FeedDerivedTaperConfig = Field(
        default_factory=DerivedGaussianTaperConfig
    )
    reflector: ReflectorConfig = Field(default_factory=PrimeFocusReflectorConfig)

    @model_validator(mode="after")
    def _edge_angle_below_90_deg(self) -> AnalyticalIlluminationBeamModelConfig:
        _require_effective_edge_angle_below_90_deg(self.illumination, self.reflector)
        return self


class NumericalIlluminationBeamModelConfig(_BeamInputModel, frozen=True):
    """Numerically integrated circular-aperture illumination."""

    kind: Literal["numerical_illumination"] = "numerical_illumination"
    illumination: IlluminationConfig
    reflector: ReflectorConfig = Field(default_factory=PrimeFocusReflectorConfig)

    @model_validator(mode="after")
    def _edge_angle_below_90_deg(self) -> NumericalIlluminationBeamModelConfig:
        _require_effective_edge_angle_below_90_deg(self.illumination, self.reflector)
        return self


class ShortDipoleBeamModelConfig(_BeamInputModel, frozen=True):
    """The analytic full-efield crossed short (Hertzian) dipole pair.

    Two ideal short dipoles fixed to the ground along each antenna's receptor
    ``X`` and ``Y`` directions (``receptors.*.feed_rotation_deg`` turns them),
    each responding to the projection of its axis onto the sky, so the two
    dipole responses are unequal and non-orthogonal off the principal planes.
    A full-efield beam: it carries its own polarization frame, so
    ``receptors.frame`` does not rotate it.  Requires linear receptors and a ``fixed`` or
    unspecified mount; takes no parameter.
    """

    kind: Literal["short_dipole"] = "short_dipole"


class GaussianFeedConfig(_BeamInputModel, frozen=True):
    """A balanced (Huygens) feed with a Gaussian voltage pattern.

    ``edge_taper_db`` is the power the feed has lost at the edge of its cone,
    ``subreflector_half_angle_deg`` from its axis; zero is an isotropic cone.
    """

    kind: Literal["gaussian"]
    edge_taper_db: _StrictNonNegativeFiniteFloat


class CosinePowerFeedConfig(_BeamInputModel, frozen=True):
    """A balanced (Huygens) feed with the voltage pattern ``cos(psi)^exponent``."""

    kind: Literal["cosine_power"]
    exponent: _StrictPositiveFiniteFloat


OpticsFeedConfig = Annotated[
    GaussianFeedConfig | CosinePowerFeedConfig,
    Field(discriminator="kind"),
]


class MizuguchiDragoneClaimConfig(_BeamInputModel, frozen=True):
    """The pair is meant to be compensated; a feed axis off by more is refused.

    ``max_equivalent_tilt_deg`` bounds the angle between the feed axis and the
    axis of the equivalent paraboloid.
    """

    kind: Literal["mizuguchi_dragone"]
    max_equivalent_tilt_deg: _StrictPositiveFiniteFloat


class NoCompensationClaimConfig(_BeamInputModel, frozen=True):
    """No claim: the feed axis is used as authored, whatever it gives."""

    kind: Literal["not_claimed"]


CompensationConfig = Annotated[
    MizuguchiDragoneClaimConfig | NoCompensationClaimConfig,
    Field(discriminator="kind"),
]


class ConicSurfacesConfig(_BeamInputModel, frozen=True):
    """Unshaped surfaces: the paraboloid and the conic as authored."""

    kind: Literal["conic"]


class UniformApertureConfig(_BeamInputModel, frozen=True):
    """Both surfaces shaped for a uniform aperture power density."""

    kind: Literal["uniform"]


class UniformGaussianApertureConfig(_BeamInputModel, frozen=True):
    """Both surfaces shaped for a uniform centre with a Gaussian roll-off.

    The aperture power density is 1 inside ``uniform_radius_fraction`` of the
    aperture radius and falls as a Gaussian to ``edge_taper_db`` at the rim
    (D. I. L. de Villiers and R. Lehmensiek, URSI Radio Sci. Lett. 3, 2021,
    Eq. 2, with ``b_q = edge_taper_db ln(10)/10`` and ``r_q`` the fraction).
    """

    kind: Literal["uniform_gaussian"]
    edge_taper_db: _StrictPositiveFiniteFloat
    uniform_radius_fraction: Annotated[
        float, Field(strict=True, ge=0.0, lt=1.0, allow_inf_nan=False)
    ]


ShapingConfig = Annotated[
    ConicSurfacesConfig | UniformApertureConfig | UniformGaussianApertureConfig,
    Field(discriminator="kind"),
]

_StrictAngleInsideHalfTurn = Annotated[
    float,
    BeforeValidator(_reject_bool_and_int),
    Field(strict=True, gt=-180.0, lt=180.0, allow_inf_nan=False),
]


class OffsetDualReflectorBeamModelConfig(_BeamInputModel, frozen=True):
    """An unblocked offset Gregorian or Cassegrain pair (D17, row 30).

    The aperture field is traced in geometrical optics and transformed.  Every
    field is required.  In the plane of symmetry, with the aperture centre at
    ``aperture_centre_offset_m`` from the main axis:
    ``subreflector_axis_angle_deg`` is the tilt of the line from the main focus
    to the feed, positive when the feed lies on the far side of the main axis
    from the aperture centre; ``feed_axis_angle_deg`` is the angle from that
    line to the feed axis, signed so that a compensated pair has
    ``tan(alpha/2) = (1 + e)/(1 - e) tan(beta/2)``.
    ``subreflector_half_angle_deg`` is the half angle of the feed cone the
    subreflector fills, which states its size.
    ``offset_direction_position_angle_deg`` is the direction from the main axis
    toward the aperture centre, North through East in the dish body frame, seen
    looking out along the boresight.
    """

    kind: Literal["offset_dual_reflector"] = "offset_dual_reflector"
    convention: Literal["geometrical_optics_aperture_field_v1"]
    system: Literal["gregorian", "cassegrain"]
    main_focal_length_m: _StrictPositiveFiniteFloat
    aperture_centre_offset_m: _StrictPositiveFiniteFloat
    offset_direction_position_angle_deg: Annotated[
        float,
        BeforeValidator(_reject_bool_and_int),
        Field(strict=True, ge=-360.0, le=360.0, allow_inf_nan=False),
    ]
    subreflector_eccentricity: _StrictPositiveFiniteFloat
    interfocal_distance_m: _StrictPositiveFiniteFloat
    subreflector_axis_angle_deg: _StrictAngleInsideHalfTurn
    feed_axis_angle_deg: _StrictAngleInsideHalfTurn
    subreflector_half_angle_deg: Annotated[
        float, Field(strict=True, gt=0.0, lt=90.0, allow_inf_nan=False)
    ]
    feed: OpticsFeedConfig
    compensation: CompensationConfig
    shaping: ShapingConfig

    @model_validator(mode="after")
    def _eccentricity_belongs_to_the_system(
        self,
    ) -> OffsetDualReflectorBeamModelConfig:
        eccentricity = self.subreflector_eccentricity
        if eccentricity == 1.0 or (eccentricity < 1.0) != (self.system == "gregorian"):
            raise ValueError(
                "subreflector_eccentricity must be below 1 (an ellipsoid) for "
                "system: gregorian and above 1 (a hyperboloid) for system: "
                f"cassegrain, got {eccentricity!r} with system: {self.system}"
            )
        return self


AnalyticBeamModelConfig = Annotated[
    CircularApertureBeamModelConfig
    | RectangularApertureBeamModelConfig
    | EllipticalApertureBeamModelConfig
    | AnalyticalIlluminationBeamModelConfig
    | NumericalIlluminationBeamModelConfig
    | ShortDipoleBeamModelConfig
    | OffsetDualReflectorBeamModelConfig,
    Field(discriminator="kind"),
]


_ANGULAR_INTERPOLATION_GUIDANCE = (
    "angular_interpolation is required on a FITS beam block (no default): "
    "'bilinear' interpolates the stored azimuth and zenith-angle samples "
    "linearly along each axis (error second order in the grid step, never "
    "beyond the neighbouring samples); 'bicubic' fits an interpolating cubic "
    "spline along each axis (error fourth order for a smooth beam, at least "
    "four zenith-angle rows, and it can overshoot between samples).  Both pass "
    "through every stored sample and differ between them"
)


class FITSBeamSourceConfig(_BeamInputModel, frozen=True):
    """One unresolved local BeamFITS source and fixed load options.

    The full-efield accepted subset is selected with exactly one authored
    literal on this block.  ``uvbeam_peak_common_v1`` names an accepted *subset* of the
    committed bytes, not a normalizing operation: RadioSim renormalizes nothing
    under either literal, and the two are different accepted interpretations of
    the same ``beam_type == "efield"`` file rather than a strict widening of one
    another.

    Two opt-in fields, accepted only with ``uvbeam_peak_common_v1``, let an
    unconverted electromagnetic-solver export (a CST or similar E-field file)
    reach that subset.  Each names the one operation RadioSim then performs on
    its private copy of the data; the file on disk is never changed.

    ``file_normalization: physical`` accepts a file whose
    ``data_normalization`` is ``'physical'``: every intrinsic channel is
    divided by its own maximum over both vector axes, both feeds and the
    complete stored grid, and the bandpass is reset to one.  The default
    ``peak`` requires an already peak-normalized file with unit bandpass.
    ``file_normalization: solid_angle`` does the same for a file labelled
    ``'solid_angle'``: that label is the peak beam divided by its solid angle, one
    positive constant per channel, so the same division recovers the peak beam.

    ``zenith_row_tolerance`` relaxes the zenith predicate to a relative spread
    of the de-spun ``za = 0`` row, and replaces that row by its de-spun
    azimuth mean, so the zenith is one physical matrix: the spread must stay
    within ``atol + zenith_row_tolerance * scale``.  Unset, the strict bound
    ``atol + rtol * scale`` applies (``1e-12 + 1e-10 * scale`` for
    ``complex128``) and no sample is changed.  Simulated beams
    hold the row only to about ``1e-4`` of its scale (``1e-3`` and above in
    extrapolated channels), so the bound is capped at ``0.1``.

    ``angular_interpolation`` is the spline through the stored azimuth and
    zenith-angle samples, under either ``normalization``, and is required:
    ``bilinear`` (error second order in the grid step, never beyond the
    neighbouring nodes) or ``bicubic`` (fourth order for a smooth beam; it
    needs at least four zenith-angle rows, may overshoot between nodes, and
    spreads a sharp feature or noisy samples over neighbouring cells).  The two
    give different visibilities between the nodes, so there is no default.

    ``time_convention`` states which phasors the file's complex samples are,
    under either ``normalization``: ``exp_plus_i_omega_t`` (RadioSim's own
    convention, samples used as stored) or ``exp_minus_i_omega_t`` (samples
    conjugated on load).  BeamFITS has no field for it and the two readings
    give different visibilities, so there is no default: a file with any
    nonzero imaginary part is refused without it.  A file whose samples are
    all real has no phase to read and is refused with it.  Both are decided
    when the file is loaded, not when the document is validated.
    """

    kind: Literal["fits"] = "fits"
    path: Path
    normalization: Literal["peak", "uvbeam_peak_common_v1"] = "peak"
    angular_interpolation: Literal["bilinear", "bicubic"]
    frequency_interpolation: Literal["cubic", "linear"] = "cubic"
    file_normalization: Literal["peak", "physical", "solid_angle"] = "peak"
    zenith_row_tolerance: (
        Annotated[float, Field(strict=True, gt=0.0, le=0.1, allow_inf_nan=False)] | None
    ) = None
    time_convention: Literal["exp_plus_i_omega_t", "exp_minus_i_omega_t"] | None = None

    @model_validator(mode="wrap")
    @classmethod
    def _require_angular_interpolation(cls, data: Any, handler: Any) -> Any:
        """Name both readings when ``angular_interpolation`` is missing.

        Every other error of the block is kept; only the bare "field
        required" of ``angular_interpolation`` is replaced by the guidance.
        """
        try:
            return handler(data)
        except ValidationError as error:
            details = cast(list[dict[str, Any]], error.errors())
            missing = ("angular_interpolation",)
            if not any(
                detail["type"] == "missing" and detail["loc"] == missing
                for detail in details
            ):
                raise
            rewritten: list[Any] = []
            for detail in details:
                if detail["type"] == "missing" and detail["loc"] == missing:
                    rewritten.append(
                        {
                            "type": PydanticCustomError(
                                "missing", _ANGULAR_INTERPOLATION_GUIDANCE
                            ),
                            "loc": detail["loc"],
                            "input": detail["input"],
                        }
                    )
                else:
                    rewritten.append(
                        {
                            key: detail[key]
                            for key in ("type", "loc", "input", "ctx")
                            if key in detail
                        }
                    )
            raise ValidationError.from_exception_data(error.title, rewritten) from None

    @field_validator("path", mode="before")
    @classmethod
    def validate_path(cls, value: Any) -> Any:
        return _validate_beam_path(value)

    @model_serializer(mode="wrap")
    def _omit_unauthored_preparation(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        # A document that authors none of these keeps its configuration
        # snapshot and its provenance digest.
        dumped = cast(dict[str, Any], handler(self))
        if self.file_normalization == "peak":
            dumped.pop("file_normalization", None)
        if self.zenith_row_tolerance is None:
            dumped.pop("zenith_row_tolerance", None)
        if self.time_convention is None:
            dumped.pop("time_convention", None)
        return dumped

    @model_validator(mode="after")
    def _preparation_requires_full_efield(self) -> FITSBeamSourceConfig:
        if self.normalization == "uvbeam_peak_common_v1":
            return self
        if self.file_normalization != "peak":
            raise ValueError(
                f"file_normalization: {self.file_normalization!r} is accepted only with "
                "normalization: 'uvbeam_peak_common_v1'; the scalar 'peak' "
                "subset reads an already peak-normalized file unchanged."
            )
        if self.zenith_row_tolerance is not None:
            raise ValueError(
                "zenith_row_tolerance is accepted only with normalization: "
                "'uvbeam_peak_common_v1'; the scalar 'peak' subset has no "
                "de-spun zenith predicate."
            )
        return self


class FITSBeamAssignmentConfig(_BeamInputModel, frozen=True):
    """One authored tagged antenna-to-FITS assignment."""

    antenna: AntennaReference
    beam: FITSBeamSourceConfig

    @field_validator("antenna")
    @classmethod
    def require_exact_antenna_reference(
        cls, value: AntennaReference
    ) -> AntennaReference:
        if type(value) not in (AntennaNumberReference, AntennaNameReference):
            raise ValueError("antenna must be an exact AntennaReference model")
        return value


class AnalyticBeamChoiceConfig(_BeamInputModel, frozen=True):
    """An analytic choice inside a mixed assignment list."""

    kind: Literal["analytic"] = "analytic"


MixedBeamChoiceConfig = Annotated[
    AnalyticBeamChoiceConfig | FITSBeamSourceConfig,
    Field(discriminator="kind"),
]


class MixedBeamAssignmentConfig(_BeamInputModel, frozen=True):
    """One authored tagged antenna choice in mixed mode."""

    antenna: AntennaReference
    beam: MixedBeamChoiceConfig

    @field_validator("antenna")
    @classmethod
    def require_exact_antenna_reference(
        cls, value: AntennaReference
    ) -> AntennaReference:
        if type(value) not in (AntennaNumberReference, AntennaNameReference):
            raise ValueError("antenna must be an exact AntennaReference model")
        return value


_StrictFiniteAzimuthDeg = Annotated[
    float,
    Field(strict=True, ge=-180.0, le=180.0, allow_inf_nan=False),
]
_StrictFiniteElevationDeg = Annotated[
    float,
    Field(strict=True, ge=-90.0, le=90.0, allow_inf_nan=False),
]


_StrictFiniteHourAngleDeg = Annotated[
    float,
    Field(strict=True, ge=-180.0, le=180.0, allow_inf_nan=False),
]
_StrictFiniteDeclinationOffsetDeg = Annotated[
    float,
    Field(strict=True, ge=-180.0, le=180.0, allow_inf_nan=False),
]

#: The two named pointing-offset forms.
PointingOffsetForm = Literal["azimuth_tilt", "hour_angle_declination"]

_FORM_FIELDS: dict[str, tuple[str, str]] = {
    "azimuth_tilt": ("azimuth_offset_deg", "elevation_offset_deg"),
    "hour_angle_declination": ("hour_angle_offset_deg", "declination_offset_deg"),
}


def _require_fields_of_the_stated_form(offset: Any) -> None:
    """Reject an angle field that belongs to the other pointing-offset form."""
    own = _FORM_FIELDS[offset.form]
    foreign = [
        name
        for form, names in _FORM_FIELDS.items()
        if form != offset.form
        for name in names
        if getattr(offset, name) is not None
    ]
    if foreign:
        raise ValueError(
            f"pointing offset form {offset.form!r} takes {own[0]} and "
            f"{own[1]}; remove {', '.join(foreign)}."
        )


def _stated_angles_deg(offset: Any) -> tuple[float, float]:
    """The two authored angles of the stated form, zero when omitted."""
    first, second = _FORM_FIELDS[offset.form]
    first_value: float | None = getattr(offset, first)
    second_value: float | None = getattr(offset, second)
    return (
        0.0 if first_value is None else first_value,
        0.0 if second_value is None else second_value,
    )


class PointingOffsetConfig(_BeamInputModel, frozen=True):
    """The array-wide default deterministic pointing offset, in a named form.

    ``form`` is required: it states how the two angles are meant, so nothing
    is guessed.

    ``azimuth_tilt`` (every mount)
        ``azimuth_offset_deg`` turns the dish about the local vertical, North
        through East; ``elevation_offset_deg`` then tilts the boresight that
        far away from the zenith.  The boresight lands at topocentric azimuth
        ``azimuth_offset_deg`` and zenith angle ``elevation_offset_deg``, so the
        peak moves by exactly that great-circle angle and a pure azimuth offset
        moves it not at all.  On an equatorial mount the boresight is converted
        to hour angle and declination and the dish is turned by its own axes.
    ``hour_angle_declination`` (equatorial mounts only)
        ``hour_angle_offset_deg`` turns the dish about its polar axis, west
        positive; ``declination_offset_deg`` tilts it about its declination
        axis, toward the celestial pole positive.  The boresight lands at hour
        angle ``hour_angle_offset_deg`` and declination
        ``latitude + declination_offset_deg``.

    A field of the other form is rejected.  An omitted angle of the stated form
    is zero.
    """

    form: PointingOffsetForm
    azimuth_offset_deg: _StrictFiniteAzimuthDeg | None = None
    elevation_offset_deg: _StrictFiniteElevationDeg | None = None
    hour_angle_offset_deg: _StrictFiniteHourAngleDeg | None = None
    declination_offset_deg: _StrictFiniteDeclinationOffsetDeg | None = None

    @model_validator(mode="after")
    def require_fields_of_the_stated_form(self) -> PointingOffsetConfig:
        _require_fields_of_the_stated_form(self)
        return self

    @property
    def angles_deg(self) -> tuple[float, float]:
        """The two authored angles of the stated form, zero when omitted."""
        return _stated_angles_deg(self)


class AntennaPointingOffsetConfig(_BeamInputModel, frozen=True):
    """One authored per-antenna pointing override, in a named form.

    The form and its fields are those of :class:`PointingOffsetConfig`.  An
    entry whose two angles are both zero is the explicit way to say that this
    antenna is perfectly pointed while the array-wide default is not.
    """

    antenna: AntennaReference
    form: PointingOffsetForm
    azimuth_offset_deg: _StrictFiniteAzimuthDeg | None = None
    elevation_offset_deg: _StrictFiniteElevationDeg | None = None
    hour_angle_offset_deg: _StrictFiniteHourAngleDeg | None = None
    declination_offset_deg: _StrictFiniteDeclinationOffsetDeg | None = None

    @field_validator("antenna")
    @classmethod
    def require_exact_antenna_reference(
        cls, value: AntennaReference
    ) -> AntennaReference:
        if type(value) not in (AntennaNumberReference, AntennaNameReference):
            raise ValueError("antenna must be an exact AntennaReference model")
        return value

    @model_validator(mode="after")
    def require_fields_of_the_stated_form(self) -> AntennaPointingOffsetConfig:
        _require_fields_of_the_stated_form(self)
        return self

    @property
    def angles_deg(self) -> tuple[float, float]:
        """The two authored angles of the stated form, zero when omitted."""
        return _stated_angles_deg(self)


class BeamPointingConfig(_BeamInputModel, frozen=True):
    """The optional ``beams.pointing`` block."""

    default: PointingOffsetConfig | None = None
    per_antenna: tuple[AntennaPointingOffsetConfig, ...] = ()

    @model_validator(mode="after")
    def require_a_non_zero_offset(self) -> BeamPointingConfig:
        authored: list[float] = []
        if self.default is not None:
            authored.extend(self.default.angles_deg)
        for entry in self.per_antenna:
            authored.extend(entry.angles_deg)
        if not any(value != 0.0 for value in authored):
            raise ValueError(
                "beams.pointing: every authored offset is zero, so the block has "
                "no effect; remove it, or give at least one antenna a non-zero "
                "offset."
            )
        return self


class RuzeErrorBeamDiagnosticConfig(_BeamInputModel, frozen=True):
    """One authored ``error_beam_diagnostic`` declaration.

    The literal ``gaussian_covariance_power`` names a real, zero-mean, jointly Gaussian,
    second-order stationary aperture-equivalent surface-error field with
    ``rho_h(Delta) = exp[-(|Delta|/L)^2]``, so ``correlation_length_m`` is that
    field's one-over-e correlation length ``L``.  It declares an
    *ensemble-power* diagnostic and never a deterministic error-beam voltage.
    """

    kind: Literal["gaussian_covariance_power"]
    correlation_length_m: _Stage1Float


class SurfaceErrorConfig(_BeamInputModel, frozen=True):
    """The array-wide default Ruze random-surface RMS error."""

    rms_surface_error_m: _StrictNonNegativeFiniteFloat = 0.0
    error_beam_diagnostic: RuzeErrorBeamDiagnosticConfig | None = None


class AntennaSurfaceErrorConfig(_BeamInputModel, frozen=True):
    """One authored per-antenna surface-error override."""

    antenna: AntennaReference
    rms_surface_error_m: _StrictNonNegativeFiniteFloat = 0.0
    error_beam_diagnostic: RuzeErrorBeamDiagnosticConfig | None = None

    @field_validator("antenna")
    @classmethod
    def require_exact_antenna_reference(
        cls, value: AntennaReference
    ) -> AntennaReference:
        if type(value) not in (AntennaNumberReference, AntennaNameReference):
            raise ValueError("antenna must be an exact AntennaReference model")
        return value


class BeamSurfaceErrorConfig(_BeamInputModel, frozen=True):
    """The optional ``beams.surface_error`` block."""

    default: SurfaceErrorConfig | None = None
    per_antenna: tuple[AntennaSurfaceErrorConfig, ...] = ()

    @model_validator(mode="after")
    def require_a_non_zero_surface_error(self) -> BeamSurfaceErrorConfig:
        authored: list[float] = []
        if self.default is not None:
            authored.append(self.default.rms_surface_error_m)
        authored.extend(entry.rms_surface_error_m for entry in self.per_antenna)
        if not any(value != 0.0 for value in authored):
            raise ValueError(
                "beams.surface_error: every authored surface error is zero, so "
                "the block has no effect; remove it, or give at least one "
                "antenna a positive rms_surface_error_m."
            )
        return self


class SquintRecordConfig(_BeamInputModel, frozen=True):
    """One complete authored native-feed squint record.

    The nominal pointing is the midpoint of the two native feeds, so
    ``per_feed_offset_deg_at_reference`` is the displacement of **one** hand and
    the total feed-to-feed separation is twice it.  The mechanical position
    angle describes the physical off-axis feed location, measured North through
    East in the dish body frame (for a Nasmyth mount, at zero elevation); it is
    not the electrical ``receptors.*.feed_rotation_deg`` used to build ``C``.

    ``convention`` names the effect and must match the feed pair:
    ``cotton_uson_exact_v1`` for circular feeds (``r``/``l``; the Uson-Cotton
    beam squint, Stokes I into V) and ``differential_pointing_exact_v1`` for
    linear feeds (``x``/``y``; the X and Y beams pointed apart, Stokes I into
    Q and no V -- this project's model, not a published law).  Both use the
    exact frequency law ``delta(nu) = asin[(nu_ref / nu) sin delta_ref]``; the
    small-angle ``1/nu`` limit is documentation, not the production law.
    """

    convention: Literal["cotton_uson_exact_v1", "differential_pointing_exact_v1"]
    reference_frequency_hz: _Stage1Float
    per_feed_offset_deg_at_reference: _Stage1Float
    mechanical_feed_position_angle_deg: _Stage1Float
    positive_native_feed: Literal["x", "y", "r", "l"]


class AntennaSquintConfig(_BeamInputModel, frozen=True):
    """One authored per-antenna squint record.

    A per-antenna record carries exactly ``antenna`` plus one
    complete squint record's five fields.  There is no suppression form in v1 --
    an array in which some antennas must not squint is authored with no
    ``default`` and one record per squinting antenna.
    """

    antenna: AntennaReference
    convention: Literal["cotton_uson_exact_v1", "differential_pointing_exact_v1"]
    reference_frequency_hz: _Stage1Float
    per_feed_offset_deg_at_reference: _Stage1Float
    mechanical_feed_position_angle_deg: _Stage1Float
    positive_native_feed: Literal["x", "y", "r", "l"]

    @field_validator("antenna")
    @classmethod
    def require_exact_antenna_reference(
        cls, value: AntennaReference
    ) -> AntennaReference:
        if type(value) not in (AntennaNumberReference, AntennaNameReference):
            raise ValueError("antenna must be an exact AntennaReference model")
        return value


class BeamSquintConfig(_BeamInputModel, frozen=True):
    """The optional ``beams.squint`` block.

    Exactly two fields.  A block carrying neither a ``default`` nor any
    ``per_antenna`` record is an exact identity and is rejected as a
    ``ConfigSemanticError`` with the frozen ``beam.squint.identity_block`` code,
    not here: the identity, value-domain, and unsupported-family rules are
    document-level checks with frozen paths and messages.
    """

    default: SquintRecordConfig | None = None
    per_antenna: tuple[AntennaSquintConfig, ...] = ()


class SupportLegConfig(_BeamInputModel, frozen=True):
    """One authored support leg.

    A leg is the closed radial strip of physical width ``width_m``
    running from the edge of the central shadow to the ideal pupil edge, centred
    on its mechanical position angle measured North through East.  It is one
    *outward half-strip*, so a structure on both sides of the dish is authored
    as two records separated by 180 degrees.
    """

    position_angle_deg: _Stage1Float
    width_m: _Stage1Float


class ApertureBlockageConfig(_BeamInputModel, frozen=True):
    """The authored ``beams.aperture_physics.blockage`` child."""

    central_diameter_ratio: _Stage1Float
    support_legs: tuple[SupportLegConfig, ...] = ()


class ZernikeModeConfig(_BeamInputModel, frozen=True):
    """One authored real unit-RMS disk Zernike mode.

    Exactly three keys.  ``n`` and ``m`` are exact Python integers, never
    booleans and never a Noll or OSA single index, and the coefficient is signed
    aperture-equivalent reflector surface-height error in metres -- one half of
    the reflected optical-path difference (R. J. Noll, JOSA 66, 207 (1976), DOI
    10.1364/JOSA.66.000207).
    """

    n: _StrictExactInt
    m: _StrictExactInt
    surface_height_coefficient_m: _Stage1Float


class ZernikeSurfaceConfig(_BeamInputModel, frozen=True):
    """The authored ``beams.aperture_physics.zernike_surface`` child."""

    convention: Literal["radiosim.real_unit_rms_disk_surface_height.v1"]
    modes: tuple[ZernikeModeConfig, ...] = Field(min_length=1)


class AperturePhysicsConfig(_BeamInputModel, frozen=True):
    """The authored array-wide ``beams.aperture_physics`` block.

    The normalization literal is fixed: ``N_0`` is always the
    unmodified ideal-aperture integral, it is not recomputed after masking, and
    the modified beam is never re-peak-normalized, so blockage and aberration
    loss occur exactly once in ``E``.
    """

    normalization: Literal["unmodified_ideal_aperture_v1"]
    blockage: ApertureBlockageConfig | None = None
    zernike_surface: ZernikeSurfaceConfig | None = None


class AnalyticBeamsConfig(_BeamInputModel, frozen=True):
    """One shared analytic model."""

    mode: Literal["analytic"] = "analytic"
    model: AnalyticBeamModelConfig = Field(
        default_factory=CircularApertureBeamModelConfig
    )
    pointing: BeamPointingConfig | None = None
    surface_error: BeamSurfaceErrorConfig | None = None
    aperture_physics: AperturePhysicsConfig | None = None
    squint: BeamSquintConfig | None = None


class SharedFITSBeamsConfig(_BeamInputModel, frozen=True):
    """One shared FITS source."""

    mode: Literal["shared_fits"] = "shared_fits"
    beam: FITSBeamSourceConfig
    pointing: BeamPointingConfig | None = None
    surface_error: BeamSurfaceErrorConfig | None = None
    aperture_physics: AperturePhysicsConfig | None = None
    squint: BeamSquintConfig | None = None


class PerAntennaFITSBeamsConfig(_BeamInputModel, frozen=True):
    """An ordered nonempty list of authored FITS assignments."""

    mode: Literal["per_antenna_fits"] = "per_antenna_fits"
    assignments: tuple[FITSBeamAssignmentConfig, ...] = Field(min_length=1)
    pointing: BeamPointingConfig | None = None
    surface_error: BeamSurfaceErrorConfig | None = None
    aperture_physics: AperturePhysicsConfig | None = None
    squint: BeamSquintConfig | None = None


class MixedBeamsConfig(_BeamInputModel, frozen=True):
    """One analytic model plus ordered per-antenna analytic/FITS choices."""

    mode: Literal["mixed"] = "mixed"
    analytic_model: AnalyticBeamModelConfig = Field(
        default_factory=CircularApertureBeamModelConfig
    )
    assignments: tuple[MixedBeamAssignmentConfig, ...] = Field(min_length=1)
    pointing: BeamPointingConfig | None = None
    surface_error: BeamSurfaceErrorConfig | None = None
    aperture_physics: AperturePhysicsConfig | None = None
    squint: BeamSquintConfig | None = None


BeamsConfig = Annotated[
    AnalyticBeamsConfig
    | SharedFITSBeamsConfig
    | PerAntennaFITSBeamsConfig
    | MixedBeamsConfig,
    Field(discriminator="mode"),
]


__all__ = [
    "PointingOffsetForm",
    "AnalyticBeamChoiceConfig",
    "AntennaPointingOffsetConfig",
    "AntennaSquintConfig",
    "AntennaSurfaceErrorConfig",
    "ApertureBlockageConfig",
    "AperturePhysicsConfig",
    "RuzeErrorBeamDiagnosticConfig",
    "SupportLegConfig",
    "ZernikeModeConfig",
    "ZernikeSurfaceConfig",
    "BeamPointingConfig",
    "BeamSquintConfig",
    "BeamSurfaceErrorConfig",
    "PointingOffsetConfig",
    "SquintRecordConfig",
    "SurfaceErrorConfig",
    "AnalyticBeamModelConfig",
    "AnalyticBeamsConfig",
    "AnalyticalIlluminationBeamModelConfig",
    "BeamsConfig",
    "CassegrainReflectorConfig",
    "CircularApertureBeamModelConfig",
    "CorrugatedHornIlluminationConfig",
    "CosineTaperConfig",
    "DerivedGaussianTaperConfig",
    "DerivedParabolicSquaredTaperConfig",
    "DerivedParabolicTaperConfig",
    "DipoleGroundPlaneIlluminationConfig",
    "DirectTaperConfig",
    "EllipticalApertureBeamModelConfig",
    "FITSBeamAssignmentConfig",
    "FITSBeamSourceConfig",
    "FeedDerivedTaperConfig",
    "GaussianTaperConfig",
    "IlluminationConfig",
    "IlluminationPatternConfig",
    "MixedBeamAssignmentConfig",
    "MixedBeamChoiceConfig",
    "MixedBeamsConfig",
    "NumericalIlluminationBeamModelConfig",
    "CompensationConfig",
    "ConicSurfacesConfig",
    "CosinePowerFeedConfig",
    "GaussianFeedConfig",
    "MizuguchiDragoneClaimConfig",
    "NoCompensationClaimConfig",
    "OffsetDualReflectorBeamModelConfig",
    "OpticsFeedConfig",
    "ShapingConfig",
    "UniformApertureConfig",
    "UniformGaussianApertureConfig",
    "OffsetReflectorConfig",
    "OffsetReflectorConvention",
    "OpenWaveguideIlluminationConfig",
    "ParabolicSquaredTaperConfig",
    "ParabolicTaperConfig",
    "PerAntennaFITSBeamsConfig",
    "PrimeFocusReflectorConfig",
    "RectangularApertureBeamModelConfig",
    "ReflectorConfig",
    "SharedFITSBeamsConfig",
    "ShortDipoleBeamModelConfig",
    "UniformTaperConfig",
]
