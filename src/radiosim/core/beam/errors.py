"""Public beam error hierarchy for canonical beam processing."""


class BeamError(RuntimeError):
    """Base class for beam assignment, loading, and evaluation failures."""


class BeamAssignmentError(BeamError):
    """Base class for canonical beam-assignment failures."""


class UnknownBeamAntennaError(BeamAssignmentError):
    """An authored assignment does not match a canonical antenna."""


class DuplicateBeamAssignmentError(BeamAssignmentError):
    """Two authored entries resolve to the same canonical antenna."""


class IncompleteBeamAssignmentError(BeamAssignmentError):
    """Explicit assignments do not cover every canonical antenna."""


class InconsistentBeamAssignmentError(BeamAssignmentError):
    """Resolved assignment state and a later runtime lookup disagree."""


class InvalidBeamGeometryError(BeamAssignmentError):
    """Resolved beam geometry is not physically representable on an antenna.

    The leg-wider-than-resolved-diameter rejection belongs to beam-assignment
    resolution rather than to document validation, because per-antenna diameters exist only
    after instrument resolution. The failure is therefore a typed beam error
    carrying no ``ConfigIssue`` code.
    """


class FullEfieldMountError(BeamAssignmentError):
    """A full-efield beam is assigned to an antenna whose mount is not fixed.

    A ``uvbeam_peak_common_v1`` file declares ``mount_type: fixed`` and its
    composed ``E`` already carries the whole sky-to-beam-frame rotation of a
    ground-fixed antenna. An instrument antenna resolved as ``alt-az``, a
    Nasmyth variant, or ``equatorial`` contradicts that declaration, and for
    the rotating mounts the required ``P`` term would apply the field rotation
    a second time. The rejection needs the resolved instrument, so it belongs
    to beam-assignment resolution and carries no ``ConfigIssue`` code.
    """


class UnsupportedBeamMountError(BeamAssignmentError):
    """An antenna's mount type has no body-frame definition.

    The body frame is defined for ``alt-az``, both Nasmyth variants, ``fixed``
    and ``equatorial`` (:mod:`radiosim.core.beam.body_frame`); an unspecified
    mount is ``fixed``.
    """


class PointingFormMountError(BeamAssignmentError):
    """A pointing offset is written in a form its antenna's mount does not have.

    ``hour_angle_declination`` names an equatorial mount's two axes and is
    accepted only for ``mount_type: equatorial``; ``azimuth_tilt`` is accepted
    for every mount.
    """


class BeamLoadError(BeamError):
    """Base class for beam dependency, file, and load-validation failures."""


class BeamDependencyError(BeamLoadError):
    """A dependency required to load a beam is unavailable."""


class BeamFileReadError(BeamLoadError):
    """A beam file cannot be read as required."""


class BeamFileChangedError(BeamLoadError):
    """A beam file changed during an atomic load."""


class UnsupportedBeamMetadataError(BeamLoadError):
    """Base class for unsupported BeamFITS metadata."""


class UnsupportedBeamTypeError(UnsupportedBeamMetadataError):
    """The beam or antenna type is unsupported."""


class UnsupportedBeamFeedError(UnsupportedBeamMetadataError):
    """The beam feed, order, orientation, or mount is unsupported."""


class UnsupportedBeamBasisError(UnsupportedBeamMetadataError):
    """The beam basis or Jones structure is unsupported."""


class UnsupportedBeamCoordinateError(UnsupportedBeamMetadataError):
    """The beam coordinate system or native grid is unsupported."""


class BeamNormalizationError(BeamLoadError):
    """Beam normalization does not satisfy the accepted contract."""


class BeamTimeConventionError(BeamLoadError):
    """A BeamFITS file's samples and the stated ``time_convention`` do not fit.

    Raised when a file has complex samples and its block states no
    ``time_convention``, because the file does not say whether its phases are
    ``exp(+i omega t)`` or ``exp(-i omega t)`` phasors, and when the samples are
    all real and the block states one, because it would never be read.
    """


class UnsupportedBeamPrecisionError(BeamLoadError):
    """The requested precision exceeds accepted beam information width."""


class BeamSamplingDerivationError(BeamLoadError):
    """A beam sampling requirement cannot be derived."""


class SquintFrequencyDomainError(BeamLoadError):
    """A squint displacement is undefined at an observation frequency.

    The exact Cotton/Uson law ``delta(nu) = asin[(nu_ref / nu) sin delta_ref]`` has a real
    solution only while the arcsine argument stays inside ``[-1, 1]``.  The
    setup preflight rejects an out-of-domain observation channel; it never
    clips, because a clipped displacement would silently report a different
    telescope.
    """


class SquintReceptorBasisError(BeamLoadError):
    """A squint feed label does not belong to the resolved receptor basis.

    ``x``/``y`` require the ``linear`` basis and ``r``/``l`` require the ``circular`` basis.
    The check belongs to beam-system load rather than document validation
    because per-antenna receptor bases exist only after receptor resolution.
    """


class OffsetReflectorError(BeamLoadError):
    """An offset-reflector block cannot be honoured on an antenna.

    Raised at beam-system load when the geometry leaves the closed form's
    validity range on the antenna's resolved diameter, when the squint sine
    leaves ``[-1, 1]`` at an observation frequency, or when the antenna also
    carries ``beams.squint`` (the same mechanism authored twice).  Each needs
    resolved per-antenna state, so none is a document-level check.
    """


class DualReflectorError(BeamLoadError):
    """An ``offset_dual_reflector`` beam cannot be honoured on an antenna.

    Raised at beam-system load when the document claims the Mizuguchi-Dragone
    condition and the angles do not meet it, when the subreflector or the feed
    stands in front of the main aperture, when a ray of the feed cone misses the
    optics, when a shaping prescription has no surface pair within tolerance, or
    when the antenna also carries ``beams.squint``.  Each needs the resolved
    antenna diameter, so none is a document-level check.
    """


class BeamEvaluationError(BeamError):
    """Base class for beam evaluation failures."""


class BeamFrequencyDomainError(BeamEvaluationError):
    """A requested frequency is outside the beam domain."""


class BeamAngularDomainError(BeamEvaluationError):
    """A requested direction is outside the beam domain."""


class NonFiniteBeamResponseError(BeamEvaluationError):
    """A native or evaluated beam response is non-finite."""


class BeamDisplayNormalizationError(BeamEvaluationError):
    """A display beam cannot be normalized over its requested domain."""


__all__ = [
    "BeamError",
    "BeamAssignmentError",
    "UnknownBeamAntennaError",
    "DuplicateBeamAssignmentError",
    "IncompleteBeamAssignmentError",
    "InconsistentBeamAssignmentError",
    "InvalidBeamGeometryError",
    "FullEfieldMountError",
    "PointingFormMountError",
    "UnsupportedBeamMountError",
    "BeamLoadError",
    "BeamDependencyError",
    "BeamFileReadError",
    "BeamFileChangedError",
    "UnsupportedBeamMetadataError",
    "UnsupportedBeamTypeError",
    "UnsupportedBeamFeedError",
    "UnsupportedBeamBasisError",
    "UnsupportedBeamCoordinateError",
    "BeamNormalizationError",
    "BeamTimeConventionError",
    "UnsupportedBeamPrecisionError",
    "BeamSamplingDerivationError",
    "SquintFrequencyDomainError",
    "SquintReceptorBasisError",
    "DualReflectorError",
    "OffsetReflectorError",
    "BeamEvaluationError",
    "BeamFrequencyDomainError",
    "BeamAngularDomainError",
    "NonFiniteBeamResponseError",
    "BeamDisplayNormalizationError",
]
