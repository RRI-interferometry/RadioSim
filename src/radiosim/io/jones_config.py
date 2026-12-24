"""Strict, frozen ``jones:`` configuration input models.

The ``jones:`` section is a top-level section on
:class:`~radiosim.io.config.RadioSimConfig`, placed in its own module and
imported into ``io/config.py`` -- the same placement ``receptors:`` uses
(``io/receptor_config.py``).

Three properties the section must have, and how each is obtained here
--------------------------------------------------------------------
1. **Every optional term is absent by default.**  Each field defaults to
   ``None`` and an absent term is not in the optional Jones chain.  Omitting
   ``jones:`` therefore selects the current empty optional-term inventory; the
   always-present beam, receptor, reporting-basis, and geometric factors still
   apply.  In particular, this is not a promise of bit identity with the
   earlier receptor convention.
2. **A present term must do something.**  There is no ``enabled: false``:
   configuring a term whose resolved parameters make it exactly ``I2`` is
   rejected, because a term that cannot change the visibilities is
   indistinguishable from no term.  That check needs *resolved* values, so it lives in
   :func:`~radiosim.core.jones_terms.resolve_jones_terms` and not here.
3. **Unknown input is rejected, not ignored.**  Every model is a
   :class:`~radiosim.io.model_base.StrictFrozenModel`: extra keys forbidden,
   instances frozen.  Model variants are discriminated unions on ``kind``, so an
   unknown ``kind`` is rejected by Pydantic itself rather than by a hand-written
   branch that a later variant could forget to update.

Which terms are here
--------------------
All eleven: ``G``, ``B``, ``Rc``, ``Kd``, ``X``, ``D``, ``P``, ``T`` and ``Z``,
the per-antenna chain, plus ``M`` and ``Q``, the two baseline-dependent Hadamard
terms, implemented together with their physics.  Every letter this schema
accepts names a term that runs: a field for a term whose evaluation raised would
be a configuration surface that cannot be honoured.

Units and complex numbers
----------------------------------------
Every angle field carries ``_rad`` or ``_deg``, every frequency ``_hz``; no unit
is implicit.  A complex number is a two-element ``[re, im]`` sequence, never a
Python complex literal and never a string, so the YAML stays round-trippable.  A
field that accepts a complex value also accepts a bare real number, which is
what ``coefficients: [1.0, 0.0, -0.05]`` is.

The one departure from the ``_s`` suffix rule is deliberate: the gain time model is parameterized
in **hours** (``rate_per_hour``, ``period_hours``), because an observation is hours long and
a per-second drift rate would be written as ``2.8e-6`` in every real
configuration.

The value convention
--------------------
A complex number typed into ``G``, ``B``, ``X``, ``D`` or ``M`` has a sign
convention, and the two visibility domains RadioSim's users bring values from
are complex conjugates of each other.  ``jones.value_convention`` names the one
the document's values are written in:

``casa_disk``
    RadioSim's internal convention, which is also what CASA reads from the
    Measurement Set and UVFITS files RadioSim writes.  Values are used as typed.
``pyuvdata``
    The convention of a pyuvdata ``UVData`` object, a UVH5 file and hera_sim,
    which hold the complex conjugate of the internal visibilities.
    :meth:`JonesConfig.in_internal_convention` conjugates every complex ``G``,
    ``B``, ``D`` and ``M`` value and negates every ``X`` phase before any
    matrix is built.

The field has no default.  It is required exactly when a block carries a value
whose meaning the convention changes (:attr:`JonesConfig.complex_valued_terms`
lists the rule term by term), and it is rejected when no block does, because a
setting that cannot change the run is a configuration surface that cannot be
honoured.  Delays in seconds (``Kd.delay_s``, ``X.delay_s``,
``Rc.cable_delay_s``) and every ``Rc``, ``P``, ``T``, ``Z`` and ``Q`` value are
read in the internal convention under either setting.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Self, TypeAlias, cast, get_args

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from radiosim.io.model_base import StrictFrozenModel

__all__ = [
    "BandpassOverrideConfig",
    "BandpassPolynomialModel",
    "BandpassTabulatedModel",
    "BandpassTermConfig",
    "BaselineErrorOverrideConfig",
    "BaselineErrorTermConfig",
    "CableReflectionOverrideConfig",
    "CableReflectionTermConfig",
    "ComplexInput",
    "ComplexMatrix2x2",
    "ConstantTecModel",
    "CrosshandOverrideConfig",
    "CrosshandTermConfig",
    "BandpassScatterConfig",
    "DelayOverrideConfig",
    "DelayScatterConfig",
    "DelayTermConfig",
    "DiffractiveScaleStrength",
    "DifferentialTecStrength",
    "EastNorthScreenVelocity",
    "ExplicitFeedLeakage",
    "ExplicitLeakageModel",
    "ExplicitZenithDelay",
    "FrequencyPolynomialFeedLeakage",
    "FrequencyPolynomialLeakageModel",
    "FriedLengthStrength",
    "FrozenFlowDriftConfig",
    "GainFluctuationConfig",
    "GainOverrideConfig",
    "GainScatterConfig",
    "GainTableConfig",
    "GainTermConfig",
    "GainTimeModelConfig",
    "GradientTecModel",
    "IXRFeedLeakage",
    "IXRLeakageModel",
    "IonexTecModel",
    "FaradayFromTecConfig",
    "IonosphereSharedGeometryTolerance",
    "IonosphereTermConfig",
    "IonosphericFaradayConfig",
    "IonosphericFaradayOverrideConfig",
    "ItuRP676OpacityConfig",
    "JONES_TERM_LETTERS",
    "JONES_VALUE_CONVENTIONS",
    "JonesConfig",
    "JonesValueConvention",
    "KolmogorovOuterScale",
    "LeakageOverrideConfig",
    "LeakageTermConfig",
    "LinearDriftTimeModel",
    "ModifiedSingleLayerSlantMapping",
    "OuterScaleConfig",
    "PerChannelOpacityConfig",
    "SaastamoinenZenithDelay",
    "ScreenVelocityConfig",
    "SinusoidalTimeModel",
    "SlantMappingConfig",
    "SmearingTermConfig",
    "SpeedAzimuthScreenVelocity",
    "StaticTimeModel",
    "SurfaceMeteorologyConfig",
    "ThinShellSlantMapping",
    "TroposphereSharedGeometryTolerance",
    "TroposphereTermConfig",
    "TroposphericOpacityConfig",
    "TurbulenceStrengthConfig",
    "TurbulentTecModel",
    "VALUE_CONVENTION_TERMS",
    "VonKarmanOuterScale",
    "as_complex",
]

_StrictFiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]
_StrictPositiveFloat = Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0.0)]
_StrictNonNegativeFloat = Annotated[
    float, Field(strict=True, allow_inf_nan=False, ge=0.0)
]
#: A draw seed: required wherever a block draws, non-negative and below 2**63
#: so every file format and JSON reader carries it exactly (the noise rule).
_Seed = Annotated[int, Field(strict=True, ge=0, lt=2**63)]
#: A gain's fractional amplitude error: ``1 + a`` is the amplitude, so ``a``
#: must exceed ``-1``.  ``-1`` is a dead antenna and below it a sign, which is
#: a phase of ``pi`` and belongs in ``phase_error_rad``.
_GainAmplitudeError = Annotated[float, Field(strict=True, allow_inf_nan=False, gt=-1.0)]


def _omit_absent(data: Any, model: object, names: tuple[str, ...]) -> Any:
    """Drop each field in ``names`` that is ``None`` from one dumped model.

    The stochastic, per-antenna-time and table fields arrived after the blocks
    they live in, so a block written without them must dump exactly as it did
    before they existed: its term snapshot is part of ``jones_sha256`` and the
    document dump is part of ``provenance_sha256``.
    """
    if isinstance(data, dict):
        mapping = cast(dict[str, Any], data)
        for name in names:
            if getattr(model, name) is None:
                mapping.pop(name, None)
        return mapping
    return data


#: A complex configuration value: ``[re, im]``, or a bare real number.
ComplexInput: TypeAlias = (
    tuple[_StrictFiniteFloat, _StrictFiniteFloat] | _StrictFiniteFloat
)

#: A ``2x2`` complex configuration value, row by row: the shape ``M``'s
#: per-baseline error takes.  Written as nested fixed-length tuples rather than
#: as a free sequence so that a mis-shaped matrix is a parse error naming the
#: position, not a runtime surprise.
ComplexMatrix2x2: TypeAlias = tuple[
    tuple[ComplexInput, ComplexInput],
    tuple[ComplexInput, ComplexInput],
]

#: The term letters this schema accepts: the eight configurable chain letters
#: in canonical chain order, then the two baseline-dependent ones.  Every letter
#: here names a term whose physics exists.  ``P`` is not one of them: the
#: receptor-frame rotation is set by ``receptors.frame`` and built by the solver.
JONES_TERM_LETTERS: tuple[str, ...] = (
    "G",
    "B",
    "Rc",
    "Kd",
    "X",
    "D",
    "T",
    "Z",
    "M",
    "Q",
)


#: The accepted values of ``jones.value_convention``.  See the module docstring.
JonesValueConvention: TypeAlias = Literal["casa_disk", "pyuvdata"]
JONES_VALUE_CONVENTIONS: tuple[str, ...] = ("casa_disk", "pyuvdata")

#: The term letters whose typed values ``jones.value_convention`` governs, in
#: canonical chain order and then the baseline term.
VALUE_CONVENTION_TERMS: tuple[str, ...] = ("G", "B", "X", "D", "M")


def as_complex(value: ComplexInput) -> complex:
    """Return one Python ``complex`` from a configured complex value.

    ``[re, im]`` becomes ``re + im j``; a bare real number becomes a real
    ``complex``.  The one conversion, so no consumer invents a second.
    """
    if isinstance(value, (int, float)):
        return complex(float(value), 0.0)
    real, imaginary = value
    return complex(float(real), float(imaginary))


def _has_imaginary_part(value: ComplexInput) -> bool:
    """Return whether one configured complex value has a non-zero imaginary part.

    ``-0.0`` compares equal to zero, so ``[1.0, -0.0]`` is a real value.
    """
    return as_complex(value).imag != 0.0


def _is_nonzero_phase(value: float | None) -> bool:
    """Return whether one configured phase is present and not zero."""
    return value is not None and value != 0.0


def _conjugate_value(value: ComplexInput) -> ComplexInput:
    """Return the complex conjugate of one configured value, in its written shape.

    A bare real number is returned unchanged, and a zero imaginary part stays
    ``+0.0``, so a real value converts to exactly what a user typing it in the
    other convention would have written.
    """
    if isinstance(value, (int, float)):
        return value
    real, imaginary = value
    return (real, -imaginary if imaginary != 0.0 else 0.0)


def _negate_phase(value: float) -> float:
    """Return ``-value``, keeping a zero phase ``+0.0``."""
    return -value if value != 0.0 else 0.0


# --------------------------------------------------------------------------- G


class StaticTimeModel(StrictFrozenModel, frozen=True):
    """``s(t) = 1``: the gain does not vary over the observation."""

    kind: Literal["constant"] = "constant"


class LinearDriftTimeModel(StrictFrozenModel, frozen=True):
    """``s(t) = 1 + rate * (t - t0)``, with ``t`` in hours from the first sample.

    Parameters
    ----------
    rate_per_hour
        Fractional gain drift per hour.  Positive rises, negative falls.
    """

    kind: Literal["linear_drift"]
    rate_per_hour: _StrictFiniteFloat


class SinusoidalTimeModel(StrictFrozenModel, frozen=True):
    """``s(t) = 1 + depth * sin(2 pi (t - t0) / period + phase)``.

    Parameters
    ----------
    depth
        Fractional peak amplitude of the oscillation.
    period_hours
        Oscillation period, in hours; must be positive.
    phase_rad
        Phase at the first time sample, in radians.
    """

    kind: Literal["sinusoidal"]
    depth: _StrictFiniteFloat
    period_hours: _StrictPositiveFloat
    phase_rad: _StrictFiniteFloat = 0.0


GainTimeModelConfig = Annotated[
    StaticTimeModel | LinearDriftTimeModel | SinusoidalTimeModel,
    Field(discriminator="kind"),
]


class GainScatterConfig(StrictFrozenModel, frozen=True):
    """Seeded static random gain errors, one draw per ``(antenna, feed)``.

    ``a_pf -> a_pf + amplitude_sigma * z_a`` and
    ``phi_pf -> phi_pf + phase_sigma_rad * z_phi``, with ``z_a`` and ``z_phi``
    independent standard normals drawn by counter from ``seed``, the antenna
    number and the feed (``radiosim.core.jones.draws``: term ``G``, stream 0,
    index 0, ``z0`` for the amplitude and ``z1`` for the phase).  The draws are
    made in RadioSim's internal value convention under either
    ``jones.value_convention``; a circular phase error has the same
    distribution in both.

    Parameters
    ----------
    seed
        Required, no default; written to provenance.
    amplitude_sigma
        Standard deviation of the fractional amplitude error.
    phase_sigma_rad
        Standard deviation of the phase error, in radians.  At least one of the
        two must be positive: a scatter that cannot draw anything is refused.
    """

    seed: _Seed
    amplitude_sigma: _StrictNonNegativeFloat = 0.0
    phase_sigma_rad: _StrictNonNegativeFloat = 0.0

    @model_validator(mode="after")
    def require_a_variance(self) -> Self:
        if self.amplitude_sigma == 0.0 and self.phase_sigma_rad == 0.0:
            raise ValueError(
                "a scatter block with amplitude_sigma and phase_sigma_rad both "
                "zero draws nothing; remove it"
            )
        return self


class GainFluctuationConfig(StrictFrozenModel, frozen=True):
    """A seeded stochastic gain process with a stated correlation time.

    ``g_pf(t) -> g_pf(t) * (1 + amplitude_sigma * u_a,pf(t))
    * exp(i phase_sigma_rad * u_phi,pf(t))``, where ``u_a`` and ``u_phi`` are
    independent zero-mean unit-variance Gaussian processes of the named
    ``kind`` on absolute time (``radiosim.core.jones.draws.UnitProcess``: term
    ``G``, stream 1, lattice index as the draw index).

    Parameters
    ----------
    kind
        ``ornstein_uhlenbeck``: correlation ``exp(-|dt| / tau)``, exactly under
        ``sampling: exact``.
        ``squared_exponential``: stationary, correlation
        ``exp(-dt^2 / (2 tau^2))`` at every time and lag.
    sampling
        ``ornstein_uhlenbeck`` only, and required there.  ``slot_hold``: a
        piecewise-constant process, constant on each ``tau / 16`` cell of
        absolute time counted from MJD 0; not stationary, and its correlation
        is off by up to ``1 - exp(-1/16) = 0.061`` between samples that do not
        sit on cell boundaries.  ``exact``: a stationary OU process sampled
        exactly at every time (lattice nodes plus a dyadic OU bridge).  Both
        give identical values on a time-subset run.  Refused for
        ``squared_exponential``, which has no such choice.
    seed
        Required, no default; written to provenance.
    correlation_time_hours
        ``tau``, in hours (the unit of the gain time models).
    amplitude_sigma, phase_sigma_rad
        Marginal standard deviations; at least one must be positive.
    """

    kind: Literal["ornstein_uhlenbeck", "squared_exponential"]
    seed: _Seed
    correlation_time_hours: _StrictPositiveFloat
    sampling: Literal["slot_hold", "exact"] | None = None
    amplitude_sigma: _StrictNonNegativeFloat = 0.0
    phase_sigma_rad: _StrictNonNegativeFloat = 0.0

    @model_validator(mode="after")
    def require_a_variance(self) -> Self:
        if self.kind == "ornstein_uhlenbeck" and self.sampling is None:
            raise ValueError(
                "an ornstein_uhlenbeck fluctuation needs sampling: slot_hold "
                "(piecewise constant on tau/16 cells) or exact (stationary OU "
                "at every sample time)"
            )
        if self.kind == "squared_exponential" and self.sampling is not None:
            raise ValueError(
                "sampling applies to ornstein_uhlenbeck only; a "
                "squared_exponential process is exact at every time"
            )
        if self.amplitude_sigma == 0.0 and self.phase_sigma_rad == 0.0:
            raise ValueError(
                "a fluctuation block with amplitude_sigma and phase_sigma_rad "
                "both zero is a constant; remove it"
            )
        return self


class GainTableConfig(StrictFrozenModel, frozen=True):
    """Complex gains read from a file, multiplied into ``G``.

    Two formats:

    ``csv``
        Header exactly
        ``antenna_number,feed,time_mjd,frequency_hz,gain_real,gain_imag``.
        ``*`` in ``antenna_number`` is the default for every antenna the file
        does not list; ``*`` in ``time_mjd`` or ``frequency_hz`` is one value
        for every time or channel.  The rows of one ``(antenna, feed)`` form a
        full grid of its times by its frequencies.  Lines starting with ``#``
        and blank lines are skipped.  See ``docs/user_guide/jones_terms.rst``.
    ``uvcal``
        Anything ``pyuvdata.UVCal.read`` opens (calh5, calfits, ...), gain
        type only.  ``gain_convention`` is honoured (``divide`` is inverted)
        and the values are in pyuvdata's convention.

    Parameters
    ----------
    format
        ``csv`` or ``uvcal``.
    path
        The file, resolved against the document's directory.
    value_convention
        ``casa_disk`` or ``pyuvdata``: the convention the file's complex
        numbers are written in.  Required for ``csv``; refused for ``uvcal``,
        whose convention is pyuvdata's by definition.
    feed_jones
        ``uvcal`` only, and required there: the UVCal ``jones_array`` code
        that becomes feed 0 and the one that becomes feed 1 (for example
        ``[-5, -6]`` for ``xx``, ``yy``).
    time_interpolation, frequency_interpolation
        ``exact`` (a sample must equal a table node: frequencies to a relative
        ``1e-12``, times to ``1e-9`` day) or ``linear``.  Required exactly when
        the file gives explicit nodes on that axis, even a single node, and
        refused when the axis is ``*`` (or, for ``uvcal``, one solution whose
        ``time_range`` covers the run); resolution checks this against the
        file.  Nothing is ever extrapolated.
    complex_interpolation
        ``real_imaginary`` (interpolate the two parts) or ``amplitude_phase``
        (interpolate the modulus, and the phase along the shorter arc).
        Required exactly when an axis is ``linear``.
    unused_antennas
        Required, no default: what to do with an antenna the file lists but
        the run does not use.  ``ignore`` reads a whole-array calibration table
        for a subset run; ``refuse`` stops the run, as the noise receiver
        tables do, so a table written for another array is not applied by
        accident.  A ``*`` row is a default, not an antenna, and is never
        unused.
    """

    format: Literal["csv", "uvcal"]
    path: Path
    unused_antennas: Literal["ignore", "refuse"]
    value_convention: JonesValueConvention | None = None
    feed_jones: tuple[int, int] | None = None
    time_interpolation: Literal["exact", "linear"] | None = None
    frequency_interpolation: Literal["exact", "linear"] | None = None
    complex_interpolation: Literal["real_imaginary", "amplitude_phase"] | None = None

    @model_validator(mode="after")
    def require_format_fields(self) -> Self:
        if self.format == "csv":
            if self.value_convention is None:
                raise ValueError("a csv gain table needs value_convention")
            if self.feed_jones is not None:
                raise ValueError("feed_jones applies to a uvcal table only")
        else:
            if self.value_convention is not None:
                raise ValueError(
                    "a uvcal table is in pyuvdata's convention by definition; "
                    "remove value_convention"
                )
            if self.feed_jones is None:
                raise ValueError(
                    "a uvcal table needs feed_jones: the jones codes of feed 0 "
                    "and feed 1"
                )
            if self.feed_jones[0] == self.feed_jones[1]:
                raise ValueError("feed_jones must name two different jones codes")
        linear = "linear" in (self.time_interpolation, self.frequency_interpolation)
        if linear and self.complex_interpolation is None:
            raise ValueError(
                "complex_interpolation (real_imaginary or amplitude_phase) is "
                "required when an axis interpolates linearly"
            )
        if not linear and self.complex_interpolation is not None:
            raise ValueError(
                "complex_interpolation applies only when an axis interpolates linearly"
            )
        return self


class GainOverrideConfig(StrictFrozenModel, frozen=True):
    """One per-``(antenna, feed)`` gain override.

    Parameters
    ----------
    antenna
        The antenna **number** in the resolved instrument.  Not a tagged
        reference: every ``per_antenna`` entry is keyed by number, and
        the resolution step rejects a number the instrument does not have.
    feed
        ``0`` or ``1``, in the antenna's own receptor basis -- which is why the
        gain is defined per feed *index* and not per ``x``/``y``.
        The value is validated at resolution rather than here, so that the
        message names the term.
    amplitude_error, phase_error_rad
        Optional replacements for the array-wide defaults.  ``None`` keeps the
        default, so an override may change only one of the two.
    time_model
        Optional replacement for the array-wide ``time_model``, for this feed
        alone.  ``None`` keeps the array-wide model.
    """

    antenna: int
    feed: int
    amplitude_error: _GainAmplitudeError | None = None
    phase_error_rad: _StrictFiniteFloat | None = None
    time_model: GainTimeModelConfig | None = None

    @model_validator(mode="after")
    def require_override_content(self) -> Self:
        if (
            self.amplitude_error is None
            and self.phase_error_rad is None
            and self.time_model is None
        ):
            raise ValueError(
                "must set at least one of 'amplitude_error', 'phase_error_rad' "
                "or 'time_model'"
            )
        return self

    @model_serializer(mode="wrap")
    def omit_absent_time_model(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave an absent per-feed ``time_model`` out of every dump."""
        return _omit_absent(handler(self), self, ("time_model",))


class GainTermConfig(StrictFrozenModel, frozen=True):
    """The ``G`` term: complex electronic gain.

    ``g_pf(t) = (1 + a_pf) * exp(i phi_pf) * s_pf(t)``, times an optional
    elevation gain curve shared by both feeds.

    Parameters
    ----------
    amplitude_error
        The array-wide fractional amplitude error ``a``; must exceed ``-1``.
        Resolution also refuses any other real amplitude factor at or below
        zero: a scatter draw, a time model anywhere between the first and last
        sample, the elevation gain, a fluctuation sample.
    phase_error_rad
        The array-wide phase error ``phi``, in radians.
    per_antenna
        Ordered per-``(antenna, feed)`` overrides.  An explicit entry beats the
        array-wide default; there is no third source and no environment or CLI
        override for a Jones parameter.
    elevation_curve
        Optional polynomial coefficients ``c_k`` of the elevation gain curve
        ``g_el(el) = sum_k c_k el^k``, with ``el`` in **degrees**, lowest order
        first.  ``None`` disables the curve entirely.
    time_model
        The reproducible time variation ``s(t)``.  None of the three kinds draws
        a random number: every one is exactly reproducible from configuration.
        A ``per_antenna`` entry may replace it for one feed.
    scatter
        Optional seeded static random errors on ``a`` and ``phi``.
    fluctuation
        Optional seeded stochastic time process with a correlation time.
    table
        Optional complex gains read from a file, per antenna, feed, time and
        frequency, multiplied into the gain.  With a table that has a
        frequency axis, ``G`` is frequency dependent.

    The full gain is
    ``g_pf(t, nu) = (1 + a_pf) exp(i phi_pf) s_pf(t) g_el
    (1 + sigma_a u_a,pf(t)) exp(i sigma_phi u_phi,pf(t)) T_pf(t, nu)``,
    each factor present only when configured.
    """

    amplitude_error: _GainAmplitudeError = 0.0
    phase_error_rad: _StrictFiniteFloat = 0.0
    per_antenna: tuple[GainOverrideConfig, ...] = ()
    elevation_curve: tuple[_StrictFiniteFloat, ...] | None = None
    time_model: GainTimeModelConfig = Field(default_factory=StaticTimeModel)
    scatter: GainScatterConfig | None = None
    fluctuation: GainFluctuationConfig | None = None
    table: GainTableConfig | None = None

    @model_serializer(mode="wrap")
    def omit_absent_draws(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave absent ``scatter``, ``fluctuation`` and ``table`` out of dumps."""
        return _omit_absent(handler(self), self, ("scatter", "fluctuation", "table"))

    @model_validator(mode="after")
    def require_nonempty_elevation_curve(self) -> Self:
        if self.elevation_curve is not None and not self.elevation_curve:
            raise ValueError(
                "jones.G.elevation_curve must have at least one coefficient; "
                "omit the field to disable the elevation gain curve"
            )
        return self


# --------------------------------------------------------------------------- B


class BandpassPolynomialModel(StrictFrozenModel, frozen=True):
    """``b(nu) = sum_k c_k x^k`` with ``x = (nu - nu_ref) / nu_scale``.

    Parameters
    ----------
    coefficients
        Complex polynomial coefficients, lowest order first.  A bare real
        number is accepted for a real coefficient.
    reference_frequency_hz
        ``nu_ref``.  ``None`` resolves to the midpoint of the first and last
        channel centres.
    scale_frequency_hz
        ``nu_scale``.  ``None`` resolves to half the difference of the first
        and last channel centres (not the band edges), so that ``x``
        spans ``[-1, 1]`` from the first to the last channel centre and a
        low-order polynomial is
        well conditioned.  A single-channel observation has no half-bandwidth,
        and resolution rejects a scale it cannot derive.
    """

    kind: Literal["polynomial"]
    coefficients: tuple[ComplexInput, ...]
    reference_frequency_hz: _StrictPositiveFloat | None = None
    scale_frequency_hz: _StrictPositiveFloat | None = None

    @model_validator(mode="after")
    def require_coefficients(self) -> Self:
        if not self.coefficients:
            raise ValueError("must have at least one coefficient")
        return self


class BandpassTabulatedModel(StrictFrozenModel, frozen=True):
    """Complex gains at explicit node frequencies, cubic-spline interpolated.

    Real and imaginary parts are splined separately.  Frequencies outside the
    node range are **rejected** at resolution and never extrapolated: a
    bandpass extrapolated past its measurement is a fabricated number, and
    RadioSim does not fabricate one silently.

    Parameters
    ----------
    node_frequencies_hz
        Strictly increasing node frequencies, at least four of them, which is
        the minimum a cubic spline is determined by.  The spline is SciPy's
        ``CubicSpline`` with its default not-a-knot end condition.
    gains
        One complex gain per node, in the same order.
    """

    kind: Literal["tabulated"]
    node_frequencies_hz: tuple[_StrictPositiveFloat, ...]
    gains: tuple[ComplexInput, ...]

    @model_validator(mode="after")
    def require_consistent_nodes(self) -> Self:
        nodes = self.node_frequencies_hz
        if len(nodes) < 4:
            raise ValueError(
                "must have at least 4 node frequencies for a cubic spline, got "
                f"{len(nodes)}"
            )
        if any(
            later <= earlier for earlier, later in zip(nodes, nodes[1:], strict=False)
        ):
            raise ValueError("node_frequencies_hz must be strictly increasing")
        if len(self.gains) != len(nodes):
            raise ValueError(
                f"gains has {len(self.gains)} entries but node_frequencies_hz has "
                f"{len(nodes)}; there must be exactly one gain per node"
            )
        return self


BandpassModelConfig = Annotated[
    BandpassPolynomialModel | BandpassTabulatedModel,
    Field(discriminator="kind"),
]


class BandpassOverrideConfig(StrictFrozenModel, frozen=True):
    """One per-``(antenna, feed)`` bandpass override.

    Parameters
    ----------
    antenna, feed
        The same antenna-number and feed-index keying as
        :class:`GainOverrideConfig`, validated at resolution.
    model
        The replacement frequency-response model for this feed.  Required: a
        bandpass has exactly one overridable quantity, so an override with no
        model would be an empty entry.
    """

    antenna: int
    feed: int
    model: BandpassModelConfig


class BandpassScatterConfig(StrictFrozenModel, frozen=True):
    """Seeded random bandpass shape errors, one polynomial per ``(antenna, feed)``.

    ``b_pf(nu) -> b_pf(nu) * (1 + sum_k c_k,pf x^k)`` with
    ``x = (nu - reference_frequency_hz) / scale_frequency_hz`` and

    ``draw: complex``
        ``c_k = coefficient_sigmas[k] * (z0 + i z1) / sqrt(2)``, a circular
        complex normal with ``E|c_k|^2 = coefficient_sigmas[k]^2``;
    ``draw: real``
        ``c_k = coefficient_sigmas[k] * z0``, a real normal;

    ``z0, z1`` drawn by counter (term ``B``, stream 0, index ``k``).  The
    perturbation multiplies whichever model the feed has, polynomial or
    tabulated.  The draws are made in the internal value convention.

    Parameters
    ----------
    seed
        Required, no default; written to provenance.
    draw
        ``complex`` or ``real``.  Required: both are legitimate error models.
    coefficient_sigmas
        One standard deviation per polynomial order, lowest first; at least one
        must be positive.
    reference_frequency_hz, scale_frequency_hz
        ``nu_ref`` and ``nu_scale`` of the perturbation polynomial.  Required,
        not derived from the band, so the same seed gives the same shape on any
        channel subset.
    """

    seed: _Seed
    draw: Literal["complex", "real"]
    coefficient_sigmas: tuple[_StrictNonNegativeFloat, ...]
    reference_frequency_hz: _StrictPositiveFloat
    scale_frequency_hz: _StrictPositiveFloat

    @model_validator(mode="after")
    def require_a_variance(self) -> Self:
        if not any(sigma > 0.0 for sigma in self.coefficient_sigmas):
            raise ValueError(
                "coefficient_sigmas must hold at least one positive value; a "
                "scatter that draws nothing must be removed"
            )
        return self


class BandpassTermConfig(StrictFrozenModel, frozen=True):
    """The ``B`` term: frequency-dependent bandpass.

    Parameters
    ----------
    model
        The array-wide frequency response applied to every feed without an
        override.
    per_antenna
        Ordered per-``(antenna, feed)`` overrides, same shape as ``G``'s.
    scatter
        Optional seeded random shape errors on top of every feed's model.
    """

    model: BandpassModelConfig
    per_antenna: tuple[BandpassOverrideConfig, ...] = ()
    scatter: BandpassScatterConfig | None = None

    @model_serializer(mode="wrap")
    def omit_absent_scatter(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave an absent ``scatter`` out of every dump."""
        return _omit_absent(handler(self), self, ("scatter",))


# -------------------------------------------------------------------------- Rc


class CableReflectionOverrideConfig(StrictFrozenModel, frozen=True):
    """One per-``(antenna, feed)`` cable-reflection override.

    Parameters
    ----------
    antenna, feed
        The same antenna-number and feed-index keying as
        :class:`GainOverrideConfig`, validated at resolution.
    amplitude, cable_delay_s, phase_rad
        Optional replacements for the array-wide defaults.  ``None`` keeps the
        default, so an override may re-cable one feed without restating the
        other two numbers.
    """

    antenna: int
    feed: int
    amplitude: _StrictFiniteFloat | None = None
    cable_delay_s: _StrictFiniteFloat | None = None
    phase_rad: _StrictFiniteFloat | None = None

    @model_validator(mode="after")
    def require_override_content(self) -> Self:
        if (
            self.amplitude is None
            and self.cable_delay_s is None
            and self.phase_rad is None
        ):
            raise ValueError(
                "must set at least one of 'amplitude', 'cable_delay_s' or 'phase_rad'"
            )
        return self


class CableReflectionTermConfig(StrictFrozenModel, frozen=True):
    """The ``Rc`` term: single-bounce cable reflection.

    ``r_pf(nu) = 1 + A_pf exp(-2 pi i nu tau_cable,pf + i phi_pf)``.

    Parameters
    ----------
    amplitude
        The dimensionless reflection amplitude ``A``.  The physical range
        ``0 < |A| < 1`` is enforced at resolution rather than here, so that
        the message names the physics -- a reflection cannot return more power
        than it receives -- instead of rendering a bounds error.
    cable_delay_s
        The round-trip cable delay, in seconds.  This is the delay at which the
        term's ripple appears in the delay domain, which is the observable that
        distinguishes ``Rc`` from a bandpass shape.
    phase_rad
        A phase offset, in radians.
    per_antenna
        Ordered per-``(antenna, feed)`` overrides.
    """

    amplitude: _StrictFiniteFloat
    cable_delay_s: _StrictFiniteFloat
    phase_rad: _StrictFiniteFloat = 0.0
    per_antenna: tuple[CableReflectionOverrideConfig, ...] = ()


# -------------------------------------------------------------------------- Kd


class DelayOverrideConfig(StrictFrozenModel, frozen=True):
    """One per-``(antenna, feed)`` instrumental-delay override.

    Parameters
    ----------
    antenna, feed
        The same antenna-number and feed-index keying as
        :class:`GainOverrideConfig`, validated at resolution.
    delay_s
        The replacement delay for that feed, in seconds.  Required: a delay has
        exactly one overridable quantity, so an override with no delay would be
        an empty entry.
    """

    antenna: int
    feed: int
    delay_s: _StrictFiniteFloat


class DelayScatterConfig(StrictFrozenModel, frozen=True):
    """Seeded random delay errors, one draw per ``(antenna, feed)``.

    ``tau_pf -> tau_pf + delay_sigma_s * z0``, ``z0`` drawn by counter (term
    ``Kd``, stream 0, index 0).

    Parameters
    ----------
    seed
        Required, no default; written to provenance.
    delay_sigma_s
        Standard deviation of the delay error, in seconds; must be positive.
    """

    seed: _Seed
    delay_sigma_s: _StrictPositiveFloat


class DelayTermConfig(StrictFrozenModel, frozen=True):
    """The ``Kd`` term: instrumental delay offset.

    ``Kd_p(nu) = diag(exp(-2 pi i (nu - nu_ref) tau_p0),
    exp(-2 pi i (nu - nu_ref) tau_p1))``.

    Parameters
    ----------
    delay_s
        The array-wide delay ``tau``, in seconds, applied to every feed without
        an override.  Defaults to zero so that a block written with overrides
        alone means "these antennas only"; a block that resolves to zero
        everywhere is rejected as the identity.
    reference_frequency_hz
        ``nu_ref``, the frequency at which every delay's phase is zero.
        Required, with no default, as CASA's ``K`` solutions carry one: with
        ``nu_ref`` equal to a CASA ``K`` table's reference frequency, that
        table's delay is ``-delay_s``.  ``0`` references the phase to zero
        frequency, which is what every release before this field did.
    per_antenna
        Ordered per-``(antenna, feed)`` overrides.
    scatter
        Optional seeded random delay errors on top of every feed's delay.
    """

    delay_s: _StrictFiniteFloat = 0.0
    reference_frequency_hz: _StrictNonNegativeFloat
    per_antenna: tuple[DelayOverrideConfig, ...] = ()
    scatter: DelayScatterConfig | None = None

    @model_serializer(mode="wrap")
    def omit_absent_scatter(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave an absent ``scatter`` out of every dump."""
        return _omit_absent(handler(self), self, ("scatter",))


# --------------------------------------------------------------------------- X


class CrosshandOverrideConfig(StrictFrozenModel, frozen=True):
    """One per-antenna cross-hand override.

    Parameters
    ----------
    antenna
        The antenna **number** in the resolved instrument.  There is
        deliberately **no** ``feed`` field: ``X`` carries the *relative* phase
        between an antenna's two feeds, which is one number per antenna, and a
        feed index here would have to name the feed the phase is not on.  A
        second per-feed parameter would be exactly degenerate with ``G``.
    phase_rad, delay_s
        Optional replacements for the array-wide defaults.  ``None`` keeps the
        default, so an override may change only one of the two.
    """

    antenna: int
    phase_rad: _StrictFiniteFloat | None = None
    delay_s: _StrictFiniteFloat | None = None

    @model_validator(mode="after")
    def require_override_content(self) -> Self:
        if self.phase_rad is None and self.delay_s is None:
            raise ValueError("must set at least one of 'phase_rad' or 'delay_s'")
        return self


class CrosshandTermConfig(StrictFrozenModel, frozen=True):
    """The ``X`` term: cross-hand phase and delay.

    ``X_p(nu) = diag(1, exp(i (phi_x + 2 pi (nu - nu_ref) tau_x)))``.

    Parameters
    ----------
    phase_rad
        The relative phase between the two feeds at ``nu_ref``.  It is
        governed by ``jones.value_convention`` (negated under ``pyuvdata``).
        It is not the phase of a CASA ``Xf`` table: CASA puts its phase on
        feed 0, so a common CASA ``Xf`` phase ``theta`` is ``phase_rad =
        -theta`` (see ``docs/user_guide/jones_terms.rst``).
    delay_s
        The cross-hand delay, in seconds: the frequency slope of that same
        relative phase.  Read in the internal convention under either
        ``value_convention``.  Cross-hand phase and cross-hand delay are one
        term, because they are one matrix.
    reference_frequency_hz
        ``nu_ref``, the frequency at which the delay adds no phase, so that
        ``phase_rad`` is the in-band phase there.  Required, with no default,
        as CASA's ``KCROSS`` solutions carry one; it is a frequency and is read
        the same way under either ``value_convention``.  ``0`` references the
        delay to zero frequency, which is what every release before this field
        did.
    per_antenna
        Ordered per-antenna overrides, keyed by antenna number alone.  The
        reference frequency is array-wide.
    """

    phase_rad: _StrictFiniteFloat = 0.0
    delay_s: _StrictFiniteFloat = 0.0
    reference_frequency_hz: _StrictNonNegativeFloat
    per_antenna: tuple[CrosshandOverrideConfig, ...] = ()


# --------------------------------------------------------------------------- D


class ExplicitLeakageModel(StrictFrozenModel, frozen=True):
    """Both feeds' leakage written out as complex numbers.

    Parameters
    ----------
    d0, d1
        The leakage of feed 1 into feed 0's chain and the converse, in
        ``D = [[1, d0], [d1, 1]]``.  Under ``value_convention: casa_disk`` the
        two parameters of a CASA ``Dgen``, ``Dfgen`` or ``DfLLS`` table are
        written here unchanged when ``D`` is the only term besides ``G`` and
        ``B``; CASA's default ``polcal`` types ``D`` and ``Df`` are a
        linearised leakage, not this matrix.  ``docs/user_guide/jones_terms.rst``
        gives the measured mappings, including the one ``D`` with ``X`` needs.
        Both default to zero so that a block naming only one feed is legal; a
        block that resolves to zero everywhere is rejected as the identity.
    """

    kind: Literal["explicit"]
    d0: ComplexInput = 0.0
    d1: ComplexInput = 0.0


class IXRLeakageModel(StrictFrozenModel, frozen=True):
    """Both feeds' leakage from an intrinsic cross-polarization ratio.

    Realized as the Hermitian ``D = [[1, d], [d^*, 1]]`` -- ``d0 = d``,
    ``d1 = d^*`` -- with ``|d| = 1 / sqrt(IXR_lin)`` and
    ``IXR_lin = 10^(IXR_dB/10)``, whose Carozzi & Woan IXR (from the matrix's
    singular values ``1 +- |d|``) is exactly the configured one.  A *larger*
    IXR is a *smaller* leakage: 20 dB is ``|d| = 0.1`` and 30 dB about 3 per
    cent.  See :mod:`radiosim.core.jones.polarization_leakage` for the
    derivation.

    Parameters
    ----------
    ixr_db
        The ratio in decibels.  Must be positive: ``IXR_dB = 0`` (``|d| = 1``)
        makes ``D`` singular -- both chains respond to the same polarization,
        so the receptor measures none -- and a negative value describes no
        receptor at all, because ``IXR >= 1`` (0 dB) for every matrix.
    phase_rad
        The phase ``phi`` of ``d = |d| e^{i phi}``; feed 1 carries ``-phi``.
        It does not change the realized IXR.  Use ``kind: explicit`` for two
        independent per-feed leakages.
    """

    kind: Literal["ixr"]
    ixr_db: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0.0)]
    phase_rad: _StrictFiniteFloat = 0.0


class FrequencyPolynomialLeakageModel(StrictFrozenModel, frozen=True):
    """Both feeds' leakage as complex polynomials in normalized frequency.

    ``d(nu) = sum_k c_k x^k`` with ``x = (nu - nu_ref) / nu_scale``.  This is
    what the deleted frequency-dependent leakage class was; see
    ``docs/migration_guide.md``.

    Parameters
    ----------
    coefficients0, coefficients1
        Complex coefficients for each feed, lowest order first.
    reference_frequency_hz, scale_frequency_hz
        ``nu_ref`` and ``nu_scale``.  ``None`` resolves to the midpoint of the
        first and last channel centres and half their difference, exactly as
        for ``B``, so that ``x`` spans ``[-1, 1]`` from the first to the last
        channel centre.
    """

    kind: Literal["frequency_polynomial"]
    coefficients0: tuple[ComplexInput, ...]
    coefficients1: tuple[ComplexInput, ...]
    reference_frequency_hz: _StrictPositiveFloat | None = None
    scale_frequency_hz: _StrictPositiveFloat | None = None

    @model_validator(mode="after")
    def require_coefficients(self) -> Self:
        if not self.coefficients0 or not self.coefficients1:
            raise ValueError(
                "coefficients0 and coefficients1 must each have at least one "
                "coefficient"
            )
        return self


LeakageModelConfig = Annotated[
    ExplicitLeakageModel | IXRLeakageModel | FrequencyPolynomialLeakageModel,
    Field(discriminator="kind"),
]


class ExplicitFeedLeakage(StrictFrozenModel, frozen=True):
    """One feed's leakage written out as a complex number."""

    kind: Literal["explicit"]
    d: ComplexInput


class IXRFeedLeakage(StrictFrozenModel, frozen=True):
    """One feed's leakage from an intrinsic cross-polarization ratio.

    Feed 0 receives ``|d| e^{i phi}`` and feed 1 its conjugate, the same values
    the array-wide ``ixr`` block gives.  The IXR belongs to the antenna's whole
    ``D``, so resolution (R18) requires the antenna's other feed to come from the
    same ``ixr_db`` and ``phase_rad``.
    """

    kind: Literal["ixr"]
    ixr_db: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0.0)]
    phase_rad: _StrictFiniteFloat = 0.0


class FrequencyPolynomialFeedLeakage(StrictFrozenModel, frozen=True):
    """One feed's leakage as a complex polynomial in normalized frequency."""

    kind: Literal["frequency_polynomial"]
    coefficients: tuple[ComplexInput, ...]
    reference_frequency_hz: _StrictPositiveFloat | None = None
    scale_frequency_hz: _StrictPositiveFloat | None = None

    @model_validator(mode="after")
    def require_coefficients(self) -> Self:
        if not self.coefficients:
            raise ValueError("must have at least one coefficient")
        return self


FeedLeakageConfig = Annotated[
    ExplicitFeedLeakage | IXRFeedLeakage | FrequencyPolynomialFeedLeakage,
    Field(discriminator="kind"),
]


class LeakageOverrideConfig(StrictFrozenModel, frozen=True):
    """One per-``(antenna, feed)`` leakage override.

    Parameters
    ----------
    antenna, feed
        The same antenna-number and feed-index keying as
        :class:`GainOverrideConfig`, validated at resolution.
    d_term
        The replacement leakage for **that one feed**, in the same three kinds
        the array-wide block offers.  The field is ``d_term`` and not
        ``d_terms`` because the shapes differ by exactly that: the array-wide
        block names both feeds (``d0``, ``d1``), while an override is keyed by a
        feed index and therefore names one.  An override that had to restate
        both feeds would make the index it is keyed by meaningless.
    """

    antenna: int
    feed: int
    d_term: FeedLeakageConfig


class LeakageTermConfig(StrictFrozenModel, frozen=True):
    """The ``D`` term: polarization leakage.

    ``D_p(nu) = [[1, d_p0(nu)], [d_p1(nu), 1]]`` (the form of a CASA ``Dgen``,
    ``Dfgen`` or ``DfLLS`` table).

    Parameters
    ----------
    d_terms
        The array-wide leakage model, naming both feeds.
    per_antenna
        Ordered per-``(antenna, feed)`` overrides, each naming one feed.
    """

    d_terms: LeakageModelConfig
    per_antenna: tuple[LeakageOverrideConfig, ...] = ()


# --------------------------------------------------------------------------- T


class SurfaceMeteorologyConfig(StrictFrozenModel, frozen=True):
    """The surface weather at the array reference position, for ``jones.T``.

    Every value is the one measured at the resolved instrument location (its
    latitude, longitude and ellipsoidal height).  Each antenna's own values
    follow from them at its own height, by the stated lapse rate and the
    barometric formula; the relative humidity is held fixed and the vapour
    pressure recomputed from each antenna's temperature.

    Parameters
    ----------
    pressure_hpa
        The total (barometric) pressure in hPa: dry air plus water vapour, what
        a barometer reads.  Required: a sea-level default at a mountain site
        was a 1.08 m zenith delay error at 5 km.
    temperature_k
        The air temperature in kelvin.
    relative_humidity_percent
        The relative humidity over the formula's surface, in percent,
        ``0 <= RH <= 100``.
    saturation_vapour_pressure
        Which published saturation formula turns ``RH`` into a vapour
        pressure: ``itu_r_p453_water`` or ``itu_r_p453_ice`` (ITU-R P.453-14
        eq. 9, with its enhancement factor), or ``bolton_1980`` (Bolton 1980,
        eq. 10).  No default: the formulae differ, and each is refused outside
        its published temperature range.
    temperature_lapse_rate_k_per_km
        ``L`` in ``T(h) = T - L (h - h_ref)``, which also fixes the pressure at
        another height through the barometric formula.  The US Standard
        Atmosphere's tropospheric value is 6.5; ``0`` is an isothermal layer and
        a negative value an inversion.
    """

    pressure_hpa: _StrictPositiveFloat
    temperature_k: _StrictPositiveFloat
    relative_humidity_percent: Annotated[
        float, Field(strict=True, allow_inf_nan=False, ge=0.0, le=100.0)
    ]
    saturation_vapour_pressure: Literal[
        "itu_r_p453_water", "itu_r_p453_ice", "bolton_1980"
    ]
    temperature_lapse_rate_k_per_km: _StrictFiniteFloat


class ExplicitZenithDelay(StrictFrozenModel, frozen=True):
    """Both zenith delays written out in metres.

    Parameters
    ----------
    zenith_hydrostatic_delay_m
        ``ZHD``, the dry excess path at zenith.  About 2.31 m at sea level,
        mid latitude.
    zenith_wet_delay_m
        ``ZWD``, the wet excess path at zenith.  Typically 0.05-0.4 m.

    The values are applied unchanged at every antenna, whatever its height:
    they are the user's numbers, not a model RadioSim reduces.  Both default to
    zero so a block naming one is legal; a block that resolves to zero
    everywhere with no opacity is rejected as the identity.
    """

    kind: Literal["explicit"]
    zenith_hydrostatic_delay_m: _StrictFiniteFloat = 0.0
    zenith_wet_delay_m: _StrictFiniteFloat = 0.0


class SaastamoinenZenithDelay(StrictFrozenModel, frozen=True):
    """Zenith delays from the Saastamoinen (1972) formulae and ``surface_meteorology``.

    ``ZHD = 0.0022768 P / (1 - 0.00266 cos(2 lat) - 0.00028 H_km)`` from each
    antenna's own total pressure ``P`` and height above mean sea level ``H``;
    the pressure follows the barometric formula from the reference position to
    the antenna, which is the lapse an array on a slope really has.

    Parameters
    ----------
    wet_model
        ``saastamoinen``: ``ZWD = 0.002277 (1255 / T + 0.05) e`` from each
        antenna's temperature and vapour pressure.  ``explicit``: the one
        ``zenith_wet_delay_m`` below, at every antenna (for a wet delay
        measured by a radiometer or GNSS).  Required.
    zenith_wet_delay_m
        ``ZWD`` in metres; required with ``wet_model: explicit`` and refused
        otherwise.
    """

    kind: Literal["saastamoinen"]
    wet_model: Literal["saastamoinen", "explicit"]
    zenith_wet_delay_m: _StrictFiniteFloat | None = None

    @model_validator(mode="after")
    def require_wet_value_exactly_when_explicit(self) -> Self:
        if self.wet_model == "explicit" and self.zenith_wet_delay_m is None:
            raise ValueError("wet_model 'explicit' needs zenith_wet_delay_m")
        if self.wet_model != "explicit" and self.zenith_wet_delay_m is not None:
            raise ValueError(
                "zenith_wet_delay_m is read only with wet_model 'explicit'; "
                "delete it or set wet_model: explicit"
            )
        return self


ZenithDelayConfig = Annotated[
    ExplicitZenithDelay | SaastamoinenZenithDelay,
    Field(discriminator="kind"),
]


class ItuRP676OpacityConfig(StrictFrozenModel, frozen=True):
    """Opacity from ITU-R P.676-12 Annex 2 and ``surface_meteorology``.

    Each antenna's zenith attenuation is ``gamma_o h_o + gamma_w h_w`` at its
    own pressure, temperature and humidity (Annex 1 line-by-line specific
    attenuation, Annex 2 equivalent heights).  Oxygen is carried to the slant
    path by the hydrostatic mapping function and water vapour by the wet one.
    Refused at every channel outside 1-350 GHz or within 0.5 GHz of a line
    centre, at an antenna above 10 km, and with ``minimum_elevation_deg``
    below 5, which are the Recommendation's own limits.  Gaseous emission is
    not modelled.

    Parameters
    ----------
    water_vapour
        ``surface_density``: the water-vapour equivalent height of eq. (35b)
        from the surface humidity.  ``integrated_water_vapour``: the
        section 2.3 method from a measured column.  Required: the
        Recommendation offers both, and prefers the second when a column is
        known.
    integrated_water_vapour_kg_per_m2
        The column ``V_t`` in kg/m^2 (mm); required with
        ``integrated_water_vapour`` and refused otherwise.
    """

    model: Literal["itu_r_p676_12_annex2"]
    water_vapour: Literal["surface_density", "integrated_water_vapour"]
    integrated_water_vapour_kg_per_m2: _StrictPositiveFloat | None = None

    @model_validator(mode="after")
    def require_column_exactly_when_used(self) -> Self:
        uses_column = self.water_vapour == "integrated_water_vapour"
        if uses_column and self.integrated_water_vapour_kg_per_m2 is None:
            raise ValueError(
                "water_vapour 'integrated_water_vapour' needs "
                "integrated_water_vapour_kg_per_m2"
            )
        if not uses_column and self.integrated_water_vapour_kg_per_m2 is not None:
            raise ValueError(
                "integrated_water_vapour_kg_per_m2 is read only with water_vapour "
                "'integrated_water_vapour'"
            )
        return self


class PerChannelOpacityConfig(StrictFrozenModel, frozen=True):
    """Zenith opacities written out, one per observation channel.

    Parameters
    ----------
    zenith_opacity
        The dimensionless zenith opacity on **power**, one value per channel in
        channel order; the count must equal the run's channel count.  The
        voltage factor is ``exp(-tau m / 2)``, so a baseline of two identical
        antennas at zenith is scaled by ``exp(-tau)``.  Applied at every
        antenna.  A negative value is rejected (it would amplify).
    mapping_component
        Which mapping function carries this opacity to the slant path:
        ``hydrostatic`` or ``wet``.  Required: a measured total opacity mixes
        both, and only the user knows which dominates.  Under
        ``mapping_function: simple`` both are ``1 / sin(el)``.
    """

    model: Literal["per_channel"]
    zenith_opacity: tuple[_StrictFiniteFloat, ...] = Field(min_length=1)
    mapping_component: Literal["hydrostatic", "wet"]


TroposphericOpacityConfig = Annotated[
    ItuRP676OpacityConfig | PerChannelOpacityConfig,
    Field(discriminator="model"),
]


#: The choices a missing ``antenna_geometry`` is refused with.
_GEOMETRY_CHOICES = (
    "'per_antenna' (each antenna's own horizon) or 'array_reference' (the array "
    "reference position's for every antenna, within a stated "
    "array_reference_tolerance)"
)


def _require_tolerance_exactly_when_shared(
    geometry: str, tolerance: object, fields: str
) -> None:
    """Refuse ``array_reference`` without its tolerance, and one nothing reads."""
    if geometry == "array_reference" and tolerance is None:
        raise ValueError(
            "array_reference_tolerance is required with antenna_geometry "
            f"'array_reference': give {fields}, the largest error you accept from "
            "using the array reference position's angles for every antenna, or "
            "use 'per_antenna', which has no such error"
        )
    if geometry != "array_reference" and tolerance is not None:
        raise ValueError(
            "array_reference_tolerance is read only with antenna_geometry "
            "'array_reference'; delete it"
        )


class TroposphereSharedGeometryTolerance(StrictFrozenModel, frozen=True):
    """The error ``jones.T`` accepts from ``antenna_geometry: array_reference``.

    Each value is for one antenna; a baseline can have twice it.

    Parameters
    ----------
    slant_delay_m
        The largest error of an antenna's slant delay, in metres of path.
    slant_opacity
        The largest error of an antenna's slant power opacity, in nepers.  Required
        exactly when the block has an ``opacity``.
    """

    slant_delay_m: _StrictPositiveFloat
    slant_opacity: _StrictPositiveFloat | None = None

    @model_serializer(mode="wrap")
    def omit_absent_opacity(self, handler: SerializerFunctionWrapHandler) -> object:
        return _omit_absent_fields(self, handler, ("slant_opacity",))


class TroposphereTermConfig(StrictFrozenModel, frozen=True):
    """The ``T`` term: tropospheric delay and opacity.

    ``T_p(s, nu) = exp(-(tau_h m_h + tau_w m_w) / 2) exp(-2 pi i nu tau_trop(s)) I2``.

    Parameters
    ----------
    zenith_delay
        The zenith delay pair, either written out or from Saastamoinen.
    mapping_function
        ``simple`` is the flat-atmosphere ``1 / sin(el)``; ``niell`` is the
        Niell (1996) three-term continued fraction with its published
        latitude-, season- and height-dependent coefficients.  It carries both
        the delay and the opacity.  Required, with no default.
    antenna_geometry
        Whose elevation the mapping functions read, and whose latitude the
        Niell and Saastamoinen formulae do.  Required, with no default.
        ``per_antenna`` is each antenna's own; ``array_reference`` is the array
        reference position's for every antenna.
    array_reference_tolerance
        The largest error accepted from ``array_reference``, and required with it.
        The run is refused when the largest error possible for one of its
        antennas and directions exceeds it.
    minimum_elevation_deg
        The elevation below which this run declines to evaluate the mapping
        function, which diverges at the horizon.  Required.  ``0`` accepts
        every direction the horizon mask passes; ITU-R P.676 opacity needs
        at least 5.
    surface_meteorology
        The surface weather at the array reference position.  Required by
        ``zenith_delay.kind: saastamoinen`` and by ITU-R P.676 opacity, refused
        when nothing reads it.
    geoid_undulation_m
        ``N``, the height of the geoid above the WGS84 ellipsoid at the site,
        in metres (EGM2008 or another geoid model; RadioSim ships none).  Each
        antenna's height above mean sea level is its own ellipsoidal height
        minus ``N``.  Required when a height above sea level is read
        (Saastamoinen, Niell, ITU-R P.676) and refused otherwise.  ``0`` states
        that the ellipsoidal heights are used as heights above sea level.
    opacity
        The optional opacity sub-block.  Absent means a transparent atmosphere,
        which is the case in which ``T`` is unitary.
    """

    zenith_delay: ZenithDelayConfig
    mapping_function: Literal["simple", "niell"]
    antenna_geometry: Literal["per_antenna", "array_reference"]
    array_reference_tolerance: TroposphereSharedGeometryTolerance | None = None
    minimum_elevation_deg: Annotated[
        float, Field(strict=True, allow_inf_nan=False, ge=0.0, lt=90.0)
    ]
    surface_meteorology: SurfaceMeteorologyConfig | None = None
    geoid_undulation_m: _StrictFiniteFloat | None = None
    opacity: TroposphericOpacityConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def name_the_antenna_geometry(cls, data: object) -> object:
        return _require_choice(cls, data, "antenna_geometry", _GEOMETRY_CHOICES)

    @model_serializer(mode="wrap")
    def omit_absent_tolerance(self, handler: SerializerFunctionWrapHandler) -> object:
        return _omit_absent_fields(self, handler, ("array_reference_tolerance",))

    @model_validator(mode="after")
    def require_tolerance_exactly_when_shared(self) -> Self:
        tolerance = self.array_reference_tolerance
        _require_tolerance_exactly_when_shared(
            self.antenna_geometry,
            tolerance,
            "slant_delay_m" + ("" if self.opacity is None else " and slant_opacity"),
        )
        if tolerance is None:
            return self
        if self.opacity is not None and tolerance.slant_opacity is None:
            raise ValueError(
                "array_reference_tolerance.slant_opacity is required with an "
                "opacity: the largest error accepted in an antenna's slant opacity"
            )
        if self.opacity is None and tolerance.slant_opacity is not None:
            raise ValueError(
                "array_reference_tolerance.slant_opacity is read only with an "
                "opacity; delete it"
            )
        return self

    @model_validator(mode="after")
    def require_inputs_exactly_when_read(self) -> Self:
        uses_p676 = isinstance(self.opacity, ItuRP676OpacityConfig)
        uses_saastamoinen = self.zenith_delay.kind == "saastamoinen"
        reads_meteorology = uses_saastamoinen or uses_p676
        if reads_meteorology and self.surface_meteorology is None:
            raise ValueError(
                "surface_meteorology is required by "
                + (
                    "zenith_delay.kind 'saastamoinen'"
                    if uses_saastamoinen
                    else "opacity model 'itu_r_p676_12_annex2'"
                )
            )
        if not reads_meteorology and self.surface_meteorology is not None:
            raise ValueError(
                "surface_meteorology is read only by zenith_delay.kind "
                "'saastamoinen' and the opacity model 'itu_r_p676_12_annex2'; "
                "delete it"
            )
        reads_height = (
            uses_saastamoinen or uses_p676 or self.mapping_function == "niell"
        )
        if reads_height and self.geoid_undulation_m is None:
            raise ValueError(
                "geoid_undulation_m is required: this block reads each antenna's "
                "height above mean sea level (Saastamoinen, Niell or ITU-R "
                "P.676), and RadioSim's antenna heights are ellipsoidal; give the "
                "site's geoid height N (0 to use ellipsoidal heights as they are)"
            )
        if not reads_height and self.geoid_undulation_m is not None:
            raise ValueError(
                "geoid_undulation_m is read only with Saastamoinen delays, the "
                "niell mapping function or ITU-R P.676 opacity; delete it"
            )
        if uses_p676 and self.minimum_elevation_deg < 5.0:
            raise ValueError(
                "ITU-R P.676-12 Annex 2 is stated for elevations of 5 degrees "
                f"and above; minimum_elevation_deg={self.minimum_elevation_deg} "
                "would evaluate it below that"
            )
        return self


# --------------------------------------------------------------------------- Z

#: An ISO 8601 UTC calendar time without a zone suffix, the form ``obs_time``
#: start times are written in: ``2025-01-01T00:00:00`` with optional fraction.
_ISO_UTC_EPOCH = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?")


class EastNorthScreenVelocity(StrictFrozenModel, frozen=True):
    """A screen velocity given by its topocentric East and North components.

    The velocity of the screen itself, in metres per second, in the plane the
    screen is defined in (see the screen's own documentation for that plane).
    Signed; at least one component must be non-zero.
    """

    kind: Literal["east_north"]
    east_m_per_s: _StrictFiniteFloat
    north_m_per_s: _StrictFiniteFloat

    @model_validator(mode="after")
    def require_motion(self) -> Self:
        if self.east_m_per_s == 0.0 and self.north_m_per_s == 0.0:
            raise ValueError(
                "a drift velocity with both components zero does not move the "
                "screen; remove the drift block for a static screen"
            )
        return self


class SpeedAzimuthScreenVelocity(StrictFrozenModel, frozen=True):
    """A screen velocity given as a speed and an azimuth.

    Parameters
    ----------
    speed_m_per_s
        The screen speed in metres per second.  Positive.
    azimuth_deg
        Azimuth measured from North through East, in ``[0, 360)`` degrees.
    azimuth_names
        Which direction ``azimuth_deg`` names.  Both readings are in common use
        and neither is a default: ``toward`` is the direction the screen moves
        to (the vector convention of the velocity itself); ``from`` is the
        direction it comes from (the meteorological wind convention), so
        ``from`` at azimuth ``a`` is ``toward`` at ``a + 180``.
    """

    kind: Literal["speed_azimuth"]
    speed_m_per_s: _StrictPositiveFloat
    azimuth_deg: Annotated[
        float, Field(strict=True, allow_inf_nan=False, ge=0.0, lt=360.0)
    ]
    azimuth_names: Literal["toward", "from"]


ScreenVelocityConfig = Annotated[
    EastNorthScreenVelocity | SpeedAzimuthScreenVelocity,
    Field(discriminator="kind"),
]


class FrozenFlowDriftConfig(StrictFrozenModel, frozen=True):
    """Frozen-flow drift of an ionospheric screen.

    The screen is a pattern fixed in its own frame that translates rigidly with
    ``velocity``: its value at position ``x`` and time ``t`` is the value the
    static screen has at ``x - v (t - t_ref)``.  The displacement is computed
    from the absolute time, so a run over a subset of the times sees the same
    values at the times it shares with the full run.

    Parameters
    ----------
    velocity
        The screen velocity, ``east_north`` or ``speed_azimuth``.
    reference_epoch_utc
        ``t_ref``: the UTC time at which the screen sits at its undisplaced
        position, written as ``YYYY-MM-DDTHH:MM:SS[.fff]``.  Required: the
        first sample of a run would make the values depend on which samples the
        run holds.
    """

    velocity: ScreenVelocityConfig
    reference_epoch_utc: str

    @model_validator(mode="after")
    def require_iso_epoch(self) -> Self:
        text = self.reference_epoch_utc
        if not _ISO_UTC_EPOCH.fullmatch(text):
            raise ValueError(
                f"reference_epoch_utc={text!r} must be an ISO 8601 UTC time "
                "written as YYYY-MM-DDTHH:MM:SS with an optional fraction"
            )
        try:
            _ = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(
                f"reference_epoch_utc={text!r} is not a calendar time: {exc}"
            ) from exc
        return self


def _omit_absent_fields(
    model: StrictFrozenModel,
    handler: SerializerFunctionWrapHandler,
    names: tuple[str, ...],
) -> object:
    """Dump ``model`` without the named fields that are ``None``.

    Fields added to an existing block must not change the dump of a document
    that does not use them: the dump is what ``jones_sha256`` and
    ``provenance_sha256`` hash.
    """
    data: object = handler(model)
    if isinstance(data, dict):
        mapping = cast(dict[str, object], data)
        for name in names:
            if getattr(model, name) is None:
                _ = mapping.pop(name, None)
    return cast(object, data)


def _require_choice(
    model: type[StrictFrozenModel], data: object, name: str, choices: str
) -> object:
    """Refuse a mapping without ``name``, naming the values it accepts.

    Pydantic's own message for a missing field is "Field required"; a required
    choice has no default on purpose, so the message must list the choices.  A
    mapping that also holds an unknown key is left to Pydantic, which reports
    the missing field and the unknown key together: raising here would hide the
    key, often the misspelt choice itself.
    """
    if isinstance(data, dict):
        keys = set(cast(dict[str, object], data))
        if name not in keys and keys <= set(model.model_fields):
            raise ValueError(f"{name} is required; set it to {choices}")
    return cast(object, data)


class ConstantTecModel(StrictFrozenModel, frozen=True):
    """One vertical electron column for the whole array.

    Produces an antenna-common but direction-varying phase, which cancels source
    by source on every baseline: alone, it changes no visibility.

    Parameters
    ----------
    vertical_tec_tecu
        The vertical column in TECU (``1 TECU = 1e16`` electrons m^-2).  A
        negative column is rejected at resolution.
    """

    kind: Literal["constant"]
    vertical_tec_tecu: _StrictFiniteFloat


class GradientTecModel(StrictFrozenModel, frozen=True):
    """A vertical column with a linear gradient across the array's sky.

    Two antennas looking at the same direction see different columns.  That is
    the minimal model that changes a visibility through the dispersive phase, and
    it is why this variant exists rather than being expressible as a constant.

    Parameters
    ----------
    vertical_tec_tecu
        The column at the array reference position, in TECU.
    gradient_east_tecu_per_km, gradient_north_tecu_per_km
        The gradient with topocentric East and North offset, in TECU per
        kilometre.  Signed.  At least one must be non-zero: a
        gradient model with no gradient is the constant model written the long
        way, and accepting it would let a document say ``gradient`` while meaning
        something else.
    evaluated_at
        What "per kilometre" is measured along.  ``pierce_point_shell``: the arc
        on the shell to the antenna's own pierce point.
        ``pierce_point_ground_projected``: that arc projected to the ground,
        ``R_E / (R_E + h)`` as long.  ``antenna``: the antenna's own offset, so
        each antenna has one vertical column for every direction.  Required: at
        20 degrees elevation the differential column of the ``antenna`` reading
        is 33 % larger than the shell reading's (350 km shell, baseline along
        the azimuth).

    Notes
    -----
    ``drift`` is accepted only with ``jones.Z.faraday_from_tec``.  Translating a
    linear gradient by ``v dt`` adds the uniform column ``-g . v dt``, which is
    common to every antenna for a given direction: through the dispersive phase
    it cancels in every correlation, and a configured effect that cannot change
    the run is refused.  Through a rotation measure derived from the column it
    turns the polarization of every antenna alike, and ``F C F^H`` rotates ``Q``
    and ``U``.
    """

    kind: Literal["gradient"]
    vertical_tec_tecu: _StrictFiniteFloat
    gradient_east_tecu_per_km: _StrictFiniteFloat = 0.0
    gradient_north_tecu_per_km: _StrictFiniteFloat = 0.0
    evaluated_at: Literal[
        "antenna", "pierce_point_ground_projected", "pierce_point_shell"
    ]
    drift: FrozenFlowDriftConfig | None = None

    @model_serializer(mode="wrap")
    def omit_absent_drift(self, handler: SerializerFunctionWrapHandler) -> object:
        return _omit_absent_fields(self, handler, ("drift",))

    @model_validator(mode="before")
    @classmethod
    def name_the_evaluation_points(cls, data: object) -> object:
        return _require_choice(
            cls,
            data,
            "evaluated_at",
            "'antenna', 'pierce_point_ground_projected' or 'pierce_point_shell'",
        )

    @model_validator(mode="after")
    def require_a_gradient(self) -> Self:
        if (
            self.gradient_east_tecu_per_km == 0.0
            and self.gradient_north_tecu_per_km == 0.0
        ):
            raise ValueError(
                "must set a non-zero 'gradient_east_tecu_per_km' or "
                "'gradient_north_tecu_per_km'; use kind: constant for a uniform "
                "screen"
            )
        return self


class FriedLengthStrength(StrictFrozenModel, frozen=True):
    """Screen strength as Fried's ``r0`` of the phase at a reference frequency.

    ``D_phi(r) = 6.8839 (r / r0)^(5/3)`` through the vertical column at
    ``reference_frequency_hz``; this sets the inertial-range amplitude.
    """

    kind: Literal["r0"]
    r0_m: _StrictPositiveFloat
    reference_frequency_hz: _StrictPositiveFloat


class DiffractiveScaleStrength(StrictFrozenModel, frozen=True):
    """Screen strength as the diffractive scale at a reference frequency.

    ``D_phi(r) = (r / r_diff)^(5/3)`` through the vertical column at
    ``reference_frequency_hz``: the separation at which the phase structure
    function is one rad^2 (Mevius et al. 2016).
    """

    kind: Literal["diffractive_scale"]
    diffractive_scale_m: _StrictPositiveFloat
    reference_frequency_hz: _StrictPositiveFloat


class DifferentialTecStrength(StrictFrozenModel, frozen=True):
    """Screen strength as the rms vertical-TEC difference at a separation.

    ``sqrt(D_TEC(separation_m)) = rms_tecu`` on the inertial-range power law.
    """

    kind: Literal["differential_tec_rms"]
    rms_tecu: _StrictPositiveFloat
    separation_m: _StrictPositiveFloat


TurbulenceStrengthConfig = Annotated[
    FriedLengthStrength | DiffractiveScaleStrength | DifferentialTecStrength,
    Field(discriminator="kind"),
]


class VonKarmanOuterScale(StrictFrozenModel, frozen=True):
    """A finite outer scale: ``Phi = A (kappa^2 + (2 pi / L_0)^2)^(-11/6)``."""

    kind: Literal["von_karman"]
    outer_scale_m: _StrictPositiveFloat


class KolmogorovOuterScale(StrictFrozenModel, frozen=True):
    """No outer scale: the pure ``kappa^(-11/3)`` law down to ``2 pi / L_max``.

    ``largest_scale_m`` is the largest scale the realisation models.  The
    structure function then falls short of the pure law by a relative
    ``(3 pi / K_D) (2 pi r / L_max)^(1/3) = 0.6706 (2 pi r / L_max)^(1/3)``
    (``K_D = 14.0534``): 7.2 % at 20 km for ``L_max = 1e8 m``, 12.4 % at 1 km
    for ``1e6 m``.  The shortfall falls only as ``L_max^(-1/3)``, so ``L_max``
    must be many orders of magnitude above the largest separation of interest
    (about ``1e12 m`` for 1 % at 20 km); wavenumbers are log-spaced, so that
    costs a few hundred more modes.
    """

    kind: Literal["kolmogorov"]
    largest_scale_m: _StrictPositiveFloat


OuterScaleConfig = Annotated[
    VonKarmanOuterScale | KolmogorovOuterScale,
    Field(discriminator="kind"),
]


class TurbulentTecModel(StrictFrozenModel, frozen=True):
    """A seeded Kolmogorov or von Karman vertical-TEC screen.

    The vertical column at a pierce point is ``vertical_tec_tecu`` plus the
    screen's fluctuation there.  See
    :mod:`radiosim.core.jones.ionosphere_screens` for the realisation.

    Parameters
    ----------
    vertical_tec_tecu
        The background column, TECU.  Non-negative.
    strength
        ``r0``, ``diffractive_scale`` or ``differential_tec_rms``; each sets the
        inertial-range amplitude of the spectrum.
    outer_scale
        ``von_karman`` (a finite ``L_0``) or ``kolmogorov`` (a largest modelled
        scale).  Required: the two give different screens at large separations.
    screen_plane
        ``ground_projected`` (arcs projected to the ground) or ``shell``
        (arcs on the shell, ``(R_E + h) / R_E`` times longer).  The screen's
        lengths and its drift velocity are measured in this plane.
    seed
        The realisation, an integer in ``[0, 2**63)``.
    drift
        Optional frozen-flow drift.  Absent is a static screen; an absent block
        is left out of the dump.
    """

    kind: Literal["turbulent"]
    vertical_tec_tecu: _StrictFiniteFloat
    strength: TurbulenceStrengthConfig
    outer_scale: OuterScaleConfig
    screen_plane: Literal["ground_projected", "shell"]
    seed: Annotated[int, Field(strict=True, ge=0, lt=2**63)]
    drift: FrozenFlowDriftConfig | None = None

    @model_serializer(mode="wrap")
    def omit_absent_drift(self, handler: SerializerFunctionWrapHandler) -> object:
        return _omit_absent_fields(self, handler, ("drift",))


class ThinShellSlantMapping(StrictFrozenModel, frozen=True):
    """Vertical to slant TEC by ``1 / cos z'`` on the file's own layer."""

    kind: Literal["thin_shell"]


class ModifiedSingleLayerSlantMapping(StrictFrozenModel, frozen=True):
    """The modified single-layer mapping (MSLM) of Schaer and CODE.

    ``F(z) = 1 / cos z'`` with ``sin z' = R sin(alpha z) / (R + H)``, ``R`` the
    file's base radius.  CODE's global maps are estimated with
    ``H = 506.7 km`` and ``alpha = 0.9782``, the fit to JPL's extended slab
    model; both are written here rather than assumed.  ``alpha = 1`` with ``H``
    the file's height is the thin shell.  The pierce point stays on the file's
    own layer: only the slant factor uses ``H`` and ``alpha``.
    """

    kind: Literal["modified_single_layer"]
    height_km: _StrictPositiveFloat
    alpha: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0.0, le=1.0)]


SlantMappingConfig = Annotated[
    ThinShellSlantMapping | ModifiedSingleLayerSlantMapping,
    Field(discriminator="kind"),
]


class IonexTecModel(StrictFrozenModel, frozen=True):
    """Vertical TEC from an IONEX 1.x global map file.

    The file's own single-layer height and base radius define the shell, so
    ``jones.Z.shell_height_km`` must not be written with this model.  The file
    enters the fingerprint by its SHA-256, not by its path.  See
    :mod:`radiosim.core.jones.ionex` for the reader and the interpolation.

    Parameters
    ----------
    file
        The IONEX file, resolved against the document's directory.
    time_interpolation
        ``rotated_linear`` (the standard's recommendation), ``linear``,
        ``rotated_nearest`` or ``nearest``.  Required: no scheme is a default.
    spatial_interpolation
        ``bilinear`` (the standard's 4-point formula) or ``nearest``.
    slant_mapping
        ``thin_shell`` or ``modified_single_layer`` (with its height and alpha).
        Required: a producer's maps may have been estimated with either.
    """

    kind: Literal["ionex"]
    file: Path
    time_interpolation: Literal[
        "rotated_linear", "linear", "rotated_nearest", "nearest"
    ]
    spatial_interpolation: Literal["bilinear", "nearest"]
    slant_mapping: SlantMappingConfig

    @model_validator(mode="before")
    @classmethod
    def name_the_slant_mappings(cls, data: object) -> object:
        return _require_choice(
            cls,
            data,
            "slant_mapping",
            "{kind: thin_shell} or {kind: modified_single_layer, height_km: ..., "
            "alpha: ...}",
        )


TecModelConfig = Annotated[
    ConstantTecModel | GradientTecModel | TurbulentTecModel | IonexTecModel,
    Field(discriminator="kind"),
]


class IonosphericFaradayOverrideConfig(StrictFrozenModel, frozen=True):
    """One per-antenna ionospheric rotation-measure override.

    Parameters
    ----------
    antenna
        The antenna **number** in the resolved instrument.  There is
        deliberately **no** ``feed`` field: an ionospheric rotation measure is a
        property of the line of sight, not of a receptor, and a feed index here
        would name something the physics does not have.
    rotation_measure_rad_m2
        The replacement rotation measure for that antenna, in rad m^-2.
    """

    antenna: int
    rotation_measure_rad_m2: _StrictFiniteFloat


class IonosphericFaradayConfig(StrictFrozenModel, frozen=True):
    """The optional Faraday sub-block of ``jones.Z``.

    Parameters
    ----------
    rotation_measure_rad_m2
        The array-wide ionospheric rotation measure ``RM_ion``, in rad m^-2.
        Used as written, in every direction and at every time: the total along
        the line of sight, computed with ``RMextract`` for example.  To derive it
        from the electron column and the geomagnetic field, write
        ``faraday_from_tec`` instead of ``faraday``.
    per_antenna
        Ordered per-antenna overrides, keyed by antenna number alone.

    Notes
    -----
    This is *ionospheric* rotation only.  A source's intrinsic rotation measure
    belongs to the sky model, is applied there, and composes with this one; the
    two live in different objects, so they cannot be configured twice by accident.
    """

    rotation_measure_rad_m2: _StrictFiniteFloat = 0.0
    per_antenna: tuple[IonosphericFaradayOverrideConfig, ...] = ()


class ObservationTimeFieldEpoch(StrictFrozenModel, frozen=True):
    """The field at each sample's own UTC date, secular variation included."""

    kind: Literal["observation_time"]


class FixedFieldEpoch(StrictFrozenModel, frozen=True):
    """The field frozen at one decimal year, for every sample.

    What a run that keeps a model's published epoch uses, 2025.0 for example.
    """

    kind: Literal["fixed"]
    decimal_year: _StrictFiniteFloat


FieldEpochConfig = Annotated[
    ObservationTimeFieldEpoch | FixedFieldEpoch,
    Field(discriminator="kind"),
]


class ScreenFieldHeight(StrictFrozenModel, frozen=True):
    """The field is read at the height of the screen's own thin shell."""

    kind: Literal["screen_height"]


class ExplicitFieldHeight(StrictFrozenModel, frozen=True):
    """The field is read where the line of sight reaches ``height_km``.

    The column still comes from the screen's shell: only the point at which
    ``B`` is evaluated moves along the ray.
    """

    kind: Literal["explicit"]
    height_km: _StrictPositiveFloat


FieldHeightConfig = Annotated[
    ScreenFieldHeight | ExplicitFieldHeight,
    Field(discriminator="kind"),
]


class FaradayFromTecConfig(StrictFrozenModel, frozen=True):
    """Ionospheric Faraday rotation derived from the slant TEC and the IGRF.

    ``RM = K_F sTEC B_par`` with ``K_F = 2.6312e-13`` rad m^-2 per (m^-2 T) and
    ``B_par`` the field along the line of sight at the pierce point, positive
    toward the observer.  A positive ``RM`` raises the IAU position angle by
    ``RM lambda^2``.  See :mod:`radiosim.core.jones.geomagnetic`.

    Parameters
    ----------
    field_model
        ``igrf14``: the 14th generation International Geomagnetic Reference
        Field, 1900.0 to 2030.0.
    field_epoch
        ``{kind: observation_time}`` reads the field at each sample's date, with
        the secular variation; ``{kind: fixed, decimal_year: ...}`` freezes it.
    pierce_point_coordinates
        ``geocentric``: the pierce point on the thin shell's own spherical Earth,
        the site at its geocentric latitude.  ``geodetic``: the point where the
        true ray from the WGS84 site reaches the height above the ellipsoid.
    field_height
        ``{kind: screen_height}`` or ``{kind: explicit, height_km: ...}``.
    slant_tec
        Which slant factor ``sTEC`` carries in ``RM``: ``screen_slant_mapping``
        (the same column as the dispersive phase) or ``thin_shell``.  Required
        with an ``ionex`` ``modified_single_layer`` mapping, the one screen on
        which the two differ, and refused elsewhere.
    """

    field_model: Literal["igrf14"]
    field_epoch: FieldEpochConfig
    pierce_point_coordinates: Literal["geocentric", "geodetic"]
    field_height: FieldHeightConfig
    slant_tec: Literal["screen_slant_mapping", "thin_shell"] | None = None

    @model_validator(mode="before")
    @classmethod
    def name_the_choices(cls, data: object) -> object:
        for name, choices in (
            ("field_model", "igrf14"),
            (
                "field_epoch",
                "{kind: observation_time} or {kind: fixed, decimal_year: ...}",
            ),
            ("pierce_point_coordinates", "'geocentric' or 'geodetic'"),
            (
                "field_height",
                "{kind: screen_height} or {kind: explicit, height_km: ...}",
            ),
        ):
            data = _require_choice(cls, data, name, choices)
        return data

    @model_serializer(mode="wrap")
    def omit_absent_slant(self, handler: SerializerFunctionWrapHandler) -> object:
        return _omit_absent_fields(self, handler, ("slant_tec",))


class IonosphereSharedGeometryTolerance(StrictFrozenModel, frozen=True):
    """The error ``jones.Z`` accepts from ``antenna_geometry: array_reference``.

    Parameters
    ----------
    slant_tec_tecu
        The largest error of an antenna's slant column, in TECU; a baseline can
        have twice it.  One TECU is ``8.45e9 / nu[Hz]`` radians of phase, and at
        most 0.18 rad m^-2 of a rotation measure derived from the column, for a
        70 microtesla field.
    """

    slant_tec_tecu: _StrictPositiveFloat


class IonosphereTermConfig(StrictFrozenModel, frozen=True):
    """The ``Z`` term: ionospheric dispersive phase and Faraday rotation.

    ``Z_p(s, nu) = exp(+2 pi i k_TEC sTEC / nu) F(RM_ion lambda^2)``: the
    plasma's refractive index is below one, so the dispersive factor is a
    phase *advance* (positive phase for a positive slant TEC).

    Parameters
    ----------
    tec
        The vertical-TEC model: ``constant``, ``gradient``, ``turbulent`` (a
        seeded screen, optionally drifting) or ``ionex`` (IONEX 1.x maps).
    antenna_geometry
        Whose slant factor and elevation floor each antenna gets.  Required,
        with no default.  ``per_antenna`` is the antenna's own;
        ``array_reference`` is the array reference position's for every antenna.
        Pierce points are each antenna's own under both.
    array_reference_tolerance
        The largest error accepted from ``array_reference``, and required with it.
        The run is refused when the largest error possible for one of its
        antennas and directions exceeds it.
    shell_height_km
        The thin shell's height above the surface, in kilometres.  350 km is the
        conventional value and the default.  Not written with ``ionex``, whose
        file defines its own shell.
    minimum_elevation_deg
        The elevation below which this run declines to evaluate the thin-shell
        mapping.  Required for the same reason as on ``T``.  Unlike ``T``'s
        ``1 / sin(el)``, the slant factor is *bounded* at the horizon -- about
        3.14 for a 350 km shell -- so what fails at low elevation is the
        thin-shell approximation rather than the arithmetic.
    faraday
        A configured rotation measure, used as written.  Optional; with neither
        Faraday block ``Z`` is a scalar phase and commutes with everything.
    faraday_from_tec
        A rotation measure derived from this block's own slant column and the
        geomagnetic field.  Optional, and exclusive with ``faraday``; an absent
        block is left out of the dump.
    """

    tec: TecModelConfig
    antenna_geometry: Literal["per_antenna", "array_reference"]
    array_reference_tolerance: IonosphereSharedGeometryTolerance | None = None
    shell_height_km: _StrictPositiveFloat = 350.0
    minimum_elevation_deg: Annotated[
        float, Field(strict=True, allow_inf_nan=False, ge=0.0, lt=90.0)
    ]
    faraday: IonosphericFaradayConfig | None = None
    faraday_from_tec: FaradayFromTecConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def name_the_antenna_geometry(cls, data: object) -> object:
        return _require_choice(cls, data, "antenna_geometry", _GEOMETRY_CHOICES)

    @model_serializer(mode="wrap")
    def omit_absent_derivation(self, handler: SerializerFunctionWrapHandler) -> object:
        return _omit_absent_fields(
            self, handler, ("faraday_from_tec", "array_reference_tolerance")
        )

    @model_validator(mode="after")
    def require_tolerance_exactly_when_shared(self) -> Self:
        _require_tolerance_exactly_when_shared(
            self.antenna_geometry, self.array_reference_tolerance, "slant_tec_tecu"
        )
        return self

    @model_validator(mode="after")
    def require_one_reading_of_the_rotation(self) -> Self:
        derived = self.faraday_from_tec
        if derived is not None and self.faraday is not None:
            raise ValueError(
                "faraday and faraday_from_tec are two readings of one rotation "
                "measure; write the configured value or derive it, not both"
            )
        tec = self.tec
        if (
            isinstance(tec, GradientTecModel)
            and tec.drift is not None
            and derived is None
        ):
            raise ValueError(
                "a gradient's drift adds a uniform column, which changes no "
                "visibility through the dispersive phase; it is accepted only with "
                "faraday_from_tec, where it rotates the polarization"
            )
        if derived is None:
            return self
        differs = (
            isinstance(tec, IonexTecModel)
            and tec.slant_mapping.kind == "modified_single_layer"
        )
        if differs and derived.slant_tec is None:
            raise ValueError(
                "faraday_from_tec.slant_tec is required with slant_mapping "
                "modified_single_layer; set it to 'screen_slant_mapping' or "
                "'thin_shell'"
            )
        if not differs and derived.slant_tec is not None:
            raise ValueError(
                "faraday_from_tec.slant_tec is read only with an ionex "
                "modified_single_layer slant_mapping; every other screen has the "
                "thin shell's slant factor, so delete it"
            )
        return self

    @model_validator(mode="after")
    def refuse_a_second_shell_for_ionex(self) -> Self:
        if self.tec.kind == "ionex" and "shell_height_km" in self.model_fields_set:
            raise ValueError(
                "shell_height_km must not be set with tec.kind: ionex; the IONEX "
                "file's own HGT1 and BASE RADIUS define the shell"
            )
        return self


# ------------------------------------------------------------------------- M


class BaselineErrorOverrideConfig(StrictFrozenModel, frozen=True):
    """One baseline's closure error, keyed by its ordered antenna-number pair.

    Parameters
    ----------
    antennas
        The ordered pair, exactly as the resolved baseline selection carries it
        (``ant1 <= ant2``).  The reversed pair is a *different* key and is
        rejected rather than silently read as the conjugate baseline: a
        configuration that names ``[1, 0]`` has not said whether it means the
        conjugate error, and inventing an answer is not acceptable.
    matrix
        The ``2x2`` complex error, as ``[[m00, m01], [m10, m11]]`` with each
        entry an ``[re, im]`` pair or a bare real number.  Each entry multiplies
        the correlation of the same name, so the value that changes nothing is
        ``1`` in **every** entry -- not the identity matrix, whose off-diagonal
        zeros would null both cross-hands.
    """

    antennas: tuple[
        Annotated[int, Field(strict=True, ge=0)],
        Annotated[int, Field(strict=True, ge=0)],
    ]
    matrix: ComplexMatrix2x2


class BaselineErrorTermConfig(StrictFrozenModel, frozen=True):
    """The ``M`` term: per-baseline multiplicative closure error.

    ``V_pq -> M_pq (*) V_pq``, a Hadamard product on the finished ``2x2``
    correlation matrix rather than a factor in the antenna chain -- which is why
    ``M`` breaks closure and every per-antenna term does not (invariant I11).

    Parameters
    ----------
    matrix
        The optional array-wide default, applied to every selected baseline.
    per_baseline
        Optional per-baseline overrides, each beating the default for the pair
        it names.  A baseline named by neither carries ``[[1, 1], [1, 1]]`` and
        is untouched.

    Notes
    -----
    There is no "enabled" flag and no way to write an ``M`` that does nothing: a
    block whose every resolved entry is ``1`` -- including a block that
    configures neither field -- is rejected at resolution as an identity.
    """

    matrix: ComplexMatrix2x2 | None = None
    per_baseline: tuple[BaselineErrorOverrideConfig, ...] = ()


# ------------------------------------------------------------------------- Q


#: The terms that can delay the signal within a channel, in chain order.
BandwidthDelayTerm: TypeAlias = Literal["Rc", "Kd", "X", "T", "Z"]


class SmearingTermConfig(StrictFrozenModel, frozen=True):
    """The ``Q`` term: time and bandwidth smearing.

    ``Q_pqs = sinc(pi dnu tau_res) sinc(pi dt nu_f)``.

    Parameters
    ----------
    bandwidth_smearing, time_smearing
        Which envelopes are active.  Both are **required** and neither has a
        default, for the same reason ``P.enabled`` is required: which mechanism
        a run models is a scientific decision, and a default would silently make
        it RadioSim's.  Both ``false`` parses and is then rejected at resolution.
    bandwidth_delay_terms
        Which of the run's non-geometric delay terms decorrelate the band within
        a channel, beside the geometric delay: any of ``Rc``, ``Kd``, ``X``,
        ``T`` and ``Z``, or ``[]`` for none.  Listing a term says its delay acts
        on the signal before it is channelized; leaving it out says it is a
        phase per channel, applied at the channel centre only.  Required when
        ``bandwidth_smearing`` is on and the run carries a delay in one of the
        five, and refused when nothing would read it.  With ``Rc``, ``X`` or a
        ``Kd`` whose two feeds differ, the bandwidth factor differs between the
        products of two feeds.

    Notes
    -----
    There is deliberately no ``channel_width_hz`` and no ``integration_time_s``
    here.  ``dnu`` is the run's own resolved per-channel width and ``dt`` its
    resolved per-sample integration time; a field for either would be a second,
    contradictable statement of something the observation configuration already
    fixes, and a simulation that smeared over a bandwidth different from the one
    it reports in its own result would be exactly the fabrication.
    """

    bandwidth_smearing: bool
    time_smearing: bool
    bandwidth_delay_terms: tuple[BandwidthDelayTerm, ...] | None = None

    @field_validator("bandwidth_delay_terms", mode="after")
    @classmethod
    def name_each_delay_term_once(
        cls, value: tuple[BandwidthDelayTerm, ...] | None
    ) -> tuple[BandwidthDelayTerm, ...] | None:
        """Refuse a repeated name and keep chain order, whatever order was typed."""
        if value is None:
            return None
        if len(set(value)) != len(value):
            raise ValueError("names a term more than once")
        order: tuple[BandwidthDelayTerm, ...] = get_args(BandwidthDelayTerm)
        return tuple(sorted(value, key=order.index))

    @model_serializer(mode="wrap")
    def omit_absent_delay_terms(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Leave an absent ``bandwidth_delay_terms`` out of every dump."""
        return _omit_absent(handler(self), self, ("bandwidth_delay_terms",))


# --------------------------------------------------------- the value convention
#
# One pair of functions per governed term: ``_<term>_is_complex`` decides whether
# the block carries a value whose meaning the convention changes, and
# ``_conjugated_<term>`` returns the block with every such value conjugated.
# Both read exactly the same fields, so the rule and the conversion cannot drift.

_BandpassModel: TypeAlias = BandpassPolynomialModel | BandpassTabulatedModel
_LeakageModel: TypeAlias = (
    ExplicitLeakageModel
    | IXRLeakageModel
    | FrequencyPolynomialLeakageModel
    | ExplicitFeedLeakage
    | IXRFeedLeakage
    | FrequencyPolynomialFeedLeakage
)


def _gain_is_complex(block: GainTermConfig) -> bool:
    """``G`` is complex when any written ``phase_error_rad`` is not zero.

    The amplitude error, the elevation curve and every time model are real
    factors (the sinusoidal ``phase_rad`` is the phase of a real modulation),
    so none of them is affected by the convention.
    """
    return _is_nonzero_phase(block.phase_error_rad) or any(
        _is_nonzero_phase(entry.phase_error_rad) for entry in block.per_antenna
    )


def _conjugated_gain(block: GainTermConfig) -> GainTermConfig:
    """Return ``G`` with every written phase negated: ``g -> conj(g)``."""
    return block.model_copy(
        update={
            "phase_error_rad": _negate_phase(block.phase_error_rad),
            "per_antenna": tuple(
                entry.model_copy(
                    update={
                        "phase_error_rad": None
                        if entry.phase_error_rad is None
                        else _negate_phase(entry.phase_error_rad)
                    }
                )
                for entry in block.per_antenna
            ),
        }
    )


def _bandpass_model_is_complex(model: _BandpassModel) -> bool:
    values = (
        model.coefficients
        if isinstance(model, BandpassPolynomialModel)
        else model.gains
    )
    return any(_has_imaginary_part(value) for value in values)


def _conjugated_bandpass_model(model: _BandpassModel) -> _BandpassModel:
    if isinstance(model, BandpassPolynomialModel):
        return model.model_copy(
            update={
                "coefficients": tuple(
                    _conjugate_value(value) for value in model.coefficients
                )
            }
        )
    return model.model_copy(
        update={"gains": tuple(_conjugate_value(value) for value in model.gains)}
    )


def _bandpass_is_complex(block: BandpassTermConfig) -> bool:
    """``B`` is complex when any coefficient or node gain has an imaginary part.

    The polynomial variable ``x`` is real, so conjugating the coefficients
    conjugates ``b(nu)`` at every frequency; the spline of a tabulated model
    interpolates the real and imaginary parts separately, so conjugating the
    node gains conjugates the interpolant.
    """
    return _bandpass_model_is_complex(block.model) or any(
        _bandpass_model_is_complex(entry.model) for entry in block.per_antenna
    )


def _conjugated_bandpass(block: BandpassTermConfig) -> BandpassTermConfig:
    return block.model_copy(
        update={
            "model": _conjugated_bandpass_model(block.model),
            "per_antenna": tuple(
                entry.model_copy(
                    update={"model": _conjugated_bandpass_model(entry.model)}
                )
                for entry in block.per_antenna
            ),
        }
    )


def _crosshand_is_complex(block: CrosshandTermConfig) -> bool:
    """``X`` is complex when any written ``phase_rad`` is not zero.

    ``delay_s`` is a delay in seconds, read in the internal convention under
    either setting, exactly as ``Kd.delay_s`` is, so a delay-only ``X`` needs
    no convention.
    """
    return _is_nonzero_phase(block.phase_rad) or any(
        _is_nonzero_phase(entry.phase_rad) for entry in block.per_antenna
    )


def _conjugated_crosshand(block: CrosshandTermConfig) -> CrosshandTermConfig:
    """Return ``X`` with every written ``phase_rad`` negated, delays unchanged."""
    return block.model_copy(
        update={
            "phase_rad": _negate_phase(block.phase_rad),
            "per_antenna": tuple(
                entry.model_copy(
                    update={
                        "phase_rad": None
                        if entry.phase_rad is None
                        else _negate_phase(entry.phase_rad)
                    }
                )
                for entry in block.per_antenna
            ),
        }
    )


def _leakage_model_is_complex(model: _LeakageModel) -> bool:
    if isinstance(model, ExplicitFeedLeakage):
        return _has_imaginary_part(model.d)
    if isinstance(model, ExplicitLeakageModel):
        return _has_imaginary_part(model.d0) or _has_imaginary_part(model.d1)
    if isinstance(model, (IXRLeakageModel, IXRFeedLeakage)):
        return _is_nonzero_phase(model.phase_rad)
    if isinstance(model, FrequencyPolynomialFeedLeakage):
        return any(_has_imaginary_part(value) for value in model.coefficients)
    return any(
        _has_imaginary_part(value)
        for value in (*model.coefficients0, *model.coefficients1)
    )


def _conjugated_leakage_model(model: _LeakageModel) -> _LeakageModel:
    if isinstance(model, ExplicitFeedLeakage):
        return model.model_copy(update={"d": _conjugate_value(model.d)})
    if isinstance(model, ExplicitLeakageModel):
        return model.model_copy(
            update={
                "d0": _conjugate_value(model.d0),
                "d1": _conjugate_value(model.d1),
            }
        )
    if isinstance(model, (IXRLeakageModel, IXRFeedLeakage)):
        # ``d0 = |d| e^{i phi}`` and ``d1 = conj(d0)``: negating ``phi``
        # conjugates both feeds and keeps the matrix Hermitian.
        return model.model_copy(update={"phase_rad": _negate_phase(model.phase_rad)})
    if isinstance(model, FrequencyPolynomialFeedLeakage):
        return model.model_copy(
            update={
                "coefficients": tuple(
                    _conjugate_value(value) for value in model.coefficients
                )
            }
        )
    return model.model_copy(
        update={
            "coefficients0": tuple(
                _conjugate_value(value) for value in model.coefficients0
            ),
            "coefficients1": tuple(
                _conjugate_value(value) for value in model.coefficients1
            ),
        }
    )


def _leakage_is_complex(block: LeakageTermConfig) -> bool:
    """``D`` is complex when any leakage has an imaginary part or an ``ixr`` phase.

    An ``explicit`` value or a ``frequency_polynomial`` coefficient counts when
    its imaginary part is not zero, an ``ixr`` model when its ``phase_rad`` is
    not zero (an ``ixr`` model with zero phase is real on both feeds).
    """
    return _leakage_model_is_complex(block.d_terms) or any(
        _leakage_model_is_complex(entry.d_term) for entry in block.per_antenna
    )


def _conjugated_leakage(block: LeakageTermConfig) -> LeakageTermConfig:
    return block.model_copy(
        update={
            "d_terms": _conjugated_leakage_model(block.d_terms),
            "per_antenna": tuple(
                entry.model_copy(
                    update={"d_term": _conjugated_leakage_model(entry.d_term)}
                )
                for entry in block.per_antenna
            ),
        }
    )


def _closure_matrix_is_complex(matrix: ComplexMatrix2x2) -> bool:
    return any(_has_imaginary_part(entry) for row in matrix for entry in row)


def _conjugated_closure_matrix(matrix: ComplexMatrix2x2) -> ComplexMatrix2x2:
    return (
        (_conjugate_value(matrix[0][0]), _conjugate_value(matrix[0][1])),
        (_conjugate_value(matrix[1][0]), _conjugate_value(matrix[1][1])),
    )


def _closure_is_complex(block: BaselineErrorTermConfig) -> bool:
    """``M`` is complex when any matrix entry has an imaginary part.

    The written value converts by an entry-wise conjugate for the same baseline
    key and the same correlation: RadioSim's writer maps every correlation onto
    the pyuvdata domain by plain conjugation, with ``ant1 = p``, ``ant2 = q``
    and no label swap.
    """
    return (block.matrix is not None and _closure_matrix_is_complex(block.matrix)) or (
        any(_closure_matrix_is_complex(entry.matrix) for entry in block.per_baseline)
    )


def _conjugated_closure(block: BaselineErrorTermConfig) -> BaselineErrorTermConfig:
    return block.model_copy(
        update={
            "matrix": None
            if block.matrix is None
            else _conjugated_closure_matrix(block.matrix),
            "per_baseline": tuple(
                entry.model_copy(
                    update={"matrix": _conjugated_closure_matrix(entry.matrix)}
                )
                for entry in block.per_baseline
            ),
        }
    )


#: What each governed term counts as complex, for the rejection messages.
_COMPLEX_VALUE_DESCRIPTIONS: dict[str, str] = {
    "G": "a non-zero phase_error_rad",
    "B": "a coefficient or node gain with a non-zero imaginary part",
    "X": "a non-zero phase_rad",
    "D": "a leakage with a non-zero imaginary part or a non-zero ixr phase_rad",
    "M": "a matrix entry with a non-zero imaginary part",
}


# ------------------------------------------------------------------- the section


class JonesConfig(StrictFrozenModel, frozen=True):
    """The ``jones:`` section: which Jones terms this run enables.

    Every term field is optional and defaults to ``None``.  A ``None`` term is
    not resolved, not constructed, and not in the optional chain, and adds no
    Jones component to the scientific fingerprint.  Always-present beam,
    receptor, reporting-basis, and geometric factors remain independent.

    A present-but-empty section (``jones: {}``) is rejected at resolution
    rather than treated as absent, because writing an empty section is a
    statement of intent that the file does not carry out, and silently accepting
    it would hide a deleted term or a mis-indented key.

    ``value_convention`` is not a term.  It is required when
    :attr:`complex_valued_terms` is not empty and rejected when it is; see the
    module docstring for the two values.
    """

    G: GainTermConfig | None = None
    B: BandpassTermConfig | None = None
    Rc: CableReflectionTermConfig | None = None
    Kd: DelayTermConfig | None = None
    X: CrosshandTermConfig | None = None
    D: LeakageTermConfig | None = None
    T: TroposphereTermConfig | None = None
    Z: IonosphereTermConfig | None = None
    M: BaselineErrorTermConfig | None = None
    Q: SmearingTermConfig | None = None
    value_convention: JonesValueConvention | None = None

    @property
    def complex_valued_terms(self) -> tuple[str, ...]:
        """Return the governed term letters whose block carries a complex value.

        In :data:`VALUE_CONVENTION_TERMS` order.  The rule reads the values as
        written, array-wide default and overrides alike, and does not ask
        whether an override hides a default from every antenna: configuration
        validation does not know the instrument.  A phase written as ``0`` or
        ``-0.0`` and an imaginary part written as ``0`` are real.  No governed
        term draws random values or reads values from a file, so the written
        values are the whole input.

        * ``G``: a non-zero ``phase_error_rad``.
        * ``B``: a polynomial coefficient or tabulated gain with a non-zero
          imaginary part.
        * ``X``: a non-zero ``phase_rad`` (``delay_s`` does not count).
        * ``D``: an ``explicit`` value or ``frequency_polynomial`` coefficient
          with a non-zero imaginary part, or an ``ixr`` model with a non-zero
          ``phase_rad``.
        * ``M``: a matrix entry with a non-zero imaginary part.
        """
        checks = (
            ("G", self.G is not None and _gain_is_complex(self.G)),
            ("B", self.B is not None and _bandpass_is_complex(self.B)),
            ("X", self.X is not None and _crosshand_is_complex(self.X)),
            ("D", self.D is not None and _leakage_is_complex(self.D)),
            ("M", self.M is not None and _closure_is_complex(self.M)),
        )
        return tuple(letter for letter, is_complex in checks if is_complex)

    @model_validator(mode="after")
    def require_value_convention_exactly_when_it_matters(self) -> Self:
        complex_terms = self.complex_valued_terms
        if complex_terms and self.value_convention is None:
            named = "; ".join(
                f"jones.{letter} has {_COMPLEX_VALUE_DESCRIPTIONS[letter]}"
                for letter in complex_terms
            )
            raise ValueError(
                f"jones.value_convention is required because {named}. Set it to "
                "'casa_disk' (RadioSim's internal convention, which is what CASA "
                "reads from the Measurement Set and UVFITS files RadioSim writes) "
                "or 'pyuvdata' (the convention of a pyuvdata UVData object, UVH5 "
                "and hera_sim, whose complex G, B, D and M values are conjugated "
                "and whose X phases are negated before use). There is no default."
            )
        if not complex_terms and self.value_convention is not None:
            raise ValueError(
                f"jones.value_convention is set to {self.value_convention!r}, but "
                "no jones.G, jones.B, jones.X, jones.D or jones.M value in this "
                "document has a phase or an imaginary part, so the convention "
                "cannot change this run; remove the field. It governs only those "
                "values: delays in seconds and every Rc, Kd, P, T, Z and Q value "
                "are read the same way under either setting."
            )
        return self

    def in_internal_convention(self) -> JonesConfig:
        """Return this section with every governed value in the internal convention.

        ``casa_disk`` and ``None`` return ``self`` unchanged, so a run that does
        not use ``pyuvdata`` builds its matrices from the very objects it parsed.
        ``pyuvdata`` returns a copy whose complex ``G``, ``B``, ``D`` and ``M``
        values are conjugated and whose ``X`` phases are negated, recorded as
        ``casa_disk`` so that converting it again changes nothing.  This is the
        only conversion: :func:`~radiosim.core.jones_terms.resolve_jones_terms`
        builds every term from its result, so every consumer sees one set of
        values.
        """
        if self.value_convention != "pyuvdata":
            return self
        update: dict[str, object] = {"value_convention": "casa_disk"}
        if self.G is not None:
            update["G"] = _conjugated_gain(self.G)
        if self.B is not None:
            update["B"] = _conjugated_bandpass(self.B)
        if self.X is not None:
            update["X"] = _conjugated_crosshand(self.X)
        if self.D is not None:
            update["D"] = _conjugated_leakage(self.D)
        if self.M is not None:
            update["M"] = _conjugated_closure(self.M)
        return self.model_copy(update=update)

    @property
    def configured_terms(self) -> tuple[str, ...]:
        """Return the configured term letters, in canonical chain order.

        The nine chain letters first, in the order they compose, then the two
        baseline-dependent ones, which are not in the chain at all.
        """
        return tuple(
            letter
            for letter in JONES_TERM_LETTERS
            if getattr(self, letter, None) is not None
        )
