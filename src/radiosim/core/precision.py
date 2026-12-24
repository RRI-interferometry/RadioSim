# radiosim/core/precision.py
"""Precision configuration for RadioSim simulations.

The phase path -- baseline vectors, source-position storage and conversion,
direction cosines, the phase argument and the phasor -- is ``float64`` /
``complex128`` under every configuration and has no precision key.  The keys
here set what is dispatched: compute (``default``), Jones-chain and visibility
accumulation, output, and sky-model storage of flux, spectral index and HEALPix
maps.

Supported precision levels:
- float32/complex64: Single precision (~7 decimal digits)
- float64/complex128: Double precision (~15 decimal digits) - DEFAULT
- float128/complex256: Extended precision (~34 digits) - NumPy only, slow

Presets are named by content:

- ``single``: float32 everywhere except the float64 phase path
- ``mixed``: float64 phase path and accumulation, float32 elsewhere
- ``double``: float64 everywhere, HEALPix map storage included
- ``extended``: float128 where available

The removed names ``fast``, ``standard``, ``precise`` and ``ultra`` are rejected
with the replacement named.

Examples
--------
>>> from radiosim.core.precision import PrecisionConfig
>>> precision = PrecisionConfig.double()
>>> precision = PrecisionConfig.mixed()
>>> precision = PrecisionConfig(default="float64", output="float32")

In Simulator (illustrative; each call needs a configuration document on
disk):

.. code-block:: python

    from radiosim import Simulator
    from radiosim.io import SimulationOverrides

    sim = Simulator.from_yaml(
        "config.yaml",
        overrides=SimulationOverrides(
            backend="jax", jax_device="cpu", precision="mixed"
        ),
    )
    sim = Simulator.from_yaml(
        "config.yaml",
        overrides=SimulationOverrides(
            backend="numpy", precision=PrecisionConfig.extended()
        ),
    )

A backend rejects a precision it cannot honor: ``float128`` is unavailable on
some platforms, and the JAX backend supports ``float32``/``float64`` only.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Final, Literal, LiteralString, cast, get_args

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic._internal._model_construction import ModelMetaclass
from pydantic_core import InitErrorDetails, PydanticCustomError
from pydantic_core.core_schema import ErrorType

# =============================================================================
# Precision Level Type
# =============================================================================

PrecisionLevel = Literal["float32", "float64", "float128"]

# Valid precision strings for validation
VALID_PRECISIONS = {"float32", "float64", "float128"}


# =============================================================================
# Platform-specific dtype detection
# =============================================================================


def _check_float128_support() -> bool:
    """Check if float128 is available on this platform."""
    try:
        # Try to create a float128 array
        arr = np.array([1.0], dtype=np.float128)
        # Verify it's actually extended precision, not just an alias
        return arr.dtype.itemsize > 8
    except (TypeError, AttributeError):
        return False


def _check_complex256_support() -> bool:
    """Check if complex256 is available on this platform."""
    try:
        arr = np.array([1.0 + 1.0j], dtype=np.complex256)
        return arr.dtype.itemsize > 16
    except (TypeError, AttributeError):
        return False


# Platform capabilities (evaluated once at import)
FLOAT128_AVAILABLE = _check_float128_support()
COMPLEX256_AVAILABLE = _check_complex256_support()


# =============================================================================
# Dtype Mapping
# =============================================================================


def get_real_dtype(precision: PrecisionLevel, backend: str = "numpy") -> Any:
    """Get the real (non-complex) dtype for a precision level.

    Parameters
    ----------
    precision : str
        Precision level: "float32", "float64", or "float128"
    backend : str
        Backend name for compatibility checking

    Returns
    -------
    dtype
        NumPy or backend-specific dtype

    Raises
    ------
    ValueError
        If precision level is not supported on this backend
    """
    if precision == "float32":
        return np.float32
    elif precision == "float64":
        return np.float64
    elif precision == "float128":
        if backend in ("jax", "dask"):
            warnings.warn(
                f"float128 not supported on {backend} backend. "
                "Falling back to float64.",
                UserWarning,
                stacklevel=2,
            )
            return np.float64
        if not FLOAT128_AVAILABLE:
            warnings.warn(
                "float128 not available on this platform. Falling back to float64.",
                UserWarning,
                stacklevel=2,
            )
            return np.float64
        return np.float128
    else:
        raise ValueError(f"Unknown precision level: {precision}")


def get_complex_dtype(precision: PrecisionLevel, backend: str = "numpy") -> Any:
    """Get the complex dtype for a precision level.

    Parameters
    ----------
    precision : str
        Precision level: "float32", "float64", or "float128"
    backend : str
        Backend name for compatibility checking

    Returns
    -------
    dtype
        NumPy or backend-specific complex dtype
    """
    if precision == "float32":
        return np.complex64
    elif precision == "float64":
        return np.complex128
    elif precision == "float128":
        if backend in ("jax", "dask"):
            warnings.warn(
                f"complex256 not supported on {backend} backend. "
                "Falling back to complex128.",
                UserWarning,
                stacklevel=2,
            )
            return np.complex128
        if not COMPLEX256_AVAILABLE:
            warnings.warn(
                "complex256 not available on this platform. "
                "Falling back to complex128.",
                UserWarning,
                stacklevel=2,
            )
            return np.complex128
        return np.complex256
    else:
        raise ValueError(f"Unknown precision level: {precision}")


def get_dtype_size(precision: PrecisionLevel, complex_type: bool = False) -> int:
    """Get the size in bytes for a precision level.

    Parameters
    ----------
    precision : str
        Precision level
    complex_type : bool
        If True, return size for complex type

    Returns
    -------
    int
        Size in bytes
    """
    sizes = {
        "float32": (4, 8),  # real, complex
        "float64": (8, 16),
        "float128": (16, 32),
    }
    return sizes[precision][1 if complex_type else 0]


# =============================================================================
# Fixed phase-path precision
# =============================================================================

#: The phase path is ``float64`` under every preset, fixed in code: baseline
#: vectors, source-position storage and the solver's conversion of it,
#: direction cosines, the phase argument and the phasor (``complex128``).
#: There is no precision key for it.
PHASE_PATH_REAL_DTYPE: Final = np.float64
PHASE_PATH_COMPLEX_DTYPE: Final = np.complex128


# =============================================================================
# Exact constants at the working precision
# =============================================================================


def prefactor_dtype(dtype: Any) -> np.dtype:
    """Return the dtype a scalar prefactor is formed in for values of ``dtype``.

    Prefactors (unit and brightness factors, frequency ratios, logarithms of
    frequencies) have always been formed in ``float64``; values stored wider
    (the ``extended`` preset's ``long double`` where it is wider than
    ``float64``) take them at their own width, so the factor does not round the
    values to ``float64``. Narrower values keep ``float64`` prefactors, which
    keeps the ``single``, ``mixed`` and ``double`` arithmetic as it was.
    """
    resolved = np.dtype(dtype)
    if resolved.kind != "f":
        raise TypeError(f"prefactor_dtype needs a real float dtype, got {resolved}.")
    return np.dtype(np.result_type(np.float64, resolved))


def exact_fraction(value: Any) -> Fraction:
    """Return the exact rational value of a finite float (any width).

    ``value`` may be a Python float, a NumPy floating scalar or a 0-d array; a
    ``long double`` is read through its own ``as_integer_ratio``, never through
    ``float64``.
    """
    scalar = np.asarray(value)[()]
    if not isinstance(scalar, np.floating | float):
        scalar = np.float64(scalar)
    if not np.isfinite(scalar):
        raise ValueError(f"exact_fraction needs a finite value, got {value!r}.")
    numerator, denominator = scalar.as_integer_ratio()
    return Fraction(numerator, denominator)


def round_fraction(value: Fraction, dtype: Any) -> np.floating[Any]:
    """Round an exact rational once, to nearest even, to the float ``dtype``.

    The result is the correctly rounded ``dtype`` value of ``value`` for every
    binary float NumPy has (``float16`` to a quad ``long double``), formed in
    integer arithmetic so no intermediate ``float64`` is involved. Values whose
    result would be subnormal, zero by underflow, or overflow are refused.
    """
    resolved = np.dtype(dtype)
    if resolved.kind != "f":
        raise TypeError(f"round_fraction needs a real float dtype, got {resolved}.")
    scalar_type = resolved.type
    if value == 0:
        return scalar_type(0)
    info = np.finfo(resolved)
    precision = int(info.nmant) + 1
    negative = value < 0
    numerator = abs(value.numerator)
    denominator = value.denominator
    # Choose ``shift`` so that 2**(precision-1) <= value * 2**shift < 2**precision.
    shift = precision - 1 - (numerator.bit_length() - denominator.bit_length())
    while True:
        if shift >= 0:
            quotient, remainder = divmod(numerator << shift, denominator)
            divisor = denominator
        else:
            divisor = denominator << -shift
            quotient, remainder = divmod(numerator, divisor)
        if quotient >= 1 << precision:
            shift -= 1
        elif quotient < 1 << (precision - 1):
            shift += 1
        else:
            break
    twice = 2 * remainder
    if twice > divisor or (twice == divisor and quotient & 1):
        quotient += 1
    exponent = quotient.bit_length() - 1 - shift
    if exponent < int(info.minexp) or exponent > int(info.maxexp) - 1:
        raise ValueError(
            f"round_fraction: {float(value)!r} is outside the normal range of "
            f"{resolved}."
        )
    # Assemble the integer significand a few bits at a time (at most 32, and
    # fewer than the format's own significand, so each chunk and the chunk
    # radix are exact in ``dtype`` and in float64): every partial value is a
    # prefix of ``quotient`` and fits in ``precision`` bits, so each step is
    # exact, and so is the power-of-two scaling.
    chunk_bits = min(32, int(info.nmant))
    mask = (1 << chunk_bits) - 1
    chunks: list[int] = []
    remaining = quotient
    while remaining:
        chunks.append(remaining & mask)
        remaining >>= chunk_bits
    radix = scalar_type(1 << chunk_bits)
    significand = scalar_type(0)
    for chunk in reversed(chunks):
        significand = significand * radix + scalar_type(chunk)
    result = np.ldexp(significand, -shift)
    return scalar_type(-result if negative else result)


class _StrictFrozenPrecisionModel(BaseModel):
    """Shared strict immutable base for the runtime precision tree."""

    model_config = ConfigDict(extra="forbid", frozen=True)


#: Each removed precision field, and the message and hint naming what replaced
#: it.  ``coordinates`` and ``jones`` were top-level groups; ``source_positions``
#: was a ``sky_model`` key.
REMOVED_PRECISION_FIELDS: Final[dict[str, tuple[str, str]]] = {
    "coordinates": (
        "precision field 'coordinates' was removed before v1.0; nothing read it",
        "Delete the block. The phase path (baseline vectors, source positions, "
        "direction cosines, phase and phasor) is always float64.",
    ),
    "jones": (
        "precision field 'jones' was removed before v1.0; only its 'beam' field "
        "was read",
        "Delete the block. The Jones chain is composed at the 'accumulation' "
        "precision and the beam is evaluated at the 'default' precision.",
    ),
    "source_positions": (
        "precision field 'sky_model.source_positions' was removed before v1.0",
        "Delete the key. Source positions are part of the phase path and are "
        "always stored in float64.",
    ),
}

#: The removed fields that lived at the top of the precision tree.
REMOVED_TOP_LEVEL_PRECISION_FIELDS: Final[tuple[str, ...]] = ("coordinates", "jones")
#: The removed fields that lived under ``sky_model``.
REMOVED_SKY_MODEL_PRECISION_FIELDS: Final[tuple[str, ...]] = ("source_positions",)


#: Pydantic's built-in error types; any other type is a custom error.
_BUILTIN_ERROR_TYPES: Final[frozenset[str]] = frozenset(get_args(ErrorType))


def _removed_field_error(name: str, value: object) -> InitErrorDetails:
    message, hint = REMOVED_PRECISION_FIELDS[name]
    return InitErrorDetails(
        type=PydanticCustomError(
            "removed_precision_field",
            "{message}. {hint}",
            {"field": name, "message": message, "hint": hint},
        ),
        loc=(name,),
        input=value,
    )


def _reraised(error: Any) -> InitErrorDetails:
    """Rebuild one reported error so it can be raised again with others."""
    kind = str(error["type"])
    context = cast("dict[str, Any]", error.get("ctx") or {})
    if kind in _BUILTIN_ERROR_TYPES:
        detail = InitErrorDetails(
            type=cast("ErrorType", kind), loc=error["loc"], input=error["input"]
        )
        if context:
            detail["ctx"] = context
        return detail
    template = str(error["msg"])
    return InitErrorDetails(
        # A custom error re-raised verbatim: its type and formatted message
        # come from pydantic, not from user text.
        type=PydanticCustomError(
            cast("LiteralString", kind),
            cast("LiteralString", template),
            context or None,
        ),
        loc=error["loc"],
        input=error["input"],
    )


def validate_without_removed_fields(
    title: str,
    data: Any,
    handler: Callable[[Any], Any],
    removed: tuple[str, ...],
) -> Any:
    """Validate a precision mapping, reporting removed fields with the rest.

    Each removed field becomes a ``removed_precision_field`` error at its own
    location, naming what replaced it; the remaining keys are validated as
    usual, and every error is raised together, so a removed field never hides
    another error of the same block.
    """
    present = (
        [name for name in removed if name in cast("Mapping[object, object]", data)]
        if isinstance(data, Mapping)
        else []
    )
    if not present:
        return handler(data)
    mapping = cast("Mapping[str, object]", data)
    errors = [_removed_field_error(name, mapping[name]) for name in present]
    try:
        handler({key: value for key, value in mapping.items() if key not in removed})
    except ValidationError as error:
        errors.extend(_reraised(item) for item in error.errors())
    raise ValidationError.from_exception_data(title, errors)


def reject_removed_precision_fields(data: Any, removed: tuple[str, ...]) -> Any:
    """Refuse a removed precision field, naming what replaced it.

    Raised as a ``removed_precision_field`` error whose context carries the
    field name, so a configuration document can report it at the field's own
    path with the document's guidance.
    """
    result: Any = data
    keys = (
        cast("Mapping[object, object]", data).keys()
        if isinstance(data, Mapping)
        else ()
    )
    for name in removed:
        if name in keys:
            message, hint = REMOVED_PRECISION_FIELDS[name]
            raise PydanticCustomError(
                "removed_precision_field",
                "{message}. {hint}",
                {"field": name, "message": message, "hint": hint},
            )
    return result


# =============================================================================
# Sky Model Precision Configuration
# =============================================================================


class SkyModelPrecision(_StrictFrozenPrecisionModel):
    """Precision settings for sky model data storage.

    Controls the numerical precision of the non-positional arrays stored
    inside ``SkyModel``.  Source positions (RA/Dec) are part of the phase path
    and are always stored in ``float64``; they have no key here.

    Attributes
    ----------
    flux : str
        Precision for flux density and Stokes parameters.
    spectral_index : str
        Precision for power-law spectral index arrays.
    healpix_maps : str
        Precision for HEALPix brightness temperature maps.
    """

    flux: PrecisionLevel = Field(
        default="float64", description="Flux density and Stokes parameter precision"
    )
    spectral_index: PrecisionLevel = Field(
        default="float64", description="Power-law spectral index precision"
    )
    healpix_maps: PrecisionLevel = Field(
        default="float64", description="HEALPix brightness temperature map precision"
    )

    @model_validator(mode="wrap")
    @classmethod
    def reject_removed_fields(cls, data: Any, handler: Any) -> Any:
        return validate_without_removed_fields(
            cls.__name__, data, handler, REMOVED_SKY_MODEL_PRECISION_FIELDS
        )

    @field_validator("*", mode="before")
    @classmethod
    def validate_precision(cls, v: Any) -> str:
        if isinstance(v, str) and v in VALID_PRECISIONS:
            return v
        raise ValueError(f"Invalid precision: {v}. Must be one of {VALID_PRECISIONS}")

    def get_dtype(self, component: str, backend: str = "numpy") -> Any:
        """Get real dtype for a specific sky model component.

        Parameters
        ----------
        component : str
            ``"flux"``, ``"spectral_index"`` or ``"healpix_maps"``; or
            ``"source_positions"``, which is always ``float64`` (phase path).
        backend : str
            Backend name for compatibility checking.

        Returns
        -------
        dtype
            NumPy dtype.
        """
        if component == "source_positions":
            return PHASE_PATH_REAL_DTYPE
        precision = getattr(self, component)
        return get_real_dtype(precision, backend)


# =============================================================================
# Main Precision Configuration
# =============================================================================

#: Each removed preset name and the preset that replaces it.
REMOVED_PRESET_REPLACEMENTS: Final[dict[str, str]] = {
    "fast": "mixed",
    "standard": "double",
    "precise": "extended",
    "ultra": "extended",
}

#: The preset names, in order of increasing width.
PRESET_NAMES: Final[tuple[str, ...]] = ("single", "mixed", "double", "extended")


def removed_preset_message(name: str) -> str:
    """Return the guidance for a removed preset name."""
    return (
        f"precision preset {name!r} was renamed; use "
        f"{REMOVED_PRESET_REPLACEMENTS[name]!r}. Presets are named by content: "
        "'single' (float32 except the float64 phase path), 'mixed' (float64 "
        "phase path and accumulation, float32 elsewhere), 'double' (float64), "
        "'extended' (float128 where available)."
    )


if TYPE_CHECKING:
    # Type checkers see pydantic's own metaclass, so the model's fields and
    # constructor stay visible to them; the lookup hook only changes a message.
    _PrecisionConfigMeta = ModelMetaclass
else:

    class _PrecisionConfigMeta(ModelMetaclass):
        """Name the replacement when a removed preset factory is looked up.

        ``getattr(PrecisionConfig, "standard")`` raises ``AttributeError`` with
        the same message as every other route, so ``hasattr`` stays ``False``.
        """

        def __getattr__(cls, item: str) -> Any:
            if item in REMOVED_PRESET_REPLACEMENTS:
                raise AttributeError(removed_preset_message(item))
            return super().__getattr__(item)


class PrecisionConfig(_StrictFrozenPrecisionModel, metaclass=_PrecisionConfigMeta):
    """Main precision configuration for RadioSim simulations.

    Every key here is dispatched.  The phase path (baseline vectors, source
    positions, direction cosines, the phase argument and the phasor) is
    ``float64``/``complex128`` under every configuration and has no key.

    Attributes
    ----------
    default : str
        Compute precision: direction-dependent and source arrays outside the
        phase path, and the beam evaluation dtype.
    accumulation : str
        Precision of the Jones chain and of visibility accumulation.
    output : str
        Precision of the output visibilities.
    sky_model : SkyModelPrecision
        Storage precision of sky-model flux, spectral index and HEALPix maps.

    Examples
    --------
    >>> config = PrecisionConfig.double()
    >>> config = PrecisionConfig.mixed()
    >>> config = PrecisionConfig(default="float64", output="float32")
    """

    default: PrecisionLevel = Field(
        default="float64", description="Compute precision outside the phase path"
    )
    accumulation: PrecisionLevel = Field(
        default="float64", description="Visibility accumulation precision"
    )
    output: PrecisionLevel = Field(
        default="float64", description="Output visibility precision"
    )
    sky_model: SkyModelPrecision = Field(
        default_factory=SkyModelPrecision,
        description="Sky model data precision settings",
    )

    @model_validator(mode="wrap")
    @classmethod
    def reject_removed_fields(cls, data: Any, handler: Any) -> Any:
        return validate_without_removed_fields(
            cls.__name__, data, handler, REMOVED_TOP_LEVEL_PRECISION_FIELDS
        )

    @field_validator("default", "accumulation", "output", mode="before")
    @classmethod
    def validate_precision(cls, v: Any) -> str:
        if isinstance(v, str) and v in VALID_PRECISIONS:
            return v
        raise ValueError(f"Invalid precision: {v}. Must be one of {VALID_PRECISIONS}")

    # =========================================================================
    # Preset Factory Methods
    # =========================================================================

    @classmethod
    def single(cls) -> PrecisionConfig:
        """``float32`` everywhere except the fixed ``float64`` phase path.

        Compute, accumulation, output, sky flux, spectral index and HEALPix
        maps are ``float32``.  The like-for-like setting for single-precision
        modes of other simulators, except that RadioSim's phase path stays
        ``float64``.
        """
        return cls(
            default="float32",
            accumulation="float32",
            output="float32",
            sky_model=SkyModelPrecision(
                flux="float32", spectral_index="float32", healpix_maps="float32"
            ),
        )

    @classmethod
    def mixed(cls) -> PrecisionConfig:
        """``float64`` phase path and accumulation, ``float32`` elsewhere.

        Compute, output, sky flux, spectral index and HEALPix maps are
        ``float32``; the Jones chain and accumulation are ``float64``.
        """
        return cls(
            default="float32",
            accumulation="float64",
            output="float32",
            sky_model=SkyModelPrecision(
                flux="float32", spectral_index="float32", healpix_maps="float32"
            ),
        )

    @classmethod
    def double(cls) -> PrecisionConfig:
        """``float64`` everywhere: compute, accumulation, output and sky storage,
        HEALPix maps included.
        """
        return cls(default="float64")

    @classmethod
    def extended(cls) -> PrecisionConfig:
        """``float128`` where available, ``float64`` phase path.

        Compute, accumulation, output, sky flux and spectral index are
        ``float128``; HEALPix maps are ``float64``.  ``float128`` exists only on
        the NumPy backend on platforms with an extended long double; a beam
        evaluated at ``float128`` needs ``complex256`` (analytic beams) and
        BeamFITS beams refuse it.
        """
        return cls(
            default="float128",
            accumulation="float128",
            output="float128",
            sky_model=SkyModelPrecision(
                flux="float128", spectral_index="float128", healpix_maps="float64"
            ),
        )

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def with_overrides(self, **kwargs: Any) -> PrecisionConfig:
        """Create a new config with specified overrides.

        Parameters
        ----------
        **kwargs
            Fields to override; ``sky_model`` may be a partial dict.

        Returns
        -------
        PrecisionConfig
            New configuration with overrides applied

        Examples
        --------
        >>> config = PrecisionConfig.mixed().with_overrides(output="float64")
        """
        data = self.model_dump()

        for key, value in kwargs.items():
            if key == "sky_model" and isinstance(value, dict):
                data[key].update(value)
            else:
                data[key] = value

        return PrecisionConfig(**data)

    def get_real_dtype(
        self, component: str, sub_component: str | None = None, backend: str = "numpy"
    ) -> Any:
        """Get real dtype for a component.

        Parameters
        ----------
        component : str
            ``"default"``, ``"accumulation"``, ``"output"``, ``"sky_model"``
            (with ``sub_component``) or ``"phase"`` (always ``float64``).
        sub_component : str, optional
            Sky-model component.
        backend : str
            Backend name for compatibility

        Returns
        -------
        dtype
            NumPy dtype
        """
        if component == "phase":
            return PHASE_PATH_REAL_DTYPE
        if component == "sky_model" and sub_component:
            return self.sky_model.get_dtype(sub_component, backend)
        if component in ("accumulation", "output", "default"):
            precision = getattr(self, component)
            return get_real_dtype(precision, backend)
        return get_real_dtype(self.default, backend)

    def get_complex_dtype(
        self, component: str, sub_component: str | None = None, backend: str = "numpy"
    ) -> Any:
        """Get complex dtype for a component.

        Parameters
        ----------
        component : str
            ``"default"``, ``"accumulation"``, ``"output"`` or ``"phase"``
            (always ``complex128``).
        sub_component : str, optional
            Unused; accepted for call-signature symmetry.
        backend : str
            Backend name for compatibility

        Returns
        -------
        dtype
            NumPy complex dtype
        """
        del sub_component
        if component == "phase":
            return PHASE_PATH_COMPLEX_DTYPE
        if component in ("accumulation", "output", "default"):
            precision = getattr(self, component)
            return get_complex_dtype(precision, backend)
        return get_complex_dtype(self.default, backend)

    def estimate_memory_factor(self) -> float:
        """Estimate memory usage factor relative to float64 baseline.

        Returns
        -------
        float
            Approximate memory multiplier (1.0 = float64 baseline)
        """
        weights = {"default": 0.3, "accumulation": 0.5, "output": 0.2}
        size_factors = {"float32": 0.5, "float64": 1.0, "float128": 2.0}
        return sum(
            weight * size_factors[getattr(self, field)]
            for field, weight in weights.items()
        )

    def validate_for_backend(self, backend_name: str) -> list[str]:
        """Check compatibility with a backend and return warnings.

        Parameters
        ----------
        backend_name : str
            Backend name ("numpy", "jax", "dask")

        Returns
        -------
        list of str
            Warning messages for incompatible settings
        """
        warnings_list: list[str] = []
        float128_fields: list[str] = []

        for field in ("default", "accumulation", "output"):
            if getattr(self, field) == "float128":
                float128_fields.append(field)

        for field in type(self.sky_model).model_fields:
            if getattr(self.sky_model, field) == "float128":
                float128_fields.append(f"sky_model.{field}")

        if backend_name in ("jax", "dask"):
            if float128_fields:
                warnings_list.append(
                    f"float128 not supported on {backend_name} backend. "
                    f"The following will fall back to float64: {float128_fields}"
                )

        if backend_name == "numpy" and float128_fields:
            if not FLOAT128_AVAILABLE:
                warnings_list.append(
                    "float128 not available on this platform for requested "
                    f"precision fields: {float128_fields}"
                )
            elif not COMPLEX256_AVAILABLE:
                complex256_fields = [
                    field
                    for field in float128_fields
                    if field in {"default", "accumulation", "output"}
                ]
                if complex256_fields:
                    warnings_list.append(
                        "complex256 not available on this platform for requested "
                        f"precision fields: {complex256_fields}"
                    )

        return warnings_list


# =============================================================================
# Helper Functions
# =============================================================================


def resolve_precision(precision: str | PrecisionConfig | None) -> PrecisionConfig:
    """Resolve precision argument to a PrecisionConfig.

    Parameters
    ----------
    precision : str, PrecisionConfig, or None
        Precision specification:

        - None: Use the ``double`` preset
        - str: Preset name (``single``, ``mixed``, ``double``, ``extended``)
          or precision level (``float32``, ``float64``, ``float128``)
        - PrecisionConfig: Use directly

    Returns
    -------
    PrecisionConfig
        Resolved configuration

    Raises
    ------
    ValueError
        For a removed preset name (``fast``, ``standard``, ``precise``,
        ``ultra``), naming its replacement, or an unknown name.
    """
    if precision is None:
        return PrecisionConfig.double()

    if isinstance(precision, PrecisionConfig):
        return precision

    if isinstance(precision, str):
        if precision in REMOVED_PRESET_REPLACEMENTS:
            raise ValueError(removed_preset_message(precision))
        presets = {name: getattr(PrecisionConfig, name) for name in PRESET_NAMES}
        if precision in presets:
            return presets[precision]()

        # A bare precision level sets the compute precision; accumulation,
        # output and sky storage keep their declared defaults.
        if precision in VALID_PRECISIONS:
            return PrecisionConfig(default=cast(PrecisionLevel, precision))

        raise ValueError(
            f"Unknown precision: {precision}. "
            f"Use preset name ({list(presets.keys())}) or "
            f"precision level ({sorted(VALID_PRECISIONS)})"
        )

    raise TypeError(
        f"precision must be str, PrecisionConfig, or None, got {type(precision)}"
    )


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # Types
    "PrecisionLevel",
    "VALID_PRECISIONS",
    # Platform info
    "FLOAT128_AVAILABLE",
    "COMPLEX256_AVAILABLE",
    # Phase path
    "PHASE_PATH_REAL_DTYPE",
    "PHASE_PATH_COMPLEX_DTYPE",
    # Dtype helpers
    "get_real_dtype",
    "get_complex_dtype",
    "get_dtype_size",
    # Exact constants at the working precision
    "prefactor_dtype",
    "exact_fraction",
    "round_fraction",
    # Config classes
    "SkyModelPrecision",
    "PrecisionConfig",
    # Presets
    "PRESET_NAMES",
    "REMOVED_PRESET_REPLACEMENTS",
    "removed_preset_message",
    # Removed fields
    "REMOVED_PRECISION_FIELDS",
    "REMOVED_SKY_MODEL_PRECISION_FIELDS",
    "REMOVED_TOP_LEVEL_PRECISION_FIELDS",
    "reject_removed_precision_fields",
    "validate_without_removed_fields",
    # Helper functions
    "resolve_precision",
]
