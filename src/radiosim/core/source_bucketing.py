"""Private host-side source-axis bucketing for compiled visibility solvers.

The public solvers always pass :data:`PRODUCTION_SOURCE_BUCKET_POLICY`, which
selects the backend's own rule (:func:`production_source_bucket_policy`): powers
of two, or quarter octaves on a backend whose compiled contraction is
elementwise. The identity policy exists only so tests and retained performance
evidence can run the same complete private solvers without source padding.
:func:`kernel_source_count` is the one rule; the solvers, the benchmark harness,
the benchmark records and the memory estimate
(:func:`production_kernel_source_count`) all call it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

if TYPE_CHECKING:
    from radiosim.backends.base import ArrayBackend

PRODUCTION_SOURCE_BUCKET_POLICY = "production"
POWER_OF_TWO_SOURCE_BUCKET_POLICY = "pow2_compiled_v1"
QUARTER_OCTAVE_SOURCE_BUCKET_POLICY = "quarter_octave_compiled_v1"
IDENTITY_SOURCE_BUCKET_POLICY = "identity_reference_v1"

_ConcreteSourceBucketPolicy = Literal[
    "pow2_compiled_v1", "quarter_octave_compiled_v1", "identity_reference_v1"
]
_SourceBucketPolicy = Literal[
    "production",
    "pow2_compiled_v1",
    "quarter_octave_compiled_v1",
    "identity_reference_v1",
]
_CONCRETE_SOURCE_BUCKET_POLICIES = frozenset(
    {
        POWER_OF_TWO_SOURCE_BUCKET_POLICY,
        QUARTER_OCTAVE_SOURCE_BUCKET_POLICY,
        IDENTITY_SOURCE_BUCKET_POLICY,
    }
)
_SOURCE_BUCKET_POLICIES = _CONCRETE_SOURCE_BUCKET_POLICIES | {
    PRODUCTION_SOURCE_BUCKET_POLICY
}


@dataclass(frozen=True)
class _SourceBucketPlan:
    """Observable logical and scheduled source counts for one time step."""

    logical_count: int
    kernel_count: int

    @property
    def padding_count(self) -> int:
        """Number of exact-zero dummy sources appended to the logical batch."""
        return self.kernel_count - self.logical_count


def _require_source_bucket_policy(policy: str) -> _SourceBucketPolicy:
    """Validate and narrow the private solver/evidence policy."""
    if type(policy) is not str or policy not in _SOURCE_BUCKET_POLICIES:
        choices = ", ".join(sorted(_SOURCE_BUCKET_POLICIES))
        raise ValueError(f"source bucket policy must be one of: {choices}")
    return cast(_SourceBucketPolicy, policy)


def production_source_bucket_policy(
    backend: ArrayBackend,
) -> _ConcreteSourceBucketPolicy:
    """Return the concrete rule production scheduling uses on ``backend``.

    Quarter octaves where the compiled contraction is elementwise (JAX on a
    CPU), powers of two otherwise. Row P2 measured up to a quarter of the
    source axis as zero padding under powers of two (HEALPix ``nside: 16``,
    1536 visible pixels padded to 2048), and with quarter octaves a JAX-CPU
    solve of it took 3.25 instead of 7.30 s. The padded sources are exact
    zeros, but where they sit in XLA's sum can change the last bits of a JAX
    result, so the GPU keeps powers of two. A backend that does not compile
    ignores the rule (:func:`kernel_source_count`).
    """
    if backend.elementwise_2x2_contraction:
        return QUARTER_OCTAVE_SOURCE_BUCKET_POLICY
    return POWER_OF_TWO_SOURCE_BUCKET_POLICY


def kernel_source_count(logical_count: int, *, policy: str) -> int:
    """Return the source-axis size one concrete policy schedules.

    Zero stays zero (no kernel call). ``pow2_compiled_v1`` rounds up to a
    power of two; ``quarter_octave_compiled_v1`` rounds up to a multiple of an
    eighth of that power of two above 8 sources, four sizes per octave instead
    of one; ``identity_reference_v1`` keeps the count.
    """
    if type(logical_count) is not int or logical_count < 0:
        raise ValueError("logical_count must be a nonnegative integer")
    if type(policy) is not str or policy not in _CONCRETE_SOURCE_BUCKET_POLICIES:
        choices = ", ".join(sorted(_CONCRETE_SOURCE_BUCKET_POLICIES))
        raise ValueError(f"concrete source bucket policy must be one of: {choices}")
    if logical_count == 0 or policy == IDENTITY_SOURCE_BUCKET_POLICY:
        return logical_count
    kernel_count = 1 << (logical_count - 1).bit_length()
    if policy == QUARTER_OCTAVE_SOURCE_BUCKET_POLICY and logical_count > 8:
        step = kernel_count >> 3
        kernel_count = -(-logical_count // step) * step
    return kernel_count


def concrete_source_bucket_policy(
    policy: str, backend: ArrayBackend
) -> _ConcreteSourceBucketPolicy:
    """Resolve the production selector on ``backend``; pass others through."""
    resolved = _require_source_bucket_policy(policy)
    if resolved == PRODUCTION_SOURCE_BUCKET_POLICY:
        return production_source_bucket_policy(backend)
    return resolved


def production_kernel_source_count(logical_count: int, backend: ArrayBackend) -> int:
    """Return the source-axis size the public solvers schedule on ``backend``.

    The backend's production rule (:func:`production_source_bucket_policy`)
    when it compiles, the logical count when it does not; zero stays zero.
    ``Simulator.get_memory_estimate`` reports this count.
    """
    if type(logical_count) is not int or logical_count < 0:
        raise ValueError("logical_count must be a nonnegative integer")
    if logical_count == 0:
        return 0
    return _resolve_source_bucket(
        logical_count,
        supports_compilation=backend.supports_compilation,
        policy=production_source_bucket_policy(backend),
    ).kernel_count


def _resolve_source_bucket(
    logical_count: int,
    *,
    supports_compilation: bool,
    policy: str,
) -> _SourceBucketPlan:
    """Resolve the private P-b source bucket for one nonempty logical batch.

    ``policy`` is concrete (see :func:`concrete_source_bucket_policy`). A
    backend that does not compile is never padded.
    """
    if type(logical_count) is not int or logical_count <= 0:
        raise ValueError("logical_count must be positive")
    if type(supports_compilation) is not bool:
        raise TypeError("supports_compilation must be an exact bool")
    kernel_count = kernel_source_count(logical_count, policy=policy)
    if not supports_compilation:
        kernel_count = logical_count
    return _SourceBucketPlan(
        logical_count=logical_count,
        kernel_count=kernel_count,
    )


def _require_source_axis(
    values: np.ndarray,
    plan: _SourceBucketPlan,
    *,
    axis: int,
) -> int:
    """Return a normalized source axis after validating its logical extent."""
    if values.ndim == 0:
        raise ValueError("source-bearing arrays must have at least one dimension")
    normalized_axis = axis + values.ndim if axis < 0 else axis
    if normalized_axis < 0 or normalized_axis >= values.ndim:
        raise ValueError(f"axis {axis} is out of bounds for {values.ndim} dimensions")
    if values.shape[normalized_axis] != plan.logical_count:
        raise ValueError(
            "source axis has "
            f"{values.shape[normalized_axis]} entries but the bucket plan has "
            f"{plan.logical_count} logical sources"
        )
    return normalized_axis


def _pad_host_zeros(
    values: np.ndarray,
    plan: _SourceBucketPlan,
    *,
    axis: int = 0,
) -> np.ndarray:
    """Append exact-zero dummy signal along one host array's source axis."""
    array = np.asarray(values)
    source_axis = _require_source_axis(array, plan, axis=axis)
    if plan.padding_count == 0:
        return array

    padding_shape = list(array.shape)
    padding_shape[source_axis] = plan.padding_count
    padding = np.zeros(tuple(padding_shape), dtype=array.dtype)
    return np.concatenate((array, padding), axis=source_axis)


def _pad_host_repeated(
    values: np.ndarray,
    plan: _SourceBucketPlan,
    *,
    axis: int = 0,
) -> np.ndarray:
    """Append copies of the first finite, domain-safe logical metadata row."""
    array = np.asarray(values)
    source_axis = _require_source_axis(array, plan, axis=axis)
    if plan.padding_count == 0:
        return array

    first = np.take(array, [0], axis=source_axis)
    if np.issubdtype(first.dtype, np.number) and not np.all(np.isfinite(first)):
        raise ValueError("repeated dummy metadata must be finite")
    repeated = np.repeat(first, plan.padding_count, axis=source_axis)
    return np.concatenate((array, repeated), axis=source_axis)


def _pad_reference_frequencies(
    values: np.ndarray,
    plan: _SourceBucketPlan,
    *,
    fallback_hz: float,
) -> np.ndarray:
    """Append one positive finite reference frequency for every dummy source."""
    array = np.asarray(values)
    _ = _require_source_axis(array, plan, axis=0)
    if array.ndim != 1:
        raise ValueError("reference frequencies must be one-dimensional")
    if plan.padding_count == 0:
        return array

    valid = np.flatnonzero(np.isfinite(array) & (array > 0.0))
    if valid.size:
        dummy_frequency = array[int(valid[0])]
    else:
        if not np.isfinite(fallback_hz) or fallback_hz <= 0.0:
            raise ValueError("fallback_hz must be positive and finite")
        dummy_frequency = np.asarray(fallback_hz, dtype=array.dtype)

    padding = np.full(
        plan.padding_count,
        dummy_frequency,
        dtype=array.dtype,
    )
    return np.concatenate((array, padding))
