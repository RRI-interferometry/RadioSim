"""The contraction's elementwise formulation, which JAX runs on a CPU device (row P2).

XLA's CPU runtime executes a batched ``2x2`` complex ``dot_general`` as one tiny
matrix product per batch element. Row P2 measured the compiled contraction at
15.3 s of a 21.2 s JAX-CPU solve (37 antennas, 1000 sources) and the same sums
written out elementwise at 1.74 s. These tests hold the formulation to the
reference arithmetic, keep it away from NumPy, Dask and the GPU, and pin that
the compiled CPU leaf contains no ``dot`` at all, so the slow form cannot come
back unnoticed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from radiosim.backends import get_backend
from radiosim.backends.dask_backend import DaskBackend
from radiosim.backends.numpy_backend import NumPyBackend
from radiosim.core.contraction import (
    _contraction_leaf,
    _elementwise_contraction,
    baseline_contraction,
)
from radiosim.core.jones.baseline_errors import FeedSmearing


class _ElementwiseNumPy(NumPyBackend):
    """NumPy, with the elementwise formulation switched on."""

    @property
    def elementwise_2x2_contraction(self) -> bool:
        return True


def _complex(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _operands(
    rng: np.random.Generator, *, polarized: bool, envelope: bool, smearing: bool
) -> tuple[Any, ...]:
    b, f, s = 5, 3, 17
    jones_p = _complex(rng, b, f, s, 2, 2)
    jones_q = _complex(rng, b, f, s, 2, 2)
    coherency = _complex(rng, f, s, 2, 2) if polarized else None
    stokes_i = None if polarized else rng.uniform(0.1, 5.0, size=(f, s))
    phase = np.exp(-2j * np.pi * rng.normal(size=(b, f, s)))
    env: Any = np.exp(-rng.uniform(0.0, 2.0, size=(b, f, s))) if envelope else 1.0
    feed = (
        FeedSmearing(
            turns=rng.normal(size=(b, f, s)),
            shifts=rng.normal(size=(b, f, 4, 2, 2)),
            weights=_complex(rng, b, f, 4, 2, 2),
        )
        if smearing
        else None
    )
    return jones_p, jones_q, coherency, phase, env, stokes_i, feed


@pytest.mark.parametrize("polarized", [False, True])
@pytest.mark.parametrize("envelope", [False, True])
@pytest.mark.parametrize("smearing", [False, True])
def test_the_elementwise_form_matches_the_reference(
    polarized: bool, envelope: bool, smearing: bool
) -> None:
    """Same sums, same association: within a few ulp of the matmul reference."""
    operands = _operands(
        np.random.default_rng(7),
        polarized=polarized,
        envelope=envelope,
        smearing=smearing,
    )
    reference = baseline_contraction(*operands, backend=NumPyBackend())
    written_out = baseline_contraction(*operands, backend=_ElementwiseNumPy())
    assert written_out.shape == reference.shape == (5, 3, 2, 2)
    assert written_out.dtype == reference.dtype
    np.testing.assert_allclose(
        written_out, reference, rtol=1e-13, atol=1e-13 * np.abs(reference).max()
    )


def test_the_elementwise_form_requires_its_stokes_argument() -> None:
    jones = np.zeros((1, 1, 2, 2), dtype=complex)
    with pytest.raises(ValueError, match="requires stokes_i"):
        _elementwise_contraction(
            jones, jones, None, np.ones((1, 1)), 1.0, None, None, backend=NumPyBackend()
        )


def test_numpy_and_dask_keep_the_reference_products() -> None:
    """Their bits are the reference; only JAX on a CPU writes products out."""
    assert NumPyBackend().elementwise_2x2_contraction is False
    assert (
        DaskBackend(mode="cpu", chunks="whole_array").elementwise_2x2_contraction
        is False
    )


def test_jax_on_a_cpu_writes_products_out_and_scopes_its_leaf_by_it() -> None:
    backend = get_backend("jax", device="cpu")
    assert backend.elementwise_2x2_contraction is True
    assert backend.compile_scope == (type(backend), True)


def test_a_jax_gpu_keeps_matmul_and_gets_a_leaf_of_its_own() -> None:
    """The GPU's arithmetic is unchanged: its scope and formulation differ from CPU's."""
    from radiosim.backends.jax_backend import JAXBackend

    class _FakeGpu:
        platform = "gpu"

    backend = get_backend("jax", device="cpu")
    gpu_like = object.__new__(JAXBackend)
    gpu_like.__dict__.update(backend.__dict__)
    gpu_like.device = _FakeGpu()
    assert gpu_like.elementwise_2x2_contraction is False
    assert gpu_like.compile_scope == (JAXBackend, False)
    assert gpu_like.compile_scope != backend.compile_scope


@pytest.mark.parametrize("polarized", [False, True])
def test_the_compiled_cpu_leaf_has_no_dot(polarized: bool) -> None:
    """Pin the count of ``dot`` operations in the compiled CPU leaf at zero.

    One batched ``2x2`` ``dot`` is what made the leaf nine times slower; the
    leaf is otherwise a handful of loop fusions.
    """
    import jax

    backend = get_backend("jax", device="cpu")
    operands = _operands(
        np.random.default_rng(3), polarized=polarized, envelope=True, smearing=False
    )
    device_operands = [
        None if value is None or isinstance(value, float) else backend.asarray(value)
        for value in operands[:6]
    ]
    hlo = (
        jax.jit(_contraction_leaf(backend)).lower(*device_operands).compile().as_text()
    )
    assert hlo.count(" dot(") == 0
    assert "dot_general" not in hlo
    reference = baseline_contraction(*operands[:6], backend=NumPyBackend())
    result = np.asarray(jax.jit(_contraction_leaf(backend))(*device_operands))
    np.testing.assert_allclose(
        result, reference, rtol=1e-12, atol=1e-12 * np.abs(reference).max()
    )


@pytest.mark.parametrize(
    ("logical", "power_of_two", "quarter_octave"),
    [
        (1, 1, 1),
        (8, 8, 8),
        (9, 16, 10),
        (100, 128, 112),
        (1000, 1024, 1024),
        (1536, 2048, 1536),
        (1537, 2048, 1792),
    ],
)
def test_an_elementwise_backend_pads_to_quarter_octaves(
    logical: int, power_of_two: int, quarter_octave: int
) -> None:
    """Four kernel sizes per octave on JAX-CPU; powers of two elsewhere."""
    from radiosim.core.source_bucketing import (
        PRODUCTION_SOURCE_BUCKET_POLICY,
        _resolve_source_bucket,
    )

    def kernel_count(**flags: bool) -> int:
        return _resolve_source_bucket(
            logical, policy=PRODUCTION_SOURCE_BUCKET_POLICY, **flags
        ).kernel_count

    assert kernel_count(supports_compilation=False) == logical
    assert kernel_count(supports_compilation=True) == power_of_two
    assert (
        kernel_count(supports_compilation=True, quarter_octaves=True) == quarter_octave
    )


def test_an_elementwise_leaf_aims_at_its_own_call_size() -> None:
    """65536 triples a call on JAX-CPU; the GPU and NumPy keep theirs."""
    from radiosim.core.contraction import _leaf_pair_target

    assert _leaf_pair_target(get_backend("jax", device="cpu")) == 65_536
    assert _leaf_pair_target(NumPyBackend()) == 4_096
    assert _leaf_pair_target(None) == 131_072


@pytest.mark.gpu
def test_a_real_gpu_keeps_matmul_powers_of_two_and_its_call_size() -> None:
    """On a GPU nothing of row P2's CPU path applies: its arithmetic is unchanged."""
    import jax

    from radiosim.core.contraction import _leaf_pair_target

    try:
        devices = list(jax.devices("gpu"))
    except RuntimeError:
        devices = []
    if not devices:
        pytest.skip("JAX has no GPU device in this process")
    backend = get_backend("jax", device="gpu", device_index=devices[0].id)
    assert backend.elementwise_2x2_contraction is False
    assert backend.compile_scope == (type(backend), False)
    assert _leaf_pair_target(backend) == 131_072
    operands = _operands(
        np.random.default_rng(3), polarized=True, envelope=True, smearing=False
    )
    device_operands = [
        None if value is None or isinstance(value, float) else backend.asarray(value)
        for value in operands[:6]
    ]
    hlo = jax.jit(_contraction_leaf(backend)).lower(*device_operands).as_text()
    assert "dot_general" in hlo
