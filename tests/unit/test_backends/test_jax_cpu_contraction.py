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

    backend = get_backend("jax", device="cpu")
    gpu_like = _gpu_like()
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
        POWER_OF_TWO_SOURCE_BUCKET_POLICY,
        QUARTER_OCTAVE_SOURCE_BUCKET_POLICY,
        _resolve_source_bucket,
    )

    def kernel_count(policy: str, *, supports_compilation: bool) -> int:
        return _resolve_source_bucket(
            logical, policy=policy, supports_compilation=supports_compilation
        ).kernel_count

    for policy in (
        POWER_OF_TWO_SOURCE_BUCKET_POLICY,
        QUARTER_OCTAVE_SOURCE_BUCKET_POLICY,
    ):
        assert kernel_count(policy, supports_compilation=False) == logical
    assert (
        kernel_count(POWER_OF_TWO_SOURCE_BUCKET_POLICY, supports_compilation=True)
        == power_of_two
    )
    assert (
        kernel_count(QUARTER_OCTAVE_SOURCE_BUCKET_POLICY, supports_compilation=True)
        == quarter_octave
    )


def _gpu_like() -> Any:
    """A JAX backend whose device reports the ``gpu`` platform."""
    from radiosim.backends.jax_backend import JAXBackend

    class _FakeGpu:
        platform = "gpu"

    backend = get_backend("jax", device="cpu")
    gpu_like = object.__new__(JAXBackend)
    gpu_like.__dict__.update(backend.__dict__)
    gpu_like.device = _FakeGpu()
    return gpu_like


def test_production_selects_each_backends_own_source_bucket_rule() -> None:
    """The solvers' production selector resolves per backend, never by default."""
    from radiosim.core.source_bucketing import (
        PRODUCTION_SOURCE_BUCKET_POLICY,
        concrete_source_bucket_policy,
        production_kernel_source_count,
        production_source_bucket_policy,
    )

    expected = {
        "jax-cpu": "quarter_octave_compiled_v1",
        "jax-gpu": "pow2_compiled_v1",
        "numpy": "pow2_compiled_v1",
        "dask": "pow2_compiled_v1",
    }
    # What the memory estimate reports for 100 sources: padded only where
    # the backend compiles.
    expected_count = {"jax-cpu": 112, "jax-gpu": 128, "numpy": 100, "dask": 100}
    backends = {
        "jax-cpu": get_backend("jax", device="cpu"),
        "jax-gpu": _gpu_like(),
        "numpy": NumPyBackend(),
        "dask": DaskBackend(chunks="whole_array"),
    }
    for name, backend in backends.items():
        assert production_source_bucket_policy(backend) == expected[name]
        assert production_kernel_source_count(100, backend) == expected_count[name]
        assert production_kernel_source_count(0, backend) == 0
        assert (
            concrete_source_bucket_policy(PRODUCTION_SOURCE_BUCKET_POLICY, backend)
            == expected[name]
        )
        # An explicit evidence policy is never replaced by the backend's.
        assert (
            concrete_source_bucket_policy("identity_reference_v1", backend)
            == "identity_reference_v1"
        )


def test_the_production_factory_uses_each_backends_own_call_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``baseline_contraction_for`` schedules 65536 triples on JAX-CPU only."""
    import radiosim.core.contraction as contraction

    targets: list[int | None] = []
    original = contraction._baseline_contraction_for_policy

    def spy(backend: Any, *, target_kernel_pairs: int | None, **kwargs: Any) -> Any:
        targets.append(target_kernel_pairs)
        return original(backend, target_kernel_pairs=target_kernel_pairs, **kwargs)

    monkeypatch.setattr(contraction, "_baseline_contraction_for_policy", spy)
    contraction.baseline_contraction_for(get_backend("jax", device="cpu"))
    contraction.baseline_contraction_for(NumPyBackend())
    contraction.baseline_contraction_for(DaskBackend(chunks="whole_array"))
    assert targets == [65_536, 131_072, 131_072]
    assert contraction.production_target_kernel_pairs(_gpu_like()) == 131_072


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

    from radiosim.core.contraction import (
        _leaf_pair_target,
        production_target_kernel_pairs,
    )
    from radiosim.core.source_bucketing import production_source_bucket_policy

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
    assert production_target_kernel_pairs(backend) == 131_072
    assert production_source_bucket_policy(backend) == "pow2_compiled_v1"
    operands = _operands(
        np.random.default_rng(3), polarized=True, envelope=True, smearing=False
    )
    device_operands = [
        None if value is None or isinstance(value, float) else backend.asarray(value)
        for value in operands[:6]
    ]
    hlo = jax.jit(_contraction_leaf(backend)).lower(*device_operands).as_text()
    assert "dot_general" in hlo
