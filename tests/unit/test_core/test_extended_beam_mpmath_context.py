"""The extended-precision analytic beam keeps its mpmath precision to itself.

``mpmath.workdps`` sets the precision of mpmath's single process-wide context
and restores the saved value on exit.  Two solver workers evaluating a
``float128`` beam at once interleave those saves and restores, and one of them
goes on at mpmath's default 15 digits: a binary64-sized error in a ``float128``
cube that changed from run to run with two workers (measured on x86-64, row X1).

These tests replay that interleaving deterministically in one thread: while the
evaluation is under way, the process-wide precision is dropped to 15 digits,
exactly what the other worker's exit does.  An evaluation that owns its context
is unaffected.  The ``float128`` route's algorithm runs at binary64 width here,
as in ``test_circular_taper_transforms``, so this holds on every platform.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

mpmath = pytest.importorskip("mpmath")

from radiosim.core.beam import analytic  # noqa: E402
from radiosim.core.long_double import canonical_long_double  # noqa: E402


@pytest.fixture
def restored_mpmath_precision() -> Iterator[None]:
    saved = mpmath.mp.prec
    try:
        yield
    finally:
        mpmath.mp.prec = saved


def _drop_global_precision_midway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lower mpmath's global precision to 15 digits after the first element."""
    format_scientific: Callable[..., str] = np.format_float_scientific
    calls = {"count": 0}

    def formatted(*args: Any, **kwargs: Any) -> str:
        calls["count"] += 1
        if calls["count"] == 2:
            mpmath.mp.dps = 15
        return format_scientific(*args, **kwargs)

    monkeypatch.setattr(np, "format_float_scientific", formatted)


@pytest.mark.usefixtures("restored_mpmath_precision")
def test_the_lambda_series_is_unmoved_by_the_global_mpmath_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_dtype = np.dtype(np.float64)
    weights = analytic._gaussian_lambda_weights(  # pyright: ignore[reportPrivateUsage]
        20.0, real_dtype=real_dtype
    )
    arguments = np.pi * np.linspace(0.5, 30.0, 60)
    reference = analytic._lambda_sum_extended(  # pyright: ignore[reportPrivateUsage]
        arguments, weights, real_dtype=real_dtype
    )
    with monkeypatch.context() as patch:
        _drop_global_precision_midway(patch)
        raced = analytic._lambda_sum_extended(  # pyright: ignore[reportPrivateUsage]
            arguments, weights, real_dtype=real_dtype
        )
    assert raced.tobytes() == reference.tobytes()


_WIDE = np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant


@pytest.mark.skipif(
    not _WIDE, reason="this platform's np.longdouble is no wider than binary64"
)
@pytest.mark.usefixtures("restored_mpmath_precision")
def test_two_threads_evaluating_the_float128_beam_get_the_serial_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two workers in the ``float128`` beam at once, in the order that failed.

    The short evaluation enters first, the long one enters while it is inside,
    then the short one finishes and leaves while the long one is still
    evaluating.  With ``mpmath.workdps`` that exit restored the precision the
    short one had saved (15 digits) under the long one.  The order is forced
    with events and a barrier, so the test never depends on timing.
    """
    real_dtype = np.dtype(np.longdouble)
    weights = analytic._gaussian_lambda_weights(  # pyright: ignore[reportPrivateUsage]
        20.0, real_dtype=real_dtype
    )
    pi = analytic._pi(real_dtype)  # pyright: ignore[reportPrivateUsage]
    inputs = {
        "short": pi * np.array([0.75], dtype=real_dtype),
        "long": pi * np.linspace(0.5, 30.0, 40, dtype=real_dtype),
    }
    serial = {
        name: analytic._lambda_sum_extended(  # pyright: ignore[reportPrivateUsage]
            values, weights, real_dtype=real_dtype
        )
        for name, values in inputs.items()
    }

    format_scientific: Callable[..., str] = np.format_float_scientific
    short_inside = threading.Event()
    short_left = threading.Event()
    both_inside = threading.Barrier(2, timeout=30)
    calls: dict[str, int] = {"short": 0, "long": 0}

    def formatted(*args: Any, **kwargs: Any) -> str:
        name = threading.current_thread().name
        calls[name] += 1
        if calls[name] == 1:
            if name == "short":
                short_inside.set()
            both_inside.wait()
        elif name == "long" and calls[name] == 2:
            assert short_left.wait(timeout=30)
        return format_scientific(*args, **kwargs)

    monkeypatch.setattr(np, "format_float_scientific", formatted)
    results: dict[str, np.ndarray] = {}
    errors: list[BaseException] = []

    def evaluate(name: str) -> None:
        try:
            results[name] = analytic._lambda_sum_extended(  # pyright: ignore[reportPrivateUsage]
                inputs[name], weights, real_dtype=real_dtype
            )
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            errors.append(exc)
        finally:
            if name == "short":
                short_left.set()

    short = threading.Thread(target=evaluate, args=("short",), name="short")
    long = threading.Thread(target=evaluate, args=("long",), name="long")
    short.start()
    assert short_inside.wait(timeout=30)
    long.start()
    short.join(timeout=60)
    long.join(timeout=60)

    assert not errors, errors
    for name in inputs:
        # Compare the value bytes: the padding of an x87 long double is not
        # part of the value.
        observed = canonical_long_double(results[name]).tobytes()
        assert observed == canonical_long_double(serial[name]).tobytes(), name
