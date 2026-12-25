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
import time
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
def test_two_threads_in_the_float128_beam_take_turns_and_get_the_serial_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two workers in the ``float128`` beam at once, started in the order that failed.

    The short evaluation enters first and the long one is started while it is
    inside.  With ``mpmath.workdps`` the two overlapped and the short one's exit
    restored 15 digits under the long one.  The evaluations now hold one lock
    (mpmath's shared constant caches are not thread-safe either), so the long
    one may not begin evaluating until the short one has left.  The start order
    is forced with events; whether a missing lock is caught still rests on the
    short one pausing long enough inside for the long one to try to enter.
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
    long_started = threading.Event()
    short_left = threading.Event()
    long_entered_while_short_inside: list[bool] = []
    calls: dict[str, int] = {"short": 0, "long": 0}

    def formatted(*args: Any, **kwargs: Any) -> str:
        name = threading.current_thread().name
        calls[name] += 1
        if calls[name] == 1:
            if name == "short":
                short_inside.set()
                # Give the long thread every chance to enter before leaving.
                assert long_started.wait(timeout=30)
                time.sleep(0.2)
                # Still inside the lock: the short one is about to leave it.
                # Set here, not after the function returns, because the lock is
                # released before the recurrence that follows it.
                short_left.set()
            else:
                long_entered_while_short_inside.append(not short_left.is_set())
        return format_scientific(*args, **kwargs)

    monkeypatch.setattr(np, "format_float_scientific", formatted)
    results: dict[str, np.ndarray] = {}
    errors: list[BaseException] = []

    def evaluate(name: str) -> None:
        try:
            if name == "long":
                long_started.set()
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
    assert long_entered_while_short_inside == [False]
    for name in inputs:
        # Compare the value bytes: the padding of an x87 long double is not
        # part of the value.
        observed = canonical_long_double(results[name]).tobytes()
        assert observed == canonical_long_double(serial[name]).tobytes(), name


def test_every_mpmath_evaluation_holds_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mpmath's constant memos are shared by every context and grow unlocked."""
    seen: list[bool] = []
    make_context = analytic._extended_context  # pyright: ignore[reportPrivateUsage]

    def watched(decimal_digits: int) -> Any:
        seen.append(analytic._EXTENDED_MATH_LOCK.locked())  # pyright: ignore[reportPrivateUsage]
        return make_context(decimal_digits)

    monkeypatch.setattr(analytic, "_extended_context", watched)
    # The lambda series takes the extended route at any width (as above); pi
    # and Bessel J take it only where ``np.longdouble`` is wider than binary64.
    analytic._lambda_sum_extended(  # pyright: ignore[reportPrivateUsage]
        np.array([0.5, 2.0]), np.array([0.5, 0.5]), real_dtype=np.dtype(np.float64)
    )
    if _WIDE:
        real_dtype = np.dtype(np.longdouble)
        analytic._pi(real_dtype)  # pyright: ignore[reportPrivateUsage]
        analytic._bessel_j_integer(  # pyright: ignore[reportPrivateUsage]
            1, np.array([0.5, 2.0], dtype=real_dtype), real_dtype=real_dtype
        )
    assert seen == [True] * (3 if _WIDE else 1)
