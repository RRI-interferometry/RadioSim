"""Two threads filling the offset dual-reflector cache at once.

The cache evicts its oldest entry when full.  Without a lock, two threads
could both read the same oldest key and the second ``del`` raised
``KeyError``, failing a setup.  The test forces that order: a dict whose
``__iter__`` (the eviction's ``next(iter(cache))``) waits at a barrier until
both threads have read the oldest key.  Under the lock only one thread reaches
the eviction at a time, the barrier times out and both calls succeed.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any, cast

import pytest

from radiosim.core.beam import dual_reflector

_CAPACITY = dual_reflector._CACHE_SIZE


class _MeetingAtEviction(dict[Any, Any]):
    """A cache dict whose iteration waits for a second thread once."""

    def __init__(self, barrier: threading.Barrier) -> None:
        super().__init__()
        self._barrier = barrier

    def __iter__(self) -> Iterator[Any]:
        oldest = list(super().__iter__())
        try:
            self._barrier.wait()
        except threading.BrokenBarrierError:
            pass
        return iter(oldest)


class _Traced:
    def __init__(self, model: Any, *, diameter_m: float, identity: str) -> None:
        self.model = model
        self.diameter_m = diameter_m
        self.identity = identity


def test_two_threads_evicting_the_full_cache_both_get_their_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    barrier = threading.Barrier(2, timeout=1.0)
    cache = _MeetingAtEviction(barrier)
    for index in range(_CAPACITY):
        dict.__setitem__(
            cache, (f"old-{index}", 1.0), _Traced(index, diameter_m=1.0, identity="")
        )
    monkeypatch.setattr(dual_reflector, "_CACHE", cache)
    monkeypatch.setattr(dual_reflector, "DualReflectorOptics", _Traced)

    results: dict[str, Any] = {}
    errors: dict[str, BaseException] = {}

    def ask(name: str) -> None:
        try:
            results[name] = dual_reflector.dual_reflector_optics(
                cast(Any, name), diameter_m=2.0, identity=name
            )
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors[name] = exc

    threads = [threading.Thread(target=ask, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)

    assert not errors, errors
    assert results["a"].identity == "a"
    assert results["b"].identity == "b"
    assert len(cache) == _CAPACITY
    assert ("a", 2.0) in cache and ("b", 2.0) in cache
    assert ("old-0", 1.0) not in cache and ("old-1", 1.0) not in cache


def test_the_first_pair_stored_for_a_key_is_returned_to_every_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dual_reflector, "_CACHE", {})
    monkeypatch.setattr(dual_reflector, "DualReflectorOptics", _Traced)
    first = dual_reflector.dual_reflector_optics(
        cast(Any, "m"), diameter_m=3.0, identity="first"
    )
    again = dual_reflector.dual_reflector_optics(
        cast(Any, "m"), diameter_m=3.0, identity="second"
    )
    assert again is first
