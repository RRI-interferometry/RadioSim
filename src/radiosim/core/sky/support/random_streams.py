"""One seeded random stream per synthetic source population.

The stochastic loaders (``poisson_confusion``, ``extragalactic_point_sources``)
take one integer ``seed``. Their generators are child streams of
``numpy.random.SeedSequence(seed)``, told apart by a spawn key made from the
loader, its source-count model and its flux band. Populations that differ in
any of these are statistically independent under one seed, and the key does not
depend on what else is loaded, so adding a population leaves the draws of the
others as they are.

The region is not part of the key: the same population in two regions under one
seed draws related values (its fluxes come from the same stream), so give the
two regions different seeds.
"""

from __future__ import annotations

import hashlib

import numpy as np


def population_spawn_key(
    loader: str, model: str, flux_range_jy: tuple[float, float]
) -> tuple[int, ...]:
    """The spawn key of one population: eight 32-bit words.

    They are the SHA-256 digest of the loader name, the count model's name and
    the two band edges as exact hexadecimal floats, so the key is the same on
    every platform and any change of band changes it.
    """
    low, high = (float(edge).hex() for edge in flux_range_jy)
    digest = hashlib.sha256("\0".join((loader, model, low, high)).encode()).digest()
    return tuple(int(word) for word in np.frombuffer(digest, dtype=">u4"))


def population_generator(
    seed: int, loader: str, model: str, flux_range_jy: tuple[float, float]
) -> np.random.Generator:
    """The generator of one population under ``seed``."""
    return np.random.default_rng(
        np.random.SeedSequence(
            seed, spawn_key=population_spawn_key(loader, model, flux_range_jy)
        )
    )
