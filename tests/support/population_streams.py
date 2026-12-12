"""The documented random stream of a synthetic population, rebuilt by hand.

Uses numpy and hashlib alone, not ``radiosim``'s own key function, so a replay
checks the documented key: the SHA-256 digest of the loader name, the count
model's name and the two band edges (exact hexadecimal floats), joined by NUL,
as eight big-endian 32-bit words.
"""

from __future__ import annotations

import hashlib

import numpy as np


def population_stream(
    seed: int, loader: str, model: str, band: tuple[float, float]
) -> np.random.Generator:
    """The generator ``loader`` uses for ``model`` over ``band`` under ``seed``."""
    text = "\0".join((loader, model, band[0].hex(), band[1].hex()))
    words = np.frombuffer(hashlib.sha256(text.encode()).digest(), dtype=">u4")
    return np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=tuple(int(w) for w in words))
    )
