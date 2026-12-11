"""Filesystem loading of packaged catalog footprint assets.

Kept separate from :mod:`registry.catalogs` so the catalog *metadata*
module stays pure data (frozen Pydantic entries) with no filesystem IO.
"""

from __future__ import annotations

import hashlib
from functools import cache
from importlib import resources

import numpy as np

from ..containers import SkyFootprint

# Package-relative location of the packaged NPZ footprint assets.
_FOOTPRINT_RESOURCE_PATH = ("core", "sky", "data", "footprints")


class FootprintAssetIntegrityError(ValueError):
    """A packaged footprint asset's pixels do not match a recorded SHA-256.

    ``recorded_by`` names the record that disagrees: ``"asset"`` for the
    hash the file itself stores, ``"registry"`` for the one its catalog
    entry declares.
    """

    def __init__(
        self, asset_name: str, recorded_by: str, expected: str, actual: str
    ) -> None:
        self.asset_name = asset_name
        self.recorded_by = recorded_by
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"Footprint asset {asset_name!r}: pixel list SHA-256 {actual} "
            f"does not match the {recorded_by}'s recorded {expected}."
        )


def footprint_hpx_sha256(hpx_inds: np.ndarray) -> str:
    """SHA-256 of a footprint pixel list as little-endian int64 bytes."""
    return hashlib.sha256(np.asarray(hpx_inds, dtype="<i8").tobytes()).hexdigest()


@cache
def load_catalog_footprint_asset(
    asset_name: str, expected_hpx_sha256: str | None = None
) -> SkyFootprint:
    """Load a packaged catalog footprint asset by file name.

    The pixel list is checked against the SHA-256 the file stores
    (``hpx_inds_sha256``, written by the ``catalog_footprints_v2``
    generator) and against ``expected_hpx_sha256``, the catalog entry's
    ``footprint_hpx_sha256``, whichever are present. Assets that record
    no hash and loads that expect none are not checked.

    Raises:
        FootprintAssetIntegrityError: either hash disagrees with the pixels.
    """
    resource = resources.files("radiosim")
    for part in _FOOTPRINT_RESOURCE_PATH:
        resource = resource.joinpath(part)
    resource = resource.joinpath(asset_name)
    with resource.open("rb") as handle, np.load(handle, allow_pickle=False) as payload:
        nside = int(payload["nside"])
        coordinate_frame = str(np.asarray(payload["coordinate_frame"]).item())
        hpx_inds = np.asarray(payload["hpx_inds"], dtype=np.int64)
        stored_sha256 = (
            str(np.asarray(payload["hpx_inds_sha256"]).item())
            if "hpx_inds_sha256" in payload.files
            else None
        )
    if stored_sha256 is not None or expected_hpx_sha256 is not None:
        actual = footprint_hpx_sha256(hpx_inds)
        for recorded_by, expected in (
            ("asset", stored_sha256),
            ("registry", expected_hpx_sha256),
        ):
            if expected is not None and expected != actual:
                raise FootprintAssetIntegrityError(
                    asset_name, recorded_by, expected, actual
                )
    return SkyFootprint(
        nside=nside,
        coordinate_frame=coordinate_frame,
        hpx_inds=hpx_inds,
    )
