"""Shared client-side point-source region filtering helpers.

Region filtering convention
---------------------------
Loaders follow a **dual convention** depending on data source:

**Server-side pre-filter (network catalogs).** VizieR and RACS loaders ask
the server for a region guaranteed to contain the requested one
(:mod:`~radiosim.core.sky.support.server_region`: an enclosing cone for VizieR,
coordinate ranges for RACS on CASDA TAP) to reduce download volume. The
**client-side trim** via :func:`apply_point_region_filter` alone decides
membership, so the final arrays match RadioSim
:class:`~radiosim.core.sky.operations.region.SkyRegion` semantics exactly,
whatever shape the server would have given a box or circle.

**Client-side post-build (file and synthetic loaders).** FITS, BBS, skyh5,
pyradiosky, and synthetic loaders read or generate full tables/maps first, then
apply :func:`apply_point_region_filter` (point paths) or HEALPix mask cropping
(diffuse paths) once columnar arrays or maps exist.

Use :meth:`~radiosim.core.sky.containers.model.SkyModel.filter_region` to apply
the same region semantics to an already-built model.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..operations.region import SkyRegion


def apply_point_region_filter(
    arrays: Mapping[str, np.ndarray | None],
    region: SkyRegion | None,
    *,
    ra_key: str = "ra_rad",
    dec_key: str = "dec_rad",
) -> dict[str, np.ndarray | None]:
    """Return point-source arrays masked to ``region``.

    Parameters
    ----------
    arrays
        Columnar arrays keyed by name. Every array whose length matches the
        coordinate columns is masked in lockstep.
    region
        Sky region to apply. When ``None``, returns a shallow copy unchanged.
    ra_key, dec_key
        Keys for right-ascension and declination columns in radians.
    """
    result = dict(arrays)
    ra = result.get(ra_key)
    dec = result.get(dec_key)
    if region is None or ra is None or dec is None:
        return result

    mask = np.asarray(region.contains(ra, dec), dtype=bool)
    for key, values in result.items():
        if values is not None and len(values) == len(mask):
            result[key] = values[mask]
    return result


def deduplicate_union_point_sources(
    arrays: Mapping[str, np.ndarray | None],
    *,
    source_id_key: str = "source_id",
    source_name_key: str = "source_name",
    ra_key: str = "ra_rad",
    dec_key: str = "dec_rad",
    coord_decimals: int = 8,
) -> dict[str, np.ndarray | None]:
    """Deduplicate sources that appear in multiple union sub-regions.

    Two rows are the same source when their ``source_id``, their
    ``source_name`` (each where the column is present) and their position,
    rounded to ``coord_decimals`` in radians (2 mas), all agree: a row two
    sub-region answers both hold is the same in each of them. A name alone is not
    enough, because a catalogue can list several components of one source under
    its name. Returns arrays indexed by the first occurrence of each source.
    """
    result = dict(arrays)
    ra = result.get(ra_key)
    dec = result.get(dec_key)
    if ra is None or dec is None or len(ra) == 0:
        return result

    position = np.round(np.column_stack([ra, dec]), decimals=coord_decimals)
    # One integer code per distinct value, so text and numbers sort together.
    codes = [np.unique(position, axis=0, return_inverse=True)[1].reshape(-1)]
    for key in (source_id_key, source_name_key):
        values = result.get(key)
        if values is not None:
            codes.append(np.unique(values, return_inverse=True)[1].reshape(-1))
    _, unique_idx = np.unique(np.column_stack(codes), axis=0, return_index=True)

    unique_idx = np.sort(unique_idx)
    for key, values in result.items():
        if values is not None and len(values) == len(ra):
            result[key] = values[unique_idx]
    return result
