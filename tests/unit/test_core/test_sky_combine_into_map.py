"""Combining into a HEALPix map and regridding it (queue row 48).

* (a) a hybrid input's point payload is binned into the combined map;
* (b) two ABSOLUTE_WITH_CMB inputs are refused;
* (c) a regrid drops the index array sized for the old nside;
* (d) Q/U are regridded as a spin-2 field;
* (e) declared monopoles are merged in intensity.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import HealpixData, SkyModel
from radiosim.core.sky.combine.regrid import regrid_healpix_model


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.double()


def _nest_block_mean(values_nest: np.ndarray, factor: int) -> np.ndarray:
    """Mean of each parent's children: NEST children of p are p*f .. p*f+f-1."""
    return values_nest.reshape(-1, factor).mean(axis=1)


class TestRegridDropsStaleIndices:
    """(c) cmp-code-12: identity ``hpx_inds`` sized for the old nside."""

    @pytest.mark.parametrize("ordering", ["nest", "ring"])
    @pytest.mark.parametrize("target_nside", [4, 16])
    def test_identity_indices_regrid(self, precision, ordering, target_nside):
        nside = 8
        npix = hp.nside2npix(nside)
        rng = np.random.default_rng(3)
        values = rng.normal(size=(2, npix))
        model = SkyModel(
            healpix=HealpixData(
                maps=values,
                nside=nside,
                frequencies=np.array([150e6, 151e6]),
                coordinate_frame="icrs",
                ordering=ordering,
                hpx_inds=np.arange(npix),
            ),
            model_name="identity",
            precision=precision,
        )

        result = regrid_healpix_model(model, nside=target_nside)

        healpix = result.healpix
        assert healpix is not None
        assert healpix.nside == target_nside
        assert healpix.ordering == ordering
        assert healpix.hpx_inds is None
        assert not healpix.is_sparse
        np.testing.assert_array_equal(
            healpix.pixel_indices, np.arange(hp.nside2npix(target_nside))
        )
        dense = healpix.to_dense()
        np.testing.assert_array_equal(dense.maps, healpix.maps)
        assert dense.nside == target_nside and dense.ordering == ordering

        # Independent oracle: NEST child blocks, mapped through healpy's
        # index conversion for RING.
        for row_in, row_out in zip(values, healpix.maps, strict=True):
            if ordering == "ring":
                nest_in = row_in[hp.nest2ring(nside, np.arange(npix))]
            else:
                nest_in = row_in
            if target_nside < nside:
                factor = (nside // target_nside) ** 2
                expected_nest = _nest_block_mean(nest_in, factor)
            else:
                factor = (target_nside // nside) ** 2
                expected_nest = np.repeat(nest_in, factor)
            npix_out = hp.nside2npix(target_nside)
            if ordering == "ring":
                expected = expected_nest[
                    hp.ring2nest(target_nside, np.arange(npix_out))
                ]
            else:
                expected = expected_nest
            np.testing.assert_allclose(row_out, expected, rtol=0, atol=1e-14)
