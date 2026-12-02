"""The three inpainting methods on a real map, against the known truth.

The truth is the Remazeilles et al. (2015) reprocessed 408 MHz Haslam map (the
file ``pygdsm`` and the ``haslam`` loader download), averaged to NSIDE 128. Its
bright sources were already removed by its authors. Eight 100 Jy Gaussian sources
(FWHM 2 pixels, about one Haslam beam) are added: four next to bright Galactic
structure and four in quiet fields. Each is subtracted with a catalogue (so the
candidates are the same under every method) and the result is compared with the
truth: the error on the pixels the fill wrote, and the flux left or taken
within 6 pixels of the source.

The map is read from the astropy download cache only; when it is not there the
test is skipped, never downloaded.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest
from scipy.constants import c as C_M_S
from scipy.constants import k as K_B

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    MonopoleConvention,
    SkyModel,
    SkyProvenance,
    SourceSubtractionStatus,
    create_from_arrays,
    subtract_bright_sources,
)
from radiosim.core.sky.operations.inpainting import InpaintError

pytestmark = pytest.mark.integration

HASLAM_URL = (
    "https://lambda.gsfc.nasa.gov/data/foregrounds/haslam_2014/"
    "haslam408_dsds_Remazeilles2014.fits"
)
NSIDE = 128
FREQ = 408e6
FLUX_JY = 100.0
FWHM_PIX = 2.0
#: Galactic (l, b) in degrees.
STRUCTURE = {
    "l=15 b=1.5": (15.0, 1.5),
    "l=80 b=1.5": (80.0, 1.5),
    "l=300 b=-1": (300.0, -1.0),
    "l=0 b=4": (0.0, 4.0),
}
QUIET = {
    "l=150 b=60": (150.0, 60.0),
    "l=250 b=-55": (250.0, -55.0),
    "l=40 b=75": (40.0, 75.0),
    "l=200 b=-30": (200.0, -30.0),
}
METHODS = {
    "minimum_curvature": {"inpaint_method": "minimum_curvature"},
    "fitted_background": {"inpaint_method": "fitted_background"},
    "harmonic lmax 64": {"inpaint_method": "harmonic", "inpaint_lmax": 64},
    "harmonic lmax 128": {"inpaint_method": "harmonic", "inpaint_lmax": 128},
}
#: Largest value measured on this sample (2026-12-02), per method, over the four
#: quiet fields: fill rms error (K) and |net flux error| within 6 pixels (Jy).
QUIET_MEASURED = {
    "minimum_curvature": (0.279, 0.91),
    "fitted_background": (0.542, 1.51),
    "harmonic lmax 64": (1.654, 10.72),
    "harmonic lmax 128": (2.965, 18.10),
}
#: The same over the four fields next to Galactic structure.
STRUCTURE_MEASURED = {
    "minimum_curvature": (32.04, 207.85),
    "fitted_background": (66.51, 85.12),
    "harmonic lmax 64": (55.37, 267.85),
    "harmonic lmax 128": (53.13, 305.26),
}


def _truth() -> np.ndarray:
    from astropy.utils.data import download_file, is_url_in_cache

    if not is_url_in_cache(HASLAM_URL):
        pytest.skip("the Haslam 408 MHz map is not in the astropy download cache")
    path = download_file(HASLAM_URL, cache=True)
    return np.asarray(hp.ud_grade(hp.read_map(path, dtype=np.float64), NSIDE))


@pytest.fixture(scope="module")
def sample() -> dict[str, object]:
    truth = _truth()
    npix = hp.nside2npix(NSIDE)
    resol = hp.nside2resol(NSIDE)
    vectors = np.array(hp.pix2vec(NSIDE, np.arange(npix)))
    jy_per_k = 2.0 * K_B * FREQ**2 / C_M_S**2 * (4.0 * np.pi / npix) / 1e-26
    sigma = FWHM_PIX * resol / np.sqrt(8.0 * np.log(2.0))
    maps = truth.copy()
    sites = {**STRUCTURE, **QUIET}
    for lon, lat in sites.values():
        centre = hp.ang2vec(np.radians(90.0 - lat), np.radians(lon))
        shape = np.exp(
            -0.5 * (np.arccos(np.clip(centre @ vectors, -1, 1)) / sigma) ** 2
        )
        maps += shape / shape.sum() * FLUX_JY / jy_per_k

    from astropy.coordinates import SkyCoord

    icrs = SkyCoord(
        l=[v[0] for v in sites.values()],
        b=[v[1] for v in sites.values()],
        unit="deg",
        frame="galactic",
    ).icrs
    precision = PrecisionConfig.precise()
    n = len(sites)
    catalog = create_from_arrays(
        ra_rad=np.asarray(icrs.ra.rad),
        dec_rad=np.asarray(icrs.dec.rad),
        flux=np.full(n, FLUX_JY),
        spectral_index=np.zeros(n),
        ref_freq=np.full(n, FREQ),
        reference_frequency=FREQ,
        precision=precision,
        model_name="injected",
    )
    sky = SkyModel(
        healpix=HealpixData(
            maps=maps[None, :],
            nside=NSIDE,
            frequencies=np.array([FREQ]),
            coordinate_frame="galactic",
        ),
        model_name="haslam",
        brightness_conversion="rayleigh-jeans",
        provenance=SkyProvenance(
            angular_resolution_rad=(resol, np.pi),
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
            source_subtraction=SourceSubtractionStatus.NONE,
        ),
        precision=precision,
    )

    def run(**kwargs: object) -> np.ndarray:
        cleaned = subtract_bright_sources(
            sky,
            flux_limit_jy=10.0,
            frequency_hz=FREQ,
            gate_mode="reference",
            catalog=catalog,
            **kwargs,  # type: ignore[arg-type]
        )
        assert cleaned.healpix is not None
        return np.asarray(cleaned.healpix.maps)[0]

    unfilled = run(inpaint_mask_sigma=0.0)
    scores: dict[tuple[str, str], tuple[float, float]] = {}
    for method, kwargs in METHODS.items():
        filled_map = run(**kwargs)
        for name, (lon, lat) in sites.items():
            centre = hp.ang2vec(np.radians(90.0 - lat), np.radians(lon))
            disc = hp.query_disc(NSIDE, centre, 6.0 * resol)
            filled = disc[filled_map[disc] != unfilled[disc]]
            assert filled.size > 0
            error = filled_map[filled] - truth[filled]
            net_jy = float(np.sum(filled_map[disc] - truth[disc]) * jy_per_k)
            scores[(method, name)] = (float(np.sqrt(np.mean(error**2))), net_jy)
    return {"scores": scores, "sky": sky, "catalog": catalog}


@pytest.mark.parametrize("method", sorted(METHODS))
def test_quiet_fields(sample: dict[str, object], method: str) -> None:
    scores = sample["scores"]
    assert isinstance(scores, dict)
    rms, net = QUIET_MEASURED[method]
    for name in QUIET:
        fill_rms, net_jy = scores[(method, name)]
        assert fill_rms <= 1.05 * rms
        assert abs(net_jy) <= 1.05 * net


@pytest.mark.parametrize("method", sorted(METHODS))
def test_next_to_galactic_structure(sample: dict[str, object], method: str) -> None:
    scores = sample["scores"]
    assert isinstance(scores, dict)
    rms, net = STRUCTURE_MEASURED[method]
    for name in STRUCTURE:
        fill_rms, net_jy = scores[(method, name)]
        assert fill_rms <= 1.05 * rms
        assert abs(net_jy) <= 1.05 * net


def test_harmonic_at_the_full_band_limit_does_not_converge(
    sample: dict[str, object],
) -> None:
    """lmax = 3*nside - 1 on this map: the change is still above 1e-6 of the scale."""
    sky = sample["sky"]
    catalog = sample["catalog"]
    assert isinstance(sky, SkyModel) and isinstance(catalog, SkyModel)
    with pytest.raises(InpaintError, match="did not converge in 200"):
        subtract_bright_sources(
            sky,
            flux_limit_jy=10.0,
            frequency_hz=FREQ,
            gate_mode="reference",
            catalog=catalog,
            inpaint_method="harmonic",
            inpaint_lmax=3 * NSIDE - 1,
            inpaint_max_iterations=200,
        )
