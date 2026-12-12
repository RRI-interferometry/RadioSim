"""``fits_image``: spectral and Stokes axes read from the WCS, and the coverage
of an image that is a patch of the sky.

Oracles: the relations of FITS WCS paper III (Greisen et al. 2006) evaluated
here by hand, the Stokes codes of the FITS standard, and the solid angle of a
projected square. Every file is written here.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import healpy as hp
import numpy as np
import pytest
from astropy.io import fits

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import prepare_sky_model
from radiosim.core.sky.containers import SkyCoverage
from radiosim.core.sky.loaders.fits import (
    FitsAxisError,
    FitsSpectralAxisError,
    FitsStokesAxisError,
    load_fits_image,
)
from radiosim.core.sky.operations.region import SkyRegion

pytest.importorskip("reproject")

P = PrecisionConfig.double()
C = 299792458.0
NU0 = 1420.40575177e6
N = 9
HEALPIX: dict[str, Any] = {
    "representation": "healpix_map",
    "nside": 64,
    "resampling": "interpolate",
    "resolution_limit": 1e-3,
}
POINTS: dict[str, Any] = {"representation": "point_sources"}


def _write(tmp_path: Path, data: np.ndarray, **cards: object) -> str:
    """A SIN image at (10, -30) deg with 2 deg pixels; ``None`` drops a card."""
    header = fits.Header()
    base: dict[str, object] = {
        "CTYPE1": "RA---SIN",
        "CTYPE2": "DEC--SIN",
        "CRVAL1": 10.0,
        "CRVAL2": -30.0,
        "CDELT1": -2.0,
        "CDELT2": 2.0,
        "CRPIX1": (N + 1) / 2,
        "CRPIX2": (N + 1) / 2,
        "RADESYS": "ICRS",
        "BUNIT": "Jy/pixel",
    }
    for key, value in (base | cards).items():
        if value is not None:
            header[key] = value
    path = tmp_path / f"image{len(list(tmp_path.iterdir()))}.fits"
    fits.PrimaryHDU(data=data, header=header).writeto(path)
    return str(path)


def _cube(n: int = 3) -> np.ndarray:
    """Plane ``k`` (from 1) is ``k`` everywhere."""
    return np.arange(1.0, n + 1)[:, None, None] * np.ones((N, N))


def _planes(path: str, **kwargs: Any) -> dict[float, float]:
    """Frequency (Hz) -> the plane value found there, on the point route."""
    sky = load_fits_image(path, precision=P, **POINTS, **kwargs)
    assert sky.point is not None and sky.point.spectrum is not None
    flux = np.asarray(sky.point.spectrum.flux)
    assert np.all(flux == flux[:, :1])
    return dict(
        zip(sky.point.spectrum.frequencies.tolist(), flux[:, 0].tolist(), strict=True)
    )


def _assert_planes(found: dict[float, float], expected_hz: list[float]) -> None:
    """Plane ``k`` is at ``expected_hz[k]``; the loader sorts by frequency."""
    order = np.argsort(expected_hz)
    np.testing.assert_allclose(list(found), np.array(expected_hz)[order], rtol=2e-15)
    assert list(found.values()) == (order + 1.0).tolist()


# ---------------------------------------------------------------------------
# Spectral axis (medium 48)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "increment",
    [
        {"CDELT3": 1e6},
        {"CDELT3": 0.5e6, "PC3_3": 2.0},
        {
            "CDELT1": None,
            "CDELT2": None,
            "CD1_1": -2.0,
            "CD2_2": 2.0,
            "CD3_3": 1e6,
        },
        {"CDELT3": 1.0, "CUNIT3": "MHz", "CRVAL3": 100.0},
    ],
    ids=["CDELT", "PC", "CD", "MHz"],
)
def test_a_freq_axis_is_the_same_however_its_increment_is_written(tmp_path, increment):
    """The parent read CDELT alone: 1 Hz steps for CD3_3, and half the PC step."""
    cards = {"CTYPE3": "FREQ", "CRVAL3": 100e6, "CRPIX3": 1.0} | increment
    path = _write(tmp_path, _cube(), **cards)
    assert _planes(path) == {100e6: 1.0, 101e6: 2.0, 102e6: 3.0}


def _relativistic(beta: float) -> float:
    return NU0 * math.sqrt((1 - beta) / (1 + beta))


@pytest.mark.parametrize(
    ("cards", "frequency"),
    [
        ({"CTYPE3": "VRAD", "CRVAL3": -2e5, "CDELT3": 5e4}, lambda v: NU0 * (1 - v / C)),
        ({"CTYPE3": "VOPT", "CRVAL3": -2e5, "CDELT3": 5e4}, lambda v: NU0 / (1 + v / C)),
        ({"CTYPE3": "ZOPT", "CRVAL3": 0.5, "CDELT3": 0.1}, lambda z: NU0 / (1 + z)),
        ({"CTYPE3": "VELO", "CRVAL3": 1e7, "CDELT3": 1e7}, lambda v: _relativistic(v / C)),
        ({"CTYPE3": "BETA", "CRVAL3": 0.1, "CDELT3": 0.1}, _relativistic),
        ({"CTYPE3": "WAVE", "CRVAL3": 2.0, "CDELT3": 0.1}, lambda w: C / w),
        ({"CTYPE3": "WAVN", "CRVAL3": 0.5, "CDELT3": 0.1}, lambda k: C * k),
        ({"CTYPE3": "AFRQ", "CRVAL3": 1e9, "CDELT3": 1e7}, lambda w: w / (2 * math.pi)),
    ],
    ids=lambda value: value["CTYPE3"] if isinstance(value, dict) else "",
)  # fmt: skip
def test_a_spectral_axis_that_is_not_freq_is_converted(tmp_path, cards, frequency):
    """The parent read plane 1 at RESTFRQ and dropped the others."""
    path = _write(tmp_path, _cube(), CRPIX3=1.0, RESTFRQ=NU0, **cards)
    world = [cards["CRVAL3"] + k * cards["CDELT3"] for k in range(3)]
    _assert_planes(_planes(path), [frequency(value) for value in world])


def test_a_velocity_unit_and_restwav_are_read(tmp_path):
    path = _write(
        tmp_path, _cube(), CTYPE3="VOPT", CUNIT3="km/s", CRVAL3=100.0, CDELT3=50.0,
        CRPIX3=1.0, RESTWAV=0.21,
    )  # fmt: skip
    velocities = (1e5, 1.5e5, 2e5)
    _assert_planes(_planes(path), [C / 0.21 / (1 + v / C) for v in velocities])


def test_the_aips_spellings_follow_their_definition(tmp_path):
    """``FELO`` planes are regular in frequency, with the increment given as an
    optical velocity at the reference pixel; ``VELREF`` above 256 makes a
    ``VELO`` axis a radio velocity."""
    felo = _write(
        tmp_path, _cube(), CTYPE3="FELO-HEL", CRVAL3=1e6, CDELT3=1e4, CRPIX3=1.0,
        RESTFREQ=NU0,
    )  # fmt: skip
    nu_ref = NU0 / (1 + 1e6 / C)
    step = -(nu_ref**2) / (NU0 * C) * 1e4
    found = _planes(felo)
    np.testing.assert_allclose(
        list(found), [nu_ref + k * step for k in (2, 1, 0)], rtol=1e-13
    )
    velo = {
        "CTYPE3": "VELO-LSR",
        "CRVAL3": 1e6,
        "CDELT3": 1e4,
        "CRPIX3": 1.0,
        "RESTFREQ": NU0,
    }
    radio = _write(tmp_path, _cube(), VELREF=257, **velo)
    _assert_planes(_planes(radio), [NU0 * (1 - v / C) for v in (1e6, 1.01e6, 1.02e6)])
    with pytest.raises(FitsSpectralAxisError, match="no VELREF"):
        _planes(_write(tmp_path, _cube(), **velo))


@pytest.mark.parametrize("route", [HEALPIX, POINTS], ids=["healpix", "points"])
def test_requested_channels_of_a_velocity_cube_take_their_own_planes(tmp_path, route):
    """The audit's case: on the parent every channel was plane 1."""
    path = _write(
        tmp_path, _cube(), CTYPE3="VRAD", CRVAL3=0.0, CDELT3=1e6, CRPIX3=1.0,
        RESTFRQ=NU0, BUNIT="K", SPECSYS="LSRK",
    )  # fmt: skip
    asked = np.array([NU0 * (1 - 2e6 / C), NU0])
    sky = load_fits_image(path, precision=P, frequencies=asked, **route)
    if sky.healpix is not None:
        peaks = np.asarray(sky.healpix.maps).max(axis=1)
    else:
        assert sky.point is not None and sky.point.spectrum is not None
        flux = np.asarray(sky.point.spectrum.flux)
        # Rayleigh-Jeans flux of a fixed temperature goes as the frequency squared.
        peaks = flux.max(axis=1) / flux[1].max() * (NU0 / asked) ** 2
    np.testing.assert_allclose(peaks, [3.0, 1.0], rtol=1e-12)
    notes = sky.provenance.notes or ""
    assert f"frequencies from the VRAD axis with rest frequency {NU0!r} Hz" in notes
    assert "SPECSYS=LSRK (not corrected)" in notes


@pytest.mark.parametrize(
    ("cards", "error", "named"),
    [
        ({"CTYPE3": "VRAD", "CDELT3": 1e3}, FitsSpectralAxisError, "RESTFRQ"),
        (
            {"CTYPE3": "VRAD", "CDELT3": 1e3, "RESTFRQ": NU0, "RESTWAV": 0.2},
            FitsSpectralAxisError,
            "disagree",
        ),
        ({"CTYPE3": "AWAV", "CRVAL3": 0.2}, FitsSpectralAxisError, "AWAV"),
        ({"CTYPE3": "ENER", "CRVAL3": 1e-25}, FitsSpectralAxisError, "ENER"),
        ({"CTYPE3": "WAVE", "CRVAL3": 0.0}, FitsSpectralAxisError, "not positive"),
        (
            {"CTYPE3": "FREQ", "CRVAL3": 1e8, "CUNIT3": "K"},
            FitsSpectralAxisError,
            "CUNIT3",
        ),
        ({"CTYPE3": "VELOCITY", "RESTFRQ": NU0}, FitsAxisError, "CTYPE3='VELOCITY'"),
        ({"CTYPE3": "CHANNEL"}, FitsAxisError, "CTYPE3='CHANNEL'"),
        ({}, FitsAxisError, "CTYPE3=''"),
        (
            {"CTYPE3": "FREQ", "CRVAL3": 1e8, "CDELT3": 1e6, "PC3_1": 0.1},
            FitsAxisError,
            "mixes it",
        ),
    ],
    ids=[
        "no-rest-frequency",
        "two-rest-frequencies",
        "air-wavelength",
        "energy",
        "zero-wavelength",
        "unit",
        "VELOCITY",
        "CHANNEL",
        "unnamed",
        "coupled",
    ],
)
def test_an_axis_without_a_meaning_is_refused_by_name(tmp_path, cards, error, named):
    """With a frequency given, the parent loaded plane 1 for all but the unit and
    coupled cases, where astropy's own error came out."""
    cards = {"CRPIX3": 1.0, "CRVAL3": 0.0, "CDELT3": 1.0} | cards
    path = _write(tmp_path, _cube(), **cards)
    with pytest.raises(error, match=named):
        load_fits_image(path, precision=P, frequencies=np.array([1e8]), **POINTS)


def test_a_degenerate_unnamed_axis_still_loads(tmp_path):
    path = _write(tmp_path, _cube(1))
    assert _planes(path, frequencies=np.array([1e8])) == {1e8: 1.0}


def test_the_spectral_axis_may_come_first(tmp_path):
    """FITS axis 1 is the spectrum, axes 2 and 3 the sky."""
    data = np.zeros((N, N, 3))
    data[:] = [1.0, 2.0, 3.0]
    mid = (N + 1) / 2
    path = _write(
        tmp_path, data, CTYPE1="FREQ", CRVAL1=1e8, CDELT1=1e6, CRPIX1=1.0,
        CTYPE2="RA---SIN", CRVAL2=10.0, CDELT2=-2.0, CRPIX2=mid,
        CTYPE3="DEC--SIN", CRVAL3=-30.0, CDELT3=2.0, CRPIX3=mid,
    )  # fmt: skip
    assert _planes(path) == {100e6: 1.0, 101e6: 2.0, 102e6: 3.0}


# ---------------------------------------------------------------------------
# Stokes axis (sky-diffuse-loaders-F11)
# ---------------------------------------------------------------------------

_STOKES = {"CTYPE3": "STOKES", "CRPIX3": 1.0, "CDELT3": 1.0}


def _stokes_peaks(sky: Any) -> dict[str, float]:
    point = sky.point
    peaks = {"I": np.asarray(point.flux), "Q": point.stokes_q, "U": point.stokes_u}
    peaks["V"] = point.stokes_v
    return {
        name: float(np.max(np.abs(values)))
        for name, values in peaks.items()
        if values is not None and np.any(np.asarray(values) != 0)
    }


@pytest.mark.parametrize("held", ["axis", "header"])
@pytest.mark.parametrize(("code", "name"), [(1, "I"), (2, "Q"), (3, "U"), (4, "V")])
def test_a_single_plane_is_the_stokes_parameter_its_code_names(
    tmp_path, code, name, held
):
    """The parent loaded each of these as Stokes I. ``header``: a 2-D image that
    kept the card of the axis it lost."""
    data = _cube(1) if held == "axis" else _cube(1)[0]
    extra = {} if held == "axis" else {"WCSAXES": 3}
    path = _write(tmp_path, data, CRVAL3=float(code), **extra, **_STOKES)
    sky = load_fits_image(
        path,
        precision=P,
        frequencies=np.array([1e8]),
        polarization_reference="frame_north" if name in "QU" else None,
        **POINTS,
    )
    assert _stokes_peaks(sky) == {name: 1.0}
    statement = f"file holds Stokes {name} only, Stokes I is zero"
    assert (statement in (sky.provenance.notes or "")) is (name != "I")


@pytest.mark.parametrize("code", [0, -1, -5, 5])
def test_a_plane_that_is_not_a_stokes_parameter_is_refused(tmp_path, code):
    path = _write(tmp_path, _cube(1), CRVAL3=float(code), **_STOKES)
    with pytest.raises(FitsStokesAxisError, match=rf"code\(s\) {code}"):
        load_fits_image(path, precision=P, frequencies=np.array([1e8]), **POINTS)


def test_stokes_codes_follow_the_cd_matrix_and_must_be_integers(tmp_path):
    cd = {"CDELT1": None, "CDELT2": None, "CD1_1": -2.0, "CD2_2": 2.0}
    cards = cd | {"CTYPE3": "STOKES", "CRPIX3": 1.0, "CRVAL3": 1.0}
    load = {
        "precision": P,
        "frequencies": np.array([1e8]),
        "polarization_reference": "frame_north",
        **POINTS,
    }
    # I, U: the parent read codes 1, 2.
    sky = load_fits_image(_write(tmp_path, _cube(2), CD3_3=2.0, **cards), **load)
    assert _stokes_peaks(sky) == {"I": 1.0, "U": 2.0}
    with pytest.raises(FitsStokesAxisError, match="not integer"):
        load_fits_image(_write(tmp_path, _cube(2), CD3_3=0.5, **cards), **load)


def test_one_file_per_stokes_parameter_adds_up_to_the_cube(tmp_path):
    """Separate I and Q files, combined, hold what the I, Q cube holds."""
    cube = _cube(2)
    load = {"precision": P, "frequencies": np.array([1e8]), **HEALPIX}
    polarized = load | {"polarization_reference": "frame_north"}
    i_file = _write(tmp_path, cube[:1], CRVAL3=1.0, **_STOKES)
    q_file = _write(tmp_path, cube[1:], CRVAL3=2.0, **_STOKES)
    both = load_fits_image(
        _write(tmp_path, cube, CRVAL3=1.0, **_STOKES), **polarized
    ).healpix
    combined = prepare_sky_model(
        [load_fits_image(i_file, **load), load_fits_image(q_file, **polarized)],
        representation="healpix_map",
        frequencies=np.array([1e8]),
        mixed_model_policy="allow",
        precision=P,
    ).healpix
    assert both is not None and combined is not None
    assert np.asarray(both.q_maps).max() > 0
    np.testing.assert_allclose(combined.maps, both.maps, rtol=1e-14)
    np.testing.assert_allclose(combined.q_maps, both.q_maps, rtol=1e-14)


# ---------------------------------------------------------------------------
# Coverage of a patch (low 11)
# ---------------------------------------------------------------------------

_FOOTPRINT_PIXEL = 1.0 / hp.nside2npix(256)


def _coverage(path: str, **kwargs: Any) -> Any:
    load = {"precision": P, "frequencies": np.array([1e8]), **HEALPIX} | kwargs
    return load_fits_image(path, **load).provenance


def _separation_deg(provenance: Any, ra: float, dec: float) -> np.ndarray:
    footprint = provenance.coverage_footprint
    assert footprint.coordinate_frame == "icrs"
    vectors = np.array(hp.pix2vec(footprint.nside, footprint.hpx_inds))
    centre = hp.ang2vec(ra, dec, lonlat=True)
    return np.degrees(np.arccos(np.clip(centre @ vectors, -1, 1)))


@pytest.mark.parametrize("route", [HEALPIX, POINTS], ids=["healpix", "points"])
def test_a_patch_covers_its_own_sky(tmp_path, route):
    """18 x 18 deg in the SIN plane: the solid angle is the integral of
    ``1 / sqrt(1 - l^2 - m^2)`` over the square."""
    path = _write(tmp_path, np.ones((N, N)))
    load = {"precision": P, "frequencies": np.array([1e8])}
    provenance = load_fits_image(path, **load, **route).provenance
    assert provenance.sky_coverage is SkyCoverage.PARTIAL_SKY

    half = math.radians(9.0)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    x, y = np.meshgrid(half * nodes, half * nodes)
    area = float(
        np.sum(np.outer(weights, weights) * half**2 / np.sqrt(1 - x**2 - y**2))
    )
    fraction = area / (4 * math.pi)
    # The border pixels: perimeter over pixel width.
    border = 4 * 18.0 / math.degrees(hp.nside2resol(256)) * _FOOTPRINT_PIXEL
    assert abs(provenance.coverage_fraction - fraction) < border
    # Nothing farther than the corner, sqrt(2) * 9 deg in the plane.
    corner = math.degrees(math.asin(math.sqrt(2) * half))
    assert _separation_deg(provenance, 10.0, -30.0).max() < corner + 0.3


def test_blank_pixels_are_not_covered_and_zeros_are(tmp_path):
    data = np.zeros((N, N))
    data[4, 4] = 1.0
    zeros = _coverage(_write(tmp_path, data)).coverage_fraction
    whole = _coverage(_write(tmp_path, np.ones((N, N)))).coverage_fraction
    assert zeros == whole
    data[:, :5] = np.nan  # the eastern five columns of nine
    data[4, 7] = 1.0
    blanked = _coverage(_write(tmp_path, data))
    assert blanked.coverage_fraction < 0.7 * whole
    ra, _ = hp.pix2ang(256, blanked.coverage_footprint.hpx_inds, lonlat=True)
    assert np.all((ra < 10.5) | (ra > 180.0))


def test_an_image_smaller_than_a_footprint_pixel_is_not_lost(tmp_path):
    """An empty footprint would claim to share no sky with any other model."""
    path = _write(tmp_path, np.ones((N, N)), CDELT1=-1e-4, CDELT2=1e-4)
    small = _coverage(path, **{"representation": "point_sources"} | dict.fromkeys(
        ("nside", "resampling", "resolution_limit")))  # fmt: skip
    held = hp.ang2pix(256, 10.0, -30.0, lonlat=True)
    assert held in small.coverage_footprint.hpx_inds
    assert small.coverage_footprint.hpx_inds.size <= 4


@pytest.mark.parametrize(
    ("ctype", "ny", "nx", "cdelt"),
    [("CAR", 90, 180, 2.0), ("MOL", 85, 170, 2.0), ("AIT", 85, 170, 2.0)],
)
def test_an_all_sky_image_is_full_sky(tmp_path, ctype, ny, nx, cdelt):
    path = _write(
        tmp_path, np.ones((ny, nx)), CTYPE1=f"GLON-{ctype}", CTYPE2=f"GLAT-{ctype}",
        CRVAL1=0.0, CRVAL2=0.0, CDELT1=-cdelt, CDELT2=cdelt,
        CRPIX1=(nx + 1) / 2, CRPIX2=(ny + 1) / 2, RADESYS=None, BUNIT="K",
    )  # fmt: skip
    provenance = _coverage(path, output_frame="galactic")
    assert provenance.sky_coverage is SkyCoverage.FULL_SKY
    assert provenance.coverage_fraction == 1.0
    assert provenance.coverage_footprint is None


def test_a_region_cuts_the_image_footprint(tmp_path):
    """The parent recorded the whole region, image or not."""
    path = _write(tmp_path, np.ones((N, N)))
    whole = _coverage(path)
    around = _coverage(path, region=SkyRegion.sky_circle(10.0, -30.0, 40.0))
    assert around.coverage_fraction == whole.coverage_fraction
    inner = _coverage(path, region=SkyRegion.sky_circle(10.0, -30.0, 4.0))
    assert _separation_deg(inner, 10.0, -30.0).max() < 4.0 + 0.5
    cap = (1 - math.cos(math.radians(4.0))) / 2
    assert cap <= inner.coverage_fraction < 1.2 * cap


def test_two_patches_combine_to_the_union_of_their_footprints(tmp_path):
    """With both labelled full-sky, the parent's union was the whole sky."""
    load = {"precision": P, "frequencies": np.array([1e8]), **HEALPIX}
    south = load_fits_image(_write(tmp_path, np.ones((N, N))), **load)
    north = load_fits_image(_write(tmp_path, np.ones((N, N)), CRVAL2=40.0), **load)
    combined = prepare_sky_model(
        [south, north],
        representation="healpix_map",
        frequencies=np.array([1e8]),
        mixed_model_policy="allow",
        precision=P,
    ).provenance
    assert combined.sky_coverage is SkyCoverage.PARTIAL_SKY
    assert combined.coverage_footprint is not None
    parts = [
        set(sky.provenance.coverage_footprint.hpx_inds.tolist())
        for sky in (south, north)
    ]
    assert parts[0].isdisjoint(parts[1])
    assert set(combined.coverage_footprint.hpx_inds.tolist()) == parts[0] | parts[1]
