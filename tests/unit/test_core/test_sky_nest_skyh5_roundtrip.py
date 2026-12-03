"""HEALPix pixel order and pixel indices of skyh5 files.

NEST-ordered models survive pyradiosky export and skyh5 round trips, every
stored row lands on the pixel its ``hpx_inds`` entry names, and a file whose
``hpx_inds`` cannot place its rows is refused by name.
"""

from __future__ import annotations

import re
from pathlib import Path

import astropy.units as u
import h5py
import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import Latitude, Longitude

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import HealpixData, SkyModel
from radiosim.core.sky.io.serialization import load_skyh5, save_skyh5, to_pyradiosky
from radiosim.core.sky.loaders.pyradiosky import load_pyradiosky_file
from radiosim.core.sky.loaders.skyh5_multifile import load_skyh5_multifile
from radiosim.core.sky.operations.region import SkyRegion

pyradiosky = pytest.importorskip("pyradiosky")

NSIDE = 8
FREQS = np.array([100e6, 150e6], dtype=np.float64)


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.extended()


def _nest_model(precision: PrecisionConfig, hpx_inds: np.ndarray | None) -> SkyModel:
    n_stored = hp.nside2npix(NSIDE) if hpx_inds is None else len(hpx_inds)
    dtype = precision.sky_model.get_dtype("healpix_maps")
    # Pixel- and channel-distinct values so any reordering shows up.
    maps = (
        10.0 + np.arange(n_stored)[None, :] + 1000.0 * np.arange(len(FREQS))[:, None]
    ).astype(dtype)
    healpix = HealpixData(
        maps=maps,
        nside=NSIDE,
        frequencies=FREQS,
        ordering="nest",
        hpx_inds=hpx_inds,
    )
    return SkyModel(
        healpix=healpix,
        brightness_conversion="rayleigh-jeans",
        precision=precision,
    )


SPARSE_NEST_INDS = np.array([3, 7, 64, 65, 300, 767], dtype=np.int64)


@pytest.mark.parametrize("hpx_inds", [None, SPARSE_NEST_INDS], ids=["dense", "sparse"])
def test_to_pyradiosky_writes_nested_order(precision, hpx_inds):
    sky = _nest_model(precision, hpx_inds)

    psky = to_pyradiosky(sky)

    assert psky.hpx_order == "nested"
    expected_inds = np.arange(hp.nside2npix(NSIDE)) if hpx_inds is None else hpx_inds
    np.testing.assert_array_equal(psky.hpx_inds, expected_inds)
    np.testing.assert_array_equal(psky.stokes[0].value, sky.healpix.maps)


@pytest.mark.parametrize("hpx_inds", [None, SPARSE_NEST_INDS], ids=["dense", "sparse"])
def test_skyh5_round_trip_preserves_nest(precision, tmp_path, hpx_inds):
    sky = _nest_model(precision, hpx_inds)
    path = tmp_path / "nest.skyh5"

    save_skyh5(sky, str(path))
    loaded = load_skyh5(str(path), precision=precision)

    assert loaded.healpix is not None
    assert loaded.healpix.ordering == "nest"
    if hpx_inds is None:
        assert loaded.healpix.hpx_inds is None
    else:
        np.testing.assert_array_equal(loaded.healpix.hpx_inds, hpx_inds)
    np.testing.assert_array_equal(loaded.healpix.frequencies, FREQS)
    np.testing.assert_array_equal(loaded.healpix.maps, sky.healpix.maps)


def test_skyh5_nest_region_load_selects_nest_pixels(precision, tmp_path):
    sky = _nest_model(precision, None)
    path = tmp_path / "nest.skyh5"
    save_skyh5(sky, str(path))
    region = SkyRegion.sky_circle(ra_deg=45.0, dec_deg=30.0, radius_deg=20.0)

    loaded = load_skyh5(str(path), precision=precision, region=region)

    expected = np.flatnonzero(
        region.healpix_mask(NSIDE, coordinate_frame="icrs", nest=True)
    )
    assert loaded.healpix.ordering == "nest"
    np.testing.assert_array_equal(loaded.healpix.hpx_inds, expected)
    np.testing.assert_array_equal(loaded.healpix.maps, sky.healpix.maps[:, expected])


# --------------------------------------------------------------------------- #
# Stored pixel indices: Header/hpx_inds of a file read by load_pyradiosky_file
# --------------------------------------------------------------------------- #

INDEX_NSIDE = 4
INDEX_NPIX = 12 * INDEX_NSIDE**2
INDEX_FREQ_HZ = 100e6
CONE_RA_DEG, CONE_DEC_DEG, CONE_RADIUS_DEG = 45.0, 20.0, 40.0


def _index_region() -> SkyRegion:
    return SkyRegion.sky_circle(
        ra_deg=CONE_RA_DEG, dec_deg=CONE_DEC_DEG, radius_deg=CONE_RADIUS_DEG
    )


def _write_index_file(
    path: Path,
    stored_inds: np.ndarray,
    *,
    hpx_order: str,
    n_rows: int | None = None,
    n_components: int | None = None,
) -> np.ndarray:
    """Write a valid skyh5, then overwrite ``Header/hpx_inds`` with h5py.

    pyradiosky refuses to write some of these arrays, so they are stored as a
    third-party writer could emit them. ``Data/stokes`` holds one row per
    stored index unless ``n_rows`` says otherwise, and ``Header/Ncomponents``
    is the number of stored indices unless ``n_components`` does. Returns the
    written ``(4, 1, n_rows)`` Stokes array.
    """
    rows = int(np.size(stored_inds)) if n_rows is None else n_rows
    written_rows = max(rows, 1)  # pyradiosky cannot write an empty sky
    stokes = np.zeros((4, 1, written_rows))
    for stokes_index in range(4):
        stokes[stokes_index, 0] = (
            1000.0 * (stokes_index + 1) + np.arange(written_rows) + 0.5
        )
    pyradiosky.SkyModel(
        component_type="healpix",
        nside=INDEX_NSIDE,
        hpx_order=hpx_order,
        hpx_inds=np.arange(written_rows),
        stokes=stokes * u.K,
        spectral_type="full",
        freq_array=np.array([INDEX_FREQ_HZ]) * u.Hz,
        frame="icrs",
    ).write_skyh5(str(path))
    with h5py.File(path, "r+") as handle:
        del handle["Header/hpx_inds"]
        handle["Header/hpx_inds"] = stored_inds
        handle["Header/Ncomponents"][()] = (
            np.size(stored_inds) if n_components is None else n_components
        )
        if rows == 0:
            del handle["Data/stokes"]
            handle["Data/stokes"] = stokes[:, :, :0]
            handle["Data/stokes"].attrs["unit"] = "K"
    return stokes[:, :, :rows]


def _full_sky_with(position: int, value: int) -> np.ndarray:
    inds = np.arange(INDEX_NPIX)
    inds[position] = value
    return inds


_ALL = np.arange(INDEX_NPIX)

#: ``(stored hpx_inds, what the error must say after the file name)``.
INVALID_INDICES = {
    "full-duplicate": (
        _full_sky_with(5, 6),
        "Header/hpx_inds is full-length but not a permutation of the pixel grid: "
        "192 entries name 191 distinct pixels of 192 (repeated: 6).",
    ),
    "full-minus-one": (
        _full_sky_with(0, -1),
        "Header/hpx_inds must lie within [0, 192) for nside=4 ({order}); "
        "got range [-1, 191].",
    ),
    # -1 wraps onto the one pixel it replaces, so nothing is missing or doubled.
    "full-minus-one-for-last": (
        _full_sky_with(INDEX_NPIX - 1, -1),
        "Header/hpx_inds must lie within [0, 192) for nside=4 ({order}); "
        "got range [-1, 190].",
    ),
    "full-all-negative": (
        _ALL - INDEX_NPIX,
        "Header/hpx_inds must lie within [0, 192) for nside=4 ({order}); "
        "got range [-192, -1].",
    ),
    "full-npix": (
        _full_sky_with(INDEX_NPIX - 1, INDEX_NPIX),
        "Header/hpx_inds must lie within [0, 192) for nside=4 ({order}); "
        "got range [0, 192].",
    ),
    "full-huge-unsigned": (
        np.r_[_ALL[:-1].astype(np.uint64), np.uint64(2**64 - 1)],
        "Header/hpx_inds must lie within [0, 192) for nside=4 ({order}); "
        "got range [0, 18446744073709551615].",
    ),
    "longer-than-grid": (
        np.r_[_ALL, 0],
        "Header/hpx_inds is full-length but not a permutation of the pixel grid: "
        "193 entries name 192 distinct pixels of 192 (repeated: 0).",
    ),
    "full-float": (
        _ALL.astype(np.float64),
        "Header/hpx_inds has dtype float64; HEALPix pixel indices must be integers.",
    ),
    "full-fractional": (
        _ALL + 0.5,
        "Header/hpx_inds has dtype float64; HEALPix pixel indices must be integers.",
    ),
    "full-bool": (
        np.ones(INDEX_NPIX, dtype=bool),
        "Header/hpx_inds has dtype bool; HEALPix pixel indices must be integers.",
    ),
    "full-2d": (
        _ALL.reshape(16, 12),
        "Header/hpx_inds must be 1-D; got shape (16, 12).",
    ),
    "full-2d-one-row": (
        _ALL[np.newaxis, :],
        "Header/hpx_inds must be 1-D; got shape (1, 192).",
    ),
    "empty": (
        np.zeros(0, dtype=np.int64),
        "Header/hpx_inds is empty; the file stores no HEALPix pixels.",
    ),
    "sparse-duplicate": (
        np.array([3, 9, 9, 40]),
        "Header/hpx_inds has duplicate pixels: 4 entries name 3 distinct pixels "
        "of 192 (repeated: 9).",
    ),
    "sparse-minus-one": (
        np.array([-1, 9, 12, 40]),
        "Header/hpx_inds must lie within [0, 192) for nside=4 ({order}); "
        "got range [-1, 40].",
    ),
    "sparse-npix": (
        np.array([3, 9, INDEX_NPIX]),
        "Header/hpx_inds must lie within [0, 192) for nside=4 ({order}); "
        "got range [3, 192].",
    ),
    "sparse-float": (
        np.array([3.0, 9.0, 40.0]),
        "Header/hpx_inds has dtype float64; HEALPix pixel indices must be integers.",
    ),
    "sparse-2d": (
        np.arange(60).reshape(60, 1),
        "Header/hpx_inds must be 1-D; got shape (60, 1).",
    ),
    "scalar": (
        np.array(17),
        "Header/hpx_inds must be 1-D; got shape ().",
    ),
}

#: ``(entries of hpx_inds, rows of Data/stokes, Header/Ncomponents)``.
MISMATCHED_LENGTHS = {
    "short-sparse": (9, 10, 10),
    "short-sparse-own-count": (9, 10, 9),
    "long-sparse": (11, 10, 10),
    "long-sparse-own-count": (11, 10, 11),
    "one-short-of-full": (INDEX_NPIX - 1, INDEX_NPIX, INDEX_NPIX),
    "full-with-few-rows": (INDEX_NPIX, 10, INDEX_NPIX),
    "single-index-many-rows": (1, INDEX_NPIX, 1),
}


def _raised_value_error(path: Path, precision, region) -> str:
    """The message of the plain ``ValueError`` the loader must raise."""
    with pytest.raises(ValueError) as excinfo:
        load_pyradiosky_file(str(path), precision=precision, region=region)
    assert excinfo.type is ValueError
    return str(excinfo.value)


@pytest.mark.parametrize("hpx_order", ["ring", "nested"])
@pytest.mark.parametrize("use_region", [False, True], ids=["full-sky", "region"])
@pytest.mark.parametrize("case", list(INVALID_INDICES))
def test_invalid_pixel_indices_are_refused_by_name(
    precision, tmp_path, case, use_region, hpx_order
):
    stored_inds, reason = INVALID_INDICES[case]
    path = tmp_path / "bad.skyh5"
    _write_index_file(path, stored_inds, hpx_order=hpx_order)

    message = _raised_value_error(
        path, precision, _index_region() if use_region else None
    )

    assert message == (
        f"pyradiosky HEALPix file {str(path)!r} {reason.format(order=hpx_order)}"
    )


@pytest.mark.parametrize("hpx_order", ["ring", "nested"])
@pytest.mark.parametrize("use_region", [False, True], ids=["full-sky", "region"])
@pytest.mark.parametrize("case", list(MISMATCHED_LENGTHS))
def test_index_and_row_counts_must_match(
    precision, tmp_path, case, use_region, hpx_order
):
    n_inds, n_rows, n_components = MISMATCHED_LENGTHS[case]
    path = tmp_path / "bad.skyh5"
    _write_index_file(
        path,
        np.arange(n_inds),
        hpx_order=hpx_order,
        n_rows=n_rows,
        n_components=n_components,
    )

    message = _raised_value_error(
        path, precision, _index_region() if use_region else None
    )

    assert message == (
        f"pyradiosky HEALPix file {str(path)!r} Data/stokes holds {n_rows} components "
        f"but Header/hpx_inds has {n_inds} entries; they must match one to one."
    )


@pytest.mark.parametrize("case", list(INVALID_INDICES))
def test_both_skyh5_loaders_refuse_the_same_indices(precision, tmp_path, case):
    stored_inds, _ = INVALID_INDICES[case]
    path = tmp_path / "bad.skyh5"
    _write_index_file(path, stored_inds, hpx_order="ring")

    single = _raised_value_error(path, precision, None)
    with pytest.raises(ValueError) as excinfo:
        load_skyh5_multifile(filenames=[str(path)], precision=precision)

    def reason(message: str) -> str:
        _, name, rest = message.partition(repr(str(path)))
        assert name
        # ``skyh5_multifile`` reads indices as int64, so an unsigned value
        # above its range is reported there as the negative it wraps to.
        return re.sub(r"got range \[.*\]", "", rest)

    assert reason(single) == reason(str(excinfo.value))


def test_load_skyh5_refuses_invalid_indices_too(precision, tmp_path):
    path = tmp_path / "bad.skyh5"
    _write_index_file(path, _full_sky_with(5, 6), hpx_order="ring")
    with pytest.raises(ValueError, match=r"bad\.skyh5' Header/hpx_inds is full-length"):
        load_skyh5(str(path), precision=precision)


def _valid_indices(layout: str) -> np.ndarray:
    rng = np.random.default_rng(23)
    # Both ends of the grid are included, so a range check that is one pixel
    # too tight would refuse these.
    sparse = np.r_[0, INDEX_NPIX - 1, np.arange(20, 110, 3)]
    return {
        "natural": _ALL,
        "reversed": _ALL[::-1],
        "permuted": rng.permutation(INDEX_NPIX),
        "permuted-unsigned": rng.permutation(INDEX_NPIX).astype(np.uint16),
        "sparse-ascending": np.sort(sparse),
        "sparse-shuffled": rng.permutation(sparse),
        "one-short-of-full": np.delete(_ALL, 50),
        "single-pixel": np.array([17]),
    }[layout]


@pytest.mark.parametrize("hpx_order", ["ring", "nested"])
@pytest.mark.parametrize("use_region", [False, True], ids=["full-sky", "region"])
@pytest.mark.parametrize(
    "layout",
    [
        "natural",
        "reversed",
        "permuted",
        "permuted-unsigned",
        "sparse-ascending",
        "sparse-shuffled",
        "one-short-of-full",
        "single-pixel",
    ],
)
def test_valid_indices_place_every_row(
    precision, tmp_path, layout, use_region, hpx_order
):
    stored_inds = _valid_indices(layout)
    path = tmp_path / "good.skyh5"
    stokes = _write_index_file(path, stored_inds, hpx_order=hpx_order)

    healpix = load_pyradiosky_file(
        str(path),
        precision=precision,
        region=_index_region() if use_region else None,
    ).healpix

    # Expected pixels from the pixel centres' own angles, in the file's order.
    stored = stored_inds.astype(np.int64)
    kept = np.ones(stored.size, dtype=bool)
    if use_region:
        centres = np.array(
            hp.pix2vec(INDEX_NSIDE, stored, nest=hpx_order == "nested")
        ).T
        axis = hp.ang2vec(CONE_RA_DEG, CONE_DEC_DEG, lonlat=True)
        separation = np.degrees(np.arccos(np.clip(centres @ axis, -1.0, 1.0)))
        assert np.min(np.abs(separation - CONE_RADIUS_DEG)) > 1e-6
        kept = separation < CONE_RADIUS_DEG
        assert kept.any() != (layout == "single-pixel")
    expected = np.full((4, INDEX_NPIX), np.nan)
    expected[:, stored[kept]] = stokes[:, 0, kept]

    assert healpix.ordering == {"ring": "ring", "nested": "nest"}[hpx_order]
    loaded = np.full((4, INDEX_NPIX), np.nan)
    pixels = _ALL if healpix.hpx_inds is None else np.asarray(healpix.hpx_inds)
    for row, cube in zip(
        loaded,
        (healpix.maps, healpix.q_maps, healpix.u_maps, healpix.v_maps),
        strict=True,
    ):
        row[pixels] = np.asarray(cube)[0]
    np.testing.assert_array_equal(loaded, expected)


@pytest.mark.parametrize("hpx_order", ["ring", "nested"])
def test_single_pixel_stored_without_a_pixel_axis_still_loads(
    precision, tmp_path, hpx_order
):
    # pyradiosky reads a one-pixel sky whose stokes dataset is (4, Nfreqs).
    path = tmp_path / "one.skyh5"
    freqs = np.array([100e6, 150e6, 200e6])
    stokes = 10.0 * np.arange(1, 5)[:, None] + np.arange(3)
    pyradiosky.SkyModel(
        component_type="healpix",
        nside=INDEX_NSIDE,
        hpx_order=hpx_order,
        hpx_inds=np.array([17]),
        stokes=stokes[:, :, None] * u.K,
        spectral_type="full",
        freq_array=freqs * u.Hz,
        frame="icrs",
    ).write_skyh5(str(path))
    with h5py.File(path, "r+") as handle:
        del handle["Data/stokes"]
        handle["Data/stokes"] = stokes
        handle["Data/stokes"].attrs["unit"] = "K"

    healpix = load_pyradiosky_file(str(path), precision=precision).healpix

    np.testing.assert_array_equal(healpix.hpx_inds, [17])
    np.testing.assert_array_equal(np.asarray(healpix.maps)[:, 0], stokes[0])
    np.testing.assert_array_equal(np.asarray(healpix.v_maps)[:, 0], stokes[3])


def test_missing_indices_are_refused_by_name(precision, tmp_path):
    path = tmp_path / "missing.skyh5"
    _write_index_file(path, np.arange(10), hpx_order="ring")
    with h5py.File(path, "r+") as handle:
        del handle["Header/hpx_inds"]
    with pytest.raises(ValueError, match=r"missing\.skyh5' has no Header/hpx_inds"):
        load_pyradiosky_file(str(path), precision=precision)


def test_point_file_is_not_checked_for_pixel_indices(precision, tmp_path):
    # pyradiosky ignores HEALPix entries in a point-source file.
    path = tmp_path / "point.skyh5"
    flux = np.array([3.0, 5.0])
    stokes = np.zeros((4, 1, 2))
    stokes[0, 0] = flux
    pyradiosky.SkyModel(
        name=["a", "b"],
        ra=Longitude([10.0, 20.0] * u.deg),
        dec=Latitude([-30.0, -31.0] * u.deg),
        stokes=stokes * u.Jy,
        spectral_type="full",
        freq_array=np.array([INDEX_FREQ_HZ]) * u.Hz,
        frame="icrs",
    ).write_skyh5(str(path))
    with h5py.File(path, "r+") as handle:
        handle["Header/nside"] = INDEX_NSIDE
        handle["Header/hpx_inds"] = np.array([-1, -1])

    sky = load_pyradiosky_file(str(path), precision=precision)

    np.testing.assert_array_equal(sky.point.flux, flux)
