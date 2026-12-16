"""Channel order of multi-channel skyh5 files in the ``pyradiosky_file`` loader.

pyradiosky's ``at_frequencies`` selects ``full``-spectrum channels in the
file's stored order but labels them with the requested order, so a file whose
channels are not stored in ascending frequency used to come back with its maps
attached to the wrong frequencies. Every map written here encodes its own
Stokes parameter, frequency and pixel, so any mislabelling is visible, and the
expected values come from numpy indexing of the arrays written to disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import Latitude, Longitude

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.pyradiosky import load_pyradiosky_file

pyradiosky = pytest.importorskip("pyradiosky")

NSIDE = 2
NPIX = 12 * NSIDE**2
FREQS_HZ = np.array([100e6, 150e6, 200e6, 250e6])
FILE_ORDERS = {
    "ascending": [0, 1, 2, 3],
    "descending": [3, 2, 1, 0],
    "shuffled": [2, 0, 3, 1],
}
SPARSE_PIXELS = np.array([40, 3, 17, 29, 8, 44, 21])
STOKES_NAMES = ("I", "Q", "U", "V")


def _value(stokes_index: int, freq_hz: np.ndarray | float, pixel: np.ndarray):
    """A positive value that identifies its Stokes parameter, frequency, pixel."""
    return np.asarray(freq_hz) / 1e6 * 1e4 + stokes_index * 1e3 + pixel + 1.0


def _write_healpix_file(
    path: Path,
    *,
    order: list[int],
    polarized: bool,
    hpx_order: str,
    sparse: bool,
    spectral_type: str = "full",
    freqs_hz: np.ndarray = FREQS_HZ,
    freq_unit: str = "Hz",
    stokes_unit: str = "K",
) -> dict[str, Any]:
    """Write a HEALPix skyh5 storing ``freqs_hz[order]`` in that order.

    ``freq_unit`` is the unit the frequency axis is stored in; the stored
    numbers are ``freqs_hz[order]`` expressed in it. The Stokes numbers are the
    same in every ``stokes_unit``.
    """
    file_freqs = freqs_hz[order]
    stored_freqs = file_freqs / {"Hz": 1.0, "MHz": 1e6}[freq_unit]
    stored_half_width = 25e6 / {"Hz": 1.0, "MHz": 1e6}[freq_unit]
    pixels = SPARSE_PIXELS if sparse else np.arange(NPIX)
    stokes = np.zeros((4, file_freqs.size, pixels.size))
    for s in range(4 if polarized else 1):
        for k, freq in enumerate(file_freqs):
            stokes[s, k] = _value(s, freq, pixels)
    pyradiosky.SkyModel(
        component_type="healpix",
        nside=NSIDE,
        hpx_inds=pixels,
        hpx_order=hpx_order,
        stokes=stokes * u.Unit(stokes_unit),
        spectral_type=spectral_type,
        freq_array=stored_freqs * u.Unit(freq_unit),
        freq_edge_array=np.stack(
            [stored_freqs - stored_half_width, stored_freqs + stored_half_width]
        )
        * u.Unit(freq_unit),
        frame="icrs",
    ).write_skyh5(str(path), clobber=True)
    return {"freqs": file_freqs, "pixels": pixels, "stokes": stokes}


def _expected_maps(written: dict[str, Any], requested: np.ndarray, s: int):
    """The file's stored rows for ``requested``, found by matching frequency."""
    rows = [int(np.flatnonzero(written["freqs"] == f)[0]) for f in requested]
    return written["stokes"][s][rows]


def _loaded_on_written_pixels(sky: Any, written: dict[str, Any]) -> list[np.ndarray]:
    """Loaded I, Q, U, V cubes, columns in the written pixel order."""
    healpix = sky.healpix
    stored = (
        np.arange(NPIX) if healpix.hpx_inds is None else np.asarray(healpix.hpx_inds)
    )
    column = {int(p): i for i, p in enumerate(stored)}
    cols = [column[int(p)] for p in written["pixels"]]
    cubes = (healpix.maps, healpix.q_maps, healpix.u_maps, healpix.v_maps)
    return [None if c is None else np.asarray(c)[:, cols] for c in cubes]


REQUESTS = {
    "all": FREQS_HZ,
    "subset": FREQS_HZ[[0, 2]],
    "file_axis": None,
}


@pytest.mark.parametrize("order_name", list(FILE_ORDERS))
@pytest.mark.parametrize("polarized", [False, True], ids=["I", "IQUV"])
@pytest.mark.parametrize("hpx_order", ["ring", "nested"])
@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("request_name", list(REQUESTS))
def test_full_channels_carry_their_own_frequency(
    tmp_path, order_name, polarized, hpx_order, sparse, request_name
):
    path = tmp_path / "full.skyh5"
    written = _write_healpix_file(
        path,
        order=FILE_ORDERS[order_name],
        polarized=polarized,
        hpx_order=hpx_order,
        sparse=sparse,
    )
    requested = REQUESTS[request_name]

    sky = load_pyradiosky_file(
        str(path), precision=PrecisionConfig.extended(), frequencies=requested
    )

    expected_freqs = FREQS_HZ if requested is None else requested
    np.testing.assert_array_equal(sky.healpix.frequencies, expected_freqs)
    assert sky.healpix.ordering == {"ring": "ring", "nested": "nest"}[hpx_order]
    loaded = _loaded_on_written_pixels(sky, written)
    for s, name in enumerate(STOKES_NAMES):
        expected = _expected_maps(written, expected_freqs, s)
        if loaded[s] is None:
            # A component may be omitted only where the file stores zeros
            # (whether zero rows are attached is not what this test pins).
            assert not polarized and name != "I"
            np.testing.assert_array_equal(expected, 0.0)
            continue
        np.testing.assert_array_equal(loaded[s], expected, err_msg=name)


@pytest.mark.parametrize("order_name", ["descending", "shuffled"])
@pytest.mark.parametrize("request_name", ["all", "subset", "file_axis"])
def test_unsorted_file_loads_bit_identically_to_its_ascending_twin(
    tmp_path, order_name, request_name
):
    precision = PrecisionConfig.extended()
    requested = REQUESTS[request_name]
    loaded = {}
    for name in ("ascending", order_name):
        path = tmp_path / f"{name}.skyh5"
        _write_healpix_file(
            path,
            order=FILE_ORDERS[name],
            polarized=True,
            hpx_order="ring",
            sparse=False,
        )
        loaded[name] = load_pyradiosky_file(
            str(path), precision=precision, frequencies=requested
        ).healpix
    for attr in ("maps", "q_maps", "u_maps", "v_maps", "frequencies"):
        reference = np.asarray(getattr(loaded["ascending"], attr))
        candidate = np.asarray(getattr(loaded[order_name], attr))
        assert candidate.dtype == reference.dtype
        assert candidate.tobytes() == reference.tobytes(), attr


def _rayleigh_jeans_kelvin_per_jy_sr(freq_hz: np.ndarray) -> np.ndarray:
    """``c^2 / (2 k nu^2)`` per Jy/sr from the exact SI values of c and k."""
    return 1e-26 * 299792458.0**2 / (2.0 * 1.380649e-23 * np.asarray(freq_hz) ** 2)


@pytest.mark.parametrize("order_name", ["descending", "shuffled"])
@pytest.mark.parametrize("request_name", list(REQUESTS))
@pytest.mark.parametrize(
    ("freq_unit", "stokes_unit"),
    [("MHz", "K"), ("Hz", "Jy/sr"), ("MHz", "Jy/sr")],
)
def test_unsorted_channels_in_other_units(
    tmp_path, order_name, request_name, freq_unit, stokes_unit
):
    # Each channel's map must keep both its own label in Hz and, for Jy/sr, the
    # conversion factor of its own frequency.
    path = tmp_path / "units.skyh5"
    written = _write_healpix_file(
        path,
        order=FILE_ORDERS[order_name],
        polarized=True,
        hpx_order="ring",
        sparse=False,
        freq_unit=freq_unit,
        stokes_unit=stokes_unit,
    )
    stored_unit = pyradiosky.SkyModel.from_file(str(path)).freq_array.unit
    assert stored_unit == u.Unit(freq_unit)
    requested = REQUESTS[request_name]

    sky = load_pyradiosky_file(
        str(path), precision=PrecisionConfig.extended(), frequencies=requested
    )

    expected_freqs = FREQS_HZ if requested is None else requested
    np.testing.assert_array_equal(sky.healpix.frequencies, expected_freqs)
    loaded = _loaded_on_written_pixels(sky, written)
    for s in range(4):
        expected = _expected_maps(written, expected_freqs, s)
        if stokes_unit == "K":
            np.testing.assert_array_equal(loaded[s], expected)
            continue
        factor = _rayleigh_jeans_kelvin_per_jy_sr(expected_freqs)[:, None]
        np.testing.assert_allclose(loaded[s], expected * factor, rtol=1e-15, atol=0.0)


@pytest.mark.parametrize("order_name", list(FILE_ORDERS))
@pytest.mark.parametrize("request_name", list(REQUESTS))
def test_subband_channels_match_the_ascending_file(tmp_path, order_name, request_name):
    # subband files are interpolated, and scipy sorts the abscissa itself, so
    # they were already correct with explicit frequencies; the file-axis path
    # used to reject non-ascending files and now sorts them. Values are linear
    # in frequency, so cubic interpolation at the grid points is exact to
    # rounding.
    path = tmp_path / "subband.skyh5"
    written = _write_healpix_file(
        path,
        order=FILE_ORDERS[order_name],
        polarized=True,
        hpx_order="ring",
        sparse=False,
        spectral_type="subband",
    )
    requested = REQUESTS[request_name]
    sky = load_pyradiosky_file(
        str(path), precision=PrecisionConfig.extended(), frequencies=requested
    )
    expected_freqs = FREQS_HZ if requested is None else requested
    np.testing.assert_array_equal(sky.healpix.frequencies, expected_freqs)
    loaded = _loaded_on_written_pixels(sky, written)
    for s in range(4):
        np.testing.assert_allclose(
            loaded[s],
            _expected_maps(written, expected_freqs, s),
            rtol=1e-12,
            atol=0.0,
        )


@pytest.mark.parametrize("request_name", ["all", "file_axis"])
def test_file_with_duplicate_frequencies_is_rejected(tmp_path, request_name):
    path = tmp_path / "duplicate.skyh5"
    file_freqs = np.array([150e6, 100e6, 150e6])
    stokes = np.zeros((4, 3, NPIX))
    stokes[0] = _value(0, file_freqs[:, None], np.arange(NPIX)[None, :])
    stokes[0, 2] += 0.5  # the two 150 MHz channels differ
    pyradiosky.SkyModel(
        component_type="healpix",
        nside=NSIDE,
        hpx_inds=np.arange(NPIX),
        stokes=stokes * u.K,
        spectral_type="full",
        freq_array=file_freqs * u.Hz,
        freq_edge_array=np.stack([file_freqs - 1e6, file_freqs + 1e6]) * u.Hz,
        frame="icrs",
    ).write_skyh5(str(path))
    requested = {"all": [100e6, 150e6], "file_axis": None}[request_name]

    with pytest.raises(
        ValueError,
        match=r"duplicate\.skyh5' stores duplicate channels, at most 1 Hz apart",
    ):
        load_pyradiosky_file(
            str(path), precision=PrecisionConfig.extended(), frequencies=requested
        )


# Channels at most 1 Hz apart are duplicates, as in ``skyh5_multifile`` (the
# rule itself is tested for both loaders in ``test_sky_skyh5_shared_rules``).
# Channels further apart are distinct; the next groups pin what
# ``pyradiosky_file`` does with them.


@pytest.mark.parametrize("request_name", ["all", "file_axis"])
@pytest.mark.parametrize(
    "file_freqs_hz",
    [(150e6, 100e6, 150e6, 200e6), (100e6, 150e6, 150e6, 200e6)],
    ids=["unsorted", "ascending"],
)
def test_subband_file_with_duplicate_frequencies_is_rejected(
    tmp_path, file_freqs_hz, request_name
):
    path = tmp_path / "duplicate_subband.skyh5"
    _write_healpix_file(
        path,
        order=[0, 1, 2, 3],
        polarized=False,
        hpx_order="ring",
        sparse=False,
        spectral_type="subband",
        freqs_hz=np.array(file_freqs_hz),
    )
    requested = {"all": [100e6, 150e6], "file_axis": None}[request_name]

    with pytest.raises(
        ValueError,
        match=r"duplicate_subband\.skyh5' stores duplicate channels, at most 1 Hz "
        r"apart \(150000000\.0 and 150000000\.0 Hz\)",
    ):
        load_pyradiosky_file(
            str(path), precision=PrecisionConfig.extended(), frequencies=requested
        )


def _write_near_duplicate_file(
    path: Path, spectral_type: str, gap_hz: float
) -> tuple[dict[str, Any], np.ndarray]:
    """An unsorted file with channels at 100 MHz and 100 MHz + ``gap_hz``."""
    ascending = np.array([100e6, 100e6 + gap_hz, 150e6, 200e6])
    written = _write_healpix_file(
        path,
        order=[2, 1, 0, 3],
        polarized=True,
        hpx_order="ring",
        sparse=False,
        spectral_type=spectral_type,
        freqs_hz=ascending,
    )
    return written, ascending


@pytest.mark.parametrize("gap_hz", [1.5, 500.0, 1500.0])
@pytest.mark.parametrize("request_name", ["file_axis", "near_pair"])
def test_near_duplicate_full_channels_are_kept_apart(tmp_path, gap_hz, request_name):
    # Channels more than 1 Hz apart are distinct, and each keeps its own map
    # and label.
    path = tmp_path / "near.skyh5"
    written, ascending = _write_near_duplicate_file(path, "full", gap_hz)
    requested = {"file_axis": None, "near_pair": ascending[:2]}[request_name]

    sky = load_pyradiosky_file(
        str(path), precision=PrecisionConfig.extended(), frequencies=requested
    )

    expected_freqs = ascending if requested is None else requested
    np.testing.assert_array_equal(sky.healpix.frequencies, expected_freqs)
    loaded = _loaded_on_written_pixels(sky, written)
    for s in range(4):
        np.testing.assert_array_equal(
            loaded[s], _expected_maps(written, expected_freqs, s)
        )


@pytest.mark.parametrize("gap_hz", [1.5, 500.0])
@pytest.mark.parametrize("channel", [0, 1], ids=["lower", "upper"])
def test_one_of_two_near_duplicate_full_channels_can_be_requested(
    tmp_path, gap_hz, channel
):
    # pyradiosky's own match (about 1 kHz at 100 MHz) found both channels for
    # the one requested and refused it. RadioSim's rule is absolute (1 Hz), so
    # each channel more than 1 Hz from its neighbour is requested on its own
    # and keeps its own map (owner decision D10).
    path = tmp_path / "near.skyh5"
    written, ascending = _write_near_duplicate_file(path, "full", gap_hz)
    requested = ascending[[channel, 2]]
    sky = load_pyradiosky_file(
        str(path), precision=PrecisionConfig.extended(), frequencies=requested
    )
    np.testing.assert_array_equal(sky.healpix.frequencies, requested)
    loaded = _loaded_on_written_pixels(sky, written)
    for s in range(4):
        np.testing.assert_array_equal(loaded[s], _expected_maps(written, requested, s))


@pytest.mark.parametrize("channel", [0, 1], ids=["lower", "upper"])
def test_channels_beyond_the_match_tolerance_are_requested_one_at_a_time(
    tmp_path, channel
):
    path = tmp_path / "near.skyh5"
    written, ascending = _write_near_duplicate_file(path, "full", 1500.0)
    requested = ascending[[channel, 2]]
    sky = load_pyradiosky_file(
        str(path), precision=PrecisionConfig.extended(), frequencies=requested
    )
    np.testing.assert_array_equal(sky.healpix.frequencies, requested)
    loaded = _loaded_on_written_pixels(sky, written)
    for s in range(4):
        np.testing.assert_array_equal(loaded[s], _expected_maps(written, requested, s))


@pytest.mark.parametrize("gap_hz", [1.5, 500.0, 1500.0])
@pytest.mark.parametrize(
    "request_name", ["file_axis", "near_pair", "lower_only", "upper_only"]
)
def test_near_duplicate_subband_channels_load(tmp_path, gap_hz, request_name):
    # subband files are interpolated, so any subset of the nodes can be
    # requested. Values are linear in frequency (see above), so the
    # interpolant is exact to rounding.
    path = tmp_path / "near_subband.skyh5"
    written, ascending = _write_near_duplicate_file(path, "subband", gap_hz)
    requested = {
        "file_axis": None,
        "near_pair": ascending[:2],
        "lower_only": ascending[[0, 2]],
        "upper_only": ascending[[1, 2]],
    }[request_name]

    sky = load_pyradiosky_file(
        str(path), precision=PrecisionConfig.extended(), frequencies=requested
    )

    expected_freqs = ascending if requested is None else requested
    np.testing.assert_array_equal(sky.healpix.frequencies, expected_freqs)
    loaded = _loaded_on_written_pixels(sky, written)
    for s in range(4):
        np.testing.assert_allclose(
            loaded[s], _expected_maps(written, expected_freqs, s), rtol=1e-12, atol=0.0
        )


@pytest.mark.parametrize("order_name", ["descending", "shuffled"])
def test_frame_coherency_is_reordered_with_the_channels(order_name):
    from radiosim.core.sky.loaders.pyradiosky import _frequency_sorted_healpix

    file_freqs = FREQS_HZ[FILE_ORDERS[order_name]]
    stokes = np.zeros((4, file_freqs.size, NPIX))
    stokes[0] = _value(0, file_freqs[:, None], np.arange(NPIX)[None, :])
    psky = pyradiosky.SkyModel(
        component_type="healpix",
        nside=NSIDE,
        hpx_inds=np.arange(NPIX),
        stokes=stokes * u.K,
        spectral_type="full",
        freq_array=file_freqs * u.Hz,
        frame="icrs",
    )
    # Every element identifies its feed pair, frequency and pixel.
    feed_pair = np.array([[1.0, 2.0j], [-3.0j, 4.0]])[:, :, None, None]
    coherency = feed_pair * (stokes[0] / 7.0)[None, None, :, :]
    psky.frame_coherency = coherency.copy() * u.K

    sorted_psky = _frequency_sorted_healpix(psky, "in-memory")

    order = np.argsort(file_freqs)
    np.testing.assert_array_equal(
        sorted_psky.frame_coherency.to_value(u.K), coherency[:, :, order]
    )
    np.testing.assert_array_equal(sorted_psky.stokes.to_value(u.K), stokes[:, order])
    np.testing.assert_array_equal(sorted_psky.freq_array.to_value(u.Hz), FREQS_HZ)
    # The caller's object is not modified.
    np.testing.assert_array_equal(psky.frame_coherency.to_value(u.K), coherency)


def test_every_per_channel_parameter_is_reordered_together():
    from radiosim.core.sky.loaders.pyradiosky import _frequency_sorted_healpix

    file_freqs = FREQS_HZ[FILE_ORDERS["shuffled"]]
    shape = (4, file_freqs.size, NPIX)
    stokes = np.broadcast_to(_value(0, file_freqs[:, None], np.arange(NPIX)), shape)
    stokes_error = np.broadcast_to(file_freqs[None, :, None] / 1e9, shape)
    beam_amp = np.broadcast_to(file_freqs[None, :, None] / 1e10, shape)
    edges = np.stack([file_freqs - 25e6, file_freqs + 25e6])
    psky = pyradiosky.SkyModel(
        component_type="healpix",
        nside=NSIDE,
        hpx_inds=np.arange(NPIX),
        stokes=np.array(stokes) * u.K,
        stokes_error=np.array(stokes_error) * u.K,
        beam_amp=np.array(beam_amp),
        spectral_type="full",
        freq_array=file_freqs * u.Hz,
        freq_edge_array=edges * u.Hz,
        frame="icrs",
    )

    sorted_psky = _frequency_sorted_healpix(psky, "in-memory")

    order = np.argsort(file_freqs)
    np.testing.assert_array_equal(sorted_psky.freq_array.to_value(u.Hz), FREQS_HZ)
    np.testing.assert_array_equal(
        sorted_psky.freq_edge_array.to_value(u.Hz), edges[:, order]
    )
    np.testing.assert_array_equal(
        sorted_psky.stokes.to_value(u.K), np.array(stokes)[:, order]
    )
    np.testing.assert_array_equal(
        sorted_psky.stokes_error.to_value(u.K), np.array(stokes_error)[:, order]
    )
    np.testing.assert_array_equal(sorted_psky.beam_amp, np.array(beam_amp)[:, order])
    # The caller's object is not modified.
    np.testing.assert_array_equal(psky.freq_array.to_value(u.Hz), file_freqs)
    np.testing.assert_array_equal(psky.stokes.to_value(u.K), stokes)


def test_ascending_file_is_returned_unchanged():
    from radiosim.core.sky.loaders.pyradiosky import _frequency_sorted_healpix

    psky = pyradiosky.SkyModel(
        component_type="healpix",
        nside=NSIDE,
        hpx_inds=np.arange(NPIX),
        stokes=np.ones((4, FREQS_HZ.size, NPIX)) * u.K,
        spectral_type="full",
        freq_array=FREQS_HZ * u.Hz,
        frame="icrs",
    )
    assert _frequency_sorted_healpix(psky, "in-memory") is psky


@pytest.mark.parametrize("order_name", list(FILE_ORDERS))
def test_point_branch_spectrum_control(tmp_path, order_name):
    # The point branch already sorted its spectrum; this pins that the
    # HEALPix fix and the point branch agree on what a channel means.
    file_freqs = FREQS_HZ[FILE_ORDERS[order_name]]
    n_src = 3
    stokes = np.zeros((4, file_freqs.size, n_src))
    for s in range(4):
        stokes[s] = _value(s, file_freqs[:, None], np.arange(n_src)[None, :]) / 1e3
    path = tmp_path / "point.skyh5"
    pyradiosky.SkyModel(
        name=[f"src{i}" for i in range(n_src)],
        ra=Longitude([10.0, 20.0, 30.0] * u.deg),
        dec=Latitude([-30.0, -31.0, -32.0] * u.deg),
        stokes=stokes * u.Jy,
        spectral_type="full",
        freq_array=file_freqs * u.Hz,
        frame="icrs",
    ).write_skyh5(str(path))

    sky = load_pyradiosky_file(str(path), precision=PrecisionConfig.extended())

    spectrum = sky.point.spectrum
    order = np.argsort(file_freqs)
    np.testing.assert_array_equal(spectrum.frequencies, FREQS_HZ)
    np.testing.assert_array_equal(spectrum.flux, stokes[0][order])
    np.testing.assert_array_equal(spectrum.stokes_q, stokes[1][order])
    np.testing.assert_array_equal(spectrum.stokes_u, stokes[2][order])
    np.testing.assert_array_equal(spectrum.stokes_v, stokes[3][order])


# --------------------------------------------------------------------------- #
# End to end: the public config path through Simulator
# --------------------------------------------------------------------------- #


def _write_end_to_end_file(path: Path, order: list[int], freqs: np.ndarray) -> None:
    nside = 4
    npix = hp.nside2npix(nside)
    file_freqs = freqs[order]
    pixels = np.arange(npix)
    stokes = np.zeros((4, file_freqs.size, npix))
    # A smooth positive I sky with a spectral slope plus polarized structure,
    # every value distinct per channel.
    for k, freq in enumerate(file_freqs):
        scale = (freq / 1e8) ** -2.5
        stokes[0, k] = (50.0 + pixels % 7 + pixels / npix) * scale
        stokes[1, k] = 0.1 * stokes[0, k] * np.cos(pixels / 3.0)
        stokes[2, k] = 0.1 * stokes[0, k] * np.sin(pixels / 5.0)
        stokes[3, k] = 0.01 * stokes[0, k]
    pyradiosky.SkyModel(
        component_type="healpix",
        nside=nside,
        hpx_order="ring",
        hpx_inds=pixels,
        spectral_type="full",
        freq_array=file_freqs * u.Hz,
        stokes=stokes * u.K,
        frame="icrs",
    ).write_skyh5(str(path), clobber=True)


def test_unsorted_file_gives_bit_identical_visibilities_end_to_end(tmp_path):
    from radiosim.api import Simulator
    from tests.fixtures.configs import valid_config_mapping, with_receptor_frame

    freqs = np.array([100e6, 120e6, 140e6])
    results = {}
    for name, order in (("ascending", [0, 1, 2]), ("shuffled", [1, 2, 0])):
        # Same basename and same config directory, so only the stored channel
        # order differs between the two runs.
        sky_dir = tmp_path / name
        sky_dir.mkdir()
        path = sky_dir / "sky.skyh5"
        _write_end_to_end_file(path, order, freqs)
        mapping = valid_config_mapping(
            tmp_path,
            frequency={
                "mode": "explicit",
                "channel_frequencies_hz": freqs.tolist(),
                "channel_widths_hz": [1e6, 1e6, 1e6],
            },
            obs_time={
                "start_time": "2025-01-01T00:00:00",
                "duration_seconds": 1.0,
                "time_step_seconds": 1.0,
                "exposure_rule": "full_cadence",
            },
            sky_model={"sources": [{"kind": "pyradiosky_file", "filename": str(path)}]},
            visibility={
                "sky_representation": "healpix_map",
                "pixel_sum_accuracy": 0.01,
            },
        )
        simulator = Simulator.from_mapping(
            with_receptor_frame(mapping), base_dir=tmp_path
        )
        results[name] = simulator.run(progress=False)

    reference = np.asarray(results["ascending"].visibilities)
    candidate = np.asarray(results["shuffled"].visibilities)
    assert np.any(reference != 0.0)
    assert candidate.dtype == reference.dtype
    assert candidate.tobytes() == reference.tobytes()
    assert (
        results["shuffled"].scientific_sha256 == results["ascending"].scientific_sha256
    )
