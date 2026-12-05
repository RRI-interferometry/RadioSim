"""Rules both skyh5 loaders apply to the contents of a file.

``pyradiosky_file`` and ``skyh5_multifile`` read the same files, so each test
here runs both where the rule concerns both. Files are written by pyradiosky
and then edited with h5py where a third-party or an older writer would differ.
Expected values come from the arrays the test wrote, from exact SI constants or
from healpy, never from the other loader.
"""

from __future__ import annotations

import errno
import hashlib
import shutil
import tempfile
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import FK5, Galactic, SkyCoord, Supergalactic

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders._skyh5 import TemporaryCopyError, read_integer
from radiosim.core.sky.loaders.pyradiosky import load_pyradiosky_file
from radiosim.core.sky.loaders.skyh5_multifile import load_skyh5_multifile
from radiosim.core.sky.operations.region import SkyRegion
from radiosim.core.sky.support.frequencies import OffGridFrequencyError

pyradiosky = pytest.importorskip("pyradiosky")
h5py = pytest.importorskip("h5py")

PRECISE = PrecisionConfig.extended()
NSIDE = 4
NPIX = hp.nside2npix(NSIDE)
FREQ_HZ = 100e6
N_SRC = 4
FLUX_JY = np.array([1.5, 2.5, 3.5, 4.5])
LOADERS = ("pyradiosky_file", "skyh5_multifile")
KINDS = ("healpix", "point")
# The loads that read a file through pyradiosky (skyh5_multifile reads a
# HEALPix payload with h5py and needs no temporary copy).
_COPY_READS = [
    ("pyradiosky_file", "healpix"),
    ("pyradiosky_file", "point"),
    ("skyh5_multifile", "point"),
]


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #


def _healpix_stokes(n_freq: int = 1) -> np.ndarray:
    """I = 100 + pixel (+ 1000 per channel), Q/U/V small and distinct."""
    pixel = np.arange(NPIX, dtype=np.float64)
    stokes = np.empty((4, n_freq, NPIX))
    for channel in range(n_freq):
        stokes[:, channel] = np.stack(
            [100 + pixel, 1 + pixel / 7, -2 - pixel / 11, pixel / 13 - 5]
        )
        stokes[0, channel] += 1000 * channel
    return stokes


def _write_healpix(
    path: Path,
    *,
    freqs_hz: Any = (FREQ_HZ,),
    stokes: np.ndarray | None = None,
    unit: Any = u.K,
    spectral_type: str = "full",
    hpx_order: str = "ring",
    frame: Any = "icrs",
) -> str:
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    n_freq = freqs.size if spectral_type in ("full", "subband") else 1
    kwargs: dict[str, Any] = {}
    if spectral_type in ("full", "subband"):
        kwargs["freq_array"] = freqs * u.Hz
        kwargs["freq_edge_array"] = np.stack([freqs - 5e5, freqs + 5e5]) * u.Hz
    elif spectral_type == "spectral_index":
        kwargs["spectral_index"] = np.full(NPIX, -2.5)
        kwargs["reference_frequency"] = np.full(NPIX, FREQ_HZ) * u.Hz
    pyradiosky.SkyModel(
        component_type="healpix",
        nside=NSIDE,
        hpx_order=hpx_order,
        hpx_inds=np.arange(NPIX),
        stokes=(_healpix_stokes(n_freq) if stokes is None else stokes) * unit,
        spectral_type=spectral_type,
        frame=frame,
        run_check=False,
        **kwargs,
    ).write_skyh5(str(path), run_check=False)
    return str(path)


def _write_point(
    path: Path,
    *,
    freqs_hz: Any = (FREQ_HZ,),
    unit: Any = u.Jy,
    spectral_type: str = "full",
    frame: Any = None,
) -> str:
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    n_freq = freqs.size if spectral_type in ("full", "subband") else 1
    kwargs: dict[str, Any] = {}
    if spectral_type in ("full", "subband"):
        kwargs["freq_array"] = freqs * u.Hz
        kwargs["freq_edge_array"] = np.stack([freqs - 5e5, freqs + 5e5]) * u.Hz
    elif spectral_type == "spectral_index":
        kwargs["spectral_index"] = np.full(N_SRC, -0.7)
        kwargs["reference_frequency"] = np.full(N_SRC, FREQ_HZ) * u.Hz
    stokes = np.zeros((4, n_freq, N_SRC))
    # Channel k holds (k + 1) times the fluxes.
    stokes[0] = FLUX_JY * (np.arange(n_freq) + 1)[:, None]
    coords = SkyCoord([10.0, 80.0, 200.0, 310.0], [-30.0, 5.0, 45.0, 70.0], unit="deg")
    pyradiosky.SkyModel(
        component_type="point",
        name=np.array([f"src{i}" for i in range(N_SRC)]),
        skycoord=coords if frame is None else coords.transform_to(frame),
        stokes=stokes * unit,
        spectral_type=spectral_type,
        run_check=False,
        **kwargs,
    ).write_skyh5(str(path), run_check=False)
    return str(path)


def _write(kind: str, path: Path, **kwargs: Any) -> str:
    return (_write_healpix if kind == "healpix" else _write_point)(path, **kwargs)


def _load(loader: str, path: str, **kwargs: Any) -> Any:
    kwargs.setdefault("precision", PRECISE)
    if loader == "pyradiosky_file":
        with warnings.catch_warnings():
            # A single-channel 'full' point file has no spectrum to preserve.
            warnings.simplefilter("ignore")
            return load_pyradiosky_file(path, **kwargs)
    return load_skyh5_multifile(filenames=[path], **kwargs)


def _refusal(loader: str, path: str, **kwargs: Any) -> str:
    """The message of the plain ``ValueError`` the loader must raise."""
    with pytest.raises(ValueError) as excinfo:
        _load(loader, path, **kwargs)
    assert excinfo.type is ValueError
    message = str(excinfo.value)
    assert repr(path) in message
    return message


def _assert_written_sky(kind: str, sky: Any) -> None:
    """The loaded sky holds the values ``_write`` wrote, in place."""
    if kind == "healpix":
        healpix = sky.healpix
        np.testing.assert_array_equal(healpix.frequencies, [FREQ_HZ])
        assert healpix.hpx_inds is None
        stokes = _healpix_stokes()
        cubes = (healpix.maps, healpix.q_maps, healpix.u_maps, healpix.v_maps)
        for component, cube in enumerate(cubes):
            np.testing.assert_array_equal(cube, stokes[component])
    else:
        np.testing.assert_array_equal(sky.point.flux, FLUX_JY)
        np.testing.assert_allclose(
            np.rad2deg(sky.point.ra_rad), [10.0, 80.0, 200.0, 310.0], rtol=1e-14
        )
        assert sky.point.metadata is not None
        np.testing.assert_array_equal(
            sky.point.metadata.source_name, [f"src{i}" for i in range(N_SRC)]
        )


# --------------------------------------------------------------------------- #
# Missing entries and entries of the wrong kind
# --------------------------------------------------------------------------- #

_COMMON_ENTRIES = (
    "Header",
    "Header/component_type",
    "Header/spectral_type",
    "Header/Nfreqs",
    "Header/Ncomponents",
    "Header/freq_array",
    "Data",
    "Data/stokes",
)
_MISSING_ENTRIES = [
    *(("healpix", entry) for entry in _COMMON_ENTRIES),
    ("healpix", "Header/nside"),
    ("healpix", "Header/hpx_inds"),
    ("healpix", "Header/hpx_frame/frame"),
    *(("point", entry) for entry in _COMMON_ENTRIES),
    ("point", "Header/skycoord/frame"),
]


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize(("kind", "entry"), _MISSING_ENTRIES)
def test_missing_entry_is_refused_by_name(tmp_path, loader, kind, entry):
    path = _write(kind, tmp_path / "incomplete.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle[entry]
    message = _refusal(loader, path)
    named = {"Header": "Header/component_type", "Data": "Data/stokes"}.get(entry, entry)
    assert f"has no {named}, which" in message


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize(
    "entry",
    ["Header/name", "Header/skycoord", "Header/skycoord/ra", "Header/skycoord/dec"],
)
def test_missing_point_entry_names_the_file(tmp_path, loader, entry):
    # ``skycoord`` components depend on the frame, so pyradiosky reports them;
    # the loaders add the file name.
    path = _write("point", tmp_path / "incomplete.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle[entry]
    _ = _refusal(loader, path)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("entry", ["spectral_index", "reference_frequency"])
def test_missing_power_law_entry_is_refused_by_name(tmp_path, kind, entry):
    path = _write(kind, tmp_path / "law.skyh5", spectral_type="spectral_index")
    with h5py.File(path, "r+") as handle:
        del handle[f"Header/{entry}"]
    message = _refusal("pyradiosky_file", path, frequencies=[FREQ_HZ])
    assert f"has no Header/{entry}, which a spectral_type 'spectral_index'" in message


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize(
    "entry",
    [
        "Header/component_type",
        "Header/spectral_type",
        "Header/Nfreqs",
        "Header/Ncomponents",
        "Header/freq_array",
        "Header/nside",
        "Header/hpx_inds",
        "Header/hpx_order",
        "Data/stokes",
    ],
)
def test_group_in_place_of_a_dataset_is_refused_by_name(tmp_path, loader, entry):
    path = _write("healpix", tmp_path / "group.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle[entry]
        handle.create_group(entry)
    assert f"stores {entry} as a group" in _refusal(loader, path)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize(
    ("entry", "value", "reason"),
    [
        ("Header/nside", 0, "must be a HEALPix NSIDE (a power of 2); got 0."),
        ("Header/nside", 3, "must be a HEALPix NSIDE (a power of 2); got 3."),
        ("Header/nside", -4, "must be a HEALPix NSIDE (a power of 2); got -4."),
        ("Header/nside", 4.5, "must be one integer"),
        ("Header/nside", [4, 4], "must be one integer"),
        ("Header/Nfreqs", [1, 1], "must be one integer"),
        ("Header/Ncomponents", b"x", "must be one integer"),
        ("Header/hpx_order", b"nest", "must be 'ring' or 'nested'; got 'nest'."),
        ("Header/hpx_order", 3, "is not a text entry"),
        ("Header/component_type", 3, "is not a text entry"),
        ("Header/spectral_type", 3, "is not a text entry"),
    ],
)
def test_value_of_the_wrong_kind_is_refused_by_name(
    tmp_path, loader, entry, value, reason
):
    path = _write("healpix", tmp_path / "bad.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle[entry]
        handle[entry] = np.bytes_(value) if isinstance(value, bytes) else value
    assert f"{entry} {reason}" in _refusal(loader, path)


@pytest.mark.parametrize(
    ("stored", "reason"),
    [
        (np.ones((4, NPIX)), "Data/stokes must be shaped (4, 1, Ncomponents)"),
        (np.ones((4, 2, NPIX)), "Data/stokes must be shaped (4, 1, Ncomponents)"),
        (np.ones((5, 1, NPIX)), "Data/stokes must be shaped (4, 1, Ncomponents)"),
        (np.ones((3, 1, NPIX)), "Data/stokes must be shaped (4, 1, Ncomponents)"),
        (np.ones((2, 1, NPIX)), "Data/stokes must be shaped (4, 1, Ncomponents)"),
        (np.ones((1, 1, NPIX)), "Data/stokes must be shaped (4, 1, Ncomponents)"),
        (3.0, "Data/stokes must be shaped (4, 1, Ncomponents)"),
    ],
    ids=[
        "no-channel-axis",
        "two-channels",
        "five-stokes",
        "three-stokes",
        "two-stokes",
        "one-stokes",
        "scalar",
    ],
)
def test_multifile_refuses_other_stokes_shapes_by_name(tmp_path, stored, reason):
    path = _write("healpix", tmp_path / "shape.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Data/stokes"]
        handle["Data/stokes"] = stored
        handle["Data/stokes"].attrs["unit"] = "K"
    assert reason in _refusal("skyh5_multifile", path)


def test_multifile_refuses_a_component_count_of_another_file(tmp_path):
    path = _write("healpix", tmp_path / "count.skyh5")
    with h5py.File(path, "r+") as handle:
        handle["Header/Ncomponents"][()] = 7
    message = _refusal("skyh5_multifile", path)
    assert f"Header/Ncomponents is 7 but Header/hpx_inds has {NPIX}" in message


@pytest.mark.parametrize("kind", KINDS)
def test_multifile_refuses_two_frequencies_in_a_one_channel_file(tmp_path, kind):
    path = _write(kind, tmp_path / "two.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Header/freq_array"]
        handle["Header/freq_array"] = np.array([1e8, 2e8])
        handle["Header/freq_array"].attrs["unit"] = "Hz"
    message = _refusal("skyh5_multifile", path)
    assert "Header/freq_array holds 2 frequencies but Header/Nfreqs is 1" in message


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("kind", KINDS)
def test_frequency_stored_without_an_axis_is_one_channel(tmp_path, loader, kind):
    path = _write(kind, tmp_path / "scalar.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Header/freq_array"]
        handle["Header/freq_array"] = FREQ_HZ
        handle["Header/freq_array"].attrs["unit"] = "Hz"
    _assert_written_sky(kind, _load(loader, path))


# --------------------------------------------------------------------------- #
# Optional entries and text entries
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("loader", LOADERS)
def test_hpx_order_is_optional_and_ring(tmp_path, loader):
    path = _write("healpix", tmp_path / "order.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Header/hpx_order"]
    sky = _load(loader, path)
    assert sky.healpix.ordering == "ring"
    _assert_written_sky("healpix", sky)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("kind", KINDS)
def test_history_is_optional(tmp_path, loader, kind):
    path = _write(kind, tmp_path / "history.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Header/history"]
    before = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    _assert_written_sky(kind, _load(loader, path))
    # The file itself is never rewritten.
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == before


@pytest.mark.parametrize(("loader", "kind"), _COPY_READS)
def test_unwritable_temporary_folder_is_reported_as_a_failed_copy(
    tmp_path, monkeypatch, loader, kind
):
    path = _write(kind, tmp_path / "history.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Header/history"]
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    monkeypatch.setattr(tempfile, "tempdir", str(locked))
    try:
        with pytest.raises(TemporaryCopyError) as excinfo:
            _load(loader, path)
    finally:
        locked.chmod(0o755)
    message = str(excinfo.value)
    assert repr(path) in message
    assert (
        f"making that copy in {locked} (reading the file or writing the copy) "
        "failed: PermissionError"
    ) in message
    assert "could not be read by pyradiosky" not in message


@pytest.mark.parametrize(("loader", "kind"), _COPY_READS)
def test_copy_without_space_is_reported_as_a_failed_copy(
    tmp_path, monkeypatch, loader, kind
):
    path = _write(kind, tmp_path / "history.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Header/history"]

    def no_space(source: str, destination: str) -> str:
        raise OSError(errno.ENOSPC, "No space left on device", destination)

    monkeypatch.setattr(shutil, "copyfile", no_space)
    with pytest.raises(TemporaryCopyError) as excinfo:
        _load(loader, path)
    assert excinfo.value.errno == errno.ENOSPC
    message = str(excinfo.value)
    assert repr(path) in message
    assert f"making that copy in {tempfile.gettempdir()}" in message
    assert "No space left on device" in message
    assert "could not be read by pyradiosky" not in message


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        (np.array([4]), 4),
        (np.array([[4]]), 4),
        (np.array([4.0]), 4),
        (np.array([4], dtype=np.uint8), 4),
        (np.int64(4), 4),
        (np.array(4.0), 4),
    ],
)
def test_one_number_is_read_without_numpy_deprecation(stored, expected):
    with h5py.File("integer.h5", "w", driver="core", backing_store=False) as handle:
        handle["Header/Nfreqs"] = stored
        with warnings.catch_warnings():
            # int() of a one-element array is deprecated by numpy.
            warnings.simplefilter("error", DeprecationWarning)
            number = read_integer(
                handle["Header/Nfreqs"], name="Header/Nfreqs", source="file"
            )
    assert number == expected
    assert type(number) is int


@pytest.mark.parametrize("stored", [np.array([4.5]), np.array([4, 4]), np.array([])])
def test_not_one_whole_number_is_refused(stored):
    with h5py.File("integer.h5", "w", driver="core", backing_store=False) as handle:
        handle["Header/Nfreqs"] = stored
        with pytest.raises(ValueError, match="Header/Nfreqs must be one integer"):
            read_integer(handle["Header/Nfreqs"], name="Header/Nfreqs", source="file")


_TEXT_ENTRIES = [
    *((kind, "Header/component_type") for kind in KINDS),
    *((kind, "Header/spectral_type") for kind in KINDS),
    *((kind, "Header/history") for kind in KINDS),
    ("healpix", "Header/hpx_order"),
    ("healpix", "Header/hpx_frame/frame"),
    ("point", "Header/skycoord/frame"),
    ("point", "Header/skycoord/representation_type"),
    ("point", "Header/name"),
]


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize(("kind", "entry"), _TEXT_ENTRIES)
def test_variable_length_strings_are_read(tmp_path, loader, kind, entry):
    path = _write(kind, tmp_path / "strings.skyh5")
    with h5py.File(path, "r+") as handle:
        stored = handle[entry][()]
        text = (
            [value.decode() for value in stored]
            if isinstance(stored, np.ndarray)
            else stored.decode()
        )
        del handle[entry]
        handle.create_dataset(entry, data=text, dtype=h5py.string_dtype())
    before = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    _assert_written_sky(kind, _load(loader, path))
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == before


def test_multifile_reads_a_point_file_whatever_its_extension(tmp_path):
    # The HEALPix branch never depended on the extension.
    path = _write("point", tmp_path / "sky.skyh5")
    renamed = Path(path).rename(tmp_path / "sky.h5")
    _assert_written_sky("point", _load("skyh5_multifile", str(renamed)))


# --------------------------------------------------------------------------- #
# HEALPix coordinate frames
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize(
    "frame", [Supergalactic(), FK5()], ids=["supergalactic", "fk5"]
)
def test_healpix_map_in_another_frame_is_refused(tmp_path, loader, frame):
    path = _write("healpix", tmp_path / "frame.skyh5", frame=frame)
    message = _refusal(loader, path)
    assert f"coordinate frame {frame.name!r}" in message


@pytest.mark.parametrize("loader", LOADERS)
def test_frame_name_that_only_contains_galactic_is_refused(tmp_path, loader):
    path = _write("healpix", tmp_path / "lsr.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Header/hpx_frame/frame"]
        handle["Header/hpx_frame/frame"] = np.bytes_("galacticlsr")
    assert "coordinate frame 'galacticlsr'" in _refusal(loader, path)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("frame", ["icrs", "galactic"])
def test_stored_frames_are_kept(tmp_path, loader, frame):
    path = _write(
        "healpix",
        tmp_path / "frame.skyh5",
        frame=Galactic() if frame == "galactic" else "icrs",
    )
    sky = _load(loader, path)
    assert sky.healpix.coordinate_frame == frame
    _assert_written_sky("healpix", sky)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("layout", ["frame", "hpx_frame", "both"])
@pytest.mark.parametrize("frame", ["icrs", "galactic"])
def test_older_file_layouts_state_their_frame_as_text(tmp_path, loader, layout, frame):
    path = _write("healpix", tmp_path / "old.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Header/hpx_frame"]
        if layout in ("hpx_frame", "both"):
            handle["Header/hpx_frame"] = np.bytes_(frame)
        if layout == "frame":
            handle["Header/frame"] = np.bytes_(frame)
        if layout == "both":  # pyradiosky reads hpx_frame and ignores frame
            handle["Header/frame"] = np.bytes_("fk5")

    healpix = _load(loader, path).healpix

    assert healpix.coordinate_frame == frame
    # Row j belongs at pixel j of the stated frame's grid.
    theta, phi = hp.pix2ang(NSIDE, np.arange(NPIX))
    expected = SkyCoord(phi, np.pi / 2 - theta, unit="rad", frame=frame).icrs
    assert healpix.pixel_coords.icrs.separation(expected).rad.max() < 1e-14
    np.testing.assert_array_equal(healpix.maps, _healpix_stokes()[0])


@pytest.mark.parametrize("layout", ["frame", "hpx_frame"])
@pytest.mark.parametrize("loader", LOADERS)
def test_older_file_layout_in_another_frame_is_refused(tmp_path, loader, layout):
    path = _write("healpix", tmp_path / "old.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Header/hpx_frame"]
        handle[f"Header/{layout}"] = np.bytes_("supergalactic")
    assert "coordinate frame 'supergalactic'" in _refusal(loader, path)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("layout", ["group", "hpx_frame", "frame"])
@pytest.mark.parametrize("name", ["SUPERGALACTIC", "Fk5", "GalacticLSR"])
def test_refused_frame_is_reported_as_stored(tmp_path, loader, layout, name):
    path = _write("healpix", tmp_path / "frame.skyh5")
    _write_frame_name(path, layout, name)
    message = _refusal(loader, path)
    assert f"coordinate frame {name!r}" in message
    assert f"coordinate frame {name.lower()!r}" not in message


@pytest.mark.parametrize("loader", LOADERS)
def test_file_that_states_no_frame_is_refused_by_name(tmp_path, loader):
    path = _write("healpix", tmp_path / "noframe.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Header/hpx_frame"]
    with h5py.File(path, "r") as handle:
        assert not {"hpx_frame", "frame"} & set(handle["Header"])
    message = _refusal(loader, path)
    assert "states no coordinate frame: it has no Header/hpx_frame" in message
    assert "and no Header/frame" in message


_FRAME_LAYOUTS = ("group", "hpx_frame", "frame")


def _write_frame_name(path: str, layout: str, name: str) -> None:
    with h5py.File(path, "r+") as handle:
        del handle["Header/hpx_frame"]
        if layout == "group":
            handle["Header/hpx_frame/frame"] = np.bytes_(name)
        else:
            handle[f"Header/{layout}"] = np.bytes_(name)
    with h5py.File(path, "r") as handle:
        entry = "Header/hpx_frame/frame" if layout == "group" else f"Header/{layout}"
        assert handle[entry][()] == name.encode()


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("layout", _FRAME_LAYOUTS)
@pytest.mark.parametrize(
    "name", ["ICRS", "Icrs", "iCRS", "GALACTIC", "Galactic", "gAlactic"]
)
def test_frame_name_not_in_lower_case_is_refused_by_both_loaders(
    tmp_path, loader, layout, name
):
    # Each case writes its own file: this file system may ignore the case of
    # file names, so the spelling must not be part of the name.
    path = _write("healpix", tmp_path / "case.skyh5")
    _write_frame_name(path, layout, name)
    message = _refusal(loader, path)
    assert f"names its HEALPix coordinate frame {name!r}, which is not in lower" in (
        message
    )


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("layout", _FRAME_LAYOUTS)
@pytest.mark.parametrize("name", ["icrs", "galactic"])
def test_frame_name_in_lower_case_loads_in_every_layout(tmp_path, loader, layout, name):
    path = _write("healpix", tmp_path / "case.skyh5")
    _write_frame_name(path, layout, name)
    assert _load(loader, path).healpix.coordinate_frame == name


# --------------------------------------------------------------------------- #
# Channel frequencies
# --------------------------------------------------------------------------- #


def _channel_set(kind: str, directory: Path, freqs_hz: list[float]) -> list[str]:
    return [
        _write(kind, directory / f"chan{index}.skyh5", freqs_hz=[freq])
        for index, freq in enumerate(freqs_hz)
    ]


@pytest.mark.parametrize("spectral_type", ["full", "subband"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("gap_hz", [0.0, 0.5, 1.0])
def test_channels_at_most_1_hz_apart_are_refused(tmp_path, kind, gap_hz, spectral_type):
    # Unsorted, with other channels between the pair.
    freqs = [FREQ_HZ + gap_hz, 130e6, 120e6, FREQ_HZ, 110e6]
    path = _write(
        kind, tmp_path / "dup.skyh5", freqs_hz=freqs, spectral_type=spectral_type
    )
    message = _refusal("pyradiosky_file", path)
    assert "duplicate channels, at most 1 Hz apart" in message
    assert f"({FREQ_HZ!r} and {FREQ_HZ + gap_hz!r} Hz)" in message

    paths = _channel_set(kind, tmp_path, freqs)
    with pytest.raises(ValueError, match="at most 1 Hz apart") as excinfo:
        load_skyh5_multifile(filenames=paths, precision=PRECISE)
    assert excinfo.type is ValueError
    assert paths[0] in str(excinfo.value) and paths[3] in str(excinfo.value)


@pytest.mark.parametrize("spectral_type", ["full", "subband"])
@pytest.mark.parametrize("kind", KINDS)
def test_channels_more_than_1_hz_apart_are_distinct(tmp_path, kind, spectral_type):
    # 100e6 and 100e6 + 1.001 Hz are exact enough that the gap exceeds 1 Hz.
    freqs = [FREQ_HZ, FREQ_HZ + 1.001, 120e6, 130e6]
    path = _write(
        kind, tmp_path / "near.skyh5", freqs_hz=freqs, spectral_type=spectral_type
    )
    single = _load("pyradiosky_file", path)
    multi = load_skyh5_multifile(
        filenames=_channel_set(kind, tmp_path, freqs), precision=PRECISE
    )
    for sky in (single, multi):
        loaded = (
            sky.healpix.frequencies
            if kind == "healpix"
            else sky.point.spectrum.frequencies
        )
        np.testing.assert_array_equal(loaded, freqs)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bad_hz", [0.0, -1e8, np.nan, np.inf])
def test_frequency_that_is_not_finite_and_positive_names_the_file(
    tmp_path, loader, kind, bad_hz
):
    path = _write(kind, tmp_path / "bad.skyh5", freqs_hz=[bad_hz])
    assert "must be finite and positive" in _refusal(loader, path)


@pytest.mark.parametrize("bad_hz", [0.0, np.nan])
def test_bad_frequency_among_several_channels_names_the_point_file(tmp_path, bad_hz):
    path = _write("point", tmp_path / "bad.skyh5", freqs_hz=[FREQ_HZ, bad_hz])
    assert "must be finite and positive" in _refusal("pyradiosky_file", path)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "unit", ["(Hz, Hz)", "dex(Hz)", "mag(Hz)", "m", "", "not-a-unit"]
)
def test_header_unit_that_is_not_a_frequency_names_the_file(
    tmp_path, loader, kind, unit
):
    path = _write(kind, tmp_path / "unit.skyh5")
    with h5py.File(path, "r+") as handle:
        handle["Header/freq_array"].attrs["unit"] = unit
    message = _refusal(loader, path)
    assert f"Header/freq_array unit {unit!r}" in message


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("kind", KINDS)
def test_header_frequency_without_a_unit_names_the_file(tmp_path, loader, kind):
    path = _write(kind, tmp_path / "unit.skyh5")
    with h5py.File(path, "r+") as handle:
        del handle["Header/freq_array"].attrs["unit"]
    assert "Header/freq_array has no 'unit' attribute" in _refusal(loader, path)


@pytest.mark.parametrize("spectral_type", ["full", "subband"])
def test_default_reference_is_the_lowest_channel(tmp_path, spectral_type):
    # Stored order 150, 100, 200 MHz; channel k holds (k + 1) times the fluxes,
    # so the lowest channel is the second one.
    freqs = [150e6, 100e6, 200e6]
    path = _write(
        "point", tmp_path / "sky.skyh5", freqs_hz=freqs, spectral_type=spectral_type
    )
    sky = _load("pyradiosky_file", path)
    assert sky.reference_frequency == 100e6
    np.testing.assert_array_equal(sky.point.ref_freq, np.full(N_SRC, 100e6))
    np.testing.assert_array_equal(sky.point.flux, 2 * FLUX_JY)

    # The flux cut reads the same channel: 2 * [1.5, 2.5, 3.5, 4.5] >= 6 Jy.
    cut = _load("pyradiosky_file", path, flux_limit=6.0)
    np.testing.assert_array_equal(cut.point.flux, 2 * FLUX_JY[2:])

    # The other loader, on one file per channel.
    paths = _channel_set("point", tmp_path, freqs)
    multi = load_skyh5_multifile(filenames=paths, precision=PRECISE)
    assert multi.reference_frequency == 100e6
    np.testing.assert_array_equal(multi.point.ref_freq, np.full(N_SRC, 100e6))


# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #

#: Stored spelling -> kelvin per stored unit, exact.
_TEMPERATURE_UNITS = {
    "K": Fraction(1),
    "KELVIN": Fraction(1),
    "kelvin": Fraction(1),
    "K_RJ": Fraction(1),
    "K (RJ)": Fraction(1),
    "mK": Fraction(1, 1000),
    "mK_RJ": Fraction(1, 1000),
    "uK_RJ": Fraction(1, 10**6),
    "kK": Fraction(1000),
    "MK": Fraction(10**6),
    "TK": Fraction(10**12),
    # Beyond 10**22 no float64 holds the prefix.
    "qK": Fraction(1, 10**30),
    "rK_RJ": Fraction(1, 10**27),
    "yK": Fraction(1, 10**24),
    "YK": Fraction(10**24),
    "RK": Fraction(10**27),
    "QK": Fraction(10**30),
}


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("unit", list(_TEMPERATURE_UNITS))
def test_temperature_unit_spellings(tmp_path, loader, unit):
    path = _write("healpix", tmp_path / "unit.skyh5")
    with h5py.File(path, "r+") as handle:
        handle["Data/stokes"].attrs["unit"] = unit
    healpix = _load(loader, path).healpix
    # The exact stored value times the exact scale, rounded once to float64.
    scale = _TEMPERATURE_UNITS[unit]
    stokes = _healpix_stokes()
    cubes = (healpix.maps, healpix.q_maps, healpix.u_maps, healpix.v_maps)
    for component, cube in enumerate(cubes):
        values = stokes[component]
        expected = np.array(
            [float(Fraction(float(v)) * scale) for v in values.ravel()]
        ).reshape(values.shape)
        np.testing.assert_array_equal(cube, expected)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("unit", ["JY/SR", "JY/STERADIAN", "jy/sr", "Jy/Sr"])
def test_surface_brightness_spellings(tmp_path, loader, unit):
    path = _write("healpix", tmp_path / "unit.skyh5")
    with h5py.File(path, "r+") as handle:
        handle["Data/stokes"].attrs["unit"] = unit
    healpix = _load(loader, path).healpix
    # T = I c^2 / (2 k_B nu^2), exact SI constants, rounded once.
    factor = float(
        Fraction(1, 10**26)
        * Fraction(299792458) ** 2
        / (2 * Fraction("1.380649e-23") * Fraction(FREQ_HZ) ** 2)
    )
    np.testing.assert_array_equal(healpix.maps, _healpix_stokes()[0] * factor)
    np.testing.assert_array_equal(healpix.q_maps, _healpix_stokes()[1] * factor)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize(
    "unit",
    ["MJY/SR", "MK_RJ ", "K_CMB", "dex(K)", "(K, K)", "Jy/beam", "Jy", "m", "", None],
)
def test_other_healpix_units_are_refused_by_both_loaders(tmp_path, loader, unit):
    path = _write("healpix", tmp_path / "unit.skyh5")
    with h5py.File(path, "r+") as handle:
        if unit is None:
            del handle["Data/stokes"].attrs["unit"]
        else:
            handle["Data/stokes"].attrs["unit"] = unit
    if unit == "MK_RJ ":
        # Megakelvin with a Rayleigh-Jeans qualifier: astropy does not spell
        # it, so the all-uppercase rule of the added spellings applies.
        assert "cannot distinguish" in _refusal(loader, path)
    elif unit in ("dex(K)", "(K, K)"):
        assert "structured or logarithmic" in _refusal(loader, path)
    else:
        _ = _refusal(loader, path)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize(
    ("unit", "scale"), [(u.mK, 1e-3), (u.uK, 1e-6), (u.kK, 1e3), (u.MK, 1e6)]
)
def test_float32_prefixed_temperature_is_scaled_in_float64(
    tmp_path, loader, unit, scale
):
    stored = (_healpix_stokes() * np.pi).astype(np.float32)
    path = _write("healpix", tmp_path / "f32.skyh5", stokes=stored, unit=unit)
    with h5py.File(path, "r") as handle:
        assert handle["Data/stokes"].dtype == np.float32
    healpix = _load(loader, path).healpix
    cubes = (healpix.maps, healpix.q_maps, healpix.u_maps, healpix.v_maps)
    # The exact prefix times the exact stored value, rounded once to float64.
    exact_scale = Fraction(10) ** round(np.log10(scale))
    for component, cube in enumerate(cubes):
        values = stored[component]
        expected = np.array(
            [float(Fraction(float(v)) * exact_scale) for v in values.ravel()]
        ).reshape(values.shape)
        np.testing.assert_array_equal(cube, expected)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("unit", ["K sr", "K", "Jy/sr", "JY", "", "(Jy, Jy)"])
def test_point_stokes_that_are_not_flux_densities_name_the_file(tmp_path, loader, unit):
    path = _write("point", tmp_path / "unit.skyh5")
    with h5py.File(path, "r+") as handle:
        handle["Data/stokes"].attrs["unit"] = unit
    message = _refusal(loader, path)
    if unit == "K sr":
        assert "in K sr, which is not a flux density" in message


# --------------------------------------------------------------------------- #
# Errors from pyradiosky
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("n_channels", [1, 2, 3])
def test_subband_file_with_too_few_channels_names_the_file(tmp_path, n_channels):
    freqs = FREQ_HZ + 1e6 * np.arange(n_channels)
    path = _write(
        "healpix", tmp_path / "few.skyh5", freqs_hz=freqs, spectral_type="subband"
    )
    # Asked at a frequency, pyradiosky's cubic rule needs 4 channels; the
    # message names the rules that need fewer (owner decision D10).
    message = _refusal("pyradiosky_file", path, frequencies=freqs[:1])
    assert f"'subband' file of {n_channels} channel(s)" in message
    assert "loglog needs 2, nearest 1" in message
    # On its own channels nothing is interpolated: the stored planes load.
    sky = _load("pyradiosky_file", path)
    np.testing.assert_array_equal(sky.healpix.frequencies, freqs)


@pytest.mark.parametrize(
    ("spectral_type", "requested"), [("full", [150e6]), ("subband", [250e6])]
)
def test_frequency_outside_the_file_names_the_file(tmp_path, spectral_type, requested):
    freqs = [100e6, 110e6, 120e6, 130e6]
    path = _write(
        "healpix", tmp_path / "out.skyh5", freqs_hz=freqs, spectral_type=spectral_type
    )
    with pytest.raises(OffGridFrequencyError) as excinfo:
        _load("pyradiosky_file", path, frequencies=requested)
    message = str(excinfo.value)
    assert repr(path) in message
    assert "frequency_resampling" in message


def test_power_law_file_without_frequencies_names_the_file(tmp_path):
    path = _write("healpix", tmp_path / "law.skyh5", spectral_type="spectral_index")
    assert "Cannot determine observation frequencies" in _refusal(
        "pyradiosky_file", path
    )


@pytest.mark.parametrize("loader", LOADERS)
def test_file_that_is_not_hdf5_is_named(tmp_path, loader):
    path = tmp_path / "text.skyh5"
    path.write_text("not HDF5")
    _ = _refusal(loader, str(path))


@pytest.mark.parametrize("name", ["bad.vot", "bad.txt", "bad.sav", "bad.unknown"])
def test_unreadable_file_of_another_type_is_named(tmp_path, name):
    path = tmp_path / name
    path.write_text("nothing useful\nhere\n")
    assert "could not be read by pyradiosky" in _refusal("pyradiosky_file", str(path))


def test_missing_optional_package_is_not_reported_as_a_bad_file(tmp_path, monkeypatch):
    class NeedsPackage:
        def read(self, path, filetype=None):
            raise ImportError("no such package")

    from radiosim.core.sky.loaders import pyradiosky as module

    monkeypatch.setattr(module, "PyRadioSkyModel", NeedsPackage)
    path = tmp_path / "sky.sav"
    path.write_text("content")
    with pytest.raises(ImportError, match="no such package"):
        load_pyradiosky_file(str(path), precision=PRECISE)


# --------------------------------------------------------------------------- #
# A full-sky file whose pixels are not in their natural order
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("hpx_order", ["ring", "nested"])
@pytest.mark.parametrize("loader", LOADERS)
def test_whole_sky_region_load_of_a_permuted_file_is_not_dense(
    tmp_path, loader, hpx_order
):
    path = _write("healpix", tmp_path / "permuted.skyh5", hpx_order=hpx_order)
    permutation = np.random.default_rng(24).permutation(NPIX)
    with h5py.File(path, "r+") as handle:
        handle["Header/hpx_inds"][...] = permutation

    healpix = _load(loader, path, region=SkyRegion.sky_circle(0.0, 0.0, 180.0)).healpix

    # Every pixel is stored, none in its natural column.
    assert healpix.n_pixels == healpix.full_n_pixels
    assert healpix.is_sparse
    with pytest.raises(ValueError, match="not in their natural order"):
        healpix.require_dense("plotting")
    # Row j of the file is I = 100 + j at pixel permutation[j] of its ordering.
    ring_pixel = (
        hp.nest2ring(NSIDE, permutation) if hpx_order == "nested" else permutation
    )
    expected = np.empty(NPIX)
    expected[ring_pixel] = _healpix_stokes()[0, 0]
    dense = healpix.to_dense()
    assert not dense.is_sparse
    if dense.ordering == "nest":
        dense = dense.reordered("ring")
    np.testing.assert_array_equal(dense.maps[0], expected)
