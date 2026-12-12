"""Focused tests for sparse HEALPix support."""

from __future__ import annotations

import copy
import dataclasses
import pickle

import matplotlib

matplotlib.use("Agg")

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import EarthLocation
from astropy.time import Time
from matplotlib.figure import Figure
from pyradiosky import SkyModel as PyRadioSkyModel

from radiosim.api import Simulator
from radiosim.backends import get_backend
from radiosim.core.instrument_adapters import SolverInstrumentView
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import HealpixData, SkyFormat, SkyModel
from radiosim.core.sky.containers import healpix as healpix_module
from radiosim.core.sky.io.serialization import to_pyradiosky
from radiosim.core.sky.loaders.pyradiosky import _load_pyradiosky_healpix
from radiosim.core.sky.operations.operations import materialize_point_sources_model
from radiosim.core.time_grid import build_observation_time_grid
from radiosim.core.visibility_healpix import calculate_visibility_healpix
from radiosim.visualization import plot_healpix_map
from tests.fixtures.configs import valid_config_mapping


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.double()


def make_sparse_healpix_model(
    precision: PrecisionConfig,
    *,
    coordinate_frame: str = "icrs",
) -> tuple[SkyModel, np.ndarray, np.ndarray]:
    nside = 8
    freqs = np.array([100e6], dtype=np.float64)
    hpx_inds = np.array([2, 17, 123], dtype=np.int64)
    maps = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    sky = SkyModel(
        healpix=HealpixData(
            maps=maps,
            nside=nside,
            frequencies=freqs,
            coordinate_frame=coordinate_frame,
            hpx_inds=hpx_inds,
        ),
        reference_frequency=float(freqs[0]),
        model_name="sparse-healpix",
        precision=precision,
    )
    return sky, hpx_inds, freqs


def make_dense_equivalent(
    precision: PrecisionConfig,
    *,
    coordinate_frame: str = "icrs",
) -> tuple[SkyModel, np.ndarray, np.ndarray]:
    sky, hpx_inds, freqs = make_sparse_healpix_model(
        precision,
        coordinate_frame=coordinate_frame,
    )
    npix = hp.nside2npix(sky.healpix.nside)
    dense_maps = np.zeros((1, npix), dtype=np.float32)
    dense_maps[0, hpx_inds] = sky.healpix.maps[0]
    dense = SkyModel(
        healpix=HealpixData(
            maps=dense_maps,
            nside=sky.healpix.nside,
            frequencies=freqs,
            coordinate_frame=coordinate_frame,
        ),
        reference_frequency=float(freqs[0]),
        model_name="dense-healpix",
        precision=precision,
    )
    return dense, hpx_inds, freqs


class TestSparseHealpixData:
    def test_cropped_to_mask_drops_sparse_pixels(self, precision):
        sky, hpx_inds, freqs = make_sparse_healpix_model(precision)
        mask = np.zeros(hp.nside2npix(sky.healpix.nside), dtype=bool)
        mask[hpx_inds[:2]] = True

        cropped = sky.healpix.cropped_to_mask(mask)

        assert cropped.is_sparse
        np.testing.assert_array_equal(cropped.hpx_inds, hpx_inds[:2])
        assert cropped.maps.shape == (len(freqs), 2)
        np.testing.assert_array_equal(cropped.maps[0], sky.healpix.maps[0, :2])

    def test_cropped_to_mask_on_dense_returns_sparse(self, precision):
        nside = 8
        npix = hp.nside2npix(nside)
        freqs = np.array([100e6, 101e6])
        from radiosim.core.sky import HealpixData

        dense = HealpixData(
            maps=np.arange(len(freqs) * npix, dtype=np.float32).reshape(
                len(freqs), npix
            ),
            nside=nside,
            frequencies=freqs,
        )
        mask = np.zeros(npix, dtype=bool)
        kept = np.array([0, 5, 11], dtype=np.int64)
        mask[kept] = True

        cropped = dense.cropped_to_mask(mask)
        assert cropped.is_sparse
        np.testing.assert_array_equal(cropped.hpx_inds, kept)
        assert cropped.maps.shape == (len(freqs), kept.size)
        np.testing.assert_array_equal(cropped.maps[0], dense.maps[0, kept])

    def test_zero_outside_mask_requires_dense(self, precision):
        sky, hpx_inds, _ = make_sparse_healpix_model(precision)
        mask = np.zeros(hp.nside2npix(sky.healpix.nside), dtype=bool)
        mask[hpx_inds[:2]] = True
        with pytest.raises(ValueError, match="dense HEALPix cube"):
            sky.healpix.zero_outside_mask(mask)

    def test_zero_outside_mask_zeroes_pixels(self, precision):
        nside = 8
        npix = hp.nside2npix(nside)
        freqs = np.array([100e6])
        from radiosim.core.sky import HealpixData

        dense = HealpixData(
            maps=np.full((1, npix), 7.0, dtype=np.float32),
            nside=nside,
            frequencies=freqs,
        )
        mask = np.zeros(npix, dtype=bool)
        mask[[3, 4]] = True

        zeroed = dense.zero_outside_mask(mask)
        assert not zeroed.is_sparse
        assert zeroed.maps.shape == dense.maps.shape
        assert zeroed.maps[0, 3] == 7.0
        assert zeroed.maps[0, 4] == 7.0
        assert zeroed.maps[0, 0] == 0.0

    def test_to_dense_expands_sparse_maps(self, precision):
        sky, hpx_inds, _ = make_sparse_healpix_model(precision)
        dense = sky.healpix.to_dense()

        assert not dense.is_sparse
        assert dense.maps.shape[1] == hp.nside2npix(sky.healpix.nside)
        np.testing.assert_array_equal(dense.maps[0, hpx_inds], sky.healpix.maps[0])


class TestSparsePyradioskyLoader:
    def test_serialization_preserves_sparse_hpx_inds(self, precision):
        sky, hpx_inds, _ = make_sparse_healpix_model(precision)
        psky = to_pyradiosky(sky, representation=SkyFormat.HEALPIX)

        np.testing.assert_array_equal(psky.hpx_inds, hpx_inds)
        assert psky.stokes.shape == (4, 1, len(hpx_inds))
        np.testing.assert_array_equal(psky.stokes.value[0, 0], sky.healpix.maps[0])

    def test_loader_preserves_sparse_hpx_inds(self, precision):
        sky, hpx_inds, freqs = make_sparse_healpix_model(precision)
        stokes = np.zeros((4, 1, len(hpx_inds)), dtype=np.float64)
        stokes[0, 0] = sky.healpix.maps[0]
        psky = PyRadioSkyModel(
            nside=sky.healpix.nside,
            hpx_inds=hpx_inds,
            hpx_order="ring",
            stokes=stokes * u.K,
            spectral_type="flat",
            freq_array=freqs * u.Hz,
            component_type="healpix",
            frame="icrs",
            run_check=False,
            check_extra=False,
            run_check_acceptability=False,
        )

        loaded = _load_pyradiosky_healpix(
            psky,
            filename="sparse.skyh5",
            frequencies=freqs,
            brightness_conversion="rayleigh-jeans",
            precision=precision,
        )

        assert loaded.healpix is not None
        assert loaded.healpix.is_sparse
        np.testing.assert_array_equal(loaded.healpix.hpx_inds, hpx_inds)
        assert loaded.healpix.maps.shape == (1, len(hpx_inds))
        np.testing.assert_array_equal(loaded.healpix.maps[0], sky.healpix.maps[0])

    def test_galactic_sparse_round_trip_preserves_frame(self, precision):
        sky, hpx_inds, freqs = make_sparse_healpix_model(
            precision,
            coordinate_frame="galactic",
        )
        psky = to_pyradiosky(sky, representation=SkyFormat.HEALPIX)

        assert "galactic" in str(psky.frame).lower()
        np.testing.assert_array_equal(psky.hpx_inds, hpx_inds)

        loaded = _load_pyradiosky_healpix(
            psky,
            filename="galactic_sparse.skyh5",
            frequencies=freqs,
            brightness_conversion="rayleigh-jeans",
            precision=precision,
        )

        assert loaded.healpix is not None
        assert loaded.healpix.coordinate_frame == "galactic"
        np.testing.assert_array_equal(loaded.healpix.hpx_inds, hpx_inds)
        np.testing.assert_array_equal(loaded.healpix.maps, sky.healpix.maps)


class TestSparseSkyModelBehavior:
    def test_sparse_pixel_coords_and_point_materialization(self, precision):
        sky, hpx_inds, freqs = make_sparse_healpix_model(
            precision,
            coordinate_frame="galactic",
        )

        coords = sky.healpix.pixel_coords
        assert len(coords) == len(hpx_inds)
        assert coords.frame.name == "galactic"

        point = materialize_point_sources_model(
            sky,
            frequency=float(freqs[0]),
            lossy=True,
        )
        assert point.point is not None
        assert point.n_point_sources > 0

    def test_sparse_plotter_requires_explicit_densify(self, precision):
        """Per the sparse-HEALPix doctrine, plotting raises on sparse input
        and the user must densify themselves; a dense follow-up succeeds."""
        sky, _, _ = make_sparse_healpix_model(precision)
        with pytest.raises(ValueError, match="plotter"):
            plot_healpix_map(sky)

        dense_sky = sky.replace(healpix=sky.healpix.to_dense())
        assert isinstance(plot_healpix_map(dense_sky), Figure)


class TestSparseVisibility:
    def test_sparse_visibility_matches_dense_equivalent(self, precision, tmp_path):
        sparse, _, freqs = make_sparse_healpix_model(precision)
        dense, _, _ = make_dense_equivalent(precision)

        data = valid_config_mapping(
            tmp_path,
            baseline_selection={"correlations": "cross"},
        )
        simulator = Simulator.from_mapping(data, base_dir=tmp_path)
        simulator._ensure_instrument_state()
        simulator._ensure_receptor_set()
        simulator._ensure_beam_system()
        instrument = SolverInstrumentView.from_state(simulator._instrument_state)
        location = EarthLocation.from_geodetic(0.0 * u.deg, 0.0 * u.deg, 0.0 * u.m)
        obstime = Time("2024-01-01T00:00:00")
        time_grid = build_observation_time_grid(
            start_time=obstime.isot,
            duration_seconds=1.0,
            cadence_seconds=1.0,
            exposure_rule="full_cadence",
        )

        sparse_vis = calculate_visibility_healpix(
            sparse,
            instrument=instrument,
            beam_system=simulator.beam_system,
            location=location,
            time_grid=time_grid,
            frequencies=freqs,
            backend=get_backend("numpy"),
            receptors=simulator.receptors,
            pixel_measure="catalogue_flux",
        )
        dense_vis = calculate_visibility_healpix(
            dense,
            instrument=instrument,
            beam_system=simulator.beam_system,
            location=location,
            time_grid=time_grid,
            frequencies=freqs,
            backend=get_backend("numpy"),
            receptors=simulator.receptors,
            pixel_measure="catalogue_flux",
        )

        np.testing.assert_allclose(
            sparse_vis,
            dense_vis,
        )


class TestFullLengthPermutedIndices:
    """A full-length ``hpx_inds`` in another order is not a dense map."""

    NSIDE = 4
    NPIX = 192

    def _cube(self, ordering: str = "ring") -> tuple[HealpixData, np.ndarray]:
        permutation = np.random.default_rng(38).permutation(self.NPIX)
        # Column j is pixel permutation[j]; its values name that pixel.
        pixel = permutation.astype(np.float64)
        maps = np.stack([pixel, 1000.0 + pixel])
        return (
            HealpixData(
                maps=maps,
                nside=self.NSIDE,
                frequencies=np.array([100e6, 150e6]),
                hpx_inds=permutation,
                ordering=ordering,
                q_maps=-maps,
                u_maps=2 * maps,
                v_maps=3 * maps,
            ),
            permutation,
        )

    def test_is_sparse(self) -> None:
        healpix, _ = self._cube()
        assert healpix.n_pixels == healpix.full_n_pixels
        assert healpix.is_sparse

    def test_natural_order_stays_dense(self) -> None:
        healpix = HealpixData(
            maps=np.arange(self.NPIX, dtype=np.float64)[None],
            nside=self.NSIDE,
            frequencies=np.array([100e6]),
            hpx_inds=np.arange(self.NPIX),
        )
        assert not healpix.is_sparse
        assert healpix.require_dense("x") is healpix
        assert healpix.to_dense() is healpix

    @pytest.mark.parametrize("chunk", [1, 5, 64, 191, 192, 1 << 20])
    def test_every_adjacent_swap_is_sparse_whatever_the_chunk(
        self, monkeypatch: pytest.MonkeyPatch, chunk: int
    ) -> None:
        # The natural-order check compares one chunk at a time; a swap on or
        # across a chunk boundary must still be found.
        monkeypatch.setattr(healpix_module, "_NATURAL_ORDER_CHUNK", chunk)
        maps = np.zeros((1, self.NPIX))
        natural = np.arange(self.NPIX)
        for i in range(self.NPIX - 1):
            swapped = natural.copy()
            swapped[[i, i + 1]] = swapped[[i + 1, i]]
            healpix = HealpixData(
                maps=maps, nside=self.NSIDE, frequencies=[1e8], hpx_inds=swapped
            )
            assert healpix.is_sparse, i
        dense = HealpixData(
            maps=maps, nside=self.NSIDE, frequencies=[1e8], hpx_inds=natural
        )
        assert not dense.is_sparse

    def test_is_sparse_is_decided_once_when_built(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int] = []
        check = healpix_module._is_natural_order

        def counted(indices: np.ndarray) -> bool:
            calls.append(len(indices))
            return check(indices)

        monkeypatch.setattr(healpix_module, "_is_natural_order", counted)
        healpix = HealpixData(
            maps=np.zeros((1, self.NPIX)),
            nside=self.NSIDE,
            frequencies=[1e8],
            hpx_inds=np.arange(self.NPIX),
        )
        assert calls == [self.NPIX]
        assert [healpix.is_sparse for _ in range(5)] == [False] * 5
        assert calls == [self.NPIX]

    @pytest.mark.parametrize("permuted", [False, True])
    def test_reading_is_sparse_does_not_change_the_state(self, permuted: bool) -> None:
        healpix = (
            self._cube()[0]
            if permuted
            else HealpixData(
                maps=np.zeros((1, self.NPIX)),
                nside=self.NSIDE,
                frequencies=[1e8],
                hpx_inds=np.arange(self.NPIX),
            )
        )
        fields = {f.name: getattr(healpix, f.name) for f in dataclasses.fields(healpix)}
        state = dict(vars(healpix))
        pickled = pickle.dumps(healpix)
        deep = pickle.dumps(copy.deepcopy(healpix))
        shallow = pickle.dumps(copy.copy(healpix))
        assert healpix.is_sparse is permuted
        assert vars(healpix).keys() == state.keys()
        assert pickle.dumps(healpix) == pickled
        assert pickle.dumps(copy.deepcopy(healpix)) == deep
        assert pickle.dumps(copy.copy(healpix)) == shallow
        assert healpix == healpix
        for name, value in fields.items():
            assert getattr(healpix, name) is value
        assert pickle.loads(pickled).is_sparse is permuted

    def test_pickle_without_the_stored_answer_still_answers(self) -> None:
        # A pickle written before the answer was stored (fix 32's 8c09e0f and
        # baead7b) has no ``_is_sparse`` in its state.
        for hpx_inds, expected in (
            (self._cube()[1], True),
            (np.arange(self.NPIX), False),
            (None, False),
        ):
            healpix = HealpixData(
                maps=np.zeros((1, self.NPIX)),
                nside=self.NSIDE,
                frequencies=[1e8],
                hpx_inds=hpx_inds,
            )
            old = object.__new__(HealpixData)
            state = {k: v for k, v in vars(healpix).items() if k != "_is_sparse"}
            object.__setattr__(old, "__dict__", state)
            restored = pickle.loads(pickle.dumps(old))
            assert restored.is_sparse is expected
            assert pickle.dumps(restored) == pickle.dumps(healpix)

    def test_to_dense_places_every_column(self) -> None:
        healpix, _ = self._cube()
        dense = healpix.to_dense()
        assert not dense.is_sparse
        assert dense.hpx_inds is None
        pixel = np.arange(self.NPIX, dtype=np.float64)
        expected = np.stack([pixel, 1000.0 + pixel])
        np.testing.assert_array_equal(dense.maps, expected)
        np.testing.assert_array_equal(dense.q_maps, -expected)
        np.testing.assert_array_equal(dense.u_maps, 2 * expected)
        np.testing.assert_array_equal(dense.v_maps, 3 * expected)

    def test_operations_that_need_a_dense_map_refuse_it(self) -> None:
        healpix, _ = self._cube()
        match = "192/192 pixels stored, not in their natural order"
        with pytest.raises(ValueError, match=match):
            healpix.require_dense("plotting")
        with pytest.raises(ValueError, match=match):
            healpix.reordered("nest")
        with pytest.raises(ValueError, match=match):
            healpix.zero_outside_mask(np.ones(self.NPIX, dtype=bool))

    def test_crop_keeps_the_masked_pixels(self) -> None:
        healpix, _ = self._cube()
        mask = np.zeros(self.NPIX, dtype=bool)
        mask[[3, 50, 77]] = True
        cropped = healpix.cropped_to_mask(mask)
        np.testing.assert_array_equal(np.sort(cropped.hpx_inds), [3, 50, 77])
        # Each kept column still holds the value that names its pixel.
        np.testing.assert_array_equal(cropped.maps[0], cropped.hpx_inds)
        np.testing.assert_array_equal(cropped.maps[1], 1000.0 + cropped.hpx_inds)

    @pytest.mark.parametrize("ordering", ["ring", "nest"])
    def test_point_materialization_puts_flux_at_its_pixel(
        self, precision: PrecisionConfig, ordering: str
    ) -> None:
        healpix, _ = self._cube(ordering)
        sky = SkyModel(healpix=healpix, reference_frequency=100e6, precision=precision)
        with pytest.warns(UserWarning, match="lossy"):
            point = materialize_point_sources_model(
                sky, lossy=True, frequency=100e6
            ).point
        # Flux is proportional to the stored value, which is the pixel number.
        pixel = hp.ang2pix(
            self.NSIDE,
            np.rad2deg(point.ra_rad),
            np.rad2deg(point.dec_rad),
            nest=ordering == "nest",
            lonlat=True,
        )
        kept = point.flux > 0
        ratio = point.flux[kept] / pixel[kept]
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-6)
        assert kept.sum() == self.NPIX - 1  # pixel 0 holds 0 K


class TestDuplicatePixelCheck:
    """``hpx_inds`` duplicates are refused; the check no longer sorts."""

    @staticmethod
    def _arrays() -> list[np.ndarray]:
        rng = np.random.default_rng(124)
        arrays: list[np.ndarray] = []
        for n in (0, 1, 2, 3, 17, 1000, 65535, 65536, 65537, 100_000):
            arrays += [
                rng.permutation(n),
                rng.integers(0, max(n, 1), n),
                rng.integers(-n, n + 1, n),
                rng.integers(-(2**62), 2**62, n),
                np.concatenate([rng.permutation(n), rng.integers(0, max(n, 1), 1)]),
                np.array([0, 2**62, *range(1, n)]),
            ]
        return [np.asarray(a, dtype=np.int64) for a in arrays]

    def test_same_answer_as_sorting(self) -> None:
        for array in self._arrays():
            expected = array.size > 0 and np.unique(array).size != array.size
            assert healpix_module._has_duplicates(array) is bool(expected)

    @pytest.mark.parametrize("duplicate_at", [(0, 1), (0, 191), (95, 96), (190, 191)])
    def test_full_length_duplicate_is_refused(
        self, duplicate_at: tuple[int, int]
    ) -> None:
        hpx_inds = np.arange(192)
        hpx_inds[duplicate_at[1]] = hpx_inds[duplicate_at[0]]
        with pytest.raises(ValueError, match="hpx_inds must be unique"):
            HealpixData(
                maps=np.zeros((1, 192)), nside=4, frequencies=[1e8], hpx_inds=hpx_inds
            )

    def test_full_sky_build_does_not_sort(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_sort(*args: object, **kwargs: object) -> None:
            raise AssertionError("np.unique was called")

        monkeypatch.setattr(np, "unique", no_sort)
        npix = 12 * 64**2
        healpix = HealpixData(
            maps=np.zeros((1, npix)),
            nside=64,
            frequencies=[1e8],
            hpx_inds=np.random.default_rng(1).permutation(npix),
        )
        assert healpix.is_sparse
