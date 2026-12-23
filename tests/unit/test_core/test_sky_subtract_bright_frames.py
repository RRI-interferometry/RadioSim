"""Coordinate-frame handling of catalogue-guided ``subtract_bright_sources``.

A point catalogue stores ICRS RA/Dec; a HEALPix map's pixel angles are
longitude and latitude in its ``coordinate_frame``. These tests pin that a
catalogue source is searched for at its true position on a Galactic map.

Independent references:

* the Hipparcos ICRS-to-Galactic rotation matrix (ESA 1997, *The Hipparcos
  and Tycho Catalogues*, Vol. 1, Sect. 1.5.3, eq. 1.5.11), typed in below;
* the rotation astropy's Galactic frame is defined by, built here from its
  constants: the ICRS-to-FK5 J2000 frame bias (Wallace & Capitaine 2006) and the
  FK5 J2000 Galactic pole and node;
* ``astropy.coordinates.SkyCoord(...).galactic`` called directly by the test.

The Hipparcos matrix differs from the other two by about 1.2e-7 rad: astropy's
Galactic frame is defined from FK5 J2000, which differs from ICRS by the 23 mas
frame bias, while the Hipparcos matrix identifies ICRS with FK5 J2000. Pixel indices are compared
exactly; the Hipparcos comparison carries that known definitional floor.

Controls: the frame-blind reading ``(l, b) = (RA, Dec)`` used before the fix,
and the inverse transform, each misplace a source by at least five degrees,
and the frame-blind reading leaves the whole source in the map.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    MonopoleConvention,
    SkyModel,
    SkyProvenance,
    SourceSubtractionStatus,
    SubtractionGateMode,
    create_from_arrays,
    prepare_sky_model,
    subtract_bright_sources,
)
from radiosim.core.sky.containers.constants import rayleigh_jeans_factor
from radiosim.core.sky.operations import subtraction
from radiosim.core.sky.operations.subtraction import (
    _catalog_map_angles,
    _select_subtraction_candidates,
)

# Hipparcos ICRS -> Galactic rotation: r_gal = A_G @ r_icrs.
_HIPPARCOS_ICRS_TO_GALACTIC = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
    ]
)
# ICRS vs FK5 J2000 frame bias (23 mas) plus the matrix's own definition.
_HIPPARCOS_FLOOR_RAD = 2.0e-7

_NSIDE = 32
_FREQ_HZ = 150e6
_BACKGROUND_K = 5.0
_SOURCE_JY = 100.0
_SOURCE_RA_RAD = np.radians(150.0)
_SOURCE_DEC_RAD = np.radians(20.0)


def _frame_blind_angles(
    ra_rad: np.ndarray, dec_rad: np.ndarray, coordinate_frame: str
) -> tuple[np.ndarray, np.ndarray]:
    """The projection before the fix: RA/Dec read as map lon/lat."""
    return np.pi / 2.0 - dec_rad, ra_rad


def _hipparcos_galactic_vectors(ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
    icrs = hp.ang2vec(np.pi / 2.0 - dec_rad, ra_rad)
    return icrs @ _HIPPARCOS_ICRS_TO_GALACTIC.T


def _rotation(axis: int, angle_rad: float) -> np.ndarray:
    """Passive rotation of the coordinate axes about x, y or z (0, 1, 2)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    matrix = np.eye(3)
    matrix[i, i] = matrix[j, j] = c
    matrix[i, j], matrix[j, i] = s, -s
    return matrix


def _icrs_to_galactic_matrix() -> np.ndarray:
    arcsec = np.pi / 648000.0
    # Frame bias: eta0, xi0, dalpha0 in arcsec.
    bias = (
        _rotation(0, 19.9e-3 * arcsec)
        @ _rotation(1, 9.1e-3 * arcsec)
        @ _rotation(2, -22.9e-3 * arcsec)
    )
    # North Galactic pole (FK5 J2000) and the Galactic longitude of the pole.
    galactic = (
        _rotation(2, np.radians(180.0 - 122.9319185680026))
        @ _rotation(1, np.radians(90.0 - 27.12825118085622))
        @ _rotation(2, np.radians(192.8594812065348))
    )
    return galactic @ bias


def _separation_rad(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))


def _random_icrs(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 2.0 * np.pi, n), np.arcsin(rng.uniform(-1.0, 1.0, n))


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.extended()


def _source_lonlat(frame: str) -> tuple[float, float]:
    if frame == "icrs":
        return float(_SOURCE_RA_RAD), float(_SOURCE_DEC_RAD)
    galactic = SkyCoord(
        ra=_SOURCE_RA_RAD, dec=_SOURCE_DEC_RAD, unit="rad", frame="icrs"
    ).galactic
    return float(galactic.l.rad), float(galactic.b.rad)


def _one_source_sky(
    precision: PrecisionConfig, frame: str, ordering: str = "ring"
) -> SkyModel:
    """A 100 Jy Gaussian at the source's true position in ``frame``."""
    npix = hp.nside2npix(_NSIDE)
    rj = rayleigh_jeans_factor(_FREQ_HZ, 4.0 * np.pi / npix, dtype=np.float64)
    lon, lat = _source_lonlat(frame)
    pixel_vectors = np.array(hp.pix2vec(_NSIDE, np.arange(npix)))
    distance = np.arccos(
        np.clip(hp.ang2vec(np.pi / 2.0 - lat, lon) @ pixel_vectors, -1.0, 1.0)
    )
    sigma = 1.5 * hp.nside2resol(_NSIDE) / 2.3548
    shape = np.exp(-0.5 * (distance / sigma) ** 2)
    ring_map = _BACKGROUND_K + shape * _SOURCE_JY / shape.sum() / rj
    stored = ring_map if ordering == "ring" else hp.reorder(ring_map, r2n=True)
    return SkyModel(
        healpix=HealpixData(
            maps=stored[np.newaxis],
            nside=_NSIDE,
            frequencies=np.array([_FREQ_HZ]),
            ordering=ordering,
            coordinate_frame=frame,
        ),
        model_name="diffuse",
        brightness_conversion="rayleigh-jeans",
        provenance=SkyProvenance(
            angular_resolution_rad=(hp.nside2resol(_NSIDE), np.pi),
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
            source_subtraction=SourceSubtractionStatus.NONE,
        ),
        precision=precision,
    )


def _one_source_catalog(precision: PrecisionConfig) -> SkyModel:
    catalog = create_from_arrays(
        ra_rad=np.array([_SOURCE_RA_RAD]),
        dec_rad=np.array([_SOURCE_DEC_RAD]),
        flux=np.array([_SOURCE_JY]),
        spectral_index=np.array([0.0]),
        ref_freq=np.array([_FREQ_HZ]),
        reference_frequency=_FREQ_HZ,
        precision=precision,
        model_name="catalog",
    )
    return catalog.replace(
        provenance=catalog.provenance.replace(
            flux_completeness_jy=(10.0, 1.0e4),
            flux_completeness_freq_hz=_FREQ_HZ,
            angular_resolution_rad=(0.0, hp.nside2resol(_NSIDE)),
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
        )
    )


def _ring_map(sky: SkyModel) -> np.ndarray:
    healpix = sky.healpix
    assert healpix is not None
    if healpix.is_nested:
        healpix = healpix.reordered("ring")
    return np.asarray(healpix.maps[0], dtype=np.float64)


def _residual_source_jy(sky: SkyModel) -> float:
    rj = rayleigh_jeans_factor(
        _FREQ_HZ, 4.0 * np.pi / hp.nside2npix(_NSIDE), dtype=np.float64
    )
    return float(np.sum(_ring_map(sky) - _BACKGROUND_K) * rj)


class TestCatalogMapAngles:
    def test_galactic_matches_hipparcos_rotation(self) -> None:
        ra, dec = _random_icrs(4000, seed=1)
        theta, phi = _catalog_map_angles(ra, dec, "galactic")
        separation = _separation_rad(
            hp.ang2vec(theta, phi), _hipparcos_galactic_vectors(ra, dec)
        )
        assert separation.max() < _HIPPARCOS_FLOOR_RAD

    def test_galactic_matches_the_explicit_rotation_to_rounding(self) -> None:
        ra, dec = _random_icrs(4000, seed=2)
        theta, phi = _catalog_map_angles(ra, dec, "galactic")
        expected = hp.ang2vec(np.pi / 2.0 - dec, ra) @ _icrs_to_galactic_matrix().T
        # Measured maximum 1.7e-15 rad over these 4000 directions.
        assert _separation_rad(hp.ang2vec(theta, phi), expected).max() < 3.0e-15

    def test_icrs_returns_the_stored_angles(self) -> None:
        ra, dec = _random_icrs(100, seed=3)
        theta, phi = _catalog_map_angles(ra, dec, "icrs")
        assert phi is ra
        assert np.array_equal(theta, np.pi / 2.0 - dec)

    def test_wrong_conventions_misplace_sources_at_order_one(self) -> None:
        ra, dec = _random_icrs(4000, seed=4)
        truth = _hipparcos_galactic_vectors(ra, dec)
        blind = hp.ang2vec(*_frame_blind_angles(ra, dec, "galactic"))
        inverse = SkyCoord(l=ra, b=dec, unit="rad", frame="galactic").icrs
        inverse_vectors = hp.ang2vec(np.pi / 2.0 - inverse.dec.rad, inverse.ra.rad)
        # ICRS -> Galactic is a 121.5 deg rotation: both wrong readings are
        # exact only on its axis and misplace almost every direction by tens
        # of degrees.
        for wrong in (blind, inverse_vectors):
            separation = _separation_rad(wrong, truth)
            assert np.median(separation) > np.radians(60.0)
            assert np.mean(separation > np.radians(1.0)) > 0.99

    def test_unknown_frame_raises(self) -> None:
        with pytest.raises(ValueError, match="coordinate_frame='fk5'"):
            _catalog_map_angles(np.zeros(1), np.zeros(1), "fk5")


class TestGalacticCandidateSelection:
    @pytest.mark.parametrize("ordering", ["ring", "nest"])
    def test_candidate_pixels_are_the_independently_transformed_pixels(
        self, precision: PrecisionConfig, ordering: str
    ) -> None:
        nside = 64
        npix = hp.nside2npix(nside)
        sky = SkyModel(
            healpix=HealpixData(
                maps=np.full((1, npix), 1.0),
                nside=nside,
                frequencies=np.array([_FREQ_HZ]),
                ordering=ordering,
                coordinate_frame="galactic",
            ),
            brightness_conversion="rayleigh-jeans",
            precision=precision,
        )
        ra, dec = _random_icrs(300, seed=5)
        catalog = create_from_arrays(
            ra_rad=ra,
            dec_rad=dec,
            flux=np.full(ra.size, 50.0),
            spectral_index=np.zeros(ra.size),
            ref_freq=np.full(ra.size, _FREQ_HZ),
            reference_frequency=_FREQ_HZ,
            precision=precision,
        )
        nest = ordering == "nest"
        candidates = _select_subtraction_candidates(
            sky,
            reference_channel=0,
            gate_mode=SubtractionGateMode.REFERENCE,
            flux_limit_jy=10.0,
            catalog=catalog,
            detection_peak_fraction=0.2,
            max_sources=None,
            nest=nest,
        ).pixels

        galactic = SkyCoord(ra=ra, dec=dec, unit="rad", frame="icrs").galactic
        astropy_pix = hp.ang2pix(
            nside, np.pi / 2.0 - galactic.b.rad, galactic.l.rad, nest=nest
        )
        hipparcos_pix = hp.vec2pix(
            nside, *_hipparcos_galactic_vectors(ra, dec).T, nest=nest
        )
        assert np.array_equal(candidates, np.unique(astropy_pix))
        assert np.array_equal(candidates, np.unique(hipparcos_pix))

        blind_pix = hp.ang2pix(nside, np.pi / 2.0 - dec, ra, nest=nest)
        assert np.all(blind_pix != astropy_pix)


class TestGalacticMapSubtraction:
    @pytest.mark.parametrize(
        "inpaint",
        [
            {"inpaint_method": "minimum_curvature"},
            {"inpaint_method": "harmonic", "inpaint_lmax": 32},
            {"inpaint_method": "fitted_background"},
        ],
    )
    @pytest.mark.parametrize("ordering", ["ring", "nest"])
    def test_same_physical_result_as_icrs_map(
        self, precision: PrecisionConfig, ordering: str, inpaint: dict[str, object]
    ) -> None:
        catalog = _one_source_catalog(precision)
        results = {}
        for frame in ("icrs", "galactic"):
            sky = _one_source_sky(precision, frame, ordering)
            assert _residual_source_jy(sky) == pytest.approx(_SOURCE_JY, abs=1e-9)
            cleaned = subtract_bright_sources(
                sky,
                flux_limit_jy=10.0,
                frequency_hz=_FREQ_HZ,
                catalog=catalog,
                gate_mode="reference",
                **inpaint,  # type: ignore[arg-type]
            )
            assert cleaned.healpix is not None
            assert cleaned.healpix.ordering == ordering
            assert cleaned.healpix.coordinate_frame == frame
            assert (
                cleaned.provenance.source_subtraction
                is SourceSubtractionStatus.ABOVE_THRESHOLD
            )
            results[frame] = (sky, cleaned)

        # Both grids remove the 100 Jy source to the accuracy of the fit and the
        # fill on that pixelisation (measured, ICRS and Galactic:
        # minimum_curvature 0.052 and 0.046 Jy, harmonic at lmax 32 0.034 and
        # 0.028 Jy, fitted_background 0.027 and 0.023 Jy); the two grids sample
        # the source at different sub-pixel offsets, so they are not compared
        # pixel for pixel.
        icrs_residual = _residual_source_jy(results["icrs"][1])
        galactic_residual = _residual_source_jy(results["galactic"][1])
        assert abs(icrs_residual) < 0.06
        assert abs(galactic_residual) < 0.06
        assert abs(galactic_residual - icrs_residual) < 0.06

        # The largest change is at the pixel holding the true Galactic
        # position, and every change lies inside the fitting patch around it
        # (3 pixel scales, plus the pixel-centre offset and the inclusive
        # disc's half-pixel margin).
        sky, cleaned = results["galactic"]
        change = _ring_map(cleaned) - _ring_map(sky)
        changed = np.flatnonzero(change != 0.0)
        lon, lat = _source_lonlat("galactic")
        assert int(np.argmax(np.abs(change))) == int(
            hp.ang2pix(_NSIDE, np.pi / 2.0 - lat, lon)
        )
        changed_vectors = np.array(hp.pix2vec(_NSIDE, changed)).T
        true_vector = hp.ang2vec(np.pi / 2.0 - lat, lon)
        assert _separation_rad(changed_vectors, true_vector).max() < 5.0 * (
            hp.nside2resol(_NSIDE)
        )

    @pytest.mark.parametrize(
        "inpaint",
        [
            {"inpaint_method": "minimum_curvature"},
            {"inpaint_method": "harmonic", "inpaint_lmax": 32},
            {"inpaint_method": "fitted_background"},
        ],
    )
    def test_nest_result_is_the_ring_result_reordered(
        self, precision: PrecisionConfig, inpaint: dict[str, object]
    ) -> None:
        catalog = _one_source_catalog(precision)
        ring = subtract_bright_sources(
            _one_source_sky(precision, "galactic", "ring"),
            flux_limit_jy=10.0,
            frequency_hz=_FREQ_HZ,
            catalog=catalog,
            gate_mode="reference",
            **inpaint,  # type: ignore[arg-type]
        )
        nest = subtract_bright_sources(
            _one_source_sky(precision, "galactic", "nest"),
            flux_limit_jy=10.0,
            frequency_hz=_FREQ_HZ,
            catalog=catalog,
            gate_mode="reference",
            **inpaint,  # type: ignore[arg-type]
        )
        assert np.array_equal(_ring_map(nest), _ring_map(ring))

    def test_frame_blind_projection_leaves_the_source(
        self, precision: PrecisionConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sky = _one_source_sky(precision, "galactic")
        catalog = _one_source_catalog(precision)
        fixed = subtract_bright_sources(
            sky,
            flux_limit_jy=10.0,
            frequency_hz=_FREQ_HZ,
            catalog=catalog,
            gate_mode="reference",
            inpaint_method="minimum_curvature",
        )
        monkeypatch.setattr(subtraction, "_catalog_map_angles", _frame_blind_angles)
        blind = subtract_bright_sources(
            sky,
            flux_limit_jy=10.0,
            frequency_hz=_FREQ_HZ,
            catalog=catalog,
            gate_mode="reference",
            inpaint_method="minimum_curvature",
        )
        assert abs(_residual_source_jy(fixed)) < 0.05
        # The fit at the wrong, empty position may take out a few 1e-6 Jy.
        assert _residual_source_jy(blind) == pytest.approx(_SOURCE_JY, abs=1e-4)
        assert blind.provenance.source_subtraction is SourceSubtractionStatus.INCOMPLETE

    def test_unhandled_map_frame_raises_instead_of_claiming_subtraction(
        self, precision: PrecisionConfig
    ) -> None:
        sky = _one_source_sky(precision, "galactic")
        assert sky.healpix is not None
        # HealpixData admits only ICRS and Galactic; bypass its validator to
        # stand in for a frame a future container change might admit.
        object.__setattr__(sky.healpix, "coordinate_frame", "fk5")
        with pytest.raises(ValueError, match="coordinate_frame='fk5'"):
            subtract_bright_sources(
                sky,
                flux_limit_jy=10.0,
                frequency_hz=_FREQ_HZ,
                catalog=_one_source_catalog(precision),
                gate_mode="reference",
                inpaint_method="minimum_curvature",
            )


class TestPrepareSkyModelEndToEnd:
    @pytest.mark.parametrize("blind", [False, True], ids=["fixed", "frame_blind"])
    def test_catalog_flux_counted_once_after_combining(
        self,
        precision: PrecisionConfig,
        monkeypatch: pytest.MonkeyPatch,
        blind: bool,
    ) -> None:
        if blind:
            monkeypatch.setattr(subtraction, "_catalog_map_angles", _frame_blind_angles)
        catalog = _one_source_catalog(precision)
        cleaned = subtract_bright_sources(
            _one_source_sky(precision, "galactic"),
            flux_limit_jy=10.0,
            frequency_hz=_FREQ_HZ,
            catalog=catalog,
            gate_mode="reference",
            inpaint_method="minimum_curvature",
        )
        # The disjointness gate trusts the provenance, so it must be true: the
        # frame-blind result says INCOMPLETE and is refused unless overridden.
        if blind:
            with pytest.raises(ValueError, match="source_subtraction=INCOMPLETE"):
                prepare_sky_model(
                    [cleaned, catalog], representation="healpix_map", nside=_NSIDE
                )
        combined = prepare_sky_model(
            [cleaned, catalog],
            representation="healpix_map",
            nside=_NSIDE,
            mixed_model_policy="allow" if blind else "error",
        )
        assert combined.healpix is not None
        assert combined.healpix.coordinate_frame == "galactic"
        lon, lat = _source_lonlat("galactic")
        disc = hp.query_disc(
            _NSIDE, hp.ang2vec(np.pi / 2.0 - lat, lon), np.radians(10.0)
        )
        rj = rayleigh_jeans_factor(
            _FREQ_HZ, 4.0 * np.pi / hp.nside2npix(_NSIDE), dtype=np.float64
        )
        flux_at_source = float(
            np.sum(combined.healpix.maps[0][disc] - _BACKGROUND_K) * rj
        )
        if blind:
            assert flux_at_source == pytest.approx(2.0 * _SOURCE_JY, abs=1e-4)
        else:
            assert flux_at_source == pytest.approx(_SOURCE_JY, abs=0.05)
