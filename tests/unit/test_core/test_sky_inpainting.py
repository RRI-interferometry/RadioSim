"""The three hole fills of ``subtract_bright_sources`` against analytic truths.

Every truth is built here in closed form: a constant, a slope that is linear on
the plane tangent to the sphere at the hole's centre (the normalized mean of
the hole's pixel vectors, written with plain vector algebra), a quadratic in the
unit vector, and a map band-limited at a known ``lmax`` made from random
harmonic coefficients.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest

from radiosim.core.sky.operations import inpainting
from radiosim.core.sky.support.healpy import _healpy

NSIDE = 32
NPIX = hp.nside2npix(NSIDE)
RESOL = hp.nside2resol(NSIDE)
VECTORS = np.array(hp.pix2vec(NSIDE, np.arange(NPIX)))
EPS = float(np.finfo(np.float64).eps)
FREQ = 150e6
METHODS = (
    {"inpaint_method": "minimum_curvature"},
    {"inpaint_method": "harmonic", "inpaint_lmax": 32},
    {"inpaint_method": "fitted_background"},
)


def _disc(colat_deg: float, lon_deg: float, radius_pix: float) -> np.ndarray:
    centre = hp.ang2vec(np.radians(colat_deg), np.radians(lon_deg))
    return hp.query_disc(NSIDE, centre, radius_pix * RESOL)


def _mask(pixels: np.ndarray) -> np.ndarray:
    mask = np.zeros(NPIX, dtype=bool)
    mask[pixels] = True
    return mask


def _tangent_plane(hole: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic coordinates of every pixel about the hole's mean direction."""
    centre = VECTORS[:, hole].sum(axis=1)
    centre /= np.linalg.norm(centre)
    helper = (
        np.array([0.0, 0.0, 1.0]) if abs(centre[2]) < 0.9 else np.array([1.0, 0, 0])
    )
    east = np.cross(helper, centre)
    east /= np.linalg.norm(east)
    north = np.cross(centre, east)
    depth = centre @ VECTORS
    with np.errstate(divide="ignore", invalid="ignore"):
        return (east @ VECTORS) / depth, (north @ VECTORS) / depth


def _slope(hole: np.ndarray) -> np.ndarray:
    """20 K plus a uniform slope on the hole's tangent plane (front hemisphere)."""
    x, y = _tangent_plane(hole)
    front = VECTORS.T @ VECTORS[:, hole].mean(axis=1) > 0.3
    return np.where(front, 20.0 + 3.0 * x / RESOL - 2.0 * y / RESOL, 20.0)


HOLES = {
    "one pixel": np.array([hp.ang2pix(NSIDE, np.radians(80.0), np.radians(20.0))]),
    "disc of 2 pixels": _disc(80.0, 20.0, 2.0),
    "disc of 5 pixels": _disc(60.0, 130.0, 5.0),
    "near the north pole": _disc(2.0, 40.0, 3.0),
    "across RA 0": _disc(95.0, 0.0, 3.0),
}


def _elongated_hole() -> np.ndarray:
    hole = _disc(70.0, 200.0, 6.0)
    x, y = _tangent_plane(hole)
    return hole[(np.abs(x[hole]) < 6.0 * RESOL) & (np.abs(y[hole]) < 1.2 * RESOL)]


HOLES["elongated 12 x 2.4 pixels"] = _elongated_hole()


# --------------------------------------------------------------------------- #
# Holes and their known pixels
# --------------------------------------------------------------------------- #


def test_holes_are_connected_sets() -> None:
    a = _disc(80.0, 20.0, 2.0)
    b = _disc(100.0, 200.0, 2.0)
    wrap = _disc(95.0, 0.0, 3.0)
    holes = inpainting.hole_components(NSIDE, _mask(np.concatenate([a, b, wrap])))
    assert sorted(h.size for h in holes) == sorted([a.size, b.size, wrap.size])
    assert any(np.array_equal(np.sort(h), np.sort(wrap)) for h in holes)


@pytest.mark.parametrize("method", ["minimum_curvature", "harmonic", "background"])
def test_a_hole_with_no_known_pixel_around_it_is_an_error(method: str) -> None:
    channel = np.full(NPIX, 5.0)
    mask = np.ones(NPIX, dtype=bool)
    with pytest.raises(inpainting.InpaintError, match="no known pixel"):
        if method == "minimum_curvature":
            inpainting.fill_minimum_curvature(channel, NSIDE, mask, context="t")
        elif method == "harmonic":
            inpainting.fill_harmonic(
                channel, NSIDE, mask, lmax=8, rtol=1e-6, max_iterations=5, context="t"
            )
        else:
            inpainting.fill_from_values(channel, NSIDE, mask, channel, context="t")


# --------------------------------------------------------------------------- #
# minimum_curvature
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted(HOLES))
def test_minimum_curvature_returns_a_uniform_slope_to_rounding(name: str) -> None:
    hole = HOLES[name]
    truth = _slope(hole)
    channel = truth.copy()
    channel[hole] = -1.0e3
    filled = inpainting.fill_minimum_curvature(channel, NSIDE, _mask(hole), context="t")
    assert np.max(np.abs(filled[hole] - truth[hole])) <= 64 * EPS * np.max(
        np.abs(truth[hole])
    )
    outside = np.ones(NPIX, dtype=bool)
    outside[hole] = False
    assert np.array_equal(filled[outside], channel[outside])
    assert channel[hole][0] == -1.0e3  # the input is not changed


def test_minimum_curvature_returns_a_constant() -> None:
    hole = HOLES["disc of 5 pixels"]
    channel = np.full(NPIX, 7.25)
    channel[hole] = 0.0
    filled = inpainting.fill_minimum_curvature(channel, NSIDE, _mask(hole), context="t")
    assert np.max(np.abs(filled[hole] - 7.25)) <= 64 * EPS * 7.25


def test_minimum_curvature_on_a_quadratic() -> None:
    """Not exact for curvature: measured 0.25 % of the quadratic's span here."""
    hole = HOLES["disc of 5 pixels"]
    b = np.array([-0.7, 0.2, 0.68]) / np.linalg.norm([-0.7, 0.2, 0.68])
    truth = 20.0 + 30.0 * (b @ VECTORS) ** 2
    channel = truth.copy()
    channel[hole] = 0.0
    filled = inpainting.fill_minimum_curvature(channel, NSIDE, _mask(hole), context="t")
    span = np.ptp(truth[hole])
    assert np.max(np.abs(filled[hole] - truth[hole])) < 0.01 * span


def test_minimum_curvature_skips_unobserved_pixels() -> None:
    """A partial-sky map densified with NaN: the NaN pixels are not data."""
    hole = HOLES["disc of 2 pixels"]
    truth = _slope(hole)
    channel = truth.copy()
    channel[hole] = 0.0
    x, _ = _tangent_plane(hole)
    unobserved = np.flatnonzero((x > 3.5 * RESOL) & (x < 1.0))
    channel[unobserved] = np.nan
    filled = inpainting.fill_minimum_curvature(channel, NSIDE, _mask(hole), context="t")
    assert np.max(np.abs(filled[hole] - truth[hole])) <= 64 * EPS * 20.0


# --------------------------------------------------------------------------- #
# harmonic
# --------------------------------------------------------------------------- #


def _band_limited(lmax: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    alm = np.zeros(hp.Alm.getsize(lmax), dtype=complex)
    for ell in range(lmax + 1):
        for m in range(ell + 1):
            imag = rng.normal() if m else 0.0
            alm[hp.Alm.getidx(lmax, ell, m)] = rng.normal() + 1j * imag
    return 20.0 + hp.alm2map(alm, NSIDE, lmax=lmax)


@pytest.mark.parametrize(
    "name", ["disc of 2 pixels", "disc of 5 pixels", "across RA 0"]
)
def test_harmonic_recovers_a_band_limited_map(name: str) -> None:
    """A map band-limited at lmax is the fill's fixed point."""
    hole = HOLES[name]
    truth = _band_limited(8, seed=3)
    channel = truth.copy()
    channel[hole] = 0.0
    result = inpainting.fill_harmonic(
        channel, NSIDE, _mask(hole), lmax=8, rtol=1e-9, max_iterations=500, context="t"
    )
    scale = np.max(np.abs(truth))
    assert np.max(np.abs(result.values[hole] - truth[hole])) <= 1e-7 * scale
    assert 0 < result.iterations < 500


def test_harmonic_recovers_a_quadratic_in_the_unit_vector() -> None:
    """(n.b)^2 has multipoles 0 and 2 only."""
    hole = HOLES["disc of 5 pixels"]
    b = np.array([-0.7, 0.2, 0.68]) / np.linalg.norm([-0.7, 0.2, 0.68])
    truth = 20.0 + 30.0 * (b @ VECTORS) ** 2
    channel = truth.copy()
    channel[hole] = 0.0
    result = inpainting.fill_harmonic(
        channel, NSIDE, _mask(hole), lmax=2, rtol=1e-10, max_iterations=500, context="t"
    )
    assert np.max(np.abs(result.values[hole] - truth[hole])) <= 1e-7 * 50.0


def test_harmonic_raises_when_it_does_not_converge() -> None:
    hole = HOLES["disc of 5 pixels"]
    channel = _band_limited(8, seed=3)
    channel[hole] = 0.0
    with pytest.raises(inpainting.InpaintError, match="did not converge in 20"):
        inpainting.fill_harmonic(
            channel,
            NSIDE,
            _mask(hole),
            lmax=3 * NSIDE - 1,
            rtol=1e-6,
            max_iterations=20,
            context="t",
        )


def test_harmonic_needs_a_finite_map() -> None:
    hole = HOLES["disc of 2 pixels"]
    channel = np.full(NPIX, 5.0)
    channel[0] = np.nan
    with pytest.raises(inpainting.InpaintError, match="not finite"):
        inpainting.fill_harmonic(
            channel,
            NSIDE,
            _mask(hole),
            lmax=8,
            rtol=1e-6,
            max_iterations=5,
            context="t",
        )


def test_harmonic_seeds_each_hole_with_its_own_border(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first transform sees each hole at the mean of the known pixels
    bordering it, not at the channel mean."""
    hole_a = HOLES["disc of 2 pixels"]
    hole_b = HOLES["disc of 5 pixels"]
    channel = np.full(NPIX, 5.0)
    channel[hp.query_disc(NSIDE, VECTORS[:, hole_a[0]], 6.0 * RESOL)] = 50.0
    mask = _mask(np.concatenate([hole_a, hole_b]))
    seen: list[np.ndarray] = []

    class _Stop(Exception):
        pass

    def first_transform(values: np.ndarray, **_: object) -> np.ndarray:
        seen.append(np.array(values, copy=True))
        raise _Stop

    # Patch the module the lazy proxy forwards to. Patching the proxy itself
    # leaves an instance attribute behind on undo (monkeypatch restores the
    # real function it read through ``__getattr__``), which then shadows every
    # later patch of ``healpy.map2alm`` seen through the proxy.
    healpy_in_use = _healpy()
    monkeypatch.setattr(healpy_in_use, "map2alm", first_transform)
    assert inpainting.hp.map2alm is first_transform
    with pytest.raises(_Stop):
        _ = inpainting.fill_harmonic(
            channel, NSIDE, mask, lmax=8, rtol=1e-6, max_iterations=5, context="t"
        )
    for hole in (hole_a, hole_b):
        border = np.unique(np.asarray(hp.get_all_neighbours(NSIDE, hole)).ravel())
        border = border[(border >= 0) & ~mask[border]]
        assert np.all(seen[0][hole] == np.mean(channel[border]))
    assert seen[0][hole_a][0] == 50.0
    assert seen[0][hole_b][0] == 5.0
