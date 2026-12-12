"""PySM3 polarization is converted from HEALPix/COSMO to RadioSim IAU.

PySM3 writes ``Q``/``U`` in the HEALPix (COSMO) convention, whose position
angle runs North through *West*, so ``U_COSMO = -U_IAU``, in Galactic
coordinates.  The loader must return ICRS ``Q``/``U`` in the IAU sense and say
so with the canonical ICRS tangent frame.

Independent oracle.  A fake ``pysm3.Sky`` (no network) returns a Galactic IQU
field whose COSMO polarization angle is a known constant ``gamma`` in the local
Galactic ``(North, East)`` basis.  The IAU Galactic angle is ``-gamma``.  At each
sampled ICRS pixel centre, astropy gives the position angle ``p`` -- measured
North through East in ICRS -- of the great circle towards the North Galactic
Pole, i.e. the direction of local Galactic North.  Both frames are right handed,
so parallel transport of the polarization direction gives the IAU ICRS angle
``chi = -gamma + p``.  The loaded ``0.5 atan2(U, Q)`` must match it, away from
both coordinate poles where the uniform field is not band limited.
"""

from __future__ import annotations

import sys
import types

import healpy as hp
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.utils import iers

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.containers import TangentPolarizationFrame
from radiosim.core.sky.loaders.diffuse import load_pysm3
from radiosim.core.sky.operations.polarization_frame import (
    apply_tangent_polarization_declaration,
)

NSIDE = 32
GAMMA_COSMO_DEG = 25.0
POL_AMPLITUDE_K = 1.0
INTENSITY_K = 10.0


@pytest.fixture
def fake_pysm3_polarized(monkeypatch: pytest.MonkeyPatch) -> None:
    npix = hp.nside2npix(NSIDE)
    gamma = np.deg2rad(GAMMA_COSMO_DEG)
    iqu = np.array(
        [
            np.full(npix, INTENSITY_K),
            np.full(npix, POL_AMPLITUDE_K * np.cos(2 * gamma)),
            np.full(npix, POL_AMPLITUDE_K * np.sin(2 * gamma)),
        ]
    )

    class FakeEmission:
        shape = iqu.shape
        # A Quantity's numbers in its native unit.
        value = iqu

        def to(self, *_args: object, **_kwargs: object) -> FakeEmission:
            return self

        def __getitem__(self, index: int) -> np.ndarray:
            return iqu[index]

    class FakeSky:
        def __init__(self, nside: int, preset_strings: list[str]) -> None:
            assert nside == NSIDE

        def get_emission(self, _freq: object) -> FakeEmission:
            return FakeEmission()

    units = types.ModuleType("pysm3.units")
    units.Hz = 1.0
    units.K_RJ = object()
    units.cmb_equivalencies = lambda _freq: []
    # The presets table the loader reads the native NSIDE from.
    sky_module = types.ModuleType("pysm3.sky")
    sky_module.PRESET_MODELS = {"s1": {"max_nside": NSIDE}}
    module = types.ModuleType("pysm3")
    module.Sky = FakeSky
    module.units = units
    module.sky = sky_module
    monkeypatch.setitem(sys.modules, "pysm3", module)
    monkeypatch.setitem(sys.modules, "pysm3.units", units)
    monkeypatch.setitem(sys.modules, "pysm3.sky", sky_module)


def _load(include_polarization: bool = True):
    return load_pysm3(
        output_frame="icrs",
        components="s1",
        nside=NSIDE,
        frequencies=np.array([150e6]),
        include_polarization=include_polarization,
        precision=PrecisionConfig.double(),
    )


def _wrap_half_turn(angle: np.ndarray) -> np.ndarray:
    """Return a polarization-angle difference wrapped into (-90, 90] degrees."""
    return np.angle(np.exp(2j * angle)) / 2


def test_pysm3_polarization_angle_matches_parallel_transport_oracle(
    fake_pysm3_polarized: None,
) -> None:
    iers.conf.auto_download = False
    healpix = _load().healpix
    assert healpix is not None and healpix.q_maps is not None
    assert healpix.u_maps is not None
    assert healpix.coordinate_frame == "icrs"

    pixels = np.arange(0, hp.nside2npix(NSIDE), 7)
    theta, phi = hp.pix2ang(NSIDE, pixels)
    icrs = SkyCoord(ra=np.rad2deg(phi) * u.deg, dec=(90.0 - np.rad2deg(theta)) * u.deg)
    galactic_b = icrs.galactic.b.deg
    away_from_poles = (np.abs(galactic_b) < 60.0) & (np.abs(icrs.dec.deg) < 60.0)
    assert away_from_poles.sum() > 300

    north_galactic_pole = SkyCoord(l=0 * u.deg, b=90 * u.deg, frame="galactic").icrs
    pa_galactic_north = icrs.position_angle(north_galactic_pole).rad
    expected_chi = -np.deg2rad(GAMMA_COSMO_DEG) + pa_galactic_north

    q = np.asarray(healpix.q_maps[0])[pixels]
    u_iau = np.asarray(healpix.u_maps[0])[pixels]
    chi = 0.5 * np.arctan2(u_iau, q)
    residual_deg = np.rad2deg(np.abs(_wrap_half_turn(chi - expected_chi)))
    assert residual_deg[away_from_poles].max() < 2.0
    # The rotation conserves the polarized amplitude.
    np.testing.assert_allclose(
        np.hypot(q, u_iau)[away_from_poles], POL_AMPLITUDE_K, rtol=0.02
    )


def test_pysm3_polarized_payload_carries_canonical_icrs_frame(
    fake_pysm3_polarized: None,
) -> None:
    model = _load()
    healpix = model.healpix
    assert healpix is not None
    assert healpix.tangent_polarization_frame == TangentPolarizationFrame.canonical(
        "icrs"
    )
    assert healpix.polarization_materialization is not None
    healpix.validate_polarization_materialization(
        brightness_conversion=model.brightness_conversion
    )


def test_pysm3_scalar_payload_carries_no_frame(fake_pysm3_polarized: None) -> None:
    healpix = _load(include_polarization=False).healpix
    assert healpix is not None
    assert healpix.q_maps is None
    assert healpix.tangent_polarization_frame is None


def test_pysm3_declaration_describes_the_loader_output(
    fake_pysm3_polarized: None,
) -> None:
    """The loader output is IAU already: a COSMO declaration would flip twice."""
    model = _load()
    canonical = TangentPolarizationFrame.canonical("icrs").as_mapping()
    assert apply_tangent_polarization_declaration(model, canonical) is not None
    unchanged = apply_tangent_polarization_declaration(model, canonical)
    assert unchanged.healpix is model.healpix

    with pytest.raises(ValueError, match="would flip U a second time"):
        apply_tangent_polarization_declaration(
            model,
            {**canonical, "position_angle": "north_through_west"},
            label="sky_model.sources[0] (pysm3)",
        )
    with pytest.raises(ValueError, match="coordinate_frame is 'galactic'"):
        apply_tangent_polarization_declaration(
            model, {**canonical, "coordinate_frame": "galactic"}
        )
