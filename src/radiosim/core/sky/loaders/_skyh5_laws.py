"""Temperature laws and empty Stokes rows of a loaded skyh5 HEALPix cube.

Shared by ``pyradiosky_file`` and ``skyh5_multifile``. Two separate inputs
decide what happens to the stored kelvin:

``file_temperature_law`` -- how the *file's* kelvin are read:

* ``"rayleigh_jeans"`` (when not written): Rayleigh-Jeans brightness
  temperature, as pyradiosky defines a skyh5 file's kelvin.
* ``"thermodynamic"``: Stokes I is a Planck (thermodynamic) temperature,
  ``I = B_nu(T)``; it is converted to the Rayleigh-Jeans temperature of the
  same intensity (``T > 0`` required). Q, U and V stay Rayleigh-Jeans.
* ``"k_cmb"``: all four Stokes parameters are linearised CMB-anisotropy
  temperatures about ``cmb_temperature_k`` (required, never assumed); each is
  multiplied by ``g(nu) = x^2 e^x / (e^x - 1)^2``, ``x = h nu / (k T_0)``.
  The map is a fluctuation: the CMB monopole is not added.

A file carrying RadioSim's ``radiosim_skyh5_conventions`` record already holds
Rayleigh-Jeans kelvin, so a law other than ``rayleigh_jeans`` is refused on it
(the conversion would be applied twice), as it is on a ``Jy/sr`` file (a
surface brightness has no temperature law).

``brightness_conversion`` -- the Stokes-I label the map is *held* under:
``"planck"`` holds Stokes I as the Planck temperature of the same intensity
(``T > 0`` required). It never reinterprets the stored numbers, so a global
``planck`` does nothing wrong to a skyh5 source.

Q, U and V rows that are exactly zero in every channel and pixel are dropped:
Q and U together when both are, V on its own.
"""

from __future__ import annotations

from typing import Literal, cast

import numpy as np

from ..support.temperature_laws import (
    cmb_rayleigh_jeans_per_kelvin,
    planck_to_rayleigh_jeans_temperature,
    rayleigh_jeans_to_planck_temperature,
)

FileTemperatureLaw = Literal["rayleigh_jeans", "thermodynamic", "k_cmb"]
FILE_TEMPERATURE_LAWS: tuple[str, ...] = ("rayleigh_jeans", "thermodynamic", "k_cmb")
_LABELS = ("rayleigh-jeans", "planck")


def resolve_file_law(
    file_temperature_law: str,
    cmb_temperature_k: float | None,
    brightness_conversion: str,
    *,
    source: str,
) -> tuple[FileTemperatureLaw, float | None, str]:
    """Validate the two inputs and return them in canonical form.

    Raises
    ------
    ValueError
        If a value is not one of the accepted ones, if ``cmb_temperature_k``
        is missing for ``k_cmb`` or given for another law, or is not a finite
        positive temperature.
    """
    if file_temperature_law not in FILE_TEMPERATURE_LAWS:
        raise ValueError(
            f"{source}: file_temperature_law must be one of "
            f"{FILE_TEMPERATURE_LAWS}, got {file_temperature_law!r}."
        )
    label = str(getattr(brightness_conversion, "value", brightness_conversion))
    if label not in _LABELS:
        raise ValueError(
            f"{source}: brightness_conversion must be one of {_LABELS}, got "
            f"{brightness_conversion!r}."
        )
    if file_temperature_law == "k_cmb":
        if cmb_temperature_k is None:
            raise ValueError(
                f"{source}: file_temperature_law='k_cmb' requires "
                "cmb_temperature_k, the CMB temperature in K the file's "
                "anisotropy kelvin are linearised about (for example 2.7255, "
                "Fixsen 2009). It is never assumed."
            )
        t0 = float(cmb_temperature_k)
        if not np.isfinite(t0) or t0 <= 0:
            raise ValueError(
                f"{source}: cmb_temperature_k must be a finite temperature "
                f"> 0 K, got {cmb_temperature_k!r}."
            )
        return "k_cmb", t0, label
    if cmb_temperature_k is not None:
        raise ValueError(
            f"{source}: cmb_temperature_k is used only with "
            "file_temperature_law='k_cmb'; this source states "
            f"file_temperature_law={file_temperature_law!r}."
        )
    return cast(FileTemperatureLaw, file_temperature_law), None, label


def refuse_law_on_rayleigh_jeans_file(
    file_temperature_law: FileTemperatureLaw,
    *,
    radiosim_record: bool,
    surface_brightness: bool,
    source: str,
) -> None:
    """Refuse a non-Rayleigh-Jeans law where the stored values cannot carry it."""
    if file_temperature_law == "rayleigh_jeans":
        return
    if radiosim_record:
        raise ValueError(
            f"{source} was written by RadioSim's save_skyh5 (it carries the "
            "radiosim_skyh5_conventions record), so its kelvin are already "
            "Rayleigh-Jeans; file_temperature_law="
            f"{file_temperature_law!r} would convert them a second time. Omit "
            "file_temperature_law for this file."
        )
    if surface_brightness:
        raise ValueError(
            f"{source} stores a surface brightness (Jy/sr), which has no "
            f"temperature law; file_temperature_law={file_temperature_law!r} "
            "applies only to a file that stores kelvin."
        )


def apply_file_laws(
    stokes_k: np.ndarray,
    freq_hz: np.ndarray,
    *,
    file_temperature_law: FileTemperatureLaw,
    cmb_temperature_k: float | None,
    brightness_conversion: str,
    source: str,
) -> np.ndarray:
    """Convert a ``(4, n_freq, n_comp)`` stored-kelvin cube to the held form.

    The result is float64. Stokes I ends in ``brightness_conversion``'s law;
    Q, U and V end Rayleigh-Jeans.
    """
    cube = np.array(stokes_k, dtype=np.float64, copy=True)
    freqs = np.asarray(freq_hz, dtype=np.float64)
    if cube.ndim != 3 or cube.shape[0] != 4 or cube.shape[1] != freqs.size:
        raise ValueError(
            f"{source}: expected a (4, {freqs.size}, Ncomponents) Stokes cube, "
            f"got {cube.shape}."
        )
    planck = brightness_conversion == "planck"
    if file_temperature_law == "k_cmb":
        assert cmb_temperature_k is not None
        factor = cmb_rayleigh_jeans_per_kelvin(freqs, cmb_temperature_k)
        cube *= factor[np.newaxis, :, np.newaxis]
    if file_temperature_law == "thermodynamic":
        if not planck:
            cube[0] = planck_to_rayleigh_jeans_temperature(
                cube[0],
                freqs,
                context=f"{source} (file_temperature_law='thermodynamic'), Stokes I",
            )
        # Held as Planck: the file's thermodynamic temperatures are already
        # the Planck temperatures of their intensity; nothing to convert.
        return cube
    if planck:
        cube[0] = rayleigh_jeans_to_planck_temperature(
            cube[0],
            freqs,
            context=f"{source} (brightness_conversion='planck'), Stokes I",
        )
    return cube


def nonzero_polarization(stokes: np.ndarray) -> tuple[bool, bool]:
    """Return ``(keep_q_and_u, keep_v)`` for a ``(4, ...)`` Stokes array.

    A row is dropped only when every value is exactly zero; NaN counts as
    nonzero, so it is kept and reaches the container's own checks.
    """
    keep_qu = bool(np.any(stokes[1] != 0)) or bool(np.any(stokes[2] != 0))
    keep_v = bool(np.any(stokes[3] != 0))
    return keep_qu, keep_v
