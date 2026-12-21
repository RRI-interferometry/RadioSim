"""HealpixData — multi-frequency HEALPix brightness-temperature cube.

Supports dense and sparse storage (sparse drives partial-sky inputs
through the pipeline without densifying), Stokes Q/U/V maps, per-channel
unit and brightness-conversion metadata, and a ``replace()`` helper that
re-runs every pydantic validator (use it instead of
``dataclasses.replace`` to preserve invariants).
"""

from __future__ import annotations

from collections.abc import Iterable
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from pydantic import field_validator, model_validator
from pydantic.dataclasses import dataclass
from pydantic_core import ArgsKwargs
from typing_extensions import override

from ..support.backend_helpers import working_float_dtype
from ..support.healpy import lazy_healpy as hp
from ._shared import (
    FROZEN_NDARRAY_CONFIG,
    _freeze,
    arrays_equal,
    named_arguments,
    require_floating_array,
    validate_frequency_axis,
)
from .constants import (
    BrightnessConversion,
    brightness_temp_to_flux_density,
    flux_density_to_brightness_temp,
)
from .point import TangentPolarizationFrame
from .polarization_materialization import PolarizationMaterializationEvidence

if TYPE_CHECKING:
    from ._native_interchange import NativeChainEvidence

    NativeMaterialization = PolarizationMaterializationEvidence | NativeChainEvidence
else:
    NativeMaterialization = PolarizationMaterializationEvidence


_NATURAL_ORDER_CHUNK = 1 << 20

#: A duplicate check marks each value in a boolean array spanning the values
#: when that span is at most this many times the number of values; a wider
#: span is checked by sorting.
_DUPLICATE_FLAG_SPAN_FACTOR = 8


#: ``(map field, unit field, brightness-law field)`` of each Stokes parameter.
_STOKES_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("maps", "i_unit", "i_brightness_conversion"),
    ("q_maps", "q_unit", "q_brightness_conversion"),
    ("u_maps", "u_unit", "u_brightness_conversion"),
    ("v_maps", "v_unit", "v_brightness_conversion"),
)


def _intensity_to_kelvin(
    maps: np.ndarray, frequencies: np.ndarray, law: str
) -> np.ndarray:
    """``(n_freq, n_pix)`` surface brightness (Jy/sr) to kelvin under ``law``.

    Computed at ``float64``, or at the maps' own dtype when that is wider, so a
    ``float128`` map is not rounded to ``float64`` on the way in.
    """
    out = np.empty(maps.shape, dtype=maps.dtype)
    work = working_float_dtype(maps)
    for channel, freq_hz in enumerate(frequencies):
        # A solid angle of 1 sr turns the flux-density law into the Jy/sr one.
        out[channel] = flux_density_to_brightness_temp(
            maps[channel], float(freq_hz), 1.0, method=law, dtype=work
        )
    return out


def _has_duplicates(indices: np.ndarray) -> bool:
    """True when two entries of the 1-D integer array ``indices`` are equal.

    The answer is that of ``np.unique(indices).size != indices.size``. When the
    values span at most :data:`_DUPLICATE_FLAG_SPAN_FACTOR` times as many
    integers as there are values (any pixel list of an eighth of the sky or
    more), each value sets a flag in a boolean array over that span, which
    takes linear time instead of a sort; a wider span falls back to
    ``np.unique``.
    """
    n = int(indices.size)
    if n < 2:
        return False
    low = int(indices.min())
    span = int(indices.max()) - low + 1
    if span < n:
        return True  # more values than distinct integers they can take
    if span > max(_DUPLICATE_FLAG_SPAN_FACTOR * n, 1 << 16):
        return int(np.unique(indices).size) != n
    seen = np.zeros(span, dtype=np.bool_)
    seen[indices - low if low else indices] = True
    return int(np.count_nonzero(seen)) != n


def _is_natural_order(indices: np.ndarray) -> bool:
    """True when ``indices`` is ``0, 1, ..., len(indices) - 1``.

    Compared one chunk at a time, so no full-length range is built and the
    scan stops at the first chunk that differs.
    """
    n = len(indices)
    if n == 0:
        return True
    if indices[0] != 0 or indices[-1] != n - 1:
        return False
    for start in range(0, n, _NATURAL_ORDER_CHUNK):
        stop = min(start + _NATURAL_ORDER_CHUNK, n)
        if not np.array_equal(
            indices[start:stop], np.arange(start, stop, dtype=indices.dtype)
        ):
            return False
    return True


@dataclass(frozen=True, eq=False, config=FROZEN_NDARRAY_CONFIG)
class HealpixData:
    """Multi-frequency HEALPix brightness temperature maps.

    Dense maps have shape ``(n_freq, npix)`` where
    ``npix = hp.nside2npix(nside)``, column ``j`` being pixel ``j``.
    Sparse maps have shape ``(n_freq, n_stored_pix)`` with ``hpx_inds``
    giving the full-sky HEALPix indices for each stored pixel; a full-sky
    map whose ``hpx_inds`` is not in ascending order is sparse too.  The
    ``frequencies`` array provides the frequency axis in Hz.

    Pixel ordering (RING / NEST)
    ----------------------------
    ``ordering`` may be ``'ring'`` (default) or ``'nest'``.  NEST support is
    complete across the sky stack: ang2pix/pix2ang, ud_grade (regrid),
    query_disc, get_all_neighbours, region filtering, point↔HEALPix
    conversion, combine point-binning, and subtract_bright_sources all thread
    ``nest=`` / ``order_in`` / ``order_out`` from this field.  Diffuse loaders
    (GSM, PySM, etc.) remain ring-native inputs and always emit
    ``ordering='ring'``; FITS and programmatic builders accept ``ordering=``,
    and pyradiosky / skyh5 point-of-entry loads keep the file's ``hpx_order``
    (pyradiosky spells NEST ``'nested'``).

    Frequency-axis dtype policy
    ---------------------------
    ``frequencies`` is **always stored as float64**, independent of the
    flux/storage precision (which governs the brightness ``maps``). This
    matches :class:`~.point.PointSpectrum.frequencies` so a HEALPix↔point
    round-trip never changes the frequency-axis dtype. The policy is enforced
    by :func:`._shared.validate_frequency_axis` (a ``mode="before"`` field
    validator), so even a flux-dtype cast applied upstream is normalized back
    to float64 here.

    Brightness units
    ----------------
    A map whose unit is ``"Jy/sr"`` is converted to kelvin at construction,
    however the arguments are passed, with the law its
    ``*_brightness_conversion`` field names (Rayleigh-Jeans when
    ``i_brightness_conversion`` is ``None``, which is then recorded as
    ``"rayleigh-jeans"``). Such a map is an intensity, so the sky it describes
    does not depend on the law: a :class:`~.model.SkyModel` that reads its
    kelvin with another law holds the temperature of the same intensity under
    that law. A map given in ``"K"`` is read with the model's law as it stands.

    Brightness-map dtype policy
    ---------------------------
    ``maps`` and optional ``q_maps`` / ``u_maps`` / ``v_maps`` must use a
    floating dtype (``float32`` or ``float64``). Integer, complex, and object
    arrays are rejected at construction via
    :func:`._shared.require_floating_array`, matching the core point-source
    column contract in :class:`~.point.PointSourceData`.

    Attached evidence requires the caller to exclude mutation or rebinding
    through every payload, frequency-axis and pixel-ID alias for the entire
    construction, replacement or validating operation: old-record validation,
    normalization, all scans/hashes and publication. Frozen fields, read-only
    flags and ``model.replace()`` may share backing storage; they establish
    neither exclusive ownership nor a coherent concurrent snapshot. Detection
    of later sequential staleness is a separate guarantee.
    """

    maps: np.ndarray  # Stokes I, shape (n_freq, npix), in Kelvin
    nside: int
    frequencies: np.ndarray  # shape (n_freq,), in Hz, always float64
    coordinate_frame: str = "icrs"
    # HEALPix pixel ordering. NEST is fully supported: all sky ops thread
    # nest= / order_in/out through ang2pix, regrid, combine, subtract, and
    # point↔HEALPix conversion. Diffuse loaders remain ring-native inputs.
    ordering: str = "ring"
    hpx_inds: np.ndarray | None = None

    q_maps: np.ndarray | None = None
    u_maps: np.ndarray | None = None
    v_maps: np.ndarray | None = None

    i_unit: str = "K"
    q_unit: str = "K"
    u_unit: str = "K"
    v_unit: str = "K"
    i_brightness_conversion: str | None = None
    q_brightness_conversion: str = "rayleigh-jeans"
    u_brightness_conversion: str = "rayleigh-jeans"
    v_brightness_conversion: str = "rayleigh-jeans"

    #: Names of the maps that were given in ``Jy/sr``. Set by the constructor and
    #: kept by :meth:`replace`; such a map stays the same intensity when the
    #: model reads its kelvin with another law (:meth:`with_brightness_laws`).
    intensity_maps: tuple[str, ...] = ()

    #: Canonical frame joined to the attached evidence; no implicit declaration.
    tangent_polarization_frame: TangentPolarizationFrame | None = None
    #: Actual stored-value evidence, validated after constructor normalization.
    polarization_materialization: NativeMaterialization | None = None

    @field_validator("tangent_polarization_frame", mode="plain")
    @classmethod
    def _preserve_tangent_frame(cls, value: object) -> TangentPolarizationFrame | None:
        if value is not None and type(value) is not TangentPolarizationFrame:
            raise ValueError("native tangent frame requires the typed frame")
        return value

    @field_validator("polarization_materialization", mode="plain")
    @classmethod
    def _preserve_materialization(cls, value: object) -> NativeMaterialization | None:
        if value is None:
            return None
        if type(value) is PolarizationMaterializationEvidence:
            return value
        from ._native_interchange import NativeChainEvidence as ChainEvidence

        if type(value) is ChainEvidence:
            return value
        raise ValueError("native materialization requires typed evidence")

    def validate_polarization_materialization(
        self, *, brightness_conversion: BrightnessConversion | None = None
    ) -> None:
        """Validate attached identity or depth-1 sorted-child evidence.

        The caller must exclude mutation/rebinding through every payload,
        frequency-axis and pixel-ID alias for the full validation interval,
        including all scans and hashes. The same obligation covers implicit
        constructor/replacement validation through old-record checks,
        normalization and publication. Read-only flags and model replacement
        may share storage; no exclusive or coherent concurrent snapshot is
        established. Later sequential stale checks do not supply this exclusion.

        Parameters
        ----------
        brightness_conversion : BrightnessConversion, optional
            Enclosing model context, when known; otherwise the retained context.

        Raises
        ------
        ValueError
            If evidence is stale, its context differs, or a frame lacks evidence.
            Unbound owners without a frame remain unbound.
        """
        evidence = self.polarization_materialization
        if evidence is None:
            if self.tangent_polarization_frame is not None:
                raise ValueError(
                    "native tangent frame requires materialization evidence"
                )
            return
        from ._native_interchange import require_native_materialization

        require_native_materialization(
            self,
            brightness_conversion=(
                evidence.brightness_conversion
                if brightness_conversion is None
                else brightness_conversion
            ),
            expected=evidence,
        )

    @field_validator("nside", mode="before")
    @classmethod
    def _validate_nside(cls, value: object) -> int:
        n = int(value)  # type: ignore[arg-type]
        # nest=True enforces power-of-two, the standard HEALPix constraint and a
        # hard requirement now that NESTED ordering is supported.
        if not hp.isnsideok(n, nest=True):
            raise ValueError(
                f"HealpixData.nside must be a valid HEALPix NSIDE (power of 2), "
                f"got {value!r}."
            )
        return n

    @field_validator("frequencies", mode="before")
    @classmethod
    def _validate_frequencies(cls, value: object) -> np.ndarray:
        # Finite + positive, but not strictly-ascending: HEALPix cubes can be
        # assembled from out-of-order multi-file inputs and the channel order is
        # carried verbatim alongside the maps.
        return validate_frequency_axis(
            value, label="HealpixData.frequencies", ascending=False
        )

    @field_validator("coordinate_frame", mode="before")
    @classmethod
    def _validate_coordinate_frame(cls, value: object) -> str:
        frame = str(value).lower()
        if frame not in {"icrs", "galactic"}:
            raise ValueError(
                "HealpixData.coordinate_frame must be 'icrs' or 'galactic', "
                f"got {value!r}."
            )
        return frame

    @field_validator("ordering", mode="before")
    @classmethod
    def _validate_ordering(cls, value: object) -> str:
        ordering = str(value).lower()
        if ordering not in {"ring", "nest"}:
            raise ValueError(
                f"HealpixData.ordering must be 'ring' or 'nest', got {value!r}."
            )
        return ordering

    @field_validator("hpx_inds", mode="before")
    @classmethod
    def _coerce_hpx_inds(cls, value: object) -> np.ndarray | None:
        if value is None:
            return None
        hpx_inds = np.asarray(value)
        if hpx_inds.ndim != 1:
            raise ValueError(
                f"HealpixData: hpx_inds must be 1-D, got shape {hpx_inds.shape}"
            )
        hpx_inds = hpx_inds.astype(np.int64, copy=False)
        # Reject duplicates: indices align positionally with the columns of
        # ``maps``, so a duplicate would make ``to_dense()`` last-write-wins and
        # silently drop a stored pixel's flux. (Do NOT np.unique() — that would
        # desync indices from maps; an error is the correct contract.)
        if _has_duplicates(hpx_inds):
            raise ValueError(
                "HealpixData: hpx_inds must be unique (each stored pixel maps to "
                "a distinct full-sky HEALPix index); got duplicates."
            )
        return hpx_inds

    #: Brightness units accepted on input. ``"Jy/sr"`` maps are converted to
    #: Kelvin at construction (see :meth:`_normalize_units_to_kelvin`) so that
    #: stored maps are always brightness temperature — the unit field is
    #: load-bearing: it drives that conversion rather than being ignored.
    ALLOWED_UNITS: tuple[str, ...] = ("K", "Jy/sr")

    @model_validator(mode="before")
    @classmethod
    def _normalize_units_to_kelvin(cls, values: object) -> object:
        """Convert any ``Jy/sr`` Stokes map to Kelvin before construction.

        Runs before the field validators, so by the time ``_validate_unit``
        and the shape checks see the data, every map is in Kelvin and every
        unit is ``"K"``.  Positional and keyword arguments are treated alike.
        A map whose shape does not match the frequency axis, or whose axis or
        law is invalid, is left as it is: the validator of that field raises.
        """
        kwargs = named_arguments(cls, values)
        if kwargs is None:
            return values
        intensities = {
            map_key
            for map_key, unit_key, _ in _STOKES_FIELDS
            if kwargs.get(map_key) is not None and str(kwargs.get(unit_key)) == "Jy/sr"
        }
        if not intensities or kwargs.get("frequencies") is None:
            return values
        freqs = np.asarray(kwargs["frequencies"], dtype=np.float64)
        if freqs.ndim != 1 or not np.all(np.isfinite(freqs) & (freqs > 0)):
            return values

        for map_key, unit_key, law_key in _STOKES_FIELDS:
            if map_key not in intensities:
                continue
            arr = np.asarray(kwargs[map_key])
            if arr.ndim != 2 or arr.shape[0] != freqs.size:
                continue
            law = BrightnessConversion(
                kwargs.get(law_key) or BrightnessConversion.RAYLEIGH_JEANS
            ).value
            kwargs[map_key] = _intensity_to_kelvin(arr, freqs, law)
            kwargs[unit_key] = "K"
            kwargs[law_key] = law
            kwargs["intensity_maps"] = (
                *(n for n in kwargs.get("intensity_maps") or () if n != map_key),
                map_key,
            )
        return kwargs if isinstance(values, dict) else ArgsKwargs((), kwargs)

    @field_validator("intensity_maps", mode="before")
    @classmethod
    def _validate_intensity_maps(cls, value: object) -> tuple[str, ...]:
        names = tuple(cast("Iterable[str]", value)) if value is not None else ()
        known = tuple(map_key for map_key, _, _ in _STOKES_FIELDS)
        if not set(names) <= set(known):
            raise ValueError(
                f"HealpixData.intensity_maps may name only {known}, got {names!r}."
            )
        return names

    @field_validator("i_unit", "q_unit", "u_unit", "v_unit", mode="before")
    @classmethod
    def _validate_unit(cls, value: object) -> str:
        unit = str(value) if value is not None else ""
        if not unit:
            raise ValueError("HealpixData: unit must be a non-empty string.")
        if unit not in cls.ALLOWED_UNITS:
            raise ValueError(
                f"HealpixData: unit must be one of {cls.ALLOWED_UNITS}, got "
                f"{unit!r}. (Jy/sr maps are converted to Kelvin at construction.)"
            )
        return unit

    @model_validator(mode="after")
    def _validate_shapes(self) -> HealpixData:
        require_floating_array(self.maps, label="HealpixData.maps")
        for name in ("q_maps", "u_maps", "v_maps"):
            require_floating_array(getattr(self, name), label=f"HealpixData.{name}")
        if self.maps.ndim != 2:
            raise ValueError(
                f"HealpixData: maps must be 2-D (n_freq, npix), "
                f"got shape {self.maps.shape}"
            )
        n_freq = self.maps.shape[0]
        if len(self.frequencies) != n_freq:
            raise ValueError(
                f"HealpixData: frequencies has {len(self.frequencies)} entries "
                f"but maps has {n_freq} frequency channels."
            )

        expected_npix = hp.nside2npix(self.nside)
        if self.hpx_inds is not None:
            if len(self.hpx_inds) != self.maps.shape[1]:
                raise ValueError(
                    "HealpixData: hpx_inds length must match the number of "
                    f"stored pixels ({len(self.hpx_inds)} != "
                    f"{self.maps.shape[1]})."
                )
            if self.hpx_inds.size and (
                np.any(self.hpx_inds < 0) or np.any(self.hpx_inds >= expected_npix)
            ):
                raise ValueError(
                    f"HealpixData: hpx_inds must be in [0, {expected_npix}); "
                    f"got min={int(np.min(self.hpx_inds))}, "
                    f"max={int(np.max(self.hpx_inds))}."
                )
        elif self.maps.shape[1] != expected_npix:
            raise ValueError(
                f"HealpixData: maps has {self.maps.shape[1]} pixels per map, "
                f"expected {expected_npix} for nside={self.nside}"
            )

        for name, arr in [
            ("q_maps", self.q_maps),
            ("u_maps", self.u_maps),
            ("v_maps", self.v_maps),
        ]:
            if arr is not None and arr.shape != self.maps.shape:
                raise ValueError(
                    f"HealpixData: {name} shape {arr.shape} does not match "
                    f"maps shape {self.maps.shape}"
                )

        # Lock every stored buffer read-only — enforces the copy-on-write
        # contract (see _shared._freeze).
        for arr in (
            self.maps,
            self.frequencies,
            self.hpx_inds,
            self.q_maps,
            self.u_maps,
            self.v_maps,
        ):
            _ = _freeze(arr)
        self.validate_polarization_materialization()
        # Decided once, here, so that the instance's state (and its pickle or
        # copy) does not depend on whether ``is_sparse`` has been read.
        object.__setattr__(self, "_is_sparse", self._compute_is_sparse())
        return self

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Pickles and copies carry the stored answer. One written before the
        # answer was stored (fix 32's 8c09e0f and baead7b) gets it here, from
        # the same arrays, so that every instance has it.
        self.__dict__.update(state)
        if "_is_sparse" not in state:
            object.__setattr__(self, "_is_sparse", self._compute_is_sparse())

    def _compute_is_sparse(self) -> bool:
        if self.hpx_inds is None:
            return False
        if len(self.hpx_inds) < self.full_n_pixels:
            return True
        return not _is_natural_order(self.hpx_inds)

    @property
    def is_nested(self) -> bool:
        """True when pixels are stored in NESTED ordering (else RING)."""
        return self.ordering == "nest"

    @property
    def n_frequencies(self) -> int:
        """Number of frequency channels."""
        return len(self.frequencies)

    @property
    def n_pixels(self) -> int:
        """Number of stored HEALPix pixels per map."""
        return self.maps.shape[1]

    @property
    def full_n_pixels(self) -> int:
        """Number of pixels in the full HEALPix grid for ``nside``."""
        return hp.nside2npix(self.nside)

    @property
    def pixel_solid_angle(self) -> float:
        """Solid angle per pixel in steradians."""
        from ..support.healpix_geometry import pixel_solid_angle

        return pixel_solid_angle(self.nside)

    @property
    def is_sparse(self) -> bool:
        """True when a stored column is not the pixel of the same number.

        That is the case for a subset of the HEALPix pixels, and for all of
        them in another order: a column then belongs to the pixel ``hpx_inds``
        names, so the maps cannot be used as a full-sky array until
        :meth:`to_dense` has placed them. All pixels in their natural order
        are dense, whether or not ``hpx_inds`` states that order.

        The answer is decided when the instance is built and kept: the
        instance is frozen and its ``hpx_inds`` is read-only.
        """
        return bool(self.__dict__["_is_sparse"])

    @property
    def pixel_indices(self) -> np.ndarray:
        """Return the HEALPix indices corresponding to stored pixels."""
        if self.hpx_inds is None:
            return np.arange(self.full_n_pixels, dtype=np.int64)
        return self.hpx_inds

    @property
    def has_polarization(self) -> bool:
        """True if any Stokes Q/U/V maps are populated."""
        return any(m is not None for m in (self.q_maps, self.u_maps, self.v_maps))

    @property
    def pixel_coords(self) -> Any:
        """:class:`astropy.coordinates.SkyCoord` of the stored pixel centres.

        Returned in the stored ``coordinate_frame`` (ICRS or Galactic).
        For dense maps this is the full HEALPix grid; for sparse maps it
        is only the retained pixels.
        """
        SkyCoord: Any = import_module("astropy.coordinates").SkyCoord

        theta, phi = hp.pix2ang(self.nside, self.pixel_indices, nest=self.is_nested)
        lat_rad = np.pi / 2 - theta
        if self.coordinate_frame == "galactic":
            return SkyCoord(l=phi, b=lat_rad, unit="rad", frame="galactic")
        return SkyCoord(ra=phi, dec=lat_rad, unit="rad", frame="icrs")

    def resolve_frequency_index(
        self, frequency: float, *, tolerance_hz: float | None = None
    ) -> int:
        """Return the index of the channel that *is* ``frequency`` (Hz).

        The D10 frequency-match rule: a channel within ``tolerance_hz``
        (absolute; :data:`~radiosim.core.sky.support.frequencies.FREQUENCY_MATCH_TOLERANCE_HZ`,
        1 Hz, when omitted) matches, the nearest one winning. There is no
        nearest-channel fallback: a frequency between channels or outside the
        cube raises
        :class:`~radiosim.core.sky.support.frequencies.OffGridFrequencyError`.
        """
        # Lazy import keeps the container module a leaf.
        from ..support.frequencies import (
            FREQUENCY_MATCH_TOLERANCE_HZ,
            match_channel_index,
        )

        return match_channel_index(
            self.frequencies,
            frequency,
            tolerance_hz=(
                FREQUENCY_MATCH_TOLERANCE_HZ if tolerance_hz is None else tolerance_hz
            ),
            label="HEALPix cube",
        )

    def get_map_at_frequency(self, frequency: float) -> np.ndarray:
        """Return the Stokes-I map of the channel that is ``frequency``."""
        return self.maps[self.resolve_frequency_index(frequency)]

    def get_multifreq_maps(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(maps, frequencies)`` for the Stokes-I cube.

        Read :attr:`nside` directly when needed.
        """
        return self.maps, self.frequencies

    def get_stokes_maps_at_frequency(
        self, frequency: float
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Return ``(I, Q, U, V)`` maps of the channel that is ``frequency``."""
        idx = self.resolve_frequency_index(frequency)
        i_map = self.maps[idx]
        q_map = self.q_maps[idx] if self.q_maps is not None else None
        u_map = self.u_maps[idx] if self.u_maps is not None else None
        v_map = self.v_maps[idx] if self.v_maps is not None else None
        return i_map, q_map, u_map, v_map

    def get_multifreq_stokes_maps(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray,
    ]:
        """Return ``(I_maps, Q_maps, U_maps, V_maps, frequencies)``.

        Read :attr:`nside` directly when needed.
        """
        return self.maps, self.q_maps, self.u_maps, self.v_maps, self.frequencies

    def iter_frequency_maps(self):
        """Yield ``(freq_hz, I_map, Q_map, U_map, V_map)`` per channel.

        Useful for memory-efficient processing when the full
        ``(n_freq, npix)`` cube is not needed at once.
        """
        for i, freq in enumerate(self.frequencies):
            s_q = self.q_maps[i] if self.q_maps is not None else None
            s_u = self.u_maps[i] if self.u_maps is not None else None
            s_v = self.v_maps[i] if self.v_maps is not None else None
            yield float(freq), self.maps[i], s_q, s_u, s_v

    def require_dense(self, operation: str) -> HealpixData:
        """Return ``self`` if dense, otherwise raise ``ValueError``.

        Sparse ``HealpixData`` is the canonical form for partial-sky inputs
        and propagates losslessly through load → combine → simulate.
        Operations that genuinely need a full-sky array (plotting, harmonic
        regridding, lightcurves, observability projections, bright-source
        subtraction) call this helper to surface a single, predictable
        error message rather than silently densifying — densification can
        balloon memory by orders of magnitude and should be the user's
        explicit choice.
        """
        self.validate_polarization_materialization()
        if not self.is_sparse:
            return self
        order = (
            "" if self.n_pixels < self.full_n_pixels else ", not in their natural order"
        )
        raise ValueError(
            f"{operation} requires a dense HEALPix cube; the input has "
            f"{self.n_pixels}/{self.full_n_pixels} pixels stored{order}. "
            "Call sky.to_dense() first to opt in to densification."
        )

    def to_dense(self, fill: float = 0.0) -> HealpixData:
        """Return a dense copy with full-sky arrays.

        Every stored column is placed at the pixel ``hpx_inds`` names. Pixels
        not present in the sparse ``hpx_inds`` are set to ``fill``
        (cast to each Stokes map's dtype). The same ``fill`` is applied to
        every Stokes map (I and any Q/U/V).

        Partial-sky fill semantics
        --------------------------
        The default ``fill=0.0`` is **indistinguishable from a measured
        zero**, so monopole / power-spectrum statistics computed over a
        densified partial-sky map include the un-observed region as zero —
        mask or weight by the original footprint when that matters.

        Pass ``fill=np.nan`` to make the un-observed region explicit: NaN
        pixels are then distinguishable from measured zeros and propagate
        through ``np.nanmean`` / ``np.nansum`` style reductions instead of
        silently biasing them toward zero. (NaN requires a floating-point map
        dtype, which brightness-temperature maps always are.)

        A dense input has no un-observed pixels, so ``fill`` is irrelevant and
        ``self`` is returned unchanged.

        A map with attached native polarization evidence (one reloaded with
        ``load_skyh5``, for example) is densified without it: the evidence
        certifies the stored pixels, and the dense map is new data. Use
        :meth:`radiosim.core.sky.SkyModel.to_dense` to densify a model, which
        issues the evidence again for the dense map.
        """
        self.validate_polarization_materialization()
        if not self.is_sparse:
            return self

        dense_shape = (self.n_frequencies, self.full_n_pixels)

        def _dense_copy(arr: np.ndarray | None) -> np.ndarray | None:
            if arr is None:
                return None
            dense_arr = np.full(dense_shape, fill, dtype=arr.dtype)
            dense_arr[:, self.hpx_inds] = arr
            return dense_arr

        fields = {name: getattr(self, name) for name in self._REPLACE_FIELDS}
        fields.update(
            maps=_dense_copy(self.maps),
            hpx_inds=None,
            q_maps=_dense_copy(self.q_maps),
            u_maps=_dense_copy(self.u_maps),
            v_maps=_dense_copy(self.v_maps),
            # New data: ``replace`` would keep evidence that no longer fits it.
            tangent_polarization_frame=None,
            polarization_materialization=None,
        )
        return HealpixData(**fields)

    def reordered(self, target_ordering: str) -> HealpixData:
        """Return a copy with maps converted to ``target_ordering``.

        Uses ``healpy.reorder`` to convert between RING and NESTED pixel
        ordering, updating every Stokes map and the ``ordering`` field.
        Requires a dense cube (reordering only makes sense full-sky); call
        :meth:`to_dense` first for sparse inputs.  Returns ``self`` unchanged
        when already in the requested ordering.
        """
        self.validate_polarization_materialization()
        target = str(target_ordering).lower()
        if target not in {"ring", "nest"}:
            raise ValueError(
                f"target_ordering must be 'ring' or 'nest', got {target_ordering!r}."
            )
        if target == self.ordering:
            return self
        _ = self.require_dense("reordered")
        r2n = target == "nest"

        def _re(arr: np.ndarray | None) -> np.ndarray | None:
            if arr is None:
                return None
            return np.stack(
                [hp.reorder(row, r2n=r2n, n2r=not r2n) for row in arr], axis=0
            )

        return self.replace(
            maps=_re(self.maps),
            q_maps=_re(self.q_maps),
            u_maps=_re(self.u_maps),
            v_maps=_re(self.v_maps),
            ordering=target,
        )

    def _validate_full_grid_mask(self, healpix_mask: np.ndarray) -> np.ndarray:
        """Coerce and shape-check a boolean mask defined on the full HEALPix grid."""
        healpix_mask = np.asarray(healpix_mask, dtype=bool)
        if len(healpix_mask) != self.full_n_pixels:
            raise ValueError(
                "HealpixData mask length must match the full HEALPix grid "
                f"({len(healpix_mask)} != {self.full_n_pixels})."
            )
        return healpix_mask

    def cropped_to_mask(self, healpix_mask: np.ndarray) -> HealpixData:
        """Return a new sparse :class:`HealpixData` keeping only mask=True pixels.

        Works for both sparse and dense input. The result is always sparse:
        ``hpx_inds`` is set to the indices of mask=True pixels intersected
        with currently-stored pixels, and the ``maps`` arrays are sliced
        accordingly.

        For a fully-dense input where every mask=True pixel is stored, the
        result drops to ``maps.shape == (n_freq, mask.sum())`` with
        matching ``hpx_inds``.
        """
        self.validate_polarization_materialization()
        healpix_mask = self._validate_full_grid_mask(healpix_mask)

        hpx_inds = self.hpx_inds
        if self.is_sparse and hpx_inds is not None:
            keep = healpix_mask[hpx_inds]
            if np.all(keep):
                return self
            new_inds = hpx_inds[keep]
        else:
            keep = healpix_mask
            new_inds = np.flatnonzero(keep).astype(np.int64, copy=False)

        new_maps = self.maps[:, keep]
        new_q = self.q_maps[:, keep] if self.q_maps is not None else None
        new_u = self.u_maps[:, keep] if self.u_maps is not None else None
        new_v = self.v_maps[:, keep] if self.v_maps is not None else None

        return self.replace(
            maps=new_maps,
            hpx_inds=new_inds,
            q_maps=new_q,
            u_maps=new_u,
            v_maps=new_v,
        )

    def zero_outside_mask(self, healpix_mask: np.ndarray) -> HealpixData:
        """Return a new dense :class:`HealpixData` with mask=False pixels zeroed.

        Requires a dense input (call :meth:`to_dense` first if sparse —
        zero-filling a sparse cube would force materialization of every
        un-stored pixel and balloon memory).  Shape is preserved.
        """
        _ = self.require_dense("zero_outside_mask")
        self.validate_polarization_materialization()
        healpix_mask = self._validate_full_grid_mask(healpix_mask)

        if np.all(healpix_mask):
            return self

        inv_mask = ~healpix_mask
        new_maps = self.maps.copy()
        new_maps[:, inv_mask] = 0.0

        new_q = None
        new_u = None
        new_v = None
        if self.q_maps is not None:
            new_q = self.q_maps.copy()
            new_q[:, inv_mask] = 0.0
        if self.u_maps is not None:
            new_u = self.u_maps.copy()
            new_u[:, inv_mask] = 0.0
        if self.v_maps is not None:
            new_v = self.v_maps.copy()
            new_v[:, inv_mask] = 0.0

        return self.replace(
            maps=new_maps,
            q_maps=new_q,
            u_maps=new_u,
            v_maps=new_v,
        )

    _REPLACE_FIELDS: tuple[str, ...] = (
        "maps",
        "nside",
        "frequencies",
        "coordinate_frame",
        "ordering",
        "hpx_inds",
        "q_maps",
        "u_maps",
        "v_maps",
        "i_unit",
        "q_unit",
        "u_unit",
        "v_unit",
        "i_brightness_conversion",
        "q_brightness_conversion",
        "u_brightness_conversion",
        "v_brightness_conversion",
        "intensity_maps",
        "tangent_polarization_frame",
        "polarization_materialization",
    )

    def with_brightness_laws(self, i_law: str, polarization_law: str) -> HealpixData:
        """Hold every map given in ``Jy/sr`` in the kelvin of the stated laws.

        ``i_law`` applies to Stokes I and ``polarization_law`` to Q, U and V.
        Only maps named in :attr:`intensity_maps` change: each goes from its
        own law's kelvin to the intensity and to the new law's kelvin, so the
        sky stays what was given. Maps given in kelvin keep their values; which
        law they are in is for the model to state. A Planck target needs a
        strictly positive intensity in every pixel and raises ``ValueError``
        otherwise.
        """
        changes: dict[str, Any] = {}
        for map_key, _, law_key in _STOKES_FIELDS:
            arr = getattr(self, map_key)
            if map_key not in self.intensity_maps or arr is None:
                continue
            held = BrightnessConversion(getattr(self, law_key)).value
            law = i_law if map_key == "maps" else polarization_law
            law = BrightnessConversion(law).value
            if held == law:
                continue
            out = np.empty(arr.shape, dtype=arr.dtype)
            for channel, freq_hz in enumerate(self.frequencies):
                intensity = brightness_temp_to_flux_density(
                    arr[channel], float(freq_hz), 1.0, method=held
                )
                out[channel] = flux_density_to_brightness_temp(
                    intensity, float(freq_hz), 1.0, method=law
                )
            changes[map_key] = out
            changes[law_key] = law
        return self.replace(**changes) if changes else self

    def replace(self, **changes: Any) -> HealpixData:
        """Return a new ``HealpixData`` with the given fields replaced.

        Always use this instead of ``dataclasses.replace`` — direct calls
        bypass the pydantic field validators that enforce shape, ordering,
        coordinate-frame, and ``hpx_inds`` invariants.

        Unknown field names raise :class:`TypeError`.

        With attached evidence, the caller excludes mutation/rebinding through
        all payload/axis/ID aliases from old validation through reconstruction,
        scans/hashes and publication. Read-only flags do not make shared storage
        exclusive or provide a coherent concurrent snapshot.
        """
        unknown = set(changes) - set(self._REPLACE_FIELDS)
        if unknown:
            raise TypeError(
                f"HealpixData.replace() received unsupported fields: {sorted(unknown)}"
            )
        self.validate_polarization_materialization()
        if (
            self.polarization_materialization is not None
            and changes.get(
                "polarization_materialization", self.polarization_materialization
            )
            is not self.polarization_materialization
        ):
            raise ValueError("replace cannot drop or reissue native materialization")
        data = {name: getattr(self, name) for name in self._REPLACE_FIELDS}
        data.update(changes)
        return HealpixData(**data)

    __hash__ = None  # type: ignore[assignment]

    _ARRAY_FIELDS: tuple[str, ...] = (
        "maps",
        "frequencies",
        "hpx_inds",
        "q_maps",
        "u_maps",
        "v_maps",
    )
    _SCALAR_FIELDS: tuple[str, ...] = (
        "nside",
        "coordinate_frame",
        "ordering",
        "i_unit",
        "q_unit",
        "u_unit",
        "v_unit",
        "i_brightness_conversion",
        "q_brightness_conversion",
        "u_brightness_conversion",
        "v_brightness_conversion",
        "tangent_polarization_frame",
        "polarization_materialization",
    )

    def _compare(
        self, other: HealpixData, *, close: bool, rtol: float, atol: float
    ) -> bool:
        for name in self._SCALAR_FIELDS:
            if getattr(self, name) != getattr(other, name):
                return False
        for name in self._ARRAY_FIELDS:
            if not arrays_equal(
                getattr(self, name),
                getattr(other, name),
                close=close,
                rtol=rtol,
                atol=atol,
            ):
                return False
        return True

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HealpixData):
            return NotImplemented
        return self._compare(other, close=False, rtol=0.0, atol=0.0)

    def is_close(
        self, other: HealpixData, *, rtol: float = 1e-7, atol: float = 0.0
    ) -> bool:
        if not isinstance(other, HealpixData):
            return False
        return self._compare(other, close=True, rtol=rtol, atol=atol)
