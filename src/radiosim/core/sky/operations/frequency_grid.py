"""Frequency grids of sampled spectra and cubes (owner decision D10).

Two operations, kept apart on purpose:

* :func:`conform_sky_frequencies` is the strict match. Every requested
  frequency must *be* a sample of each sampled spectrum (a point
  :class:`~radiosim.core.sky.containers.point.PointSpectrum`) and each HEALPix
  cube, within one absolute tolerance (1 Hz by default); the matching samples
  are kept, relabelled with the requested frequencies, and every other sample
  is dropped. A request between samples or outside the band raises
  :class:`~radiosim.core.sky.support.frequencies.OffGridFrequencyError`.
* :func:`resample_sky_frequencies` is the explicit frequency-resampling
  operation, the frequency analogue of
  :func:`~radiosim.core.sky.combine.regrid.regrid_healpix_model`. It needs a
  stated rule (``cubic``, ``loglog`` or ``nearest``; there is no default),
  extrapolates out of band only when told to, and records what it did in the
  model's provenance.

Point fluxes are resampled in Jy; HEALPix cubes in the brightness temperature
they hold (K, under the payload's own Stokes-I label).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from radiosim.core.precision import prefactor_dtype, real_power

from ..containers.healpix import HealpixData
from ..containers.point import PointSpectrum
from ..support.frequencies import (
    FREQUENCY_MATCH_TOLERANCE_HZ,
    FREQUENCY_RESAMPLING_RULES,
    OffGridFrequencyError,
    match_channel_indices,
    validate_observation_frequencies,
)

if TYPE_CHECKING:
    from ..containers.model import SkyModel

__all__ = [
    "conform_sky_frequencies",
    "place_on_observation_grid",
    "resample_frequency_planes",
    "resample_sky_frequencies",
]

#: Samples each rule needs at least.
_MINIMUM_SAMPLES = {"cubic": 4, "loglog": 2, "nearest": 1}


def _require_rule(rule: object, *, label: str) -> str:
    if rule not in FREQUENCY_RESAMPLING_RULES:
        raise ValueError(
            f"{label}: frequency_resampling must be one of "
            f"{', '.join(FREQUENCY_RESAMPLING_RULES)}; got {rule!r}. There is no "
            "default rule."
        )
    return str(rule)


def _loglog(
    values: np.ndarray, source_hz: np.ndarray, target_hz: np.ndarray
) -> np.ndarray:
    """WODEN's list-spectrum rule, sample for sample.

    A target equal to a sample takes it. Otherwise the pair is the nearest
    sample (ties to the lower one) and its neighbour towards the target (the
    edge pair outside the band); the value is log10-log10 linear from the
    nearest sample, or linear in frequency where either value is <= 0
    (``source_components_cpu.c``, ``calc_gradient_extrap_list_cpu``).
    """
    n = source_hz.size
    out = np.empty((target_hz.size, *values.shape[1:]), dtype=values.dtype)
    # Values wider than float64 (the ``extended`` preset) take the frequencies
    # and their logarithms at their own width; the float64 frequencies convert
    # exactly. Narrower values keep the float64 arithmetic unchanged.
    wide = prefactor_dtype(values.dtype) != np.float64
    if wide:
        source_hz = np.asarray(source_hz, dtype=values.dtype)
        target_hz = np.asarray(target_hz, dtype=values.dtype)
    for row, target in enumerate(target_hz):
        offsets = np.abs(source_hz - target)
        first = int(np.argmin(offsets))
        if n == 1 or source_hz[first] == target:
            out[row] = values[first]
            continue
        if first == 0:
            second = 1
        elif first == n - 1:
            second = n - 2
        elif source_hz[first] > target:
            second = first - 1
        else:
            second = first + 1
        v1 = values[first]
        v2 = values[second]
        f1 = source_hz[first] if wide else float(source_hz[first])
        f2 = source_hz[second] if wide else float(source_hz[second])
        linear = (v1 <= 0) | (v2 <= 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            log1 = np.log10(v1)
            log2 = np.log10(v2)
            gradient = (log2 - log1) / (np.log10(f2) - np.log10(f1))
            logarithmic = real_power(
                10.0, log1 + gradient * (np.log10(target) - np.log10(f1))
            )
        straight = v1 + (v2 - v1) / (f2 - f1) * (target - f1)
        out[row] = np.where(linear, straight, logarithmic)
    return out


def resample_frequency_planes(
    values: np.ndarray,
    source_hz: np.ndarray,
    target_hz: np.ndarray,
    *,
    rule: str,
    extrapolate: bool = False,
    label: str = "frequency resampling",
) -> np.ndarray:
    """Resample samples on ``source_hz`` (first axis) onto ``target_hz``.

    Parameters
    ----------
    values : np.ndarray
        Samples, first axis along ``source_hz``.
    source_hz : np.ndarray
        Strictly ascending sample frequencies in Hz.
    target_hz : np.ndarray
        Requested frequencies in Hz.
    rule : {"cubic", "loglog", "nearest"}
        ``cubic``: ``scipy.interpolate.interp1d(kind="cubic")`` along the
        frequency axis, pyradiosky's ``subband`` rule (needs 4 samples).
        ``loglog``: WODEN's list-spectrum rule (needs 2 samples).
        ``nearest``: the nearest sample, ties to the lower frequency.
    extrapolate : bool, default False
        Allow targets outside ``[source_hz[0], source_hz[-1]]``: ``cubic``
        extends the end polynomials, ``loglog`` the end pair, ``nearest`` takes
        the edge sample. Without it such a target raises.
    label : str
        Names the data in errors.

    Returns
    -------
    np.ndarray
        First axis along ``target_hz``. ``nearest`` and ``loglog`` return
        float64, or the samples' own dtype when it is wider (``float128``);
        ``cubic`` returns float64, because SciPy's spline solve refuses
        ``float128``, so wider samples are read at float64 for it.

    Raises
    ------
    OffGridFrequencyError
        For a target outside the band without ``extrapolate``.
    ValueError
        For an unknown rule, too few samples, or a NaN sample.
    """
    rule = _require_rule(rule, label=label)
    source = np.asarray(source_hz, dtype=np.float64)
    target = np.asarray(target_hz, dtype=np.float64)
    data = np.asarray(values)
    data = data.astype(np.result_type(np.float64, data.dtype), copy=False)
    if data.shape[0] != source.size:
        raise ValueError(
            f"{label}: {data.shape[0]} samples for {source.size} frequencies."
        )
    if source.size > 1 and not np.all(np.diff(source) > 0):
        raise ValueError(f"{label}: sample frequencies must be strictly ascending.")
    needed = _MINIMUM_SAMPLES[rule]
    if source.size < needed:
        raise ValueError(
            f"{label}: the {rule} rule needs at least {needed} samples; there "
            f"{'is' if source.size == 1 else 'are'} {source.size}. Declare a "
            "rule that needs fewer (loglog needs 2, nearest 1) as "
            "frequency_resampling instead."
        )
    if not np.all(np.isfinite(data)):
        raise ValueError(
            f"{label}: the samples hold non-finite values (NaN or inf), which no "
            "rule resamples. Remove or fill them first."
        )
    outside = (target < source[0]) | (target > source[-1])
    if np.any(outside) and not extrapolate:
        shown = ", ".join(f"{float(f):.17g}" for f in target[outside][:8])
        raise OffGridFrequencyError(
            f"{label}: {int(outside.sum())} requested frequenc"
            f"{'y lies' if outside.sum() == 1 else 'ies lie'} outside the sampled "
            f"band [{source[0]:.17g}, {source[-1]:.17g}] Hz: [{shown}] Hz. Out-of-"
            "band values are extrapolated only when frequency_extrapolation is "
            "declared true."
        )
    if rule == "nearest":
        index = np.argmin(np.abs(source[None, :] - target[:, None]), axis=1)
        return data[index].copy()
    if rule == "loglog":
        return _loglog(data, source, target)
    import importlib

    interpolate: Any = importlib.import_module("scipy.interpolate")
    spline: Any = interpolate.interp1d(
        source,
        np.asarray(data, dtype=np.float64),
        axis=0,
        kind="cubic",
        bounds_error=False if extrapolate else None,
        fill_value="extrapolate" if extrapolate else np.nan,
    )
    return np.asarray(spline(target), dtype=np.float64)


def _validated_target(frequencies: Sequence[float] | np.ndarray, label: str):
    return validate_observation_frequencies(frequencies, label=f"{label} frequencies")


def _healpix_with_planes(
    healpix: HealpixData, changes: dict[str, Any]
) -> tuple[HealpixData, bool]:
    """``healpix`` with new planes, and whether native evidence must be redone.

    A payload carrying native polarization evidence is rebuilt without it (its
    words change); the caller attaches a fresh identity to the new values.
    """
    if healpix.polarization_materialization is None:
        return healpix.replace(**changes), False
    fields: dict[str, Any] = {
        name: getattr(healpix, name)
        for name in (
            *HealpixData._ARRAY_FIELDS,  # pyright: ignore[reportPrivateUsage]
            *HealpixData._SCALAR_FIELDS,  # pyright: ignore[reportPrivateUsage]
        )
    }
    fields.update(changes)
    fields["polarization_materialization"] = None
    return HealpixData(**fields), True


def _with_payloads(
    sky: SkyModel,
    *,
    point: Any,
    healpix: HealpixData | None,
    redo_identity: bool,
    frame: Any,
) -> SkyModel:
    out = sky.replace(point=point, healpix=healpix)
    if redo_identity:
        from ..containers._polarization_materialization import (
            complete_model_native_identity,
        )

        out = complete_model_native_identity(
            out, source_profile="radiosim_ne_iau_v1", tangent_frame=frame
        )
    return out


def conform_sky_frequencies(
    sky: SkyModel,
    frequencies: Sequence[float] | np.ndarray,
    *,
    tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
    label: str = "conform_sky_frequencies",
) -> SkyModel:
    """Put every sampled spectrum and cube of ``sky`` on ``frequencies``.

    Each requested frequency must match a sample within ``tolerance_hz``
    (absolute, inclusive; see
    :func:`~radiosim.core.sky.support.frequencies.match_channel_indices`). The
    matching samples are kept in request order and labelled with the requested
    frequencies exactly; unrequested samples are dropped. Analytic spectra
    (power laws, polynomials, piecewise power laws) are left as they are.

    Returns ``sky`` itself when nothing changes.

    Raises
    ------
    OffGridFrequencyError
        Naming every requested frequency that no sample matches.
    """
    target = _validated_target(frequencies, label)
    point = sky.point
    healpix = sky.healpix
    new_point = point
    new_healpix = healpix
    redo = False
    if point is not None and point.spectrum is not None:
        spectrum = point.spectrum
        index = match_channel_indices(
            spectrum.frequencies,
            target,
            tolerance_hz=tolerance_hz,
            label=f"{label}: point-source spectrum",
        )
        if not (
            spectrum.frequencies.shape == target.shape
            and np.array_equal(spectrum.frequencies, target)
        ):
            explicit = point.with_explicit_polarization()
            table = explicit.spectrum
            assert table is not None
            new_point = explicit._rebuilt(  # pyright: ignore[reportPrivateUsage]
                spectrum=PointSpectrum(
                    flux=table.flux[index],
                    frequencies=target,
                    stokes_q=None if table.stokes_q is None else table.stokes_q[index],
                    stokes_u=None if table.stokes_u is None else table.stokes_u[index],
                    stokes_v=None if table.stokes_v is None else table.stokes_v[index],
                )
            )
    if healpix is not None:
        channels = np.asarray(healpix.frequencies, dtype=np.float64)
        index = match_channel_indices(
            channels,
            target,
            tolerance_hz=tolerance_hz,
            label=f"{label}: HEALPix cube of {sky.model_name or 'unnamed model'!r}",
        )
        if not (channels.shape == target.shape and np.array_equal(channels, target)):
            changes: dict[str, Any] = {
                "maps": healpix.maps[index],
                "frequencies": target,
            }
            for name in ("q_maps", "u_maps", "v_maps"):
                planes = getattr(healpix, name)
                if planes is not None:
                    changes[name] = planes[index]
            new_healpix, redo = _healpix_with_planes(healpix, changes)
    if new_point is point and new_healpix is healpix:
        return sky
    return _with_payloads(
        sky,
        point=new_point,
        healpix=new_healpix,
        redo_identity=redo,
        frame=None if healpix is None else healpix.tangent_polarization_frame,
    )


def resample_sky_frequencies(
    sky: SkyModel,
    frequencies: Sequence[float] | np.ndarray,
    *,
    rule: str,
    extrapolate: bool = False,
    label: str = "resample_sky_frequencies",
) -> SkyModel:
    """Resample every sampled spectrum and cube of ``sky`` onto ``frequencies``.

    The explicit frequency-resampling operation of owner decision D10. Point
    per-channel tables (Stokes I, Q, U, V in Jy) and HEALPix cubes (each
    Stokes plane in the temperature it holds) are resampled independently,
    plane by plane, with the stated rule:

    ``cubic``
        ``scipy.interpolate.interp1d(kind="cubic")`` along frequency, the rule
        pyradiosky applies to a ``subband`` file and pyuvsim inherits; needs at
        least 4 samples and can overshoot (a negative flux, or a Planck
        temperature that is not positive, which the solver then refuses).
    ``loglog``
        WODEN's list-spectrum rule: log10-log10 linear between the nearest
        sample and its neighbour towards the target, linear in frequency where
        either value is <= 0 (so Q, U and V of either sign are handled); needs
        2 samples and follows a power law to rounding.
    ``nearest``
        The nearest sample, ties to the lower frequency: the old
        nearest-channel lookup, now only on request.

    A target outside the sampled band raises unless ``extrapolate`` is true.
    The rule, the extrapolation choice and the source grid are recorded in
    ``sky.provenance.reader_conventions`` under ``label``.

    Raises
    ------
    ValueError
        If the rule is not one of the three, ``sky`` has no sampled spectrum or
        cube to resample, a plane has too few samples or a NaN sample.
    OffGridFrequencyError
        For a target outside the band without ``extrapolate``.
    """
    rule = _require_rule(rule, label=label)
    target = _validated_target(frequencies, label)
    point = sky.point
    healpix = sky.healpix
    sampled_point = point is not None and point.spectrum is not None
    if not sampled_point and healpix is None:
        raise ValueError(
            f"{label}: the model has no sampled spectrum or cube to resample "
            "(no point per-channel table and no HEALPix map); "
            "frequency_resampling applies only to sampled data."
        )
    grids: list[np.ndarray] = []
    new_point = point
    if sampled_point:
        assert point is not None
        explicit = point.with_explicit_polarization()
        table = explicit.spectrum
        assert table is not None
        grids.append(table.frequencies)
        dtype = table.flux.dtype

        def _resampled(planes: np.ndarray | None, name: str) -> np.ndarray | None:
            if planes is None:
                return None
            return resample_frequency_planes(
                planes,
                table.frequencies,
                target,
                rule=rule,
                extrapolate=extrapolate,
                label=f"{label}: point-source Stokes {name} table",
            ).astype(dtype)

        flux = _resampled(table.flux, "I")
        assert flux is not None
        new_point = explicit._rebuilt(  # pyright: ignore[reportPrivateUsage]
            spectrum=PointSpectrum(
                flux=flux,
                frequencies=target,
                stokes_q=_resampled(table.stokes_q, "Q"),
                stokes_u=_resampled(table.stokes_u, "U"),
                stokes_v=_resampled(table.stokes_v, "V"),
            )
        )
    new_healpix = healpix
    redo = False
    if healpix is not None:
        channels = np.asarray(healpix.frequencies, dtype=np.float64)
        order = np.argsort(channels, kind="stable")
        source = channels[order]
        grids.append(source)
        changes: dict[str, Any] = {"frequencies": target}
        for name, stokes in (
            ("maps", "I"),
            ("q_maps", "Q"),
            ("u_maps", "U"),
            ("v_maps", "V"),
        ):
            planes = getattr(healpix, name)
            if planes is None:
                continue
            changes[name] = resample_frequency_planes(
                np.asarray(planes)[order],
                source,
                target,
                rule=rule,
                extrapolate=extrapolate,
                label=f"{label}: HEALPix Stokes {stokes} cube",
            ).astype(np.asarray(planes).dtype)
        new_healpix, redo = _healpix_with_planes(healpix, changes)
    out = _with_payloads(
        sky,
        point=new_point,
        healpix=new_healpix,
        redo_identity=redo,
        frame=None if healpix is None else healpix.tangent_polarization_frame,
    )
    record = [
        (label, "frequency_resampling", rule),
        (label, "frequency_extrapolation", "true" if extrapolate else "false"),
    ]
    for grid in grids:
        record.append(
            (
                label,
                "frequency_resampling_source_grid_hz",
                f"{grid.size} samples, {float(grid[0]):.17g} to {float(grid[-1]):.17g}",
            )
        )
    provenance = out.provenance
    merged = list(provenance.reader_conventions)
    for triple in record:
        if triple not in merged:
            merged.append(triple)
    return out.replace(provenance=provenance.replace(reader_conventions=merged))


def place_on_observation_grid(
    sky: SkyModel,
    frequencies: Sequence[float] | np.ndarray | None,
    *,
    frequency_resampling: str | None = None,
    frequency_extrapolation: bool = False,
    tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
    label: str,
) -> SkyModel:
    """The loader epilogue of owner decision D10.

    A loader that read a sampled spectrum or cube on its file's own grid
    hands it here with the observation ``frequencies`` it was given:

    * no ``frequencies``: the file grid is returned as it is;
    * a ``frequency_resampling`` rule: :func:`resample_sky_frequencies`
      (recorded in provenance; out of band only with
      ``frequency_extrapolation``);
    * otherwise the strict match, :func:`conform_sky_frequencies`.

    Raises
    ------
    ValueError
        If ``frequency_extrapolation`` is set without a rule, or a rule is
        set without ``frequencies`` to resample onto.
    OffGridFrequencyError
        From the strict match or an out-of-band resampling target.
    """
    if frequency_extrapolation and frequency_resampling is None:
        raise ValueError(
            f"{label}: frequency_extrapolation needs frequency_resampling (cubic, "
            "loglog or nearest)."
        )
    if frequencies is None:
        if frequency_resampling is not None:
            raise ValueError(
                f"{label}: frequency_resampling={frequency_resampling!r} needs the "
                "observation frequencies to resample onto; pass frequencies."
            )
        return sky
    if frequency_resampling is not None:
        return resample_sky_frequencies(
            sky,
            frequencies,
            rule=frequency_resampling,
            extrapolate=frequency_extrapolation,
            label=label,
        )
    return conform_sky_frequencies(
        sky, frequencies, tolerance_hz=tolerance_hz, label=label
    )
