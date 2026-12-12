"""Sky-model orchestration helpers for consumers.

``prepare_sky_model`` is the canonical user entry point for combining and
materializing sky models. It wraps the internal ``_combine_models`` engine
with consistent materialization defaults.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..containers.model import SkyFormat, SkyModel
from ..containers.point import TangentPolarizationFrame
from ..operations.operations import (
    materialize_healpix_model,
    materialize_point_sources_model,
)
from ..support.precision import resolve_combine_precision
from .disjointness import resolve_brightness_conversion
from .engine import (
    _combine_as_healpix_merge,  # pyright: ignore[reportPrivateUsage]
    _combine_models,
    resolve_target_representation,
)
from .options import PrepareSkyOptions
from .regrid import (
    _resolve_requested_healpix_frequencies,
    _validate_requested_healpix_grid,
)


def prepare_sky_model(
    models: list[SkyModel],
    *,
    options: PrepareSkyOptions | None = None,
    **overrides: Any,
) -> SkyModel:
    """Combine and materialize sky models into a usable representation.

    This is the canonical user entry point.  It validates inputs, runs the
    physical-disjointness check (see :attr:`PrepareSkyOptions.assume_disjoint`
    for a narrow escape that skips only double-count rules), combines the
    models, and materializes the result into the requested ``representation``.

    Attached native evidence is validated against the actual model context.
    Unchanged single-model returns preserve it. Combining several inputs when
    any of them carries an attached canonical tangent-polarization frame (a
    ``pysm3`` map with ``include_polarization``, or a source with a declared
    ``tangent_polarization_frame``) is supported into a ``healpix_map`` or
    hybrid result when every polarized contribution is canonical IAU
    north-through-east in one coordinate frame: the HEALPix inputs must share
    a coordinate frame, and point-source Q/U (always the ICRS tangent basis)
    may be binned only into an ICRS map. The combined HEALPix payload then
    carries a fresh canonical stored-native identity for the combined values,
    exactly as a single canonically framed source does. Anything else -- a
    point-source target, which would convert an attached map, or a
    coordinate-frame mismatch, which would need a spin-2 rotation RadioSim
    does not perform -- is refused with a ``ValueError`` naming the reason.
    Raw unbound inputs remain unbound.

    Each HEALPix input's Stokes-I map is read in its own
    ``brightness_conversion`` label; ``brightness_conversion`` here names the
    label of the combined output (see :func:`~.healpix.combine_healpix`).
    The caller must exclude mutation or rebinding through every payload,
    frequency-axis and pixel-ID alias for the entire preparation call. Read-only
    flags and shared storage do not establish an exclusive concurrent snapshot.

    Two equivalent calling styles:

    1. Build a :class:`PrepareSkyOptions` once (and serialise it for run
       reproducibility) and pass it via ``options=...``.
    2. Pass any combination of options-fields directly as keyword
       arguments. They are applied as overrides on top of the supplied
       (or default) options object.

    Frequency arrays and other cross-field rules are validated at the
    :class:`PrepareSkyOptions` constructor before any combine work runs.

    See :class:`PrepareSkyOptions` for the full field catalogue.
    """
    if not models:
        raise ValueError("prepare_sky_model requires at least one input model.")

    base = options if options is not None else PrepareSkyOptions()
    opts = base.merged(**overrides) if overrides else base

    # Revalidate attached values before any fast return or preparation work.
    # Callers must exclude writes through all payload/axis/ID aliases throughout.
    has_native_attachment = False
    for model in models:
        if model.healpix is not None:
            model.healpix.validate_polarization_materialization(
                brightness_conversion=model.brightness_conversion
            )
            has_native_attachment |= (
                model.healpix.polarization_materialization is not None
            )

    representation = opts.representation
    nside = opts.nside
    frequencies = opts.frequencies
    frequency = opts.frequency
    allow_lossy = opts.allow_lossy
    mixed_model_policy = opts.mixed_model_policy
    assume_disjoint = opts.assume_disjoint
    brightness_conversion = opts.brightness_conversion
    precision = resolve_combine_precision(opts.precision, models)
    backend = opts.backend
    memmap_path = opts.memmap_path
    subtraction_scaling_alpha = opts.subtraction_scaling_alpha

    # Single source of truth for hybrid auto-detection. ``target`` is None
    # when no explicit format is requested AND inputs span both
    # representations (the hybrid-output signal); otherwise it is the
    # concrete ``SkyFormat`` to materialize/preserve.
    target = resolve_target_representation(models, representation)
    if target == SkyFormat.HEALPIX:
        # Include hybrid inputs: their existing map must not hide an extended
        # point payload behind the single-model fast return or map-only merge.
        for model in models:
            if model.point is not None:
                model.point.reject_gaussian_rasterization("HEALPix preparation")

    requested_freqs = _resolve_requested_healpix_frequencies(frequencies)
    if requested_freqs is not None:
        # D10: every sampled spectrum and cube must already hold the requested
        # frequencies (within the match tolerance) -- on every output path, the
        # hybrid one included -- and is put on exactly that grid here.
        from ..operations.frequency_grid import conform_sky_frequencies

        models = [
            conform_sky_frequencies(
                model,
                requested_freqs,
                tolerance_hz=opts.frequency_match_tolerance_hz,
                label=f"prepare_sky_model: model {model.model_name or index!r}",
            )
            for index, model in enumerate(models)
        ]

    carry_native_identity = has_native_attachment and len(models) > 1
    if carry_native_identity:
        if target == SkyFormat.HEALPIX:
            _validate_requested_healpix_grid(models, nside, requested_freqs)
        _require_carriable_native_frames(models, target)

    # Single-model fast path: when no combine is needed and the caller didn't
    # request a specific representation, return the model unchanged.
    if len(models) == 1 and target is None:
        return models[0]

    if len(models) == 1:
        sky = models[0]
    else:
        sky = _combine_models(
            models,
            representation=target,
            _target_resolved=True,
            nside=nside,
            frequency=frequency,
            frequencies=requested_freqs,
            brightness_conversion=brightness_conversion,
            allow_lossy_point_materialization=allow_lossy,
            mixed_model_policy=mixed_model_policy,
            assume_disjoint=assume_disjoint,
            precision=precision,
            backend=backend,
            memmap_path=memmap_path,
            subtraction_scaling_alpha=subtraction_scaling_alpha,
        )
        if carry_native_identity:
            sky = _attach_combined_native_identity(sky, models)

    # When target is None (auto-detect), accept whatever combine produced —
    # _combine_models already preserves hybrids when inputs span formats.
    if target is None:
        return sky

    if target == SkyFormat.HEALPIX:
        if sky.healpix is not None:
            _validate_requested_healpix_grid([sky], nside, requested_freqs)
            if sky.point is not None and not sky.point.is_empty:
                # A single hybrid input: bin its point sources into its own
                # map, by the rule combining several inputs into a map uses.
                sky = _combine_as_healpix_merge(
                    [sky],
                    resolve_brightness_conversion([sky], brightness_conversion),
                    precision,
                    memmap_path=memmap_path,
                    backend=backend,
                ).replace(model_name=sky.model_name)
            return sky
        return materialize_healpix_model(
            sky,
            nside=64 if nside is None else nside,
            frequencies=requested_freqs,
            memmap_path=memmap_path,
            clear_other=True,
            backend=backend,
        )

    if sky.point is not None:
        return sky
    if not allow_lossy:
        raise ValueError(
            "Requested point-source sky representation for a HEALPix-only model. "
            "Set allow_lossy=True to opt in to lossy HEALPix-to-point conversion."
        )
    if has_native_attachment:
        raise ValueError(
            "Converting an attached native component requires child materialization "
            "evidence; preparation cannot drop or reissue the input identity."
        )
    return materialize_point_sources_model(
        sky, frequency=frequency, lossy=True, clear_other=True, backend=backend
    )


def _has_linear_point_polarization(model: SkyModel) -> bool:
    """Return True when a model's point payload carries nonzero Q or U."""
    point = model.point
    if point is None or point.is_empty:
        return False
    arrays = [point.stokes_q, point.stokes_u]
    if point.spectrum is not None:
        arrays += [point.spectrum.stokes_q, point.spectrum.stokes_u]
    if point.polarization_table is not None:
        arrays += [point.polarization_table.stokes_q, point.polarization_table.stokes_u]
    return any(array is not None and bool(np.any(array != 0)) for array in arrays)


def _require_carriable_native_frames(
    models: list[SkyModel], target: SkyFormat | None
) -> None:
    """Refuse a combination whose attached canonical frame cannot be carried.

    The combined payload can carry the canonical identity only when every
    polarized contribution is canonical IAU north-through-east in the one
    coordinate frame of the combined HEALPix payload. Every attached input has
    already been validated against its actual values by the caller.
    """
    if target == SkyFormat.POINT_SOURCES:
        raise ValueError(
            "Combining into a point-source sky would convert an attached native "
            "HEALPix component (a polarized map carrying a canonical "
            "tangent-polarization frame) to point sources, and that conversion "
            "cannot carry the frame. Request visibility.sky_representation="
            "hybrid or healpix_map instead."
        )
    healpix_models = [m for m in models if m.healpix is not None]
    frames = sorted(
        {m.healpix.coordinate_frame for m in healpix_models if m.healpix is not None}
    )
    if len(frames) > 1:
        raise ValueError(
            "Cannot combine an attached native HEALPix component with HEALPix "
            f"inputs in other coordinate frames ({frames}): their Q/U are "
            "defined in different tangent bases, so the sum has no single "
            "canonical tangent-polarization frame. RadioSim does not perform the "
            "spin-2 rotation between bases; supply every polarized HEALPix input "
            "in one coordinate frame."
        )
    for model in healpix_models:
        owner = model.healpix
        assert owner is not None
        frame = owner.tangent_polarization_frame
        if frame is not None and frame != TangentPolarizationFrame.canonical(
            owner.coordinate_frame
        ):
            raise ValueError(
                f"Cannot combine HEALPix model {model.model_name or 'unnamed'!r}: "
                f"its attached tangent frame {frame.as_mapping()} is not the "
                "canonical IAU north-through-east frame of its own coordinate "
                f"frame {owner.coordinate_frame!r}, so it cannot be carried into "
                "a combined payload."
            )
    if target == SkyFormat.HEALPIX and frames and frames[0] != "icrs":
        binned = [
            m for m in models if m.healpix is None and _has_linear_point_polarization(m)
        ]
        if binned:
            names = [m.model_name or "unnamed" for m in binned]
            raise ValueError(
                "Cannot bin linearly polarized point sources "
                f"{names} into a {frames[0]!r} HEALPix map that carries an "
                "attached canonical tangent frame: point-source Q/U are defined "
                "in the ICRS tangent basis of their RA/Dec, and this spin-2 "
                "rasterization into an attached native payload requires explicit "
                "materialization evidence. Use a hybrid "
                "sky representation (point and HEALPix components stay separate) "
                "or an ICRS map."
            )


def _attach_combined_native_identity(sky: SkyModel, models: list[SkyModel]) -> SkyModel:
    """Attach the canonical stored-native identity to a combined HEALPix payload.

    The combined values are a new payload, so the identity is a fresh one
    computed from them (the inputs' identities were each validated before
    combination and are not chained). Its frame is the canonical IAU
    north-through-east frame of the combined payload's coordinate frame, which
    :func:`_require_carriable_native_frames` established for every polarized
    contribution.
    """
    owner = sky.healpix
    if owner is None:
        raise ValueError(
            "Combining an attached native HEALPix component produced no HEALPix "
            "payload to carry its canonical tangent-polarization frame."
        )
    from ..containers._polarization_materialization import (
        complete_model_native_identity,
    )

    carries_frame = any(
        m.healpix is not None and m.healpix.tangent_polarization_frame is not None
        for m in models
    )
    has_linear = any(
        array is not None and bool(np.any(array != 0))
        for array in (owner.q_maps, owner.u_maps)
    )
    frame = (
        TangentPolarizationFrame.canonical(owner.coordinate_frame)
        if carries_frame or has_linear
        else None
    )
    return complete_model_native_identity(
        sky, source_profile="radiosim_ne_iau_v1", tangent_frame=frame
    )
