"""Apply every ``array_reference`` tolerance of a ``rime`` run before it solves.

``P``, ``T`` and ``Z`` refuse directions whose largest possible error under
``antenna_geometry: array_reference`` exceeds the document's
``array_reference_tolerance``, inside ``compute_jones_batch``
(:mod:`radiosim.core.jones.antenna_geometry`).  That check needs the directions,
so in the run it fires at the first time sample that breaks the tolerance, after
the work of every sample before it.  :func:`refuse_shared_geometry_before_solve`
runs the same checks over every time sample first, on the direction batches the
two direct-sum solvers build: the same horizon mask, direction cosines,
celestial pole and ``sphere_exact`` Gaussian nodes, from the solvers' own host
helpers.  It visits them in the run's order (time samples, channels, antenna
rows, then the chain from the sky inward: ``Z``, ``T``, ``P``) and applies each
``T`` and ``Z`` elevation floor before the tolerances, as ``compute_jones_batch``
does, so where only these refusals apply the first one raised is the one a
single-worker run raises first.  A refusal from another term, the beam for
instance, is not looked for here and still comes from the run.  The checks in
the run stay; this pass only moves the first refusal ahead of the solve.

It changes no number: it calls the terms' refusal methods and nothing else.  A
direction batch padded for the compiled kernel repeats directions, which no
bound reads differently, so the unpadded batch here has the same bounds.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from radiosim.core.hybrid import (
    POINT_COMPONENT,
    component_names_for_representation,
)
from radiosim.core.jones.antenna_geometry import apparent_celestial_pole
from radiosim.core.jones.directions import DirectionBatch
from radiosim.core.jones.ionosphere import IonosphereJones
from radiosim.core.jones.parallactic import ParallacticAngleJones
from radiosim.core.jones.troposphere import TroposphereJones
from radiosim.core.jones_terms import ResolvedJonesTerms

__all__ = ["refuse_shared_geometry_before_solve"]


def refuse_shared_geometry_before_solve(
    *,
    sky_representation: str,
    sky_model: Any,
    source_arrays: Any,
    instrument: Any,
    beam_system: Any,
    location: Any,
    time_grid: Any,
    frequencies: Any,
    receptors: Any,
    jones_terms: ResolvedJonesTerms,
    gaussian_source_model: str | None,
) -> None:
    """Raise the first ``array_reference`` refusal of a ``rime`` run, if any.

    Call it inside the pinned Earth-orientation context, like the solvers.  A
    run without ``array_reference`` geometry returns at once.  Otherwise the
    error is the run's own (see the module docstring for the order):
    :class:`~radiosim.core.receptor.InvalidReceptorConfigError` for the receptor
    frame, :class:`~radiosim.core.jones_errors.InvalidJonesConfigError` for a
    ``T`` or ``Z`` tolerance, and the terms' own errors for an elevation floor.
    """
    from radiosim.core.visibility import build_receptor_frame_term

    frame = build_receptor_frame_term(
        instrument=instrument,
        receptors=receptors,
        beam_system=beam_system,
        location=location,
    )
    frame = frame if frame is not None and frame.shared_geometry else None
    # Every T and Z: the run applies their elevation floors ahead of P, whether
    # or not they share the reference geometry.
    troposphere = tuple(
        term for term in jones_terms.chain_terms if type(term) is TroposphereJones
    )
    ionosphere = tuple(
        term for term in jones_terms.chain_terms if type(term) is IonosphereJones
    )
    if frame is None and all(
        term.shared_geometry is None for term in (*troposphere, *ionosphere)
    ):
        return
    pairs = tuple(instrument.selected_pairs)
    channels = np.asarray(frequencies, dtype=np.float64)
    if not pairs or channels.size == 0 or len(time_grid) == 0:
        return
    selected = {instrument.row_for_number(number) for pair in pairs for number in pair}
    rows = tuple(
        row for row in range(len(instrument.antenna_numbers)) if row in selected
    )
    for name in component_names_for_representation(sky_representation):
        coordinates = (
            _point_coordinates(
                source_arrays, channels, instrument, gaussian_source_model
            )
            if name == POINT_COMPONENT
            else sky_model.healpix.pixel_coords
        )
        if coordinates is None:
            continue
        _check_component(
            coordinates,
            rows=rows,
            location=location,
            time_grid=time_grid,
            frequencies=channels,
            frame=frame,
            troposphere=troposphere,
            ionosphere=ionosphere,
        )


def _point_coordinates(
    source_arrays: Any,
    frequencies: np.ndarray,
    instrument: Any,
    gaussian_source_model: str | None,
) -> Any:
    """Return the point solver's source directions, or ``None`` for no source.

    The solver's own steps: ``sphere_exact`` Gaussians become their quadrature
    nodes, and the angles enter ``SkyCoord`` in ``float64`` degrees.
    """
    from importlib import import_module

    from radiosim.core.gaussian_sphere import expand_gaussian_sources, run_wavenumber
    from radiosim.core.visibility import (
        _require_gaussian_source_model,  # pyright: ignore[reportPrivateUsage]
    )

    if source_arrays is None or len(source_arrays["ra_rad"]) == 0:
        return None
    if _require_gaussian_source_model(gaussian_source_model, source_arrays):
        source_arrays = expand_gaussian_sources(
            source_arrays,
            frequencies,
            run_wavenumber(
                baseline_vectors_m=instrument.baseline_vectors_enu_m,
                diameters_m=instrument.diameters_m,
                frequencies_hz=frequencies,
            ),
        )
    # Untyped libraries, held as ``Any`` (the repository's pattern for them).
    units: Any = import_module("astropy.units")
    coordinates: Any = import_module("astropy.coordinates")
    return coordinates.SkyCoord(
        ra=np.rad2deg(np.asarray(source_arrays["ra_rad"], dtype=np.float64))
        * units.deg,
        dec=np.rad2deg(np.asarray(source_arrays["dec_rad"], dtype=np.float64))
        * units.deg,
        frame="icrs",
    )


def _check_component(
    coordinates: Any,
    *,
    rows: Sequence[int],
    location: Any,
    time_grid: Any,
    frequencies: np.ndarray,
    frame: ParallacticAngleJones | None,
    troposphere: Sequence[TroposphereJones],
    ionosphere: Sequence[IonosphereJones],
) -> None:
    """Run each term's refusal at every time sample of one sky component."""
    from radiosim.core.visibility import (
        _host_direction_cosines,  # pyright: ignore[reportPrivateUsage]
        _host_preprocess_time_step,  # pyright: ignore[reportPrivateUsage]
    )

    opacity = any(term.opacity is not None for term in troposphere)
    channels = frequencies.size if opacity else 1
    for time_idx, obstime in enumerate(time_grid.as_astropy()):
        above, altitude, azimuth = _host_preprocess_time_step(
            coordinates, obstime, location
        )
        if not np.any(above):
            continue
        east, north, up = _host_direction_cosines(altitude, azimuth)
        pole = apparent_celestial_pole(obstime, location)
        directions = DirectionBatch.from_horizontal(
            alt_rad=altitude,
            az_rad=azimuth,
            dir_l=east,
            dir_m=north,
            dir_n=up,
            latitude_rad=pole.altitude_rad,
            pole_azimuth_rad=pole.azimuth_rad,
            local_sidereal_time_rad=pole.local_sidereal_time_rad,
        )
        time_mjd = float(obstime.mjd)
        # The solve's own order: channels, then antenna rows, then the chain from
        # the sky inward (Z, T, P), each term's elevation floor before its
        # tolerance.  Only an opacity bound reads the channel, so the later
        # channels repeat only that term.
        for freq_idx in range(channels):
            for row in rows:
                for term in ionosphere if freq_idx == 0 else ():
                    term.reject_low_elevation(directions, row)
                    if term.shared_geometry is not None:
                        term.reject_shared_geometry(
                            row,
                            directions,
                            time_mjd=time_mjd,
                            time_idx=time_idx,
                            slant_tecu=term.slant_tec_tecu(
                                row, directions, time_mjd=time_mjd
                            ),
                        )
                for term in troposphere:
                    if freq_idx > 0 and term.opacity is None:
                        continue
                    term.reject_low_elevation(directions, row)
                    if term.shared_geometry is not None:
                        term.reject_shared_geometry(
                            row,
                            directions,
                            freq_idx=freq_idx,
                            frequency_hz=float(frequencies[freq_idx]),
                            time_mjd=time_mjd,
                            time_idx=time_idx,
                        )
                if freq_idx == 0 and frame is not None:
                    frame.reject_shared_geometry(row, directions, time_idx)
