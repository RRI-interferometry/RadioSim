"""The one rule that chooses a run's HEALPix NSIDE.

A run that solves on a HEALPix grid (``visibility.sky_representation:
healpix_map``) or carries a HEALPix component (``hybrid``) uses exactly one
NSIDE.  It is chosen as follows, and nothing else picks or regrids one:

1. **An explicit request is honoured exactly.**  A request is an ``nside`` the
   document itself writes on a ``sky_model.sources`` entry
   (``sky_model.sources[i].nside`` for a built-in kind,
   ``sky_model.sources[i].options.nside`` for a registered alias such as
   ``gsm2008``).  A field default is not a request.  Two different requests
   are a conflict.  Under ``healpix_map`` every HEALPix input must already be at
   the requested NSIDE: a loader with an ``nside`` option loads at it, and a
   loaded map at any other NSIDE is a conflict -- RadioSim does not regrid a
   loaded map to a request.
2. **Without a request, the inputs' own NSIDE is used.**  A HEALPix input's
   NSIDE is its *native* one: a file's own NSIDE (``pyradiosky_file``,
   ``skyh5_multifile``, which have no ``nside`` option) or the loader's
   default for a source whose ``nside`` was not written (``kind: gsm2008`` and
   the other diffuse aliases load at 32; ``diffuse_sky`` and ``pysm3`` at 64;
   ``realistic_foreground`` at 128; ``fits_image`` has no default, its
   HEALPix route requires ``nside``).  When every HEALPix
   input shares one NSIDE it is used unchanged, with no regrid.
3. **Inputs at different NSIDEs are a conflict**, never resolved by picking one.
   This is the convention :func:`~radiosim.core.sky.combine.pipeline.prepare_sky_model`
   already applies to its inputs (the first HEALPix input fixes the grid and a
   different NSIDE is refused); the run-level error names every input's NSIDE
   and the configuration key that changes it.
4. **A sky with no HEALPix input** is materialized, where a HEALPix grid is
   needed, at :data:`DEFAULT_MATERIALIZATION_NSIDE` (64), unless a request
   names another NSIDE.

``point_sources`` runs never conflict: any HEALPix input is converted to
point sources at its own NSIDE.

The same function decides at ``radiosim validate`` time, from the NSIDEs the
document fixes, and at setup, from the NSIDEs actually loaded, so a conflict
the document already determines is reported before any loader runs.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "DEFAULT_MATERIALIZATION_NSIDE",
    "HealpixNsideConflictError",
    "NsideDecision",
    "NsideInput",
    "decide_healpix_nside",
    "static_healpix_nside",
]

#: NSIDE used to materialize a sky that carries no HEALPix input when no
#: ``nside`` is requested.
DEFAULT_MATERIALIZATION_NSIDE = 64

NsideOrigin = Literal["requested", "default", "native"]


class HealpixNsideConflictError(ValueError):
    """The run's HEALPix inputs and requests do not determine one NSIDE."""


@dataclass(frozen=True, slots=True)
class NsideInput:
    """One source's NSIDE as seen by the rule.

    Parameters
    ----------
    label
        Human-readable source name, e.g. ``"sky_model.sources[1] (pyradiosky_file)"``.
    nside
        The NSIDE requested, defaulted, or carried by the loaded map.
    option_path
        The configuration key that sets this source's NSIDE, or ``None`` when
        the source has no ``nside`` option (its NSIDE is the file's own).
    origin
        ``"requested"`` when the document writes the ``nside``, ``"default"``
        when it comes from an unset option's default, ``"native"`` when it is
        the loaded file's own NSIDE.
    """

    label: str
    nside: int
    option_path: str | None
    origin: NsideOrigin

    def describe(self) -> str:
        if self.origin == "requested":
            return f"{self.option_path} = {self.nside} (requested)"
        if self.origin == "default":
            return (
                f"{self.label} at NSIDE {self.nside} (the default of "
                f"{self.option_path}, which is not set)"
            )
        return (
            f"{self.label} at its native NSIDE {self.nside} (this source has no "
            "nside option; it is used at its file's NSIDE)"
        )


@dataclass(frozen=True, slots=True)
class NsideDecision:
    """The chosen NSIDE and where it came from."""

    nside: int
    origin: Literal["requested", "native", "default"]


def _remedy(
    entries: Sequence[NsideInput],
    target: int | None = None,
    request_keys: Sequence[str] = (),
) -> str:
    """Return the one-sentence fix for a conflict among ``entries``.

    ``target`` and ``request_keys`` describe an explicit request that
    ``entries`` (the mismatched inputs) do not match.
    """
    adjustable = sorted({e.option_path for e in entries if e.option_path is not None})
    fixed = sorted({e.nside for e in entries if e.option_path is None})
    if len(fixed) > 1:
        return (
            "Inputs without an nside option are at different NSIDEs "
            f"({', '.join(str(n) for n in fixed)}); regrid those files to one "
            "NSIDE (for example with radiosim.core.sky.regrid_healpix_model) "
            "before using them together."
        )
    if fixed:
        keys = ", ".join(sorted({*request_keys, *adjustable}))
        return (
            f"Set {keys} to {fixed[0]} (the NSIDE of the input that has no nside "
            "option), or regrid that file to the NSIDE you want."
            if keys
            else f"Regrid the file to NSIDE {fixed[0]}."
        )
    keys = ", ".join(adjustable)
    if target is not None:
        return (
            f"Set {keys} to {target}, or change "
            f"{', '.join(sorted(request_keys))} to match."
        )
    return f"Set {keys} to one common NSIDE."


def decide_healpix_nside(
    *,
    sky_representation: str,
    requests: Sequence[NsideInput],
    inputs: Sequence[NsideInput],
) -> NsideDecision:
    """Return the run's HEALPix NSIDE, or raise on a conflict.

    Parameters
    ----------
    sky_representation
        ``"healpix_map"``, ``"hybrid"`` or ``"point_sources"``.
    requests
        Every ``nside`` the document writes, in source order.
    inputs
        Every HEALPix input, in source order, with the NSIDE it has (at setup)
        or will have (at validation; only inputs whose NSIDE the document
        fixes).

    Returns
    -------
    NsideDecision
        The NSIDE to hand to sky preparation.

    Raises
    ------
    HealpixNsideConflictError
        Under ``healpix_map`` when requests differ or an input is not at the
        requested NSIDE; under ``healpix_map`` or ``hybrid`` when inputs differ
        with no request.  The message names every NSIDE and configuration key.

    Examples
    --------
    >>> skyh5 = NsideInput("sky_model.sources[0] (pyradiosky_file)", 16, None, "native")
    >>> decide_healpix_nside(
    ...     sky_representation="healpix_map", requests=(), inputs=(skyh5,)
    ... )
    NsideDecision(nside=16, origin='native')
    >>> decide_healpix_nside(sky_representation="healpix_map", requests=(), inputs=())
    NsideDecision(nside=64, origin='default')
    """
    request_values = sorted({r.nside for r in requests})
    input_values = sorted({i.nside for i in inputs})

    if sky_representation == "healpix_map":
        if len(request_values) > 1:
            listed = "; ".join(r.describe() for r in requests)
            raise HealpixNsideConflictError(
                "Conflicting HEALPix NSIDE requests: "
                f"{listed}. A run uses one HEALPix grid. "
                f"{_remedy(requests)}"
            )
        if request_values:
            target = request_values[0]
            request_keys = [r.option_path for r in requests if r.option_path]
            mismatched = [i for i in inputs if i.nside != target]
            if mismatched:
                listed = "; ".join(i.describe() for i in mismatched)
                raise HealpixNsideConflictError(
                    f"{requests[0].option_path} requests HEALPix NSIDE {target}, "
                    f"but these HEALPix inputs are at another NSIDE: {listed}. "
                    "RadioSim does not regrid a loaded map to a requested NSIDE. "
                    f"{_remedy(mismatched, target, request_keys)}"
                )
            return NsideDecision(target, "requested")

    if sky_representation in {"healpix_map", "hybrid"} and len(input_values) > 1:
        listed = "; ".join(i.describe() for i in inputs)
        raise HealpixNsideConflictError(
            "The HEALPix inputs are at different NSIDEs and none is requested: "
            f"{listed}. RadioSim does not pick one or regrid a map silently. "
            f"{_remedy(inputs)}"
        )

    if requests:
        return NsideDecision(requests[0].nside, "requested")
    if input_values:
        return NsideDecision(input_values[0], "native")
    return NsideDecision(DEFAULT_MATERIALIZATION_NSIDE, "default")


def _loader_default(loader: Any, name: str) -> Any:
    parameter = inspect.signature(loader).parameters.get(name)
    if parameter is None or parameter.default is inspect.Parameter.empty:
        return None
    return parameter.default


def static_healpix_nside(
    kind: str,
    loader_options: Mapping[str, Any],
) -> tuple[bool, int | None]:
    """Return what a loader request alone fixes about its HEALPix output.

    Parameters
    ----------
    kind
        A registered loader name or alias.
    loader_options
        The request's loader keyword arguments (alias defaults included or
        not; they are filled in here).

    Returns
    -------
    tuple[bool, int | None]
        ``(True, None)`` when the request produces no HEALPix map;
        ``(True, nside)`` when it produces one at an NSIDE the request fixes
        (its ``nside`` option or that option's default); ``(False, None)`` when
        either depends on data only known after loading, e.g. a
        ``pyradiosky_file``, whose representation and NSIDE are its file's.

    Examples
    --------
    >>> static_healpix_nside("gsm2008", {})
    (True, 32)
    >>> static_healpix_nside("test_sources", {"representation": "point_sources"})
    (True, None)
    >>> static_healpix_nside("pyradiosky_file", {"filename": "sky.skyh5"})
    (False, None)
    """
    from radiosim.core.sky.registry import loader_registry

    canonical, alias_defaults = loader_registry.resolve_request(kind, {})
    definition = loader_registry.definition(canonical)
    options = {**alias_defaults, **loader_options}

    def effective(name: str) -> Any:
        if options.get(name) is not None:
            return options[name]
        return _loader_default(definition.loader, name)

    if not definition.supports_healpix_map:
        return True, None
    if definition.representations == ("healpix_map",):
        produces_healpix = True
    elif "representation" in definition.config_fields:
        produces_healpix = effective("representation") == "healpix_map"
    else:
        return False, None
    if not produces_healpix:
        return True, None
    if "nside" not in definition.config_fields:
        return False, None
    nside = effective("nside")
    if type(nside) is not int:
        return False, None
    return True, nside
