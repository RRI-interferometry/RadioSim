"""The geometric phase (the K term), as a function.

    K = exp(-2*pi*i*(u*l + v*m + w*(n - 1)))          (zenith drift)
    K = exp(-2*pi*i*(u*(l-l0) + v*(m-m0) + w*(n-n0)))  (tracked centre s0)

with ``(u, v, w)`` the baseline vector **in wavelengths** and ``(l, m, n)`` the
direction cosines of the sky direction.  The ``w*(n - 1)`` form is the exact
non-coplanar phase, not the small-field ``w`` approximation: the ``-1`` is what
makes the phase vanish at the phase centre, and carrying it exactly is why no
separate ``W`` term is needed or wanted -- an enabled one would double-count.

Why a function and not a class
------------------------------
``K`` is the one term in the standard eight that is **not** per-antenna: it
depends on the baseline vector, so it cannot be composed into a per-antenna
Jones chain.  A per-antenna K-term class could only ever return the identity unless a
caller smuggled ``baseline_uvw`` in through ``**kwargs``, and duplicated inline
copies in each solver would drift; ``docs/migration_guide.md`` names the removed
class and this replacement.

The physics lives here once, as two small functions both solvers call, and the
scalar phase is applied by the solver alongside the compiled contraction rather
than multiplied into a ``(n_dir, 2, 2)`` matrix per antenna: it is proportional
to the identity, so it commutes with everything and needs no matrix at all.
"""

from typing import Any

import numpy as np

__all__ = ["geometric_phase", "uvw_in_wavelengths"]


def uvw_in_wavelengths(
    *, baseline_vectors_m: Any, wavelength_m: float, backend: Any
) -> Any:
    """Return the selected baseline vectors in wavelengths.

    The division runs on the host and the backend receives its result, so every
    backend starts the phase from the same bits. XLA compiles a division by
    one scalar as a multiplication by its reciprocal, which rounds twice; the
    phase argument then carries that rounding times its number of turns.

    Parameters
    ----------
    baseline_vectors_m : array
        ``(n_baselines, 3)`` local ENU baseline vectors in metres, on the host.
    wavelength_m : float
        The observing wavelength, ``c / nu``.
    backend : ArrayBackend
        The backend that receives the quotient.

    Returns
    -------
    array
        ``(n_baselines, 3)`` in the backend's array domain, in the dtype of the
        input.
    """
    return backend.asarray(np.asarray(baseline_vectors_m) / wavelength_m)


def geometric_phase(
    *,
    uvw_wavelengths: Any,
    dir_l: Any,
    dir_m: Any,
    dir_n: Any,
    backend: Any,
    phase_center_enu: Any = None,
) -> Any:
    """Return ``exp(-2*pi*i*b.(s - s0)/lambda)`` for every baseline.

    With ``phase_center_enu`` left at ``None`` the centre is the fixed local
    zenith and the argument is the zenith-drift ``u*l + v*m + w*(n - 1)``,
    evaluated exactly as it always was.  With a tracked centre's ENU unit
    vector ``s0 = (l0, m0, n0)`` it is ``u*(l - l0) + v*(m - m0) + w*(n - n0)``:
    the same quantity with the zenith replaced, differenced before it is
    multiplied so a direction equal to ``s0`` gives exactly zero.

    Parameters
    ----------
    uvw_wavelengths : array
        ``(n_baselines, 3)`` baseline vectors in wavelengths, from
        :func:`uvw_in_wavelengths`, or ``(n_baselines, n_cells, 3)`` for a batch
        of cells (one channel of one time step each).
    dir_l, dir_m, dir_n : array
        ``(n_dir,)`` direction cosines in the backend's array domain, or
        ``(n_cells, n_dir)`` when the cells of a batch have their own.
    backend : ArrayBackend
        The backend whose ``exp`` evaluates the phase.
    phase_center_enu : sequence of three floats, optional
        The tracked phase centre's ENU unit vector at this time step, an
        ``(n_cells, 3)`` array of one per cell, or ``None`` for zenith drift.

    Returns
    -------
    array
        ``(n_baselines, n_dir)`` or ``(n_baselines, n_cells, n_dir)``
        ``complex128`` phase factors.

    Notes
    -----
    The phase path is ``float64`` under every precision configuration: every
    input is brought to ``float64`` here, so the phase argument is formed in
    ``float64`` and the phasor is ``complex128`` whatever dtype a caller
    passes.  The argument grows with baseline length, so its absolute rounding
    error in ``float32`` (about ``6e-8`` of its value) would grow with it.
    """
    real = np.float64
    uvw = backend.asarray(uvw_wavelengths, dtype=real)
    bl_u = uvw[..., 0:1]
    bl_v = uvw[..., 1:2]
    bl_w = uvw[..., 2:3]
    dir_l = backend.asarray(dir_l, dtype=real)
    dir_m = backend.asarray(dir_m, dtype=real)
    dir_n = backend.asarray(dir_n, dtype=real)
    if phase_center_enu is None:
        b_dot_s = bl_u * dir_l + bl_v * dir_m + bl_w * (dir_n - 1.0)
    else:
        if np.ndim(phase_center_enu) == 1:
            l0, m0, n0 = (float(value) for value in phase_center_enu)
        else:
            centre = backend.asarray(phase_center_enu, dtype=real)
            l0, m0, n0 = centre[..., 0:1], centre[..., 1:2], centre[..., 2:3]
        b_dot_s = bl_u * (dir_l - l0) + bl_v * (dir_m - m0) + bl_w * (dir_n - n0)
    return backend.exp(-2j * np.pi * b_dot_s)
