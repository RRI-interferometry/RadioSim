"""Cold-plasma constants of the ionospheric term, derived from CODATA values.

The phase refractive index of a cold plasma is ``n = 1 - K N_e / nu^2`` with

    K = e^2 / (8 pi^2 eps_0 m_e) = 40.308193 m^3 s^-2

(half the squared plasma frequency per unit electron density; the textbook
``40.308`` is this number rounded to five digits, 4.8e-6 low).  It is
computed here from the elementary charge (exact by definition of the SI) and
the CODATA 2022 vacuum permittivity and electron mass, whose relative standard
uncertainties are 1.6e-10 and 3.1e-10.

The values are written out rather than read from a library so that a library
upgrade to another CODATA adjustment cannot move a simulated phase; the tests
compare them with ``scipy.constants``.
"""

from __future__ import annotations

import math
from typing import Final

__all__ = [
    "ELECTRON_MASS_KG",
    "ELEMENTARY_CHARGE_C",
    "FARADAY_CONSTANT_RAD_PER_T",
    "PLASMA_REFRACTION_CONSTANT_M3_PER_S2",
    "SPEED_OF_LIGHT_M_PER_S",
    "TECU_PER_M2",
    "TEC_PHASE_CONSTANT_HZ_PER_TECU",
    "VACUUM_PERMITTIVITY_F_PER_M",
]

#: The speed of light in vacuum, in metres per second.
#:
#: Written out rather than imported from
#: ``radiosim.core.sky.containers.constants``, which holds the same exact value:
#: importing anything from ``radiosim.core.sky`` pulls that package's whole
#: ``__init__`` chain -- loaders, and through them a network client library --
#: into every import of ``radiosim.core.jones``, and
#: ``tests/unit/test_core/test_tier3_beam_cleanup.py`` pins the Jones package's
#: freedom from exactly that.  The duplication is safe because ``c`` is *defined*
#: to be this integer by the SI, not measured, and the two constants are asserted
#: equal in the ``Z`` tests so a divergence could not go unnoticed.
SPEED_OF_LIGHT_M_PER_S: Final[float] = 299_792_458.0

#: ``e``, exact in the SI since 2019.
ELEMENTARY_CHARGE_C: Final[float] = 1.602176634e-19

#: ``eps_0``, CODATA 2022.
VACUUM_PERMITTIVITY_F_PER_M: Final[float] = 8.8541878188e-12

#: ``m_e``, CODATA 2022.
ELECTRON_MASS_KG: Final[float] = 9.1093837139e-31

#: One TEC unit in electrons per square metre.
TECU_PER_M2: Final[float] = 1.0e16

#: ``K`` of ``n = 1 - K N_e / nu^2``: ``e^2 / (8 pi^2 eps_0 m_e)``.
PLASMA_REFRACTION_CONSTANT_M3_PER_S2: Final[float] = ELEMENTARY_CHARGE_C**2 / (
    8.0 * math.pi**2 * VACUUM_PERMITTIVITY_F_PER_M * ELECTRON_MASS_KG
)

#: ``k_TEC``: the dispersive phase constant in Hz per TECU, so that
#: ``phi = +2 pi k_TEC sTEC / nu`` with ``sTEC`` in TECU.
#:
#: The magnitude of the ionospheric excess path is ``K TEC / nu^2`` metres with
#: ``TEC`` in electrons m^-2 (TMS eq. 13.128) -- negative for the phase,
#: positive for the group -- and a path ``L`` is a phase ``2 pi nu L / c``, so
#: the constant is ``K * 1e16 / c = 1.34453659e9``.  The sign is not in the
#: constant; see :mod:`radiosim.core.jones.ionosphere` for why the phase it
#: multiplies is positive.
TEC_PHASE_CONSTANT_HZ_PER_TECU: Final[float] = (
    PLASMA_REFRACTION_CONSTANT_M3_PER_S2 * TECU_PER_M2 / SPEED_OF_LIGHT_M_PER_S
)

#: ``K_F`` of ``RM = K_F Int n_e B_par dl``: ``e^3 / (8 pi^2 eps_0 m_e^2 c^3) =
#: 2.6312e-13`` rad m^-2 per (m^-3 T m), so ``K_F`` times a column in m^-2 is in
#: rad m^-2 per tesla.
FARADAY_CONSTANT_RAD_PER_T: Final[float] = ELEMENTARY_CHARGE_C**3 / (
    8.0
    * math.pi**2
    * VACUUM_PERMITTIVITY_F_PER_M
    * ELECTRON_MASS_KG**2
    * SPEED_OF_LIGHT_M_PER_S**3
)
