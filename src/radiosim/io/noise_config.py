"""Strict typed loader for the ``noise:`` configuration section.

The section is optional.  An absent section means the run adds no thermal
noise, and it leaves every fingerprint of the run unchanged.  There is no
``enabled: false``: delete the section instead.

Every choice the physics does not settle is required, with no default:

* ``seed`` keys the counter-based generator.
* ``generator`` names the generator and its normal transform.
* ``model`` names the noise model.  Only ``independent`` exists.
* ``receiver`` gives the receiver as a per-receptor SEFD in Jy or as a
  receiver temperature in K with an effective area in m^2.
* ``sky_temperature`` says whether the system power includes the sky as seen
  through the run's own beam (``run_autocorrelations``) or only the receiver
  (``excluded``).
* ``autocorrelations`` says what published autocorrelations get: noise plus
  the receiver-power bias (``noise_and_receiver_bias``, as OSKAR does) or the
  bias only (``receiver_bias_only``, as hera_sim does).  It is required when
  the selection can publish autocorrelations and refused when it is
  ``cross``.
* ``store_noiseless`` says whether the result also keeps the noiseless cube.
* ``weights_export`` says what UVFITS and Measurement Set weights mean:
  ``sample_count`` writes the sample count (1); ``inverse_variance`` writes
  ``1/sigma_part^2``, with ``sigma_part`` the noise sigma of one real or
  imaginary part (CASA's ``SIGMA``).  Either way the Measurement Set
  ``SIGMA`` columns hold ``sigma_part``.

``bandwidth_factor`` is optional.  Without it the noise bandwidth is the
channel width; with it the noise bandwidth is the channel width times the
factor.

A receiver quantity is a number, an inline table, or a file.  An inline
table has an array-wide ``default`` and per-antenna overrides keyed by antenna
number, and each value is a number or a frequency table.  A file is a CSV
table with the columns ``antenna_number,frequency_hz,value``, where ``*``
in the antenna column means every antenna not listed and ``*`` in the
frequency column means every channel.  A frequency table maps to the run's
channels by the explicit ``interpolation`` (``exact`` or ``linear``); no
table is ever extrapolated.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Self, cast

from pydantic import Field, field_validator, model_validator

from radiosim.io.model_base import StrictFrozenModel

#: The one generator this release implements: Philox4x32-10 keyed per run by
#: the seed, counted per cell, with RadioSim's own float64 Box-Muller.
NOISE_GENERATOR_ID: Literal["radiosim.philox4x32-10.box-muller.v1"] = (
    "radiosim.philox4x32-10.box-muller.v1"
)

_StrictPositiveFloat = Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0.0)]
#: Seeds are non-negative and below 2**63 so every file format and JSON reader
#: can carry them exactly.
_Seed = Annotated[int, Field(strict=True, ge=0, lt=2**63)]
#: Antenna numbers enter the generator counter in 30 bits.
_AntennaNumber = Annotated[int, Field(strict=True, ge=0, lt=2**30)]
#: The one text form of an antenna-number key: decimal, no sign, no leading
#: zero.
_CANONICAL_ANTENNA_KEY = re.compile(r"0|[1-9][0-9]*")


class FrequencyTableConfig(StrictFrozenModel):
    """Values at strictly increasing frequencies, for one antenna or all."""

    frequencies_hz: tuple[_StrictPositiveFloat, ...] = Field(min_length=1)
    values: tuple[_StrictPositiveFloat, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check_table(self) -> Self:
        if len(self.frequencies_hz) != len(self.values):
            raise ValueError("frequencies_hz and values must have equal lengths")
        if any(
            later <= earlier
            for earlier, later in zip(
                self.frequencies_hz, self.frequencies_hz[1:], strict=False
            )
        ):
            raise ValueError("frequencies_hz must be strictly increasing")
        return self


ReceiverValueConfig = _StrictPositiveFloat | FrequencyTableConfig


class ReceiverTableConfig(StrictFrozenModel):
    """A per-antenna and per-frequency receiver table, inline or from a file.

    Give either ``default`` and ``antennas`` (inline) or ``file``, not both.
    ``interpolation`` is required when an inline value is a frequency table
    and always for a file; it is refused when every inline value is a single
    number, because then nothing is interpolated.
    """

    default: ReceiverValueConfig | None = None
    antennas: dict[_AntennaNumber, ReceiverValueConfig] = Field(default_factory=dict)
    file: Path | None = None
    interpolation: Literal["exact", "linear"] | None = None

    @field_validator("antennas", mode="before")
    @classmethod
    def canonical_antenna_keys(cls, value: object) -> object:
        """Read antenna keys as integers, from integers or canonical text.

        YAML gives ``3:`` as the integer 3; a JSON document and a dumped
        configuration give the text ``"3"``.  Both name antenna 3.  Text must
        be the canonical decimal form (no sign, no leading zero, no space, no
        fraction), and two keys may not name the same antenna.
        """
        if not isinstance(value, Mapping):
            return value
        canonical: dict[int, object] = {}
        for key, item in cast(Mapping[object, object], value).items():
            if type(key) is int:
                number = key
            elif type(key) is str and _CANONICAL_ANTENNA_KEY.fullmatch(key):
                number = int(key)
            else:
                raise ValueError(
                    f"antenna key {key!r} is not an antenna number; write a "
                    "non-negative integer such as 3"
                )
            if number in canonical:
                raise ValueError(f"antenna {number} is given more than once")
            canonical[number] = item
        return canonical

    @model_validator(mode="after")
    def check_form(self) -> Self:
        inline = self.default is not None or bool(self.antennas)
        if inline and self.file is not None:
            raise ValueError("give either default/antennas or file, not both")
        if not inline and self.file is None:
            raise ValueError("a receiver table needs default, antennas or file")
        if self.file is not None:
            if self.interpolation is None:
                raise ValueError(
                    "interpolation (exact or linear) is required for a file table"
                )
            return self
        values = [self.default, *self.antennas.values()]
        has_table = any(isinstance(value, FrequencyTableConfig) for value in values)
        if has_table and self.interpolation is None:
            raise ValueError(
                "interpolation (exact or linear) is required when a value is a "
                "frequency table"
            )
        if not has_table and self.interpolation is not None:
            raise ValueError(
                "interpolation applies only to frequency tables; every value here "
                "is a single number"
            )
        return self


ReceiverQuantityConfig = _StrictPositiveFloat | ReceiverTableConfig


class ReceiverConfig(StrictFrozenModel):
    """The receiver: a per-receptor SEFD, or a temperature and an area.

    ``sefd_per_receptor_jy`` is the SEFD of one receptor, never a Stokes I
    SEFD.  ``t_rx_k`` with ``effective_area_m2`` gives the same quantity as
    ``2 k_B T_rx / A_e`` in Jy.  Each antenna's two receptors share the value.
    """

    sefd_per_receptor_jy: ReceiverQuantityConfig | None = None
    t_rx_k: ReceiverQuantityConfig | None = None
    effective_area_m2: ReceiverQuantityConfig | None = None

    @model_validator(mode="after")
    def check_form(self) -> Self:
        given = [
            name
            for name in ("sefd_per_receptor_jy", "t_rx_k")
            if getattr(self, name) is not None
        ]
        if len(given) != 1:
            raise ValueError("give exactly one of sefd_per_receptor_jy and t_rx_k")
        if self.t_rx_k is not None and self.effective_area_m2 is None:
            raise ValueError("t_rx_k requires effective_area_m2")
        if self.sefd_per_receptor_jy is not None and self.effective_area_m2 is not None:
            raise ValueError(
                "effective_area_m2 applies only to t_rx_k; an SEFD already "
                "includes the area"
            )
        return self


class NoiseConfig(StrictFrozenModel):
    """The ``noise:`` section: additive thermal noise on the finished cube."""

    seed: _Seed
    generator: Literal["radiosim.philox4x32-10.box-muller.v1"]
    model: Literal["independent"]
    receiver: ReceiverConfig
    sky_temperature: Literal["run_autocorrelations", "excluded"]
    autocorrelations: (
        Literal["noise_and_receiver_bias", "receiver_bias_only"] | None
    ) = None
    bandwidth_factor: _StrictPositiveFloat | None = None
    store_noiseless: Annotated[bool, Field(strict=True)]
    weights_export: Literal["sample_count", "inverse_variance"]


__all__ = [
    "NOISE_GENERATOR_ID",
    "FrequencyTableConfig",
    "NoiseConfig",
    "ReceiverConfig",
    "ReceiverQuantityConfig",
    "ReceiverTableConfig",
    "ReceiverValueConfig",
]
