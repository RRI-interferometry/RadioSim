"""Strict typed loader for the ``noise:`` configuration section.

The section is optional.  An absent section means the run adds no thermal
noise, and it leaves every fingerprint of the run unchanged.  There is no
``enabled: false``: delete the section instead.

Every choice the physics does not settle is required, with no default:

* ``seed`` keys the counter-based generator.
* ``generator`` names the generator and its normal transform:
  ``radiosim.philox4x32-10.box-muller.v1``, RadioSim's own stream, or
  ``oskar.philox4x32-10.box-muller.v1``, the draws of an OSKAR run with the
  same seed.  The second takes only what one OSKAR run can hold; see
  :func:`oskar_generator_conflicts`.
* ``model`` says what is correlated with what.  ``independent`` draws every
  correlation alone; ``baseline_covariance`` gives the four correlations of one
  baseline the covariance of a correlator's noise, the strong-source term
  included, and keeps different baselines independent; ``array_covariance``
  does so between every two correlations of the array.  The variance of each
  correlation is the same under all three.
* ``receiver`` gives the receiver as a per-receptor SEFD in Jy or as a
  receiver temperature in K with an effective area in m^2, configured or
  derived from the run's own beam (``from_beam_solid_angle``).
* ``sky_temperature`` says whether the system power includes the sky as seen
  through the run's own beam (``run_autocorrelations``) or only the receiver
  (``excluded``).
* ``autocorrelations`` says what published autocorrelations get: noise plus
  the receiver-power bias (``noise_and_receiver_bias``, as OSKAR does) or the
  bias only (``receiver_bias_only``, as hera_sim does).  The OSKAR generator
  takes two values of its own instead: ``oskar_noise_and_bias`` (OSKAR's bias,
  ``sqrt(2)`` times the one above) and ``oskar_noise_only`` (what an OSKAR
  drift scan writes).  The field is required when the selection can publish
  autocorrelations and refused when it is ``cross``.
* ``store_noiseless`` says whether the result also keeps the noiseless cube.
* ``weights_export`` says what UVFITS and Measurement Set weights mean:
  ``sample_count`` writes the sample count (1); ``inverse_variance`` writes
  ``1/sigma_part^2``, with ``sigma_part`` the noise sigma of one real or
  imaginary part (CASA's ``SIGMA``).  Either way the Measurement Set
  ``SIGMA`` columns hold ``sigma_part``.

``bandwidth_factor`` is optional.  Without it the noise bandwidth is the
channel width; with it the noise bandwidth is the channel width times the
factor.

A receiver quantity is a number, a receptor pair, an inline table, or a
file.  An inline table has an array-wide ``default`` and per-antenna overrides
keyed by antenna number, and each value is a number, a frequency table, or a
receptor pair.  A receptor pair names both receptors of one antenna by their
feed letters, ``x`` and ``y`` for a linear antenna or ``r`` and ``l`` for a
circular one, each a number or a frequency table; a pair always gives both
receptors, so one antenna's value is either shared by its two receptors or
given for each, never half of each.  A per-antenna entry replaces the default
whole.  A file is a CSV table with the columns
``antenna_number,frequency_hz,value``, or ``antenna_number,receptor,
frequency_hz,value`` with ``receptor`` one feed letter or ``*`` for both,
where ``*`` in the antenna column means every antenna not listed and ``*`` in
the frequency column means every channel.  A frequency table maps to the run's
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

#: RadioSim's own generator: Philox4x32-10 keyed per run by the seed, counted
#: per cell, with RadioSim's own float64 Box-Muller.
NOISE_GENERATOR_ID: Literal["radiosim.philox4x32-10.box-muller.v1"] = (
    "radiosim.philox4x32-10.box-muller.v1"
)

#: The generator of OSKAR's ``pol_mode Full`` visibility noise, with OSKAR's
#: key, counters and Box-Muller.
OSKAR_NOISE_GENERATOR_ID: Literal["oskar.philox4x32-10.box-muller.v1"] = (
    "oskar.philox4x32-10.box-muller.v1"
)
#: The autocorrelation choices that belong to the OSKAR generator alone.
OSKAR_AUTOCORRELATION_MODES: tuple[str, ...] = (
    "oskar_noise_and_bias",
    "oskar_noise_only",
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


class FrequencyTableConfig(StrictFrozenModel, frozen=True):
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


ReceptorValueConfig = _StrictPositiveFloat | FrequencyTableConfig

#: The feed letters of each receptor basis, in receptor order.
RECEPTOR_FEED_PAIRS: tuple[tuple[str, str], ...] = (("x", "y"), ("r", "l"))


class PerReceptorValueConfig(StrictFrozenModel, frozen=True):
    """Separate values for the two receptors of one antenna.

    Give ``x`` and ``y`` (a linear antenna) or ``r`` and ``l`` (a circular
    one): always both letters of one pair, never a single receptor and never
    letters of two bases.  Which pair applies is checked against each
    antenna's resolved receptor basis when the run resolves the table.
    """

    x: ReceptorValueConfig | None = None
    y: ReceptorValueConfig | None = None
    r: ReceptorValueConfig | None = None
    l: ReceptorValueConfig | None = None  # noqa: E741

    @model_validator(mode="after")
    def check_pair(self) -> Self:
        given = tuple(
            letter
            for letter in ("x", "y", "r", "l")
            if getattr(self, letter) is not None
        )
        if given not in RECEPTOR_FEED_PAIRS:
            raise ValueError(
                "a receptor pair gives exactly x and y (linear) or r and l "
                f"(circular); got {list(given)}"
            )
        return self

    @property
    def feeds(self) -> tuple[str, str]:
        """Return the two feed letters this pair gives, in receptor order."""
        return ("x", "y") if self.x is not None else ("r", "l")

    def values(self) -> tuple[ReceptorValueConfig, ReceptorValueConfig]:
        """Return the two receptors' values in receptor order."""
        first, second = self.feeds
        return (
            cast(ReceptorValueConfig, getattr(self, first)),
            cast(ReceptorValueConfig, getattr(self, second)),
        )


ReceiverValueConfig = (
    _StrictPositiveFloat | FrequencyTableConfig | PerReceptorValueConfig
)


def _no_antenna_receiver_values() -> dict[int, ReceiverValueConfig]:
    return {}


def _has_frequency_table(value: ReceiverValueConfig | None) -> bool:
    if isinstance(value, FrequencyTableConfig):
        return True
    if isinstance(value, PerReceptorValueConfig):
        return any(isinstance(item, FrequencyTableConfig) for item in value.values())
    return False


class ReceiverTableConfig(StrictFrozenModel, frozen=True):
    """A per-antenna and per-frequency receiver table, inline or from a file.

    Give either ``default`` and ``antennas`` (inline) or ``file``, not both.
    ``interpolation`` is required when an inline value is a frequency table
    and always for a file; it is refused when every inline value is a single
    number, because then nothing is interpolated.
    """

    default: ReceiverValueConfig | None = None
    antennas: dict[_AntennaNumber, ReceiverValueConfig] = Field(
        default_factory=_no_antenna_receiver_values
    )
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
        has_table = any(_has_frequency_table(value) for value in values)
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


ReceiverQuantityConfig = (
    _StrictPositiveFloat | PerReceptorValueConfig | ReceiverTableConfig
)

#: The effective area derived from the run's own beam: ``A_e = lambda^2 /
#: Omega`` per antenna, receptor and channel (see
#: :func:`radiosim.core.noise.beam_effective_area_m2`).
BEAM_SOLID_ANGLE_AREA: Literal["from_beam_solid_angle"] = "from_beam_solid_angle"


class ReceiverConfig(StrictFrozenModel, frozen=True):
    """The receiver: a per-receptor SEFD, or a temperature and an area.

    ``sefd_per_receptor_jy`` is the SEFD of one receptor, never a Stokes I
    SEFD.  ``t_rx_k`` with ``effective_area_m2`` gives the same quantity as
    ``2 k_B T_rx / A_e`` in Jy.  ``effective_area_m2`` is a configured area or
    ``from_beam_solid_angle``, the area the run's own beam implies.  A value
    shared by an antenna's two receptors and a receptor pair are both
    accepted, per antenna.
    """

    sefd_per_receptor_jy: ReceiverQuantityConfig | None = None
    t_rx_k: ReceiverQuantityConfig | None = None
    effective_area_m2: (
        ReceiverQuantityConfig | Literal["from_beam_solid_angle"] | None
    ) = None
    #: With ``from_beam_solid_angle`` and a ``beams.aperture_physics`` block:
    #: integrate the modified pattern (``in_pattern``) or the unmodified ideal
    #: aperture's (``divided_out``).  Required exactly then; see
    #: :func:`radiosim.core.noise.aperture_physics_choice`.
    aperture_physics: Literal["in_pattern", "divided_out"] | None = None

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
        for name in ("sefd_per_receptor_jy", "t_rx_k", "effective_area_m2"):
            value = getattr(self, name)
            if isinstance(value, PerReceptorValueConfig) and _has_frequency_table(
                value
            ):
                raise ValueError(
                    f"{name}: a receptor pair with a frequency table needs "
                    "interpolation; write it as the default of a table with "
                    "interpolation"
                )
        if (
            self.aperture_physics is not None
            and self.effective_area_m2 != BEAM_SOLID_ANGLE_AREA
        ):
            raise ValueError(
                "aperture_physics applies only to effective_area_m2: "
                "from_beam_solid_angle"
            )
        if self.sefd_per_receptor_jy is not None and self.effective_area_m2 is not None:
            raise ValueError(
                "effective_area_m2 applies only to t_rx_k; an SEFD already "
                "includes the area"
            )
        return self


class NoiseConfig(StrictFrozenModel, frozen=True):
    """The ``noise:`` section: additive thermal noise on the finished cube."""

    seed: _Seed
    generator: Literal[
        "radiosim.philox4x32-10.box-muller.v1",
        "oskar.philox4x32-10.box-muller.v1",
    ]
    model: Literal["independent", "baseline_covariance", "array_covariance"]
    receiver: ReceiverConfig
    sky_temperature: Literal["run_autocorrelations", "excluded"]
    autocorrelations: (
        Literal[
            "noise_and_receiver_bias",
            "receiver_bias_only",
            "oskar_noise_and_bias",
            "oskar_noise_only",
        ]
        | None
    ) = None
    bandwidth_factor: _StrictPositiveFloat | None = None
    store_noiseless: Annotated[bool, Field(strict=True)]
    weights_export: Literal["sample_count", "inverse_variance"]


def oskar_generator_conflicts(noise: NoiseConfig) -> tuple[tuple[str, str, str], ...]:
    """Return the ``noise:`` choices that the chosen generator cannot take.

    Each entry is ``(path, code, message)``.  Under the OSKAR generator these
    are the choices no OSKAR run can hold; under RadioSim's own generator, the
    autocorrelation choices that mean OSKAR's formulas.
    """
    conflicts: list[tuple[str, str, str]] = []
    if noise.generator != OSKAR_NOISE_GENERATOR_ID:
        if noise.autocorrelations in OSKAR_AUTOCORRELATION_MODES:
            conflicts.append(
                (
                    "noise.autocorrelations",
                    "noise_autocorrelations_need_oskar_generator",
                    f"{noise.autocorrelations!r} is what OSKAR writes and needs "
                    f"generator {OSKAR_NOISE_GENERATOR_ID!r}; use "
                    "'noise_and_receiver_bias' or 'receiver_bias_only'",
                )
            )
        return tuple(conflicts)
    if noise.model != "independent":
        conflicts.append(
            (
                "noise.model",
                "noise_oskar_model",
                f"OSKAR draws every correlation alone, so its generator takes "
                f"model 'independent' and not {noise.model!r}",
            )
        )
    if noise.sky_temperature != "excluded":
        conflicts.append(
            (
                "noise.sky_temperature",
                "noise_oskar_sky_temperature",
                "OSKAR takes one fixed rms per station and channel and never adds "
                "the simulated sky to it; its generator needs sky_temperature "
                "'excluded', with any sky contribution inside the receiver values",
            )
        )
    if (
        noise.autocorrelations is not None
        and noise.autocorrelations not in OSKAR_AUTOCORRELATION_MODES
    ):
        conflicts.append(
            (
                "noise.autocorrelations",
                "noise_oskar_autocorrelations",
                f"OSKAR does not write {noise.autocorrelations!r} autocorrelations; "
                "use 'oskar_noise_and_bias' (a run with channel_bandwidth_hz and "
                "time_average_sec set, not a drift scan) or 'oskar_noise_only' (a "
                "drift scan, or either of the two settings zero)",
            )
        )
    if noise.seed >= 2**32:
        conflicts.append(
            (
                "noise.seed",
                "noise_oskar_seed",
                "OSKAR keys its generator with an unsigned 32-bit seed; give a "
                "seed below 2**32",
            )
        )
    return tuple(conflicts)


__all__ = [
    "BEAM_SOLID_ANGLE_AREA",
    "NOISE_GENERATOR_ID",
    "OSKAR_AUTOCORRELATION_MODES",
    "OSKAR_NOISE_GENERATOR_ID",
    "RECEPTOR_FEED_PAIRS",
    "FrequencyTableConfig",
    "NoiseConfig",
    "PerReceptorValueConfig",
    "ReceiverConfig",
    "ReceiverQuantityConfig",
    "ReceiverTableConfig",
    "ReceiverValueConfig",
    "ReceptorValueConfig",
    "oskar_generator_conflicts",
]
