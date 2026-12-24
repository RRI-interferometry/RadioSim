"""Run identifiers: sortable, unique without coordination, safe as file names.

A run id is ``YYYYMMDDTHHMMSSmmmZ-<16 base32 characters>``:

- the first part is the UTC instant the id was made, to the millisecond and
  fixed width, so lexical order is time order;
- the second part is 80 random bits from :mod:`secrets` in lower-case
  Crockford base32 (no ``i``, ``l``, ``o``, ``u``), so two machines that make
  an id in the same millisecond collide with probability ``2**-80`` per pair.

Only ``T`` and ``Z`` are upper case and the random part is lower case, so the
id is one string on a case-insensitive file system too.
"""

from __future__ import annotations

import re
import secrets
from datetime import UTC, datetime

__all__ = ["InvalidRunIdError", "new_run_id", "validate_run_id"]

_CROCKFORD = "0123456789abcdefghjkmnpqrstvwxyz"
_RANDOM_BITS = 80
_RANDOM_CHARS = _RANDOM_BITS // 5
_RUN_ID = re.compile(r"\d{8}T\d{9}Z-[0-9abcdefghjkmnpqrstvwxyz]{16}\Z")


class InvalidRunIdError(ValueError):
    """A string is not a RadioSim run id."""


def new_run_id(*, now: datetime | None = None) -> str:
    """Return a fresh run id; ``now`` (aware) fixes the time part for tests."""
    instant = datetime.now(UTC) if now is None else now.astimezone(UTC)
    stamp = instant.strftime("%Y%m%dT%H%M%S") + f"{instant.microsecond // 1000:03d}Z"
    value = int.from_bytes(secrets.token_bytes(_RANDOM_BITS // 8), "big")
    chars: list[str] = []
    for _ in range(_RANDOM_CHARS):
        chars.append(_CROCKFORD[value & 0x1F])
        value >>= 5
    return f"{stamp}-{''.join(reversed(chars))}"


def validate_run_id(value: object) -> str:
    """Return ``value`` if it is a run id, else raise :class:`InvalidRunIdError`."""
    if not isinstance(value, str) or _RUN_ID.fullmatch(value) is None:
        raise InvalidRunIdError(
            f"{value!r} is not a RadioSim run id "
            "(YYYYMMDDTHHMMSSmmmZ- followed by 16 base32 characters)"
        )
    return value
