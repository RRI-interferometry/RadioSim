"""The one YAML loader every RadioSim document read uses.

PyYAML's ``SafeLoader`` implements the YAML 1.1 implicit typing rules, two of
which silently change a number a user wrote:

* **Sexagesimal (base-60) numbers.**  An unquoted ``21:25`` is the integer
  ``21 * 60 + 25 = 1285`` and ``-30:43:17.5`` the float ``-110597.5``.  A site
  longitude written in degrees and minutes therefore arrived as ``1285``
  degrees, which the old longitude wrap moved to ``-155`` degrees -- a valid
  but wrong site, with no error.
* **Leading-zero octal integers.**  An unquoted ``010`` is the integer ``8``.
  (``08`` and ``09`` are not octal and were already read as strings, so the
  leading-zero spelling never had one consistent meaning.)

:class:`RadioSimYamlLoader` is ``SafeLoader`` with exactly those two implicit
forms removed.  Such a scalar is resolved as a plain string, which every
numeric configuration field then rejects with a schema error naming the
field; RadioSim does not parse sexagesimal angles, so the remedy is to write
decimal degrees (``21:25`` is ``21.416667``).  An explicit tag (``!!int 010``)
still means what the YAML 1.1 tag says.

Everything else resolves exactly as under ``SafeLoader``: decimal integers
(``0``, ``-7``, ``1_000``), hexadecimal ``0x..`` and binary ``0b..`` integers,
floats with a decimal point (``1.5``, ``-0.25``, ``1.0e+8``, ``.5``), ``.inf``
and ``.nan`` (which the strict finite fields reject), the YAML 1.1 booleans
(``true``/``false``, ``yes``/``no``, ``on``/``off`` in their three case forms),
``null``/``~``, timestamps and ``<<`` merge keys.  In particular a float
without a decimal point such as ``1e8`` remains a string, as it always was
under PyYAML, and is converted by the fields that accept text numbers.

The YAML 1.1 booleans were kept on purpose.  ``yes``/``no``/``on``/``off``
reach a configuration value only as a boolean; every boolean field takes it
as meant, and every text or numeric field rejects a boolean rather than
reading it as ``"yes"`` or ``1``, so no value can change silently.
"""

from __future__ import annotations

import re
from typing import IO, Any

import yaml

__all__ = ["RadioSimYamlLoader", "safe_load"]

_INT_TAG = "tag:yaml.org,2002:int"
_FLOAT_TAG = "tag:yaml.org,2002:float"

#: ``SafeLoader``'s YAML 1.1 integer pattern without its octal
#: (``0[0-7_]+``) and sexagesimal (``[1-9][0-9_]*(:[0-5]?[0-9])+``) branches.
_INT_PATTERN = re.compile(
    r"""^(?:[-+]?0b[0-1_]+
    |[-+]?(?:0|[1-9][0-9_]*)
    |[-+]?0x[0-9a-fA-F_]+)$""",
    re.X,
)

#: ``SafeLoader``'s YAML 1.1 float pattern without its sexagesimal
#: (``[0-9][0-9_]*(:[0-5]?[0-9])+\.[0-9_]*``) branch.
_FLOAT_PATTERN = re.compile(
    r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?
    |\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?
    |[-+]?\.(?:inf|Inf|INF)
    |\.(?:nan|NaN|NAN))$""",
    re.X,
)


class RadioSimYamlLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` without YAML 1.1 sexagesimal and octal numbers."""


def _install_resolvers() -> None:
    # ``yaml_implicit_resolvers`` maps a first character to an ordered list of
    # ``(tag, regexp)`` pairs.  Copy SafeLoader's table (never mutate the shared
    # class attribute) and swap the int and float patterns in place, so the
    # resolution order of every other tag is unchanged.
    replacement: dict[str, re.Pattern[str]] = {
        _INT_TAG: _INT_PATTERN,
        _FLOAT_TAG: _FLOAT_PATTERN,
    }
    table: dict[Any, list[tuple[str, re.Pattern[str] | None]]] = {}
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items():
        rebuilt: list[tuple[str, re.Pattern[str] | None]] = []
        for tag, regexp in resolvers:
            rebuilt.append((tag, replacement.get(tag, regexp)))
        table[first] = rebuilt
    RadioSimYamlLoader.yaml_implicit_resolvers = table


_install_resolvers()


def safe_load(stream: str | bytes | IO[str] | IO[bytes]) -> Any:
    """Parse one YAML document with :class:`RadioSimYamlLoader`.

    Examples
    --------
    >>> safe_load("longitude_deg: 21:25")
    {'longitude_deg': '21:25'}
    >>> safe_load("seed: 010")
    {'seed': '010'}
    >>> safe_load("a: 21.4283\\nb: -7\\nc: 1.0e+8\\nd: yes\\ne: .inf")
    {'a': 21.4283, 'b': -7, 'c': 100000000.0, 'd': True, 'e': inf}
    """
    return yaml.load(stream, Loader=RadioSimYamlLoader)
