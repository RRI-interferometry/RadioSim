"""The VizieR host a catalogue load asks, as the user states it.

There is no default host. Every VizieR catalogue load, ``get_catalog_columns``
and the VizieR availability check take it from the ``vizier_host`` setting and
send every request to ``https://<vizier_host>/viz-bin/...``, whatever
astroquery's own configuration names and whether or not the host is on
astroquery's list of mirrors.
"""

from __future__ import annotations

import re

#: The name of the setting, as it appears in a call, a configuration and an
#: error message.
VIZIER_HOST_FIELD = "vizier_host"

# A host name, optionally with a port: labels of letters, digits and hyphens
# separated by dots. No scheme, path, user or whitespace.
_HOST_RE = re.compile(
    r"^(?=.{1,253}(?::\d{1,5})?$)"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*"
    r"(?::\d{1,5})?$"
)


def validate_vizier_host(value: object, *, where: str = VIZIER_HOST_FIELD) -> str:
    """Return the stated VizieR host, or raise naming the setting.

    ``value`` must be a host name such as ``"vizier.cfa.harvard.edu"``,
    optionally with a port, and nothing else: no ``https://``, no path. A
    missing value (``None``) raises too, since there is no default host.
    """
    if value is None:
        raise ValueError(
            f"{where} is required to load a VizieR catalogue: name the VizieR "
            "server to ask, for example 'vizier.cfa.harvard.edu' (CfA) or "
            "'vizier.cds.unistra.fr' (CDS). There is no default."
        )
    if not isinstance(value, str) or not _HOST_RE.fullmatch(value):
        raise ValueError(
            f"{where} must be a host name such as 'vizier.cfa.harvard.edu' "
            f"(no scheme, path or spaces), got {value!r}."
        )
    return value
