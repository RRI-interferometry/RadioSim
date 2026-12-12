"""Network connectivity detection for RadioSim.

Provides utilities to check internet connectivity and reachability of
specific services (VizieR, CASDA, pygdsm data, PySM3 data) that RadioSim
depends on for sky model downloads.
"""

from __future__ import annotations

import importlib
import inspect
import re
import socket
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any, cast

from radiosim.utils.logging import get_logger
from radiosim.utils.vizier_host import validate_vizier_host

logger = get_logger("radiosim.utils.network")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SERVICE_TIMEOUT = 3.0
_CACHE_TTL = 300.0  # seconds

SERVICE_ENDPOINTS: dict[str, tuple[str | None, int]] = {
    # VizieR has no default host: it is probed at the host the caller states
    # (the ``vizier_host`` setting of the load), see :func:`service_endpoint`.
    "vizier": (None, 443),
    "casda": ("casda.csiro.au", 443),
    # The server pygdsm asks first (Zenodo is its fallback). The Haslam map is
    # on another server, see :func:`pygdsm_data_host`.
    "pygdsm_data": ("apps.datacentral.org.au", 443),
    "pysm3_data": ("portal.nersc.gov", 443),
}

# Services whose data files stay in a local cache once downloaded, so a load
# can succeed without the network.
CACHED_DATA_SERVICES: frozenset[str] = frozenset({"pygdsm_data", "pysm3_data"})

_HASLAM_DATA_HOST = "lambda.gsfc.nasa.gov"


def pygdsm_data_host(model: str) -> str:
    """The host pygdsm downloads the data of ``model`` from first."""
    if model.lower() == "haslam":
        return _HASLAM_DATA_HOST
    host = SERVICE_ENDPOINTS["pygdsm_data"][0]
    assert host is not None
    return host


# Maps source kind -> the services that kind needs.  A kind can need more than
# one: ``realistic_foreground`` dispatches to a diffuse model and to a VizieR
# catalog, so it declares both.
_SKY_MODEL_SERVICES_CACHE: dict[str, tuple[str, ...]] | None = None


def get_sky_model_services() -> dict[str, tuple[str, ...]]:
    """Return the source-kind -> required-network-services mapping.

    Returns
    -------
    dict[str, tuple[str, ...]]
        One entry per registered loader that needs the network at all, mapped
        to every service it can reach -- including services it reaches only
        through another loader it dispatches to.
    """
    global _SKY_MODEL_SERVICES_CACHE
    if _SKY_MODEL_SERVICES_CACHE is None:
        from radiosim.core.sky.registry import loader_registry

        _SKY_MODEL_SERVICES_CACHE = loader_registry.network_services()
    return _SKY_MODEL_SERVICES_CACHE


# Human-readable display names for services.
SERVICE_DISPLAY_NAMES: dict[str, str] = {
    "vizier": "VizieR",
    "casda": "CASDA",
    "pygdsm_data": "pygdsm data",
    "pysm3_data": "PySM3 data",
}

# ---------------------------------------------------------------------------
# NetworkStatus dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NetworkStatus:
    """Result of a network connectivity check.

    Attributes
    ----------
    internet : bool or None
        Whether any probed service host answered (None if none was probed).
        No host other than the services' own is ever probed.
    vizier : bool or None
        Whether VizieR is reachable (None if not checked).
    casda : bool or None
        Whether CASDA is reachable (None if not checked).
    pygdsm_data : bool or None
        Whether the pygdsm data host is reachable (None if not checked).
    pysm3_data : bool or None
        Whether NERSC portal (PySM3 data host) is reachable (None if not checked).
    timestamp : float
        Monotonic time when the check was performed.
    forced_offline : bool
        True if offline mode was forced via --offline flag or config.
    """

    internet: bool | None
    vizier: bool | None = None
    casda: bool | None = None
    pygdsm_data: bool | None = None
    pysm3_data: bool | None = None
    timestamp: float = field(default_factory=time.monotonic)
    forced_offline: bool = False

    @property
    def is_online(self) -> bool:
        """Whether the system is considered online.

        True when offline mode is not forced and a probed service answered.
        """
        return not self.forced_offline and self.internet is True

    def service_available(self, name: str) -> bool | None:
        """Get the availability of a named service.

        Parameters
        ----------
        name : str
            Service name (one of: vizier, casda, pygdsm_data, pysm3_data).

        Returns
        -------
        bool or None
            True/False if checked, None if not checked.

        Raises
        ------
        ValueError
            If the service name is unknown.
        """
        if name not in SERVICE_ENDPOINTS:
            raise ValueError(
                f"Unknown service {name!r}. "
                f"Known services: {', '.join(SERVICE_ENDPOINTS)}"
            )
        return getattr(self, name)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a plain dictionary."""
        return {
            "internet": self.internet,
            "vizier": self.vizier,
            "casda": self.casda,
            "pygdsm_data": self.pygdsm_data,
            "pysm3_data": self.pysm3_data,
            "timestamp": self.timestamp,
            "forced_offline": self.forced_offline,
            "is_online": self.is_online,
        }


# ---------------------------------------------------------------------------
# Module-level cache
# ---------------------------------------------------------------------------

_cached_status: NetworkStatus | None = None

# The resolved ``execution.offline`` value, installed once per process (and once
# per loader worker) by :func:`set_offline_policy`.  It is the single authority
# for every network gate below: an offline policy answers without a socket probe,
# so a forced-offline run can neither reach the network nor depend on the TTL
# cache having been populated first.
_offline_policy: bool = False


def set_offline_policy(offline: bool) -> None:
    """Install the process-wide offline policy for loader network gates.

    Called once by :meth:`radiosim.api.simulator.Simulator.setup` immediately
    after the network status is computed and before any loader runs, and once
    inside every loader worker so the policy survives a process boundary.
    """
    global _offline_policy
    if type(offline) is not bool:
        raise TypeError("offline must be a boolean")
    _offline_policy = offline


def offline_policy() -> bool:
    """Return the installed process-wide offline policy."""
    return _offline_policy


class CachedDataUnavailableError(ConnectionError):
    """The offline policy is on and a data file is not in the local cache."""


_cache_only_lock = threading.Lock()
_cache_only_depth = 0
_cache_only_previous = True


@contextmanager
def third_party_data_policy() -> Iterator[None]:
    """Hold astropy's downloader to the installed offline policy.

    pygdsm, PySM3 and healpy fetch their data files through
    ``astropy.utils.data``, which reads its cache first and consults
    ``allow_internet`` only for a file that is not there. Under the offline
    policy that switch is off inside this context, so a cached file is read
    and a missing one raises without a connection attempt. Without the policy
    nothing is changed, a user's own ``allow_internet`` setting included.

    The switch is process-wide and loaders run in threads, so overlapping
    contexts are counted: the first turns it off and the last restores it.
    """
    global _cache_only_depth, _cache_only_previous

    if not _offline_policy:
        yield
        return
    # astropy.utils.data ships no type information.
    conf: Any = importlib.import_module("astropy.utils.data").conf
    with _cache_only_lock:
        if _cache_only_depth == 0:
            _cache_only_previous = bool(conf.allow_internet)
            conf.allow_internet = False
        _cache_only_depth += 1
    try:
        yield
    finally:
        with _cache_only_lock:
            _cache_only_depth -= 1
            if _cache_only_depth == 0:
                conf.allow_internet = _cache_only_previous


# ---------------------------------------------------------------------------
# HTTP status errors
# ---------------------------------------------------------------------------


class HTTPStatusError(RuntimeError):
    """A server answered a request with an HTTP error status."""

    def __init__(self, status_code: int, server: str) -> None:
        self.status_code = status_code
        super().__init__(f"{server} answered {http_status_text(status_code)}")


# How astroquery's TAP client words an error answer; its ``HTTPError`` carries
# no response to read the status from.
_TAP_STATUS = re.compile(r"\AError (?P<status>[1-5]\d\d):")


def http_status_text(status_code: int) -> str:
    """``HTTP status 404 (Not Found)``; an unregistered code has no phrase."""
    try:
        return f"HTTP status {status_code} ({HTTPStatus(status_code).phrase})"
    except ValueError:
        return f"HTTP status {status_code}"


def http_error_status(error: BaseException) -> int | None:
    """The HTTP status an exception reports, or ``None`` if it reports none.

    Read from :class:`HTTPStatusError`, from the response of a ``requests``
    ``HTTPError``, from a ``urllib`` ``HTTPError``, and from the text of the
    ``HTTPError`` astroquery's TAP client raises.
    """
    if isinstance(error, HTTPStatusError):
        return error.status_code
    if type(error).__name__ != "HTTPError":
        return None
    response = getattr(error, "response", None)
    for status in (
        getattr(response, "status_code", None),
        getattr(error, "code", None),
    ):
        if isinstance(status, int):
            return status
    match = _TAP_STATUS.match(str(error))
    return None if match is None else int(match["status"])


# ---------------------------------------------------------------------------
# Low-level check
# ---------------------------------------------------------------------------


def _check_socket(host: str, port: int, timeout: float) -> bool:
    """Attempt a TCP connection to *host*:*port*.

    Returns True if the connection succeeds within *timeout* seconds,
    False otherwise.
    """
    try:
        conn = socket.create_connection((host, port), timeout=timeout)
        conn.close()
        logger.debug("Socket check %s:%d — reachable", host, port)
        return True
    except OSError:
        logger.debug("Socket check %s:%d — unreachable", host, port)
        return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def is_online(timeout: float = _SERVICE_TIMEOUT) -> bool:
    """Whether the network is allowed and one of RadioSim's services answers.

    The installed offline policy (:func:`set_offline_policy`) is consulted first
    and answers ``False`` without any socket probe.  Otherwise a cached result is
    used if available and not expired (TTL = 300 s), and else the services with
    a fixed host (:data:`SERVICE_ENDPOINTS`) are probed in turn until one
    answers. No other host is contacted; to ask about one service use
    :func:`check_service`.

    Parameters
    ----------
    timeout : float
        TCP connection timeout per host in seconds (default 3).

    Returns
    -------
    bool
        True if a service host appears reachable.
    """
    global _cached_status

    if _offline_policy:
        return False

    now = time.monotonic()
    if (
        _cached_status is not None
        and _cached_status.internet is not None
        and not _cached_status.forced_offline
        and (now - _cached_status.timestamp) < _CACHE_TTL
    ):
        return _cached_status.internet

    result = any(
        _check_socket(host, port, timeout)
        for host, port in SERVICE_ENDPOINTS.values()
        if host is not None
    )
    _cached_status = NetworkStatus(internet=result, timestamp=now)
    return result


def service_endpoint(service: str, *, host: str | None = None) -> tuple[str, int]:
    """Return the ``(host, port)`` a service is probed at.

    ``host`` replaces the service's fixed host of :data:`SERVICE_ENDPOINTS`.
    VizieR has none: its host is the ``vizier_host`` setting of the load,
    which must be given here, so the probe asks the server the query goes to.

    Raises
    ------
    ValueError
        If *service* is not a known service name, or it is ``"vizier"`` and
        ``host`` is not a stated VizieR host.
    """
    if service not in SERVICE_ENDPOINTS:
        raise ValueError(
            f"Unknown service {service!r}. "
            f"Known services: {', '.join(SERVICE_ENDPOINTS)}"
        )
    fixed_host, port = SERVICE_ENDPOINTS[service]
    if fixed_host is None:
        return validate_vizier_host(host), port
    return (fixed_host if host is None else host), port


def check_service(
    service: str, timeout: float = _SERVICE_TIMEOUT, *, host: str | None = None
) -> bool:
    """Check whether a specific service is reachable.

    The check is a TCP connection to the service's own host. A server that
    accepts it can still answer the request with an HTTP error status, which
    the loaders name when it happens.

    Parameters
    ----------
    service : str
        Service name (one of: vizier, casda, pygdsm_data, pysm3_data).
    timeout : float
        TCP connection timeout in seconds (default 3).
    host : str, optional
        The host to probe, at the service's port: the one the caller is about
        to query. Required for ``"vizier"``, which has no default host.

    Returns
    -------
    bool
        True if the service endpoint is reachable.

    Raises
    ------
    ValueError
        If *service* is not a known service name, or ``"vizier"`` is asked
        without a host.
    """
    if service not in SERVICE_ENDPOINTS:
        raise ValueError(
            f"Unknown service {service!r}. "
            f"Known services: {', '.join(SERVICE_ENDPOINTS)}"
        )
    probed_host, port = service_endpoint(service, host=host)
    if _offline_policy:
        return False
    return _check_socket(probed_host, port, timeout)


def check_all_services(
    timeout: float = _SERVICE_TIMEOUT, *, vizier_host: str | None = None
) -> NetworkStatus:
    """Check all known services, each at its own host.

    Always performs fresh checks (ignores cache) unless an offline policy is
    installed, in which case every endpoint is reported unavailable with no
    socket probe. Updates the module-level cache with the result.

    Parameters
    ----------
    timeout : float
        TCP connection timeout per endpoint in seconds (default 3).
    vizier_host : str, optional
        The VizieR server to probe. VizieR has no default host, so without
        one it is not checked (``NetworkStatus.vizier`` is ``None``).

    Returns
    -------
    NetworkStatus
        Full status with all fields populated.
    """
    global _cached_status

    now = time.monotonic()
    if _offline_policy:
        status = NetworkStatus(
            internet=False,
            timestamp=now,
            forced_offline=True,
            **dict.fromkeys(SERVICE_ENDPOINTS, False),
        )
        _cached_status = status
        return status

    service_results: dict[str, bool | None] = {}
    for name in SERVICE_ENDPOINTS:
        if name == "vizier" and vizier_host is None:
            service_results[name] = None
            continue
        host, port = service_endpoint(
            name, host=vizier_host if name == "vizier" else None
        )
        service_results[name] = _check_socket(host, port, timeout)

    status = NetworkStatus(
        internet=any(service_results.values()),
        timestamp=now,
        vizier=service_results["vizier"],
        casda=service_results["casda"],
        pygdsm_data=service_results["pygdsm_data"],
        pysm3_data=service_results["pysm3_data"],
    )
    _cached_status = status
    return status


def get_network_status(
    offline: bool = False,
    hosts: Mapping[str, Iterable[str]] | None = None,
    *,
    timeout: float = _SERVICE_TIMEOUT,
) -> NetworkStatus:
    """Get network status, respecting the offline flag.

    This is the primary entry point used by :class:`~radiosim.api.simulator.Simulator`.

    Parameters
    ----------
    offline : bool
        If True, return a forced-offline status with no network I/O.
    hosts : mapping of str to iterable of str, optional
        The hosts the run will ask, by service name
        (:func:`get_required_hosts`). Exactly these are probed. Without any,
        nothing is probed and ``internet`` is ``None``.
    timeout : float
        TCP connection timeout per host in seconds (default 3).

    Returns
    -------
    NetworkStatus
        Current network status. A service is reported reachable when every
        host given for it answered.
    """
    if offline:
        return NetworkStatus(
            internet=False,
            forced_offline=True,
            timestamp=time.monotonic(),
        )
    answers: dict[str, list[bool]] = {
        service: [
            check_service(service, timeout, host=host) for host in dict.fromkeys(named)
        ]
        for service, named in (hosts or {}).items()
    }
    probed = {service: results for service, results in answers.items() if results}
    return NetworkStatus(
        internet=(any(any(results) for results in probed.values()) if probed else None),
        timestamp=time.monotonic(),
        **{service: all(results) for service, results in probed.items()},
    )


def _option_mapping(value: object) -> Mapping[str, object]:
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else {}


def get_required_hosts(
    requests: Iterable[tuple[str, Mapping[str, object]]],
) -> dict[str, list[str]]:
    """The hosts a set of sky sources will ask, by service name.

    Parameters
    ----------
    requests : iterable of (str, mapping)
        ``(loader name or alias, options)`` of each source. VizieR's host is
        the source's own ``vizier_host``; pygdsm's depends on the model. For
        ``realistic_foreground`` the hosts are those of the diffuse model and
        the catalogue it names.

    Returns
    -------
    dict[str, list[str]]
        Every service a source asks, with no host where the source states
        none (a VizieR source without ``vizier_host``, which its loader
        refuses by name).
    """
    from radiosim.core.sky.registry import loader_registry

    services = get_sky_model_services()
    hosts: dict[str, list[str]] = {}
    pending = [(name, dict(stated)) for name, stated in requests]
    while pending:
        name, stated = pending.pop(0)
        # An alias such as ``haslam`` names its model itself.
        try:
            kind, options = loader_registry.resolve_request(name, stated)
        except ValueError:
            # An unknown name is refused by the loader that was given it.
            continue
        if kind == "realistic_foreground":
            signature = inspect.signature(loader_registry.loader(kind)).parameters
            for part, kwargs in (
                ("diffuse", "diffuse_kwargs"),
                ("bright_catalogs", "bright_catalog_kwargs"),
            ):
                pending.append(
                    (
                        str(options.get(part) or signature[part].default),
                        dict(_option_mapping(options.get(kwargs))),
                    )
                )
            continue
        for service in services.get(kind, ()):
            named = hosts.setdefault(service, [])
            host: object
            if service == "vizier":
                host = options.get("vizier_host")
            elif service == "pygdsm_data":
                host = pygdsm_data_host(str(options.get("model") or ""))
            else:
                host = SERVICE_ENDPOINTS[service][0]
            if isinstance(host, str) and host not in named:
                named.append(host)
    return hosts


def get_required_services(sky_config: dict[str, Any]) -> dict[str, list[str]]:
    """Determine which network services are needed by enabled sky models.

    Parameters
    ----------
    sky_config : dict
        The ``sky_model`` section of the RadioSim configuration (as a dict).

    Returns
    -------
    dict[str, list[str]]
        Mapping of service name to list of model names that require it.
        Only services needed by at least one enabled model are included.
    """
    required: dict[str, list[str]] = {}
    sources = sky_config.get("sources")
    if isinstance(sources, list):
        from radiosim.core.sky.registry import loader_registry

        services = get_sky_model_services()
        for entry in sources:
            if not isinstance(entry, dict):
                continue
            if "kind" in entry:
                raw_kind = entry["kind"]
            elif len(entry) == 1:
                raw_kind = next(iter(entry))
            else:
                continue
            try:
                kind, _ = loader_registry.resolve_request(raw_kind, {})
            except ValueError:
                continue
            for service in services.get(kind, ()):
                required.setdefault(service, []).append(kind)
        return required

    # Fallback for legacy config shape.
    for kind, kind_services in get_sky_model_services().items():
        sub = sky_config.get(kind, {})
        if isinstance(sub, dict):
            enabled = any(
                bool(v)
                for k, v in sub.items()
                if isinstance(k, str) and k.startswith("use_")
            )
            if enabled:
                for service in kind_services:
                    required.setdefault(service, []).append(kind)
    return required


def require_service(
    service: str, action: str, *, strict: bool = True, host: str | None = None
) -> None:
    """Check network connectivity for a service.

    When ``strict=True`` (default), raises :class:`ConnectionError` if the
    service is unreachable -- appropriate for loaders that *must* download
    data (e.g. VizieR catalogs).  When ``strict=False`` the caller's data may
    already be in a local cache (pygdsm, PySM3): an unreachable service is
    logged as a warning, and the installed offline policy lets the caller go
    on without a probe.  Such a caller must run its third-party code inside
    :func:`third_party_data_policy`, which keeps it from downloading.

    Parameters
    ----------
    service : str
        Service name (e.g. ``"vizier"``, ``"casda"``, ``"pygdsm_data"``,
        ``"pysm3_data"``).
    action : str
        Human-readable description of what needs the service
        (e.g. ``"download catalog 'gleam' from VizieR"``).
    strict : bool, default True
        If True, raise :class:`ConnectionError` when unavailable.
        If False, the local cache can still be tried: an unreachable service
        is a warning, and the offline policy makes it cache-only.
    host : str, optional
        The host the caller is about to query; it is probed instead of the
        service's fixed host, and is required for ``"vizier"`` (see
        :func:`check_service`).

    Raises
    ------
    ConnectionError
        When ``strict=True`` and the offline policy is installed or the
        service is unreachable.
    """
    display = SERVICE_DISPLAY_NAMES.get(service, service)

    if _offline_policy:
        if strict:
            raise ConnectionError(
                f"No internet connection: the offline policy is on. "
                f"Cannot {action}.\n"
                f"Hint: use offline metadata methods like "
                f"SkyModel.get_catalog_info(key) or "
                f"SkyModel.list_point_catalogs() which work without network."
            )
        logger.info(
            f"Offline policy: {action} reads {display} from the local cache only."
        )
        return

    # After the offline check, which answers whatever the host: a VizieR
    # check without a stated host raises here.
    where, _port = service_endpoint(service, host=host)
    if not check_service(service, host=host):
        msg = (
            f"{display} ({where}) is unreachable. Cannot {action}.\n"
            f"The service may be temporarily down. Try again later, or use "
            f"SkyModel.get_catalog_info(key) for offline metadata."
        )
        if strict:
            raise ConnectionError(msg)
        logger.warning(
            f"{display} ({where}) is unreachable. {action.capitalize()} may fail if data "
            f"files have not been cached locally from a previous run."
        )


def clear_cache() -> None:
    """Reset the module-level cached network status and the offline policy.

    Intended for use in tests: the installed offline policy is process-wide
    state, so a test that forces it must not leak it into the next test.
    """
    global _cached_status, _SKY_MODEL_SERVICES_CACHE, _offline_policy
    _cached_status = None
    _SKY_MODEL_SERVICES_CACHE = None
    _offline_policy = False
