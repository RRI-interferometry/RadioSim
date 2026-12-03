"""Network connectivity detection for RadioSim.

Provides utilities to check internet connectivity and reachability of
specific services (VizieR, CASDA, pygdsm data, PySM3 data) that RadioSim
depends on for sky model downloads.
"""

import socket
import time
from dataclasses import dataclass, field
from typing import Any

from radiosim.utils.logging import get_logger
from radiosim.utils.vizier_host import validate_vizier_host

logger = get_logger("radiosim.utils.network")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_GENERAL_HOST = "8.8.8.8"
_GENERAL_PORT = 53
_GENERAL_TIMEOUT = 2.0
_SERVICE_TIMEOUT = 3.0
_CACHE_TTL = 300.0  # seconds

SERVICE_ENDPOINTS: dict[str, tuple[str | None, int]] = {
    # VizieR has no default host: it is probed at the host the caller states
    # (the ``vizier_host`` setting of the load), see :func:`service_endpoint`.
    "vizier": (None, 443),
    "casda": ("casda.csiro.au", 443),
    "pygdsm_data": ("zenodo.org", 443),
    "pysm3_data": ("portal.nersc.gov", 443),
}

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
    internet : bool
        Whether general internet connectivity is available.
    vizier : bool or None
        Whether VizieR is reachable (None if not checked).
    casda : bool or None
        Whether CASDA is reachable (None if not checked).
    pygdsm_data : bool or None
        Whether Zenodo (pygdsm data host) is reachable (None if not checked).
    pysm3_data : bool or None
        Whether NERSC portal (PySM3 data host) is reachable (None if not checked).
    timestamp : float
        Monotonic time when the check was performed.
    forced_offline : bool
        True if offline mode was forced via --offline flag or config.
    """

    internet: bool
    vizier: bool | None = None
    casda: bool | None = None
    pygdsm_data: bool | None = None
    pysm3_data: bool | None = None
    timestamp: float = field(default_factory=time.monotonic)
    forced_offline: bool = False

    @property
    def is_online(self) -> bool:
        """Whether the system is considered online.

        Returns False if offline mode is forced, or if general internet
        connectivity is unavailable.
        """
        return not self.forced_offline and self.internet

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


def is_online(timeout: float = _GENERAL_TIMEOUT) -> bool:
    """Quick check for general internet connectivity.

    The installed offline policy (:func:`set_offline_policy`) is consulted first
    and answers ``False`` without any socket probe.  Otherwise a cached result is
    used if available and not expired (TTL = 300 s).

    Parameters
    ----------
    timeout : float
        TCP connection timeout in seconds (default 2).

    Returns
    -------
    bool
        True if the internet appears reachable.
    """
    global _cached_status

    if _offline_policy:
        return False

    now = time.monotonic()
    if (
        _cached_status is not None
        and not _cached_status.forced_offline
        and (now - _cached_status.timestamp) < _CACHE_TTL
    ):
        return _cached_status.internet

    result = _check_socket(_GENERAL_HOST, _GENERAL_PORT, timeout)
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
    """Check general internet connectivity and all known services.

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

    internet = _check_socket(
        _GENERAL_HOST, _GENERAL_PORT, min(timeout, _GENERAL_TIMEOUT)
    )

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
        internet=internet,
        timestamp=now,
        vizier=service_results["vizier"],
        casda=service_results["casda"],
        pygdsm_data=service_results["pygdsm_data"],
        pysm3_data=service_results["pysm3_data"],
    )
    _cached_status = status
    return status


def get_network_status(offline: bool = False) -> NetworkStatus:
    """Get network status, respecting the offline flag.

    This is the primary entry point used by :class:`~radiosim.api.simulator.Simulator`.

    Parameters
    ----------
    offline : bool
        If True, return a forced-offline status with no network I/O.

    Returns
    -------
    NetworkStatus
        Current network status.
    """
    if offline:
        return NetworkStatus(
            internet=False,
            forced_offline=True,
            timestamp=time.monotonic(),
        )
    online = is_online()
    return NetworkStatus(internet=online, timestamp=time.monotonic())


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
    data (e.g. VizieR catalogs).  When ``strict=False`` and connectivity is
    naturally unavailable, logs a warning instead -- appropriate for services
    whose data may already be cached locally (e.g. pygdsm, PySM3).  An
    explicitly installed offline policy always raises before third-party
    loader code is reached, irrespective of ``strict``.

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
        If False, log a warning for a naturally unavailable service so a local
        cache can still be tried.  This never overrides a forced-offline policy.
    host : str, optional
        The host the caller is about to query; it is probed instead of the
        service's fixed host, and is required for ``"vizier"`` (see
        :func:`check_service`).

    Raises
    ------
    ConnectionError
        When the offline policy is forced, or when ``strict=True`` and the
        service is unreachable.
    """
    display = SERVICE_DISPLAY_NAMES.get(service, service)

    no_internet_message = (
        f"No internet connection. Cannot {action}.\n"
        f"Hint: use offline metadata methods like "
        f"SkyModel.get_catalog_info(key) or SkyModel.list_point_catalogs() "
        f"which work without network."
    )

    # A user-forced offline run promises that no third-party loader can enter
    # download code.  ``strict=False`` remains useful only for a naturally
    # offline host, where an already-populated local cache may satisfy the
    # request without network access.
    if _offline_policy:
        raise ConnectionError(no_internet_message)

    if not is_online():
        if strict:
            raise ConnectionError(no_internet_message)
        logger.warning(
            f"No internet connection. {action.capitalize()} may fail if data "
            f"files have not been downloaded previously."
        )
        return

    # After the offline checks, which answer whatever the host: a VizieR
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
            f"{display} is unreachable. {action.capitalize()} may fail if data "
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
