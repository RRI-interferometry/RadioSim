"""The resolved offline policy is the only loader network authority.

``execution.offline`` is real:
:func:`radiosim.utils.network.set_offline_policy` installs a process-wide policy,
:func:`radiosim.utils.network.is_online` consults it *before* any socket probe,
and the policy is propagated into every loader worker under both executors.
The invariant is "an offline run performs no socket probe and fails
network-requiring loaders under both executors"; the tests below prove each half.
"""

from __future__ import annotations

import importlib
import socket
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError

import numpy as np
import pytest
from astropy.config import set_temp_cache
from astropy.utils import data

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders import diffuse as diffuse_module
from radiosim.core.sky.operations.parallel import load_models_parallel
from radiosim.utils import network as network_module
from radiosim.utils.network import (
    CachedDataUnavailableError,
    check_all_services,
    check_service,
    clear_cache,
    is_online,
    offline_policy,
    require_service,
    set_offline_policy,
    third_party_data_policy,
)


@pytest.fixture(autouse=True)
def _reset_offline_policy():
    """Never leak an installed offline policy into another test."""
    clear_cache()
    set_offline_policy(False)
    yield
    clear_cache()
    set_offline_policy(False)


@pytest.fixture
def forbidden_socket(monkeypatch):
    """Fail the test if any code path attempts a real socket probe."""
    probes: list[tuple[str, int]] = []

    def probe(host: str, port: int, timeout: float) -> bool:
        probes.append((host, port))
        return True

    monkeypatch.setattr(network_module, "_check_socket", probe)
    return probes


# ---------------------------------------------------------------------------
# The policy itself
# ---------------------------------------------------------------------------


def test_the_installed_policy_defaults_to_online():
    assert offline_policy() is False


def test_setting_the_policy_is_observable_and_reversible():
    set_offline_policy(True)
    assert offline_policy() is True
    set_offline_policy(False)
    assert offline_policy() is False


def test_the_policy_rejects_a_non_boolean():
    with pytest.raises(TypeError, match="offline must be a boolean"):
        set_offline_policy(1)  # type: ignore[arg-type]


def test_clear_cache_reinstalls_the_online_policy():
    set_offline_policy(True)
    clear_cache()
    assert offline_policy() is False


# ---------------------------------------------------------------------------
# S12 first half: no socket probe
# ---------------------------------------------------------------------------


def test_forced_offline_short_circuits_is_online_without_a_probe(forbidden_socket):
    set_offline_policy(True)
    assert is_online() is False
    assert forbidden_socket == []


def test_forced_offline_short_circuits_check_service_without_a_probe(forbidden_socket):
    set_offline_policy(True)
    assert check_service("vizier", host="vizier.example.invalid") is False
    assert forbidden_socket == []


def test_forced_offline_short_circuits_check_all_services_without_a_probe(
    forbidden_socket,
):
    set_offline_policy(True)
    status = check_all_services()
    assert status.forced_offline is True
    assert status.internet is False
    assert status.vizier is False
    assert status.casda is False
    assert status.is_online is False
    assert forbidden_socket == []


def test_forced_offline_defeats_a_populated_online_cache(forbidden_socket):
    assert is_online() is True
    assert forbidden_socket  # the online path did probe, and cached the answer
    set_offline_policy(True)
    assert is_online() is False


def test_require_service_raises_from_the_policy_without_a_probe(forbidden_socket):
    set_offline_policy(True)
    with pytest.raises(ConnectionError, match="No internet connection"):
        require_service(
            "vizier",
            "download catalog 'gleam' from VizieR",
            host="vizier.example.invalid",
        )
    assert forbidden_socket == []


def test_forced_offline_lets_cache_tolerant_services_try_the_cache_without_a_probe(
    forbidden_socket,
):
    """The offline policy forbids the network, not the local cache.

    The parent raised here, so ``execution.offline: true`` refused a run whose
    data were all on disk (cmp-design-6).
    """
    set_offline_policy(True)
    require_service("pygdsm_data", "load HASLAM", strict=False)
    assert forbidden_socket == []


# ---------------------------------------------------------------------------
# Cached third-party data under the policy
# ---------------------------------------------------------------------------


@pytest.fixture
def no_network(monkeypatch):
    """Refuse DNS and every connection, and record each attempt."""
    attempts: list[object] = []

    def refuse(*args, **_kwargs):
        attempts.append(args[-1] if args else None)
        raise OSError("network blocked in tests")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    return attempts


DATA_URL = "https://data.example.invalid/map.fits"


def _cache_file(tmp_path: Path, url: str, content: bytes) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(content)
    data.import_file_to_cache(url, str(source), remove_original=True)


def test_the_policy_reads_the_cache_and_refuses_a_download(tmp_path, no_network):
    with set_temp_cache(tmp_path):
        _cache_file(tmp_path, DATA_URL, b"cached")
        set_offline_policy(True)
        with third_party_data_policy():
            path = data.download_file(DATA_URL, cache=True)
            assert Path(path).read_bytes() == b"cached"
            with pytest.raises(URLError, match="allow_internet"):
                data.download_file(DATA_URL + ".other", cache=True)
    assert no_network == []


@pytest.mark.parametrize("own_setting", [True, False])
def test_overlapping_loads_keep_the_switch_off_until_the_last_ends(own_setting):
    """Two loader threads overlap: the first to leave must not let the other
    reach the network, and the user's own setting comes back at the end."""
    with data.conf.set_temp("allow_internet", own_setting):
        set_offline_policy(True)
        first, second = third_party_data_policy(), third_party_data_policy()
        first.__enter__()
        second.__enter__()
        first.__exit__(None, None, None)
        assert data.conf.allow_internet is False
        second.__exit__(None, None, None)
        assert data.conf.allow_internet is own_setting
        # Without the policy nothing is touched.
        set_offline_policy(False)
        with third_party_data_policy():
            assert data.conf.allow_internet is own_setting


def _fake_pygdsm_haslam(**_kwargs):
    """A stand-in that reads its map as pygdsm does: through the cache."""
    component_data = importlib.import_module("pygdsm.component_data")
    path = component_data.download_from_url_list(component_data.HASLAM_DATA_URL)
    values = np.frombuffer(Path(path).read_bytes(), dtype=np.float64)
    return SimpleNamespace(generate=lambda _frequency_hz: values)


def _load_haslam():
    return diffuse_module.load_diffuse_sky(
        "haslam",
        nside=8,
        frequencies=np.array([150e6]),
        output_frame="galactic",
        precision=PrecisionConfig.double(),
        haslam_spectral_index=-2.6,
        cmb_brightness="thermodynamic",
    )


def test_an_offline_pygdsm_load_reads_the_cache_and_says_so(
    tmp_path, no_network, monkeypatch
):
    [url] = importlib.import_module("pygdsm.component_data").HASLAM_DATA_URL
    monkeypatch.setattr(
        diffuse_module, "_resolve_model_class", lambda _path: _fake_pygdsm_haslam
    )
    values = np.arange(12 * 8**2, dtype=np.float64)
    with set_temp_cache(tmp_path):
        set_offline_policy(True)
        with pytest.raises(CachedDataUnavailableError) as missing:
            _load_haslam()
        assert url in str(missing.value)
        assert "offline policy" in str(missing.value)

        _cache_file(tmp_path, url, values.tobytes())
        offline = _load_haslam()
    assert no_network == []
    np.testing.assert_array_equal(offline.healpix.maps[0], values)
    assert (
        f"offline: pygdsm data read from the astropy download cache ({url})"
        in offline.provenance.notes
    )


def test_an_online_load_of_the_same_cached_file_has_no_offline_note(
    tmp_path, no_network, monkeypatch
):
    [url] = importlib.import_module("pygdsm.component_data").HASLAM_DATA_URL
    monkeypatch.setattr(
        diffuse_module, "_resolve_model_class", lambda _path: _fake_pygdsm_haslam
    )
    with set_temp_cache(tmp_path):
        _cache_file(tmp_path, url, np.ones(12 * 8**2).tobytes())
        online = _load_haslam()
    assert "offline" not in online.provenance.notes
    # The one connection attempted is the probe of the file's own host.
    assert no_network == [("lambda.gsfc.nasa.gov", 443)]


def _load_pysm3(preset: str):
    return diffuse_module.load_pysm3(
        preset,
        nside=8,
        frequencies=np.array([30e9]),
        output_frame="galactic",
        working_nside=8,
        precision=PrecisionConfig.double(),
    )


def test_an_offline_pysm3_load_reads_the_cache_and_says_so(tmp_path, no_network):
    """The real PySM3 on templates written here: ``s1`` reads its maps when
    it is built."""
    import healpy as hp

    root = importlib.import_module("pysm3.utils.data").DATAURL
    preset = importlib.import_module("pysm3.sky").PRESET_MODELS["s1"]
    with set_temp_cache(tmp_path):
        set_offline_policy(True)
        with pytest.raises(CachedDataUnavailableError) as missing:
            _load_pysm3("s1")
        assert root + preset["map_I"] in str(missing.value)

        for key, value in {
            "map_I": 2.0,
            "map_Q": 0.5,
            "map_U": 0.25,
            "map_pl_index": -3.0,
        }.items():
            template = tmp_path / "template.fits"
            hp.write_map(
                str(template),
                np.full(12 * 8**2, value),
                column_units=preset.get(f"unit_{key[-1]}", ""),
                overwrite=True,
            )
            _cache_file(tmp_path, root + preset[key], template.read_bytes())
        sky = _load_pysm3("s1")
    assert no_network == []
    assert np.all(sky.healpix.maps > 0)
    assert "offline: PySM3 data read from local files only" in sky.provenance.notes


def test_a_file_pysm3_reads_at_emission_time_is_also_cache_only(
    tmp_path, no_network, monkeypatch
):
    """The WebSky components fetch per-frequency files in ``get_emission``."""
    pysm3 = importlib.import_module("pysm3")

    class LateReader:
        def __init__(self, **_kwargs):
            pass

        def get_emission(self, _frequency):
            return pysm3.utils.RemoteData().get("websky/late.fits")

    monkeypatch.setattr(pysm3, "Sky", LateReader)
    with set_temp_cache(tmp_path):
        set_offline_policy(True)
        with pytest.raises(CachedDataUnavailableError, match=r"websky/late\.fits"):
            _load_pysm3("s1")
    assert no_network == []


def test_naturally_offline_cache_tolerant_service_may_continue(monkeypatch, caplog):
    """``strict=False`` still permits a pre-existing cache when not forced."""
    probes: list[tuple[str, int]] = []

    def offline_probe(host: str, port: int, timeout: float) -> bool:
        probes.append((host, port))
        return False

    monkeypatch.setattr(network_module, "_check_socket", offline_probe)
    set_offline_policy(False)

    require_service("pygdsm_data", "load HASLAM", strict=False)

    # The service's own host; the parent asked 8.8.8.8 on port 53.
    assert probes == [("apps.datacentral.org.au", 443)]
    assert "may fail if data files have not been cached" in caplog.text


def test_online_policy_still_probes(forbidden_socket):
    set_offline_policy(False)
    assert is_online() is True
    # One of RadioSim's own services answered; no other host was asked.
    assert forbidden_socket == [("casda.csiro.au", 443)]


# ---------------------------------------------------------------------------
# S12 second half: network-requiring loaders fail under both executors
# ---------------------------------------------------------------------------


_RACS_REQUEST = [
    (
        "racs",
        {
            "band": "low",
            "flux_limit": 1000.0,
            "max_rows": 1,
            "table": "sources",
            "flux_quantity": "peak",
            "spectral_index": "fixed",
            "fixed_spectral_index": -0.7,
        },
    )
]


@pytest.mark.parametrize("executor", ["thread", "process"])
def test_offline_network_loader_fails_under_both_executors(executor, monkeypatch):
    """The policy reaches thread *and* process workers."""
    probes: list[tuple[str, int]] = []

    def probe(host: str, port: int, timeout: float) -> bool:
        probes.append((host, port))
        return True

    monkeypatch.setattr(network_module, "_check_socket", probe)
    set_offline_policy(True)

    with pytest.raises(Exception) as excinfo:
        load_models_parallel(
            _RACS_REQUEST,
            1,
            precision=PrecisionConfig.double(),
            strict=True,
            executor=executor,
        )

    aggregate = excinfo.value
    assert type(aggregate).__name__ == "SkyLoadAggregateError"
    [failure] = aggregate.failures  # type: ignore[attr-defined]
    assert failure.loader_name == "racs"
    assert isinstance(failure.exception, ConnectionError)
    assert "No internet connection" in str(failure.exception)
    # No probe in *this* process; the worker installed the policy before the
    # loader resolved, so it never reached a socket either.
    assert probes == []


def test_online_policy_is_also_propagated_into_a_process_worker():
    """The propagated value is the installed policy, not a hard-coded ``True``."""
    set_offline_policy(False)
    models, record = load_models_parallel(
        [("test_sources", {"num_sources": 2, "distribution": "uniform", "seed": 3})],
        1,
        precision=PrecisionConfig.double(),
        strict=True,
        executor="process",
    )
    assert record.actual_executor == "process"
    assert len(models) == 1
    assert offline_policy() is False
