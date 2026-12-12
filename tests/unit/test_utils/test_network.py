"""Tests for radiosim.utils.network connectivity detection."""

import importlib
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from astropy.config import set_temp_cache

from radiosim.utils import network
from radiosim.utils.network import (
    SERVICE_ENDPOINTS,
    NetworkStatus,
    _check_socket,
    check_all_services,
    check_service,
    clear_cache,
    get_network_status,
    get_required_hosts,
    get_required_services,
    get_sky_model_services,
    is_online,
    offline_policy,
    require_service,
    service_endpoint,
    set_offline_policy,
)

# A stated VizieR host (VizieR has no default one).
VIZIER_HOST = "vizier.example.invalid"


def _set_vizier_client_host(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    """Set the host a new astroquery VizieR client queries by default, as a
    ``[vizier] server`` entry in astroquery's configuration file does."""
    vizier: Any = importlib.import_module("astroquery.vizier")
    defaults: dict[str, object] | None = vizier.VizierClass.__init__.__kwdefaults__
    assert defaults is not None
    monkeypatch.setitem(defaults, "vizier_server", host)


@pytest.fixture(autouse=True)
def _clear_network_cache():
    """Ensure a clean cache and an online policy for every test."""
    clear_cache()
    yield
    clear_cache()


# ---------------------------------------------------------------------------
# _check_socket
# ---------------------------------------------------------------------------


class TestCheckSocket:
    @patch("radiosim.utils.network.socket.create_connection")
    def test_reachable(self, mock_conn):
        mock_sock = MagicMock()
        mock_conn.return_value = mock_sock
        assert _check_socket("example.com", 443, 2.0) is True
        mock_conn.assert_called_once_with(("example.com", 443), timeout=2.0)
        mock_sock.close.assert_called_once()

    @patch(
        "radiosim.utils.network.socket.create_connection", side_effect=OSError("fail")
    )
    def test_unreachable(self, mock_conn):
        assert _check_socket("example.com", 443, 2.0) is False

    @patch(
        "radiosim.utils.network.socket.create_connection",
        side_effect=TimeoutError("timed out"),
    )
    def test_timeout(self, mock_conn):
        assert _check_socket("example.com", 443, 2.0) is False


# ---------------------------------------------------------------------------
# is_online
# ---------------------------------------------------------------------------


class TestIsOnline:
    @patch("radiosim.utils.network._check_socket", return_value=True)
    def test_online(self, mock_check):
        assert is_online() is True
        mock_check.assert_called_once()

    @patch("radiosim.utils.network._check_socket", return_value=False)
    def test_offline(self, mock_check):
        assert is_online() is False

    @patch("radiosim.utils.network._check_socket", return_value=True)
    def test_cached(self, mock_check):
        assert is_online() is True
        assert is_online() is True
        # Second call should use cache, not check again.
        assert mock_check.call_count == 1

    @patch("radiosim.utils.network._check_socket", return_value=True)
    @patch("radiosim.utils.network.time.monotonic")
    def test_cache_expiry(self, mock_time, mock_check):
        mock_time.return_value = 0.0
        assert is_online() is True
        assert mock_check.call_count == 1

        # Advance time beyond TTL (300s)
        mock_time.return_value = 301.0
        assert is_online() is True
        assert mock_check.call_count == 2


# ---------------------------------------------------------------------------
# check_service
# ---------------------------------------------------------------------------


class TestCheckService:
    @patch("radiosim.utils.network._check_socket", return_value=True)
    def test_known_service(self, mock_check):
        for name in SERVICE_ENDPOINTS:
            host = VIZIER_HOST if name == "vizier" else None
            assert check_service(name, host=host) is True

    @patch("radiosim.utils.network._check_socket", return_value=False)
    def test_unreachable_service(self, mock_check):
        assert check_service("vizier", host=VIZIER_HOST) is False

    def test_unknown_service(self):
        with pytest.raises(ValueError, match="Unknown service"):
            check_service("nonexistent")


# ---------------------------------------------------------------------------
# The VizieR host
# ---------------------------------------------------------------------------


class TestVizierHost:
    """VizieR has no default host: it is probed at the stated host only,
    whatever astroquery's configuration names."""

    MIRROR = "vizier.cfa.harvard.edu"

    def _record_probes(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        probed: list[str] = []

        def check_socket(host: str, port: int, timeout: float) -> bool:
            probed.append(host)
            return host != "vizier.cds.unistra.fr"

        monkeypatch.setattr(network, "_check_socket", check_socket)
        return probed

    def test_the_endpoint_is_the_stated_host(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # astroquery's configured host plays no part.
        _set_vizier_client_host(monkeypatch, "vizier.cds.unistra.fr")
        assert service_endpoint("vizier", host=self.MIRROR) == (self.MIRROR, 443)
        assert service_endpoint("casda") == SERVICE_ENDPOINTS["casda"]
        with pytest.raises(ValueError, match="vizier_host is required"):
            _ = service_endpoint("vizier")
        with pytest.raises(ValueError, match="Unknown service"):
            _ = service_endpoint("nonexistent")

    def test_every_probe_asks_the_stated_host(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CDS is down and the stated mirror answers."""
        _set_vizier_client_host(monkeypatch, "vizier.cds.unistra.fr")
        probed = self._record_probes(monkeypatch)
        assert check_service("vizier", host=self.MIRROR) is True
        assert check_all_services(vizier_host=self.MIRROR).vizier is True
        require_service("vizier", "test", host=self.MIRROR)
        assert "vizier.cds.unistra.fr" not in probed
        assert probed.count(self.MIRROR) == 3

    def test_without_a_host_vizier_is_refused_or_not_checked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        probed = self._record_probes(monkeypatch)
        with pytest.raises(ValueError, match="vizier_host is required"):
            _ = check_service("vizier")
        with pytest.raises(ValueError, match="vizier_host is required"):
            require_service("vizier", "test")
        status = check_all_services()
        assert status.vizier is None and status.casda is True
        assert not any("vizier" in host for host in probed)

    def test_an_unreachable_stated_host_is_named(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        probed = self._record_probes(monkeypatch)
        with pytest.raises(ConnectionError, match=r"VizieR \(vizier\.cds\.unistra"):
            require_service("vizier", "test", host="vizier.cds.unistra.fr")
        assert "vizier.cds.unistra.fr" in probed


# ---------------------------------------------------------------------------
# check_all_services
# ---------------------------------------------------------------------------


class TestCheckAllServices:
    @patch("radiosim.utils.network._check_socket", return_value=True)
    def test_all_online(self, mock_check):
        status = check_all_services(vizier_host=VIZIER_HOST)
        assert status.internet is True
        assert status.vizier is True
        assert status.casda is True
        assert status.pygdsm_data is True
        assert status.pysm3_data is True
        assert status.is_online is True
        assert status.forced_offline is False
        # The 4 services, each at its own host, and no other host.
        assert [call.args[0] for call in mock_check.call_args_list] == [
            VIZIER_HOST,
            "casda.csiro.au",
            "apps.datacentral.org.au",
            "portal.nersc.gov",
        ]

    @patch("radiosim.utils.network._check_socket", return_value=False)
    def test_all_offline(self, mock_check):
        status = check_all_services(vizier_host=VIZIER_HOST)
        assert status.internet is False
        assert status.vizier is False
        assert status.is_online is False

    @patch("radiosim.utils.network._check_socket")
    def test_partial_reachability(self, mock_check):
        def side_effect(host, port, timeout):
            if host == VIZIER_HOST:
                return True
            return False

        mock_check.side_effect = side_effect
        status = check_all_services(vizier_host=VIZIER_HOST)
        assert status.internet is True
        assert status.vizier is True
        assert status.casda is False
        assert status.pygdsm_data is False
        assert status.pysm3_data is False
        assert status.is_online is True


# ---------------------------------------------------------------------------
# get_network_status
# ---------------------------------------------------------------------------


class TestGetNetworkStatus:
    @patch("radiosim.utils.network._check_socket", return_value=True)
    def test_online(self, mock_check):
        """Only the hosts the run asks are probed (on the parent, 8.8.8.8)."""
        status = get_network_status(hosts={"vizier": [VIZIER_HOST]})
        assert status.internet is True
        assert status.is_online is True
        assert status.forced_offline is False
        assert status.vizier is True
        assert status.casda is None
        assert [call.args[0] for call in mock_check.call_args_list] == [VIZIER_HOST]

    @patch("radiosim.utils.network._check_socket", return_value=True)
    def test_a_run_that_asks_no_host_probes_nothing(self, mock_check):
        status = get_network_status()
        assert status.internet is None
        assert status.is_online is False
        mock_check.assert_not_called()

    def test_a_service_answers_when_every_host_of_it_does(self, monkeypatch):
        monkeypatch.setattr(
            network, "_check_socket", lambda host, _port, _timeout: host == "a.example"
        )
        status = get_network_status(hosts={"vizier": ["a.example", "b.example"]})
        assert status.vizier is False
        assert status.internet is True

    def test_forced_offline(self):
        status = get_network_status(offline=True)
        assert status.internet is False
        assert status.is_online is False
        assert status.forced_offline is True
        # No network I/O should have occurred — nothing to mock.

    @patch("radiosim.utils.network._check_socket", return_value=True)
    def test_forced_offline_skips_network_io(self, mock_check):
        status = get_network_status(offline=True)
        assert status.forced_offline is True
        mock_check.assert_not_called()


# ---------------------------------------------------------------------------
# NetworkStatus
# ---------------------------------------------------------------------------


class TestNetworkStatus:
    def test_is_online_true(self):
        s = NetworkStatus(internet=True)
        assert s.is_online is True

    def test_is_online_false_no_internet(self):
        s = NetworkStatus(internet=False)
        assert s.is_online is False

    def test_is_online_false_forced_offline(self):
        s = NetworkStatus(internet=True, forced_offline=True)
        assert s.is_online is False

    def test_service_available(self):
        s = NetworkStatus(internet=True, vizier=True, casda=False)
        assert s.service_available("vizier") is True
        assert s.service_available("casda") is False
        assert s.service_available("pygdsm_data") is None

    def test_service_available_unknown(self):
        s = NetworkStatus(internet=True)
        with pytest.raises(ValueError, match="Unknown service"):
            s.service_available("unknown")

    def test_to_dict(self):
        s = NetworkStatus(internet=True, vizier=False, timestamp=100.0)
        d = s.to_dict()
        assert d["internet"] is True
        assert d["vizier"] is False
        assert d["is_online"] is True
        assert d["timestamp"] == 100.0

    def test_frozen(self):
        s = NetworkStatus(internet=True)
        with pytest.raises(AttributeError):
            s.internet = False


# ---------------------------------------------------------------------------
# get_required_services
# ---------------------------------------------------------------------------


class TestGetRequiredServices:
    def test_no_network_models(self):
        sky_config = {
            "sources": [{"test_sources": {}}],
        }
        assert get_required_services(sky_config) == {}

    def test_vizier_model(self):
        sky_config = {
            "sources": [{"gleam": {}}, {"nvss": {}}],
        }
        result = get_required_services(sky_config)
        assert "vizier" in result
        assert "gleam" in result["vizier"]
        assert "nvss" in result["vizier"]

    def test_casda_model(self):
        sky_config = {"sources": [{"racs": {}}]}
        result = get_required_services(sky_config)
        assert result == {"casda": ["racs"]}

    def test_diffuse_models(self):
        sky_config = {
            "sources": [{"gsm2008": {}}, {"pysm3": {}}],
        }
        result = get_required_services(sky_config)
        assert "pygdsm_data" in result
        assert "pysm3_data" in result

    def test_disabled_models_excluded(self):
        sky_config = {
            "sources": [],
        }
        assert get_required_services(sky_config) == {}

    def test_missing_config_keys(self):
        assert get_required_services({}) == {}

    def test_all_vizier_models_mapped(self):
        """Every model in get_sky_model_services()
        should map to known service endpoints."""
        for _key, services in get_sky_model_services().items():
            assert services, f"{_key!r} is listed with no service at all"
            for service in services:
                assert service in SERVICE_ENDPOINTS, (
                    f"get_sky_model_services() maps {_key!r} to unknown "
                    f"service {service!r}"
                )


# ---------------------------------------------------------------------------
# clear_cache
# ---------------------------------------------------------------------------


class TestClearCache:
    @patch("radiosim.utils.network._check_socket", return_value=True)
    def test_clear_forces_recheck(self, mock_check):
        is_online()
        assert mock_check.call_count == 1
        clear_cache()
        is_online()
        assert mock_check.call_count == 2

    @patch("radiosim.utils.network._check_socket", return_value=True)
    def test_clear_reinstalls_the_online_offline_policy(self, mock_check):
        set_offline_policy(True)
        assert offline_policy() is True
        clear_cache()
        assert offline_policy() is False
        assert is_online() is True


# ---------------------------------------------------------------------------
# set_offline_policy
# ---------------------------------------------------------------------------


class TestOfflinePolicy:
    """The installed policy is the authority; see test_offline_policy.py for S12."""

    @patch("radiosim.utils.network._check_socket", return_value=True)
    def test_policy_wins_over_a_reachable_network(self, mock_check):
        set_offline_policy(True)
        assert is_online() is False
        assert check_service("vizier", host=VIZIER_HOST) is False
        mock_check.assert_not_called()

    @patch("radiosim.utils.network._check_socket", return_value=True)
    def test_clearing_the_policy_restores_probing(self, mock_check):
        set_offline_policy(True)
        assert is_online() is False
        set_offline_policy(False)
        assert is_online() is True
        assert mock_check.call_count == 1


# ---------------------------------------------------------------------------
# The shipped recipe configuration, and what the pre-flight says about it
# ---------------------------------------------------------------------------


class TestShippedRecipeConfigurationServices:
    """The shipped recipe configuration declares its network services.

    ``realistic_foreground`` reaches the network only through the loaders it
    dispatches to, and ``LoaderDefinition`` could previously declare exactly one
    service, so the recipe declared none: ``get_required_services`` returned
    ``{}`` for the shipped configuration and ``Simulator``'s pre-flight printed
    "no network-dependent models" for a run that makes two real network calls.

    Every test here is offline. The last one *runs* the shipped configuration
    with the offline policy forced, so the network is never touched: the point
    is that the failure is the actionable offline error, not a connection
    attempt.
    """

    @staticmethod
    def _shipped_sky_config() -> dict:
        import yaml

        text = (
            Path(__file__).resolve().parents[3]
            / "configs"
            / "realistic_foreground_example.yaml"
        ).read_text(encoding="utf-8")
        return yaml.safe_load(text)

    def test_the_shipped_recipe_configuration_requires_both_services(self):
        sky_config = self._shipped_sky_config()["sky_model"]
        assert [entry["kind"] for entry in sky_config["sources"]] == [
            "realistic_foreground"
        ]
        assert get_required_services(sky_config) == {
            "pygdsm_data": ["realistic_foreground"],
            "vizier": ["realistic_foreground"],
        }

    def test_the_recipe_declares_exactly_what_its_shipped_defaults_reach(self):
        """The declaration is the union of the loaders the recipe dispatches to.

        Derived here rather than restated: ``haslam`` resolves to the diffuse
        loader and ``gleam`` to the VizieR loader, and the recipe's own
        declaration must equal the union of their declarations. A renamed
        service token therefore fails this test rather than silently making the
        recipe's declaration wrong again.
        """
        services = get_sky_model_services()
        expected = set(services["diffuse_sky"]) | set(services["gleam"])
        assert set(services["realistic_foreground"]) == expected
        assert services["realistic_foreground"] == ("pygdsm_data", "vizier")

    def test_the_preflight_names_both_services_and_the_offline_run_says_why(
        self, capsys, monkeypatch, tmp_path
    ):
        """The user-visible half of the service declaration, and the offline failure mode.

        This used to print ``Network: offline (forced) (no
        network-dependent models)`` and then attempted two downloads.
        """
        from radiosim.api.simulator import Simulator
        from radiosim.core.sky.operations.parallel import SkyLoadAggregateError

        document = self._shipped_sky_config()
        document["execution"]["offline"] = True
        # Keep this cache-independent and keep the monkeypatch in-process.  An
        # offline run may read pygdsm's data from astropy's cache; with an
        # empty one it must refuse before pygdsm is entered.
        document["execution"]["sky_loading"] = {
            "max_workers": 1,
            "executor": "thread",
        }
        document["workflow"]["save_results"] = False

        from radiosim.core.sky.loaders import diffuse as diffuse_module

        def third_party_loader_was_reached(*_args, **_kwargs):
            raise AssertionError("forced offline reached pygdsm construction")

        monkeypatch.setattr(
            diffuse_module,
            "_instantiate_pygdsm",
            third_party_loader_was_reached,
        )
        simulator = Simulator.from_mapping(
            document,
            base_dir=Path(__file__).resolve().parents[3] / "configs",
        )

        with (
            set_temp_cache(tmp_path),
            pytest.raises(SkyLoadAggregateError) as failure,
        ):
            simulator.setup()

        printed = capsys.readouterr().out
        assert "Network: offline (forced) (required: pygdsm data, VizieR)" in printed
        assert "no network-dependent models" not in printed
        assert "read pygdsm data from the local cache only" in printed
        assert "its pygdsm data file is not in the astropy download cache" in str(
            failure.value
        )

    def test_the_hosts_the_shipped_recipe_asks(self):
        """Haslam's map is on LAMBDA, not with pygdsm's other data."""
        [source] = self._shipped_sky_config()["sky_model"]["sources"]
        options = {key: value for key, value in source.items() if key != "kind"}
        assert get_required_hosts([(source["kind"], options)]) == {
            "pygdsm_data": ["lambda.gsfc.nasa.gov"],
            "vizier": [options["bright_catalog_kwargs"]["vizier_host"]],
        }

    def test_the_hosts_of_aliases_models_and_fixed_services(self):
        assert get_required_hosts(
            [
                ("haslam", {}),
                ("gsm2008", {}),
                ("diffuse_sky", {"model": "lfsm"}),
                ("pysm3", {}),
                ("racs", {}),
                ("gleam", {"vizier_host": "a.example"}),
                ("nvss", {"vizier_host": "b.example"}),
                ("test_sources", {}),
            ]
        ) == {
            "pygdsm_data": ["lambda.gsfc.nasa.gov", "apps.datacentral.org.au"],
            "pysm3_data": ["portal.nersc.gov"],
            "casda": ["casda.csiro.au"],
            "vizier": ["a.example", "b.example"],
        }

    def test_the_probed_hosts_are_where_pygdsm_and_pysm3_download_from(self):
        """Read from the packages' own URL tables."""
        from urllib.parse import urlsplit

        component_data = importlib.import_module("pygdsm.component_data")
        for model, urls in {
            "gsm2008": component_data.GSM_DATA_URL,
            "gsm2016": component_data.GSM2016_DATA_URL,
            "lfsm": component_data.LFSM_DATA_URL,
            "haslam": component_data.HASLAM_DATA_URL,
        }.items():
            assert network.pygdsm_data_host(model) == urlsplit(urls[0]).hostname
        pysm3_url = importlib.import_module("pysm3.utils.data").DATAURL
        assert SERVICE_ENDPOINTS["pysm3_data"][0] == urlsplit(pysm3_url).hostname
