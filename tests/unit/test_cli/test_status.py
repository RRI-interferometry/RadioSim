"""``radiosim status`` checks VizieR at the stated host only (queue row 131)."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from radiosim.cli.main import cli
from radiosim.utils import network


@pytest.fixture
def probed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    hosts: list[str] = []

    def check_socket(host: str, port: int, timeout: float) -> bool:
        hosts.append(host)
        return True

    network.clear_cache()
    monkeypatch.setattr(network, "_check_socket", check_socket)
    yield hosts
    network.clear_cache()


def test_status_probes_the_stated_vizier_host(probed: list[str]) -> None:
    result = CliRunner().invoke(cli, ["status", "--vizier-host", "vizier.idia.ac.za"])
    assert result.exit_code == 0, result.output
    assert "vizier.idia.ac.za" in probed
    assert "vizier.cds.unistra.fr" not in probed
    assert "vizier.idia.ac.za" in result.output


def test_status_without_a_host_does_not_check_vizier(probed: list[str]) -> None:
    result = CliRunner().invoke(cli, ["status"])
    assert result.exit_code == 0, result.output
    assert not any("vizier" in host for host in probed)
    assert "no host stated" in result.output


def test_status_asks_the_services_own_hosts_and_no_other(probed: list[str]) -> None:
    """The parent also asked 8.8.8.8, and zenodo.org for pygdsm's data, which
    pygdsm asks second."""
    result = CliRunner().invoke(cli, ["status"])
    assert result.exit_code == 0, result.output
    hosts = ["casda.csiro.au", "apps.datacentral.org.au", "portal.nersc.gov"]
    assert probed == hosts
    assert all(host in result.output for host in hosts)
    assert "8.8.8.8" not in result.output


def test_status_refuses_a_value_that_is_not_a_host_name(probed: list[str]) -> None:
    result = CliRunner().invoke(cli, ["status", "--vizier-host", "https://x.org/a"])
    assert result.exit_code == 2
    assert "--vizier-host must be a host name" in result.output
    assert probed == []
