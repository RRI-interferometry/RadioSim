"""Tests for VizieR loader internals through the public helper entry point."""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import NoReturn

import numpy as np
import pytest
import requests
from astropy.config.paths import set_temp_cache
from astropy.table import Column, MaskedColumn, Table
from astroquery.vizier import VizierClass
from pydantic import ValidationError

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.loaders.vizier import inspect as vizier_inspect
from radiosim.core.sky.loaders.vizier import point_catalogs as vizier_point_catalogs
from radiosim.core.sky.operations.region import SkyRegion
from radiosim.core.sky.registry import (
    VIZIER_POINT_CATALOGS,
    VizierCatalogEntry,
    loader_registry,
)
from radiosim.utils import network
from tests.fixtures.vizier_answers import (
    CDS_404_PAGE,
    CDS_404_STATUS,
    answer_bytes,
    capture_log,
    field_attributes,
    printed_columns,
    table_names,
)
from tests.fixtures.vizier_responses import (
    NVSS_EMPTY_STATUS,
    NVSS_EMPTY_VOTABLE,
    NVSS_OUTAGE_STATUS,
    NVSS_OUTAGE_VOTABLE,
)
from tests.support.catalogue_conventions import (
    expected_notes,
    former_flux,
    former_selection,
    stated,
    without_index_report,
)

FIXTURES = Path(__file__).parents[2] / "fixtures"


def test_vizier_loader_extracts_sources_from_fetched_catalog(monkeypatch):
    catalog = Table(
        {
            "RAJ2000": [180.0, 181.0, 182.0],
            "DEJ2000": [-30.0, -31.0, -32.0],
            "S1.4": [2500.0, 500.0, np.nan],
            "MajAxis": [30.0, 40.0, 50.0],
            "MinAxis": [20.0, 25.0, 30.0],
            "PA": [45.0, 50.0, 55.0],
            "l_MajAxis": ["", "", ""],
            "l_MinAxis": ["", "", ""],
            "source_name": ["src-a", "src-b", "src-c"],
            "source_id": ["id-a", "id-b", "id-c"],
        }
    )

    def fake_fetch_vizier_catalog(**kwargs):
        assert kwargs["catalog_key"] == "nvss"
        assert kwargs["max_rows"] == 10
        return catalog

    monkeypatch.setattr(
        vizier_core,
        "_fetch_vizier_catalog",
        fake_fetch_vizier_catalog,
    )

    sky = vizier_core._load_from_vizier_catalog(
        "nvss",
        flux_limit=1.0,
        max_rows=10,
        precision=PrecisionConfig.double(),
        vizier_host=VIZIER_HOST,
        **stated("nvss") | {"source_sizes": "intrinsic", "size_upper_limits": "zero"},
    )

    assert sky.n_point_sources == 1
    assert sky.reference_frequency == 1_400_000_000.0
    assert sky.point is not None
    np.testing.assert_allclose(np.rad2deg(sky.point.ra_rad), [180.0])
    np.testing.assert_allclose(np.rad2deg(sky.point.dec_rad), [-30.0])
    np.testing.assert_allclose(sky.point.flux, [2.5])
    assert sky.point.morphology is not None
    np.testing.assert_allclose(sky.point.morphology.major_arcsec, [30.0])
    np.testing.assert_allclose(sky.point.morphology.minor_arcsec, [20.0])
    np.testing.assert_allclose(sky.point.morphology.pa_deg, [45.0])
    assert sky.point.metadata is not None
    np.testing.assert_array_equal(sky.point.metadata.source_name, np.array(["src-a"]))
    np.testing.assert_array_equal(sky.point.metadata.source_id, np.array(["id-a"]))


# =========================================================================
# SKY-001 regression: the registered VizieR wrappers must call
# ``_load_from_vizier_catalog`` in a way its normalized signature accepts.
#
# Commit 7b02bb2 made ``precision`` keyword-only on the private helper while
# every wrapper call site still passed it positionally, so all ten registered
# VizieR point-catalog loaders raised ``TypeError`` before any network access.
# =========================================================================

_SENTINEL = object()

# (registered loader name, extra call kwargs, expected catalog_key)
_VIZIER_POINT_LOADER_CASES = [
    ("gleam", {}, "gleam_egc"),
    ("gleam", {"catalog": "gleam_x_dr1"}, "gleam_x_dr1"),
    ("mals", {}, "mals_dr2"),
    ("mals", {"release": "dr1"}, "mals_dr1"),
    ("lotss", {}, "lotss_dr2"),
    ("lotss", {"release": "dr1"}, "lotss_dr1"),
    ("vlssr", {}, "vlssr"),
    ("tgss", {}, "tgss"),
    ("wenss", {}, "wenss"),
    ("sumss", {}, "sumss"),
    ("nvss", {}, "nvss"),
    ("3c", {}, "3c"),
    ("vlass", {}, "vlass"),
]


def _install_signature_checking_spy(monkeypatch):
    """Replace the private helper with a spy that enforces its real signature.

    The spy binds every call against ``inspect.signature`` of the *real*
    ``_load_from_vizier_catalog``, so a wrapper that passes a keyword-only
    parameter positionally raises ``TypeError`` exactly as the real helper
    would -- without the spy having to restate the signature by hand.
    """
    real_signature = inspect.signature(vizier_core._load_from_vizier_catalog)
    calls: list[dict] = []

    def spy(*args, **kwargs):
        bound = real_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        calls.append(dict(bound.arguments))
        return _SENTINEL

    monkeypatch.setattr(
        vizier_point_catalogs,
        "_load_from_vizier_catalog",
        spy,
    )
    return calls


@pytest.mark.parametrize(
    ("loader_name", "extra_kwargs", "expected_catalog_key"),
    _VIZIER_POINT_LOADER_CASES,
    ids=[f"{name}-{key}" for name, _, key in _VIZIER_POINT_LOADER_CASES],
)
def test_vizier_point_loader_calls_helper_with_conforming_signature(
    monkeypatch, loader_name, extra_kwargs, expected_catalog_key
):
    """Every registered VizieR point loader must satisfy the helper signature."""
    calls = _install_signature_checking_spy(monkeypatch)
    precision = PrecisionConfig.double()

    loader = loader_registry.loader(loader_name)
    result = loader(
        precision=precision, max_rows=5, vizier_host=VIZIER_HOST, **extra_kwargs
    )

    assert result is _SENTINEL
    assert len(calls) == 1
    arguments = calls[0]
    assert arguments["catalog_key"] == expected_catalog_key
    assert arguments["precision"] is precision
    assert arguments["max_rows"] == 5
    assert arguments["brightness_conversion"] == "rayleigh-jeans"
    assert arguments["vizier_host"] == VIZIER_HOST


def test_vizier_point_loader_forwards_every_pass_through_argument(monkeypatch):
    """The wrapper must forward all optional arguments, not just ``precision``."""
    calls = _install_signature_checking_spy(monkeypatch)
    precision = PrecisionConfig.extended()

    loader_registry.loader("nvss")(
        flux_limit=0.5,
        brightness_conversion="rayleigh-jeans",
        precision=precision,
        max_rows=None,
        allow_full_catalog=True,
        vizier_host=VIZIER_HOST,
        **stated("nvss"),
    )

    arguments = calls[0]
    assert arguments["flux_limit"] == 0.5
    assert arguments["brightness_conversion"] == "rayleigh-jeans"
    assert arguments["precision"] is precision
    assert arguments["allow_full_catalog"] is True
    assert arguments["region"] is None


def test_load_nvss_wrapper_reaches_the_fetch_boundary(monkeypatch):
    """A simple factory-built wrapper runs end to end against a mocked fetch."""
    catalog = Table(
        {
            "RAJ2000": [10.0, 11.0],
            "DEJ2000": [-20.0, -21.0],
            "S1.4": [3000.0, 100.0],
            "MajAxis": [10.0, 11.0],
            "MinAxis": [5.0, 6.0],
            "PA": [15.0, 16.0],
        }
    )
    fetched: list[str] = []

    def fake_fetch_vizier_catalog(**kwargs):
        fetched.append(kwargs["catalog_key"])
        return catalog

    monkeypatch.setattr(
        vizier_core,
        "_fetch_vizier_catalog",
        fake_fetch_vizier_catalog,
    )

    sky = loader_registry.loader("nvss")(
        flux_limit=1.0,
        max_rows=10,
        precision=PrecisionConfig.double(),
        vizier_host=VIZIER_HOST,
        **stated("nvss"),
    )

    assert fetched == ["nvss"]
    assert sky.n_point_sources == 1
    assert sky.point is not None
    np.testing.assert_allclose(np.rad2deg(sky.point.ra_rad), [10.0])
    np.testing.assert_allclose(sky.point.flux, [3.0])
    assert sky.reference_frequency == 1_400_000_000.0


def test_load_gleam_wrapper_reaches_the_fetch_boundary(monkeypatch):
    """The explicitly written ``gleam`` wrapper runs end to end to the mock.

    ``configs/realistic_foreground_example.yaml`` reaches VizieR through this
    wrapper, so it is the representative end-to-end case for SKY-001.
    """
    catalog = Table(
        {
            "RAJ2000": [200.0, 201.0],
            "DEJ2000": [-25.0, -26.0],
            "Fpwide": [5.0, 0.1],
            "alpha": [-0.9, -0.6],
        }
    )
    fetched: list[str] = []

    def fake_fetch_vizier_catalog(**kwargs):
        fetched.append(kwargs["catalog_key"])
        return catalog

    monkeypatch.setattr(
        vizier_core,
        "_fetch_vizier_catalog",
        fake_fetch_vizier_catalog,
    )

    sky = vizier_point_catalogs.load_gleam(
        flux_limit=1.0,
        max_rows=10,
        precision=PrecisionConfig.double(),
        vizier_host=VIZIER_HOST,
        **stated("gleam_egc"),
    )

    assert fetched == ["gleam_egc"]
    assert sky.n_point_sources == 1
    assert sky.point is not None
    np.testing.assert_allclose(np.rad2deg(sky.point.ra_rad), [200.0])
    np.testing.assert_allclose(sky.point.flux, [5.0])
    np.testing.assert_allclose(sky.point.spectral_index, [-0.9])
    assert sky.reference_frequency == 200_000_000.0


# =========================================================================
# The registry's tables
# =========================================================================

# The table each entry reads. ``tests/fixtures/vizier_answers`` holds the
# server's answer to the loader's own request for each, which names it.
VIZIER_TABLES = {
    "vlssr": ("VIII/97", "VIII/97/catalog"),
    "tgss": ("J/A+A/598/A78", "J/A+A/598/A78/table3"),
    "wenss": ("VIII/62", "VIII/62/wenss"),
    "sumss": ("VIII/81B", "VIII/81B/sumss212"),
    "nvss": ("VIII/65", "VIII/65/nvss"),
    "vlass": ("J/ApJS/255/30", "J/ApJS/255/30/comp"),
    "lotss_dr1": ("J/A+A/622/A1", "J/A+A/622/A1/lotssdr1"),
    "lotss_dr2": ("J/A+A/659/A1", "J/A+A/659/A1/catalog"),
    "3c": ("VIII/1A", "VIII/1A/3cr"),
    "gleam_egc": ("VIII/100/gleamegc", "VIII/100/gleamegc"),
    "gleam_x_dr1": ("VIII/110/catalog", "VIII/110/catalog"),
    "gleam_x_dr2": ("VIII/113/catalog2", "VIII/113/catalog2"),
    "gleam_gal": ("VIII/102/gleamgal", "VIII/102/gleamgal"),
    "mals_dr1": ("J/ApJS/270/33", "J/ApJS/270/33/catalog"),
    "mals_dr2": ("J/A+A/690/A163", "J/A+A/690/A163/all"),
}


def test_each_entry_reads_its_own_table():
    registered = {
        key: (info.vizier_id, info.vizier_table)
        for key, info in VIZIER_POINT_CATALOGS.items()
    }
    assert registered == VIZIER_TABLES


@pytest.mark.parametrize("key", sorted(VIZIER_TABLES))
def test_the_server_answers_each_entry_with_its_table(key):
    """The captured request names the table and the answer holds it alone."""
    table = VIZIER_TABLES[key][1]
    assert f"-source={table}\n" in capture_log()[key]["data"]
    assert table_names(answer_bytes(key)) == [table]


def test_vizier_table_is_required_and_belongs_to_the_catalogue():
    assert VizierCatalogEntry.model_fields["vizier_table"].is_required()
    nvss = VIZIER_POINT_CATALOGS["nvss"].model_dump()
    without = {k: v for k, v in nvss.items() if k != "vizier_table"}
    with pytest.raises(ValidationError, match="vizier_table"):
        VizierCatalogEntry(**without)
    for empty in ("", None):
        with pytest.raises(ValidationError, match="vizier_table"):
            VizierCatalogEntry(**{**nvss, "vizier_table": empty})
    # The 3C entry named catalogue VIII/1 beside a table of VIII/1A.
    three_c = VIZIER_POINT_CATALOGS["3c"].model_dump()
    for vizier_id in ("VIII/1", "VIII/1A/3", "VIII/1B"):
        with pytest.raises(ValidationError, match="not a table of that catalogue"):
            VizierCatalogEntry(**{**three_c, "vizier_id": vizier_id})


# =========================================================================
# The fetch, through astroquery, with the HTTP session replaced
# =========================================================================

HOST = "vizier.example.invalid"
VIZIER_HOST = HOST


def _http_response(status: int, content: bytes) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = content
    # astroquery copies the request of an answer it caches.
    response.request = requests.PreparedRequest()
    return response


@pytest.fixture
def server(monkeypatch, tmp_path):
    """A VizieR server behind astroquery's own session and cache.

    ``install(answers)`` queues ``(status, body)`` answers (the last repeats);
    the returned list collects each request body. astroquery keeps its cache
    in ``tmp_path``, so a cached answer would be read again."""

    def install(*answers: tuple[int, bytes]) -> list[str]:
        sent: list[str] = []
        queue = list(answers)

        def request(self, method, url, **kwargs):
            assert url.endswith("/viz-bin/votable")
            sent.append(kwargs["data"])
            return _http_response(*(queue.pop(0) if len(queue) > 1 else queue[0]))

        monkeypatch.setattr(requests.Session, "request", request)
        return sent

    monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
    with set_temp_cache(tmp_path):
        yield install


def _nvss_body(rows: int = 3) -> bytes:
    """The captured NVSS answer cut to its first rows, without its OVERFLOW."""
    content = answer_bytes("nvss")
    found = re.findall(rb"<TR>.*?</TR>\n", content, flags=re.S)
    start = content.index(found[0])
    end = content.index(found[-1]) + len(found[-1])
    tail = re.sub(
        rb'<INFO name="Warning" value="truncated.*?</INFO>', b"", content[end:]
    )
    assert b"OVERFLOW" not in tail
    return content[:start] + b"".join(found[:rows]) + tail


NVSS_FLUXES = [
    float(Fraction(text) / 1000) for text in printed_columns(_nvss_body())["S1.4"]
]
WHOLE_SKY = SkyRegion.sky_circle(0.0, 0.0, 180.0)
OUTAGE = (NVSS_OUTAGE_STATUS, NVSS_OUTAGE_VOTABLE)
EMPTY = (NVSS_EMPTY_STATUS, NVSS_EMPTY_VOTABLE)
HTML_200 = (200, b"<!doctype html><html><body>down for maintenance</body></html>")


def _load_nvss(region, **kwargs):
    kwargs.setdefault("vizier_host", VIZIER_HOST)
    return vizier_core._load_from_vizier_catalog(
        "nvss",
        0.0,
        precision=PrecisionConfig.double(),
        region=region,
        **(stated("nvss") | kwargs),
    )


def _set_astroquery_default_host(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    """The host a VizieR client built without one queries, as a ``[vizier]
    server`` entry in astroquery's configuration file sets it at import."""
    init: object = VizierClass.__init__
    defaults: dict[str, object] | None = getattr(init, "__kwdefaults__", None)
    assert defaults is not None
    monkeypatch.setitem(defaults, "vizier_server", host)


@pytest.mark.parametrize(
    "stated", ["vizier.idia.ac.za", "vizier.cfa.harvard.edu", "vizier.cds.unistra.fr"]
)
def test_every_request_and_the_probe_go_to_the_stated_host(
    server: Callable[..., list[str]], monkeypatch: pytest.MonkeyPatch, stated: str
) -> None:
    """astroquery's own default host is CfA here; the load states another,
    and IDIA is not on astroquery's list of mirrors. The parent had no host
    setting: it asked astroquery's configured host."""
    _set_astroquery_default_host(
        monkeypatch,
        "vizier.cds.unistra.fr"
        if stated == "vizier.cfa.harvard.edu"
        else "vizier.cfa.harvard.edu",
    )
    urls: list[str] = []
    _ = server(OUTAGE, (200, _nvss_body()))
    answer = requests.Session.request

    def recording(self: object, method: str, url: str, **kwargs: object) -> object:
        urls.append(url)
        return answer(self, method, url, **kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType]

    monkeypatch.setattr(requests.Session, "request", recording)
    probed = _probe_with_reachable(monkeypatch, stated)
    try:
        # The first answer is an outage: its error names the stated host.
        with pytest.raises(RuntimeError, match=rf"\({re.escape(stated)}, table"):
            _ = _load_nvss(WHOLE_SKY, vizier_host=stated)
        sky = _load_nvss(WHOLE_SKY, vizier_host=stated)
    finally:
        network.clear_cache()
    assert sky.n_point_sources == 3
    assert urls and {url.split("/")[2] for url in urls} == {stated}
    assert all(url == f"https://{stated}/viz-bin/votable" for url in urls)
    assert stated in probed and not {CDS, "vizier.cfa.harvard.edu"} - {stated} & set(
        probed
    )
    assert without_index_report(sky.provenance.notes) == expected_notes("nvss", stated)


@pytest.mark.parametrize(
    ("host", "message"),
    [
        (None, "vizier_host is required to load a VizieR catalogue"),
        ("", "vizier_host must be a host name"),
        ("https://vizier.cfa.harvard.edu", "vizier_host must be a host name"),
        ("vizier.cfa.harvard.edu/viz-bin", "vizier_host must be a host name"),
        ("vizier cfa", "vizier_host must be a host name"),
    ],
)
def test_a_load_without_a_usable_host_is_refused_before_any_request(
    server: Callable[..., list[str]], host: str | None, message: str
) -> None:
    sent = server((200, _nvss_body()))
    with pytest.raises(ValueError, match=message):
        _ = _load_nvss(WHOLE_SKY, vizier_host=host)
    assert sent == []


@pytest.mark.parametrize("name", ["gleam", "mals", "lotss", "nvss", "vlass", "wenss"])
def test_every_vizier_loader_requires_the_host(
    server: Callable[..., list[str]], name: str
) -> None:
    """No default: a call that names no host fails, naming the setting."""
    sent = server((200, _nvss_body()))
    with pytest.raises(TypeError, match="vizier_host"):
        _ = loader_registry.loader(name)(max_rows=5, precision=PrecisionConfig.double())
    assert sent == []


def test_rows_of_one_answer_load_from_one_request(server):
    sent = server((200, _nvss_body()))
    sky = _load_nvss(WHOLE_SKY)
    assert sorted(np.asarray(sky.point.flux)) == sorted(NVSS_FLUXES)
    assert len(sent) == 1 and "-source=VIII/65/nvss\n" in sent[0]


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (OUTAGE, "Postgres connect error"),
        (HTML_200, "not a VOTable"),
        ((200, b""), "not a VOTable"),
        ((CDS_404_STATUS, CDS_404_PAGE), "HTTP status 404"),
    ],
    ids=["outage-votable-200", "html-200", "empty-body-200", "cds-404"],
)
def test_an_answer_that_is_not_a_catalogue_answer_names_who_was_asked_what(
    server, answer, message
):
    """The captured mirror outage (HTTP 200) and the captured CDS page (404)."""
    server(answer)
    with pytest.raises(RuntimeError, match=message) as raised:
        _load_nvss(SkyRegion.sky_circle(150.0, 2.0, 0.5))
    text = str(raised.value)
    assert f"({HOST}, table 'VIII/65/nvss', " in text
    assert "SkyRegion.sky_circle(ra=150.0000°, dec=2.0000°, radius=0.5000°)" in text


def test_the_error_names_the_box_or_the_missing_region(server):
    server(HTML_200)
    with pytest.raises(
        RuntimeError, match=r"table 'VIII/65/nvss', SkyRegion\.coordinate_range"
    ):
        _load_nvss(SkyRegion.coordinate_range(149.0, 151.0, 1.5, 2.5))
    with pytest.raises(RuntimeError, match=r"table 'VIII/65/nvss', no region"):
        _load_nvss(None, max_rows=5)


@pytest.mark.parametrize("max_rows", [0, -1, True])
@pytest.mark.parametrize("region", [None, WHOLE_SKY], ids=["no-region", "region"])
def test_a_row_limit_that_is_not_positive_raises_before_any_request(
    server: Callable[..., list[str]], max_rows: int, region: SkyRegion | None
) -> None:
    """astroquery reads 0 and -1 as "no limit": the parent sent
    ``-out.max=unlimited``, and without a region it passed the guard against
    an unasked whole-table download."""
    sent = server((200, _nvss_body()))
    with pytest.raises(ValueError, match="max_rows must be a positive integer"):
        _ = _load_nvss(region, max_rows=max_rows)
    assert sent == []


CDS = "vizier.cds.unistra.fr"


def _probe_with_reachable(
    monkeypatch: pytest.MonkeyPatch, *reachable: str
) -> list[str]:
    """Run the real availability probe against sockets that answer only for
    the ``reachable`` hosts; return the hosts probed."""
    probed: list[str] = []

    def check_socket(host: str, port: int, timeout: float) -> bool:
        probed.append(host)
        return host in reachable

    network.clear_cache()
    monkeypatch.setattr(network, "_check_socket", check_socket)
    monkeypatch.setattr(vizier_core, "require_service", network.require_service)
    return probed


def test_the_probe_asks_the_host_the_query_goes_to(
    server: Callable[..., list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client queries ``HOST``; CDS is down. The parent probed CDS alone
    and refused a load the queried server would have answered."""
    sent = server((200, _nvss_body()))
    probed = _probe_with_reachable(monkeypatch, HOST)
    try:
        assert _load_nvss(WHOLE_SKY).n_point_sources == 3
    finally:
        network.clear_cache()
    assert CDS not in probed and HOST in probed
    assert len(sent) == 1


def test_an_unreachable_queried_host_is_named_although_cds_answers(
    server: Callable[..., list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = server((200, _nvss_body()))
    _ = _probe_with_reachable(monkeypatch, CDS)
    try:
        with pytest.raises(ConnectionError, match=rf"VizieR \({HOST}\) is unreachable"):
            _ = _load_nvss(WHOLE_SKY)
    finally:
        network.clear_cache()
    assert sent == []


def test_get_catalog_columns_probes_the_host_it_queries(
    columns_server: Callable[..., list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``columns_server`` gives the inspector the loader's client for ``HOST``."""
    monkeypatch.setattr(vizier_inspect, "require_service", network.require_service)
    sent = columns_server((200, _nvss_body(1)))
    probed = _probe_with_reachable(monkeypatch, HOST)
    try:
        assert (
            vizier_inspect.get_catalog_columns("nvss", vizier_host=VIZIER_HOST)[
                "columns"
            ][0]
            == "RAJ2000"
        )
    finally:
        network.clear_cache()
    assert CDS not in probed and HOST in probed
    assert len(sent) == 1


FETCH_ERRORS: list[Exception] = [
    ConnectionError("reset"),
    ConnectionResetError("reset by peer"),
    TimeoutError("timed out"),
    requests.ConnectionError("refused"),
    requests.ReadTimeout("read timed out"),
]


def _error_id(error: Exception) -> str:
    return type(error).__module__ + type(error).__name__


def _fail_every_request(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    """Make the HTTP session raise *error* instead of answering."""

    def request(self: object, method: str, url: str, **kwargs: object) -> NoReturn:
        raise error

    monkeypatch.setattr(requests.Session, "request", request)


@pytest.mark.parametrize("error", FETCH_ERRORS, ids=_error_id)
@pytest.mark.parametrize(
    ("region", "named"),
    [
        (SkyRegion.sky_circle(150.0, 2.0, 0.5), "SkyRegion.sky_circle(ra=150.0000°"),
        (
            SkyRegion.coordinate_range(149.0, 151.0, 1.5, 2.5),
            "SkyRegion.coordinate_range(",
        ),
    ],
    ids=["cone", "box"],
)
def test_a_request_that_fails_names_who_was_asked_what(
    server: Callable[..., list[str]],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    region: SkyRegion,
    named: str,
) -> None:
    """The builtin ``ConnectionError`` passed through unnamed, unlike every
    other error of the request."""
    _ = server(HTML_200)
    _fail_every_request(monkeypatch, error)
    with pytest.raises(RuntimeError) as raised:
        _ = _load_nvss(region)
    text = str(raised.value)
    assert f"({HOST}, table 'VIII/65/nvss', {named}" in text
    assert raised.value.__cause__ is error


@pytest.mark.parametrize(
    "error",
    [TypeError("bug"), AttributeError("bug"), NameError("bug")],
    ids=_error_id,
)
def test_a_programming_error_of_the_request_is_not_relabelled(
    server: Callable[..., list[str]],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    _ = server(HTML_200)
    _fail_every_request(monkeypatch, error)
    with pytest.raises(Exception) as raised:
        _ = _load_nvss(SkyRegion.sky_circle(150.0, 2.0, 0.5))
    assert raised.value is error


def test_a_failed_cone_of_a_union_raises_naming_that_cone(server):
    """The second cone's answer is the captured outage: nothing loads."""
    server((200, _nvss_body()), OUTAGE)
    region = SkyRegion.union(
        [SkyRegion.sky_circle(0.0, 0.0, 10.0), SkyRegion.sky_circle(40.0, 0.0, 20.0)]
    )
    with pytest.raises(
        RuntimeError, match=r"SkyRegion\.sky_circle\(ra=40\.0000°.*radius=20"
    ):
        _load_nvss(region)


@pytest.mark.parametrize(
    "bad", [OUTAGE, HTML_200], ids=["outage-votable-200", "html-200"]
)
@pytest.mark.parametrize("how", ["region", "max_rows"])
def test_a_failed_answer_is_not_cached(server, tmp_path, bad, how):
    """astroquery keeps any HTTP 200 answer for a week, so the same load went
    on failing after the server came back."""
    region, kwargs = (WHOLE_SKY, {}) if how == "region" else (None, {"max_rows": 5})
    server(bad)
    with pytest.raises(RuntimeError):
        _load_nvss(region, **kwargs)
    server((200, _nvss_body()))
    sky = _load_nvss(region, **kwargs)
    assert sky.n_point_sources == 3
    assert list(tmp_path.rglob("*.pickle")) == []


def test_a_catalogue_answer_is_not_read_from_a_cache_either(server):
    server((200, _nvss_body(3)))
    assert _load_nvss(WHOLE_SKY).n_point_sources == 3
    server((200, _nvss_body(5)))
    assert _load_nvss(WHOLE_SKY).n_point_sources == 5


def test_a_genuine_empty_answer_is_an_empty_model(server):
    sent = server(EMPTY)
    assert _load_nvss(SkyRegion.sky_circle(150.0, 2.0, 0.5)).n_point_sources == 0
    # Asked again raw, since astroquery parses a failure to nothing too.
    assert len(sent) == 2 and sent[0] == sent[1]


def test_rows_beside_a_server_error_raise(server):
    """Constructed: the captured rows with the captured outage's error. The
    parent loaded the rows and dropped the error."""
    error = b'<INFO name="Error" value="Postgres connect error"/>\n</VOTABLE>'
    server((200, _nvss_body().replace(b"</VOTABLE>", error)))
    with pytest.raises(RuntimeError, match="Postgres connect error"):
        _load_nvss(WHOLE_SKY)


def test_rows_with_an_http_error_status_raise(server):
    server((503, _nvss_body()))
    with pytest.raises(RuntimeError, match="HTTP status 503"):
        _load_nvss(WHOLE_SKY)


HTML_404 = b"<!doctype html><html><body>Not Found</body></html>"


@pytest.mark.parametrize(
    ("status", "named"),
    [
        (404, r"HTTP status 404 \(Not Found\)"),
        (503, r"HTTP status 503 \(Service Unavailable\)"),
    ],
)
@pytest.mark.parametrize("region", [WHOLE_SKY, None], ids=["cone", "no-region"])
def test_an_http_error_status_is_not_called_a_schema_change(
    server, status, named, region
):
    """The parent ended every failed request, this one too, with "the VizieR
    schema may have changed" (cmp-code-24)."""
    server((status, HTML_404))
    with pytest.raises(RuntimeError, match=named) as raised:
        _load_nvss(region, max_rows=5)
    text = str(raised.value)
    assert HOST in text and "VIII/65/nvss" in text
    assert "schema" not in text and "network issue" not in text


def test_a_renamed_column_is_still_called_a_schema_change(server):
    warning = (
        b'<INFO name="Warning" value="Column \'S1.4\' unknown in '
        b"'VIII/65/nvss'\"/>\n</VOTABLE>"
    )
    server((200, _nvss_body().replace(b"</VOTABLE>", warning)))
    with pytest.raises(RuntimeError, match="schema may have changed"):
        _load_nvss(WHOLE_SKY)


def test_rows_beside_an_unknown_column_raise(server):
    """Constructed: VizieR's warning that it does not know a column asked for
    (captured for VLASS, ``RENAMED_COLUMNS_VOTABLE``) beside rows. A missing
    size column would otherwise load every source as a point."""
    warning = (
        b'<INFO name="Warning" value="Column \'MajAxis\' unknown in '
        b"'VIII/65/nvss'\"/>\n</VOTABLE>"
    )
    server((200, _nvss_body().replace(b"</VOTABLE>", warning)))
    with pytest.raises(RuntimeError, match="does not know column.*'MajAxis'"):
        _load_nvss(WHOLE_SKY, source_sizes="intrinsic", size_upper_limits="zero")


def test_an_answer_cut_off_without_a_row_limit_raises(server):
    """The captured answer says ``OVERFLOW`` because it was asked for 25 rows;
    the same answer to a request for every row is an unknown part of them."""
    server((200, answer_bytes("nvss")))
    with pytest.raises(RuntimeError, match="OVERFLOW.*although no max_rows"):
        _load_nvss(WHOLE_SKY)
    sky = _load_nvss(None, max_rows=25)
    assert sky.n_point_sources == 25
    assert "VizieR stopped the query at max_rows=25" in sky.provenance.notes


def test_a_load_stopped_at_max_rows_declares_no_completeness_band(
    server: Callable[..., list[str]],
) -> None:
    """The parent declared the band from the flux cut although the 25 rows are
    not every NVSS source above it, so the combiner's flux-tiling rule could
    pass a catalogue that is incomplete."""
    _ = server((200, answer_bytes("nvss")))
    stopped = _load_nvss(None, max_rows=25)
    assert stopped.provenance.notes is not None
    assert "VizieR stopped the query at max_rows=25" in stopped.provenance.notes
    assert stopped.provenance.flux_completeness_jy is None
    assert stopped.provenance.flux_completeness_freq_hz is None
    assert not stopped.provenance.has_flux_completeness
    # 25 rows under a limit of 26 did not stop, and keep the band.
    complete = _load_nvss(None, max_rows=26)
    assert complete.provenance.flux_completeness_jy == (0.0, math.inf)
    assert complete.provenance.flux_completeness_freq_hz == 1.4e9


def test_the_captured_answers_report_their_truncation():
    for key in VIZIER_TABLES:
        content = answer_bytes(key)
        answer = vizier_core._read_vizier_answer(
            200, content, vizier_table=VIZIER_TABLES[key][1], columns=()
        )
        assert answer.truncated and answer.has_rows and answer.errors == ()
        assert len(re.findall(rb"<TR>", content)) == 25
        quiet = re.sub(
            rb'<INFO name="QUERY_STATUS" value="OVERFLOW".*?</INFO>', b"", content
        )
        assert not vizier_core._read_vizier_answer(
            200, quiet, vizier_table=VIZIER_TABLES[key][1], columns=()
        ).truncated


def test_the_stream_reader_keeps_what_an_info_before_and_after_the_rows_says():
    """INFO elements anywhere count, whatever encloses them."""
    table = "VIII/65/nvss"
    body = _nvss_body()
    for place in (b"<RESOURCE ", b"<DATA>", b"</TABLE>", b"</VOTABLE>"):
        info = b'<INFO name="Error" value="broken"/>'
        content = body.replace(place, info + place, 1)
        assert content != body
        answer = vizier_core._read_vizier_answer(
            200, content, vizier_table=table, columns=()
        )
        assert answer.errors == ("broken",) and answer.has_rows, place
    cut = body[: body.index(b"</TABLEDATA>")]
    (error,) = vizier_core._read_vizier_answer(
        200, cut, vizier_table=table, columns=()
    ).errors
    assert error.startswith("the answer is not a VOTable")


# =========================================================================
# Exact table names
# =========================================================================


def _renamed(content: bytes, old: str, new: str) -> bytes:
    renamed = content.replace(f'name="{old}"'.encode(), f'name="{new}"'.encode())
    assert renamed != content
    return renamed


@pytest.mark.parametrize(
    "name", ["VIII/65/nvss2", "VIII/65/nvs", "III/65/nvss", "nvss"]
)
def test_a_table_whose_name_only_resembles_the_one_asked_for_is_not_read(server, name):
    server((200, _renamed(_nvss_body(), "VIII/65/nvss", name)))
    with pytest.raises(RuntimeError, match=r"not the requested\s+table 'VIII/65/nvss'"):
        _load_nvss(WHOLE_SKY)


def _two_tables(first: bytes, second: bytes) -> bytes:
    """One answer holding both answers' RESOURCEs."""
    resource = re.search(rb"<RESOURCE .*</RESOURCE>", second, flags=re.S)
    assert resource is not None
    body = (
        resource.group().replace(b"VIII_65_nvss", b"other").replace(b"yCat_8065", b"o")
    )
    return first.replace(
        b"</VOTABLE>",
        body.replace(b'ID="J2000"', b'ID="K"').replace(b'ref="J2000"', b'ref="K"')
        + b"</VOTABLE>",
    )


@pytest.mark.parametrize("sibling_first", [True, False])
def test_the_named_table_is_read_among_siblings_with_similar_names(
    server, sibling_first
):
    right = _nvss_body(3)
    sibling = _renamed(_nvss_body(5), "VIII/65/nvss", "VIII/65/nvss2")
    first, second = (sibling, right) if sibling_first else (right, sibling)
    server((200, _two_tables(first, second)))
    assert _load_nvss(WHOLE_SKY).n_point_sources == 3


# =========================================================================
# get_catalog_columns
# =========================================================================


@pytest.fixture
def columns_server(server, monkeypatch):
    monkeypatch.setattr(vizier_inspect, "Vizier", vizier_core.Vizier)
    monkeypatch.setattr(vizier_inspect, "require_service", lambda *_a, **_k: None)
    vizier_inspect.get_catalog_columns.cache_clear()
    yield server
    vizier_inspect.get_catalog_columns.cache_clear()


def test_get_catalog_columns_asks_for_the_one_table(columns_server):
    sent = columns_server((200, _nvss_body(1)))
    found = vizier_inspect.get_catalog_columns("nvss", vizier_host=VIZIER_HOST)
    assert found["columns"] == [
        "RAJ2000",
        "DEJ2000",
        "S1.4",
        "MajAxis",
        "MinAxis",
        "PA",
    ]
    assert found["column_details"]["S1.4"]["unit"] == "mJy"
    (request,) = sent
    assert "-source=VIII/65/nvss\n" in request
    assert "-out.max=1\n" in request and "-out.all" in request


def test_get_catalog_columns_reads_only_the_table_of_that_name(columns_server):
    sibling = _renamed(_nvss_body(5), "VIII/65/nvss", "VIII/65/nvss2")
    columns_server((200, _two_tables(sibling.replace(b'"PA"', b'"QA"'), _nvss_body(1))))
    assert (
        vizier_inspect.get_catalog_columns("nvss", vizier_host=VIZIER_HOST)["columns"][
            -1
        ]
        == "PA"
    )
    vizier_inspect.get_catalog_columns.cache_clear()
    columns_server((200, sibling))
    with pytest.raises(RuntimeError, match="did not return the table 'VIII/65/nvss'"):
        vizier_inspect.get_catalog_columns("nvss", vizier_host=VIZIER_HOST)


def test_get_catalog_columns_uses_the_loader_client_without_a_cache(
    server: Callable[..., list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Through the module's own client, not one a fixture puts in its place:
    astroquery's client keeps every HTTP 200 answer on disk for a week."""
    monkeypatch.setattr(vizier_inspect, "require_service", _no_service_check)
    vizier_inspect.get_catalog_columns.cache_clear()
    sent = server((200, _nvss_body(1)))
    try:
        assert (
            vizier_inspect.get_catalog_columns("nvss", vizier_host=VIZIER_HOST)[
                "columns"
            ][0]
            == "RAJ2000"
        )
        vizier_inspect.get_catalog_columns.cache_clear()
        assert (
            vizier_inspect.get_catalog_columns("nvss", vizier_host=VIZIER_HOST)[
                "columns"
            ][0]
            == "RAJ2000"
        )
    finally:
        vizier_inspect.get_catalog_columns.cache_clear()
    assert len(sent) == 2
    assert list(tmp_path.rglob("*.pickle")) == []


def _no_service_check(*_args: object, **_kwargs: object) -> None:
    return None


def test_get_catalog_columns_names_an_http_error_status(columns_server):
    """The parent said "No tables returned from VizieR"."""
    columns_server((404, HTML_404))
    with pytest.raises(RuntimeError, match=r"HTTP status 404 \(Not Found\)"):
        vizier_inspect.get_catalog_columns("nvss", vizier_host=VIZIER_HOST)


def test_get_catalog_columns_retries_after_an_outage(columns_server):
    """Neither its own cache nor astroquery's keeps the failure."""
    columns_server(OUTAGE)
    with pytest.raises(RuntimeError, match="Failed to query VizieR columns"):
        vizier_inspect.get_catalog_columns("nvss", vizier_host=VIZIER_HOST)
    columns_server((200, _nvss_body(1)))
    assert (
        vizier_inspect.get_catalog_columns("nvss", vizier_host=VIZIER_HOST)["columns"][
            0
        ]
        == "RAJ2000"
    )


# =========================================================================
# Values as printed
# =========================================================================


def _expected_values(texts: list[str], exponent: int) -> list[float]:
    """The doubles nearest the printed decimals times ``10**exponent``."""
    scale = Fraction(10) ** exponent
    return [
        float(Fraction(text.strip()) * scale) if text.strip() else math.nan
        for text in texts
    ]


def _hexes(values) -> list[str]:
    return [float(value).hex() for value in values]


def _parsed(content: bytes, table: str) -> Table:
    tables = VizierClass()._parse_result(_http_response(200, content))
    (found,) = [t for t in tables if t.meta["name"] == table]
    return found


def _numeric_columns(info, names) -> list[tuple[str, int]]:
    """The entry's number columns an answer holds, with the power of ten each
    is loaded with (mJy to Jy, MHz to Hz)."""
    key = next(k for k, entry in VIZIER_POINT_CATALOGS.items() if entry is info)
    flux = former_flux(key)
    candidates = [
        (flux.column, flux.decimal_exponent),
        *(() if info.spectral_index is None else ((info.spectral_index.column, 0),)),
        *(
            ()
            if info.sizes is None
            else (
                (info.sizes.major_col, 0),
                (info.sizes.minor_col, 0),
                (info.sizes.pa_col, 0),
            )
        ),
        (info.freq_col, 6),
    ]
    return [(c, e) for c, e in candidates if c is not None and c in names]


def _loaded_column(key: str, table: Table, column: str) -> np.ndarray:
    """What the loader makes of a number column: a flux through the extractor
    (at a limit every row passes, without row rules), a frequency through its
    reader, any other column through the plain reader."""
    info = VIZIER_POINT_CATALOGS[key]
    if column == former_flux(key).column:
        return vizier_core._extract_vizier_sources(
            position_frame="icrs",
            catalog_key=key,
            info=info,
            catalog=table,
            flux=former_flux(key),
            flux_limit=-1e300,
            freq_mhz=info.freq_mhz,
            row_rules=(),
            repeats=None,
        ).flux_jy
    if column == info.freq_col:
        return vizier_core._catalog_frequencies_hz(table, column, catalog_key=key)
    return vizier_core._extract_masked_column(table, column, catalog_key=key)


@pytest.mark.parametrize("key", sorted(VIZIER_TABLES))
def test_the_declared_widths_leave_every_printed_number_recoverable(key):
    """Whole tables, not only the captured rows: a float32 tells any two
    decimals of up to 6 significant digits apart and a float64 of up to 15, and
    the declared ``width`` bounds the digits of a fixed-point column. The only
    scaled column that is wider is MALS DR2's ``E18`` flux."""
    info = VIZIER_POINT_CATALOGS[key]
    fields = field_attributes(key)
    for column, exponent in _numeric_columns(info, fields):
        declared = fields[column]
        if declared["datatype"] == "int" or (
            declared["datatype"] == "double" and not exponent
        ):
            continue
        precision = declared["precision"]
        if precision.startswith("E"):
            digits = int(precision[1:]) + 1
        else:
            digits = int(declared["width"]) - 1  # the point takes one character
        recoverable = digits <= (6 if declared["datatype"] == "float" else 15)
        assert recoverable == ((key, column) != ("mals_dr2", "FluxTot")), column


@pytest.mark.parametrize("key", sorted(VIZIER_TABLES))
def test_every_number_column_is_the_double_nearest_the_printed_text(key):
    info = VIZIER_POINT_CATALOGS[key]
    content = answer_bytes(key)
    texts = printed_columns(content)
    table = _parsed(content, info.vizier_table)
    columns = _numeric_columns(info, texts)
    assert columns[0][0] == former_flux(key).column
    for column, exponent in columns:
        assert _hexes(_loaded_column(key, table, column)) == _hexes(
            _expected_values(texts[column], exponent)
        ), column


@pytest.mark.parametrize(
    ("folder", "key"),
    [("mals_dr1", "mals_dr1"), ("mals_dr2", "mals_dr2"), ("wenss", "wenss")],
)
def test_every_number_column_of_the_recorded_cones_is_as_printed(folder, key):
    """The larger recorded answers, which hold ``SpMALS`` (single precision,
    ``E4``) and ``FluxTot`` (``E18``, more digits than a double holds) values."""
    info = VIZIER_POINT_CATALOGS[key]
    compared: dict[str, int] = {}
    for path in sorted((FIXTURES / folder).glob("*.vot")):
        content = path.read_bytes()
        if info.vizier_table not in table_names(content) or b"<TR>" not in content:
            continue
        texts = printed_columns(content)
        table = _parsed(content, info.vizier_table)
        for column, exponent in _numeric_columns(info, texts):
            assert _hexes(_loaded_column(key, table, column)) == _hexes(
                _expected_values(texts[column], exponent)
            ), (path.name, column)
            compared[column] = compared.get(column, 0) + sum(
                bool(text.strip()) for text in texts[column]
            )
    assert compared[former_flux(key).column] > 100
    if key == "mals_dr1":
        assert compared["SpMALS"] == 51


@pytest.mark.parametrize("key", sorted(VIZIER_TABLES))
def test_a_row_printed_at_the_typed_limit_loads(key):
    """The limit typed as the printed number: every row of the captured answer
    at or above it loads, in the order served (MALS keeps one detection)."""
    info = VIZIER_POINT_CATALOGS[key]
    content = answer_bytes(key)
    texts = printed_columns(content)[former_flux(key).column]
    exponent = former_flux(key).decimal_exponent
    fluxes = _expected_values(texts, exponent)
    table = _parsed(content, info.vizier_table)
    selection = "all" if "all" in info.row_selections else former_selection(key)
    for limit in sorted(set(fluxes)):
        sources = vizier_core._extract_vizier_sources(
            position_frame="icrs",
            catalog_key=key,
            info=info,
            catalog=table,
            flux=former_flux(key),
            flux_limit=limit,
            freq_mhz=info.resolve_freq_mhz(selection),
            row_rules=info.resolve_row_rules(selection),
            repeats=info.resolve_repeat_detections(selection),
        )
        assert _hexes(sources.flux_jy) == _hexes(f for f in fluxes if f >= limit)


# (catalogue, column) that loads with each power of ten.
SCALED_COLUMNS = {
    0: ("nvss", "MajAxis"),
    -3: ("nvss", "S1.4"),
    6: ("mals_dr2", "RefFreq"),
}


#: MALS DR2 ``FluxP`` (mJy/beam, ``F24.18``) as CfA serves it (2026-12-03),
#: of 20, 19 and 22 significant digits.
FLUXP_TEXTS = (
    "15.378602823979997893",
    "7.044767934739999404",
    "1331.737761043340015021",
)


def _one_column(values, dtype, precision, exponent) -> tuple[str, Table, str]:
    """A table whose ``SCALED_COLUMNS`` column holds ``values``."""
    key, name = SCALED_COLUMNS[exponent]
    column = MaskedColumn(np.array(values, dtype=dtype), name=name)
    if precision is not None:
        column.meta["precision"] = precision
    if exponent == 6:
        column.unit = "MHz"
    place = Column(np.full(len(values), 10.0))
    return key, Table([place, place, column], names=["RAJ2000", "DEJ2000", name]), name


@pytest.mark.parametrize(
    ("values", "dtype", "precision", "exponent", "expected"),
    [
        # Single precision: the printed decimal, not the float32 noise.
        ([0.93, 4.1, 9999.99], np.float32, "2", 0, [0.93, 4.1, 9999.99]),
        ([0.93, 4.1], np.float32, "F2", -3, [0.00093, 0.0041]),
        ([-0.84743, 1.2345e-10, 0.0], np.float32, "E4", 0, [-0.84743, 1.2345e-10, 0.0]),
        ([-0.84743], np.float32, "E4", -3, [-0.00084743]),
        # Double precision: nearest already, unless scaled.
        ([4.1, 0.1 + 0.2], np.float64, None, 0, [4.1, 0.1 + 0.2]),
        ([4.1, 13.357, 1e5], np.float64, "3", -3, [0.0041, 0.013357, 100.0]),
        ([1270.567858258, 64.009], np.float64, "9", 6, [1270567858.258, 64009000.0]),
        # A double printed with more decimals than it holds (MALS DR2 FluxP,
        # F24.18, served on CfA 2026-12-03): the text is the double's value
        # to 18 decimals, so the load is the double nearest text / 1000.
        (
            [float(t) for t in FLUXP_TEXTS],
            np.float64,
            "18",
            -3,
            [float(Decimal(t) / 1000) for t in FLUXP_TEXTS],
        ),
        # Text is exact whatever its length.
        (["4.1", "-4.1492e-01"], "U12", None, -3, [0.0041, -0.00041492]),
    ],
)
def test_numbers_are_read_back_through_their_declared_precision(
    values, dtype, precision, exponent, expected
):
    key, table, name = _one_column(values, dtype, precision, exponent)
    assert _hexes(_loaded_column(key, table, name)) == _hexes(expected)


@pytest.mark.parametrize(
    ("value", "dtype", "precision", "exponent"),
    [
        # 4.1234 is not a number of two decimals; 200000.78 is one, but one
        # float32 is nearest to it and to 200000.79 (they are 2**-6 apart).
        (4.1234, np.float32, "2", 0),
        (200000.78, np.float32, "2", 0),
        (1234.5678, np.float32, "E4", 0),
        (4.1234, np.float64, "2", -3),
        # A double whose print to one decimal (0.3) is another double.
        (0.1 + 0.2, np.float64, "1", -3),
    ],
)
def test_a_value_its_declared_precision_does_not_print_raises(
    value, dtype, precision, exponent
):
    key, table, name = _one_column([value], dtype, precision, exponent)
    with pytest.raises(
        RuntimeError, match=rf"'{key}': column '{re.escape(name)}'.*be recovered"
    ):
        _loaded_column(key, table, name)


# =========================================================================
# The text reader
# =========================================================================


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        (
            MaskedColumn([17, 2, 3], dtype=np.int32, mask=[False, True, False]),
            ["17", "", "3"],
        ),
        (MaskedColumn([17, 2], dtype=np.int64), ["17", "2"]),
        (Column([17, 2], dtype=np.int16), ["17", "2"]),
        (MaskedColumn([1.5, 2.25], mask=[True, False]), ["", "2.25"]),
        (MaskedColumn(["a", "bb"], mask=[False, True]), ["a", ""]),
        (Column(["a", "bb"]), ["a", "bb"]),
        (MaskedColumn([b"a", b"bb"], mask=[False, True]), ["a", ""]),
        (MaskedColumn(["a", "bb"], dtype=object, mask=[False, True]), ["a", ""]),
    ],
    ids=[
        "masked-int",
        "unmasked-int",
        "plain-int",
        "masked-float",
        "masked-text",
        "text",
        "masked-bytes",
        "masked-object",
    ],
)
def test_text_reader_gives_every_column_as_text(column, expected):
    """A masked integer column raised ``TypeError`` (it cannot be filled with
    ``""``)."""
    column.name = "Source_id"
    text = vizier_core._extract_text_column(Table([column]), "Source_id")
    assert text.dtype.kind == "U" and text.tolist() == expected


def test_a_load_with_a_masked_integer_identifier_keeps_its_rows(monkeypatch):
    catalog = Table(
        {
            "RAJ2000": [10.0, 11.0],
            "DEJ2000": [-20.0, -21.0],
            "S1.4": [3000.0, 2000.0],
            "Source_id": MaskedColumn([7, 8], dtype=np.int32, mask=[False, True]),
        }
    )
    monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", lambda **_kwargs: catalog)
    sky = vizier_core._load_from_vizier_catalog(
        "nvss",
        1.0,
        max_rows=10,
        precision=PrecisionConfig.double(),
        vizier_host=VIZIER_HOST,
        **stated("nvss"),
    )
    assert list(sky.point.metadata.source_id) == ["7", ""]


def test_catalog_info_asks_for_the_host_only_for_a_live_vizier_query(
    columns_server: Callable[..., list[str]],
) -> None:
    from radiosim.core.sky.diagnostics.discovery import get_catalog_info

    sent = columns_server((200, _nvss_body(1)))
    assert get_catalog_info("gleam_egc")["network_services"] == ["vizier"]
    assert get_catalog_info("racs_low", live=False)["name"] == "racs_low"
    with pytest.raises(ValueError, match="vizier_host is required"):
        _ = get_catalog_info("gleam_egc", live=True)
    assert sent == []
    with pytest.raises(TypeError, match="vizier_host"):
        _ = vizier_inspect.get_catalog_columns("nvss")  # pyright: ignore[reportCallIssue]
    assert sent == []
