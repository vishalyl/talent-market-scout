"""Tests for scout.tools.adzuna: client (URL, cache, retry, errors), normalise, and the tool."""
import httpx
import pytest
import respx
import tenacity

from scout.tools import adzuna
from scout.tools.adzuna import AdzunaClient, AdzunaError, normalise, search_jobs

URL = "https://api.adzuna.com/v1/api/jobs/us/search/1"
PAYLOAD = {"count": 1, "results": [{"id": "1", "title": "Data Analyst"}]}


@pytest.fixture
def client(tmp_path):
    c = AdzunaClient(app_id="x", app_key="y", cache_dir=tmp_path / "c", http=httpx.Client())
    yield c
    c.http.close()


@pytest.fixture(autouse=True)
def fast_retry(monkeypatch):
    monkeypatch.setattr(AdzunaClient._get.retry, "wait", tenacity.wait_none())
    monkeypatch.setattr(adzuna.time, "sleep", lambda s: None)


def search(client, **kw):
    args = dict(what="data analyst", where="Austin", country="us")
    args.update(kw)
    return client.search(**args)


# ---------------------------------------------------------------- 1. URL / params
@respx.mock
def test_success_builds_url_and_params(client):
    route = respx.get(url__startswith="https://api.adzuna.com/v1/api/jobs/").mock(
        return_value=httpx.Response(200, json=PAYLOAD)
    )
    assert search(client, page=2, max_days_old=7, exclude="civil") == PAYLOAD
    req = route.calls[0].request
    assert req.url.path == "/v1/api/jobs/us/search/2"
    q = dict(req.url.params)
    assert q["what"] == "data analyst"
    assert "title_only" not in q
    assert q["where"] == "Austin"
    assert q["results_per_page"] == "50"
    assert q["max_days_old"] == "7"
    assert q["what_exclude"] == "civil"
    assert q["app_id"] == "x" and q["app_key"] == "y"


@respx.mock
def test_title_only_and_no_where(client):
    route = respx.get(url__startswith="https://api.adzuna.com/v1/api/jobs/").mock(
        return_value=httpx.Response(200, json=PAYLOAD)
    )
    search(client, where="", title_only=True, country=" IN ")
    req = route.calls[0].request
    q = dict(req.url.params)
    assert req.url.path == "/v1/api/jobs/in/search/1"
    assert q["title_only"] == "data analyst"
    assert "what" not in q and "where" not in q and "what_exclude" not in q


# ---------------------------------------------------------------- 2. cache
@respx.mock
def test_cache_hit_avoids_network(client):
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=PAYLOAD))
    assert search(client) == PAYLOAD
    assert search(client) == PAYLOAD
    assert route.call_count == 1


@respx.mock
def test_different_params_new_request(client):
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=PAYLOAD))
    search(client)
    search(client, what="nurse")
    assert route.call_count == 2


@respx.mock
def test_ttl_zero_disables_cache(tmp_path):
    c = AdzunaClient(app_id="x", app_key="y", cache_dir=tmp_path / "c", cache_ttl_hours=0, http=httpx.Client())
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=PAYLOAD))
    search(c)
    search(c)
    assert route.call_count == 2


# ---------------------------------------------------------------- 3/4/5. retry & errors
@respx.mock
def test_429_then_200(client):
    route = respx.get(URL).mock(
        side_effect=[httpx.Response(429, headers={"Retry-After": "2"}), httpx.Response(200, json=PAYLOAD)]
    )
    assert search(client) == PAYLOAD
    assert route.call_count == 2


@respx.mock
def test_500_exhausts_retries(client):
    route = respx.get(URL).mock(return_value=httpx.Response(500))
    with pytest.raises(AdzunaError, match="HTTP 500"):
        search(client)
    assert route.call_count == 5   # 5 attempts: Adzuna 5xx bursts are usually transient


@respx.mock
def test_401_not_retried(client):
    route = respx.get(URL).mock(return_value=httpx.Response(401))
    with pytest.raises(AdzunaError, match="invalid Adzuna credentials"):
        search(client)
    assert route.call_count == 1


@respx.mock
def test_timeout_unreachable(client):
    route = respx.get(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(AdzunaError, match="unreachable"):
        search(client)
    assert route.call_count == 5   # 5 attempts: Adzuna 5xx bursts are usually transient


@respx.mock
def test_invalid_json(client):
    respx.get(URL).mock(return_value=httpx.Response(200, content=b"not json"))
    with pytest.raises(AdzunaError, match="invalid JSON"):
        search(client)


# ---------------------------------------------------------------- 6. validation
@respx.mock
def test_unsupported_country_no_http(client):
    route = respx.get(url__startswith="https://api.adzuna.com/").mock(return_value=httpx.Response(200, json={}))
    with pytest.raises(AdzunaError, match="not covered"):
        search(client, country="ke")
    assert route.call_count == 0


@respx.mock
def test_missing_credentials(tmp_path):
    route = respx.get(url__startswith="https://api.adzuna.com/").mock(return_value=httpx.Response(200, json={}))
    c = AdzunaClient(app_id="", app_key="", cache_dir=tmp_path / "c", http=httpx.Client())
    with pytest.raises(AdzunaError, match="credentials missing"):
        search(c)
    assert route.call_count == 0


# ---------------------------------------------------------------- 7. normalise
def test_normalise_minimal():
    p = normalise({})
    assert p.title == "" and p.company is None and p.location == "" and p.area == []
    assert p.created is None and p.salary_min is None and p.salary_is_predicted is False
    assert p.id  # hash fallback
    assert p.source == "adzuna"


def test_normalise_full_fields():
    p = normalise(
        {
            "id": 42,
            "title": "  Analyst ",
            "company": {"display_name": "Acme"},
            "location": {"display_name": "Austin, TX", "area": ["US", "Texas"]},
            "created": "2024-05-01T12:30:00Z",
            "salary_min": "50000",
            "salary_max": 70000,
            "salary_is_predicted": "1",
            "category": {"label": "IT Jobs"},
            "redirect_url": "http://x",
        },
        source_query="q",
    )
    assert p.id == "42" and p.title == "Analyst" and p.company == "Acme"
    assert p.area == ["US", "Texas"]
    assert p.created is not None and p.created.utcoffset().total_seconds() == 0
    assert p.salary_min == 50000.0 and p.salary_max == 70000.0
    assert p.salary_is_predicted is True
    assert p.category == "IT Jobs" and p.url == "http://x" and p.source_query == "q"


def test_normalise_bad_created_and_salaries():
    p = normalise({"created": "garbage", "salary_min": 0, "salary_max": -5})
    assert p.created is None and p.salary_min is None and p.salary_max is None
    p = normalise({"salary_min": "abc", "salary_max": None})
    assert p.salary_min is None and p.salary_max is None


def test_normalise_id_falls_back_to_adref():
    assert normalise({"adref": "abc"}).id == "abc"


# ---------------------------------------------------------------- 8. tool
class StubClient:
    def __init__(self, result=None, exc=None):
        self.result, self.exc, self.kwargs = result, exc, None

    def search(self, **kwargs):
        self.kwargs = kwargs
        if self.exc:
            raise self.exc
        return self.result


def call_tool(**extra):
    args = {"what": "data analyst", "where": "Austin", "country": "us", **extra}
    return search_jobs.invoke({"type": "tool_call", "id": "1", "name": "search_jobs", "args": args})


def test_tool_success():
    stub = StubClient({"count": 321, "results": [{"id": "1", "title": "A"}, {"id": "2", "title": "B"}]})
    adzuna.set_client(stub)
    msg = call_tool()
    assert "returned 2 postings" in msg.content
    assert "321" in msg.content
    assert len(msg.artifact) == 2
    assert all(a["_market_count"] == 321 for a in msg.artifact)
    assert stub.kwargs["country"] == "us" and stub.kwargs["page"] == 1


def test_tool_adzuna_error():
    adzuna.set_client(StubClient(exc=AdzunaError("boom")))
    msg = call_tool()
    assert msg.content.startswith("ERROR")
    assert "boom" in msg.content
    assert msg.artifact == []


def test_tool_generic_error():
    adzuna.set_client(StubClient(exc=ValueError("bad")))
    msg = call_tool()
    assert msg.content.startswith("ERROR")
    assert "ValueError" in msg.content
    assert msg.artifact == []


def test_exclude_never_removes_query_words(tmp_path):
    import httpx, respx
    from scout.tools.adzuna import AdzunaClient
    c = AdzunaClient(app_id="x", app_key="y", cache_dir=tmp_path / "c", http=httpx.Client())
    with respx.mock(assert_all_called=True) as m:
        route = m.get(url__regex=r"https://api\.adzuna\.com/.*").respond(json={"count": 0, "results": []})
        c.search(what="Data Analyst", where="Bangalore", country="in", exclude="Data Engineer, Data Scientist")
        q = dict(route.calls[0].request.url.params)
        assert q["what_exclude"] == "Engineer Scientist"
