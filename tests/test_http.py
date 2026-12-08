"""The polite client: host allow-list, cache, offline mode, retries, declared User-Agent."""

from __future__ import annotations

import json

import pytest

from territory.universe.http import (
    FetchError,
    OfflineMiss,
    PoliteClient,
    RawResponse,
    default_user_agent,
    request_key,
)


class FakeTransport:
    def __init__(self, responses: list[RawResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str, dict]] = []

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, dict(headers)))
        return self.responses.pop(0)


def ok(obj) -> RawResponse:
    return RawResponse(200, json.dumps(obj).encode(), {"content-type": "application/json"})


def client(tmp_path, transport, offline=False) -> PoliteClient:
    sleeps: list[float] = []
    c = PoliteClient(
        name="test",
        allowed_hosts=frozenset({"api.example.org"}),
        rate_per_second=1000.0,
        user_agent="territory-health/0.1 (open-source research prototype)",
        cache_dir=tmp_path,
        offline=offline,
        transport=transport,
        sleep=sleeps.append,
    )
    c.sleeps = sleeps  # type: ignore[attr-defined]
    return c


def test_cache_serves_the_second_request(tmp_path) -> None:
    t = FakeTransport([ok({"a": 1})])
    c = client(tmp_path, t)
    assert c.get_json("https://api.example.org/x", {"q": "1"})[0] == {"a": 1}
    assert c.get_json("https://api.example.org/x", {"q": "1"})[0] == {"a": 1}
    assert len(t.calls) == 1
    method, url, headers = t.calls[0]
    assert method == "GET" and url == "https://api.example.org/x?q=1"
    assert "@" not in headers["User-Agent"]


def test_offline_uses_cache_and_refuses_misses(tmp_path) -> None:
    client(tmp_path, FakeTransport([ok([1])])).get_json("https://api.example.org/y")
    off = client(tmp_path, FakeTransport([]), offline=True)
    assert off.get_json("https://api.example.org/y")[0] == [1]
    with pytest.raises(OfflineMiss):
        off.get_json("https://api.example.org/z")


def test_retries_on_429_then_succeeds(tmp_path) -> None:
    t = FakeTransport([RawResponse(429, b"slow down", {"retry-after": "3"}), ok({"b": 2})])
    c = client(tmp_path, t)
    assert c.get_json("https://api.example.org/r")[0] == {"b": 2}
    assert 3.0 in c.sleeps and c.network_requests == 2


def test_client_errors_are_not_retried(tmp_path) -> None:
    t = FakeTransport([RawResponse(404, b"nope", {})])
    with pytest.raises(FetchError) as exc:
        client(tmp_path, t).get_json("https://api.example.org/missing")
    assert exc.value.status == 404 and len(t.calls) == 1


def test_host_and_scheme_allow_list(tmp_path) -> None:
    c = client(tmp_path, FakeTransport([]))
    with pytest.raises(ValueError):
        c.get_json("https://elsewhere.example.com/x")
    with pytest.raises(ValueError):
        c.get_json("http://api.example.org/x")


def test_post_bodies_have_distinct_cache_keys(tmp_path) -> None:
    t = FakeTransport([ok(1), ok(2)])
    c = client(tmp_path, t)
    assert c.get_json("https://api.example.org/sparql", body="query=A")[0] == 1
    assert c.get_json("https://api.example.org/sparql", body="query=B")[0] == 2
    assert t.calls[0][0] == "POST"
    assert request_key("https://h/x", None, "a") != request_key("https://h/x", None, "b")


def test_default_user_agent(monkeypatch) -> None:
    monkeypatch.delenv("SOME_UA", raising=False)
    assert default_user_agent("SOME_UA") == "territory-health/0.1 (open-source research prototype)"
    monkeypatch.setenv("SOME_UA", "custom-agent/1.0")
    assert default_user_agent("SOME_UA") == "custom-agent/1.0"


def test_rates_stay_under_published_limits() -> None:
    from territory.config import GLEIF_RATE_PER_SECOND, WIKIDATA_RATE_PER_SECOND
    from territory.universe.sec import make_client

    assert GLEIF_RATE_PER_SECOND * 60 < 60  # GLEIF: 60 requests per minute per user
    assert WIKIDATA_RATE_PER_SECOND <= 1
    sec = make_client(offline=True)
    assert sec.limiter.rate <= 2.0  # SEC allows 10 per second; this project stays at 2
