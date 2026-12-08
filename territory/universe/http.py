"""A polite JSON client for GLEIF and Wikidata: declared User-Agent, a token-bucket rate limit,
a gitignored disk cache, retries with backoff, and an offline mode for CI.

It uses the standard library (urllib). Wikimedia's bot filter refused httpx requests that
carried the same User-Agent and headers that urllib and curl sent successfully, so this client
does not use httpx (docs/VERIFICATION.md).

SEC requests do not go through this client; they use asofkit's EdgarClient (2 requests per
second, SEC hosts only).
"""

from __future__ import annotations

import gzip
import json
import os
import random
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode, urlsplit

import pandas as pd

from asofkit.cache import DiskCache
from asofkit.ratelimit import TokenBucket
from territory.config import APP_NAME, CACHE
from territory.text import sha256_text

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
OFFLINE_ENVS = ("TERRITORY_OFFLINE", "ASOFKIT_OFFLINE")


class FetchError(RuntimeError):
    def __init__(self, url: str, status: int, message: str = "") -> None:
        super().__init__(f"HTTP {status} for {url}{': ' + message if message else ''}")
        self.url = url
        self.status = status


class OfflineMiss(RuntimeError):
    """Offline mode is on and the request is not cached."""


@dataclass(frozen=True)
class RawResponse:
    status: int
    body: bytes
    headers: Mapping[str, str]


# A transport takes (method, url, headers, body) and returns a RawResponse.
Transport = Callable[[str, str, Mapping[str, str], bytes | None], RawResponse]


def urllib_transport(
    method: str, url: str, headers: Mapping[str, str], body: bytes | None
) -> RawResponse:
    req = urllib.request.Request(url, data=body, method=method, headers=dict(headers))
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        hdrs = {k.lower(): v for k, v in (exc.headers or {}).items()}
        status = exc.code
    if hdrs.get("content-encoding", "").lower() == "gzip":
        raw = gzip.decompress(raw)
    return RawResponse(status, raw, hdrs)


def offline_from_env() -> bool:
    return any(
        os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
        for name in OFFLINE_ENVS
    )


def default_user_agent(env_var: str) -> str:
    env = os.environ.get(env_var, "").strip()
    if env:
        return env
    return f"{APP_NAME}/0.1 (open-source research prototype)"


def request_key(url: str, params: Mapping[str, str] | None, body: str | None) -> str:
    """The cache key: the full GET URL, or the URL plus a hash of a POST body."""
    if params:
        url = url + "?" + urlencode(sorted(params.items()))
    if body is not None:
        url = url + "#post-sha256=" + sha256_text(body)
    return url


class PoliteClient:
    def __init__(
        self,
        *,
        name: str,
        allowed_hosts: frozenset[str],
        rate_per_second: float,
        user_agent: str,
        cache_dir: str | os.PathLike[str] | None = None,
        offline: bool | None = None,
        refresh: bool = False,
        max_retries: int = 5,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = name
        self.allowed_hosts = allowed_hosts
        self.cache = DiskCache(cache_dir or (CACHE / name))
        self.limiter = TokenBucket(rate_per_second, sleep=sleep)
        self.offline = offline_from_env() if offline is None else offline
        self.refresh = refresh
        self.max_retries = max_retries
        self.transport = transport
        self._sleep = sleep
        self.network_requests = 0
        self.user_agent = user_agent

    def close(self) -> None:  # kept for symmetry with other clients
        return None

    def __enter__(self) -> PoliteClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _check(self, url: str) -> None:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname not in self.allowed_hosts:
            raise ValueError(f"{self.name}: refusing to fetch {url!r}")

    def get_json(
        self,
        url: str,
        params: Mapping[str, str] | None = None,
        *,
        body: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[Any, pd.Timestamp]:
        """GET (or POST when `body` is given) and parse JSON, using the cache when possible."""
        self._check(url)
        key = request_key(url, params, body)
        if not self.refresh:
            hit = self.cache.get(key)
            if hit is not None:
                return json.loads(hit.body), hit.retrieved_at
        if self.offline:
            raise OfflineMiss(f"{self.name}: offline and not cached: {key}")
        full_url = url + ("?" + urlencode(list(params.items())) if params else "")
        content, retrieved_at, ctype = self._fetch(full_url, body, headers)
        self.cache.put(key, content, retrieved_at=retrieved_at, content_type=ctype)
        return json.loads(content), retrieved_at

    def _fetch(
        self, url: str, body: str | None, headers: Mapping[str, str] | None
    ) -> tuple[bytes, pd.Timestamp, str]:
        hdrs = {"User-Agent": self.user_agent, "Accept-Encoding": "gzip"}
        hdrs.update(headers or {})
        method = "GET" if body is None else "POST"
        payload = None if body is None else body.encode("utf-8")
        last: FetchError | None = None
        for attempt in range(self.max_retries + 1):
            self.limiter.acquire()
            self.network_requests += 1
            try:
                resp = self.transport(method, url, hdrs, payload)
            except OSError as exc:
                last = FetchError(url, 0, str(exc))
                self._sleep(min(60.0, 2.0**attempt + random.random()))
                continue
            if resp.status == 200:
                now = pd.Timestamp.now(tz="UTC")
                return resp.body, now, resp.headers.get("content-type", "")
            last = FetchError(url, resp.status, resp.body[:200].decode("utf-8", "replace"))
            if resp.status not in RETRY_STATUSES:
                raise last
            retry_after = str(resp.headers.get("retry-after", "")).strip()
            wait = float(retry_after) if retry_after.isdigit() else 2.0**attempt + random.random()
            self._sleep(min(120.0, wait))
        assert last is not None
        raise last
