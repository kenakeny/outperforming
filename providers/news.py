"""Historical financial news ingestion providers (Polygon and Finnhub).

Normalizes vendor-specific payloads into a consistent `NewsArticle` schema
while supporting rate limiting, 429 exponential backoff, pagination / date-
window splitting, and resumable JSONL persistence.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import datetime as dt
import json
import os
import pathlib
import time
from typing import Iterable, Sequence

import pandas as pd
import requests


@dataclass(frozen=True)
class NewsArticle:
    """Normalized representation of one ticker-tagged financial news item."""

    source: str
    article_id: str
    ticker: str
    published_at: str
    title: str
    summary: str = ""
    url: str = ""
    publisher: str = ""
    raw_tickers: tuple[str, ...] = field(default_factory=tuple)

    def to_record(self) -> dict:
        rec = asdict(self)
        rec["raw_tickers"] = list(self.raw_tickers)
        rec["query_ticker"] = self.ticker
        return rec


class RateLimiter:
    """Guarantee a minimum spacing between HTTP requests (60 / rpm seconds)."""

    def __init__(self, rpm: float):
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self._last = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        gap = time.monotonic() - self._last
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        self._last = time.monotonic()


def load_env_key(env_var: str, root: pathlib.Path) -> str:
    """Resolve an API key from the environment or a repo-root `.env` file."""
    key = os.environ.get(env_var)
    if key:
        return key.strip()
    env_file = root / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(env_var) and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == env_var:
                    return v.strip().strip('"').strip("'")
    raise RuntimeError(
        f"{env_var} not found. Set it in your environment or a .env file in {root}."
    )


def date_windows(start: str, end: str, window_days: int = 365) -> list[tuple[str, str]]:
    """Split [start, end] (YYYY-MM-DD strings) into inclusive <=window_days chunks."""
    s = dt.date.fromisoformat(start)
    e = dt.date.fromisoformat(end)
    if e < s:
        return []
    step = dt.timedelta(days=window_days - 1)
    out: list[tuple[str, str]] = []
    cur = s
    while cur <= e:
        chunk_end = min(cur + step, e)
        out.append((cur.isoformat(), chunk_end.isoformat()))
        cur = chunk_end + dt.timedelta(days=1)
    return out


def request_with_backoff(
    session: requests.Session,
    url: str,
    params: dict,
    limiter: RateLimiter,
    *,
    timeout: float = 30.0,
    max_attempts: int = 6,
    sleep_fn=time.sleep,
) -> requests.Response:
    """Execute a GET request with rate limiting and exponential 429 backoff."""
    limiter.wait()
    for attempt in range(max_attempts):
        resp = session.get(url, params=params, timeout=timeout)
        if resp.status_code == 429:
            wait = min(60, (2**attempt) * 5)
            sleep_fn(wait)
            continue
        resp.raise_for_status()
        return resp
    raise RuntimeError(f"Gave up after {max_attempts} HTTP 429 responses for {url}")


class NewsProvider(ABC):
    """Abstract interface for historical financial news providers."""

    name: str = "base"

    @abstractmethod
    def fetch_ticker(self, ticker: str, start: str, end: str) -> list[NewsArticle]:
        """Fetch all normalized news articles for `ticker` in `[start, end]`."""


class PolygonNewsProvider(NewsProvider):
    """Polygon.io `/v2/reference/news` paginated news provider."""

    name = "polygon"
    NEWS_URL = "https://api.polygon.io/v2/reference/news"
    PAGE_LIMIT = 1000

    def __init__(
        self,
        api_key: str,
        rpm: float = 5,
        session: requests.Session | None = None,
        sleep_fn=time.sleep,
    ):
        self.api_key = api_key
        self.limiter = RateLimiter(rpm)
        self.session = session or requests.Session()
        self.sleep_fn = sleep_fn

    def fetch_ticker(self, ticker: str, start: str, end: str) -> list[NewsArticle]:
        articles: list[NewsArticle] = []
        url = self.NEWS_URL
        params = {
            "ticker": ticker,
            "published_utc.gte": start,
            "published_utc.lte": end,
            "order": "asc",
            "sort": "published_utc",
            "limit": self.PAGE_LIMIT,
            "apiKey": self.api_key,
        }
        while True:
            resp = request_with_backoff(
                self.session, url, params, self.limiter, sleep_fn=self.sleep_fn
            )
            payload = resp.json()
            for raw in payload.get("results", []):
                aid = raw.get("id")
                if aid is None:
                    continue
                pub_obj = raw.get("publisher") or {}
                publisher = pub_obj.get("name", "") if isinstance(pub_obj, dict) else str(pub_obj)
                raw_tickers = tuple(str(t) for t in (raw.get("tickers") or []))
                articles.append(
                    NewsArticle(
                        source=self.name,
                        article_id=str(aid),
                        ticker=ticker,
                        published_at=str(raw.get("published_utc") or ""),
                        title=str(raw.get("title") or "").strip(),
                        summary=str(raw.get("description") or "").strip(),
                        url=str(raw.get("article_url") or raw.get("url") or "").strip(),
                        publisher=publisher,
                        raw_tickers=raw_tickers,
                    )
                )
            next_url = payload.get("next_url")
            if not next_url:
                break
            url, params = next_url, {"apiKey": self.api_key}
        return articles


class FinnhubNewsProvider(NewsProvider):
    """Finnhub `/api/v1/company-news` provider with 365-day window chunking."""

    name = "finnhub"
    NEWS_URL = "https://finnhub.io/api/v1/company-news"
    WINDOW_DAYS = 365

    def __init__(
        self,
        api_key: str,
        rpm: float = 60,
        session: requests.Session | None = None,
        sleep_fn=time.sleep,
    ):
        self.api_key = api_key
        self.limiter = RateLimiter(rpm)
        self.session = session or requests.Session()
        self.sleep_fn = sleep_fn

    def fetch_ticker(self, ticker: str, start: str, end: str) -> list[NewsArticle]:
        by_id: dict[str, NewsArticle] = {}
        for w_start, w_end in date_windows(start, end, window_days=self.WINDOW_DAYS):
            params = {
                "symbol": ticker,
                "from": w_start,
                "to": w_end,
                "token": self.api_key,
            }
            resp = request_with_backoff(
                self.session, self.NEWS_URL, params, self.limiter, sleep_fn=self.sleep_fn
            )
            for raw in resp.json():
                aid = raw.get("id", raw.get("url"))
                if aid is None:
                    continue
                ts = raw.get("datetime")
                if ts is not None:
                    published_at = pd.to_datetime(int(ts), unit="s", utc=True).isoformat()
                else:
                    published_at = ""
                related = raw.get("related") or ""
                raw_tickers = tuple(t.strip() for t in str(related).split(",") if t.strip())
                by_id[str(aid)] = NewsArticle(
                    source=self.name,
                    article_id=str(aid),
                    ticker=ticker,
                    published_at=published_at,
                    title=str(raw.get("headline") or "").strip(),
                    summary=str(raw.get("summary") or "").strip(),
                    url=str(raw.get("url") or "").strip(),
                    publisher=str(raw.get("source") or "").strip(),
                    raw_tickers=raw_tickers,
                )
        return list(by_id.values())


_NEWS_PROVIDERS: dict[str, type[NewsProvider]] = {
    PolygonNewsProvider.name: PolygonNewsProvider,
    FinnhubNewsProvider.name: FinnhubNewsProvider,
}


def get_news_provider(name: str, **kwargs) -> NewsProvider:
    """Instantiate a registered historical news provider."""
    key = name.strip().lower()
    if key not in _NEWS_PROVIDERS:
        raise ValueError(f"Unknown news provider '{name}'. Valid providers: {sorted(_NEWS_PROVIDERS)}")
    return _NEWS_PROVIDERS[key](**kwargs)


def load_done_tickers(status_path: pathlib.Path) -> set[str]:
    """Read already-fetched tickers from a resumable status CSV."""
    if not status_path.exists():
        return set()
    return set(pd.read_csv(status_path)["ticker"].astype(str))


def append_articles_jsonl(path: pathlib.Path, articles: Iterable[NewsArticle]) -> int:
    """Append normalized articles to a JSONL file and return the count written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a", encoding="utf-8") as fh:
        for art in articles:
            fh.write(json.dumps(art.to_record(), ensure_ascii=False) + "\n")
            n += 1
    return n
