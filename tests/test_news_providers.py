"""Unit tests for historical news ingestion providers (mocked HTTP, no network)."""
import json

import pytest

from providers.news import (
    FinnhubNewsProvider,
    NewsArticle,
    PolygonNewsProvider,
    append_articles_jsonl,
    date_windows,
    get_news_provider,
    load_done_tickers,
)


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=30):
        self.calls.append((url, dict(params or {})))
        return self.responses.pop(0)


def test_date_windows_splits_multi_year_ranges_without_gaps():
    wins = date_windows("2024-01-01", "2026-01-05", window_days=365)
    assert len(wins) == 3
    assert wins[0][0] == "2024-01-01"
    assert wins[-1][1] == "2026-01-05"
    assert date_windows("2026-01-10", "2026-01-01") == []


def test_polygon_provider_paginates_and_retries_429():
    session = _FakeSession([
        _FakeResponse({}, status_code=429),
        _FakeResponse({
            "results": [
                {
                    "id": "p1",
                    "published_utc": "2026-03-10T14:00:00Z",
                    "title": "SPY rallies",
                    "description": "Broad equity inflows",
                    "article_url": "https://example.com/p1",
                    "publisher": {"name": "Reuters"},
                    "tickers": ["SPY", "VOO"],
                }
            ],
            "next_url": "https://api.polygon.io/v2/reference/news?cursor=abc",
        }),
        _FakeResponse({
            "results": [
                {
                    "id": "p2",
                    "published_utc": "2026-03-11T21:15:00Z",
                    "title": "After-hours ETF flows",
                    "description": "Tech leads",
                    "article_url": "https://example.com/p2",
                }
            ]
        }),
    ])
    sleeps = []
    provider = PolygonNewsProvider(
        api_key="test-key", rpm=0, session=session, sleep_fn=sleeps.append
    )
    articles = provider.fetch_ticker("SPY", "2026-03-01", "2026-03-31")

    assert len(articles) == 2
    assert sleeps == [5]
    assert articles[0].source == "polygon"
    assert articles[0].publisher == "Reuters"
    assert articles[0].raw_tickers == ("SPY", "VOO")
    # Cursor page passes only apiKey in params
    assert session.calls[-1][1] == {"apiKey": "test-key"}


def test_finnhub_provider_chunks_windows_and_deduplicates_by_id():
    session = _FakeSession([
        _FakeResponse([
            {
                "id": 101,
                "datetime": 1700000000,
                "headline": "QQQ inflows jump",
                "summary": "Tech ETF demand rises",
                "url": "https://example.com/101",
                "source": "Bloomberg",
                "related": "QQQ,SPY",
            }
        ]),
        _FakeResponse([
            {
                "id": 101,  # duplicate across window boundary
                "datetime": 1700000000,
                "headline": "QQQ inflows jump",
                "summary": "Tech ETF demand rises",
                "url": "https://example.com/101",
                "source": "Bloomberg",
                "related": "QQQ,SPY",
            },
            {
                "id": 102,
                "datetime": 1735000000,
                "headline": "Semiconductor ETFs pull back",
                "summary": "",
                "url": "https://example.com/102",
                "source": "MarketWatch",
                "related": "QQQ",
            },
        ]),
    ])
    provider = FinnhubNewsProvider(api_key="fh-key", rpm=0, session=session, sleep_fn=lambda _: None)
    articles = provider.fetch_ticker("QQQ", "2023-11-01", "2025-01-01")

    assert len(articles) == 2
    assert {a.article_id for a in articles} == {"101", "102"}
    assert all(a.published_at.endswith("+00:00") for a in articles)


def test_news_provider_factory_and_jsonl_helpers(tmp_path):
    p = get_news_provider("polygon", api_key="k", rpm=0)
    assert isinstance(p, PolygonNewsProvider)
    with pytest.raises(ValueError, match="Unknown news provider"):
        get_news_provider("unknown_wire", api_key="k")

    out_path = tmp_path / "news.jsonl"
    art = NewsArticle(
        source="polygon",
        article_id="a1",
        ticker="SPY",
        published_at="2026-04-01T15:00:00Z",
        title="Headline",
    )
    assert append_articles_jsonl(out_path, [art]) == 1
    row = json.loads(out_path.read_text(encoding="utf-8").strip())
    assert row["article_id"] == "a1"
    assert row["query_ticker"] == "SPY"

    status_csv = tmp_path / "status.csv"
    assert load_done_tickers(status_csv) == set()
    status_csv.write_text("ticker,start,end,n_articles,status\nSPY,2024-01-01,2025-01-01,10,ok\n")
    assert load_done_tickers(status_csv) == {"SPY"}
