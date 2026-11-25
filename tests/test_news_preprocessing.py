"""Tests for timestamp-aware news preprocessing, market hours, and deduplication."""
import pandas as pd
import pytest

from providers.news_preprocess import (
    PreprocessStats,
    align_to_trading_day,
    canonicalize_url,
    preprocess_news,
)


def _trading_calendar():
    # Mon-Fri with a simulated Wednesday holiday (2026-03-11 removed)
    days = pd.bdate_range("2026-03-02", "2026-03-20")
    return days[days != pd.Timestamp("2026-03-11")]


def test_market_hours_alignment_strict_next_trading_day():
    cal = _trading_calendar()
    # 2026-03-09 is Monday (EDT = UTC-4 after Mar 8 DST spring-forward):
    # - 12:00 UTC = 08:00 EDT (pre-market)
    # - 15:00 UTC = 11:00 EDT (regular session)
    # - 21:30 UTC = 17:30 EDT (after-hours)
    # - 2026-03-10 15:00 UTC (Tue) -> next trading day is Thu 2026-03-12 (Wed is holiday)
    # - 2026-03-14 14:00 UTC (Sat) -> next trading day is Mon 2026-03-16
    ts = pd.Series(pd.to_datetime([
        "2026-03-09T12:00:00Z",
        "2026-03-09T15:00:00Z",
        "2026-03-09T21:30:00Z",
        "2026-03-10T15:00:00Z",
        "2026-03-14T14:00:00Z",
    ], utc=True))

    assigned, sessions = align_to_trading_day(ts, cal, alignment="next_trading_day")
    assert list(sessions) == [
        "pre_market", "regular", "after_hours", "regular", "non_trading_day"
    ]
    assert list(assigned) == [
        pd.Timestamp("2026-03-10"),
        pd.Timestamp("2026-03-10"),
        pd.Timestamp("2026-03-10"),
        pd.Timestamp("2026-03-12"),  # skips Wednesday holiday
        pd.Timestamp("2026-03-16"),  # skips weekend
    ]


def test_market_open_alignment_keeps_premarket_same_day():
    cal = _trading_calendar()
    ts = pd.Series(pd.to_datetime([
        "2026-03-09T12:00:00Z",  # 08:00 EDT pre-market -> same day Mon
        "2026-03-09T13:30:00Z",  # 09:30 EDT open -> next day Tue
        "2026-03-09T20:05:00Z",  # 16:05 EDT after-hours -> next day Tue
    ], utc=True))

    assigned, sessions = align_to_trading_day(ts, cal, alignment="market_open")
    assert list(sessions) == ["pre_market", "regular", "after_hours"]
    assert list(assigned) == [
        pd.Timestamp("2026-03-09"),
        pd.Timestamp("2026-03-10"),
        pd.Timestamp("2026-03-10"),
    ]


def test_out_of_range_articles_are_dropped_not_clipped():
    cal = _trading_calendar()  # ends 2026-03-20
    raw = pd.DataFrame([
        {
            "source": "polygon",
            "article_id": "1",
            "ticker": "SPY",
            "published_raw": "2026-03-19T14:00:00Z",  # maps to 2026-03-20 (valid)
            "title": "Valid article before panel end",
            "summary": "Body",
            "url": "https://example.com/1",
        },
        {
            "source": "polygon",
            "article_id": "2",
            "ticker": "SPY",
            "published_raw": "2026-03-20T18:00:00Z",  # after close on last day -> out of range
            "title": "Post-panel article must be dropped",
            "summary": "Body",
            "url": "https://example.com/2",
        },
    ])
    clean, stats = preprocess_news(raw, cal)
    assert len(clean) == 1
    assert clean.loc[0, "article_id"] == "1"
    assert stats.dropped_out_of_range == 1


def test_multi_level_deduplication_collapses_id_url_and_syndication():
    cal = _trading_calendar()
    raw = pd.DataFrame([
        # Original Polygon article
        {
            "source": "polygon",
            "article_id": "p1",
            "ticker": "QQQ",
            "published_raw": "2026-03-09T14:00:00Z",
            "title": "Tech ETFs Surge on AI Spend!",
            "summary": "Strong inflows",
            "url": "https://wire.example.com/news/ai-spend?utm_source=polygon",
        },
        # Exact same (source, id, ticker)
        {
            "source": "polygon",
            "article_id": "p1",
            "ticker": "QQQ",
            "published_raw": "2026-03-09T14:00:00Z",
            "title": "Tech ETFs Surge on AI Spend!",
            "summary": "Strong inflows",
            "url": "https://wire.example.com/news/ai-spend?utm_source=polygon",
        },
        # Same canonical URL under Finnhub
        {
            "source": "finnhub",
            "article_id": "fh99",
            "ticker": "QQQ",
            "published_raw": 1773068400,  # 2026-03-09T15:00:00Z
            "title": "Slightly different headline",
            "summary": "Same URL",
            "url": "https://wire.example.com/news/ai-spend/?ref=finnhub#top",
        },
        # Syndicated duplicate headline with different URL on same session
        {
            "source": "finnhub",
            "article_id": "fh100",
            "ticker": "QQQ",
            "published_raw": 1773072000,  # 2026-03-09T16:00:00Z
            "title": "tech etfs surge on ai spend",
            "summary": "Different mirror URL",
            "url": "https://mirror.example.com/story/999",
        },
        # Same headline for a DIFFERENT ticker should be kept
        {
            "source": "polygon",
            "article_id": "p1",
            "ticker": "SPY",
            "published_raw": "2026-03-09T14:00:00Z",
            "title": "Tech ETFs Surge on AI Spend!",
            "summary": "Strong inflows",
            "url": "https://wire.example.com/news/ai-spend?utm_source=polygon",
        },
    ])
    clean, stats = preprocess_news(raw, cal)
    assert isinstance(stats, PreprocessStats)
    assert stats.dropped_duplicates == 3
    assert stats.kept == 2
    assert set(clean["ticker"]) == {"QQQ", "SPY"}
    assert canonicalize_url("https://A.COM/path/?x=1#frag") == "https://a.com/path"


def test_no_lookahead_truncation_invariant():
    """Adding articles published after cutoff date T must not alter rows on <= T."""
    cal = _trading_calendar()
    cutoff = pd.Timestamp("2026-03-12")
    base = pd.DataFrame([
        {
            "source": "polygon",
            "article_id": "a1",
            "ticker": "SPY",
            "published_raw": "2026-03-09T15:00:00Z",
            "title": "Early headline",
            "summary": "Details",
            "url": "https://example.com/a1",
        },
    ])
    extended = pd.concat([
        base,
        pd.DataFrame([
            {
                "source": "polygon",
                "article_id": "a2",
                "ticker": "SPY",
                "published_raw": "2026-03-12T15:00:00Z",  # assigned to 2026-03-13
                "title": "Later headline",
                "summary": "Details",
                "url": "https://example.com/a2",
            }
        ]),
    ], ignore_index=True)

    c1, _ = preprocess_news(base, cal)
    c2, _ = preprocess_news(extended, cal)
    pd.testing.assert_frame_equal(
        c1[c1["date"] <= cutoff].reset_index(drop=True),
        c2[c2["date"] <= cutoff].reset_index(drop=True),
    )
