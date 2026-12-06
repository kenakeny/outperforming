"""Tests for FinBERT sentiment aggregation, score caching, and ETL integration."""
import numpy as np
import pandas as pd
import pytest

import etl
from scripts.data.score_sentiment import (
    SENTIMENT_COLS,
    build_news_feature_panel,
)


def _mock_scorer(texts):
    scores = []
    for t in texts:
        low = t.lower()
        if "surge" in low or "rally" in low:
            scores.append(0.8)
        elif "drop" in low or "selloff" in low:
            scores.append(-0.6)
        else:
            scores.append(0.0)
    return np.asarray(scores, dtype=np.float32)


def _sample_news():
    return pd.DataFrame([
        {
            "source": "polygon",
            "article_id": "a1",
            "ticker": "SPY",
            "published_raw": "2026-03-02T15:00:00Z",  # maps to 2026-03-03
            "title": "SPY surge on strong earnings",
            "summary": "Broad rally",
            "url": "https://example.com/a1",
        },
        {
            "source": "polygon",
            "article_id": "a2",
            "ticker": "QQQ",
            "published_raw": "2026-03-02T16:00:00Z",  # maps to 2026-03-03
            "title": "QQQ selloff after rate spike",
            "summary": "Tech drop",
            "url": "https://example.com/a2",
        },
        {
            "source": "finnhub",
            "article_id": "f1",
            "ticker": "SPY",
            "published_raw": "2026-03-04T15:00:00Z",  # maps to 2026-03-05
            "title": "SPY steady in quiet trade",
            "summary": "Flat session",
            "url": "https://example.com/f1",
        },
    ])


def test_build_news_feature_panel_and_score_cache(tmp_path):
    cal = pd.bdate_range("2026-03-02", "2026-03-16")
    cache = tmp_path / "news_scores_raw.parquet"
    calls = []

    def counting_scorer(texts):
        calls.append(len(texts))
        return _mock_scorer(texts)

    feats, info = build_news_feature_panel(
        _sample_news(), cal, scorer=counting_scorer, cache_path=cache
    )
    assert list(feats.columns) == SENTIMENT_COLS
    assert feats.index.names == ["date", "ticker"]
    assert (feats.dtypes == np.float32).all()
    assert calls == [3]
    assert info["tickers"] == 2
    assert cache.exists()

    # On 2026-03-03, SPY (+0.8) ranks above QQQ (-0.6)
    day_03 = feats.xs(pd.Timestamp("2026-03-03"), level="date")
    assert day_03.loc["SPY", "news_sent_1d"] == pytest.approx(0.8, abs=1e-5)
    assert day_03.loc["QQQ", "news_sent_1d"] == pytest.approx(-0.6, abs=1e-5)
    assert day_03.loc["SPY", "cs_rank_news_sent_5d"] > day_03.loc["QQQ", "cs_rank_news_sent_5d"]

    # Second run hits cache and never invokes the scorer again
    feats2, _ = build_news_feature_panel(
        _sample_news(), cal, scorer=counting_scorer, cache_path=cache
    )
    assert calls == [3]
    pd.testing.assert_frame_equal(feats, feats2)


def test_sentiment_features_have_no_lookahead():
    cal = pd.bdate_range("2026-03-02", "2026-03-16")
    cutoff = pd.Timestamp("2026-03-04")
    base = _sample_news().iloc[:2].copy()   # only 2026-03-02 articles (assigned 03-03)
    full = _sample_news()                   # adds 2026-03-04 article (assigned 03-05)

    f1, _ = build_news_feature_panel(base, cal, scorer=_mock_scorer)
    f2, _ = build_news_feature_panel(full, cal, scorer=_mock_scorer)
    pd.testing.assert_frame_equal(
        f1.loc[f1.index.get_level_values("date") <= cutoff],
        f2.loc[f2.index.get_level_values("date") <= cutoff],
    )


def test_etl_stage_sentiment_skips_when_disabled():
    info = etl.stage_sentiment({"sentiment": {"enabled": False}})
    assert info["skipped"] is True
