"""
Run FinBERT sentiment over fetched ETF news, aggregated into a strictly
trailing per-(date, ticker) feature panel.

Pipeline:
  1. Load Polygon + Finnhub JSONL dumps and run `providers.news_preprocess`
     (America/New_York market-hours alignment, out-of-range drop, multi-level
     deduplication).
  2. Score unique cleaned article texts once with `ProsusAI/finbert` (cached to
     `data/processed/news_scores_raw.parquet` so re-runs skip GPU inference).
     Signed score = P(positive) - P(negative) in [-1, 1].
  3. Aggregate per `(date, ticker)` and compute strictly trailing rolling
     windows (1d, 5d, 20d) plus cross-sectional 5d sentiment rank.

Output: `data/processed/news_features.parquet` indexed by `(date, ticker)`.
"""
from __future__ import annotations

import pathlib
import time
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from providers.news_preprocess import (
    MARKET_TZ,
    load_news_jsonl,
    preprocess_news,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL = "ProsusAI/finbert"
BATCH = 64
MAXLEN = 256

SENTIMENT_COLS = [
    "news_sent_1d",
    "news_n_1d",
    "news_sent_5d",
    "news_n_5d",
    "news_sent_20d",
    "news_n_20d",
    "cs_rank_news_sent_5d",
]

DEFAULT_SOURCES = {
    "polygon": "data/raw/etf_news.jsonl",
    "finnhub": "data/raw/etf_news_finnhub.jsonl",
}


class FinBERTScorer:
    """Lazy-loaded ProsusAI/finbert sentiment scorer returning P(pos) - P(neg)."""

    def __init__(
        self,
        model_name: str = MODEL,
        batch_size: int = BATCH,
        max_length: int = MAXLEN,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self._tokenizer = None
        self._model = None
        self._pos_idx = None
        self._neg_idx = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = dev
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # ProsusAI/finbert ships .bin weights; transformers>=5 blocks torch.load on
        # torch<2.6 (CVE-2025-32434), so load the safetensors revision instead.
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(
                self.model_name, use_safetensors=True
            )
            .to(dev)
            .eval()
        )
        lbl = {v.lower(): k for k, v in self._model.config.id2label.items()}
        self._pos_idx, self._neg_idx = lbl["positive"], lbl["negative"]

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            return np.empty(0, dtype=np.float32)
        import torch

        self._load()
        out = np.empty(len(texts), dtype=np.float32)
        t0 = time.time()
        for start in range(0, len(texts), self.batch_size):
            chunk = list(texts[start : start + self.batch_size])
            enc = self._tokenizer(
                chunk,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=self.max_length,
            ).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits, dim=-1)
            out[start : start + len(chunk)] = (
                (probs[:, self._pos_idx] - probs[:, self._neg_idx]).cpu().numpy()
            )
            if start % (self.batch_size * 50) == 0:
                done = start + len(chunk)
                rate = done / max(time.time() - t0, 1e-6)
                print(f"    scored {done}/{len(texts)}  ({rate:.0f}/s)", flush=True)
        return out


def score_finbert(texts: Sequence[str]) -> np.ndarray:
    """Convenience wrapper matching the original script entrypoint."""
    return FinBERTScorer()(texts)


def load_all_news_sources(
    root: pathlib.Path = ROOT,
    sources: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load and concatenate all available raw JSONL news dumps."""
    src_map = sources or DEFAULT_SOURCES
    frames = []
    for source_name, rel_path in src_map.items():
        p = root / rel_path
        if not p.exists():
            print(f"  skip {source_name}: {rel_path} missing")
            continue
        df = load_news_jsonl(p, default_source=source_name)
        print(f"  {source_name}: {len(df)} raw rows")
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(
            columns=["source", "article_id", "ticker", "published_raw", "title", "summary", "url"]
        )
    return pd.concat(frames, ignore_index=True)


def aggregate_sentiment_features(
    scored_rows: pd.DataFrame,
    trading_index: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Aggregate scored `(date, ticker, sent)` rows into strictly trailing features.

    Trailing 5d/20d rollups are computed on each ticker's trading-day grid so
    gaps between news days decay properly instead of averaging 5 distant events
    from months apart.
    """
    if scored_rows.empty:
        empty = pd.DataFrame(columns=SENTIMENT_COLS, dtype=np.float32)
        empty.index = pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex([], name="date"), pd.Index([], name="ticker")]
        )
        return empty

    daily = (
        scored_rows.groupby(["date", "ticker"], as_index=True)
        .agg(news_sent_1d=("sent", "mean"), news_n_1d=("sent", "size"))
        .sort_index()
    )

    if trading_index is not None and len(trading_index) > 0:
        tidx = pd.DatetimeIndex(trading_index).tz_localize(None).normalize().sort_values().unique()
    else:
        tidx = pd.DatetimeIndex(daily.index.get_level_values("date").unique()).sort_values()

    parts = []
    for ticker, grp in daily.reset_index().groupby("ticker"):
        g = grp.set_index("date").reindex(tidx)
        g["news_n_1d"] = g["news_n_1d"].fillna(0.0)
        # Keep only dates from this ticker's first observed article onward
        first_valid = grp["date"].min()
        g = g.loc[g.index >= first_valid].copy()
        g["news_sent_5d"] = g["news_sent_1d"].rolling(5, min_periods=1).mean()
        g["news_n_5d"] = g["news_n_1d"].rolling(5, min_periods=1).sum()
        g["news_sent_20d"] = g["news_sent_1d"].rolling(20, min_periods=1).mean()
        g["news_n_20d"] = g["news_n_1d"].rolling(20, min_periods=1).sum()
        g["ticker"] = ticker
        g.index.name = "date"
        # Drop rows that have zero news in the trailing 20 trading days
        g = g.loc[g["news_n_20d"] > 0]
        parts.append(g.reset_index())

    if not parts:
        return aggregate_sentiment_features(pd.DataFrame(columns=["date", "ticker", "sent"]))

    feats = pd.concat(parts, ignore_index=True).set_index(["date", "ticker"]).sort_index()
    feats["cs_rank_news_sent_5d"] = (
        feats.groupby(level="date")["news_sent_5d"].rank(pct=True)
    )
    return feats[SENTIMENT_COLS].astype(np.float32)


def build_news_feature_panel(
    raw_news: pd.DataFrame,
    trading_index: pd.DatetimeIndex,
    *,
    scorer: Callable[[Sequence[str]], np.ndarray] | None = None,
    cache_path: pathlib.Path | None = None,
    alignment: str = "next_trading_day",
    market_tz: str = MARKET_TZ,
) -> tuple[pd.DataFrame, dict]:
    """End-to-end preprocessing, cached FinBERT scoring, and feature aggregation."""
    clean, stats = preprocess_news(
        raw_news, trading_index, alignment=alignment, market_tz=market_tz
    )
    if clean.empty:
        return aggregate_sentiment_features(
            pd.DataFrame(columns=["date", "ticker", "sent"]), trading_index
        ), {"stats": stats.__dict__, "rows": 0, "tickers": 0}

    uniq = clean[["source", "article_id", "text"]].drop_duplicates(
        subset=["source", "article_id"], keep="first"
    ).reset_index(drop=True)

    cached = None
    if cache_path is not None and cache_path.exists():
        cached = pd.read_parquet(cache_path)

    if cached is not None and not cached.empty:
        merged_cache = uniq.merge(
            cached[["source", "article_id", "sent"]],
            on=["source", "article_id"],
            how="left",
        )
        missing_mask = merged_cache["sent"].isna()
    else:
        merged_cache = uniq.copy()
        merged_cache["sent"] = np.nan
        missing_mask = pd.Series(True, index=merged_cache.index)

    if missing_mask.any():
        active_scorer = scorer or FinBERTScorer()
        to_score = merged_cache.loc[missing_mask, "text"].tolist()
        merged_cache.loc[missing_mask, "sent"] = active_scorer(to_score)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            merged_cache[["source", "article_id", "sent"]].to_parquet(cache_path)

    scored_rows = clean.merge(
        merged_cache[["source", "article_id", "sent"]],
        on=["source", "article_id"],
        how="inner",
    )
    feats = aggregate_sentiment_features(scored_rows, trading_index=trading_index)
    info = {
        "stats": stats.__dict__,
        "unique_articles_scored": int(len(merged_cache)),
        "rows": int(len(feats)),
        "tickers": int(feats.index.get_level_values("ticker").nunique()) if not feats.empty else 0,
    }
    return feats, info


def main():
    print("loading news rows...")
    raw_news = load_all_news_sources(ROOT)

    prices_path = ROOT / "data" / "raw" / "prices.parquet"
    if prices_path.exists():
        tidx = pd.read_parquet(prices_path).sort_index().index
    else:
        tidx = pd.read_parquet(ROOT / "data" / "raw" / "market_data.parquet").sort_index().index

    cache = ROOT / "data" / "processed" / "news_scores_raw.parquet"
    feats, info = build_news_feature_panel(raw_news, tidx, cache_path=cache)

    out = ROOT / "data" / "processed" / "news_features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out)
    print(f"\nnews feature panel -> {out}")
    print(f"  info: {info}")
    if not feats.empty:
        print(feats.describe().round(3).to_string())


if __name__ == "__main__":
    main()
