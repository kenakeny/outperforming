"""Timestamp-aware financial news preprocessing with market-hours alignment.

Handles:
  1. Loading both normalized (`providers.news.NewsArticle`) and legacy raw
     Polygon / Finnhub JSONL dumps.
  2. Converting UTC ISO timestamps and Unix epochs into US Eastern market time
     (`America/New_York`) with DST awareness.
  3. Assigning each article to an effective trading date with strict
     no-lookahead guarantees (dropping out-of-range articles rather than
     clipping them onto the final date in the price panel).
  4. Multi-level deduplication by `(source, article_id, ticker)`, canonical
     URL, and normalized `(ticker, trading_date, title)` to collapse
     cross-provider wire syndication.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import pathlib
import re
from typing import Iterable, Sequence
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pandas as pd

MARKET_TZ = "America/New_York"
MARKET_OPEN_MINUTE = 9 * 60 + 30   # 09:30 ET
MARKET_CLOSE_MINUTE = 16 * 60      # 16:00 ET
VALID_ALIGNMENTS = ("next_trading_day", "market_open")

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class PreprocessStats:
    """Audit counts for each filtering and deduplication step."""

    total_raw: int
    dropped_invalid_ts: int
    dropped_missing_ticker: int
    dropped_empty_text: int
    dropped_out_of_range: int
    dropped_duplicates: int
    kept: int


def parse_utc_timestamp(value, source: str = "") -> pd.Timestamp:
    """Parse an ISO-8601 timestamp or Unix epoch (seconds) into UTC."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    if isinstance(value, (int, np.integer, float, np.floating)):
        return pd.to_datetime(int(value), unit="s", utc=True)
    text = str(value).strip()
    if not text:
        return pd.NaT
    if source == "finnhub" and text.isdigit():
        return pd.to_datetime(int(text), unit="s", utc=True)
    ts = pd.to_datetime(text, utc=True, errors="coerce")
    return ts


def canonicalize_url(url: str) -> str:
    """Strip query parameters, fragments, and trailing slashes for URL dedup."""
    if not url:
        return ""
    raw = str(url).strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    if not parts.netloc:
        return raw.lower()
    scheme = parts.scheme.lower() or "https"
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/")
    return urlunsplit((scheme, netloc, path, "", ""))


def normalize_title(title: str) -> str:
    """Lowercase alphanumeric fingerprint for cross-provider headline dedup."""
    if not title:
        return ""
    return _NON_ALNUM_RE.sub(" ", str(title).lower()).strip()


def clean_text(title: str, summary: str = "") -> str:
    """Join title and summary with normalized whitespace."""
    joined = f"{title or ''} {summary or ''}".strip()
    return _WHITESPACE_RE.sub(" ", joined)


def classify_market_session(
    ts_et: pd.Timestamp,
    trading_dates: set[pd.Timestamp],
) -> str:
    """Label an Eastern-time timestamp as pre_market, regular, after_hours, or non_trading_day."""
    cal_day = ts_et.tz_localize(None).normalize()
    if cal_day not in trading_dates:
        return "non_trading_day"
    minute = ts_et.hour * 60 + ts_et.minute
    if minute < MARKET_OPEN_MINUTE:
        return "pre_market"
    if minute < MARKET_CLOSE_MINUTE:
        return "regular"
    return "after_hours"


def align_to_trading_day(
    published_utc: pd.Series,
    trading_index: pd.DatetimeIndex,
    *,
    alignment: str = "next_trading_day",
    market_tz: str = MARKET_TZ,
) -> tuple[pd.Series, pd.Series]:
    """Map UTC publication timestamps to effective trading dates without lookahead.

    Parameters
    ----------
    published_utc : Series of tz-aware UTC timestamps
    trading_index : sorted DatetimeIndex of valid market trading days (tz-naive)
    alignment :
        - "next_trading_day" (default): strict no-lookahead; any article on ET
          calendar day `d` maps to the first trading day strictly > `d`.
        - "market_open": pre-market articles (< 09:30 ET) on a trading day `d`
          map to `d`; regular, after-hours, and non-trading-day articles map to
          the first trading day strictly > `d`.

    Returns
    -------
    (assigned_date, session_label) aligned to `published_utc.index`.
    Articles that fall after `trading_index[-1]` receive `pd.NaT`.
    """
    if alignment not in VALID_ALIGNMENTS:
        raise ValueError(f"alignment must be one of {VALID_ALIGNMENTS}, got '{alignment}'")
    if len(trading_index) == 0:
        raise ValueError("trading_index must be non-empty")

    tidx = pd.DatetimeIndex(trading_index).tz_localize(None).normalize().sort_values().unique()
    tidx_ns = tidx.asi8
    trading_set = set(tidx)

    ts_et = published_utc.dt.tz_convert(market_tz)
    sessions = [
        classify_market_session(t, trading_set) if pd.notna(t) else "invalid"
        for t in ts_et
    ]
    cal_days = ts_et.dt.tz_localize(None).dt.normalize()
    cal_ns = cal_days.astype("int64").to_numpy()

    assigned = np.full(len(published_utc), np.datetime64("NaT"), dtype="datetime64[ns]")
    for i, (t, sess) in enumerate(zip(ts_et, sessions)):
        if pd.isna(t):
            continue
        if alignment == "market_open" and sess == "pre_market":
            pos = int(np.searchsorted(tidx_ns, cal_ns[i], side="left"))
        else:
            pos = int(np.searchsorted(tidx_ns, cal_ns[i], side="right"))
        if pos < len(tidx):
            assigned[i] = tidx[pos].to_datetime64()

    return (
        pd.Series(assigned, index=published_utc.index, name="date"),
        pd.Series(sessions, index=published_utc.index, name="market_session"),
    )


def load_news_jsonl(path: pathlib.Path, default_source: str = "unknown") -> pd.DataFrame:
    """Read a Polygon, Finnhub, or normalized JSONL news dump into a DataFrame."""
    rows = []
    with pathlib.Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            source = str(d.get("source") or default_source)
            aid = d.get("article_id", d.get("id"))
            ticker = d.get("ticker", d.get("query_ticker"))
            raw_ts = d.get("published_at", d.get("published_utc", d.get("datetime")))
            title = d.get("title", d.get("headline", "")) or ""
            summary = d.get("summary", d.get("description", "")) or ""
            url = d.get("url", d.get("article_url", "")) or ""
            rows.append({
                "source": source,
                "article_id": None if aid is None else str(aid),
                "ticker": None if ticker is None else str(ticker).strip().upper(),
                "published_raw": raw_ts,
                "title": str(title),
                "summary": str(summary),
                "url": str(url),
            })
    if not rows:
        return pd.DataFrame(
            columns=["source", "article_id", "ticker", "published_raw", "title", "summary", "url"]
        )
    return pd.DataFrame(rows)


def preprocess_news(
    raw_df: pd.DataFrame,
    trading_index: pd.DatetimeIndex,
    *,
    alignment: str = "next_trading_day",
    market_tz: str = MARKET_TZ,
    min_text_len: int = 5,
) -> tuple[pd.DataFrame, PreprocessStats]:
    """Clean, timestamp-align, and deduplicate raw news rows without lookahead.

    Returns `(clean_df, stats)` where `clean_df` has columns:
    `[source, article_id, ticker, published_utc, date, market_session, title, summary, text, canonical_url]`.
    """
    total_raw = len(raw_df)
    if total_raw == 0:
        empty = pd.DataFrame(
            columns=[
                "source", "article_id", "ticker", "published_utc", "date",
                "market_session", "title", "summary", "text", "canonical_url",
            ]
        )
        return empty, PreprocessStats(0, 0, 0, 0, 0, 0, 0)

    df = raw_df.copy()

    # 1. Missing ticker
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    valid_ticker = df["ticker"].ne("") & df["ticker"].ne("NONE") & df["ticker"].ne("NAN")
    dropped_missing_ticker = int((~valid_ticker).sum())
    df = df.loc[valid_ticker].copy()

    # 2. Timestamp parsing
    pub_col = "published_utc" if "published_utc" in df.columns else "published_raw"
    df["published_utc"] = pd.Series(
        [parse_utc_timestamp(v, s) for v, s in zip(df[pub_col], df["source"])],
        index=df.index,
        dtype="datetime64[ns, UTC]",
    )
    valid_ts = df["published_utc"].notna()
    dropped_invalid_ts = int((~valid_ts).sum())
    df = df.loc[valid_ts].copy()

    # 3. Clean text & drop empty / boilerplate snippets
    df["text"] = [clean_text(t, s) for t, s in zip(df["title"], df["summary"])]
    valid_text = df["text"].str.len() >= min_text_len
    dropped_empty_text = int((~valid_text).sum())
    df = df.loc[valid_text].copy()

    if df.empty:
        return df.reindex(columns=[
            "source", "article_id", "ticker", "published_utc", "date",
            "market_session", "title", "summary", "text", "canonical_url",
        ]), PreprocessStats(
            total_raw, dropped_invalid_ts, dropped_missing_ticker,
            dropped_empty_text, 0, 0, 0,
        )

    # 4. Market-hours & trading-calendar alignment
    assigned, sessions = align_to_trading_day(
        df["published_utc"], trading_index, alignment=alignment, market_tz=market_tz
    )
    df["date"] = assigned
    df["market_session"] = sessions
    in_range = df["date"].notna()
    dropped_out_of_range = int((~in_range).sum())
    df = df.loc[in_range].copy()

    # 5. Deterministic multi-level deduplication (keep earliest publication)
    before_dedup = len(df)
    df = df.sort_values(["published_utc", "source", "article_id"], kind="mergesort")
    df["canonical_url"] = [canonicalize_url(u) for u in df["url"]]
    df["_title_norm"] = [normalize_title(t) for t in df["title"]]

    # Level 1: exact (source, article_id, ticker)
    has_id = df["article_id"].notna() & df["article_id"].astype(str).ne("")
    if has_id.any():
        dup_id = has_id & df.duplicated(subset=["source", "article_id", "ticker"], keep="first")
        df = df.loc[~dup_id]

    # Level 2: canonical URL per ticker (when URL is present)
    has_url = df["canonical_url"].ne("")
    if has_url.any():
        dup_url = has_url & df.duplicated(subset=["ticker", "canonical_url"], keep="first")
        df = df.loc[~dup_url]

    # Level 3: cross-provider syndicated headline on the same (ticker, date)
    has_title = df["_title_norm"].ne("")
    if has_title.any():
        dup_title = has_title & df.duplicated(subset=["ticker", "date", "_title_norm"], keep="first")
        df = df.loc[~dup_title]

    dropped_duplicates = before_dedup - len(df)
    out_cols = [
        "source", "article_id", "ticker", "published_utc", "date",
        "market_session", "title", "summary", "text", "canonical_url",
    ]
    df = df[out_cols].reset_index(drop=True)
    stats = PreprocessStats(
        total_raw=total_raw,
        dropped_invalid_ts=dropped_invalid_ts,
        dropped_missing_ticker=dropped_missing_ticker,
        dropped_empty_text=dropped_empty_text,
        dropped_out_of_range=dropped_out_of_range,
        dropped_duplicates=dropped_duplicates,
        kept=len(df),
    )
    return df, stats
