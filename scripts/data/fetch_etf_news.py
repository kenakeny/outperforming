"""
Pull Polygon.io news for every ETF in the price panel.

For each ticker in data/raw/prices.parquet we request Polygon's
/v2/reference/news over that ETF's own history: [first_valid_price_date,
last_valid_price_date], with the end capped at MAX_END_DATE. Results are
written one-article-per-line to data/raw/etf_news.jsonl (tagged with the
query ticker), and a per-ticker log to data/raw/etf_news_status.csv.

The job is resumable: tickers already recorded in the status file are skipped
on restart, and a ticker's articles are only committed to the jsonl once it
has been fully paginated -- so a crash mid-ticker never leaves half-written
duplicates.

Auth: set POLYGON_API_KEY in the environment or a .env file in the repo root.

Usage:
    python -m scripts.data.fetch_etf_news                 # all tickers
    python -m scripts.data.fetch_etf_news --limit 10      # smoke test
    python -m scripts.data.fetch_etf_news --tickers SPY,QQQ,IWM
    python -m scripts.data.fetch_etf_news --rpm 100
    python -m scripts.data.fetch_etf_news --dry-run
"""
import argparse
import json
import pathlib
import sys

import pandas as pd

from providers.news import (
    PolygonNewsProvider,
    RateLimiter,
    load_done_tickers as load_done,
    load_env_key,
)

MAX_END_DATE = "2026-07-01"          # hard cap on the query end date


def resolve_root():
    return pathlib.Path(__file__).resolve().parents[2]


def load_api_key(root):
    try:
        return load_env_key("POLYGON_API_KEY", root)
    except RuntimeError as exc:
        sys.exit(str(exc))


def etf_date_ranges(root):
    """first/last valid price date per ticker, end capped at MAX_END_DATE."""
    prices = pd.read_parquet(root / "data" / "raw" / "prices.parquet").sort_index()
    cap = pd.Timestamp(MAX_END_DATE)
    rows = {}
    for t in prices.columns:
        s = prices[t]
        start, end = s.first_valid_index(), s.last_valid_index()
        if start is None or end is None:
            continue
        end = min(end, cap)
        if end < start:
            continue
        rows[t] = (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    return rows


def main():
    ap = argparse.ArgumentParser(description="Fetch Polygon news for all ETFs.")
    ap.add_argument("--limit", type=int, default=None, help="only the first N tickers")
    ap.add_argument("--tickers", type=str, default=None, help="comma-separated subset")
    ap.add_argument("--rpm", type=int, default=5, help="requests per minute (free tier = 5)")
    ap.add_argument("--dry-run", action="store_true", help="print plan, no API calls")
    args = ap.parse_args()

    root = resolve_root()
    ranges = etf_date_ranges(root)

    if args.tickers:
        want = [t.strip().upper() for t in args.tickers.split(",")]
        ranges = {t: ranges[t] for t in want if t in ranges}
    tickers = sorted(ranges)
    if args.limit:
        tickers = tickers[: args.limit]

    news_path = root / "data" / "raw" / "etf_news.jsonl"
    status_path = root / "data" / "raw" / "etf_news_status.csv"

    done = load_done(status_path)
    todo = [t for t in tickers if t not in done]
    print(f"{len(tickers)} tickers selected | {len(done)} already done | {len(todo)} to fetch")

    if args.dry_run:
        for t in todo[:20]:
            print(f"  {t}: {ranges[t][0]} -> {ranges[t][1]}")
        if len(todo) > 20:
            print(f"  ... (+{len(todo) - 20} more)")
        eta_min = len(todo) * (60 / args.rpm) / 60
        print(f"dry-run only. rough ETA at {args.rpm} rpm: ~{eta_min:.1f} min (>= 1 request/ticker)")
        return

    api_key = load_api_key(root)
    provider = PolygonNewsProvider(api_key=api_key, rpm=args.rpm)

    news_path.parent.mkdir(parents=True, exist_ok=True)
    news_f = news_path.open("a", encoding="utf-8")
    new_status = not status_path.exists()
    status_f = status_path.open("a", encoding="utf-8")
    if new_status:
        status_f.write("ticker,start,end,n_articles,status\n")

    try:
        for i, t in enumerate(todo, 1):
            start, end = ranges[t]
            try:
                articles = provider.fetch_ticker(t, start, end)
            except Exception as e:
                print(f"[{i}/{len(todo)}] {t}: ERROR {e}", flush=True)
                status_f.write(f"{t},{start},{end},0,error\n")
                status_f.flush()
                continue

            for art in articles:
                news_f.write(json.dumps(art.to_record(), ensure_ascii=False) + "\n")
            news_f.flush()
            status_f.write(f"{t},{start},{end},{len(articles)},ok\n")
            status_f.flush()
            print(f"[{i}/{len(todo)}] {t}: {len(articles)} articles", flush=True)
    finally:
        news_f.close()
        status_f.close()

    print(f"\ndone. articles -> {news_path}")
    print(f"      status   -> {status_path}")


if __name__ == "__main__":
    main()
