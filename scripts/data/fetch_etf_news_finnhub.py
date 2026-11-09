"""
Pull Finnhub news for every ETF in the price panel.

Finnhub counterpart to fetch_etf_news.py (Polygon). Delegates pagination,
365-day window chunking, rate limiting, and normalization to
`providers.news.FinnhubNewsProvider`.

Outputs (kept separate from the Polygon run):
  data/raw/etf_news_finnhub.jsonl         one article/line, tagged query_ticker
  data/raw/etf_news_finnhub_status.csv    per-ticker log (resume source)

Usage:
    python -m scripts.data.fetch_etf_news_finnhub
    python -m scripts.data.fetch_etf_news_finnhub --limit 10
    python -m scripts.data.fetch_etf_news_finnhub --tickers SPY,QQQ,IWM
    python -m scripts.data.fetch_etf_news_finnhub --rpm 30
    python -m scripts.data.fetch_etf_news_finnhub --dry-run
"""
import argparse
import json
import sys

from providers.news import (
    FinnhubNewsProvider,
    date_windows,
    load_done_tickers as load_done,
    load_env_key,
)
from scripts.data.fetch_etf_news import etf_date_ranges, resolve_root


def load_api_key(root):
    try:
        return load_env_key("FINNHUB_API_KEY", root)
    except RuntimeError as exc:
        sys.exit(str(exc))


def main():
    ap = argparse.ArgumentParser(description="Fetch Finnhub news for all ETFs.")
    ap.add_argument("--limit", type=int, default=None, help="only the first N tickers")
    ap.add_argument("--tickers", type=str, default=None, help="comma-separated subset")
    ap.add_argument("--rpm", type=int, default=60, help="requests per minute (free tier = 60)")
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

    news_path = root / "data" / "raw" / "etf_news_finnhub.jsonl"
    status_path = root / "data" / "raw" / "etf_news_finnhub_status.csv"

    done = load_done(status_path)
    todo = [t for t in tickers if t not in done]
    print(f"{len(tickers)} tickers selected | {len(done)} already done | {len(todo)} to fetch")

    if args.dry_run:
        for t in todo[:20]:
            wins = date_windows(*ranges[t])
            print(f"  {t}: {ranges[t][0]} -> {ranges[t][1]}  ({len(wins)} window(s))")
        if len(todo) > 20:
            print(f"  ... (+{len(todo) - 20} more)")
        total_reqs = sum(len(date_windows(*ranges[t])) for t in todo)
        eta_min = total_reqs * (60 / args.rpm) / 60
        print(f"dry-run only. ~{total_reqs} requests, ETA at {args.rpm} rpm: ~{eta_min:.1f} min")
        return

    api_key = load_api_key(root)
    provider = FinnhubNewsProvider(api_key=api_key, rpm=args.rpm)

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
