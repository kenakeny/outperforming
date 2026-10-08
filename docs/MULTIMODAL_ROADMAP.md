# Multimodal Research Roadmap

This document outlines the next research phase for **Overperforming**: extending the strictly price-and-volume ETF ranking pipeline with timestamp-aligned financial news (FinBERT sentiment) and reinforcement-learning portfolio allocation (FinRL).

Every addition follows the same rules as the core pipeline: define the question before writing code, enforce zero lookahead in tests, compare against simple baselines, and keep negative results visible.

---

## 1. Research objectives and hypotheses

### Hypothesis A — News sentiment adds orthogonal signal for 5-day peer-relative ranking
- **Question:** Does FinBERT sentiment aggregated per `(date, ticker)` improve held-out 5-day peer-relative classification (ROC-AUC and top-decile spread) over the 44-feature price/volume baseline?
- **Why it might work:** Price indicators capture realized order flow; news headlines capture narrative shifts, fund flow commentary, and macro/sector catalysts that may lead peer-relative dispersion over a 5-day horizon.
- **Why it might fail (stated limits):**
  - Free-tier news APIs (Polygon, Finnhub) have thin coverage outside high-AUM ETFs (SPY, QQQ, sector leaders), creating a sparse feature matrix where >70% of `(date, ticker)` cells may have zero articles.
  - Syndicated wire headlines repeat across providers and across multiple tagged tickers, inflating apparent article counts if not deduplicated.
  - Pre-trained `ProsusAI/finbert` is tuned on single-stock corporate news, not ETF macro/sector commentary.
- **Success bar:** Walk-forward ROC-AUC or top-vs-bottom tercile spread improves across multiple test folds relative to the 44-feature XGBoost/CatBoost baseline *without* degrading non-overlapping 5-day evaluation.

### Hypothesis B — RL portfolio allocation (FinRL) vs. heuristic signal weighting
- **Question:** Given the same OHLCV panel, engineered indicators, and outperformance probabilities, does a FinRL agent (PPO / A2C) improve risk-adjusted net return (Sharpe, max drawdown, turnover) over a deterministic equal-weight and top-K signal-weighted baseline?
- **Why it might fail (stated limits):**
  - Daily RL agents often over-trade when transaction costs are understated or when action spaces span hundreds of tickers.
  - Single-seed RL runs have high variance; any comparison requires multiple seeds and explicit transaction-cost accounting.
- **Success bar:** Out-of-sample net Sharpe and drawdown beat both equal-weight and periodic top-K signal-weighted benchmarks across the same purged chronological split.

---

## 2. Implementation phases

| Phase | Scope | Key invariant / verification |
| --- | --- | --- |
| **1. Provider abstraction** | Decouple `etl.py` extraction from hardcoded `yfinance` calls via `providers/market.py` | Existing `market_data.parquet` schema and `etl.py` stages remain backward-compatible |
| **2. Historical news ingestion** | Modular `PolygonNewsProvider` and `FinnhubNewsProvider` with rate limiting, pagination/windowing, and resumable JSONL output | Unit tests with mocked HTTP responses; CLI scripts preserve existing flags |
| **3. Timestamp-aware preprocessing** | Convert UTC/Unix timestamps to `America/New_York`, align to US market hours, drop out-of-range records, and deduplicate across providers | Truncation no-lookahead tests; weekend/holiday/DST edge cases covered |
| **4. FinBERT sentiment pipeline** | Cached `ProsusAI/finbert` scoring, 1d/5d/20d trailing rollups, cross-sectional sentiment rank, optional `etl.py` stage gated by `config.yaml` | Default `sentiment.enabled: false` leaves `dataset_v3.parquet` unchanged |
| **5. FinRL allocation bridge** | Convert ETF panel + signals + optional sentiment to FinRL `StockTradingEnv` format, with purged split and deterministic baselines | Verified state dimensions, zero NaNs, and baseline comparison metrics |

---

## 3. Leakage and evaluation guardrails

1. **Market-hours alignment:** News published on calendar day `t` is assigned to the *next* trading day strictly after `t` by default (`alignment: next_trading_day`). Pre-market same-day assignment (`market_open`) is opt-in and must be audited separately.
2. **No silent clipping:** Articles published after the last trading date in the price panel are dropped rather than clipped onto the final trading day.
3. **Purged chronological splits:** All sentiment ablations and FinRL training/evaluation splits enforce at least a `labels.horizon` (5-trading-day) embargo between training and evaluation windows.
4. **Baselines first:** Every multimodal experiment reports alongside the price-only model and simple equal-weight / persistence baselines.
