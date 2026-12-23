# Overperforming

[![CI/CD](https://github.com/kenakeny/outperforming/actions/workflows/ci.yml/badge.svg)](https://github.com/kenakeny/outperforming/actions/workflows/ci.yml)

Most retail finance ML projects try to predict tomorrow's closing price and quietly leak future data while doing it. **Overperforming** asks a narrower, more honest question: *which ETFs are likely to beat their own category peers over the next five trading days?*

Instead of guessing market direction, it ranks every fund against its peers on each date (`outperform`, `neutral`, or `underperform`) — then backs that up with a staged ETL pipeline, purged walk-forward validation, four model families, a FastAPI backend, and a React screener. No price targets, no guaranteed alpha, and no silent fallback values when features are missing.

## What's inside

- **Staged ETF pipeline** — ingestion, cleaning, technical & support/resistance features, optional news sentiment, peer-relative labels, and dataset assembly.
- **Four model families** — Logistic Regression (the sanity check), XGBoost, CatBoost, and an LSTM.
- **Paranoid leakage checks** — purged walk-forward splits, explicit label-window overlap assertions, point-in-time feature truncation tests, and shuffled-label / planted-leak tests.
- **FastAPI + React screener** — browse ranked US signals, filter by category/facets, inspect ticker history, or upload your own OHLCV CSV to score on the fly.
- **Saudi transfer-learning view** — realized walk-forward history on Saudi ETFs (explicitly tagged as historical backtest data, not live signals).

## Architecture

```text
Yahoo Finance + fund metadata
            |
            v
   staged ETL pipeline  --->  feature panel + peer-relative labels
            |                              |
            v                              v
     walk-forward training  ----------> trained model artifacts
                                             |
                                             v
                                      FastAPI service
                                             |
                                             v
                                      React screener
```

Every serving path goes through `inference.py`. It reads the exact feature list from each saved model artifact and fails loudly on schema mismatches instead of silently imputing zeros.

## Quick start

### Prerequisites

- Python 3.10+
- Node.js 18+

Set up the Python environment:

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Build the frontend:

```bash
npm --prefix web install
npm --prefix web run build
```

Raw market data is kept out of Git, so build the local dataset first if you want the live US screener (the CSV upload endpoint works out of the box):

```bash
python etl.py --status
python etl.py --stages all
```

Start the app:

```bash
uvicorn serve.api:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) for the UI or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the Swagger docs.

### Frontend dev mode

Run FastAPI on port 8000, then start Vite in a second terminal (proxies API calls automatically):

```bash
npm --prefix web run dev
```

## Data, training & tests

Everything in the core pipeline is driven by `config.yaml`:

```bash
python etl.py --status       # check which stages are stale
python etl.py --stages all   # rebuild the full dataset
python train_models.py       # train the 5-day model family
pytest                       # fast test suite
pytest -m slow               # includes full-panel parity checks
```

Optional news ingestion supports Polygon and Finnhub. Copy `.env.example` to `.env` and add whichever key you use:

```bash
cp .env.example .env
python -m scripts.data.fetch_etf_news --dry-run
python -m scripts.data.fetch_etf_news_finnhub --dry-run
```

`.env` is gitignored. See [docs/MULTIMODAL_ROADMAP.md](docs/MULTIMODAL_ROADMAP.md) for the FinBERT sentiment and FinRL allocation tracks.

## How it's evaluated

Five-day forward returns overlap across adjacent trading days, so random splits flatter every model. To keep the numbers honest, the evaluation harness enforces:

- expanding-window, strictly chronological folds;
- a trading-day purge gap between train and test windows;
- runtime assertions that no training label reaches into the test period;
- feature truncation tests recomputing features strictly from data available at `t`;
- shuffled-label and planted-leak sanity checks;
- a non-overlapping check sampled every 5th trading day.

### Held-out results

Purged walk-forward results on the **5-day peer-relative tercile** task (5-trading-day purge, 2.66M test rows; full table in [models/results.md](models/results.md)):

| Model | macro-F1 | Accuracy |
| --- | ---: | ---: |
| LSTM +sr+news | 0.4168 | 41.87% |
| XGBoost +sr | 0.4162 | 42.34% |
| XGBoost +sr+news | 0.4161 | 42.35% |
| CatBoost +sr+news | 0.4123 | 42.22% |
| LogReg +sr+news | 0.3636 | 37.20% |

Uniform random baseline: **0.3335 macro-F1** (33.3% accuracy). Logistic regression barely clears random; the tree models and LSTM sit ~8 points above it.

On the separate **20-day** walk-forward US evaluation (20-day purge, 1,870 daily cross-sections), the XGBoost signal reaches a mean daily rank IC of **+0.066** at ADV >= $200M (Newey-West `t = 2.66`, `p = 0.008`; **+0.078**, `p = 0.004` at ADV >= $50M).

All numbers above are historical research results, not expected live returns.

## API overview

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service, model, and data readiness |
| `GET` | `/models`, `/metrics` | Model registry and stored evaluation metrics |
| `GET` | `/dates` | Available scoring dates |
| `GET` | `/search`, `/facets` | Fund lookup and filter vocabulary |
| `GET` | `/signals`, `/categories`, `/picks` | Ranked and aggregated US signals |
| `GET` | `/tickers/{ticker}` | Fund metadata, scores, and available price history |
| `POST` | `/predict/csv` | Score uploaded OHLCV data |
| `GET` | `/saudi/*` | Historical Saudi evaluation records and benchmarks |

Saudi endpoints return `is_realized_history: true` so nothing can accidentally mistake historical backtests for live signals.

## Repository layout

```text
config.yaml             pipeline, label, split, and path configuration
etl.py                  staged data pipeline
core.py                 shared feature and label implementation
inference.py            single model-loading and scoring path
train_models.py         primary model training and walk-forward evaluation
saudi.py                Saudi transfer-learning experiment
scripts/
  data/                  dataset builders and optional news ingestion
  training/              alternate models, tuning, and ablations
  evaluation/            backtests, plots, and overfit audits
  automation/            notebook and experiment runners
serve/
  api.py                FastAPI application
  universe.py           search, facets, and filters
  csv_input.py          uploaded OHLCV validation and feature construction
  saudi.py              historical Saudi results adapter
web/
  src/                  React application and components
tests/                  pipeline, leakage, API, and UI-contract tests
notebooks/              ingestion, EDA, features, and model research
experiments/            reproducible experimental scripts; outputs are ignored
models/                 compact served model artifacts and evaluation metadata
reports/                methodology notes and lightweight report inputs
archive/scripts/         retained legacy scripts for historical reference
share/                   self-contained dataset-building handoff
```

## Trade-offs & limits

- Fund universe filters look across each fund's available history, which introduces mild survivorship/selection lookahead.
- Category classifications are current metadata applied historically (free point-in-time ETF taxonomies don't really exist).
- Uncategorized funds don't get a peer-relative label.
- The Saudi tab is a saved walk-forward record, not a live feed.

## License

[MITNC-1.0](LICENSE). Research and educational use only — not investment advice.
