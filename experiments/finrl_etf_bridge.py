"""FinRL portfolio-allocation bridge and deterministic baseline benchmarks.

Converts Overperforming's wide OHLCV panel, engineered features, model
outperformance probabilities, and optional FinBERT sentiment into the exact
long-format DataFrame and kwargs expected by FinRL's `StockTradingEnv` and
`DRLAgent` (see `../Fin/FinRL/examples/FinRL_StockTrading_2026_2_train.py`).

Design rules:
  1. Chronological train/trade splits enforce an explicit trading-day embargo
     (default 5 days = label horizon) so RL training cannot peek across the
     boundary.
  2. Deterministic baselines (`equal_weight` and periodic `signal_top_k` with
     transaction costs) run on the exact same `trade_df` so any PPO/A2C agent
     is always compared against simple, auditable benchmarks.
  3. `finrl` and `stable-baselines3` are optional dependencies: data prep,
     env-spec construction, and baseline evaluation run without them.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

DEFAULT_FINRL_INDICATORS = (
    "ret_5d",
    "ret_20d",
    "rsi_14",
    "macd_hist",
    "vol_20d",
    "peer_rank_20d",
)


def build_finrl_frame(
    market_data: pd.DataFrame,
    *,
    features: pd.DataFrame | None = None,
    signals: pd.DataFrame | None = None,
    sentiment: pd.DataFrame | None = None,
    tickers: Sequence[str] | None = None,
    indicator_cols: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build a dense rectangular FinRL `(date, tic, open, high, low, close, volume, ...)` frame.

    Parameters
    ----------
    market_data : wide DataFrame with MultiIndex columns `(field, ticker)`.
        Requires `High`, `Low`, `Close`, `Volume`; if `Open` is absent, falls
        back to `Close` (documented limitation for panels without open prices).
    features, signals, sentiment : optional DataFrames indexed by `(date, ticker)`.
    tickers : optional subset of tickers to keep (recommended <= 30 for FinRL).
    indicator_cols : explicit list of state-space indicator columns to include.
    """
    close = market_data["Close"].copy()
    all_tickers = sorted(close.columns.astype(str))
    keep = sorted(set(tickers) & set(all_tickers)) if tickers is not None else all_tickers
    if not keep:
        raise ValueError("No overlapping tickers found in market_data")

    fields = {
        "close": market_data["Close"][keep],
        "high": market_data["High"][keep],
        "low": market_data["Low"][keep],
        "volume": market_data["Volume"][keep],
        "open": (
            market_data["Open"][keep]
            if "Open" in market_data.columns.get_level_values(0)
            else market_data["Close"][keep]
        ),
    }

    # Drop dates where any selected ticker is missing a valid positive close
    valid_dates = fields["close"].notna().all(axis=1) & (fields["close"] > 0).all(axis=1)
    if not valid_dates.any():
        raise ValueError("No dates have complete positive close prices across all selected tickers")

    long_parts = {}
    for name, frame in fields.items():
        s = frame.loc[valid_dates].stack(future_stack=True)
        s.index.names = ["date", "ticker"]
        long_parts[name] = s.astype(np.float64)

    df = pd.DataFrame(long_parts)

    extra_cols: list[str] = []
    for extra in (features, signals, sentiment):
        if extra is None or extra.empty:
            continue
        cols_to_join = [c for c in extra.columns if c not in df.columns]
        if indicator_cols is not None:
            cols_to_join = [c for c in cols_to_join if c in indicator_cols]
        if not cols_to_join:
            continue
        df = df.join(extra[cols_to_join], how="left")
        extra_cols.extend(cols_to_join)

    if indicator_cols is not None:
        missing = [c for c in indicator_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Requested indicator_cols not found in joined panels: {missing}")
        resolved_indicators = list(indicator_cols)
    else:
        resolved_indicators = extra_cols

    for col in resolved_indicators:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)

    df = df.reset_index().rename(columns={"ticker": "tic"})
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["date", "tic"]).reset_index(drop=True)
    # FinRL StockTradingEnv indexes rows by integer day number (0..n_days-1)
    df.index = df["date"].factorize()[0]
    df.index.name = ""

    ordered = ["date", "tic", "open", "high", "low", "close", "volume"] + resolved_indicators
    return df[ordered], resolved_indicators


def purged_chronological_split(
    finrl_df: pd.DataFrame,
    split_date: str,
    embargo_days: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a FinRL frame into `(train_df, trade_df)` with a trading-day embargo.

    Drops the last `embargo_days` unique trading dates before `split_date` from
    `train_df` so overlapping forward-return windows cannot leak into `trade_df`.
    Both returned frames have FinRL's required 0-based integer day index.
    """
    if embargo_days < 0:
        raise ValueError("embargo_days must be >= 0")

    dates = sorted(finrl_df["date"].unique())
    train_dates = [d for d in dates if d < split_date]
    trade_dates = [d for d in dates if d >= split_date]

    if embargo_days > 0:
        train_dates = train_dates[:-embargo_days] if len(train_dates) > embargo_days else []

    if not train_dates:
        raise ValueError(f"No training dates remain before {split_date} after {embargo_days}d embargo")
    if not trade_dates:
        raise ValueError(f"No trading dates remain on/after {split_date}")

    def _reindex_days(sub: pd.DataFrame) -> pd.DataFrame:
        out = sub.sort_values(["date", "tic"]).copy()
        out.index = out["date"].factorize()[0]
        out.index.name = ""
        return out

    train_df = _reindex_days(finrl_df[finrl_df["date"].isin(train_dates)])
    trade_df = _reindex_days(finrl_df[finrl_df["date"].isin(trade_dates)])
    return train_df, trade_df


def build_finrl_env_kwargs(
    df: pd.DataFrame,
    indicator_cols: Sequence[str],
    *,
    initial_amount: float = 1_000_000.0,
    hmax: int = 100,
    buy_cost_pct: float = 0.001,
    sell_cost_pct: float = 0.001,
    reward_scaling: float = 1e-4,
) -> dict:
    """Compute exact `StockTradingEnv` kwargs for a FinRL-formatted DataFrame."""
    stock_dim = int(df["tic"].nunique())
    if stock_dim == 0:
        raise ValueError("df contains no tickers")
    state_space = 1 + 2 * stock_dim + len(indicator_cols) * stock_dim
    return {
        "hmax": hmax,
        "initial_amount": initial_amount,
        "num_stock_shares": [0] * stock_dim,
        "buy_cost_pct": [buy_cost_pct] * stock_dim,
        "sell_cost_pct": [sell_cost_pct] * stock_dim,
        "state_space": state_space,
        "stock_dim": stock_dim,
        "tech_indicator_list": list(indicator_cols),
        "action_space": stock_dim,
        "reward_scaling": reward_scaling,
    }


def _portfolio_stats(daily_net_ret: pd.Series, turnovers: pd.Series) -> dict:
    equity = (1.0 + daily_net_ret).cumprod()
    n_days = len(daily_net_ret)
    total_ret = float(equity.iloc[-1] - 1.0) if n_days > 0 else 0.0
    ann_ret = float((1.0 + total_ret) ** (252.0 / max(n_days, 1)) - 1.0) if total_ret > -1.0 else -1.0
    ann_vol = float(daily_net_ret.std(ddof=0) * np.sqrt(252.0)) if n_days > 1 else 0.0
    sharpe = float(ann_ret / ann_vol) if ann_vol > 1e-12 else 0.0
    peak = equity.cummax()
    max_dd = float((equity / peak - 1.0).min()) if n_days > 0 else 0.0
    return {
        "total_return": round(total_ret, 6),
        "annualized_return": round(ann_ret, 6),
        "annualized_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 6),
        "avg_turnover": round(float(turnovers.mean()) if len(turnovers) else 0.0, 6),
        "n_days": int(n_days),
    }


def evaluate_allocation_baselines(
    trade_df: pd.DataFrame,
    *,
    signal_col: str | None = None,
    top_k: int = 5,
    rebalance_every: int = 5,
    cost_bps: float = 10.0,
) -> dict[str, dict]:
    """Run deterministic equal-weight and signal top-K baselines on `trade_df`.

    Weights chosen at close of day `t` earn the return from `t` to `t+1`
    (strictly no lookahead), with linear transaction costs charged on turnover.
    """
    close = trade_df.pivot(index="date", columns="tic", values="close").sort_index()
    rets = close.pct_change().dropna(how="all")
    n_assets = close.shape[1]
    cost_rate = cost_bps / 10_000.0

    def _run_weights(target_fn) -> dict:
        prev_w = np.zeros(n_assets, dtype=np.float64)
        net_rets = []
        turnovers = []
        for idx, dt_str in enumerate(rets.index):
            # Signal observed on the prior date determines weights held into dt_str
            prev_date = close.index[close.index.get_loc(dt_str) - 1]
            if idx % rebalance_every == 0:
                w = target_fn(prev_date)
                turnover = float(np.abs(w - prev_w).sum())
            else:
                w = prev_w
                turnover = 0.0
            day_r = float(np.dot(w, rets.loc[dt_str].to_numpy(dtype=np.float64)))
            net_rets.append(day_r - turnover * cost_rate)
            turnovers.append(turnover)
            prev_w = w
        return _portfolio_stats(
            pd.Series(net_rets, index=rets.index),
            pd.Series(turnovers, index=rets.index),
        )

    eq_w = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    results = {"equal_weight": _run_weights(lambda _d: eq_w)}

    if signal_col is not None:
        if signal_col not in trade_df.columns:
            raise ValueError(f"signal_col '{signal_col}' not found in trade_df")
        sig = trade_df.pivot(index="date", columns="tic", values=signal_col).sort_index()
        k = min(top_k, n_assets)

        def _topk_weights(prev_date: str) -> np.ndarray:
            row = sig.loc[prev_date].to_numpy(dtype=np.float64)
            order = np.argsort(-row, kind="mergesort")[:k]
            w = np.zeros(n_assets, dtype=np.float64)
            w[order] = 1.0 / k
            return w

        results[f"signal_top_{k}"] = _run_weights(_topk_weights)

    return results


def train_finrl_agent(
    train_df: pd.DataFrame,
    indicator_cols: Sequence[str],
    *,
    algo: str = "ppo",
    total_timesteps: int = 20_000,
    env_overrides: dict | None = None,
    model_kwargs: dict | None = None,
):
    """Train a FinRL DRLAgent (ppo/a2c/sac/td3/ddpg) on `train_df`.

    Requires optional packages `finrl` and `stable-baselines3`.
    """
    try:
        from finrl.agents.stablebaselines3.models import DRLAgent
        from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
    except ImportError as exc:
        raise ImportError(
            "FinRL agent training requires `finrl` and `stable-baselines3`. "
            "Install them in your research environment before calling train_finrl_agent()."
        ) from exc

    env_kwargs = build_finrl_env_kwargs(train_df, indicator_cols, **(env_overrides or {}))
    env_gym = StockTradingEnv(df=train_df, **env_kwargs)
    env_train, _ = env_gym.get_sb_env()
    agent = DRLAgent(env=env_train)
    model = agent.get_model(algo.lower(), model_kwargs=model_kwargs)
    return agent.train_model(
        model=model, tb_log_name=algo.lower(), total_timesteps=total_timesteps
    )
