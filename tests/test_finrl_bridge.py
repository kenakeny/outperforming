"""Unit tests for the FinRL portfolio-allocation bridge and baseline benchmarks."""
import numpy as np
import pandas as pd
import pytest

from experiments.finrl_etf_bridge import (
    build_finrl_env_kwargs,
    build_finrl_frame,
    evaluate_allocation_baselines,
    purged_chronological_split,
)


def test_build_finrl_frame_shape_and_day_index(synthetic_market_data):
    tickers = sorted(synthetic_market_data["Close"].columns)[:4]
    idx = pd.MultiIndex.from_product(
        [synthetic_market_data.index, tickers], names=["date", "ticker"]
    )
    rng = np.random.default_rng(7)
    signals = pd.DataFrame(
        {"p_outperform": rng.uniform(0, 1, size=len(idx))},
        index=idx,
    )

    finrl_df, ind_cols = build_finrl_frame(
        synthetic_market_data,
        signals=signals,
        tickers=tickers,
        indicator_cols=["p_outperform"],
    )
    assert ind_cols == ["p_outperform"]
    assert list(finrl_df.columns) == [
        "date", "tic", "open", "high", "low", "close", "volume", "p_outperform"
    ]
    assert len(finrl_df) == len(synthetic_market_data) * len(tickers)
    assert finrl_df.index.min() == 0
    assert finrl_df.index.max() == len(synthetic_market_data) - 1
    assert not finrl_df.isna().any().any()


def test_purged_chronological_split_enforces_embargo(synthetic_market_data):
    tickers = sorted(synthetic_market_data["Close"].columns)[:3]
    finrl_df, _ = build_finrl_frame(synthetic_market_data, tickers=tickers)

    all_dates = sorted(finrl_df["date"].unique())
    split_date = all_dates[250]
    train_df, trade_df = purged_chronological_split(finrl_df, split_date, embargo_days=5)

    train_dates = sorted(train_df["date"].unique())
    trade_dates = sorted(trade_df["date"].unique())
    assert train_dates[-1] == all_dates[244]
    assert trade_dates[0] == all_dates[250]
    # Both splits restart FinRL's 0-based day index
    assert train_df.index.min() == 0
    assert trade_df.index.min() == 0


def test_env_kwargs_and_deterministic_baselines(synthetic_market_data):
    tickers = sorted(synthetic_market_data["Close"].columns)[:6]
    idx = pd.MultiIndex.from_product(
        [synthetic_market_data.index, tickers], names=["date", "ticker"]
    )
    rng = np.random.default_rng(11)
    signals = pd.DataFrame(
        {"p_outperform": rng.uniform(0, 1, size=len(idx))},
        index=idx,
    )
    finrl_df, ind_cols = build_finrl_frame(
        synthetic_market_data,
        signals=signals,
        tickers=tickers,
        indicator_cols=["p_outperform"],
    )
    kwargs = build_finrl_env_kwargs(finrl_df, ind_cols)
    assert kwargs["stock_dim"] == 6
    assert kwargs["action_space"] == 6
    assert kwargs["state_space"] == 1 + 2 * 6 + 1 * 6

    all_dates = sorted(finrl_df["date"].unique())
    _, trade_df = purged_chronological_split(finrl_df, all_dates[250], embargo_days=5)
    metrics = evaluate_allocation_baselines(
        trade_df, signal_col="p_outperform", top_k=3, rebalance_every=5, cost_bps=10.0
    )
    assert set(metrics) == {"equal_weight", "signal_top_3"}
    for name, stats in metrics.items():
        assert stats["n_days"] > 100
        assert stats["max_drawdown"] <= 0.0
        assert np.isfinite(stats["sharpe"]), f"non-finite sharpe for {name}"
