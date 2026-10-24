"""Modular market data provider interface and concrete implementations.

Decouples the staged ETL pipeline (`etl.py`) from any single market-data vendor
so additional OHLCV/metadata sources (or local parquet fixtures) can be plugged
in without modifying downstream feature or label stages.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import pathlib
from typing import Iterable, Sequence

import pandas as pd

DEFAULT_EXCHANGES = ("PCX", "NMS", "NGM", "NYQ", "ASE")
REQUIRED_OHLCV_FIELDS = ("High", "Low", "Close", "Volume")


def validate_market_panel(md: pd.DataFrame, meta: pd.DataFrame) -> None:
    """Fail loudly if a provider returns an unexpected OHLCV/metadata shape."""
    if not isinstance(md.columns, pd.MultiIndex) or md.columns.nlevels != 2:
        raise ValueError(
            "market_data must have a 2-level MultiIndex of (field, ticker); "
            f"got {type(md.columns).__name__} with nlevels={getattr(md.columns, 'nlevels', 1)}"
        )
    fields = set(md.columns.get_level_values(0))
    missing = set(REQUIRED_OHLCV_FIELDS) - fields
    if missing:
        raise ValueError(f"market_data is missing required OHLCV fields: {sorted(missing)}")
    if "category" not in meta.columns:
        raise ValueError("metadata must include a 'category' column")


class MarketDataProvider(ABC):
    """Abstract interface for fetching ETF universe metadata and daily OHLCV."""

    name: str = "base"

    @abstractmethod
    def fetch_universe(self, exchanges: Sequence[str] = DEFAULT_EXCHANGES) -> pd.DataFrame:
        """Return ETF metadata indexed by ticker symbol."""

    @abstractmethod
    def fetch_ohlcv(
        self,
        tickers: Sequence[str],
        period: str = "10y",
        interval: str = "1d",
        auto_adjust: bool = True,
    ) -> pd.DataFrame:
        """Return wide OHLCV DataFrame with MultiIndex columns (field, ticker)."""

    def fetch_panel(
        self,
        exchanges: Sequence[str] = DEFAULT_EXCHANGES,
        period: str = "10y",
        interval: str = "1d",
        auto_adjust: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch aligned (market_data, metadata) pair and validate its contract."""
        uni = self.fetch_universe(exchanges=exchanges)
        tickers = sorted(uni.index.astype(str).unique())
        if not tickers:
            raise ValueError(f"Provider '{self.name}' returned an empty ticker universe")
        md = self.fetch_ohlcv(
            tickers=tickers,
            period=period,
            interval=interval,
            auto_adjust=auto_adjust,
        )
        validate_market_panel(md, uni)
        return md, uni


class YFinanceMarketProvider(MarketDataProvider):
    """Yahoo Finance OHLCV + FinanceDatabase ETF metadata provider."""

    name = "yfinance"

    def __init__(self, batch_size: int = 300, threads: bool = True):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.batch_size = batch_size
        self.threads = threads

    def fetch_universe(self, exchanges: Sequence[str] = DEFAULT_EXCHANGES) -> pd.DataFrame:
        import financedatabase as fd

        etfs = fd.ETFs().data
        uni = etfs[etfs["exchange"].isin(list(exchanges))].copy()
        uni.index = uni.index.astype(str).str.strip()
        uni = uni[~uni.index.duplicated()]
        uni.index.name = "ticker"
        return uni

    def fetch_ohlcv(
        self,
        tickers: Sequence[str],
        period: str = "10y",
        interval: str = "1d",
        auto_adjust: bool = True,
    ) -> pd.DataFrame:
        import yfinance as yf

        ticker_list = sorted(set(str(t).strip() for t in tickers if str(t).strip()))
        if not ticker_list:
            raise ValueError("tickers must be non-empty")

        frames = []
        for i in range(0, len(ticker_list), self.batch_size):
            batch = ticker_list[i : i + self.batch_size]
            df = yf.download(
                batch,
                period=period,
                interval=interval,
                auto_adjust=auto_adjust,
                progress=False,
                group_by="column",
                threads=self.threads,
            )
            if df is None or df.empty:
                continue
            if not isinstance(df.columns, pd.MultiIndex):
                df.columns = pd.MultiIndex.from_product([df.columns, batch])
            frames.append(df)

        if not frames:
            raise RuntimeError("yfinance returned no OHLCV rows for the requested universe")

        md = pd.concat(frames, axis=1)
        md = md.loc[:, ~md.columns.duplicated()].sort_index()
        md.index = pd.to_datetime(md.index)
        md.index.name = "date"
        return md


class LocalParquetMarketProvider(MarketDataProvider):
    """Offline provider reading pre-downloaded parquet files (for tests/replays)."""

    name = "local_parquet"

    def __init__(
        self,
        market_data_path: str | pathlib.Path,
        metadata_path: str | pathlib.Path,
    ):
        self.market_data_path = pathlib.Path(market_data_path)
        self.metadata_path = pathlib.Path(metadata_path)

    def fetch_universe(self, exchanges: Sequence[str] = DEFAULT_EXCHANGES) -> pd.DataFrame:
        meta = pd.read_parquet(self.metadata_path)
        if exchanges and "exchange" in meta.columns:
            filtered = meta[meta["exchange"].isin(list(exchanges))]
            if not filtered.empty:
                meta = filtered
        meta.index = meta.index.astype(str).str.strip()
        meta.index.name = "ticker"
        return meta

    def fetch_ohlcv(
        self,
        tickers: Sequence[str],
        period: str = "10y",
        interval: str = "1d",
        auto_adjust: bool = True,
    ) -> pd.DataFrame:
        md = pd.read_parquet(self.market_data_path).sort_index()
        want = set(tickers)
        keep_cols = [c for c in md.columns if c[1] in want]
        md = md.loc[:, keep_cols]
        md.index = pd.to_datetime(md.index)
        md.index.name = "date"
        return md


_MARKET_PROVIDERS: dict[str, type[MarketDataProvider]] = {
    YFinanceMarketProvider.name: YFinanceMarketProvider,
    LocalParquetMarketProvider.name: LocalParquetMarketProvider,
}


def register_market_provider(name: str, cls: type[MarketDataProvider]) -> None:
    """Register a custom MarketDataProvider implementation by name."""
    if not issubclass(cls, MarketDataProvider):
        raise TypeError("cls must subclass MarketDataProvider")
    _MARKET_PROVIDERS[name.strip().lower()] = cls


def get_market_provider(name: str = "yfinance", **kwargs) -> MarketDataProvider:
    """Instantiate a registered market data provider."""
    key = name.strip().lower()
    if key not in _MARKET_PROVIDERS:
        valid = sorted(_MARKET_PROVIDERS)
        raise ValueError(f"Unknown market provider '{name}'. Valid providers: {valid}")
    return _MARKET_PROVIDERS[key](**kwargs)
