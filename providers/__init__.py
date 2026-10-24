"""Modular data providers for market OHLCV and financial news ingestion."""

from providers.market import (
    LocalParquetMarketProvider,
    MarketDataProvider,
    YFinanceMarketProvider,
    get_market_provider,
    register_market_provider,
)

__all__ = [
    "MarketDataProvider",
    "YFinanceMarketProvider",
    "LocalParquetMarketProvider",
    "get_market_provider",
    "register_market_provider",
]
