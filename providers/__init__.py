"""Modular data providers for market OHLCV and financial news ingestion."""

from providers.market import (
    LocalParquetMarketProvider,
    MarketDataProvider,
    YFinanceMarketProvider,
    get_market_provider,
    register_market_provider,
)
from providers.news import (
    FinnhubNewsProvider,
    NewsArticle,
    NewsProvider,
    PolygonNewsProvider,
    RateLimiter,
    get_news_provider,
)
from providers.news_preprocess import (
    PreprocessStats,
    align_to_trading_day,
    load_news_jsonl,
    preprocess_news,
)

__all__ = [
    "MarketDataProvider",
    "YFinanceMarketProvider",
    "LocalParquetMarketProvider",
    "get_market_provider",
    "register_market_provider",
    "NewsArticle",
    "NewsProvider",
    "PolygonNewsProvider",
    "FinnhubNewsProvider",
    "RateLimiter",
    "get_news_provider",
    "PreprocessStats",
    "align_to_trading_day",
    "load_news_jsonl",
    "preprocess_news",
]
