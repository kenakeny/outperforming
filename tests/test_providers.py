"""Tests for modular market data providers and ETL extraction wiring."""
import pandas as pd
import pytest

import etl
from providers.market import (
    LocalParquetMarketProvider,
    MarketDataProvider,
    YFinanceMarketProvider,
    get_market_provider,
    register_market_provider,
    validate_market_panel,
)


def test_registry_resolves_builtin_providers_and_rejects_unknown():
    yf_provider = get_market_provider("yfinance", batch_size=50)
    assert isinstance(yf_provider, YFinanceMarketProvider)
    assert yf_provider.batch_size == 50

    with pytest.raises(ValueError, match="Unknown market provider"):
        get_market_provider("nonexistent_vendor")


def test_local_parquet_provider_roundtrip(tmp_path, synthetic_market_data, synthetic_metadata):
    md_path = tmp_path / "md.parquet"
    meta_path = tmp_path / "meta.parquet"
    synthetic_market_data.to_parquet(md_path)
    synthetic_metadata.to_parquet(meta_path)

    provider = get_market_provider(
        "local_parquet",
        market_data_path=md_path,
        metadata_path=meta_path,
    )
    assert isinstance(provider, LocalParquetMarketProvider)

    md, meta = provider.fetch_panel()
    assert md.index.name == "date"
    assert meta.index.name == "ticker"
    assert set(md["Close"].columns) == set(synthetic_market_data["Close"].columns)


def test_validate_market_panel_rejects_missing_ohlcv_fields(synthetic_market_data, synthetic_metadata):
    incomplete = synthetic_market_data.drop(columns=["Volume"], level=0)
    with pytest.raises(ValueError, match="missing required OHLCV fields"):
        validate_market_panel(incomplete, synthetic_metadata)


def test_etl_stage_extract_delegates_to_configured_provider(
    tmp_path, monkeypatch, synthetic_market_data, synthetic_metadata
):
    src_md = tmp_path / "src_md.parquet"
    src_meta = tmp_path / "src_meta.parquet"
    synthetic_market_data.to_parquet(src_md)
    synthetic_metadata.to_parquet(src_meta)

    raw_dir = tmp_path / "raw"
    monkeypatch.setattr(etl, "RAW", raw_dir)

    cfg = {
        "exchanges": ["PCX", "NMS"],
        "data": {
            "provider": "local_parquet",
            "provider_kwargs": {
                "market_data_path": str(src_md),
                "metadata_path": str(src_meta),
            },
            "period": "1y",
            "interval": "1d",
            "auto_adjust": True,
        },
    }
    info = etl.stage_extract(cfg)
    assert info["provider"] == "local_parquet"
    assert info["rows"] == len(synthetic_market_data)
    assert info["tickers"] == synthetic_market_data["Close"].shape[1]
    assert (raw_dir / "market_data.parquet").exists()
    assert (raw_dir / "metadata.parquet").exists()


def test_register_custom_provider(synthetic_market_data, synthetic_metadata):
    class DummyProvider(MarketDataProvider):
        name = "dummy_test"

        def fetch_universe(self, exchanges=()):
            return synthetic_metadata.copy()

        def fetch_ohlcv(self, tickers, period="10y", interval="1d", auto_adjust=True):
            return synthetic_market_data.copy()

    register_market_provider("dummy_test", DummyProvider)
    p = get_market_provider("dummy_test")
    md, meta = p.fetch_panel()
    assert len(md) == len(synthetic_market_data)
    assert len(meta) == len(synthetic_metadata)
