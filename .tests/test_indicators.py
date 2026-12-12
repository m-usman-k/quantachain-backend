"""Tests for Module 2 technical indicators and public market depth endpoints."""

from __future__ import annotations

from typing import Any

import pytest
from conftest import API
from httpx import AsyncClient

from app.modules.market.schemas import MarketDepthOut, TechnicalIndicatorsOut
from app.modules.market.seed import seed_synthetic_market


@pytest.fixture(scope="module")
async def seeded_indicators(db: Any) -> dict[str, int]:
    written = await seed_synthetic_market(
        db, ["BTC", "BTCUSDT"], intervals=("1h", "1d"), counts={"1h": 120, "1d": 60}
    )
    return written


@pytest.mark.asyncio
async def test_asset_technical_indicators_success(
    client: AsyncClient, seeded_indicators: dict[str, int]
) -> None:
    resp = await client.get(f"{API}/market/assets/BTC/indicators?interval=1h&limit=100")
    assert resp.status_code == 200
    data = resp.json()

    parsed = TechnicalIndicatorsOut.model_validate(data)
    assert parsed.symbol == "BTC"
    assert parsed.interval == "1h"
    assert parsed.candle_count > 0
    assert parsed.indicators.close > 0
    assert parsed.signal_summary in {"bullish", "bearish", "neutral"}
    assert isinstance(parsed.reasons, list)

    # Indicator sanity checks
    ind = parsed.indicators
    if ind.rsi_14 is not None:
        assert 0.0 <= ind.rsi_14 <= 100.0
    if ind.bollinger_upper is not None and ind.bollinger_lower is not None:
        assert ind.bollinger_upper >= ind.bollinger_lower


@pytest.mark.asyncio
async def test_asset_technical_indicators_not_found(client: AsyncClient) -> None:
    resp = await client.get(f"{API}/market/assets/UNKNOWNTOKEN999/indicators")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_asset_technical_indicators_invalid_interval(client: AsyncClient) -> None:
    resp = await client.get(f"{API}/market/assets/BTC/indicators?interval=7h")
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_public_market_depth(client: AsyncClient) -> None:
    resp = await client.get(f"{API}/market/assets/BTC/depth?limit=15")
    assert resp.status_code == 200
    data = resp.json()

    parsed = MarketDepthOut.model_validate(data)
    assert parsed.symbol == "BTC"
    assert len(parsed.bids) <= 15
    assert len(parsed.asks) <= 15
    assert parsed.source in {"live", "synthetic"}

    if parsed.best_bid and parsed.best_ask:
        assert parsed.best_ask >= parsed.best_bid
        assert parsed.mid is not None
        assert parsed.spread is not None
