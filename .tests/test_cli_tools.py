"""Tests for developer and evaluator CLI tooling: health check, model evaluation, and backtesting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from scripts.backtest import run_strategy_simulation
from scripts.evaluate_models import (
    SENTIMENT_BENCHMARK_CORPUS,
    evaluate_sentiment_classifiers,
    evaluate_trading_strategies,
    evaluate_volatility_forecasters,
)
from scripts.health_check import check_event_bus, check_models, run_diagnostics


@pytest.mark.asyncio
async def test_health_check_diagnostics() -> None:
    report = await run_diagnostics(verbose=False)
    assert report["status"] in {"HEALTHY", "DEGRADED"}
    assert report["app"]["name"] == "Quantachain Backend"
    assert "collections" in report["database"]
    assert report["event_bus"]["healthy"] is True
    assert report["models"]["healthy"] is True


def test_health_check_models() -> None:
    res = check_models()
    assert res["healthy"] is True
    assert res["garch_baseline"] == "ready"


@pytest.mark.asyncio
async def test_health_check_event_bus() -> None:
    res = await check_event_bus()
    assert res["healthy"] is True
    assert res["latency_ms"] >= 0.0


def test_evaluate_volatility_forecasters() -> None:
    np.random.seed(42)
    dummy_returns = np.random.normal(0, 0.02, 200)
    results = evaluate_volatility_forecasters(dummy_returns, horizon=24)
    assert len(results) == 4
    model_names = {r.model for r in results}
    assert "GARCH(1,1)" in model_names
    assert "EWMA (lambda=0.94)" in model_names
    assert "Ensemble (EWMA+GARCH)" in model_names
    for r in results:
        assert r.rmse > 0
        assert r.mae > 0
        assert r.sample_size > 0


@pytest.mark.asyncio
async def test_evaluate_sentiment_classifiers(db: Any) -> None:
    sample_corpus = SENTIMENT_BENCHMARK_CORPUS[:6]
    results = evaluate_sentiment_classifiers(sample_corpus, db=db)
    assert len(results) >= 2
    for r in results:
        assert 0.0 <= r.accuracy_pct <= 100.0
        assert 0.0 <= r.macro_f1 <= 1.0
        assert r.sample_size == len(sample_corpus)
        assert "bullish" in r.confusion_matrix


def test_evaluate_trading_strategies() -> None:
    prices = np.linspace(50000, 60000, 100)
    results = evaluate_trading_strategies(prices)
    assert len(results) == 3
    strat_names = {r.strategy for r in results}
    assert "Buy & Hold" in strat_names
    for r in results:
        assert isinstance(r.total_return_pct, float)
        assert r.max_drawdown_pct >= 0.0


def test_run_strategy_simulation() -> None:
    np.random.seed(101)
    candles = [
        {
            "open_time": f"2026-01-01T{h:02d}:00:00",
            "close": 50000.0 * (1 + 0.001 * h + np.random.normal(0, 0.005)),
        }
        for h in range(50)
    ]
    res = run_strategy_simulation("BTCUSDT", "sma_crossover", candles, initial_capital=100_000.0)
    assert res.symbol == "BTCUSDT"
    assert res.strategy == "sma_crossover"
    assert res.candle_count == 50
    assert res.initial_capital == 100_000.0
    assert res.final_equity > 0
    assert isinstance(res.trades, list)

