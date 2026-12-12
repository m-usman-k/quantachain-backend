"""Module 5 - features, forecasters, volatility, signals, ensemble and the prediction API."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from conftest import API

from app.modules.market.seed import generate_synthetic_candles, seed_synthetic_market
from app.modules.prediction.ensemble import (
    SignalWeights,
    apply_adjustment,
    compute_adjustment,
    confidence_score,
    horizon_steps,
)
from app.modules.prediction.features import build_features, rsi
from app.modules.prediction.forecasters import StatisticalForecaster
from app.modules.prediction.models import Direction, Prediction, SignalAction
from app.modules.prediction.reporting import PdfReportBuilder
from app.modules.prediction.repository import PredictionRepository
from app.modules.prediction.service import PredictionService
from app.modules.prediction.signals import decide
from app.modules.prediction.volatility import ewma_vol, forecast_volatility, garch11_fit, realized_vol, regime_for


@pytest.fixture(scope="module")
async def forecast_seed(db):  # type: ignore[no-untyped-def]
    await seed_synthetic_market(db, ["BTC", "ETH"], intervals=("1h", "1d"), counts={"1h": 600, "1d": 400}, seed=11)
    return True


# ----------------------------------------------------------------- unit level
def test_features_sanity() -> None:
    candles = generate_synthetic_candles("BTC", "1h", 300, seed=3)
    frame = build_features(
        candles,
        sentiment=[(candles[10].open_time, 80.0)],
        netflow=[(candles[5].open_time, 1e6), (candles[50].open_time, -2e6)],
    )
    assert len(frame) == 300
    rsi_values = frame.column("rsi_14")
    valid = rsi_values[~np.isnan(rsi_values)]
    assert valid.size > 250 and valid.min() >= 0 and valid.max() <= 100
    assert frame.last_value("sentiment_index") == 80.0
    assert not math.isnan(frame.last_value("netflow_z", math.nan))
    snapshot = frame.latest()
    assert set(snapshot) == set(frame.columns)
    assert rsi(np.linspace(1, 100, 50))[-1] == 100.0


def test_statistical_forecaster_direction_and_band() -> None:
    closes = np.exp(np.linspace(0, 0.3, 240)) * 100  # steady up-trend
    forecaster = StatisticalForecaster(seed=1).fit(closes)
    result = forecaster.predict(24)
    assert len(result.points) == 24
    assert result.points[-1] > closes[-1]
    assert all(lo < pt < hi for lo, pt, hi in zip(result.lower, result.points, result.upper, strict=True))
    assert result.model == "statistical"
    with pytest.raises(ValueError):
        StatisticalForecaster().fit(np.array([1.0, 2.0, 3.0]))


def test_bootstrap_interval_coverage_on_random_walk() -> None:
    rng = np.random.default_rng(0)
    hits = 0
    trials = 40
    for _ in range(trials):
        returns = rng.normal(0, 0.01, 400)
        closes = 100 * np.exp(np.cumsum(returns))
        forecaster = StatisticalForecaster(seed=2).fit(closes[:-24])
        result = forecaster.predict(24)
        realised = closes[-1]
        hits += int(result.lower[-1] <= realised <= result.upper[-1])
    assert hits / trials >= 0.7


def test_volatility_estimators_and_regimes() -> None:
    rng = np.random.default_rng(5)
    returns = rng.normal(0, 0.02, 1000)
    assert abs(realized_vol(returns) - 0.02) < 0.003
    assert abs(ewma_vol(returns) - 0.02) < 0.01
    fit = garch11_fit(returns)
    assert fit is not None and 0 < fit.persistence < 1
    assert regime_for(10.0, 0.5) == "low" and regime_for(95.0, 0.5) == "extreme"
    assert regime_for(None, 0.3) == "low" and regime_for(None, 2.0) == "extreme"

    candles = generate_synthetic_candles("BTC", "1h", 500, seed=9)
    snapshot = forecast_volatility(
        high=np.array([c.high for c in candles]),
        low=np.array([c.low for c in candles]),
        close=np.array([c.close for c in candles]),
        times=[c.open_time for c in candles],
    )
    assert snapshot.forecast_24h_horizon > 0 and len(snapshot.horizon_sigmas) == 24
    assert snapshot.horizon_sigma(4) < snapshot.horizon_sigma(24)


def test_signal_decision_thresholds() -> None:
    assert decide(0.01, 0.02, 1.5) is None
    buy = decide(0.07, 0.02, 1.5)
    assert buy is not None and buy.action == SignalAction.STRONG_BUY and buy.direction == Direction.UP
    sell = decide(-0.032, 0.02, 1.5)
    assert sell is not None and sell.action == SignalAction.SELL
    assert decide(0.1, 0.0, 1.5) is None


def test_ensemble_weights_and_adjustment() -> None:
    with pytest.raises(ValueError):
        SignalWeights(technical=0.5, whale=0.5, sentiment=0.5)
    weights = SignalWeights()
    adjustment = compute_adjustment(sentiment_z=2.0, netflow_z=-2.0, weights=weights)
    assert adjustment.total > 0  # bullish sentiment and exchange outflows push the forecast up
    adjusted = apply_adjustment([100.0, 100.0], adjustment.total, 2)
    assert adjusted[0] < adjusted[1]
    assert horizon_steps("24h") == 24 and horizon_steps("4h") == 4
    assert 0.05 <= confidence_score(relative_width=0.02, hits=40, evaluated=50, samples=720) <= 0.95
    assert confidence_score(relative_width=0.02, hits=40, evaluated=50, samples=720) > confidence_score(
        relative_width=0.5, hits=0, evaluated=50, samples=50
    )


def test_pdf_builder_produces_pdf_bytes() -> None:
    pdf = (
        PdfReportBuilder("Test")
        .heading("H")
        .paragraph("p")
        .key_values([("a", 1.5), ("b", None)])
        .table(["x", "y"], [[1, 2]])
        .line_chart({"s": [1.0, 2.0, 3.0]}, x_labels=["a", "c"])
        .bullet_list(["one"])
        .disclaimer()
        .build()
    )
    assert pdf.startswith(b"%PDF")


# ------------------------------------------------------------ integration
async def test_refresh_creates_predictions_volatility_and_endpoints(
    client, db, forecast_seed, admin_account, user_account
) -> None:  # type: ignore[no-untyped-def]
    from app.core.config import get_settings

    service = PredictionService(db, get_settings())
    result = await service.refresh_all(symbols=["BTC", "ETH"])
    assert result.symbols == ["BTC", "ETH"] and result.predictions == 6

    matrix = await client.get(f"{API}/predictions")
    assert matrix.status_code == 200
    rows = {r["symbol"]: r for r in matrix.json()["rows"]}
    assert [h["horizon"] for h in rows["BTC"]["horizons"]] == ["1h", "4h", "24h"]
    assert all(h["lower"] < h["target_price"] < h["upper"] for h in rows["BTC"]["horizons"])

    detail = await client.get(f"{API}/predictions/btc")
    assert detail.status_code == 200
    body = detail.json()
    assert len(body["path"]) == 24 and body["model"]["forecaster"] == "statistical"
    assert body["volatility"]["regime"] in {"low", "normal", "high", "extreme"}
    assert body["weights"] == {"technical": 0.42, "whale": 0.35, "sentiment": 0.23}

    vol = await client.get(f"{API}/predictions/BTC/volatility")
    assert vol.status_code == 200 and vol.json()["forecast_24h_horizon_pct"] > 0
    hist = await client.get(f"{API}/predictions/BTC/history", params={"horizon": "24h", "range": "1d"})
    assert hist.status_code == 200 and len(hist.json()) >= 1
    assert (await client.get(f"{API}/predictions/BTC/history", params={"horizon": "3d"})).status_code == 422
    assert (await client.get(f"{API}/predictions/NOPE")).status_code == 404
    signals = await client.get(f"{API}/predictions/signals", params={"symbol": "BTC"})
    assert signals.status_code == 200

    # Weights: admin only, must sum to one.
    assert (
        await client.put(
            f"{API}/predictions/weights",
            json={"technical": 0.5, "whale": 0.3, "sentiment": 0.2},
            headers=user_account["headers"],
        )
    ).status_code == 403
    bad = await client.put(
        f"{API}/predictions/weights",
        json={"technical": 0.9, "whale": 0.3, "sentiment": 0.2},
        headers=admin_account["headers"],
    )
    assert bad.status_code == 422
    good = await client.put(
        f"{API}/predictions/weights",
        json={"technical": 0.5, "whale": 0.3, "sentiment": 0.2},
        headers=admin_account["headers"],
    )
    assert good.status_code == 200 and good.json()["updated_by"] == admin_account["user"]["email"]
    assert (await client.get(f"{API}/predictions/weights")).json()["technical"] == 0.5

    models = await client.get(f"{API}/predictions/models", headers=admin_account["headers"])
    assert models.status_code == 200 and models.json()["forecaster_in_use"] == "statistical"
    train = await client.post(
        f"{API}/predictions/models/BTC/train", json={"epochs": 2}, headers=admin_account["headers"]
    )
    assert train.status_code in (501, 200)  # 501 without TensorFlow installed
    refresh = await client.post(
        f"{API}/predictions/refresh", params={"symbol": "ETH"}, headers=admin_account["headers"]
    )
    assert refresh.status_code == 200 and refresh.json()["symbols"] == ["ETH"]


async def test_evaluation_marks_matured_predictions(db, forecast_seed) -> None:  # type: ignore[no-untyped-def]
    from app.core.config import get_settings

    service = PredictionService(db, get_settings())
    repo = PredictionRepository(db)
    last = await service.candles.latest("BTC", "1h")
    assert last is not None
    target_time = last.open_time
    prediction = await repo.insert(
        Prediction(
            symbol="BTC",
            horizon="1h",
            steps=1,
            price=last.close * 0.99,
            target_price=last.close * 1.01,
            lower=last.close * 0.95,
            upper=last.close * 1.05,
            change_pct=2.0,
            direction=Direction.UP,
            confidence=0.6,
            target_time=target_time,
            model="statistical",
            latest=False,
        )
    )
    result = await service.evaluate_pending(now=target_time + timedelta(minutes=5))
    assert result["evaluated"] >= 1
    evaluated = await repo.get(prediction.id or "")
    assert evaluated is not None and evaluated.evaluated is True
    assert evaluated.realized_price == last.close and evaluated.direction_hit is True
    accuracy = await service.accuracy(symbol="BTC")
    assert accuracy.overall is not None and accuracy.overall.count >= 1


async def test_report_generation_and_download(client, db, forecast_seed, user_account, admin_account) -> None:  # type: ignore[no-untyped-def]
    headers = user_account["headers"]
    created = await client.post(f"{API}/predictions/BTC/report", headers=headers)
    assert created.status_code == 201, created.text
    report = created.json()
    assert report["status"] == "ready" and report["size_bytes"] > 1000

    listing = await client.get(f"{API}/predictions/reports", headers=headers)
    assert listing.status_code == 200 and listing.json()["total"] >= 1

    download = await client.get(f"{API}/predictions/reports/{report['id']}/download", headers=headers)
    assert download.status_code == 200
    assert download.content.startswith(b"%PDF")
    assert download.headers["content-type"].startswith("application/pdf")

    other = await client.post(
        f"{API}/auth/register", json={"email": f"rep-{report['id'][:6]}@example.com", "password": "Str0ngPass!"}
    )
    other_headers = {"Authorization": f"Bearer {other.json()['tokens']['access_token']}"}
    assert (
        await client.get(f"{API}/predictions/reports/{report['id']}/download", headers=other_headers)
    ).status_code == 404
    assert (
        await client.get(f"{API}/predictions/reports/{report['id']}/download", headers=admin_account["headers"])
    ).status_code == 200


def test_prediction_times_are_utc() -> None:
    candles = generate_synthetic_candles("ETH", "1h", 10, end=datetime(2026, 1, 1, tzinfo=UTC))
    assert candles[-1].open_time.tzinfo is not None
