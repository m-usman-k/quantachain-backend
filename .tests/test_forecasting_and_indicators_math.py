"""Expanded unit tests for forecasting features, technical indicators, volatility estimators, ensemble, and signals."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from app.modules.prediction.ensemble import (
    SignalWeights,
    apply_adjustment,
    classify_direction,
    clip_z,
    compute_adjustment,
    confidence_score,
    horizon_steps,
    risk_reward,
)
from app.modules.prediction.features import (
    atr,
    bollinger_pct_b,
    ema,
    ema_ratio,
    log_returns,
    macd_histogram,
    netflow_z,
    rolling_mean,
    rolling_std,
    rsi,
)
from app.modules.prediction.forecasters import StatisticalForecaster
from app.modules.prediction.models import Direction
from app.modules.prediction.signals import decide
from app.modules.prediction.volatility import (
    annualise,
    ewma_variance_path,
    ewma_vol,
    forecast_volatility,
    garch11_fit,
    garch_variance_path,
    horizon_sigmas,
    parkinson_vol,
    percentile_rank,
    realized_vol,
    regime_for,
)


def _sample_ohlc(n: int = 120, vol_scale: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[datetime]]:
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0002, vol_scale, size=n)
    close = 50000.0 * np.exp(np.cumsum(rets))
    high = close * (1.0 + np.abs(rng.normal(0.0, vol_scale * 0.5, size=n)))
    low = close * (1.0 - np.abs(rng.normal(0.0, vol_scale * 0.5, size=n)))
    base = datetime(2026, 1, 1, tzinfo=UTC)
    times = [base + timedelta(hours=i) for i in range(n)]
    return high, low, close, times


def test_technical_indicators_bounds_and_shapes() -> None:
    high, low, close, _ = _sample_ohlc(120)
    rets = log_returns(close)
    assert len(rets) == len(close)
    assert np.isnan(rets[0])

    r = rsi(close, period=14)
    valid_r = r[~np.isnan(r)]
    assert len(valid_r) > 0
    assert np.all((valid_r >= 0.0) & (valid_r <= 100.0))

    e = ema(close, period=12)
    assert len(e) == len(close)
    er = ema_ratio(close, period=12)
    assert len(er) == len(close)

    a = atr(high, low, close, period=14)
    valid_a = a[~np.isnan(a)]
    assert np.all(valid_a >= 0.0)

    bb = bollinger_pct_b(close, window=20)
    assert len(bb) == len(close)
    mh = macd_histogram(close)
    assert len(mh) == len(close)
    assert len(rolling_mean(close, 10)) == len(close)
    assert len(rolling_std(close, 10)) == len(close)
    assert len(netflow_z(np.linspace(-10, 10, 50), window=10)) == 50


def test_volatility_estimators_and_monotonicity() -> None:
    h_low, l_low, c_low, t_low = _sample_ohlc(150, vol_scale=0.003)
    h_hi, l_hi, c_hi, t_hi = _sample_ohlc(150, vol_scale=0.03)

    r_low = log_returns(c_low)
    r_hi = log_returns(c_hi)
    assert ewma_vol(r_hi) > ewma_vol(r_low) > 0
    assert realized_vol(r_hi) > realized_vol(r_low) > 0
    assert parkinson_vol(h_hi, l_hi) > parkinson_vol(h_low, l_low) > 0
    assert annualise(0.01, 24 * 365) > 0

    path = ewma_variance_path(r_hi, lam=0.94)
    assert len(path) > 0 and np.all(path > 0)
    sigmas = horizon_sigmas(np.full(24, 0.0001))
    assert len(sigmas) == 24 and sigmas[-1] > sigmas[0]

    snap = forecast_volatility(high=h_hi, low=l_hi, close=c_hi, times=t_hi, steps=24)
    assert snap.forecast_24h_annualised > 0
    assert regime_for(percentile_rank(np.linspace(0.1, 1.0, 50), 0.95), snap.forecast_24h_annualised) is not None


def test_garch11_fit_and_variance_path() -> None:
    _, _, close, _ = _sample_ohlc(250, vol_scale=0.015)
    rets = log_returns(close)
    fit = garch11_fit(rets)
    if fit is not None:
        vp = garch_variance_path(fit, steps=12)
        assert len(vp) == 12
        assert np.all(vp > 0)


def test_statistical_forecaster_ci_ordering() -> None:
    _, _, close, _ = _sample_ohlc(180, vol_scale=0.01)
    fc = StatisticalForecaster()
    fc.fit(close)
    res = fc.predict(steps=24)
    assert len(res.points) == 24
    for lo, pt, hi in zip(res.lower, res.points, res.upper):
        assert lo <= pt <= hi


@pytest.mark.parametrize(
    ("horizon", "base", "expected"),
    [("1h", "1h", 1), ("4h", "1h", 4), ("24h", "1h", 24), ("7d", "1h", 168)],
)
def test_horizon_steps_matrix(horizon: str, base: str, expected: int) -> None:
    assert horizon_steps(horizon, base) == expected


@pytest.mark.parametrize(
    ("log_move", "sigma", "expected_dir"),
    [(0.05, 0.01, Direction.UP), (-0.05, 0.01, Direction.DOWN), (0.0001, 0.02, Direction.FLAT)],
)
def test_classify_direction_cases(log_move: float, sigma: float, expected_dir: Direction) -> None:
    d, prob = classify_direction(log_move, sigma)
    assert d == expected_dir
    assert 0.0 <= prob <= 1.0


def test_ensemble_adjustment_confidence_and_signals() -> None:
    assert clip_z(None) == 0.0
    assert clip_z(10.0) <= 3.0
    assert clip_z(-10.0) >= -3.0

    adj = compute_adjustment(1.5, -0.5, SignalWeights())
    adjusted = apply_adjustment([100.0, 101.0, 102.0], adj.total, 3)
    assert len(adjusted) == 3

    c_hi = confidence_score(relative_width=0.02, hits=18, evaluated=20, samples=200)
    c_lo = confidence_score(relative_width=0.40, hits=4, evaluated=20, samples=20)
    assert 0 <= c_lo < c_hi <= 100

    tp, sl = risk_reward(100.0, 110.0, atr_value=2.0, steps=12)
    assert tp is not None and sl is not None

    assert decide(0.05, 0.01, 0.01) is not None
    assert decide(0.0001, 0.02, 0.02) is None
