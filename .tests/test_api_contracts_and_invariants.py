"""Contract and invariant tests for DB schema specs, Settings, and Pydantic schemas across modules."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.db.collections import CAPPED_COLLECTIONS, REGULAR_INDEXES, Collections, time_series_specs
from app.modules.admin.schemas import TestRunRequest as AdminRunRequest
from app.modules.auth.schemas import LoginRequest, RegisterRequest
from app.modules.fraud.schemas import ScanIn
from app.modules.trading.models import OrderSide, OrderType
from app.modules.trading.schemas import OrderCreate
from app.modules.wallets.schemas import WithdrawalCreate

ALL_REGULAR_COLLECTIONS = [
    Collections.USERS,
    Collections.REFRESH_TOKENS,
    Collections.AUDIT_LOGS,
    Collections.API_KEYS,
    Collections.KYC_SUBMISSIONS,
    Collections.DEVICE_TOKENS,
    Collections.NOTIFICATIONS,
    Collections.ASSETS,
    Collections.CANDLES,
    Collections.ASSET_STATS,
    Collections.NEWS_ARTICLES,
    Collections.SOCIAL_POSTS,
    Collections.INGESTION_SOURCES,
    Collections.WHALE_TRANSFERS,
    Collections.WALLETS,
    Collections.WALLET_BLACKLIST,
    Collections.GEO_EVENTS,
    Collections.PREDICTIONS,
    Collections.VOLATILITY_FORECASTS,
    Collections.TRADE_SIGNALS,
    Collections.ML_MODELS,
    Collections.CONTRACT_SCANS,
    Collections.FRAUD_ALERTS,
    Collections.WATCHED_PAIRS,
    Collections.PROJECT_SCORES,
    Collections.MODEL_CONTROLS,
    Collections.SCHEDULER_JOBS,
    Collections.WORKER_STATE,
    Collections.TEST_RUNS,
    Collections.REPORTS,
    Collections.CHAT_SESSIONS,
    Collections.CHAT_MESSAGES,
    Collections.MARKET_INSIGHTS,
    Collections.ORDERS,
    Collections.FILLS,
    Collections.POSITIONS,
    Collections.PAPER_ACCOUNTS,
    Collections.WALLET_ADDRESSES,
    Collections.WALLET_ACCOUNTS,
    Collections.WALLET_TRANSACTIONS,
    Collections.WITHDRAWAL_REQUESTS,
]

ALL_TS_COLLECTIONS = [
    Collections.PRICE_TICKS,
    Collections.SENTIMENT_SNAPSHOTS,
    Collections.ONCHAIN_METRICS,
    Collections.LIQUIDITY_SNAPSHOTS,
    Collections.SYSTEM_METRICS,
    Collections.PORTFOLIO_SNAPSHOTS,
]


@pytest.mark.parametrize("collection_name", ALL_REGULAR_COLLECTIONS)
def test_regular_collection_has_declared_indexes(collection_name: str) -> None:
    assert collection_name in REGULAR_INDEXES
    assert len(REGULAR_INDEXES[collection_name]) >= 1


@pytest.mark.parametrize("ts_name", ALL_TS_COLLECTIONS)
def test_timeseries_collection_spec_present(ts_name: str) -> None:
    specs = {s.name: s for s in time_series_specs(Settings(_env_file=None))}
    assert ts_name in specs
    assert specs[ts_name].time_field == "ts"
    assert specs[ts_name].meta_field == "meta"


def test_capped_ingestion_logs_spec() -> None:
    assert Collections.INGESTION_LOGS in CAPPED_COLLECTIONS
    assert CAPPED_COLLECTIONS[Collections.INGESTION_LOGS] == 5 * 1024 * 1024


def test_settings_defaults_and_list_parsing() -> None:
    s = Settings(
        _env_file=None,
        environment="test",
        admin_alert_emails="a@qc.io, b@qc.io",
        cors_origins="https://16.16.208.80.nip.io,http://localhost:3000",
    )
    assert s.is_test is True
    assert s.mongodb_tick_ttl_days >= 1
    assert s.admin_alert_emails == ["a@qc.io", "b@qc.io"]
    assert len(s.cors_origins) == 2


@pytest.mark.parametrize("bad_email", ["", "notanemail", "user@", "@domain.com"])
def test_register_and_login_reject_invalid_emails(bad_email: str) -> None:
    with pytest.raises(ValidationError):
        RegisterRequest(email=bad_email, password="Str0ngPass!", full_name="User")
    with pytest.raises(ValidationError):
        LoginRequest(email=bad_email, password="Str0ngPass!")


@pytest.mark.parametrize("bad_symbol", ["", "   ", "BTC$"])
def test_order_create_rejects_bad_symbols(bad_symbol: str) -> None:
    with pytest.raises(ValidationError):
        OrderCreate(symbol=bad_symbol, side=OrderSide.BUY, type=OrderType.MARKET, quantity=0.1)


@pytest.mark.parametrize("valid_type", [OrderType.MARKET, OrderType.LIMIT, OrderType.STOP_LOSS])
def test_order_create_accepts_valid_types(valid_type: OrderType) -> None:
    kw: dict = {"symbol": "BTCUSDT", "side": OrderSide.BUY, "type": valid_type, "quantity": 0.25}
    if valid_type == OrderType.LIMIT:
        kw["price"] = 50000.0
    if valid_type == OrderType.STOP_LOSS:
        kw["stop_price"] = 48000.0
    o = OrderCreate(**kw)
    assert o.type == valid_type


@pytest.mark.parametrize("bad_chain", ["", "solana_unknown", "doge"])
def test_withdrawal_create_rejects_bad_chain_or_address(bad_chain: str) -> None:
    with pytest.raises(ValidationError):
        WithdrawalCreate(chain=bad_chain, asset="USDT", amount=10.0, to_address="short")


@pytest.mark.parametrize("bad_scope", ["invalid", "all", ""])
def test_runner_request_schema_bounds(bad_scope: str) -> None:
    with pytest.raises(ValidationError):
        AdminRunRequest(scope=bad_scope)  # type: ignore[arg-type]


def test_fraud_scan_request_accepts_source_or_address() -> None:
    r1 = ScanIn(source_code="pragma solidity 0.8.20; contract A {}", contract_name="A")
    assert r1.contract_name == "A"
    r2 = ScanIn(address="0x742d35Cc6634C0532925a3b844Bc454e4438f44e", chain="ethereum")
    assert r2.chain == "ethereum"
