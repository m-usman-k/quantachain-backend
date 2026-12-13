"""Expanded unit tests for trading slippage/triggers, symbol detection, URL hashing, onchain helpers, and domain utilities."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from app.modules.auth.schemas import RegisterRequest
from app.modules.market.models import Asset
from app.modules.market.ingestion import content_hash, url_hash
from app.modules.market.symbols import SymbolDetector
from app.modules.onchain.service import is_address, is_tx_hash
from app.modules.trading.models import Order, OrderSide, OrderType
from app.modules.trading.paper import limit_crosses, slipped_price, stop_crosses
from app.modules.trading.schemas import OrderCreate


@pytest.mark.parametrize("price", [100.0, 3500.0, 96420.5])
def test_slipped_price_adverse_direction(price: float) -> None:
    buy_p = slipped_price(price, OrderSide.BUY)
    sell_p = slipped_price(price, OrderSide.SELL)
    assert buy_p > price
    assert sell_p < price
    assert pytest.approx(buy_p / price - 1.0, rel=1e-4) == 0.0005
    assert pytest.approx(1.0 - sell_p / price, rel=1e-4) == 0.0005


@pytest.mark.parametrize(
    ("side", "limit_p", "mkt_p", "expected"),
    [
        (OrderSide.BUY, 50000.0, 49900.0, True),
        (OrderSide.BUY, 50000.0, 50100.0, False),
        (OrderSide.SELL, 50000.0, 50100.0, True),
        (OrderSide.SELL, 50000.0, 49900.0, False),
    ],
)
def test_limit_order_crosses_matrix(side: OrderSide, limit_p: float, mkt_p: float, expected: bool) -> None:
    order = Order(
        user_id="u1",
        exchange="paper",
        symbol="BTC",
        pair="BTCUSDT",
        side=side,
        type=OrderType.LIMIT,
        quantity=0.1,
        price=limit_p,
        client_order_id="cid-1",
    )
    assert limit_crosses(order, mkt_p) is expected


@pytest.mark.parametrize(
    ("side", "stop_p", "mkt_p", "expected"),
    [
        (OrderSide.SELL, 48000.0, 47900.0, True),
        (OrderSide.SELL, 48000.0, 48500.0, False),
        (OrderSide.BUY, 52000.0, 52100.0, True),
        (OrderSide.BUY, 52000.0, 51500.0, False),
    ],
)
def test_stop_order_crosses_matrix(side: OrderSide, stop_p: float, mkt_p: float, expected: bool) -> None:
    order = Order(
        user_id="u1",
        exchange="paper",
        symbol="BTC",
        pair="BTCUSDT",
        side=side,
        type=OrderType.STOP_LOSS,
        quantity=0.1,
        stop_price=stop_p,
        client_order_id="cid-2",
    )
    assert stop_crosses(order, mkt_p) is expected


@pytest.mark.parametrize(
    ("url_a", "url_b"),
    [
        ("https://example.com/news/btc?id=1", "https://example.com/news/btc?id=1"),
        ("https://example.com/news/eth", "https://example.com/news/eth"),
    ],
)
def test_url_and_content_hashes(url_a: str, url_b: str) -> None:
    assert url_hash(url_a) == url_hash(url_b)
    assert len(url_hash(url_a)) == 64
    assert content_hash("Hello   World") == content_hash("hello world")
    assert content_hash("Alpha") != content_hash("Beta")


@pytest.mark.parametrize(
    ("headline", "expected_sym"),
    [
        ("Bitcoin surges past $96,000 as institutional inflows rise", "BTC"),
        ("Ethereum staking deposits hit record high on mainnet", "ETH"),
        ("Solana DEX volume leads altcoin rally", "SOL"),
        ("BNB Chain announces validator upgrade", "BNB"),
        ("XRP cross-border settlement volume climbs", "XRP"),
    ],
)
def test_symbol_detector_extracts_tickers(headline: str, expected_sym: str) -> None:
    assets = [
        Asset(symbol="BTC", name="Bitcoin"),
        Asset(symbol="ETH", name="Ethereum"),
        Asset(symbol="SOL", name="Solana"),
        Asset(symbol="BNB", name="BNB"),
        Asset(symbol="XRP", name="XRP"),
    ]
    det = SymbolDetector(assets)
    found = det.detect(headline)
    assert expected_sym in found


@pytest.mark.parametrize(
    ("addr", "expected"),
    [
        ("0x742d35Cc6634C0532925a3b844Bc454e4438f44e", True),
        ("0x0000000000000000000000000000000000000000", True),
        ("0x123", False),
        ("not-an-address", False),
    ],
)
def test_onchain_address_validation(addr: str, expected: bool) -> None:
    assert is_address(addr) is expected


@pytest.mark.parametrize(
    ("txh", "expected"),
    [
        ("0x" + "a" * 64, True),
        ("0x" + "b" * 63, False),
        ("invalid", False),
    ],
)
def test_onchain_tx_hash_validation(txh: str, expected: bool) -> None:
    assert is_tx_hash(txh) is expected


@pytest.mark.parametrize("bad_qty", [0.0, -0.5, math.nan, math.inf])
def test_order_create_rejects_invalid_quantity(bad_qty: float) -> None:
    with pytest.raises(ValidationError):
        OrderCreate(symbol="BTCUSDT", side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=bad_qty)


@pytest.mark.parametrize(
    "bad_password",
    ["short", "1234567", ""],
)
def test_register_schema_rejects_weak_passwords(bad_password: str) -> None:
    with pytest.raises(ValidationError):
        RegisterRequest(email="user@example.com", password=bad_password, full_name="Test User")
