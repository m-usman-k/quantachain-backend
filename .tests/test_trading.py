"""Module 9 - paper engine, portfolio accounting, exchange keys, CCXT adapter and the trading API."""

from __future__ import annotations

import pytest
from conftest import API, bearer, register

from app.modules.market.repository import AssetStatsRepository
from app.modules.trading.models import OrderSide, TradeMode
from app.modules.trading.paper import PaperEngine, slipped_price
from app.modules.trading.portfolio import PortfolioService

BTC = 50_000.0
ETH = 3_000.0


@pytest.fixture(scope="module")
async def priced(db):  # type: ignore[no-untyped-def]
    repo = AssetStatsRepository(db)
    await repo.set_price("BTC", BTC, source="test")
    await repo.set_price("ETH", ETH, source="test")
    return True


@pytest.fixture
async def trader(client):  # type: ignore[no-untyped-def]
    data = await register(client)
    return {"user": data["user"], "headers": bearer(data["tokens"]), "password": data["password"]}


async def place(client, headers, **body):  # type: ignore[no-untyped-def]
    payload = {"symbol": "BTC", "side": "buy", "type": "market", "quantity": 0.1, **body}
    response = await client.post(f"{API}/trading/orders", json=payload, headers=headers)
    assert response.status_code == 201, response.text
    return response.json()


def test_slippage_is_against_the_trader() -> None:
    assert slipped_price(100.0, OrderSide.BUY) == 100.05
    assert slipped_price(100.0, OrderSide.SELL) == 99.95


async def test_market_buy_fills_with_slippage_and_fee(client, priced, trader) -> None:  # type: ignore[no-untyped-def]
    order = await place(client, trader["headers"], quantity=0.1)
    assert order["status"] == "filled"
    assert order["avg_fill_price"] == 50_025.0  # 5 bps slippage
    assert order["fee"] == 5.0  # 0.1% of 5,002.50 rounded to cents
    portfolio = (await client.get(f"{API}/trading/portfolio", headers=trader["headers"])).json()
    assert portfolio["cash"] == 100_000 - 5_002.5 - 5.0
    assert portfolio["positions"][0]["symbol"] == "BTC" and portfolio["positions"][0]["quantity"] == 0.1
    assert portfolio["equity"] == round(portfolio["cash"] + 0.1 * BTC, 2)
    assert portfolio["fees_paid"] == 5.0


async def test_insufficient_cash_is_rejected(client, priced, trader) -> None:  # type: ignore[no-untyped-def]
    order = await place(client, trader["headers"], quantity=10)
    assert order["status"] == "rejected"
    assert "Insufficient cash" in order["reason"]
    summary = await client.get(f"{API}/trading/summary", headers=trader["headers"])
    assert summary.status_code == 200 and summary.json()["open_orders"] == 0


async def test_limit_order_rests_then_fills_idempotently(client, db, priced, trader) -> None:  # type: ignore[no-untyped-def]
    from app.core.config import get_settings

    order = await place(client, trader["headers"], type="limit", price=45_000, quantity=0.2)
    assert order["status"] == "open"
    engine = PaperEngine(db, get_settings())
    assert await engine.evaluate_open_orders("BTC", 46_000.0) == 0
    assert await engine.evaluate_open_orders("BTC", 44_000.0) == 1
    assert await engine.evaluate_open_orders("BTC", 44_000.0) == 0  # already filled
    filled = (await client.get(f"{API}/trading/orders/{order['id']}", headers=trader["headers"])).json()
    assert filled["status"] == "filled" and filled["avg_fill_price"] == 45_000.0
    fills = (await client.get(f"{API}/trading/fills", headers=trader["headers"])).json()
    assert fills["total"] == 1 and fills["items"][0]["notional"] == 9_000.0


async def test_stop_loss_triggers_and_realises_pnl(client, db, priced, trader) -> None:  # type: ignore[no-untyped-def]
    from app.core.config import get_settings

    await place(client, trader["headers"], quantity=0.1)  # buy at 50,025
    stop = await place(client, trader["headers"], side="sell", type="stop_loss", stop_price=48_000, quantity=0.1)
    assert stop["status"] == "open"
    engine = PaperEngine(db, get_settings())
    assert await engine.evaluate_open_orders("BTC", 49_000.0) == 0
    assert await engine.evaluate_open_orders("BTC", 47_000.0) == 1
    done = (await client.get(f"{API}/trading/orders/{stop['id']}", headers=trader["headers"])).json()
    assert done["status"] == "filled" and done["avg_fill_price"] == 46_976.5
    positions = (await client.get(f"{API}/trading/positions", headers=trader["headers"])).json()
    assert positions == []  # flat positions are hidden
    portfolio = (await client.get(f"{API}/trading/portfolio", headers=trader["headers"])).json()
    expected_realized = round((46_976.5 - 50_025.0) * 0.1 - round(46_976.5 * 0.1 * 0.001, 2), 2)
    assert portfolio["realized_pnl"] == expected_realized
    assert portfolio["positions_value"] == 0.0


async def test_weighted_average_entry_and_sell_validation(client, db, priced, trader) -> None:  # type: ignore[no-untyped-def]
    await place(client, trader["headers"], symbol="ETH", quantity=1)
    await AssetStatsRepository(db).set_price("ETH", 4_000.0, source="test")
    await place(client, trader["headers"], symbol="ETH", quantity=1)
    positions = (await client.get(f"{API}/trading/positions", headers=trader["headers"])).json()
    eth = next(p for p in positions if p["symbol"] == "ETH")
    assert eth["quantity"] == 2.0
    assert eth["avg_entry_price"] == pytest.approx((3_001.5 + 4_002.0) / 2, abs=1e-6)
    oversell = await place(client, trader["headers"], symbol="ETH", side="sell", quantity=5)
    assert oversell["status"] == "rejected" and "Insufficient position" in oversell["reason"]
    await AssetStatsRepository(db).set_price("ETH", ETH, source="test")


async def test_cancel_open_order(client, priced, trader) -> None:  # type: ignore[no-untyped-def]
    order = await place(client, trader["headers"], type="limit", price=40_000, quantity=0.1)
    canceled = await client.delete(f"{API}/trading/orders/{order['id']}", headers=trader["headers"])
    assert canceled.status_code == 200 and canceled.json()["status"] == "canceled"
    again = await client.delete(f"{API}/trading/orders/{order['id']}", headers=trader["headers"])
    assert again.status_code == 409


async def test_order_validation(client, priced, trader) -> None:  # type: ignore[no-untyped-def]
    headers = trader["headers"]
    bad = await client.post(
        f"{API}/trading/orders",
        json={"symbol": "BTC", "side": "buy", "type": "limit", "quantity": 0.1},
        headers=headers,
    )
    assert bad.status_code == 422
    far = await client.post(
        f"{API}/trading/orders",
        json={"symbol": "BTC", "side": "buy", "type": "limit", "quantity": 0.1, "price": 10},
        headers=headers,
    )
    assert far.status_code == 422 and "away from the market" in far.json()["error"]["message"]
    unknown = await client.post(
        f"{API}/trading/orders", json={"symbol": "ZZZ", "side": "buy", "type": "market", "quantity": 1}, headers=headers
    )
    assert unknown.status_code == 422
    first = await place(client, headers, quantity=0.01, client_order_id="client-abc-123")
    assert first["client_order_id"] == "client-abc-123"
    dup = await client.post(
        f"{API}/trading/orders",
        json={"symbol": "BTC", "side": "buy", "type": "market", "quantity": 0.01, "client_order_id": "client-abc-123"},
        headers=headers,
    )
    assert dup.status_code == 409
    live = await client.post(
        f"{API}/trading/orders",
        json={"symbol": "BTC", "side": "buy", "type": "market", "quantity": 0.01, "mode": "live"},
        headers=headers,
    )
    assert live.status_code == 403  # live trading requires KYC approval


async def test_portfolio_history_and_reset(client, db, priced, trader) -> None:  # type: ignore[no-untyped-def]
    from app.core.config import get_settings

    await place(client, trader["headers"], quantity=0.1)
    await PortfolioService(db, get_settings()).snapshot(trader["user"]["id"], TradeMode.PAPER)
    history = await client.get(
        f"{API}/trading/portfolio/history", params={"range": "1d", "interval": "1m"}, headers=trader["headers"]
    )
    assert history.status_code == 200 and history.json()["count"] >= 1
    assert history.json()["points"][-1]["equity"] > 0
    assert (
        await client.get(
            f"{API}/trading/portfolio/history", params={"range": "1d", "interval": "3m"}, headers=trader["headers"]
        )
    ).status_code == 422

    await place(client, trader["headers"], type="limit", price=40_000, quantity=0.1)
    reset = await client.post(f"{API}/trading/paper/reset", headers=trader["headers"])
    assert reset.status_code == 200
    body = reset.json()
    assert body["canceled_orders"] == 1 and body["closed_positions"] == 1
    assert body["account"]["cash_balance"] == 100_000.0 and body["portfolio"]["equity"] == 100_000.0


async def test_ownership_isolation(client, priced, trader) -> None:  # type: ignore[no-untyped-def]
    order = await place(client, trader["headers"], quantity=0.01)
    other = await register(client)
    other_headers = bearer(other["tokens"])
    assert (await client.get(f"{API}/trading/orders/{order['id']}", headers=other_headers)).status_code == 404
    assert (await client.delete(f"{API}/trading/orders/{order['id']}", headers=other_headers)).status_code == 404
    listing = (await client.get(f"{API}/trading/orders", headers=other_headers)).json()
    assert listing["total"] == 0


async def test_live_trading_settles_against_wallet(client, db, priced, trader) -> None:  # type: ignore[no-untyped-def]
    """Live orders are funded by the custodial wallet, with no exchange API key involved."""
    from app.core.config import get_settings
    from app.modules.auth.repository import UserRepository
    from app.modules.wallets.service import WalletService

    user_id = trader["user"]["id"]
    await UserRepository(db).update(user_id, {"kyc_status": "approved"})
    wallet = WalletService(db, get_settings())
    await wallet.credit(user_id, "ethereum", "USDT", 1_000.0, dedupe_key="dep:live:1")

    order = await place(client, trader["headers"], mode="live", quantity=0.001)
    assert order["status"] == "filled" and order["mode"] == "live"

    account = await wallet.balance(user_id, "ethereum", "USDT")
    assert account is not None
    spent = order["filled_quantity"] * order["avg_fill_price"] + order["fee"]
    assert abs((1_000.0 - account.available) - spent) < 0.02

    portfolio = (await client.get(f"{API}/trading/portfolio", params={"mode": "live"}, headers=trader["headers"])).json()
    assert abs(portfolio["cash"] - account.available) < 0.01
    assert portfolio["positions"][0]["symbol"] == "BTC"

    mode = (await client.get(f"{API}/trading/mode", headers=trader["headers"])).json()
    assert mode["wallet_enabled"] is True and mode["live_enabled"] is True
    assert "supported_exchanges" not in mode


async def test_orderbook_endpoint(client, trader, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app.integrations import binance as binance_module

    async def fake_book(self, symbol, limit=20):  # type: ignore[no-untyped-def]
        return {
            "symbol": symbol.upper(),
            "pair": f"{symbol}USDT",
            "bids": [[49_990.0, 1.0], [49_980.0, 2.0]],
            "asks": [[50_010.0, 1.5]],
            "last_update_id": 7,
        }

    monkeypatch.setattr(binance_module.BinanceClient, "fetch_order_book", fake_book)
    response = await client.get(f"{API}/trading/orderbook/btc", headers=trader["headers"])
    assert response.status_code == 200
    body = response.json()
    assert body["best_bid"] == 49_990.0 and body["best_ask"] == 50_010.0 and body["mid"] == 50_000.0
    assert body["spread"] == 20.0 and body["spread_pct"] == pytest.approx(0.04)
