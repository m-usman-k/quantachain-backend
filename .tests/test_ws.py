"""Async unit/integration tests for WebSocket handlers (/ws/market, /ws/onchain, /ws/alerts, /ws/portfolio, /ws/ingestion).

Uses in-loop mock WebSockets to avoid event loop conflicts with AsyncMongoClient.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from conftest import register
from fastapi import WebSocketDisconnect

from app.api.ws import ws_alerts, ws_ingestion, ws_market, ws_onchain, ws_portfolio
from app.core.events import Topics, event_bus


class MockWebSocket:
    """Mock WebSocket implementing the FastAPI/Starlette WebSocket interface."""

    def __init__(self, headers: dict[str, str] | None = None) -> None:
        self.headers = headers or {}
        self.accepted = False
        self.closed: tuple[int, str] | None = None
        self.sent: list[dict[str, Any]] = []
        self._incoming: asyncio.Queue[str] = asyncio.Queue()

    async def accept(self) -> None:
        self.accepted = True

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = (code, reason)

    async def send_text(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def receive_text(self) -> str:
        return await self._incoming.get()

    def deliver_client_message(self, message: dict[str, Any]) -> None:
        self._incoming.put_nowait(json.dumps(message))

    def trigger_disconnect(self) -> None:
        # Puts an item that will make receive_text raise WebSocketDisconnect
        # By subclassing receive_text behavior when queue has special token
        self._incoming.put_nowait("__DISCONNECT__")


class DisconnectingWebSocket(MockWebSocket):
    async def receive_text(self) -> str:
        item = await self._incoming.get()
        if item == "__DISCONNECT__":
            raise WebSocketDisconnect(code=1000)
        return item


async def test_ws_market_stream() -> None:
    ws = DisconnectingWebSocket()
    task = asyncio.create_task(ws_market(ws, symbols="BTC,ETH"))
    await asyncio.sleep(0.05)

    assert ws.accepted is True
    assert len(ws.sent) >= 1
    assert ws.sent[0]["type"] == "subscribed"
    assert "BTC" in ws.sent[0]["symbols"]

    # Client sends ping
    ws.deliver_client_message({"action": "ping"})
    await asyncio.sleep(0.05)
    assert any(m.get("type") == "pong" for m in ws.sent)

    # Dynamic subscription to SOL
    ws.deliver_client_message({"action": "subscribe", "symbols": ["SOL"]})
    await asyncio.sleep(0.05)
    assert any(m.get("type") == "subscribed" and "SOL" in m.get("symbols", []) for m in ws.sent)

    # Publish price tick event
    event_bus.publish(Topics.PRICE_TICK, {"symbol": "BTC", "price": 71000.0})
    await asyncio.sleep(0.05)
    event_msgs = [m for m in ws.sent if m.get("type") == "event"]
    assert len(event_msgs) >= 1
    assert event_msgs[-1]["data"]["symbol"] == "BTC"
    assert event_msgs[-1]["data"]["price"] == 71000.0

    # Clean disconnect
    ws.trigger_disconnect()
    await task


async def test_ws_onchain_stream() -> None:
    ws = DisconnectingWebSocket()
    task = asyncio.create_task(ws_onchain(ws, min_usd=1_000_000.0))
    await asyncio.sleep(0.05)
    assert ws.accepted is True

    # Publish transfer below threshold -> filtered out
    event_bus.publish(Topics.WHALE_TRANSFER, {"symbol": "ETH", "amount_usd": 200_000.0})
    await asyncio.sleep(0.05)
    assert not any(m.get("data", {}).get("amount_usd") == 200_000.0 for m in ws.sent)

    # Publish transfer meeting threshold -> delivered
    event_bus.publish(
        Topics.WHALE_TRANSFER,
        {"tx_hash": "0xabc", "symbol": "BTC", "amount_usd": 3_500_000.0, "flow": "exchange_inflow"},
    )
    await asyncio.sleep(0.05)
    delivered = [m for m in ws.sent if m.get("data", {}).get("amount_usd") == 3_500_000.0]
    assert len(delivered) == 1
    assert delivered[0]["data"]["symbol"] == "BTC"

    ws.trigger_disconnect()
    await task


async def test_ws_alerts_unauthenticated_rejected() -> None:
    ws = DisconnectingWebSocket()
    # Connecting without valid token
    await ws_alerts(ws, token=None)
    assert ws.closed is not None
    assert ws.closed[0] == 4401


async def test_ws_alerts_authenticated_delivery(client) -> None:  # type: ignore[no-untyped-def]
    user_data = await register(client)
    token = user_data["tokens"]["access_token"]
    user_id = user_data["user"]["id"]

    ws = DisconnectingWebSocket()
    task = asyncio.create_task(ws_alerts(ws, token=token))
    await asyncio.sleep(0.05)

    assert ws.accepted is True
    assert len(ws.sent) >= 1
    assert ws.sent[0]["type"] == "ready"
    assert ws.sent[0]["user_id"] == user_id

    # Broadcast fraud alert
    event_bus.publish(
        Topics.FRAUD_ALERT,
        {"title": "DEX Liquidity Drain Detected", "severity": "critical", "pair_address": "0xabc"},
    )
    await asyncio.sleep(0.05)
    alerts = [m for m in ws.sent if m.get("topic") == Topics.FRAUD_ALERT]
    assert len(alerts) >= 1
    assert alerts[0]["data"]["title"] == "DEX Liquidity Drain Detected"

    ws.trigger_disconnect()
    await task


async def test_ws_portfolio_auth_and_user_isolation(client) -> None:  # type: ignore[no-untyped-def]
    u1 = await register(client)
    u2 = await register(client)
    token1 = u1["tokens"]["access_token"]
    u1_id = u1["user"]["id"]
    u2_id = u2["user"]["id"]

    ws = DisconnectingWebSocket()
    task = asyncio.create_task(ws_portfolio(ws, token=token1))
    await asyncio.sleep(0.05)

    assert ws.accepted is True
    assert ws.sent[0]["type"] == "ready"
    assert ws.sent[0]["user_id"] == u1_id

    # Order for user 2 -> should NOT be delivered to user 1
    event_bus.publish(Topics.ORDER, {"user_id": u2_id, "order_id": "ord-user2"})
    await asyncio.sleep(0.05)
    assert not any(m.get("data", {}).get("order_id") == "ord-user2" for m in ws.sent)

    # Order for user 1 -> delivered to user 1
    event_bus.publish(Topics.ORDER, {"user_id": u1_id, "order_id": "ord-user1", "status": "filled"})
    await asyncio.sleep(0.05)
    user1_orders = [m for m in ws.sent if m.get("data", {}).get("order_id") == "ord-user1"]
    assert len(user1_orders) == 1

    ws.trigger_disconnect()
    await task


async def test_ws_ingestion_role_enforcement(client, admin_account) -> None:  # type: ignore[no-untyped-def]
    user_data = await register(client)
    user_token = user_data["tokens"]["access_token"]
    admin_token = admin_account["tokens"]["access_token"]

    # Non-admin user gets rejected with 4403
    ws_user = DisconnectingWebSocket()
    await ws_ingestion(ws_user, token=user_token)
    assert ws_user.closed is not None
    assert ws_user.closed[0] == 4403

    # Admin user connects and receives ingestion history
    ws_admin = DisconnectingWebSocket()
    task = asyncio.create_task(ws_ingestion(ws_admin, token=admin_token))
    await asyncio.sleep(0.05)

    assert ws_admin.accepted is True
    assert len(ws_admin.sent) >= 1
    assert ws_admin.sent[0]["type"] == "history"
    assert "lines" in ws_admin.sent[0]

    # Ingestion line published
    event_bus.publish(Topics.INGESTION_LOG, {"source": "binance_ws", "level": "INFO", "message": "Tick received"})
    await asyncio.sleep(0.05)
    logs = [m for m in ws_admin.sent if m.get("topic") == Topics.INGESTION_LOG]
    assert len(logs) >= 1
    assert logs[0]["data"]["source"] == "binance_ws"

    ws_admin.trigger_disconnect()
    await task
