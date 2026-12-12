"""Module 3 tests - On-Chain Intelligence Engine, whale transfers, wallet profiling, and cluster graphs."""

from __future__ import annotations

import pytest
from conftest import API, bearer, register

from app.core.timeutils import utcnow
from app.modules.onchain.models import (
    ConfirmationStatus,
    TransferFlow,
    TransferRisk,
    WhaleTransfer,
)
from app.modules.onchain.service import OnchainService


@pytest.fixture
async def user_client(client):  # type: ignore[no-untyped-def]
    data = await register(client)
    return {"headers": bearer(data["tokens"]), "user": data["user"]}


async def test_transfer_classification(db) -> None:
    service = OnchainService(db)
    binance = "0x28c6c06298d514db089934071355e5743bf21d60"
    user_wallet = "0x0000000000000000000000000000000000000001"

    # Wallet -> Binance = EXCHANGE_INFLOW
    flow, _risk, f_lbl, t_lbl = await service.classify_transfer(user_wallet, binance, 2_000_000.0)
    assert flow == TransferFlow.EXCHANGE_INFLOW
    assert t_lbl == "Binance 14"

    # Binance -> Wallet = EXCHANGE_OUTFLOW
    flow, _risk, f_lbl, t_lbl = await service.classify_transfer(binance, user_wallet, 2_000_000.0)
    assert flow == TransferFlow.EXCHANGE_OUTFLOW
    assert f_lbl == "Binance 14"

    # Wallet -> Wallet = WALLET_TO_WALLET
    user2 = "0x0000000000000000000000000000000000000002"
    flow, _risk, f_lbl, t_lbl = await service.classify_transfer(user_wallet, user2, 500_000.0)
    assert flow == TransferFlow.WALLET_TO_WALLET


async def test_record_and_list_whale_transfers(client, db, user_client) -> None:
    service = OnchainService(db)
    w1 = "0x1111111111111111111111111111111111111111"
    w2 = "0x2222222222222222222222222222222222222222"

    t = WhaleTransfer(
        tx_hash="0xabcdef1234567890abcdef1234567890abcdef1234567890abcdef1234567890",
        log_index=0,
        chain="eth",
        block_number=19_000_000,
        block_time=utcnow(),
        symbol="ETH",
        amount=500.0,
        amount_usd=1_500_000.0,
        from_address=w1,
        to_address=w2,
        flow=TransferFlow.WALLET_TO_WALLET,
        risk_level=TransferRisk.LOW,
        confirmation_status=ConfirmationStatus.CONFIRMED,
    )
    saved = await service.record_transfer(t)
    assert saved is not None

    # Query via API
    resp = await client.get(f"{API}/onchain/transfers?symbol=ETH", headers=user_client["headers"])
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["total"] >= 1
    assert data["items"][0]["symbol"] == "ETH"
    assert data["items"][0]["amount"] == 500.0


async def test_wallet_profile_and_graph(client, db, user_client) -> None:
    service = OnchainService(db)
    target = "0x3333333333333333333333333333333333333333"

    # Insert a transfer involving target
    t = WhaleTransfer(
        tx_hash="0x1111111111111111111111111111111111111111111111111111111111111111",
        log_index=0,
        chain="eth",
        block_number=19_000_001,
        block_time=utcnow(),
        symbol="USDT",
        amount=2_000_000.0,
        amount_usd=2_000_000.0,
        from_address=target,
        to_address="0x28c6c06298d514db089934071355e5743bf21d60",
        flow=TransferFlow.EXCHANGE_INFLOW,
        risk_level=TransferRisk.LOW,
        confirmation_status=ConfirmationStatus.CONFIRMED,
    )
    await service.record_transfer(t)

    # Test profile API
    resp = await client.get(f"{API}/onchain/wallets/{target}", headers=user_client["headers"])
    assert resp.status_code == 200, resp.text
    profile = resp.json()
    assert profile["address"] == target.lower()
    assert len(profile["recent_transfers"]) >= 1

    # Test graph API (FE-4)
    resp_g = await client.get(f"{API}/onchain/wallets/{target}/graph", headers=user_client["headers"])
    assert resp_g.status_code == 200, resp_g.text
    graph = resp_g.json()
    assert len(graph["nodes"]) >= 2
    assert len(graph["edges"]) >= 1
    assert graph["center_address"] == target.lower()


async def test_netflow_aggregation(client, db, user_client) -> None:
    service = OnchainService(db)
    # Add inflow and outflow
    t_in = WhaleTransfer(
        tx_hash="0x2222222222222222222222222222222222222222222222222222222222222222",
        log_index=0,
        chain="eth",
        block_number=19_000_002,
        block_time=utcnow(),
        symbol="BTC",
        amount=100.0,
        amount_usd=6_000_000.0,
        from_address="0x4444444444444444444444444444444444444444",
        to_address="0x28c6c06298d514db089934071355e5743bf21d60",
        flow=TransferFlow.EXCHANGE_INFLOW,
        risk_level=TransferRisk.LOW,
        confirmation_status=ConfirmationStatus.CONFIRMED,
    )
    await service.record_transfer(t_in)

    resp = await client.get(f"{API}/onchain/netflow/BTC", headers=user_client["headers"])
    assert resp.status_code == 200, resp.text
    net = resp.json()
    assert net["symbol"] == "BTC"
    assert net["inflow_usd"] >= 6_000_000.0


async def test_investigation_endpoint(client, db, user_client) -> None:
    target = "0x5555555555555555555555555555555555555555"
    resp = await client.post(
        f"{API}/onchain/investigate",
        json={"address": target},
        headers=user_client["headers"],
    )
    assert resp.status_code == 200, resp.text
    inv = resp.json()
    assert inv["entity_type"] == "wallet"
    assert inv["query"] == target.lower()


async def test_invalid_address_and_tx_hash_validations(client, user_client) -> None:
    # Invalid wallet address
    resp = await client.get(f"{API}/onchain/wallets/not-an-address", headers=user_client["headers"])
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "validation_failed"

    # Invalid graph address
    resp_g = await client.get(f"{API}/onchain/wallets/0xinvalid/graph", headers=user_client["headers"])
    assert resp_g.status_code == 422

    # Invalid tx hash in investigation
    resp_tx = await client.post(
        f"{API}/onchain/investigate",
        json={"tx_hash": "0x123"},
        headers=user_client["headers"],
    )
    assert resp_tx.status_code == 422

    # Neither address nor tx_hash provided
    resp_empty = await client.post(
        f"{API}/onchain/investigate",
        json={},
        headers=user_client["headers"],
    )
    assert resp_empty.status_code == 422


async def test_exchange_internal_flow_and_aml_risk(db) -> None:
    from app.modules.fraud.models import BlacklistEntry, BlacklistStatus
    from app.modules.fraud.repository import BlacklistRepository

    service = OnchainService(db)
    binance = "0x28c6c06298d514db089934071355e5743bf21d60"
    binance_hot = "0x21a31ee1afc51d94c2efccaa2092ad1028285549"

    # Exchange to Exchange -> EXCHANGE_INTERNAL
    flow, _risk, f_lbl, t_lbl = await service.classify_transfer(binance, binance_hot, 1_000_000.0)
    assert flow == TransferFlow.EXCHANGE_INTERNAL
    assert f_lbl == "Binance 14"
    assert t_lbl == "Binance Hot Wallet"

    # AML Blacklisted wallet elevates risk to SUSPICIOUS
    bl_repo = BlacklistRepository(db)
    bad_wallet = "0x777777777777777777777777777777777777777a"
    await bl_repo.insert(
        BlacklistEntry(
            address=bad_wallet,
            chain="eth",
            risk_score=99,
            reason="Sanctioned address",
            status=BlacklistStatus.BLOCKED,
        )
    )
    normal_wallet = "0x666666666666666666666666666666666666666a"
    _flow, risk_bad, _, _ = await service.classify_transfer(bad_wallet, normal_wallet, 50_000.0)
    assert risk_bad == TransferRisk.SUSPICIOUS


async def test_transfer_deduplication(db) -> None:
    service = OnchainService(db)
    t = WhaleTransfer(
        tx_hash="0x9999999999999999999999999999999999999999999999999999999999999999",
        log_index=0,
        chain="eth",
        block_number=19_500_000,
        block_time=utcnow(),
        symbol="ETH",
        amount=1000.0,
        amount_usd=3_000_000.0,
        from_address="0x1111111111111111111111111111111111111111",
        to_address="0x2222222222222222222222222222222222222222",
        flow=TransferFlow.WALLET_TO_WALLET,
        risk_level=TransferRisk.LOW,
        confirmation_status=ConfirmationStatus.CONFIRMED,
    )
    first = await service.record_transfer(t)
    assert first is not None
    # Duplicate insert should return None
    second = await service.record_transfer(t)
    assert second is None
