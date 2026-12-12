"""Comprehensive audit tests for the coin / wallet / trading ledger system (Tasks 1 & 2)."""

from __future__ import annotations

import asyncio
import math

import pytest
from conftest import API, bearer, register

from app.core.config import get_settings
from app.modules.auth.models import KycStatus
from app.modules.auth.repository import UserRepository
from app.modules.market.repository import AssetStatsRepository
from app.modules.wallets.models import Direction, WalletTxStatus, WithdrawalStatus
from app.modules.wallets.repository import WalletAccountRepository
from app.modules.wallets.service import WalletService

DEST_EVM = "0x3535353535353535353535353535353535353535"


async def _make_kyc_approved(db, user_id: str) -> None:  # type: ignore[no-untyped-def]
    await UserRepository(db).update(user_id, {"kyc_status": str(KycStatus.APPROVED)})


async def test_wallet_repo_rejects_zero_negative_and_nonfinite_amounts(db) -> None:  # type: ignore[no-untyped-def]
    repo = WalletAccountRepository(db)
    uid = "edge-user-1"
    await repo.credit(uid, "ethereum", "USDT", 100.0)
    for bad in (0.0, -10.0, -0.00000001, float("nan"), float("inf"), float("-inf")):
        for fn in (repo.credit, repo.debit, repo.lock, repo.unlock, repo.release):
            with pytest.raises(ValueError):
                await fn(uid, "ethereum", "USDT", bad)
    acct = await repo.get_account(uid, "ethereum", "USDT")
    assert acct is not None and acct.available == 100.0 and acct.locked == 0.0


async def test_concurrent_debits_never_overdraw(db) -> None:  # type: ignore[no-untyped-def]
    repo = WalletAccountRepository(db)
    uid = "race-user-1"
    await repo.credit(uid, "ethereum", "USDT", 100.0)

    results = await asyncio.gather(
        *(repo.debit(uid, "ethereum", "USDT", 60.0) for _ in range(5)),
        return_exceptions=True,
    )
    successes = [r for r in results if r is not None and not isinstance(r, Exception)]
    assert len(successes) == 1
    acct = await repo.get_account(uid, "ethereum", "USDT")
    assert acct is not None and acct.available == 40.0 and acct.locked == 0.0


async def test_withdrawal_kyc_gate_idempotency_and_overflow(client, db) -> None:  # type: ignore[no-untyped-def]
    reg = await register(client)
    uid = reg["user"]["id"]
    headers = bearer(reg["tokens"])
    service = WalletService(db, get_settings())
    await service.credit(uid, "ethereum", "USDT", 500.0, dedupe_key="audit:dep:1")

    # Unverified user is blocked from withdrawing (403).
    blocked = await client.post(
        f"{API}/wallets/withdrawals",
        json={"chain": "ethereum", "asset": "USDT", "amount": 25.0, "to_address": DEST_EVM},
        headers=headers,
    )
    assert blocked.status_code == 403

    await _make_kyc_approved(db, uid)

    # Zero, negative, and overflow amounts fail schema validation (422).
    for bad_amt in (0, -5, 1e13):
        resp = await client.post(
            f"{API}/wallets/withdrawals",
            json={"chain": "ethereum", "asset": "USDT", "amount": bad_amt, "to_address": DEST_EVM},
            headers=headers,
        )
        assert resp.status_code == 422

    # Idempotency: duplicate client_withdrawal_id returns 409 without double-locking.
    idem_key = "wd-idem-key-0001"
    ok = await client.post(
        f"{API}/wallets/withdrawals",
        json={
            "chain": "ethereum",
            "asset": "USDT",
            "amount": 100.0,
            "to_address": DEST_EVM,
            "client_withdrawal_id": idem_key,
        },
        headers=headers,
    )
    assert ok.status_code == 201, ok.text
    dup = await client.post(
        f"{API}/wallets/withdrawals",
        json={
            "chain": "ethereum",
            "asset": "USDT",
            "amount": 100.0,
            "to_address": DEST_EVM,
            "client_withdrawal_id": idem_key,
        },
        headers=headers,
    )
    assert dup.status_code == 409
    acct = await service.balance(uid, "ethereum", "USDT")
    assert acct is not None and acct.available == 400.0 and acct.locked == 100.0


async def test_authorization_isolation_across_users(client, db) -> None:  # type: ignore[no-untyped-def]
    u1 = await register(client)
    u2 = await register(client)
    await _make_kyc_approved(db, u1["user"]["id"])
    await _make_kyc_approved(db, u2["user"]["id"])

    service = WalletService(db, get_settings())
    await service.credit(u1["user"]["id"], "ethereum", "USDT", 200.0, dedupe_key="iso:dep:1")
    w = await client.post(
        f"{API}/wallets/withdrawals",
        json={"chain": "ethereum", "asset": "USDT", "amount": 50.0, "to_address": DEST_EVM},
        headers=bearer(u1["tokens"]),
    )
    assert w.status_code == 201
    wid = w.json()["id"]

    # User 2 cannot cancel user 1's withdrawal or access admin withdrawal endpoints.
    cancel_other = await client.delete(f"{API}/wallets/withdrawals/{wid}", headers=bearer(u2["tokens"]))
    assert cancel_other.status_code == 404
    admin_list = await client.get(f"{API}/wallets/admin/withdrawals", headers=bearer(u2["tokens"]))
    assert admin_list.status_code == 403


async def test_broadcast_failure_unlocks_once(db, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    service = WalletService(db, get_settings())
    uid = "broadcast-fail-user"
    await service.credit(uid, "ethereum", "USDT", 100.0, dedupe_key="bf:dep:1")
    await service.accounts.lock(uid, "ethereum", "USDT", 40.0)
    from app.modules.wallets.models import WithdrawalRequest

    req = await service.withdrawals.insert(
        WithdrawalRequest(
            user_id=uid,
            chain="ethereum",
            asset="USDT",
            amount=40.0,
            fee=0.0,
            to_address=DEST_EVM,
            status=WithdrawalStatus.APPROVED,
        )
    )

    async def boom(*_a, **_kw):  # type: ignore[no-untyped-def]
        raise RuntimeError("RPC timeout")

    monkeypatch.setattr(service, "_broadcast_evm", boom)
    res1 = await service.broadcast(req)
    assert res1.status == WithdrawalStatus.FAILED
    # Second call on already-failed request must NOT unlock a second time.
    res2 = await service.broadcast(res1)
    assert res2.status == WithdrawalStatus.FAILED
    acct = await service.balance(uid, "ethereum", "USDT")
    assert acct is not None and acct.available == 100.0 and acct.locked == 0.0


async def test_e2e_kyc_wallet_live_trade_and_reconciliation(client, db, admin_account) -> None:  # type: ignore[no-untyped-def]
    await AssetStatsRepository(db).set_price("BTC", 50_000.0, source="test")
    reg = await register(client)
    uid = reg["user"]["id"]
    u_headers = bearer(reg["tokens"])
    a_headers = admin_account["headers"]

    # 1. Live order blocked before KYC.
    pre_kyc = await client.post(
        f"{API}/trading/orders",
        json={"symbol": "BTC", "side": "buy", "type": "market", "quantity": 0.01, "mode": "live"},
        headers=u_headers,
    )
    assert pre_kyc.status_code == 403

    # 2. Submit KYC and approve as admin.
    sub = await client.post(
        f"{API}/auth/kyc/submit",
        json={
            "legal_full_name": "Test Trader",
            "date_of_birth": "1995-05-01",
            "nationality": "US",
            "country_of_residence": "US",
            "address_line": "100 Main St",
            "city": "Austin",
            "postal_code": "78701",
            "id_type": "passport",
            "id_number": "P12345678",
            "id_front_data": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB",
            "selfie_data": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB",
            "source_of_funds": "Salary / Employment",
        },
        headers=u_headers,
    )
    assert sub.status_code == 201, sub.text
    rev = await client.post(
        f"{API}/admin/kyc/{sub.json()['id']}/review",
        json={"decision": "approved", "review_notes": "Verified"},
        headers=a_headers,
    )
    assert rev.status_code == 200 and rev.json()["status"] == "approved"

    # 3. Deposit 2,000 USDT and execute live buy + sell.
    service = WalletService(db, get_settings())
    await service.credit(uid, "ethereum", "USDT", 2000.0, dedupe_key="e2e:dep:1")
    buy = await client.post(
        f"{API}/trading/orders",
        json={
            "symbol": "BTC",
            "side": "buy",
            "type": "market",
            "quantity": 0.01,
            "mode": "live",
            "client_order_id": "e2e-live-buy-01",
        },
        headers=u_headers,
    )
    assert buy.status_code == 201 and buy.json()["status"] == "filled"

    # Duplicate client_order_id returns 409.
    dup_buy = await client.post(
        f"{API}/trading/orders",
        json={
            "symbol": "BTC",
            "side": "buy",
            "type": "market",
            "quantity": 0.01,
            "mode": "live",
            "client_order_id": "e2e-live-buy-01",
        },
        headers=u_headers,
    )
    assert dup_buy.status_code == 409

    sell = await client.post(
        f"{API}/trading/orders",
        json={"symbol": "BTC", "side": "sell", "type": "market", "quantity": 0.01, "mode": "live"},
        headers=u_headers,
    )
    assert sell.status_code == 201 and sell.json()["status"] == "filled"

    # 4. Reconcile wallet ledger vs account available balance.
    txs, _ = await service.transactions(
        await UserRepository(db).get_or_raise(uid),
        type("P", (), {"limit": 50, "offset": 0})(),
    )
    ledger_sum = sum(
        tx.amount if tx.direction == Direction.CREDIT else -tx.amount
        for tx in txs
        if tx.status == WalletTxStatus.CONFIRMED
    )
    avail = await service.quote_available(uid)
    assert math.isclose(avail, ledger_sum, abs_tol=1e-6)
