"""Repositories and atomic balance operations for the custodial wallet.

Balances are moved with compare-and-set writes (filter on the value that was
read), the same pattern the paper-trading account uses, so two concurrent
credits/debits can never both win. Deposits are made idempotent by a unique
sparse index on ``dedupe_key``.
"""

from __future__ import annotations

import math
from typing import Any

from pymongo import ASCENDING, DESCENDING, ReturnDocument
from pymongo.errors import DuplicateKeyError

from app.core.timeutils import utcnow
from app.db.collections import Collections
from app.db.models import to_object_id
from app.db.repository import Repository
from app.modules.wallets.models import (
    Direction,
    WalletAccount,
    WalletAddress,
    WalletTransaction,
    WithdrawalRequest,
    WithdrawalStatus,
    round_amount,
)

CAS_ATTEMPTS = 8


class StaleBalanceError(RuntimeError):
    """A compare-and-set balance update kept losing against concurrent writers."""


def _require_positive(amount: float) -> float:
    if not math.isfinite(amount):
        raise ValueError("Amount must be finite")
    rounded = round_amount(amount)
    if rounded <= 0:
        raise ValueError("Amount must be positive")
    return rounded


class WalletAddressRepository(Repository[WalletAddress]):
    collection_name = Collections.WALLET_ADDRESSES
    model = WalletAddress
    not_found_message = "Wallet address not found"

    async def for_user(self, user_id: str) -> list[WalletAddress]:
        return await self.find({"user_id": user_id}, sort=[("chain", ASCENDING)])

    async def get_for_user(self, user_id: str, chain: str) -> WalletAddress | None:
        return await self.find_one({"user_id": user_id, "chain": chain.lower()})

    async def get_by_address(self, chain: str, address: str) -> WalletAddress | None:
        return await self.find_one({"chain": chain.lower(), "address": address})


class WalletAccountRepository(Repository[WalletAccount]):
    collection_name = Collections.WALLET_ACCOUNTS
    model = WalletAccount
    not_found_message = "Wallet account not found"

    async def for_user(self, user_id: str) -> list[WalletAccount]:
        return await self.find({"user_id": user_id}, sort=[("chain", ASCENDING), ("asset", ASCENDING)])

    async def get_account(self, user_id: str, chain: str, asset: str) -> WalletAccount | None:
        return await self.find_one({"user_id": user_id, "chain": chain.lower(), "asset": asset.upper()})

    async def get_or_create(self, user_id: str, chain: str, asset: str) -> WalletAccount:
        existing = await self.get_account(user_id, chain, asset)
        if existing is not None:
            return existing
        account = WalletAccount(user_id=user_id, chain=chain.lower(), asset=asset.upper())
        try:
            return await self.insert(account)
        except DuplicateKeyError:
            return await self.get_account(user_id, chain, asset)  # type: ignore[return-value]

    async def _apply(self, user_id: str, chain: str, asset: str, mutate: Any) -> WalletAccount | None:
        """CAS loop: ``mutate`` receives ``(available, locked)`` and returns the new pair, or ``None`` to abort."""
        key = {"user_id": user_id, "chain": chain.lower(), "asset": asset.upper()}
        for _ in range(CAS_ATTEMPTS):
            account = await self.get_account(user_id, chain, asset)
            if account is None:
                account = await self.get_or_create(user_id, chain, asset)
            result = mutate(account.available, account.locked)
            if result is None:
                return None
            available, locked = (round_amount(result[0]), round_amount(result[1]))
            raw = await self.col.find_one_and_update(
                {**key, "available": account.available, "locked": account.locked},
                {"$set": {"available": available, "locked": locked, "updated_at": utcnow()}},
                return_document=ReturnDocument.AFTER,
            )
            if raw:
                return self._parse(raw)
        raise StaleBalanceError(f"Wallet {chain}/{asset} for user {user_id} is being updated concurrently")

    async def credit(self, user_id: str, chain: str, asset: str, amount: float) -> WalletAccount:
        amount = _require_positive(amount)

        def mutate(available: float, locked: float) -> tuple[float, float]:
            return available + amount, locked

        account = await self._apply(user_id, chain, asset, mutate)
        if account is None:  # pragma: no cover - credit never aborts
            raise StaleBalanceError("Credit failed")
        return account

    async def debit(self, user_id: str, chain: str, asset: str, amount: float) -> WalletAccount | None:
        """Deduct from available; ``None`` when the balance is insufficient."""
        amount = _require_positive(amount)

        def mutate(available: float, locked: float) -> tuple[float, float] | None:
            if available + 1e-12 < amount:
                return None
            return available - amount, locked

        return await self._apply(user_id, chain, asset, mutate)

    async def lock(self, user_id: str, chain: str, asset: str, amount: float) -> WalletAccount | None:
        """Move ``amount`` from available to locked (reserve for a withdrawal)."""
        amount = _require_positive(amount)

        def mutate(available: float, locked: float) -> tuple[float, float] | None:
            if available + 1e-12 < amount:
                return None
            return available - amount, locked + amount

        return await self._apply(user_id, chain, asset, mutate)

    async def unlock(self, user_id: str, chain: str, asset: str, amount: float) -> WalletAccount | None:
        """Return locked funds to available (rejected/failed/canceled withdrawal)."""
        amount = _require_positive(amount)

        def mutate(available: float, locked: float) -> tuple[float, float] | None:
            if locked + 1e-12 < amount:
                return None
            return available + amount, locked - amount

        return await self._apply(user_id, chain, asset, mutate)

    async def release(self, user_id: str, chain: str, asset: str, amount: float) -> WalletAccount | None:
        """Spend locked funds for good (confirmed withdrawal)."""
        amount = _require_positive(amount)

        def mutate(available: float, locked: float) -> tuple[float, float] | None:
            if locked + 1e-12 < amount:
                return None
            return available, locked - amount

        return await self._apply(user_id, chain, asset, mutate)


class WalletTransactionRepository(Repository[WalletTransaction]):
    collection_name = Collections.WALLET_TRANSACTIONS
    model = WalletTransaction
    not_found_message = "Wallet transaction not found"

    async def exists_dedupe(self, dedupe_key: str) -> bool:
        return await self.exists({"dedupe_key": dedupe_key})

    async def insert_idempotent(self, tx: WalletTransaction) -> WalletTransaction | None:
        """Insert unless ``dedupe_key`` already exists; ``None`` means a duplicate."""
        try:
            return await self.insert(tx)
        except DuplicateKeyError:
            return None


class WithdrawalRepository(Repository[WithdrawalRequest]):
    collection_name = Collections.WITHDRAWAL_REQUESTS
    model = WithdrawalRequest
    not_found_message = "Withdrawal request not found"

    async def get_for_user(self, user_id: str, withdrawal_id: str) -> WithdrawalRequest | None:
        return await self.find_one({"_id": to_object_id(withdrawal_id), "user_id": user_id})

    async def for_user(self, user_id: str, params: Any) -> tuple[list[WithdrawalRequest], int]:
        query = {"user_id": user_id}
        return await self.paginate(query, params, sort=[("created_at", DESCENDING)])

    async def pending_review(self, params: Any) -> tuple[list[WithdrawalRequest], int]:
        query = {"status": str(WithdrawalStatus.PENDING)}
        return await self.paginate(query, params, sort=[("created_at", ASCENDING)])

    async def awaiting_confirmation(self) -> list[WithdrawalRequest]:
        return await self.find(
            {"status": {"$in": [str(WithdrawalStatus.BROADCAST), str(WithdrawalStatus.BROADCASTING)]}}
        )

    async def transition(
        self,
        withdrawal_id: str,
        *,
        from_statuses: set[WithdrawalStatus],
        to_status: WithdrawalStatus,
        fields: dict[str, Any] | None = None,
    ) -> WithdrawalRequest | None:
        raw = await self.col.find_one_and_update(
            {"_id": to_object_id(withdrawal_id), "status": {"$in": [str(s) for s in from_statuses]}},
            {"$set": {"status": str(to_status), "updated_at": utcnow(), **(fields or {})}},
            return_document=ReturnDocument.AFTER,
        )
        return self._parse(raw) if raw else None


__all__ = [
    "CAS_ATTEMPTS",
    "Direction",
    "StaleBalanceError",
    "WalletAccountRepository",
    "WalletAddressRepository",
    "WalletTransactionRepository",
    "WithdrawalRepository",
]
