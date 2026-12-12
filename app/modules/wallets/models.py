"""Persistence models for the custodial wallet module.

Money convention
----------------
Amounts are stored as floats rounded to 8 decimals (``round_amount``), matching
the rest of the platform. On-chain signing converts to the asset's smallest unit
(wei / sun) at the last moment, so no float ever reaches the chain. This is a
custodial ledger: balances are authoritative in MongoDB, not on the chain.

One ``WalletAddress`` per (user, chain); one ``WalletAccount`` per
(user, chain, asset). Every balance change also appends a ``WalletTransaction``.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from app.db.models import Document

AMOUNT_DECIMALS = 8
# Anything below this is treated as zero (float dust after subtraction).
AMOUNT_EPSILON = 10**-AMOUNT_DECIMALS


def round_amount(value: float) -> float:
    return round(float(value), AMOUNT_DECIMALS)


class WalletTxType(StrEnum):
    DEPOSIT = "deposit"  # on-chain credit detected by the scanner
    WITHDRAWAL = "withdrawal"  # on-chain debit sent by the platform
    TRADE = "trade"  # settlement of an internal trade
    FEE = "fee"  # platform fee
    ADJUSTMENT = "adjustment"  # manual/admin correction


class WalletTxStatus(StrEnum):
    PENDING = "pending"  # seen, not yet confirmed (awaiting confirmations)
    CONFIRMED = "confirmed"  # settled in the ledger
    FAILED = "failed"
    REVERSED = "reversed"  # a previously confirmed credit was clawed back (reorg)


class Direction(StrEnum):
    CREDIT = "credit"
    DEBIT = "debit"


class WithdrawalStatus(StrEnum):
    PENDING = "pending"  # awaiting admin review; funds locked
    APPROVED = "approved"  # admin approved; not yet broadcast
    REJECTED = "rejected"  # funds unlocked
    BROADCASTING = "broadcasting"  # raw tx submitted, awaiting a hash
    BROADCAST = "broadcast"  # hash returned; awaiting confirmations
    CONFIRMED = "confirmed"  # confirmed on-chain; funds debited
    FAILED = "failed"  # broadcast error; funds unlocked
    CANCELED = "canceled"  # user canceled before approval; funds unlocked


class WalletAddress(Document):
    """A user's deposit address on one chain (derived from the master seed)."""

    user_id: str
    chain: str
    address: str
    derivation_index: int


class WalletAccount(Document):
    """A per-asset balance inside one user's wallet on one chain."""

    user_id: str
    chain: str
    asset: str
    available: float = 0.0
    locked: float = 0.0  # held by pending withdrawals

    @property
    def total(self) -> float:
        return round_amount(self.available + self.locked)


class WalletTransaction(Document):
    user_id: str
    chain: str
    asset: str
    type: WalletTxType
    direction: Direction
    amount: float
    balance_after: float
    status: WalletTxStatus = WalletTxStatus.CONFIRMED
    tx_hash: str | None = None
    from_address: str | None = None
    to_address: str | None = None
    confirmations: int = 0
    block_number: int | None = None
    reference: str | None = None  # order id, withdrawal id, …
    dedupe_key: str | None = None  # unique sparse index → idempotent writes
    note: str | None = None


class WithdrawalRequest(Document):
    user_id: str
    chain: str
    asset: str
    amount: float  # gross amount deducted from ``available``
    fee: float  # platform network fee (kept by the platform)
    to_address: str
    status: WithdrawalStatus = WithdrawalStatus.PENDING
    tx_hash: str | None = None
    admin_id: str | None = None
    admin_note: str | None = None
    decided_at: datetime | None = None
    broadcast_at: datetime | None = None
    confirmed_at: datetime | None = None
    confirmations: int = 0
    error: str | None = None
    client_withdrawal_id: str | None = None

    @property
    def net_amount(self) -> float:
        return round_amount(self.amount - self.fee)


__all__ = [
    "AMOUNT_DECIMALS",
    "AMOUNT_EPSILON",
    "Direction",
    "WalletAccount",
    "WalletAddress",
    "WalletTransaction",
    "WalletTxStatus",
    "WalletTxType",
    "WithdrawalRequest",
    "WithdrawalStatus",
    "round_amount",
]
