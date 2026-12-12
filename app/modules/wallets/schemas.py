"""API schemas for the custodial wallet module.

Secrets and derivation indexes never appear here. Amounts are human floats
(8 dp) in the asset's own units.
"""

from __future__ import annotations

import math
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.modules.wallets.models import (
    Direction,
    WalletAccount,
    WalletTransaction,
    WalletTxStatus,
    WalletTxType,
    WithdrawalRequest,
    WithdrawalStatus,
)


class WalletAssetOut(BaseModel):
    symbol: str
    contract: str | None = None
    decimals: int


class WalletNetworkOut(BaseModel):
    key: str
    name: str
    kind: str
    native_symbol: str
    confirmations: int
    explorer: str
    assets: list[WalletAssetOut]


class WalletOut(BaseModel):
    chain: str
    chain_name: str
    asset: str
    available: float
    locked: float
    total: float
    address: str | None = None

    @classmethod
    def from_model(cls, account: WalletAccount, *, chain_name: str, address: str | None) -> WalletOut:
        return cls(
            chain=account.chain,
            chain_name=chain_name,
            asset=account.asset,
            available=account.available,
            locked=account.locked,
            total=account.total,
            address=address,
        )


class DepositAddressOut(BaseModel):
    chain: str
    chain_name: str
    kind: str
    address: str
    native_symbol: str
    explorer: str
    assets: list[WalletAssetOut]


class WalletTransactionOut(BaseModel):
    id: str
    chain: str
    asset: str
    type: WalletTxType
    direction: Direction
    amount: float
    balance_after: float
    status: WalletTxStatus
    tx_hash: str | None = None
    from_address: str | None = None
    to_address: str | None = None
    confirmations: int
    block_number: int | None = None
    reference: str | None = None
    note: str | None = None
    created_at: datetime

    @classmethod
    def from_model(cls, tx: WalletTransaction) -> WalletTransactionOut:
        return cls(
            id=tx.id or "",
            chain=tx.chain,
            asset=tx.asset,
            type=tx.type,
            direction=tx.direction,
            amount=tx.amount,
            balance_after=tx.balance_after,
            status=tx.status,
            tx_hash=tx.tx_hash,
            from_address=tx.from_address,
            to_address=tx.to_address,
            confirmations=tx.confirmations,
            block_number=tx.block_number,
            reference=tx.reference,
            note=tx.note,
            created_at=tx.created_at,
        )


class WithdrawalCreate(BaseModel):
    chain: str = Field(min_length=2, max_length=32)
    asset: str = Field(min_length=1, max_length=12)
    amount: float = Field(gt=0, le=1e12)
    to_address: str = Field(min_length=8, max_length=128)
    client_withdrawal_id: str | None = Field(
        default=None,
        min_length=8,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="Optional idempotency key; repeated id returns 409",
    )

    @field_validator("amount", mode="after")
    @classmethod
    def _finite_amount(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Withdrawal amount must be a finite positive number")
        return value

    @field_validator("chain", mode="after")
    @classmethod
    def _chain(cls, value: str) -> str:
        return value.lower().strip()

    @field_validator("asset", mode="after")
    @classmethod
    def _asset(cls, value: str) -> str:
        return value.upper().strip()

    @field_validator("to_address", mode="after")
    @classmethod
    def _address(cls, value: str) -> str:
        return value.strip()


class WithdrawalOut(BaseModel):
    id: str
    user_id: str
    chain: str
    asset: str
    amount: float
    fee: float
    net_amount: float
    to_address: str
    status: WithdrawalStatus
    tx_hash: str | None = None
    admin_note: str | None = None
    error: str | None = None
    created_at: datetime
    decided_at: datetime | None = None
    broadcast_at: datetime | None = None
    confirmed_at: datetime | None = None

    @classmethod
    def from_model(cls, w: WithdrawalRequest) -> WithdrawalOut:
        return cls(
            id=w.id or "",
            user_id=w.user_id,
            chain=w.chain,
            asset=w.asset,
            amount=w.amount,
            fee=w.fee,
            net_amount=w.net_amount,
            to_address=w.to_address,
            status=w.status,
            tx_hash=w.tx_hash,
            admin_note=w.admin_note,
            error=w.error,
            created_at=w.created_at,
            decided_at=w.decided_at,
            broadcast_at=w.broadcast_at,
            confirmed_at=w.confirmed_at,
        )


class WithdrawalDecision(BaseModel):
    approve: bool
    note: str | None = Field(default=None, max_length=300)


class WalletSummaryOut(BaseModel):
    enabled: bool
    total_assets: int
    pending_withdrawals: int
    networks: int
    updated_at: datetime


class HotWalletOut(BaseModel):
    chain: str
    chain_name: str
    asset: str
    address: str
    balance: float
    min_balance: float
    low: bool


__all__ = [
    "DepositAddressOut",
    "WalletAssetOut",
    "WalletNetworkOut",
    "WalletOut",
    "WalletSummaryOut",
    "WalletTransactionOut",
    "WithdrawalCreate",
    "WithdrawalDecision",
    "WithdrawalOut",
]
