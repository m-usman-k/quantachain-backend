"""Custodial wallet endpoints (``/wallets``). Users see only their own wallets."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, status

from app.api.deps import DB, AdminUser, CurrentUser, SettingsDep
from app.core.pagination import Page, Pagination
from app.core.rate_limit import rate_limited
from app.modules.wallets.models import WithdrawalStatus
from app.modules.wallets.schemas import (
    DepositAddressOut,
    HotWalletOut,
    WalletNetworkOut,
    WalletOut,
    WalletSummaryOut,
    WalletTransactionOut,
    WithdrawalCreate,
    WithdrawalDecision,
    WithdrawalOut,
)
from app.modules.wallets.service import WalletService

router = APIRouter(prefix="/wallets", tags=["wallets"])


def get_wallet_service(db: DB, settings: SettingsDep) -> WalletService:
    return WalletService(db, settings)


Service = Annotated[WalletService, Depends(get_wallet_service)]
withdrawal_limiter = rate_limited(20)


@router.get("", response_model=list[WalletOut], summary="My wallets (balances per network and asset)")
async def list_wallets(user: CurrentUser, service: Service) -> list[WalletOut]:
    return await service.wallets(user)


@router.get("/summary", response_model=WalletSummaryOut)
async def wallet_summary(user: CurrentUser, service: Service) -> WalletSummaryOut:
    return await service.summary(user)


@router.get("/networks", response_model=list[WalletNetworkOut], summary="Supported networks and assets")
async def networks(_: CurrentUser, service: Service) -> list[WalletNetworkOut]:
    return service.networks()


@router.get("/transactions", response_model=Page[WalletTransactionOut], summary="Wallet ledger, newest first")
async def transactions(
    user: CurrentUser,
    service: Service,
    page: Pagination,
    chain: Annotated[str | None, Query()] = None,
    asset: Annotated[str | None, Query()] = None,
) -> Page[WalletTransactionOut]:
    items, total = await service.transactions(user, page, chain=chain, asset=asset)
    return Page.build([WalletTransactionOut.from_model(tx) for tx in items], total, page)


@router.get(
    "/{chain}/address",
    response_model=DepositAddressOut,
    summary="My deposit address on a network (receives its native coin and listed tokens)",
)
async def deposit_address(chain: str, user: CurrentUser, service: Service) -> DepositAddressOut:
    return await service.deposit_address(user, chain)


# ------------------------------------------------------------ withdrawals
@router.post(
    "/withdrawals",
    response_model=WithdrawalOut,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(withdrawal_limiter)],
    summary="Request an on-chain withdrawal (funds are locked until approved)",
)
async def request_withdrawal(payload: WithdrawalCreate, user: CurrentUser, service: Service) -> WithdrawalOut:
    return WithdrawalOut.from_model(await service.request_withdrawal(user, payload))


@router.get("/withdrawals", response_model=Page[WithdrawalOut])
async def list_withdrawals(user: CurrentUser, service: Service, page: Pagination) -> Page[WithdrawalOut]:
    items, total = await service.list_withdrawals(user, page)
    return Page.build([WithdrawalOut.from_model(w) for w in items], total, page)


@router.delete("/withdrawals/{withdrawal_id}", response_model=WithdrawalOut, summary="Cancel a pending withdrawal")
async def cancel_withdrawal(withdrawal_id: str, user: CurrentUser, service: Service) -> WithdrawalOut:
    return WithdrawalOut.from_model(await service.cancel_withdrawal(user, withdrawal_id))


# ---------------------------------------------------------------- admin
@router.get(
    "/admin/withdrawals",
    response_model=Page[WithdrawalOut],
    summary="Withdrawals awaiting review (admin)",
)
async def admin_withdrawals(
    _: AdminUser,
    service: Service,
    page: Pagination,
    status_filter: Annotated[WithdrawalStatus | None, Query(alias="status")] = WithdrawalStatus.PENDING,
) -> Page[WithdrawalOut]:
    items, total = await service.admin_withdrawals(page, status_filter)
    return Page.build([WithdrawalOut.from_model(w) for w in items], total, page)


@router.get(
    "/admin/hot-wallets",
    response_model=list[HotWalletOut],
    summary="Hot-wallet native gas balances (admin)",
)
async def hot_wallets(_: AdminUser, service: Service) -> list[HotWalletOut]:
    return [HotWalletOut(**row) for row in await service.hot_wallet_status()]


@router.post("/admin/scan", summary="Run the deposit scanner now (admin)")
async def scan_now(_: AdminUser, service: Service) -> dict[str, Any]:
    return await service.scan()


@router.post("/admin/sweep", summary="Run the deposit sweeper now (admin)")
async def sweep_now(_: AdminUser, service: Service) -> dict[str, Any]:
    return await service.sweep()


@router.post(
    "/admin/withdrawals/{withdrawal_id}/decision",
    response_model=WithdrawalOut,
    summary="Approve (broadcasts on-chain) or reject a withdrawal (admin)",
)
async def decide_withdrawal(
    withdrawal_id: str, payload: WithdrawalDecision, admin: AdminUser, service: Service
) -> WithdrawalOut:
    result = await service.decide_withdrawal(admin, withdrawal_id, approve=payload.approve, note=payload.note)
    return WithdrawalOut.from_model(result)


@router.post(
    "/admin/withdrawals/{withdrawal_id}/mark-sent",
    response_model=WithdrawalOut,
    summary="Attach an externally-broadcast tx hash (non-EVM networks) (admin)",
)
async def mark_sent(
    withdrawal_id: str, admin: AdminUser, service: Service, tx_hash: Annotated[str, Query()]
) -> WithdrawalOut:
    return WithdrawalOut.from_model(await service.mark_sent(admin, withdrawal_id, tx_hash))
