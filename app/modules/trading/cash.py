"""Cash backends for the trading engine.

The matching engine only needs three things from a cash account: ``ensure`` a
wallet exists, read the ``balance``, and ``adjust`` it by a delta. Two
implementations satisfy that contract:

* ``PaperCash``  - the simulated paper account (unchanged behaviour).
* ``WalletCash`` - the custodial wallet's quote-asset (USDT) balance, aggregated
                   across every supported network. This is what makes "live"
                   trading settle against the user's own wallet instead of a
                   third-party exchange API key.
"""

from __future__ import annotations

from typing import Protocol

from app.core.config import Settings
from app.modules.trading.repository import PaperAccountRepository
from app.modules.wallets.service import WalletService


class CashAccount(Protocol):
    async def ensure(self, user_id: str) -> None: ...

    async def balance(self, user_id: str) -> float: ...

    async def adjust(
        self,
        user_id: str,
        *,
        cash_delta: float,
        realized_delta: float = 0.0,
        fee_delta: float = 0.0,
        require: bool = True,
        reference: str | None = None,
    ) -> bool: ...


class PaperCash:
    """Simulated quote-currency account (``paper_accounts``)."""

    def __init__(self, accounts: PaperAccountRepository, settings: Settings) -> None:
        self.accounts = accounts
        self.settings = settings

    async def _account(self, user_id: str):  # type: ignore[no-untyped-def]
        return await self.accounts.get_or_create(
            user_id, quote_asset=self.settings.quote_asset, starting_balance=self.settings.paper_starting_balance
        )

    async def ensure(self, user_id: str) -> None:
        await self._account(user_id)

    async def balance(self, user_id: str) -> float:
        return (await self._account(user_id)).cash_balance

    async def adjust(
        self,
        user_id: str,
        *,
        cash_delta: float,
        realized_delta: float = 0.0,
        fee_delta: float = 0.0,
        require: bool = True,
        reference: str | None = None,
    ) -> bool:
        account = await self.accounts.adjust(
            user_id,
            cash_delta=cash_delta,
            realized_delta=realized_delta,
            fee_delta=fee_delta,
            require_cash=require,
        )
        return account is not None


class WalletCash:
    """Custodial wallet quote-asset balance, aggregated across networks."""

    def __init__(self, wallet: WalletService) -> None:
        self.wallet = wallet

    async def ensure(self, user_id: str) -> None:
        return None

    async def balance(self, user_id: str) -> float:
        return await self.wallet.quote_available(user_id)

    async def adjust(
        self,
        user_id: str,
        *,
        cash_delta: float,
        realized_delta: float = 0.0,
        fee_delta: float = 0.0,
        require: bool = True,
        reference: str | None = None,
    ) -> bool:
        if cash_delta < 0:
            prefix = f"trade:{reference}:debit" if reference else None
            return await self.wallet.spend_quote(
                user_id, -cash_delta, reference=reference, dedupe_prefix=prefix
            )
        if cash_delta > 0:
            prefix = f"trade:{reference}:credit" if reference else None
            await self.wallet.receive_quote(
                user_id, cash_delta, reference=reference, dedupe_prefix=prefix
            )
        return True


__all__ = ["CashAccount", "PaperCash", "WalletCash"]
