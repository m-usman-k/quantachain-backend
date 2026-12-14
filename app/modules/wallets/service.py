"""Custodial wallet service: addresses, balances, deposits and withdrawals.

Everything a user can do to their wallet goes through here. The three
invariants that keep the money honest:

1. **Idempotency** - every ledger write carries a ``dedupe_key`` backed by a
   unique index, so a deposit seen twice (or a retried job) credits once.
2. **Atomic balances** - credits/debits/locks are compare-and-set writes; a
   balance can never be spent twice or go negative.
3. **No keys at rest** - deposit addresses are derived from the environment
   master seed; private keys exist only in memory while a withdrawal is signed.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any

import structlog
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AppError,
    ConflictError,
    FeatureDisabledError,
    ForbiddenError,
    NotFoundError,
    ValidationFailedError,
)
from app.core.pagination import PageParams
from app.core.timeutils import utcnow
from app.integrations.evm import is_address
from app.modules.auth.models import KycStatus, User
from app.modules.wallets import btc, evm_tx, hd, solana
from app.modules.wallets.chains import ChainDef, enabled_chains, get_chain, require_chain, rpc_url
from app.modules.wallets.explorers import build_explorer, from_base_units
from app.modules.wallets.models import (
    Direction,
    WalletAccount,
    WalletAddress,
    WalletTransaction,
    WalletTxStatus,
    WalletTxType,
    WithdrawalRequest,
    WithdrawalStatus,
    round_amount,
)
from app.modules.wallets.repository import (
    WalletAccountRepository,
    WalletAddressRepository,
    WalletTransactionRepository,
    WithdrawalRepository,
)
from app.modules.wallets.rpc import EvmRpc
from app.modules.wallets.schemas import (
    DepositAddressOut,
    WalletAssetOut,
    WalletNetworkOut,
    WalletOut,
    WalletSummaryOut,
    WithdrawalCreate,
)
from app.modules.wallets.tron import TronClient, sign_transaction

logger = structlog.get_logger(__name__)

INDEX_SPACE = 2**31 - 1
ERC20_GAS_LIMIT = 100_000
NATIVE_GAS_LIMIT = 21_000


def index_for_user(user_id: str) -> int:
    """Stable 31-bit BIP44 index derived from the user id (unique per user)."""
    digest = hashlib.sha256(user_id.encode()).digest()
    return int.from_bytes(digest[:4], "big") % INDEX_SPACE


def validate_destination(chain: ChainDef, address: str) -> str:
    """Validate and normalise a withdrawal destination address for ``chain``."""
    address = address.strip()
    if chain.kind == "evm":
        if not is_address(address):
            raise ValidationFailedError("Enter a valid 0x… destination address")
        return hd.checksum_address(address)
    if chain.kind == "tron":
        if not hd.is_valid_tron_address(address):
            raise ValidationFailedError("Enter a valid TRON (T…) destination address")
        return address
    if chain.kind == "btc":
        if not hd.is_valid_btc_address(address):
            raise ValidationFailedError("Enter a valid Bitcoin (bc1…, 1…, or 3…) destination address")
        return address
    if chain.kind == "solana":
        if not hd.is_valid_solana_address(address):
            raise ValidationFailedError("Enter a valid Solana destination address")
        return address
    raise ValidationFailedError(f"Withdrawals are not supported on {chain.name} yet")


class WalletService:
    def __init__(self, db: AsyncDatabase[dict[str, Any]], settings: Settings | None = None) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.addresses = WalletAddressRepository(db)
        self.accounts = WalletAccountRepository(db)
        self.ledger = WalletTransactionRepository(db)
        self.withdrawals = WithdrawalRepository(db)
        self._scan_cursor: dict[str, int] = {}
        self._gas_topups: dict[str, float] = {}
        self._topped_up = 0

    # ------------------------------------------------------------- config
    @property
    def enabled(self) -> bool:
        return self.settings.wallet_configured

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise FeatureDisabledError(
                "The custodial wallet is not configured. Set WALLET_ENABLED=true and a WALLET_MASTER_MNEMONIC "
                "(or WALLET_MASTER_SEED_HEX) on the server."
            )

    def _seed(self) -> bytes:
        self._require_enabled()
        seed = self.settings.wallet_seed()
        if seed is None:  # pragma: no cover - guarded by _require_enabled
            raise FeatureDisabledError("Wallet master seed is missing")
        return seed

    def _require_enabled_chain(self, chain: ChainDef) -> None:
        if chain.key not in {enabled.key for enabled in enabled_chains(self.settings)}:
            raise ValidationFailedError(f"The {chain.name} network is not enabled on this server")

    @staticmethod
    def _derive(chain: ChainDef, seed: bytes, index: int) -> hd.DerivedAccount:
        if chain.kind == "evm":
            return hd.derive_evm_account(seed, index)
        if chain.kind == "tron":
            return hd.derive_tron_account(seed, index)
        if chain.kind == "btc":
            return hd.derive_btc_account(seed, index)
        if chain.kind == "solana":
            return hd.derive_solana_account(seed, index)
        raise ValidationFailedError(f"Unsupported network kind '{chain.kind}'")

    # ------------------------------------------------------------ signers
    def _hot_wallet_key(self, chain: ChainDef) -> int | None:
        if chain.kind == "evm":
            raw = self.settings.wallet_evm_hot_wallet_private_key
        elif chain.kind == "btc":
            raw = self.settings.wallet_btc_hot_wallet_private_key
        elif chain.kind == "solana":
            raw = self.settings.wallet_solana_hot_wallet_private_key
        else:
            raw = self.settings.wallet_tron_hot_wallet_private_key
        if raw is None:
            return None
        text = raw.get_secret_value().strip().removeprefix("0x")
        if not text:
            return None
        key = int(text, 16)
        if chain.kind == "solana":
            if key <= 0 or len(text) > 64:
                raise ValidationFailedError("Configured Solana hot wallet private key is invalid")
            return key
        if key <= 0 or key >= hd.SECP256K1_N:
            raise ValidationFailedError("Configured hot wallet private key is out of range")
        return key

    def _address_for_key(self, chain: ChainDef, key: int) -> str:
        if chain.kind == "evm":
            return hd.evm_address(key)
        if chain.kind == "btc":
            return hd.btc_address(key)
        if chain.kind == "solana":
            return hd.solana_address(key)
        return hd.tron_address(key)

    def hot_wallet_address(self, chain: ChainDef) -> str | None:
        key = self._hot_wallet_key(chain)
        return self._address_for_key(chain, key) if key is not None else None

    async def _signer(self, chain: ChainDef, user_id: str) -> hd.DerivedAccount:
        """Hot wallet when configured (funds live there after sweeping), else the user's derived key."""
        key = self._hot_wallet_key(chain)
        if key is not None:
            return hd.DerivedAccount(address=self._address_for_key(chain, key), private_key=key, path="hot")
        row = await self.addresses.get_for_user(user_id, chain.key)
        if row is None:
            raise ConflictError("No wallet address for this network")
        return self._derive(chain, self._seed(), row.derivation_index)

    def networks(self) -> list[WalletNetworkOut]:
        return [
            WalletNetworkOut(
                key=chain.key,
                name=chain.name,
                kind=chain.kind,
                native_symbol=chain.native_symbol,
                confirmations=chain.confirmations,
                explorer=chain.explorer,
                assets=[
                    WalletAssetOut(symbol=a.symbol, contract=a.contract, decimals=a.decimals) for a in chain.assets
                ],
            )
            for chain in enabled_chains(self.settings)
        ]

    # ------------------------------------------------------------ addresses
    async def ensure_address(self, user_id: str, chain: ChainDef) -> WalletAddress:
        existing = await self.addresses.get_for_user(user_id, chain.key)
        if existing is not None:
            return existing
        seed = self._seed()
        base = index_for_user(user_id)
        for probe in range(64):
            index = (base + probe) % INDEX_SPACE
            derived = self._derive(chain, seed, index)
            try:
                return await self.addresses.insert(
                    WalletAddress(user_id=user_id, chain=chain.key, address=derived.address, derivation_index=index)
                )
            except DuplicateKeyError:
                raced = await self.addresses.get_for_user(user_id, chain.key)
                if raced is not None:
                    return raced
                continue  # address collision - try the next index
        raise ConflictError("Could not allocate a wallet address; please retry")

    async def ensure_addresses(self, user_id: str) -> list[WalletAddress]:
        rows: list[WalletAddress] = []
        for chain in enabled_chains(self.settings):
            rows.append(await self.ensure_address(user_id, chain))
        return rows

    async def deposit_address(self, user: User, chain_key: str) -> DepositAddressOut:
        chain = require_chain(chain_key)
        self._require_enabled_chain(chain)
        address = await self.ensure_address(user.id or "", chain)
        return DepositAddressOut(
            chain=chain.key,
            chain_name=chain.name,
            kind=chain.kind,
            address=address.address,
            native_symbol=chain.native_symbol,
            explorer=chain.explorer,
            assets=[WalletAssetOut(symbol=a.symbol, contract=a.contract, decimals=a.decimals) for a in chain.assets],
        )

    # ------------------------------------------------------------- balances
    async def wallets(self, user: User) -> list[WalletOut]:
        user_id = user.id or ""
        addresses = {row.chain: row.address for row in await self.ensure_addresses(user_id)}
        accounts = {(a.chain, a.asset): a for a in await self.accounts.for_user(user_id)}
        rows: list[WalletOut] = []
        for chain in enabled_chains(self.settings):
            for token in chain.assets:
                account = accounts.get((chain.key, token.symbol))
                if account is None:
                    account = WalletAccount(user_id=user_id, chain=chain.key, asset=token.symbol)
                rows.append(WalletOut.from_model(account, chain_name=chain.name, address=addresses.get(chain.key)))
        return rows

    async def balance(self, user_id: str, chain: str, asset: str) -> WalletAccount | None:
        return await self.accounts.get_account(user_id, chain, asset)

    # ------------------------------------------------- trading integration
    @property
    def quote_asset(self) -> str:
        return self.settings.quote_asset.upper()

    def _quote_chains(self) -> list[ChainDef]:
        return [chain for chain in enabled_chains(self.settings) if chain.token(self.quote_asset) is not None]

    async def quote_available(self, user_id: str) -> float:
        """Total tradable quote-asset (USDT) balance across every network."""
        total = 0.0
        for chain in self._quote_chains():
            account = await self.accounts.get_account(user_id, chain.key, self.quote_asset)
            if account is not None:
                total += account.available
        return round_amount(total)

    async def spend_quote(
        self,
        user_id: str,
        amount: float,
        *,
        reference: str | None = None,
        note: str = "Trade",
        dedupe_prefix: str | None = None,
    ) -> bool:
        """Debit ``amount`` of the quote asset, draining networks largest-first. Atomic-ish: a
        partial spend that cannot complete is rolled back and ``False`` is returned."""
        import math

        if not math.isfinite(amount) or amount <= 0:
            return amount == 0
        amount = round_amount(amount)
        if amount <= 0:
            return True
        balances: list[tuple[str, float]] = []
        for chain in self._quote_chains():
            account = await self.accounts.get_account(user_id, chain.key, self.quote_asset)
            if account is not None and account.available > 0:
                balances.append((chain.key, account.available))
        if round_amount(sum(balance for _, balance in balances)) + 1e-12 < amount:
            return False
        balances.sort(key=lambda item: -item[1])
        remaining = amount
        taken: list[tuple[str, float, float]] = []
        for chain_key, available in balances:
            if remaining <= 0:
                break
            part = round_amount(min(available, remaining))
            account = await self.accounts.debit(user_id, chain_key, self.quote_asset, part)
            if account is None:
                continue
            taken.append((chain_key, part, account.available))
            remaining = round_amount(remaining - part)
        if remaining > 1e-9:
            for chain_key, part, _ in taken:  # roll back the partial spend
                await self.accounts.credit(user_id, chain_key, self.quote_asset, part)
            return False
        for chain_key, part, balance_after in taken:
            await self.ledger.insert_idempotent(
                WalletTransaction(
                    user_id=user_id,
                    chain=chain_key,
                    asset=self.quote_asset,
                    type=WalletTxType.TRADE,
                    direction=Direction.DEBIT,
                    amount=part,
                    balance_after=balance_after,
                    status=WalletTxStatus.CONFIRMED,
                    reference=reference,
                    dedupe_key=f"{dedupe_prefix}:{chain_key}" if dedupe_prefix else None,
                    note=note,
                )
            )
        return True

    async def receive_quote(
        self,
        user_id: str,
        amount: float,
        *,
        reference: str | None = None,
        note: str = "Trade",
        dedupe_prefix: str | None = None,
    ) -> None:
        import math

        if not math.isfinite(amount) or amount <= 0:
            return
        amount = round_amount(amount)
        if amount <= 0:
            return
        chain = await self._quote_chain_for_user(user_id)
        account = await self.accounts.credit(user_id, chain.key, self.quote_asset, amount)
        await self.ledger.insert_idempotent(
            WalletTransaction(
                user_id=user_id,
                chain=chain.key,
                asset=self.quote_asset,
                type=WalletTxType.TRADE,
                direction=Direction.CREDIT,
                amount=amount,
                balance_after=account.available,
                status=WalletTxStatus.CONFIRMED,
                reference=reference,
                dedupe_key=f"{dedupe_prefix}:{chain.key}" if dedupe_prefix else None,
                note=note,
            )
        )

    async def _quote_chain_for_user(self, user_id: str) -> ChainDef:
        """Credit trade proceeds back to the network the user funded/traded from."""
        quote_chains = self._quote_chains()
        by_key = {c.key: c for c in quote_chains}

        best_key: str | None = None
        best_bal = 0.0
        for chain in quote_chains:
            acct = await self.accounts.get_account(user_id, chain.key, self.quote_asset)
            if acct is not None and acct.available > best_bal:
                best_bal = acct.available
                best_key = chain.key
        if best_key is not None:
            return by_key[best_key]

        rows, _ = await self.ledger.paginate(
            {"user_id": user_id, "asset": self.quote_asset},
            PageParams(limit=1, offset=0),
            sort=[("created_at", -1)],
        )
        if rows and rows[0].chain in by_key:
            return by_key[rows[0].chain]

        return self._preferred_quote_chain()

    def _preferred_quote_chain(self) -> ChainDef:
        chain = get_chain(self.settings.wallet_quote_network)
        if chain is not None and chain.token(self.quote_asset) is not None:
            return chain
        chains = self._quote_chains()
        if not chains:  # pragma: no cover - configuration error
            raise FeatureDisabledError("No network supports the trading quote asset")
        return chains[0]

    async def summary(self, user: User) -> WalletSummaryOut:
        user_id = user.id or ""
        accounts = await self.accounts.for_user(user_id)
        pending = await self.withdrawals.count(
            {"user_id": user_id, "status": {"$in": [str(WithdrawalStatus.PENDING), str(WithdrawalStatus.APPROVED)]}}
        )
        funded = sum(1 for a in accounts if a.total > 0)
        return WalletSummaryOut(
            enabled=self.enabled,
            total_assets=funded,
            pending_withdrawals=pending,
            networks=len(enabled_chains(self.settings)),
            updated_at=utcnow(),
        )

    async def transactions(
        self, user: User, params: PageParams, *, chain: str | None = None, asset: str | None = None
    ) -> tuple[list[WalletTransaction], int]:
        query: dict[str, Any] = {"user_id": user.id}
        if chain:
            query["chain"] = chain.lower()
        if asset:
            query["asset"] = asset.upper()
        return await self.ledger.paginate(query, params, sort=[("created_at", -1)])

    # -------------------------------------------------------------- ledger
    async def credit(
        self,
        user_id: str,
        chain: str,
        asset: str,
        amount: float,
        *,
        tx_type: WalletTxType = WalletTxType.DEPOSIT,
        dedupe_key: str | None = None,
        tx_hash: str | None = None,
        from_address: str | None = None,
        to_address: str | None = None,
        confirmations: int = 0,
        block_number: int | None = None,
        reference: str | None = None,
        note: str | None = None,
    ) -> WalletTransaction | None:
        amount = round_amount(amount)
        if amount <= 0:
            return None
        pending = WalletTransaction(
            user_id=user_id,
            chain=chain.lower(),
            asset=asset.upper(),
            type=tx_type,
            direction=Direction.CREDIT,
            amount=amount,
            balance_after=0.0,
            status=WalletTxStatus.PENDING,
            tx_hash=tx_hash,
            from_address=from_address,
            to_address=to_address,
            confirmations=confirmations,
            block_number=block_number,
            reference=reference,
            dedupe_key=dedupe_key,
            note=note,
        )
        created = await self.ledger.insert_idempotent(pending)
        if created is None:  # already processed
            return None
        account = await self.accounts.credit(user_id, chain, asset, amount)
        return await self.ledger.update(
            created.id or "",
            {"balance_after": account.available, "status": str(WalletTxStatus.CONFIRMED)},
        )

    async def debit(
        self,
        user_id: str,
        chain: str,
        asset: str,
        amount: float,
        *,
        tx_type: WalletTxType = WalletTxType.WITHDRAWAL,
        dedupe_key: str | None = None,
        reference: str | None = None,
        note: str | None = None,
    ) -> WalletTransaction | None:
        """Debit available funds. ``None`` when the balance is insufficient (or a duplicate)."""
        amount = round_amount(amount)
        if amount <= 0:
            return None
        pending = WalletTransaction(
            user_id=user_id,
            chain=chain.lower(),
            asset=asset.upper(),
            type=tx_type,
            direction=Direction.DEBIT,
            amount=amount,
            balance_after=0.0,
            status=WalletTxStatus.PENDING,
            reference=reference,
            dedupe_key=dedupe_key,
            note=note,
        )
        created = await self.ledger.insert_idempotent(pending)
        if created is None:
            return None
        account = await self.accounts.debit(user_id, chain, asset, amount)
        if account is None:
            await self.ledger.update(
                created.id or "", {"status": str(WalletTxStatus.FAILED), "note": "insufficient balance"}
            )
            return None
        return await self.ledger.update(
            created.id or "", {"balance_after": account.available, "status": str(WalletTxStatus.CONFIRMED)}
        )

    # ----------------------------------------------------------- deposits
    async def scan(self) -> dict[str, Any]:
        """Deposit scanner: credit confirmed incoming transfers, idempotently.

        Rate-limit friendly: each cycle queries a small *rotating* window of addresses per
        chain (``WALLET_SCAN_ADDRESSES_PER_CYCLE``) with a pause between calls
        (``WALLET_SCAN_CALL_DELAY_MS``), so a large user base never bursts the explorer API.
        """
        if not self.enabled:
            return {"skipped": "wallet_disabled"}
        stats: dict[str, Any] = {"addresses": 0, "credited": 0, "errors": 0}
        loaded = self.settings.wallet_max_addresses_per_scan
        window_size = max(1, self.settings.wallet_scan_addresses_per_cycle)
        delay = max(0.0, self.settings.wallet_scan_call_delay_ms / 1000)
        for chain in enabled_chains(self.settings):
            chain_key = chain.key
            rows = await self.addresses.find({"chain": chain_key}, limit=loaded)
            if not rows:
                continue
            start = self._scan_cursor.get(chain_key, 0) % len(rows)
            window = [rows[(start + i) % len(rows)] for i in range(min(window_size, len(rows)))]
            self._scan_cursor[chain_key] = (start + len(window)) % len(rows)
            explorer = build_explorer(self.settings, chain)
            try:
                for row in window:
                    stats["addresses"] += 1
                    try:
                        transfers = await explorer.incoming(row.address)
                    except AppError as exc:
                        stats["errors"] += 1
                        logger.warning("wallet_scan_failed", chain=chain_key, address=row.address, error=exc.message)
                        transfers = []
                    for transfer in transfers:
                        if transfer.confirmations < chain.confirmations:
                            continue
                        credited = await self.credit(
                            row.user_id,
                            chain_key,
                            transfer.asset,
                            transfer.amount,
                            dedupe_key=transfer.dedupe_key,
                            tx_hash=transfer.tx_hash,
                            from_address=transfer.from_address,
                            to_address=transfer.to_address,
                            confirmations=transfer.confirmations,
                            block_number=transfer.block_number,
                            note="On-chain deposit",
                        )
                        if credited is not None:
                            stats["credited"] += 1
                            logger.info(
                                "wallet_deposit_credited",
                                user_id=row.user_id,
                                chain=chain_key,
                                asset=transfer.asset,
                                amount=transfer.amount,
                                tx_hash=transfer.tx_hash,
                            )
                    if delay:
                        await asyncio.sleep(delay)
            finally:
                await explorer.aclose()
        return stats

    # -------------------------------------------------------- withdrawals
    async def request_withdrawal(self, user: User, payload: WithdrawalCreate) -> WithdrawalRequest:
        self._require_enabled()
        if user.kyc_status != KycStatus.APPROVED:
            raise ForbiddenError(
                "KYC verification is required before requesting a withdrawal. Complete Identity Verification in Settings."
            )
        chain = require_chain(payload.chain)
        self._require_enabled_chain(chain)
        token = chain.token(payload.asset)
        if token is None:
            raise ValidationFailedError(f"{payload.asset} is not supported on {chain.name}")
        amount = round_amount(payload.amount)
        if amount < self.settings.wallet_min_withdrawal_usd:
            raise ValidationFailedError(
                f"Minimum withdrawal is {self.settings.wallet_min_withdrawal_usd:g} {token.symbol}"
            )
        destination = validate_destination(chain, payload.to_address)
        user_id = user.id or ""

        if payload.client_withdrawal_id and await self.withdrawals.exists(
            {"client_withdrawal_id": payload.client_withdrawal_id}
        ):
            raise ConflictError("A withdrawal with this client_withdrawal_id already exists")

        locked = await self.accounts.lock(user_id, chain.key, token.symbol, amount)
        if locked is None:
            raise ValidationFailedError(f"Insufficient available {token.symbol} balance")

        try:
            request = await self.withdrawals.insert(
                WithdrawalRequest(
                    user_id=user_id,
                    chain=chain.key,
                    asset=token.symbol,
                    amount=amount,
                    fee=0.0,
                    to_address=destination,
                    status=WithdrawalStatus.PENDING,
                    **({"client_withdrawal_id": payload.client_withdrawal_id} if payload.client_withdrawal_id else {}),
                )
            )
        except DuplicateKeyError as exc:
            await self.accounts.unlock(user_id, chain.key, token.symbol, amount)
            raise ConflictError("A withdrawal with this client_withdrawal_id already exists") from exc
        await self.ledger.insert_idempotent(
            WalletTransaction(
                user_id=user_id,
                chain=chain.key,
                asset=token.symbol,
                type=WalletTxType.WITHDRAWAL,
                direction=Direction.DEBIT,
                amount=amount,
                balance_after=locked.available,
                status=WalletTxStatus.PENDING,
                to_address=destination,
                reference=request.id,
                dedupe_key=f"wd:{request.id}",
                note="Withdrawal requested",
            )
        )
        if self.settings.wallet_auto_approve_withdrawals:
            return await self._approve(request, admin_id=None, note="Auto-approved")
        return request

    async def list_withdrawals(self, user: User, params: PageParams) -> tuple[list[WithdrawalRequest], int]:
        return await self.withdrawals.for_user(user.id or "", params)

    async def cancel_withdrawal(self, user: User, withdrawal_id: str) -> WithdrawalRequest:
        request = await self.withdrawals.get_for_user(user.id or "", withdrawal_id)
        if request is None:
            raise NotFoundError("Withdrawal request not found")
        canceled = await self.withdrawals.transition(
            withdrawal_id,
            from_statuses={WithdrawalStatus.PENDING},
            to_status=WithdrawalStatus.CANCELED,
            fields={"admin_note": "Canceled by user"},
        )
        if canceled is None:
            raise ConflictError("Only pending withdrawals can be canceled")
        await self.accounts.unlock(request.user_id, request.chain, request.asset, request.amount)
        await self._mark_withdrawal_tx(request, WalletTxStatus.REVERSED, "Withdrawal canceled")
        return canceled

    # ------------------------------------------------------------ admin
    async def pending_withdrawals(self, params: PageParams) -> tuple[list[WithdrawalRequest], int]:
        return await self.withdrawals.pending_review(params)

    async def admin_withdrawals(
        self, params: PageParams, status_filter: WithdrawalStatus | None = None
    ) -> tuple[list[WithdrawalRequest], int]:
        query: dict[str, Any] = {"status": str(status_filter)} if status_filter else {}
        return await self.withdrawals.paginate(query, params, sort=[("created_at", -1)])

    async def decide_withdrawal(
        self, admin: User, withdrawal_id: str, *, approve: bool, note: str | None
    ) -> WithdrawalRequest:
        request = await self.withdrawals.get(withdrawal_id)
        if request is None:
            raise NotFoundError("Withdrawal request not found")
        if request.status != WithdrawalStatus.PENDING:
            raise ConflictError(f"Withdrawal is already {request.status}")
        if not approve:
            rejected = await self.withdrawals.transition(
                withdrawal_id,
                from_statuses={WithdrawalStatus.PENDING},
                to_status=WithdrawalStatus.REJECTED,
                fields={"admin_id": admin.id, "admin_note": note, "decided_at": utcnow()},
            )
            if rejected is None:
                raise ConflictError("Withdrawal was already decided")
            await self.accounts.unlock(request.user_id, request.chain, request.asset, request.amount)
            await self._mark_withdrawal_tx(request, WalletTxStatus.REVERSED, note or "Rejected by admin")
            return rejected
        return await self._approve(request, admin_id=admin.id, note=note)

    async def _approve(
        self, request: WithdrawalRequest, *, admin_id: str | None, note: str | None
    ) -> WithdrawalRequest:
        approved = await self.withdrawals.transition(
            request.id or "",
            from_statuses={WithdrawalStatus.PENDING},
            to_status=WithdrawalStatus.APPROVED,
            fields={"admin_id": admin_id, "admin_note": note, "decided_at": utcnow()},
        )
        if approved is None:
            raise ConflictError("Withdrawal was already decided")
        return await self.broadcast(approved)

    async def broadcast(self, request: WithdrawalRequest) -> WithdrawalRequest:
        """Sign and submit the withdrawal on-chain (EVM or TRON)."""
        chain = require_chain(request.chain)
        try:
            if chain.kind == "evm":
                tx_hash = await self._broadcast_evm(request, chain)
            elif chain.kind == "btc":
                tx_hash = await self._broadcast_btc(request, chain)
            elif chain.kind == "solana":
                tx_hash = await self._broadcast_solana(request, chain)
            else:
                tx_hash = await self._broadcast_tron(request, chain)
        except Exception as exc:
            err_msg = exc.message if isinstance(exc, AppError) else f"{type(exc).__name__}: {exc}"
            failed = await self.withdrawals.transition(
                request.id or "",
                from_statuses={WithdrawalStatus.APPROVED, WithdrawalStatus.BROADCASTING},
                to_status=WithdrawalStatus.FAILED,
                fields={"error": err_msg},
            )
            if failed is not None:
                await self.accounts.unlock(request.user_id, request.chain, request.asset, request.amount)
                await self._mark_withdrawal_tx(request, WalletTxStatus.FAILED, err_msg)
            logger.error("wallet_withdrawal_failed", withdrawal_id=request.id, error=err_msg)
            return failed or request
        updated = await self.withdrawals.transition(
            request.id or "",
            from_statuses={WithdrawalStatus.APPROVED},
            to_status=WithdrawalStatus.BROADCAST,
            fields={"tx_hash": tx_hash, "broadcast_at": utcnow()},
        )
        logger.info("wallet_withdrawal_broadcast", withdrawal_id=request.id, tx_hash=tx_hash)
        return updated or request

    async def mark_sent(self, admin: User, withdrawal_id: str, tx_hash: str) -> WithdrawalRequest:
        request = await self.withdrawals.get(withdrawal_id)
        if request is None:
            raise NotFoundError("Withdrawal request not found")
        updated = await self.withdrawals.transition(
            withdrawal_id,
            from_statuses={WithdrawalStatus.APPROVED},
            to_status=WithdrawalStatus.BROADCAST,
            fields={"tx_hash": tx_hash, "broadcast_at": utcnow(), "admin_id": admin.id},
        )
        if updated is None:
            raise ConflictError("Withdrawal is not awaiting broadcast")
        return updated

    async def confirm_withdrawals(self) -> dict[str, Any]:
        """Settle broadcast withdrawals once they are confirmed on-chain (EVM + TRON)."""
        if not self.enabled:
            return {"skipped": "wallet_disabled"}
        stats = {"checked": 0, "confirmed": 0, "failed": 0}
        for request in await self.withdrawals.awaiting_confirmation():
            if not request.tx_hash:
                continue
            chain = require_chain(request.chain)
            stats["checked"] += 1
            try:
                if chain.kind == "evm":
                    outcome = await self._check_evm(request, chain)
                elif chain.kind == "btc":
                    outcome = await self._check_btc(request, chain)
                elif chain.kind == "solana":
                    outcome = await self._check_solana(request, chain)
                else:
                    outcome = await self._check_tron(request, chain)
            except AppError as exc:
                logger.warning("wallet_withdrawal_receipt_failed", withdrawal_id=request.id, error=exc.message)
                continue
            if outcome == "confirmed":
                await self._finalize(request)
                stats["confirmed"] += 1
            elif outcome == "failed":
                failed = await self.withdrawals.transition(
                    request.id or "",
                    from_statuses={WithdrawalStatus.BROADCAST, WithdrawalStatus.BROADCASTING},
                    to_status=WithdrawalStatus.FAILED,
                    fields={"error": "Transaction failed on-chain"},
                )
                if failed is not None:
                    await self.accounts.unlock(request.user_id, request.chain, request.asset, request.amount)
                    await self._mark_withdrawal_tx(request, WalletTxStatus.FAILED, "Failed on-chain")
                    stats["failed"] += 1
        return stats

    async def _check_evm(self, request: WithdrawalRequest, chain: ChainDef) -> str | None:
        rpc = EvmRpc(rpc_url(self.settings, chain))
        try:
            receipt = await rpc.receipt(request.tx_hash or "")
            if receipt is None:
                return None
            status_ok = str(receipt.get("status") or "").lower() in ("0x1", "1")
            if not status_ok:
                return "failed"
            block = receipt.get("blockNumber")
            if block is None:
                return None
            head = int(await rpc.call("eth_blockNumber"), 16)  # type: ignore[arg-type]
            return "confirmed" if head - int(block, 16) >= chain.confirmations else None
        finally:
            await rpc.aclose()

    async def _check_tron(self, request: WithdrawalRequest, chain: ChainDef) -> str | None:
        client = TronClient(self.settings)
        try:
            info = await client.transaction_info(request.tx_hash or "")
            if not info:
                return None
            receipt = info.get("receipt") or {}
            if receipt and str(receipt.get("result") or "").upper() not in ("", "SUCCESS"):
                return "failed"
            block = info.get("blockNumber")
            if block is None:
                return None
            head = await client.current_block()
            return "confirmed" if head - int(block) >= chain.confirmations else None
        finally:
            await client.aclose()

    async def _check_btc(self, request: WithdrawalRequest, chain: ChainDef) -> str | None:
        client = btc.BitcoinClient(self.settings)
        try:
            tx = await client.transaction(request.tx_hash or "")
            if not tx:
                return None
            status = tx.get("status") or {}
            if not status.get("confirmed"):
                return None
            block_height = int(status.get("block_height") or 0)
            if block_height <= 0:
                return None
            tip = await client.tip_height()
            return "confirmed" if (tip - block_height + 1) >= chain.confirmations else None
        finally:
            await client.aclose()

    async def _check_solana(self, request: WithdrawalRequest, chain: ChainDef) -> str | None:
        client = solana.SolanaClient(self.settings)
        try:
            status = await client.get_signature_status(request.tx_hash or "")
            if not status:
                return None
            if status.get("err") is not None:
                return "failed"
            if status.get("confirmationStatus") == "finalized":
                return "confirmed"
            return None
        finally:
            await client.aclose()

    async def _finalize(self, request: WithdrawalRequest) -> None:
        updated = await self.withdrawals.transition(
            request.id or "",
            from_statuses={WithdrawalStatus.BROADCAST, WithdrawalStatus.BROADCASTING},
            to_status=WithdrawalStatus.CONFIRMED,
            fields={"confirmed_at": utcnow()},
        )
        if updated is None:
            return
        await self.accounts.release(request.user_id, request.chain, request.asset, request.amount)
        await self._mark_withdrawal_tx(request, WalletTxStatus.CONFIRMED, "Withdrawal confirmed")

    async def _mark_withdrawal_tx(self, request: WithdrawalRequest, status: WalletTxStatus, note: str) -> None:
        await self.ledger.update_where(
            {"reference": request.id, "type": str(WalletTxType.WITHDRAWAL)},
            {"status": str(status), "note": note},
        )

    async def _broadcast_evm(self, request: WithdrawalRequest, chain: ChainDef) -> str:
        derived = await self._signer(chain, request.user_id)
        token = chain.token(request.asset)
        if token is None:
            raise ValidationFailedError(f"{request.asset} is not supported on {chain.name}")

        amount_base = round(request.net_amount * 10**token.decimals)
        if amount_base <= 0:
            raise ValidationFailedError("Withdrawal amount rounds to zero on-chain")
        if token.contract:
            data = evm_tx.erc20_transfer_data(request.to_address, amount_base)
            to = token.contract
            value = 0
            gas_limit = ERC20_GAS_LIMIT
        else:
            data = b""
            to = request.to_address
            value = amount_base
            gas_limit = NATIVE_GAS_LIMIT

        rpc = EvmRpc(rpc_url(self.settings, chain))
        try:
            chain_id = await rpc.chain_id()
            nonce = await rpc.nonce(derived.address)
            tip = await rpc.max_priority_fee()
            base = await rpc.base_fee()
            max_fee = base * 2 + tip if base else await rpc.gas_price()
            raw = evm_tx.sign_eip1559(
                private_key=derived.private_key,
                chain_id=chain_id,
                nonce=nonce,
                max_priority_fee_per_gas=tip,
                max_fee_per_gas=max_fee,
                gas_limit=gas_limit,
                to=to,
                value=value,
                data=data,
            )
            return await rpc.send_raw("0x" + raw.hex())
        finally:
            await rpc.aclose()

    async def _broadcast_tron(self, request: WithdrawalRequest, chain: ChainDef) -> str:
        derived = await self._signer(chain, request.user_id)
        token = chain.token(request.asset)
        if token is None:
            raise ValidationFailedError(f"{request.asset} is not supported on {chain.name}")
        amount_base = round(request.net_amount * 10**token.decimals)
        if amount_base <= 0:
            raise ValidationFailedError("Withdrawal amount rounds to zero on-chain")
        client = TronClient(self.settings)
        try:
            if token.contract:
                tx = await client.create_trc20_transfer(
                    derived.address, token.contract, request.to_address, amount_base
                )
            else:
                tx = await client.create_native_transfer(derived.address, request.to_address, amount_base)
            return await client.broadcast(sign_transaction(derived.private_key, tx))
        finally:
            await client.aclose()

    async def _broadcast_btc(self, request: WithdrawalRequest, chain: ChainDef) -> str:
        derived = await self._signer(chain, request.user_id)
        amount_sats = round(request.net_amount * 10**chain.native_decimals)
        if amount_sats <= 0:
            raise ValidationFailedError("Withdrawal amount rounds to zero on-chain")
        client = btc.BitcoinClient(self.settings)
        try:
            utxos = await client.utxos(derived.address)
            fee_rate = await client.recommended_fee_rate()
            raw = btc.build_and_sign_p2wpkh(derived.private_key, utxos, request.to_address, amount_sats, fee_rate)
            return await client.broadcast(raw.hex())
        finally:
            await client.aclose()

    async def _broadcast_solana(self, request: WithdrawalRequest, chain: ChainDef) -> str:
        derived = await self._signer(chain, request.user_id)
        lamports = round(request.net_amount * 10**chain.native_decimals)
        if lamports <= 0:
            raise ValidationFailedError("Withdrawal amount rounds to zero on-chain")
        client = solana.SolanaClient(self.settings)
        try:
            blockhash = await client.get_latest_blockhash()
            raw = solana.build_and_sign_sol_transfer(derived.private_key, request.to_address, lamports, blockhash)
            return await client.send_transaction(raw)
        finally:
            await client.aclose()

    # --------------------------------------------------------------- sweeps
    async def sweep(self) -> dict[str, Any]:
        """Consolidate user deposit balances into the hot wallet. Disabled unless ``WALLET_AUTO_SWEEP``."""
        if not self.enabled:
            return {"skipped": "wallet_disabled"}
        if not self.settings.wallet_auto_sweep:
            return {"skipped": "auto_sweep_disabled"}
        stats: dict[str, Any] = {"addresses": 0, "swept": 0, "topped_up": 0, "errors": 0}
        self._topped_up = 0
        cap = self.settings.wallet_max_addresses_per_scan
        for chain in enabled_chains(self.settings):
            hot = self.hot_wallet_address(chain)
            if hot is None:
                continue
            for row in await self.addresses.find({"chain": chain.key}, limit=cap):
                if row.address == hot:
                    continue
                stats["addresses"] += 1
                try:
                    moved = await self._sweep_address(chain, hot, row)
                except AppError as exc:
                    stats["errors"] += 1
                    logger.warning("wallet_sweep_failed", chain=chain.key, address=row.address, error=exc.message)
                    continue
                if moved:
                    stats["swept"] += moved
                    logger.info("wallet_swept", chain=chain.key, address=row.address, hot_wallet=hot, moved=moved)
        stats["topped_up"] = self._topped_up
        return stats

    async def _sweep_address(self, chain: ChainDef, hot: str, row: WalletAddress) -> int:
        if chain.kind == "evm":
            return await self._sweep_evm(chain, hot, row)
        if chain.kind == "btc":
            return await self._sweep_btc(chain, hot, row)
        if chain.kind == "solana":
            return await self._sweep_solana(chain, hot, row)
        return await self._sweep_tron(chain, hot, row)

    async def _sweep_evm(self, chain: ChainDef, hot: str, row: WalletAddress) -> int:
        derived = self._derive(chain, self._seed(), row.derivation_index)
        moved = 0
        rpc = EvmRpc(rpc_url(self.settings, chain))
        try:
            tip = await rpc.max_priority_fee()
            base = await rpc.base_fee()
            max_fee = base * 2 + tip if base else await rpc.gas_price()
            gas_need = ERC20_GAS_LIMIT * max_fee
            # Tokens first: any native balance pays their gas.
            for token in chain.tokens:
                if not token.contract:
                    continue
                balance = await self._erc20_balance(rpc, token.contract, row.address)
                if from_base_units(balance, token.decimals) < self.settings.wallet_sweep_min_token:
                    continue
                if await self._evm_balance(rpc, row.address) < gas_need:
                    await self._top_up_evm_gas(rpc, chain, row.address, gas_need, tip, max_fee)
                    continue  # sweep on the next cycle, once the top-up is mined
                data = evm_tx.erc20_transfer_data(hot, balance)
                if await self._send_evm(rpc, derived, chain, token.contract, 0, data, ERC20_GAS_LIMIT, tip, max_fee):
                    moved += 1
            # Native last, keeping a reserve for gas.
            native = await self._evm_balance(rpc, row.address)
            reserve = max(
                int(self.settings.wallet_sweep_gas_reserve_native * 10**chain.native_decimals),
                NATIVE_GAS_LIMIT * max_fee,
            )
            value = native - reserve
            if value > 0 and from_base_units(value, chain.native_decimals) >= self.settings.wallet_sweep_min_native:
                if await self._send_evm(rpc, derived, chain, hot, value, b"", NATIVE_GAS_LIMIT, tip, max_fee):
                    moved += 1
        finally:
            await rpc.aclose()
        return moved

    async def _sweep_tron(self, chain: ChainDef, hot: str, row: WalletAddress) -> int:
        derived = self._derive(chain, self._seed(), row.derivation_index)
        moved = 0
        client = TronClient(self.settings)
        try:
            for token in chain.tokens:
                if not token.contract:
                    continue
                balance = await client.trc20_balance(row.address, token.contract)
                if from_base_units(balance, token.decimals) < self.settings.wallet_sweep_min_token:
                    continue
                if await client.native_balance(row.address) < self.settings.wallet_tron_gas_topup_sun:
                    await self._top_up_tron_gas(client, chain, row.address)
                    continue
                tx = await client.create_trc20_transfer(derived.address, token.contract, hot, balance)
                await client.broadcast(sign_transaction(derived.private_key, tx))
                moved += 1
            native = await client.native_balance(row.address)
            reserve = int(self.settings.wallet_sweep_gas_reserve_native * 10**chain.native_decimals)
            value = native - reserve
            if value > 0 and from_base_units(value, chain.native_decimals) >= self.settings.wallet_sweep_min_native:
                tx = await client.create_native_transfer(derived.address, hot, value)
                await client.broadcast(sign_transaction(derived.private_key, tx))
                moved += 1
        finally:
            await client.aclose()
        return moved

    async def _sweep_btc(self, chain: ChainDef, hot: str, row: WalletAddress) -> int:
        derived = self._derive(chain, self._seed(), row.derivation_index)
        client = btc.BitcoinClient(self.settings)
        try:
            utxos = await client.utxos(row.address)
            if not utxos:
                return 0
            total = sum(int(u.get("value") or 0) for u in utxos)
            if from_base_units(total, chain.native_decimals) < self.settings.wallet_sweep_min_native:
                return 0
            fee_rate = await client.recommended_fee_rate()
            est_fee = max(141, (11 + 68 * len(utxos) + 31) * fee_rate)
            send_sats = total - est_fee
            if send_sats < btc.DUST_LIMIT_SATS:
                return 0
            raw = btc.build_and_sign_p2wpkh(derived.private_key, utxos, hot, send_sats, fee_rate)
            await client.broadcast(raw.hex())
            return 1
        finally:
            await client.aclose()

    async def _sweep_solana(self, chain: ChainDef, hot: str, row: WalletAddress) -> int:
        derived = self._derive(chain, self._seed(), row.derivation_index)
        client = solana.SolanaClient(self.settings)
        try:
            lamports = await client.get_balance(row.address)
            fee_reserve = 5_000  # 0.000005 SOL base tx fee
            send_lamports = lamports - fee_reserve
            if send_lamports <= 0 or from_base_units(send_lamports, chain.native_decimals) < self.settings.wallet_sweep_min_native:
                return 0
            blockhash = await client.get_latest_blockhash()
            raw = solana.build_and_sign_sol_transfer(derived.private_key, hot, send_lamports, blockhash)
            await client.send_transaction(raw)
            return 1
        finally:
            await client.aclose()

    # ---------------------------------------------------------- gas station
    def _topup_cooling_down(self, address: str) -> bool:
        last = self._gas_topups.get(address)
        return last is not None and (time.monotonic() - last) < self.settings.wallet_gas_topup_cooldown_seconds

    def _mark_topup(self, address: str) -> None:
        self._gas_topups[address] = time.monotonic()
        self._topped_up += 1

    async def _top_up_evm_gas(
        self, rpc: EvmRpc, chain: ChainDef, address: str, gas_need: int, tip: int, max_fee: int
    ) -> bool:
        if not self.settings.wallet_gas_topup_enabled or self.hot_wallet_address(chain) is None:
            return False
        if self._topup_cooling_down(address):
            return False
        signer = await self._signer(chain, "")
        amount = int(gas_need * (1 + self.settings.wallet_gas_topup_buffer_pct / 100))
        if not await self._send_evm(rpc, signer, chain, address, amount, b"", NATIVE_GAS_LIMIT, tip, max_fee):
            return False
        self._mark_topup(address)
        logger.info("wallet_gas_topup", chain=chain.key, address=address, amount_wei=amount)
        return True

    async def _top_up_tron_gas(self, client: TronClient, chain: ChainDef, address: str) -> bool:
        if not self.settings.wallet_gas_topup_enabled or self.hot_wallet_address(chain) is None:
            return False
        if self._topup_cooling_down(address):
            return False
        signer = await self._signer(chain, "")
        amount = self.settings.wallet_tron_gas_topup_sun
        try:
            tx = await client.create_native_transfer(signer.address, address, amount)
            await client.broadcast(sign_transaction(signer.private_key, tx))
        except AppError as exc:
            logger.warning("wallet_gas_topup_failed", chain=chain.key, address=address, error=exc.message)
            return False
        self._mark_topup(address)
        logger.info("wallet_gas_topup", chain=chain.key, address=address, amount_sun=amount)
        return True

    async def _erc20_balance(self, rpc: EvmRpc, contract: str, holder: str) -> int:
        raw = await rpc.call(
            "eth_call",
            [{"to": contract, "data": "0x" + evm_tx.erc20_balance_data(holder).hex()}, "latest"],
        )
        return int(str(raw or "0x0"), 16)

    # --------------------------------------------------- hot-wallet monitor
    async def hot_wallet_status(self) -> list[dict[str, Any]]:
        """Native gas balance of every configured hot wallet, with a low-balance flag."""
        rows: list[dict[str, Any]] = []
        for chain in enabled_chains(self.settings):
            address = self.hot_wallet_address(chain)
            if address is None:
                continue
            balance = await self._hot_wallet_native(chain, address)
            rows.append(
                {
                    "chain": chain.key,
                    "chain_name": chain.name,
                    "asset": chain.native_symbol,
                    "address": address,
                    "balance": round(balance, 8),
                    "min_balance": chain.hot_wallet_min_native,
                    "low": balance < chain.hot_wallet_min_native,
                }
            )
        return rows

    async def _hot_wallet_native(self, chain: ChainDef, address: str) -> float:
        if chain.kind == "evm":
            rpc = EvmRpc(rpc_url(self.settings, chain))
            try:
                return from_base_units(await self._evm_balance(rpc, address), chain.native_decimals)
            finally:
                await rpc.aclose()
        if chain.kind == "btc":
            client = btc.BitcoinClient(self.settings)
            try:
                return from_base_units(await client.address_balance(address), chain.native_decimals)
            finally:
                await client.aclose()
        if chain.kind == "solana":
            client = solana.SolanaClient(self.settings)
            try:
                return from_base_units(await client.get_balance(address), chain.native_decimals)
            finally:
                await client.aclose()
        client = TronClient(self.settings)
        try:
            return from_base_units(await client.native_balance(address), chain.native_decimals)
        finally:
            await client.aclose()

    async def monitor_hot_wallets(self) -> dict[str, Any]:
        """Warn (log + email) when a hot wallet is running low on native gas."""
        if not self.enabled:
            return {"skipped": "wallet_disabled"}
        statuses = await self.hot_wallet_status()
        low = [status for status in statuses if status["low"]]
        for status in low:
            logger.warning(
                "wallet_hot_wallet_low",
                chain=status["chain"],
                address=status["address"],
                balance=status["balance"],
                asset=status["asset"],
                min_balance=status["min_balance"],
            )
        if low and self.settings.wallet_hot_wallet_alert_enabled:
            await self._email_low_hot_wallets(low)
        return {"checked": len(statuses), "low": len(low)}

    async def _email_low_hot_wallets(self, low: list[dict[str, Any]]) -> None:
        recipients = list(self.settings.admin_alert_emails)
        if not recipients:
            return
        from app.integrations.email import EmailClient
        from app.integrations.email_templates import render_low_gas_alert_email

        client = EmailClient(self.settings)
        if not client.configured:
            return
        text_body, html_body = render_low_gas_alert_email(
            low_wallets=low,
            frontend_url=self.settings.frontend_url,
            environment=self.settings.environment,
        )
        await client.send(
            to=recipients,
            subject="[QuantaChain] Low Hot-Wallet Native Gas Alert",
            text=text_body,
            html=html_body,
        )

    async def _evm_balance(self, rpc: EvmRpc, address: str) -> int:
        return int(str(await rpc.call("eth_getBalance", [address, "latest"]) or "0x0"), 16)

    async def _send_evm(
        self,
        rpc: EvmRpc,
        derived: hd.DerivedAccount,
        chain: ChainDef,
        to: str,
        value: int,
        data: bytes,
        gas_limit: int,
        tip: int,
        max_fee: int,
    ) -> bool:
        chain_id = await rpc.chain_id()
        nonce = await rpc.nonce(derived.address)
        raw = evm_tx.sign_eip1559(
            private_key=derived.private_key,
            chain_id=chain_id,
            nonce=nonce,
            max_priority_fee_per_gas=tip,
            max_fee_per_gas=max_fee,
            gas_limit=gas_limit,
            to=to,
            value=value,
            data=data,
        )
        try:
            await rpc.send_raw("0x" + raw.hex())
            return True
        except AppError:
            return False


__all__ = ["ERC20_GAS_LIMIT", "NATIVE_GAS_LIMIT", "WalletService", "index_for_user", "validate_destination"]
