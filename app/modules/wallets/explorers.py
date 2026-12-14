"""On-chain deposit scanners for the custodial wallet.

Two read-only explorers:

* ``EvmExplorer``  - Etherscan V2 (``chainid`` selects the network), which returns
                     native and ERC-20/BEP-20 transfers *to* an address together with
                     their confirmation count. No API key ⇒ the scanner is skipped.
* ``TronExplorer`` - TronGrid REST for TRC-20 (USDT) and native TRX transfers.

Both return ``IncomingTransfer`` rows; the service turns a row into a ledger credit
exactly once (idempotent via ``dedupe_key``). Nothing here can move funds.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from decimal import Decimal

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.integrations.base import ProviderClient
from app.modules.wallets.chains import ChainDef
from app.modules.wallets.solana import SolanaClient


def from_base_units(raw: int | str, decimals: int) -> float:
    """Convert an on-chain integer amount to a human float rounded to 8 dp."""
    try:
        value = Decimal(str(raw)) / (Decimal(10) ** decimals)
    except Exception:
        return 0.0
    return round(float(value), 8)


@dataclass(frozen=True)
class IncomingTransfer:
    chain: str
    asset: str
    amount: float
    tx_hash: str
    from_address: str
    to_address: str
    block_number: int
    confirmations: int
    log_index: int | None = None

    @property
    def dedupe_key(self) -> str:
        suffix = f":{self.log_index}" if self.log_index is not None else ""
        return f"dep:{self.chain}:{self.tx_hash}{suffix}:{self.asset}:{self.to_address.lower()}"


class EvmExplorer(ProviderClient):
    """Etherscan V2 wrapper bound to one EVM network."""

    def __init__(self, settings: Settings, chain: ChainDef) -> None:
        params: dict[str, str] = {"chainid": str(chain.chain_id)}
        if settings.etherscan_api_key:
            params["apikey"] = settings.etherscan_api_key.get_secret_value()
        super().__init__(f"wallet_explorer_{chain.key}", settings.etherscan_api_url, params=params, timeout=20.0)
        self.chain = chain
        self.configured = settings.etherscan_api_key is not None

    async def _query(self, **params: str) -> list[dict]:
        payload = await self.get_json("", params=params)
        result = payload.get("result")
        if isinstance(result, str):
            if "no transactions" in result.lower() or "no records" in result.lower():
                return []
            if "rate limit" in result.lower():
                raise ExternalServiceError("Etherscan rate limit reached")
            raise ExternalServiceError(f"Etherscan: {result}")
        return result if isinstance(result, list) else []

    async def incoming(self, address: str) -> list[IncomingTransfer]:
        if not self.configured:
            return []
        tokens = {t.contract.lower(): t for t in self.chain.tokens if t.contract}
        transfers: list[IncomingTransfer] = []
        target = address.lower()

        for row in await self._query(module="account", action="tokentx", address=address, sort="desc", offset="200"):
            contract = str(row.get("contractAddress") or "").lower()
            token = tokens.get(contract)
            if token is None or str(row.get("to") or "").lower() != target:
                continue
            transfers.append(
                IncomingTransfer(
                    chain=self.chain.key,
                    asset=token.symbol,
                    amount=from_base_units(row.get("value") or 0, token.decimals),
                    tx_hash=str(row.get("hash") or ""),
                    from_address=str(row.get("from") or "").lower(),
                    to_address=target,
                    block_number=int(row.get("blockNumber") or 0),
                    confirmations=int(row.get("confirmations") or 0),
                    log_index=int(row["logIndex"]) if str(row.get("logIndex") or "").isdigit() else None,
                )
            )

        native = self.chain.native_symbol
        for row in await self._query(module="account", action="txlist", address=address, sort="desc", offset="200"):
            if str(row.get("to") or "").lower() != target or str(row.get("isError") or "0") == "1":
                continue
            raw_value = row.get("value") or 0
            if int(raw_value) == 0:
                continue
            transfers.append(
                IncomingTransfer(
                    chain=self.chain.key,
                    asset=native,
                    amount=from_base_units(raw_value, self.chain.native_decimals),
                    tx_hash=str(row.get("hash") or ""),
                    from_address=str(row.get("from") or "").lower(),
                    to_address=target,
                    block_number=int(row.get("blockNumber") or 0),
                    confirmations=int(row.get("confirmations") or 0),
                )
            )
        return transfers


class TronExplorer(ProviderClient):
    """TronGrid wrapper: TRC-20 and native TRX transfers to an address."""

    def __init__(self, settings: Settings, chain: ChainDef) -> None:
        headers = {}
        if settings.tron_api_key:
            headers["TRON-PRO-API-KEY"] = settings.tron_api_key.get_secret_value()
        super().__init__("wallet_explorer_tron", settings.tron_api_url, headers=headers, timeout=20.0)
        self.chain = chain

    async def current_block(self) -> int:
        payload = await self.post_json("/wallet/getnowblock")
        try:
            return int(payload["block_header"]["raw_data"]["number"])
        except (KeyError, TypeError, ValueError) as exc:  # pragma: no cover - upstream shape change
            raise ExternalServiceError("TronGrid returned an unexpected block shape") from exc

    async def incoming(self, address: str) -> list[IncomingTransfer]:
        head = await self.current_block()
        tokens = {t.contract.lower(): t for t in self.chain.tokens if t.contract}
        transfers: list[IncomingTransfer] = []
        trc20_err: ExternalServiceError | None = None
        native_err: ExternalServiceError | None = None

        await asyncio.sleep(0.35)
        try:
            payload = await self.get_json(
                f"/v1/accounts/{address}/transactions/trc20",
                params={"only_to": "true", "limit": "200"},
            )
            now_ms = int(time.time() * 1000)
            for row in payload.get("data", []) if isinstance(payload, dict) else []:
                info = row.get("token_info") or {}
                contract = str(info.get("address") or "").lower()
                token = tokens.get(contract)
                if token is None:
                    continue
                block = int(row.get("block") or 0)
                if block > 0:
                    confirmations = max(0, head - block)
                else:
                    ts_ms = int(row.get("block_timestamp") or 0)
                    confirmations = max(0, (now_ms - ts_ms) // 3000) if ts_ms > 0 else 0
                transfers.append(
                    IncomingTransfer(
                        chain=self.chain.key,
                        asset=token.symbol,
                        amount=from_base_units(row.get("value") or 0, token.decimals),
                        tx_hash=str(row.get("transaction_id") or ""),
                        from_address=str(row.get("from") or "").lower(),
                        to_address=str(row.get("to") or "").lower(),
                        block_number=block,
                        confirmations=confirmations,
                    )
                )
        except ExternalServiceError as exc:
            trc20_err = exc

        await asyncio.sleep(0.35)
        try:
            native = await self.get_json(
                f"/v1/accounts/{address}/transactions", params={"only_to": "true", "limit": "200"}
            )
            for row in native.get("data", []) if isinstance(native, dict) else []:
                raw = (row.get("raw_data") or {}).get("contract") or []
                if not raw:
                    continue
                value = (raw[0].get("parameter") or {}).get("value") or {}
                amount = int(value.get("amount") or 0)
                if amount <= 0:
                    continue
                block = int(row.get("blockNumber") or 0)
                transfers.append(
                    IncomingTransfer(
                        chain=self.chain.key,
                        asset=self.chain.native_symbol,
                        amount=from_base_units(amount, self.chain.native_decimals),
                        tx_hash=str(row.get("txID") or ""),
                        from_address=str(value.get("owner_address") or "").lower(),
                        to_address=str(value.get("to_address") or "").lower(),
                        block_number=block,
                        confirmations=max(0, head - block),
                    )
                )
        except ExternalServiceError as exc:
            native_err = exc

        if trc20_err is not None and native_err is not None:
            raise trc20_err
        return transfers


class BitcoinExplorer(ProviderClient):
    """Mempool.space / Blockstream Esplora scanner for BTC deposits."""

    def __init__(self, settings: Settings, chain: ChainDef) -> None:
        base = (settings.wallet_rpc_url_bitcoin or settings.bitcoin_api_url).strip()
        super().__init__("wallet_explorer_bitcoin", base, timeout=20.0)
        self.chain = chain

    async def tip_height(self) -> int:
        response = await self.request("GET", "/blocks/tip/height")
        try:
            return int(response.text.strip())
        except ValueError as exc:
            raise ExternalServiceError("Bitcoin explorer returned invalid tip height") from exc

    async def incoming(self, address: str) -> list[IncomingTransfer]:
        tip = await self.tip_height()
        txs = await self.get_json(f"/address/{address}/txs")
        if not isinstance(txs, list):
            return []
        transfers: list[IncomingTransfer] = []
        for tx in txs:
            if not isinstance(tx, dict):
                continue
            status = tx.get("status") or {}
            confirmed = bool(status.get("confirmed"))
            block_height = int(status.get("block_height") or 0)
            confirmations = max(0, tip - block_height + 1) if confirmed and block_height > 0 else 0
            txid = str(tx.get("txid") or "")
            vin_addrs = [
                str((vin.get("prevout") or {}).get("scriptpubkey_address") or "")
                for vin in (tx.get("vin") or [])
                if isinstance(vin, dict)
            ]
            from_addr = next((a for a in vin_addrs if a), "")
            for vout_idx, vout in enumerate(tx.get("vout") or []):
                if not isinstance(vout, dict):
                    continue
                if str(vout.get("scriptpubkey_address") or "") != address:
                    continue
                val_sats = int(vout.get("value") or 0)
                if val_sats <= 0:
                    continue
                transfers.append(
                    IncomingTransfer(
                        chain=self.chain.key,
                        asset=self.chain.native_symbol,
                        amount=from_base_units(val_sats, self.chain.native_decimals),
                        tx_hash=txid,
                        from_address=from_addr,
                        to_address=address,
                        block_number=block_height,
                        confirmations=confirmations,
                        log_index=vout_idx,
                    )
                )
        return transfers


class SolanaExplorer(SolanaClient):
    """Solana JSON-RPC scanner for incoming native SOL transfers."""

    def __init__(self, settings: Settings, chain: ChainDef) -> None:
        super().__init__(settings)
        self.chain = chain

    async def incoming(self, address: str) -> list[IncomingTransfer]:
        sigs = await self.get_signatures_for_address(address, limit=25)
        transfers: list[IncomingTransfer] = []
        for entry in sigs:
            if not isinstance(entry, dict) or entry.get("err") is not None:
                continue
            sig = str(entry.get("signature") or "")
            if not sig:
                continue
            tx = await self.get_transaction(sig)
            if not tx:
                continue
            meta = tx.get("meta") or {}
            if meta.get("err") is not None:
                continue
            msg = (tx.get("transaction") or {}).get("message") or {}
            raw_keys = msg.get("accountKeys") or []
            keys = [k.get("pubkey", "") if isinstance(k, dict) else str(k) for k in raw_keys]
            if address not in keys:
                continue
            idx = keys.index(address)
            pre = meta.get("preBalances") or []
            post = meta.get("postBalances") or []
            if idx >= len(pre) or idx >= len(post):
                continue
            delta = int(post[idx]) - int(pre[idx])
            if delta <= 0:
                continue
            from_addr = keys[0] if keys and keys[0] != address else ""
            transfers.append(
                IncomingTransfer(
                    chain=self.chain.key,
                    asset=self.chain.native_symbol,
                    amount=from_base_units(delta, self.chain.native_decimals),
                    tx_hash=sig,
                    from_address=from_addr,
                    to_address=address,
                    block_number=int(tx.get("slot") or entry.get("slot") or 0),
                    confirmations=self.chain.confirmations,
                )
            )
        return transfers


def build_explorer(
    settings: Settings, chain: ChainDef
) -> EvmExplorer | TronExplorer | BitcoinExplorer | SolanaExplorer:
    if chain.kind == "evm":
        return EvmExplorer(settings, chain)
    if chain.kind == "btc":
        return BitcoinExplorer(settings, chain)
    if chain.kind == "solana":
        return SolanaExplorer(settings, chain)
    return TronExplorer(settings, chain)


__all__ = [
    "BitcoinExplorer",
    "EvmExplorer",
    "IncomingTransfer",
    "SolanaExplorer",
    "TronExplorer",
    "build_explorer",
    "from_base_units",
]
