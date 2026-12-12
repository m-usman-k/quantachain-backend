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

from dataclasses import dataclass
from decimal import Decimal

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.integrations.base import ProviderClient
from app.modules.wallets.chains import ChainDef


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

        payload = await self.get_json(
            f"/v1/accounts/{address}/transactions/trc20",
            params={"only_to": "true", "limit": "200"},
        )
        for row in payload.get("data", []) if isinstance(payload, dict) else []:
            info = row.get("token_info") or {}
            contract = str(info.get("address") or "").lower()
            token = tokens.get(contract)
            if token is None:
                continue
            block = int(row.get("block") or 0)
            transfers.append(
                IncomingTransfer(
                    chain=self.chain.key,
                    asset=token.symbol,
                    amount=from_base_units(row.get("value") or 0, token.decimals),
                    tx_hash=str(row.get("transaction_id") or ""),
                    from_address=str(row.get("from") or "").lower(),
                    to_address=str(row.get("to") or "").lower(),
                    block_number=block,
                    confirmations=max(0, head - block),
                )
            )

        native = await self.get_json(f"/v1/accounts/{address}/transactions", params={"only_to": "true", "limit": "200"})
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
        return transfers


def build_explorer(settings: Settings, chain: ChainDef) -> EvmExplorer | TronExplorer:
    if chain.kind == "evm":
        return EvmExplorer(settings, chain)
    return TronExplorer(settings, chain)


__all__ = ["EvmExplorer", "IncomingTransfer", "TronExplorer", "build_explorer", "from_base_units"]
