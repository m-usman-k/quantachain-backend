"""TRON (TRX / TRC-20) client and transaction signing for custodial wallets.

TronGrid builds the unsigned transaction (including its ``txID`` = SHA-256 of the
serialized ``raw_data``); we only sign that 32-byte hash with secp256k1 and attach
the 65-byte ``r ‖ s ‖ v`` signature. This avoids hand-rolling protobuf.

The signature format (``v`` = recovery id, no ``+27``) and address encoding are
verified against ``tronpy`` in the unit tests.
"""

from __future__ import annotations

from typing import Any

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.integrations.base import ProviderClient
from app.modules.wallets import evm_tx
from app.modules.wallets.hd import base58check_decode

TRC20_TRANSFER = "transfer(address,uint256)"
TRC20_BALANCE_OF = "balanceOf(address)"


def _address_parameter(base58_address: str) -> str:
    """20-byte address (drop the 0x41 prefix) left-padded to 32 bytes, as hex."""
    return base58check_decode(base58_address).hex()[-40:].rjust(64, "0")


def trc20_transfer_parameter(to_address: str, amount: int) -> str:
    return _address_parameter(to_address) + format(amount, "x").rjust(64, "0")


def sign_transaction(private_key: int, transaction: dict[str, Any]) -> dict[str, Any]:
    """Attach a signature to an unsigned TronGrid transaction (mutates a copy)."""
    tx_id = str(transaction.get("txID") or "").removeprefix("0x")
    if len(tx_id) != 64:
        raise ExternalServiceError("TRON transaction is missing a valid txID")
    r, s, recovery_id = evm_tx.sign_digest(private_key, bytes.fromhex(tx_id))
    signature = r.to_bytes(32, "big") + s.to_bytes(32, "big") + bytes([recovery_id])
    return {**transaction, "signature": [signature.hex()]}


class TronClient(ProviderClient):
    """TronGrid REST wrapper bound to the configured node."""

    def __init__(self, settings: Settings) -> None:
        headers: dict[str, str] = {}
        if settings.tron_api_key:
            headers["TRON-PRO-API-KEY"] = settings.tron_api_key.get_secret_value()
        super().__init__("tron_wallet", settings.tron_api_url, headers=headers, timeout=25.0)
        self.fee_limit = settings.tron_fee_limit_sun

    async def current_block(self) -> int:
        payload = await self.post_json("/wallet/getnowblock")
        try:
            return int(payload["block_header"]["raw_data"]["number"])
        except (KeyError, TypeError, ValueError) as exc:  # pragma: no cover - upstream shape change
            raise ExternalServiceError("TronGrid returned an unexpected block shape") from exc

    async def native_balance(self, address: str) -> int:
        payload = await self.post_json("/wallet/getaccount", json={"address": address, "visible": True})
        return int(payload.get("balance") or 0)

    async def trc20_balance(self, address: str, contract: str) -> int:
        payload = await self.post_json(
            "/wallet/triggerconstantcontract",
            json={
                "owner_address": address,
                "contract_address": contract,
                "function_selector": TRC20_BALANCE_OF,
                "parameter": _address_parameter(address),
                "visible": True,
            },
        )
        results = payload.get("constant_result") or [""]
        try:
            return int(results[0] or "0", 16)
        except (ValueError, IndexError):
            return 0

    async def create_native_transfer(self, owner: str, to: str, amount_sun: int) -> dict[str, Any]:
        tx = await self.post_json(
            "/wallet/createtransaction",
            json={"owner_address": owner, "to_address": to, "amount": amount_sun, "visible": True},
        )
        return self._require_transaction(tx)

    async def create_trc20_transfer(self, owner: str, contract: str, to: str, amount: int) -> dict[str, Any]:
        payload = await self.post_json(
            "/wallet/triggersmartcontract",
            json={
                "owner_address": owner,
                "contract_address": contract,
                "function_selector": TRC20_TRANSFER,
                "parameter": trc20_transfer_parameter(to, amount),
                "fee_limit": self.fee_limit,
                "call_value": 0,
                "visible": True,
            },
        )
        if isinstance(payload, dict) and isinstance(payload.get("transaction"), dict):
            return self._require_transaction(payload["transaction"])
        raise ExternalServiceError("TronGrid did not return a TRC-20 transaction")

    async def broadcast(self, transaction: dict[str, Any]) -> str:
        payload = await self.post_json("/wallet/broadcasttransaction", json=transaction)
        if not isinstance(payload, dict) or not payload.get("result"):
            message = str((payload or {}).get("message") or (payload or {}).get("code") or "unknown error")
            raise ExternalServiceError(f"TRON broadcast failed: {message}")
        return str(transaction.get("txID") or "")

    async def transaction_info(self, tx_id: str) -> dict[str, Any]:
        payload = await self.post_json("/wallet/gettransactioninfobyid", json={"value": tx_id})
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _require_transaction(payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict) or "txID" not in payload or "raw_data" not in payload:
            raise ExternalServiceError("TronGrid returned an unexpected transaction shape")
        return payload


__all__ = ["TronClient", "sign_transaction", "trc20_transfer_parameter"]
