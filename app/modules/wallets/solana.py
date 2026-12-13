"""Solana JSON-RPC client and SystemProgram transfer signing for custodial wallets."""

from __future__ import annotations

import base64
import struct
from typing import Any

from cryptography.hazmat.primitives.asymmetric import ed25519

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError, ValidationFailedError
from app.integrations.base import ProviderClient
from app.modules.wallets import hd

SYSTEM_PROGRAM_ID = b"\x00" * 32


def build_and_sign_sol_transfer(
    private_key: int,
    to_address: str,
    lamports: int,
    recent_blockhash: str,
) -> bytes:
    """Build and Ed25519-sign a legacy Solana SystemProgram::Transfer transaction."""
    if lamports <= 0:
        raise ValidationFailedError("Solana transfer amount must be positive")
    from_pubkey = hd.solana_public_key(private_key)
    to_pubkey = hd.base58_decode(to_address)
    if len(to_pubkey) != 32:
        raise ValidationFailedError("Invalid Solana destination address")
    blockhash_bytes = hd.base58_decode(recent_blockhash)
    if len(blockhash_bytes) != 32:
        raise ValidationFailedError("Invalid Solana recent blockhash")

    if to_pubkey == from_pubkey:
        accounts = [from_pubkey, SYSTEM_PROGRAM_ID]
        header = bytes([1, 0, 1])  # 1 signer, 0 readonly signed, 1 readonly unsigned
        dest_index = 0
        program_index = 1
    else:
        accounts = [from_pubkey, to_pubkey, SYSTEM_PROGRAM_ID]
        header = bytes([1, 0, 1])  # 1 signer (idx 0), 1 writable unsigned (idx 1), 1 readonly unsigned (idx 2)
        dest_index = 1
        program_index = 2

    # SystemProgram instruction index 2 = Transfer, followed by u64 little-endian lamports
    ix_data = struct.pack("<IQ", 2, lamports)
    instruction = (
        bytes([program_index])
        + bytes([2, 0, dest_index])  # 2 account indices: [0, dest_index]
        + bytes([len(ix_data)])
        + ix_data
    )

    message = (
        header
        + bytes([len(accounts)])
        + b"".join(accounts)
        + blockhash_bytes
        + bytes([1])  # 1 instruction
        + instruction
    )

    signer = ed25519.Ed25519PrivateKey.from_private_bytes(private_key.to_bytes(32, "big"))
    signature = signer.sign(message)
    return b"\x01" + signature + message


class SolanaClient(ProviderClient):
    """Solana JSON-RPC 2.0 client."""

    def __init__(self, settings: Settings) -> None:
        base = (settings.wallet_rpc_url_solana or settings.solana_rpc_url).strip()
        super().__init__("solana_wallet", base, timeout=20.0)

    async def rpc(self, method: str, params: list[Any] | None = None) -> Any:
        payload = await self.post_json(
            "",
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []},
        )
        if not isinstance(payload, dict):
            raise ExternalServiceError("Solana RPC returned invalid payload")
        if payload.get("error"):
            err = payload["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise ExternalServiceError(f"Solana RPC error: {msg}")
        return payload.get("result")

    async def get_balance(self, address: str) -> int:
        res = await self.rpc("getBalance", [address, {"commitment": "finalized"}])
        return int((res or {}).get("value") or 0)

    async def get_latest_blockhash(self) -> str:
        res = await self.rpc("getLatestBlockhash", [{"commitment": "finalized"}])
        blockhash = ((res or {}).get("value") or {}).get("blockhash")
        if not isinstance(blockhash, str) or not blockhash:
            raise ExternalServiceError("Solana RPC did not return a blockhash")
        return blockhash

    async def get_signatures_for_address(self, address: str, limit: int = 25) -> list[dict[str, Any]]:
        res = await self.rpc("getSignaturesForAddress", [address, {"limit": limit, "commitment": "finalized"}])
        return res if isinstance(res, list) else []

    async def get_transaction(self, signature: str) -> dict[str, Any] | None:
        res = await self.rpc(
            "getTransaction",
            [signature, {"encoding": "json", "commitment": "finalized", "maxSupportedTransactionVersion": 0}],
        )
        return res if isinstance(res, dict) else None

    async def get_signature_status(self, signature: str) -> dict[str, Any] | None:
        res = await self.rpc("getSignatureStatuses", [[signature], {"searchTransactionHistory": True}])
        values = (res or {}).get("value") or []
        return values[0] if values and isinstance(values[0], dict) else None

    async def send_transaction(self, raw_tx: bytes) -> str:
        encoded = base64.b64encode(raw_tx).decode("ascii")
        res = await self.rpc("sendTransaction", [encoded, {"encoding": "base64", "preflightCommitment": "confirmed"}])
        if not isinstance(res, str) or not res:
            raise ExternalServiceError("Solana RPC did not return a transaction signature")
        return res


__all__ = ["SolanaClient", "build_and_sign_sol_transfer"]
