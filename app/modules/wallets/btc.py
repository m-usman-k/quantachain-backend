"""Bitcoin (P2WPKH / BIP-143) client and transaction signing for custodial wallets."""

from __future__ import annotations

import hashlib
import struct
from typing import Any

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError, ValidationFailedError
from app.integrations.base import ProviderClient
from app.modules.wallets import evm_tx, hd

DUST_LIMIT_SATS = 546


def _dsha256(data: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def _varint(n: int) -> bytes:
    if n < 0xFD:
        return struct.pack("<B", n)
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xFFFFFFFF:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


def _der_encode_sig(r: int, s: int) -> bytes:
    def _encode_int(v: int) -> bytes:
        b = v.to_bytes((v.bit_length() + 7) // 8 or 1, "big")
        if b[0] & 0x80:
            b = b"\x00" + b
        return b"\x02" + bytes([len(b)]) + b

    body = _encode_int(r) + _encode_int(s)
    return b"\x30" + bytes([len(body)]) + body


def script_pubkey_for_address(address: str) -> bytes:
    """Build the output ScriptPubKey for a mainnet Bitcoin address."""
    decoded = hd.bech32_decode(address)
    if decoded is not None:
        hrp, witver, witprog = decoded
        if hrp != "bc":
            raise ValidationFailedError(f"Unsupported Bitcoin HRP: {hrp}")
        op_ver = 0x00 if witver == 0 else (0x50 + witver)
        return bytes([op_ver, len(witprog)]) + witprog

    payload = hd.base58check_decode(address)
    if len(payload) != 21:
        raise ValidationFailedError("Invalid Bitcoin address")
    version, h160 = payload[0], payload[1:]
    if version == 0x00:
        return b"\x76\xa9\x14" + h160 + b"\x88\xac"
    if version == 0x05:
        return b"\xa9\x14" + h160 + b"\x87"
    raise ValidationFailedError("Unsupported Bitcoin address version")


def build_and_sign_p2wpkh(
    private_key: int,
    utxos: list[dict[str, Any]],
    to_address: str,
    amount_sats: int,
    fee_rate_sat_vb: int = 10,
) -> bytes:
    """Select confirmed UTXOs and build/sign a BIP-143 P2WPKH SegWit transaction."""
    if amount_sats <= 0:
        raise ValidationFailedError("Bitcoin amount must be positive")
    if not utxos:
        raise ValidationFailedError("No confirmed Bitcoin UTXOs available")

    pubkey = hd.compressed_public_key(private_key)
    pubkey_hash = hd.hash160(pubkey)
    sender_script = b"\x00\x14" + pubkey_hash
    script_code = b"\x19\x76\xa9\x14" + pubkey_hash + b"\x88\xac"
    dest_script = script_pubkey_for_address(to_address)

    sorted_utxos = sorted(utxos, key=lambda u: int(u.get("value") or 0), reverse=True)
    selected: list[dict[str, Any]] = []
    total_in = 0
    fee = 0
    for utxo in sorted_utxos:
        val = int(utxo.get("value") or 0)
        if val <= 0:
            continue
        selected.append(utxo)
        total_in += val
        est_vsize = 11 + 68 * len(selected) + 31 * 2
        fee = max(141, est_vsize * max(1, fee_rate_sat_vb))
        if total_in >= amount_sats + fee:
            break

    if total_in < amount_sats + fee:
        raise ValidationFailedError(
            f"Insufficient Bitcoin balance (have {total_in} sats, need {amount_sats + fee} sats incl. fee)"
        )

    outputs: list[tuple[int, bytes]] = [(amount_sats, dest_script)]
    change = total_in - amount_sats - fee
    if change >= DUST_LIMIT_SATS:
        outputs.append((change, sender_script))

    outpoints = b"".join(bytes.fromhex(str(u["txid"]))[::-1] + struct.pack("<I", int(u["vout"])) for u in selected)
    hash_prevouts = _dsha256(outpoints)
    hash_sequence = _dsha256(b"\xff\xff\xff\xff" * len(selected))
    outputs_bytes = b"".join(struct.pack("<Q", val) + _varint(len(spk)) + spk for val, spk in outputs)
    hash_outputs = _dsha256(outputs_bytes)

    witnesses: list[bytes] = []
    for utxo in selected:
        outpoint = bytes.fromhex(str(utxo["txid"]))[::-1] + struct.pack("<I", int(utxo["vout"]))
        val = int(utxo["value"])
        preimage = (
            struct.pack("<I", 2)
            + hash_prevouts
            + hash_sequence
            + outpoint
            + script_code
            + struct.pack("<Q", val)
            + struct.pack("<I", 0xFFFFFFFF)
            + hash_outputs
            + struct.pack("<I", 0)
            + struct.pack("<I", 1)  # SIGHASH_ALL
        )
        sighash = _dsha256(preimage)
        r, s, _ = evm_tx.sign_digest(private_key, sighash)
        sig = _der_encode_sig(r, s) + b"\x01"
        witnesses.append(b"\x02" + _varint(len(sig)) + sig + _varint(len(pubkey)) + pubkey)

    inputs_bytes = b"".join(
        bytes.fromhex(str(u["txid"]))[::-1] + struct.pack("<I", int(u["vout"])) + b"\x00\xff\xff\xff\xff"
        for u in selected
    )
    return (
        struct.pack("<I", 2)
        + b"\x00\x01"
        + _varint(len(selected))
        + inputs_bytes
        + _varint(len(outputs))
        + outputs_bytes
        + b"".join(witnesses)
        + struct.pack("<I", 0)
    )


class BitcoinClient(ProviderClient):
    """Mempool.space / Blockstream Esplora REST client."""

    def __init__(self, settings: Settings) -> None:
        base = (settings.wallet_rpc_url_bitcoin or settings.bitcoin_api_url).strip()
        super().__init__("bitcoin_wallet", base, timeout=20.0)

    async def tip_height(self) -> int:
        response = await self.request("GET", "/blocks/tip/height")
        try:
            return int(response.text.strip())
        except ValueError as exc:
            raise ExternalServiceError("Bitcoin explorer returned invalid tip height") from exc

    async def address_balance(self, address: str) -> int:
        payload = await self.get_json(f"/address/{address}")
        stats = (payload or {}).get("chain_stats") or {}
        funded = int(stats.get("funded_txo_sum") or 0)
        spent = int(stats.get("spent_txo_sum") or 0)
        return max(0, funded - spent)

    async def utxos(self, address: str) -> list[dict[str, Any]]:
        payload = await self.get_json(f"/address/{address}/utxo")
        if not isinstance(payload, list):
            return []
        return [u for u in payload if isinstance(u, dict) and (u.get("status") or {}).get("confirmed")]

    async def recommended_fee_rate(self) -> int:
        try:
            payload = await self.get_json("/v1/fees/recommended")
            return max(1, int((payload or {}).get("halfHourFee") or 10))
        except ExternalServiceError:
            return 10

    async def transaction(self, txid: str) -> dict[str, Any] | None:
        payload = await self.get_json(f"/tx/{txid}")
        return payload if isinstance(payload, dict) else None

    async def broadcast(self, raw_hex: str) -> str:
        response = await self.request("POST", "/tx", content=raw_hex, headers={"Content-Type": "text/plain"})
        txid = response.text.strip()
        if len(txid) != 64:
            raise ExternalServiceError(f"Bitcoin broadcast returned unexpected txid: {txid[:80]}")
        return txid


__all__ = ["BitcoinClient", "build_and_sign_p2wpkh", "script_pubkey_for_address"]
