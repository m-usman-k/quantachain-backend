"""Minimal EVM transaction encoding and signing (EIP-1559), dependency-free.

Only the primitives already in the project are used: ``hashlib``/``hmac`` for
RFC 6979 deterministic ECDSA and ``pycryptodome`` for keccak-256. The signing
math is verified against ``eth-account`` in the unit tests, so no audited-crypto
dependency is added to the project.

Scope: EIP-1559 (type 0x02) native transfers and ERC-20 ``transfer`` calls — the
only two operations a custodial withdrawal needs.
"""

from __future__ import annotations

import hashlib
import hmac

from app.modules.wallets.hd import keccak256

# secp256k1 domain parameters
P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
G = (GX, GY)

Point = tuple[int, int] | None

ERC20_TRANSFER_SELECTOR = bytes.fromhex("a9059cbb")
ERC20_BALANCE_OF_SELECTOR = bytes.fromhex("70a08231")


def _point_add(p1: Point, p2: Point) -> Point:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2 and (y1 + y2) % P == 0:
        return None
    if p1 == p2:
        lam = (3 * x1 * x1) * pow(2 * y1, -1, P) % P
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (lam * lam - x1 - x2) % P
    y3 = (lam * (x1 - x3) - y1) % P
    return (x3, y3)


def _point_mul(k: int, point: Point) -> Point:
    result: Point = None
    addend = point
    while k:
        if k & 1:
            result = _point_add(result, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return result


def _rfc6979_k(private_key: int, digest: bytes) -> int:
    """Deterministic nonce per RFC 6979 (HMAC-SHA256)."""
    x = private_key.to_bytes(32, "big")
    z = (int.from_bytes(digest, "big") % N).to_bytes(32, "big")
    v = b"\x01" * 32
    k = b"\x00" * 32
    k = hmac.new(k, v + b"\x00" + x + z, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    k = hmac.new(k, v + b"\x01" + x + z, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    while True:
        v = hmac.new(k, v, hashlib.sha256).digest()
        candidate = int.from_bytes(v, "big")
        if 1 <= candidate < N:
            return candidate
        k = hmac.new(k, v + b"\x00", hashlib.sha256).digest()
        v = hmac.new(k, v, hashlib.sha256).digest()


def sign_digest(private_key: int, digest: bytes) -> tuple[int, int, int]:
    """ECDSA over secp256k1 with low-s normalisation. Returns ``(r, s, recovery_id)``."""
    z = int.from_bytes(digest, "big")
    while True:
        k = _rfc6979_k(private_key, digest)
        point = _point_mul(k, G)
        if point is None:  # pragma: no cover - impossible for valid k
            continue
        r = point[0] % N
        if r == 0:
            continue
        s = (pow(k, -1, N) * (z + r * private_key)) % N
        if s == 0:
            continue
        recovery_id = (point[1] & 1) | (2 if point[0] >= N else 0)
        if s > N // 2:
            s = N - s
            recovery_id ^= 1
        return r, s, recovery_id


# --------------------------------------------------------------------- RLP
def _rlp_encode_bytes(value: bytes) -> bytes:
    if len(value) == 1 and value[0] < 0x80:
        return value
    if len(value) < 56:
        return bytes([0x80 + len(value)]) + value
    length = len(value).to_bytes((len(value).bit_length() + 7) // 8, "big")
    return bytes([0xB7 + len(length)]) + length + value


def _rlp_encode_list(items: list[bytes]) -> bytes:
    payload = b"".join(items)
    if len(payload) < 56:
        return bytes([0xC0 + len(payload)]) + payload
    length = len(payload).to_bytes((len(payload).bit_length() + 7) // 8, "big")
    return bytes([0xF7 + len(length)]) + length + payload


def rlp_encode(item: bytes | int | list) -> bytes:
    if isinstance(item, bytes):
        return _rlp_encode_bytes(item)
    if isinstance(item, int):
        return _rlp_encode_bytes(item.to_bytes((item.bit_length() + 7) // 8, "big"))
    return _rlp_encode_list([rlp_encode(entry) for entry in item])


# ------------------------------------------------------------ transactions
def _int_to_bytes(value: int, length: int = 0) -> bytes:
    if value == 0:
        return b""
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    if length:
        return raw.rjust(length, b"\x00")
    return raw


def erc20_transfer_data(to_address: str, amount_base_units: int) -> bytes:
    recipient = bytes.fromhex(to_address.removeprefix("0x").rjust(40, "0"))
    return ERC20_TRANSFER_SELECTOR + recipient.rjust(32, b"\x00") + _int_to_bytes(amount_base_units, 32)


def erc20_balance_data(holder: str) -> bytes:
    address = bytes.fromhex(holder.removeprefix("0x").rjust(40, "0"))
    return ERC20_BALANCE_OF_SELECTOR + address.rjust(32, b"\x00")


def sign_eip1559(
    *,
    private_key: int,
    chain_id: int,
    nonce: int,
    max_priority_fee_per_gas: int,
    max_fee_per_gas: int,
    gas_limit: int,
    to: str,
    value: int,
    data: bytes = b"",
) -> bytes:
    """Return the raw (0x02-prefixed) signed transaction bytes."""
    to_bytes = bytes.fromhex(to.removeprefix("0x"))
    unsigned = [
        chain_id,
        nonce,
        max_priority_fee_per_gas,
        max_fee_per_gas,
        gas_limit,
        to_bytes,
        value,
        data,
        [],  # access list
    ]
    digest = keccak256(b"\x02" + rlp_encode(unsigned))
    r, s, recovery_id = sign_digest(private_key, digest)
    signed = [*unsigned, recovery_id, r, s]
    return b"\x02" + rlp_encode(signed)


def sign_legacy(
    *,
    private_key: int,
    chain_id: int,
    nonce: int,
    gas_price: int,
    gas_limit: int,
    to: str,
    value: int,
    data: bytes = b"",
) -> bytes:
    """EIP-155 legacy transaction (for chains without EIP-1559 support)."""
    to_bytes = bytes.fromhex(to.removeprefix("0x"))
    unsigned = [nonce, gas_price, gas_limit, to_bytes, value, data, chain_id, 0, 0]
    digest = keccak256(rlp_encode(unsigned))
    r, s, recovery_id = sign_digest(private_key, digest)
    v = recovery_id + 35 + 2 * chain_id
    signed = [nonce, gas_price, gas_limit, to_bytes, value, data, v, r, s]
    return rlp_encode(signed)


__all__ = [
    "ERC20_BALANCE_OF_SELECTOR",
    "ERC20_TRANSFER_SELECTOR",
    "G",
    "N",
    "P",
    "erc20_balance_data",
    "erc20_transfer_data",
    "rlp_encode",
    "sign_digest",
    "sign_eip1559",
    "sign_legacy",
]
