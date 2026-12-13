"""Custodial-wallet key derivation: BIP39 seed → BIP32 → chain addresses.

Implemented with only the libraries the project already depends on
(``cryptography`` for secp256k1 and ``pycryptodome`` for keccak-256), so the
wallet module adds no new runtime dependencies.

Security model
--------------
The master mnemonic (or raw seed) lives in the environment and is **never**
persisted. Each user is assigned a monotonically increasing ``derivation_index``;
their deposit address on a chain is derived deterministically from the master
seed and that index. Private keys are re-derived on demand, only to sign a
withdrawal, and are never written to the database or logs.

Paths follow BIP44: ``m / 44' / coin_type' / account' / change / index``.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import unicodedata
from dataclasses import dataclass

from cryptography.hazmat.primitives.asymmetric import ec, ed25519

from app.modules.wallets.wordlist import WORD_INDEX, WORDLIST

SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
HARDENED = 0x80000000
_CURVE = ec.SECP256K1()

# Well-known BIP39 test mnemonic (all-zero entropy); used by the unit tests.
TEST_MNEMONIC = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"


def mnemonic_to_seed(mnemonic: str, passphrase: str = "") -> bytes:
    """BIP39: PBKDF2-HMAC-SHA512 over the NFKD-normalised mnemonic."""
    phrase = unicodedata.normalize("NFKD", mnemonic.strip())
    salt = ("mnemonic" + unicodedata.normalize("NFKD", passphrase)).encode()
    return hashlib.pbkdf2_hmac("sha512", phrase.encode(), salt, 2048, dklen=64)


def seed_from_hex(seed_hex: str) -> bytes:
    """Accept a raw 128/256/512-bit seed supplied as hex (alternative to a mnemonic)."""
    raw = bytes.fromhex(seed_hex.strip().removeprefix("0x"))
    if len(raw) not in (16, 32, 64):
        raise ValueError("Seed hex must be 16, 32 or 64 bytes")
    return raw


VALID_STRENGTHS = (128, 160, 192, 224, 256)


def entropy_to_mnemonic(entropy: bytes) -> str:
    """BIP39: entropy ‖ SHA-256 checksum, split into 11-bit word indices."""
    if len(entropy) * 8 not in VALID_STRENGTHS:
        raise ValueError("Entropy must be 16, 20, 24, 28 or 32 bytes")
    checksum_bits = len(entropy) * 8 // 32
    checksum = hashlib.sha256(entropy).digest()
    bits = "".join(f"{byte:08b}" for byte in entropy)
    bits += "".join(f"{byte:08b}" for byte in checksum)[:checksum_bits]
    return " ".join(WORDLIST[int(bits[i : i + 11], 2)] for i in range(0, len(bits), 11))


def generate_mnemonic(strength: int = 128) -> str:
    """Generate a fresh BIP39 mnemonic (128 bits = 12 words, 256 bits = 24 words)."""
    if strength not in VALID_STRENGTHS:
        raise ValueError("Strength must be one of 128, 160, 192, 224, 256")
    return entropy_to_mnemonic(secrets.token_bytes(strength // 8))


def validate_mnemonic(mnemonic: str) -> bool:
    """Check the word count, vocabulary and checksum of a BIP39 mnemonic."""
    words = mnemonic.strip().split()
    if len(words) not in (12, 15, 18, 21, 24):
        return False
    try:
        indices = [WORD_INDEX[word] for word in words]
    except KeyError:
        return False
    bits = "".join(f"{index:011b}" for index in indices)
    entropy_bits = len(bits) * 32 // 33
    entropy = bytes(int(bits[i : i + 8], 2) for i in range(0, entropy_bits, 8))
    checksum = hashlib.sha256(entropy).digest()
    expected = "".join(f"{byte:08b}" for byte in checksum)[: len(bits) - entropy_bits]
    return bits[entropy_bits:] == expected


def _ser32(value: int) -> bytes:
    return value.to_bytes(4, "big")


def _ser256(value: int) -> bytes:
    return value.to_bytes(32, "big")


def master_key(seed: bytes) -> tuple[int, bytes]:
    """BIP32 master key: HMAC-SHA512(key="Bitcoin seed", data=seed)."""
    digest = hmac.new(b"Bitcoin seed", seed, hashlib.sha512).digest()
    key = int.from_bytes(digest[:32], "big")
    if key == 0 or key >= SECP256K1_N:
        raise ValueError("Invalid master key derived from seed")
    return key, digest[32:]


def compressed_public_key(private_key: int) -> bytes:
    numbers = ec.derive_private_key(private_key, _CURVE).public_key().public_numbers()
    prefix = b"\x02" if numbers.y & 1 == 0 else b"\x03"
    return prefix + _ser256(numbers.x)


def uncompressed_public_key(private_key: int) -> bytes:
    numbers = ec.derive_private_key(private_key, _CURVE).public_key().public_numbers()
    return b"\x04" + _ser256(numbers.x) + _ser256(numbers.y)


def _ckd_priv(key: int, chain_code: bytes, index: int) -> tuple[int, bytes]:
    if index >= HARDENED:
        data = b"\x00" + _ser256(key) + _ser32(index)
    else:
        data = compressed_public_key(key) + _ser32(index)
    digest = hmac.new(chain_code, data, hashlib.sha512).digest()
    tweak = int.from_bytes(digest[:32], "big")
    if tweak >= SECP256K1_N:
        raise ValueError("Derived tweak out of range")
    child = (tweak + key) % SECP256K1_N
    if child == 0:
        raise ValueError("Derived child key is zero")
    return child, digest[32:]


def derive_private_key(seed: bytes, path: str) -> int:
    """Derive a private key for a BIP32 path such as ``m/44'/60'/0'/0/0``."""
    segments = path.strip().split("/")
    if not segments or segments[0] != "m":
        raise ValueError(f"Path must start with 'm/': {path!r}")
    key, chain_code = master_key(seed)
    for segment in segments[1:]:
        hardened = segment.endswith("'") or segment.endswith("h")
        index = int(segment.rstrip("'hH"))
        if index < 0 or index >= HARDENED:
            raise ValueError(f"Invalid path segment: {segment!r}")
        if hardened:
            index += HARDENED
        key, chain_code = _ckd_priv(key, chain_code, index)
    return key


def evm_derivation_path(index: int) -> str:
    return f"m/44'/60'/0'/0/{index}"


def tron_derivation_path(index: int) -> str:
    return f"m/44'/195'/0'/0/{index}"


def btc_derivation_path(index: int) -> str:
    return f"m/84'/0'/0'/0/{index}"


def solana_derivation_path(index: int) -> str:
    return f"m/44'/501'/{index}'/0'"


# --------------------------------------------------------------- addresses
def keccak256(data: bytes) -> bytes:
    from Crypto.Hash import keccak

    hasher = keccak.new(digest_bits=256)
    hasher.update(data)
    return hasher.digest()


def evm_address(private_key: int) -> str:
    """EIP-55 checksummed EVM address (Ethereum, BSC, Polygon, …)."""
    raw = keccak256(uncompressed_public_key(private_key)[1:])[-20:].hex()
    return checksum_address(raw)


def checksum_address(address_hex: str) -> str:
    body = address_hex.lower().removeprefix("0x")
    digest = keccak256(body.encode()).hex()
    checksummed = "".join(c.upper() if int(digest[i], 16) >= 8 else c for i, c in enumerate(body))
    return "0x" + checksummed


_B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def base58_encode(data: bytes) -> str:
    number = int.from_bytes(data, "big")
    encoded = ""
    while number > 0:
        number, remainder = divmod(number, 58)
        encoded = _B58_ALPHABET[remainder] + encoded
    pad = 0
    for byte in data:
        if byte == 0:
            pad += 1
        else:
            break
    return "1" * pad + encoded


def base58_decode(value: str) -> bytes:
    number = 0
    for char in value:
        index = _B58_ALPHABET.find(char)
        if index < 0:
            raise ValueError("Invalid base58 character")
        number = number * 58 + index
    data = number.to_bytes((number.bit_length() + 7) // 8, "big") if number else b""
    pad = len(value) - len(value.lstrip("1"))
    return b"\x00" * pad + data


def base58check_encode(payload: bytes) -> str:
    checksum = hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
    return base58_encode(payload + checksum)


def tron_address(private_key: int) -> str:
    """TRON base58 address: base58check(0x41 ‖ keccak256(pubkey)[-20:])."""
    body = b"\x41" + keccak256(uncompressed_public_key(private_key)[1:])[-20:]
    return base58check_encode(body)


def base58check_decode(value: str) -> bytes:
    number = 0
    for char in value:
        index = _B58_ALPHABET.find(char)
        if index < 0:
            raise ValueError("Invalid base58 character")
        number = number * 58 + index
    data = number.to_bytes((number.bit_length() + 7) // 8, "big") if number else b""
    pad = len(value) - len(value.lstrip("1"))
    data = b"\x00" * pad + data
    if len(data) < 5:
        raise ValueError("Base58 value too short")
    payload, checksum = data[:-4], data[-4:]
    if hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4] != checksum:
        raise ValueError("Invalid base58 checksum")
    return payload


def is_valid_tron_address(address: str) -> bool:
    try:
        payload = base58check_decode(address)
    except ValueError:
        return False
    return len(payload) == 21 and payload[0] == 0x41


def tron_address_from_hex(address_hex: str) -> str:
    """Convert a ``41…`` / ``0x41…`` hex address to its base58 form (for comparisons)."""
    body = bytes.fromhex(address_hex.removeprefix("0x"))
    return base58check_encode(body)


def hash160(data: bytes) -> bytes:
    """RIPEMD-160(SHA-256(data)) used by Bitcoin P2PKH/P2WPKH."""
    from Crypto.Hash import RIPEMD160

    return RIPEMD160.new(hashlib.sha256(data).digest()).digest()


# ------------------------------------------------------- Bech32 / Bech32m
_BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_BECH32_CONST = 1
_BECH32M_CONST = 0x2BC830A3


def _bech32_polymod(values: list[int]) -> int:
    gen = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]
    chk = 1
    for value in values:
        top = chk >> 25
        chk = (chk & 0x1FFFFFF) << 5 ^ value
        for i in range(5):
            chk ^= gen[i] if ((top >> i) & 1) else 0
    return chk


def _bech32_hrp_expand(hrp: str) -> list[int]:
    return [ord(x) >> 5 for x in hrp] + [0] + [ord(x) & 31 for x in hrp]


def _convertbits(data: bytes | list[int], frombits: int, tobits: int, pad: bool = True) -> list[int] | None:
    acc = 0
    bits = 0
    ret: list[int] = []
    maxv = (1 << tobits) - 1
    max_acc = (1 << (frombits + tobits - 1)) - 1
    for value in data:
        if value < 0 or (value >> frombits):
            return None
        acc = ((acc << frombits) | value) & max_acc
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            ret.append((acc >> bits) & maxv)
    if pad:
        if bits:
            ret.append((acc << (tobits - bits)) & maxv)
    elif bits >= frombits or ((acc << (tobits - bits)) & maxv):
        return None
    return ret


def bech32_encode(hrp: str, witver: int, witprog: bytes) -> str:
    """Encode a SegWit (Bech32 for v0, Bech32m for v1+) witness program."""
    five_bit = _convertbits(witprog, 8, 5)
    if five_bit is None:
        raise ValueError("Invalid witness program")
    data = [witver, *five_bit]
    const = _BECH32_CONST if witver == 0 else _BECH32M_CONST
    polymod = _bech32_polymod(_bech32_hrp_expand(hrp) + data + [0, 0, 0, 0, 0, 0]) ^ const
    checksum = [(polymod >> 5 * (5 - i)) & 31 for i in range(6)]
    return hrp + "1" + "".join(_BECH32_CHARSET[d] for d in data + checksum)


def bech32_decode(addr: str) -> tuple[str, int, bytes] | None:
    """Decode a SegWit Bech32/Bech32m address to ``(hrp, witver, witprog)`` or ``None``."""
    if any(ord(x) < 33 or ord(x) > 126 for x in addr):
        return None
    if addr.lower() != addr and addr.upper() != addr:
        return None
    lower = addr.lower()
    pos = lower.rfind("1")
    if pos < 1 or pos + 7 > len(lower) or len(lower) > 90:
        return None
    hrp = lower[:pos]
    data_part = lower[pos + 1 :]
    if any(c not in _BECH32_CHARSET for c in data_part):
        return None
    data = [_BECH32_CHARSET.find(c) for c in data_part]
    polymod = _bech32_polymod(_bech32_hrp_expand(hrp) + data)
    if polymod == _BECH32_CONST:
        spec = 0
    elif polymod == _BECH32M_CONST:
        spec = 1
    else:
        return None
    if len(data) < 7:
        return None
    witver = data[0]
    if witver > 16:
        return None
    if (witver == 0 and spec != 0) or (witver > 0 and spec != 1):
        return None
    decoded = _convertbits(data[1:-6], 5, 8, False)
    if decoded is None or len(decoded) < 2 or len(decoded) > 40:
        return None
    if witver == 0 and len(decoded) not in (20, 32):
        return None
    return hrp, witver, bytes(decoded)


def btc_address(private_key: int) -> str:
    """BIP-84 native SegWit P2WPKH address (``bc1q…``)."""
    return bech32_encode("bc", 0, hash160(compressed_public_key(private_key)))


def is_valid_btc_address(address: str) -> bool:
    """Validate mainnet Bitcoin Bech32/Bech32m (``bc1…``) or Base58Check (``1…``, ``3…``)."""
    decoded = bech32_decode(address)
    if decoded is not None:
        hrp, witver, witprog = decoded
        if hrp != "bc":
            return False
        if witver == 0:
            return len(witprog) in (20, 32)
        if witver == 1:
            return len(witprog) == 32
        return False
    try:
        payload = base58check_decode(address)
    except ValueError:
        return False
    return len(payload) == 21 and payload[0] in (0x00, 0x05)


# ----------------------------------------------------- Solana (SLIP-0010)
def derive_ed25519_private_key(seed: bytes, path: str) -> bytes:
    """SLIP-0010 Ed25519 hardened hierarchical key derivation."""
    segments = path.strip().split("/")
    if not segments or segments[0] != "m":
        raise ValueError(f"Path must start with 'm/': {path!r}")
    digest = hmac.new(b"ed25519 seed", seed, hashlib.sha512).digest()
    key, chain_code = digest[:32], digest[32:]
    for segment in segments[1:]:
        if not (segment.endswith("'") or segment.endswith("h") or segment.endswith("H")):
            raise ValueError(f"SLIP-0010 Ed25519 requires hardened path segments: {segment!r}")
        index = int(segment.rstrip("'hH"))
        if index < 0 or index >= HARDENED:
            raise ValueError(f"Invalid path segment: {segment!r}")
        data = b"\x00" + key + _ser32(index + HARDENED)
        digest = hmac.new(chain_code, data, hashlib.sha512).digest()
        key, chain_code = digest[:32], digest[32:]
    return key


def solana_public_key(private_key: int) -> bytes:
    key_bytes = private_key.to_bytes(32, "big")
    return ed25519.Ed25519PrivateKey.from_private_bytes(key_bytes).public_key().public_bytes_raw()


def solana_address(private_key: int) -> str:
    return base58_encode(solana_public_key(private_key))


def is_valid_solana_address(address: str) -> bool:
    if not address or not (32 <= len(address) <= 44):
        return False
    try:
        raw = base58_decode(address)
    except ValueError:
        return False
    return len(raw) == 32


@dataclass(frozen=True)
class DerivedAccount:
    address: str
    private_key: int
    path: str


def derive_evm_account(seed: bytes, index: int) -> DerivedAccount:
    path = evm_derivation_path(index)
    key = derive_private_key(seed, path)
    return DerivedAccount(address=evm_address(key), private_key=key, path=path)


def derive_tron_account(seed: bytes, index: int) -> DerivedAccount:
    path = tron_derivation_path(index)
    key = derive_private_key(seed, path)
    return DerivedAccount(address=tron_address(key), private_key=key, path=path)


def derive_btc_account(seed: bytes, index: int) -> DerivedAccount:
    path = btc_derivation_path(index)
    key = derive_private_key(seed, path)
    return DerivedAccount(address=btc_address(key), private_key=key, path=path)


def derive_solana_account(seed: bytes, index: int) -> DerivedAccount:
    path = solana_derivation_path(index)
    key_bytes = derive_ed25519_private_key(seed, path)
    key = int.from_bytes(key_bytes, "big")
    return DerivedAccount(address=solana_address(key), private_key=key, path=path)


__all__ = [
    "SECP256K1_N",
    "TEST_MNEMONIC",
    "VALID_STRENGTHS",
    "DerivedAccount",
    "base58_decode",
    "base58_encode",
    "base58check_decode",
    "base58check_encode",
    "bech32_decode",
    "bech32_encode",
    "btc_address",
    "btc_derivation_path",
    "checksum_address",
    "compressed_public_key",
    "derive_btc_account",
    "derive_ed25519_private_key",
    "derive_evm_account",
    "derive_private_key",
    "derive_solana_account",
    "derive_tron_account",
    "entropy_to_mnemonic",
    "evm_address",
    "evm_derivation_path",
    "generate_mnemonic",
    "hash160",
    "is_valid_btc_address",
    "is_valid_solana_address",
    "is_valid_tron_address",
    "keccak256",
    "master_key",
    "mnemonic_to_seed",
    "seed_from_hex",
    "solana_address",
    "solana_derivation_path",
    "solana_public_key",
    "tron_address",
    "tron_address_from_hex",
    "tron_derivation_path",
    "uncompressed_public_key",
    "validate_mnemonic",
]
