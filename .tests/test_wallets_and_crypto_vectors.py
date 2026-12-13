"""Expanded unit tests for BIP-39/BIP-44 derivation, EVM/TRON addresses, EIP-1559/legacy tx signing, and wallet schemas."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from app.core.config import get_settings
from app.modules.wallets.chains import enabled_chains, get_chain, network_summary, require_chain
from app.modules.wallets.evm_tx import erc20_balance_data, erc20_transfer_data, rlp_encode, sign_eip1559, sign_legacy
from app.modules.wallets.hd import (
    base58check_decode,
    base58check_encode,
    checksum_address,
    derive_evm_account,
    derive_tron_account,
    entropy_to_mnemonic,
    evm_derivation_path,
    generate_mnemonic,
    is_valid_tron_address,
    keccak256,
    mnemonic_to_seed,
    validate_mnemonic,
)
from app.modules.wallets.schemas import WithdrawalCreate

TEST_MNEMONIC = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"


@pytest.mark.parametrize("strength", [128, 192, 256])
def test_mnemonic_generation_and_validation(strength: int) -> None:
    m = generate_mnemonic(strength)
    assert validate_mnemonic(m)
    seed = mnemonic_to_seed(m)
    assert len(seed) == 64


@pytest.mark.parametrize(
    "bad_mnemonic",
    [
        "",
        "abandon abandon abandon",
        "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon",
        "notaword abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about",
    ],
)
def test_invalid_mnemonics_rejected(bad_mnemonic: str) -> None:
    assert not validate_mnemonic(bad_mnemonic)


def test_entropy_to_mnemonic_deterministic() -> None:
    m = entropy_to_mnemonic(b"\x00" * 16)
    assert m == TEST_MNEMONIC


@pytest.mark.parametrize("index", [0, 1, 2, 5, 10])
def test_bip44_evm_and_tron_derivation_deterministic(index: int) -> None:
    seed = mnemonic_to_seed(TEST_MNEMONIC)
    a1 = derive_evm_account(seed, index)
    a2 = derive_evm_account(seed, index)
    assert a1.address == a2.address
    assert a1.address.startswith("0x")
    assert len(a1.address) == 42
    assert checksum_address(a1.address.lower()) == a1.address
    assert evm_derivation_path(index) == f"m/44'/60'/0'/0/{index}"

    t1 = derive_tron_account(seed, index)
    assert t1.address.startswith("T")
    assert is_valid_tron_address(t1.address)


def test_evm_distinct_indices_produce_distinct_addresses() -> None:
    seed = mnemonic_to_seed(TEST_MNEMONIC)
    addrs = {derive_evm_account(seed, i).address for i in range(6)}
    assert len(addrs) == 6


@pytest.mark.parametrize(
    ("addr", "valid"),
    [
        ("T9yD14Nj9j7xAB4dbGeiX9h8unkKHxuWwb", True),
        ("0x742d35Cc6634C0532925a3b844Bc454e4438f44e", False),
        ("Tinvalid", False),
        ("", False),
    ],
)
def test_tron_address_validation(addr: str, valid: bool) -> None:
    assert is_valid_tron_address(addr) is valid


def test_base58check_and_keccak256_roundtrip() -> None:
    payload = b"\x41" + b"\x11" * 20
    enc = base58check_encode(payload)
    assert base58check_decode(enc) == payload
    assert len(keccak256(b"quantachain")) == 32


@pytest.mark.parametrize("chain_key", ["ethereum", "bsc", "polygon", "tron"])
def test_chain_definitions_and_summaries(test_env, chain_key: str) -> None:  # type: ignore[no-untyped-def]
    ch = require_chain(chain_key)
    assert ch.key == chain_key
    assert get_chain(chain_key) is not None
    summary = network_summary(ch)
    assert summary["key"] == chain_key
    assert len(enabled_chains(get_settings())) >= 4


def test_evm_tx_signing_and_erc20_calldata() -> None:
    seed = mnemonic_to_seed(TEST_MNEMONIC)
    acct = derive_evm_account(seed, 0)
    priv_int = acct.private_key
    to = "0x742d35Cc6634C0532925a3b844Bc454e4438f44e"
    raw_legacy = sign_legacy(
        private_key=priv_int, chain_id=1, nonce=0, gas_price=20_000_000_000, gas_limit=21000, to=to, value=10**16
    )
    raw_1559 = sign_eip1559(
        private_key=priv_int,
        chain_id=1,
        nonce=1,
        max_priority_fee_per_gas=1_500_000_000,
        max_fee_per_gas=30_000_000_000,
        gas_limit=21000,
        to=to,
        value=10**16,
    )
    assert len(raw_legacy) > 60
    assert raw_1559.startswith(b"\x02")
    assert len(erc20_balance_data(to)) == 36
    assert len(erc20_transfer_data(to, 1_000_000)) == 68
    assert rlp_encode([1, b"abc"])


@pytest.mark.parametrize("bad_amount", [0.0, -1.5, math.nan, math.inf, -math.inf])
def test_withdrawal_schema_rejects_invalid_amounts(bad_amount: float) -> None:
    with pytest.raises(ValidationError):
        WithdrawalCreate(
            chain="ethereum",
            asset="ETH",
            amount=bad_amount,
            to_address="0x742d35Cc6634C0532925a3b844Bc454e4438f44e",
        )
