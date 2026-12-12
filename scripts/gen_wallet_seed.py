"""Generate and inspect custodial-wallet secrets (Module: wallets).

Everything is printed to the terminal only - nothing is written to disk.

Examples
--------
python -m scripts.gen_wallet_seed                 # 24-word master mnemonic + sample addresses
python -m scripts.gen_wallet_seed --words 12
python -m scripts.gen_wallet_seed --check "word1 word2 ... word12"
python -m scripts.gen_wallet_seed --hot-wallets   # fresh EVM/TRON hot-wallet keys
python -m scripts.gen_wallet_seed --seed-hex      # also print the raw BIP39 seed
python -m scripts.gen_wallet_seed --json          # machine-readable

Put the mnemonic in ``WALLET_MASTER_MNEMONIC`` (or the seed hex in
``WALLET_MASTER_SEED_HEX``), the hot-wallet keys in
``WALLET_EVM_HOT_WALLET_PRIVATE_KEY`` / ``WALLET_TRON_HOT_WALLET_PRIVATE_KEY``.
"""

from __future__ import annotations

import argparse
import json
import secrets
from typing import Any

from app.modules.wallets import hd

WORD_STRENGTH = {12: 128, 24: 256}


def sample_addresses(seed: bytes) -> dict[str, str]:
    """First deposit address per address family (index 0) - a sanity check for the seed."""
    return {
        "evm": hd.derive_evm_account(seed, 0).address,
        "tron": hd.derive_tron_account(seed, 0).address,
    }


def hot_wallets() -> dict[str, dict[str, str]]:
    """Fresh random hot-wallet keypairs (one EVM key reused across EVM chains, one TRON key)."""
    evm_key = secrets.randbelow(hd.SECP256K1_N - 1) + 1
    tron_key = secrets.randbelow(hd.SECP256K1_N - 1) + 1
    return {
        "evm": {"private_key": "0x" + format(evm_key, "064x"), "address": hd.evm_address(evm_key)},
        "tron": {"private_key": format(tron_key, "064x"), "address": hd.tron_address(tron_key)},
    }


def _print_human(payload: dict[str, Any]) -> None:
    print("\n" + "=" * 68)
    print("  QUANTACHAIN WALLET SECRETS - HANDLE WITH CARE")
    print("=" * 68)
    if "mnemonic" in payload:
        print("\nMaster mnemonic (WALLET_MASTER_MNEMONIC):\n")
        print("  " + payload["mnemonic"])
    if "seed_hex" in payload:
        print("\nRaw seed (WALLET_MASTER_SEED_HEX):\n")
        print("  " + payload["seed_hex"])
    if "sample_addresses" in payload:
        print("\nFirst deposit address per family (index 0):")
        for family, address in payload["sample_addresses"].items():
            print(f"  {family.upper():<5} {address}")
    if "hot_wallets" in payload:
        print("\nHot wallets:")
        for family, keys in payload["hot_wallets"].items():
            print(f"  {family.upper():<5} address {keys['address']}")
            print(f"        private key {keys['private_key']}")
    print("\n" + "-" * 68)
    print("  * Keep these values in the backend .env only - never in git.")
    print("  * Back the mnemonic up offline. Changing it orphans all funds.")
    print("  * Fund each hot wallet with native gas before enabling withdrawals/sweeps.")
    print("=" * 68 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate custodial-wallet secrets (printed only, never written)")
    parser.add_argument("--words", type=int, choices=(12, 24), default=24, help="Mnemonic length (default 24)")
    parser.add_argument("--check", metavar="MNEMONIC", help="Validate an existing mnemonic and show its addresses")
    parser.add_argument("--hot-wallets", action="store_true", help="Also generate fresh EVM/TRON hot-wallet keys")
    parser.add_argument("--seed-hex", action="store_true", help="Also print the raw BIP39 seed hex")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of formatted text")
    args = parser.parse_args()

    if args.check:
        mnemonic = args.check.strip()
        if not hd.validate_mnemonic(mnemonic):
            raise SystemExit("Invalid mnemonic: bad word count, unknown word, or checksum mismatch.")
        payload: dict[str, Any] = {
            "mnemonic": mnemonic,
            "sample_addresses": sample_addresses(hd.mnemonic_to_seed(mnemonic)),
        }
    else:
        mnemonic = hd.generate_mnemonic(WORD_STRENGTH[args.words])
        seed = hd.mnemonic_to_seed(mnemonic)
        payload = {
            "mnemonic": mnemonic,
            "words": args.words,
            "sample_addresses": sample_addresses(seed),
        }
        if args.seed_hex:
            payload["seed_hex"] = seed.hex()
    if args.hot_wallets:
        payload["hot_wallets"] = hot_wallets()

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        _print_human(payload)


if __name__ == "__main__":
    main()
