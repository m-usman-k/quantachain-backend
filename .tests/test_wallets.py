"""Custodial wallet: HD derivation, EVM signing, and the wallet API/ledger."""

from __future__ import annotations

import pytest
from conftest import API, bearer, register

from app.core.config import get_settings
from app.core.exceptions import ValidationFailedError
from app.modules.wallets import evm_tx, hd, tron
from app.modules.wallets.chains import require_chain
from app.modules.wallets.models import WithdrawalStatus
from app.modules.wallets.service import WalletService, index_for_user

# Signed independently with eth-account (see the module docstring); the test
# suite has no crypto dependency, so the expected bytes are embedded here.
EXPECTED_EIP1559_RAW = (
    "02f873010984773594008506fc23ac00825208943535353535353535353535353535353535353535880de0b6b3a764000080c0"
    "80a02b03b67e070f45175ce9d07c4512720168bd468a24edb6997977a53d48c87a12a0733d775fdd689d306e08ac8ab399"
    "f34b5a0253b47ed81b8bf2d2a6ea607fcac7"
)
PRIVATE_KEY = 0x4646464646464646464646464646464646464646464646464646464646464646


def test_mnemonic_generation_and_validation() -> None:
    assert hd.entropy_to_mnemonic(bytes(16)) == hd.TEST_MNEMONIC
    assert hd.validate_mnemonic(hd.TEST_MNEMONIC)
    for strength in (128, 256):
        mnemonic = hd.generate_mnemonic(strength)
        assert len(mnemonic.split()) == strength // 32 * 3
        assert hd.validate_mnemonic(mnemonic)
    assert not hd.validate_mnemonic(hd.TEST_MNEMONIC.replace("about", "abandon"))
    assert not hd.validate_mnemonic("not a real mnemonic")


def test_hd_derivation_matches_bip44_vectors() -> None:
    seed = hd.mnemonic_to_seed(hd.TEST_MNEMONIC)
    assert seed.hex().startswith("5eb00bbddcf06908")
    assert hd.derive_evm_account(seed, 0).address == "0x9858EfFD232B4033E47d90003D41EC34EcaEda94"
    assert hd.derive_evm_account(seed, 1).address == "0x6Fac4D18c912343BF86fa7049364Dd4E424Ab9C0"
    assert hd.derive_tron_account(seed, 0).address == "TUEZSdKsoDHQMeZwihtdoBiN46zxhGWYdH"
    assert hd.is_valid_tron_address("TUEZSdKsoDHQMeZwihtdoBiN46zxhGWYdH")
    assert not hd.is_valid_tron_address("TUEZSdKsoDHQMeZwihtdoBiN46zxhGWYdX")


def test_evm_signer_matches_reference_vector() -> None:
    raw = evm_tx.sign_eip1559(
        private_key=PRIVATE_KEY,
        chain_id=1,
        nonce=9,
        max_priority_fee_per_gas=2_000_000_000,
        max_fee_per_gas=30_000_000_000,
        gas_limit=21_000,
        to="0x3535353535353535353535353535353535353535",
        value=10**18,
    )
    assert raw.hex() == EXPECTED_EIP1559_RAW


async def test_wallet_addresses_are_derived_and_stable(client, user_account) -> None:  # type: ignore[no-untyped-def]
    headers = user_account["headers"]
    first = await client.get(f"{API}/wallets/ethereum/address", headers=headers)
    assert first.status_code == 200, first.text
    address = first.json()["address"]
    assert address.startswith("0x") and len(address) == 42
    expected = hd.derive_evm_account(
        get_settings().wallet_seed(), index_for_user(user_account["user"]["id"])
    ).address
    assert address == expected
    again = await client.get(f"{API}/wallets/ethereum/address", headers=headers)
    assert again.json()["address"] == address

    tron = await client.get(f"{API}/wallets/tron/address", headers=headers)
    assert tron.json()["address"].startswith("T")


async def test_wallets_listing_and_summary(client, user_account) -> None:  # type: ignore[no-untyped-def]
    headers = user_account["headers"]
    wallets = await client.get(f"{API}/wallets", headers=headers)
    assert wallets.status_code == 200
    body = wallets.json()
    assert any(w["chain"] == "ethereum" and w["asset"] == "USDT" for w in body)
    assert all(w["total"] == 0 for w in body)
    networks = await client.get(f"{API}/wallets/networks", headers=headers)
    assert {n["key"] for n in networks.json()} >= {"ethereum", "bsc", "tron"}
    summary = await client.get(f"{API}/wallets/summary", headers=headers)
    assert summary.json()["enabled"] is True


async def test_deposit_credit_is_idempotent(client, db, user_account) -> None:  # type: ignore[no-untyped-def]
    user_id = user_account["user"]["id"]
    service = WalletService(db, get_settings())
    first = await service.credit(
        user_id, "ethereum", "USDT", 25.0, dedupe_key="dep:test:1", tx_hash="0xdeadbeef"
    )
    assert first is not None
    duplicate = await service.credit(
        user_id, "ethereum", "USDT", 25.0, dedupe_key="dep:test:1", tx_hash="0xdeadbeef"
    )
    assert duplicate is None
    account = await service.balance(user_id, "ethereum", "USDT")
    assert account is not None and account.available == 25.0

    ledger = await client.get(f"{API}/wallets/transactions", headers=user_account["headers"])
    assert ledger.json()["total"] == 1
    assert ledger.json()["items"][0]["type"] == "deposit"


async def _approve_kyc(db, user_id: str) -> None:  # type: ignore[no-untyped-def]
    from app.modules.auth.models import KycStatus
    from app.modules.auth.repository import UserRepository

    await UserRepository(db).update(user_id, {"kyc_status": str(KycStatus.APPROVED)})


async def test_withdrawal_validation_and_cancel(client, db, user_account) -> None:  # type: ignore[no-untyped-def]
    user_id = user_account["user"]["id"]
    headers = user_account["headers"]
    await _approve_kyc(db, user_id)
    service = WalletService(db, get_settings())
    await service.credit(user_id, "ethereum", "USDT", 100.0, dedupe_key="dep:wd:1")

    bad = await client.post(
        f"{API}/wallets/withdrawals",
        json={"chain": "ethereum", "asset": "USDT", "amount": 10, "to_address": "not-an-address"},
        headers=headers,
    )
    assert bad.status_code == 422

    too_much = await client.post(
        f"{API}/wallets/withdrawals",
        json={"chain": "ethereum", "asset": "USDT", "amount": 500, "to_address": "0x3535353535353535353535353535353535353535"},
        headers=headers,
    )
    assert too_much.status_code == 422 and "Insufficient" in too_much.json()["error"]["message"]

    created = await client.post(
        f"{API}/wallets/withdrawals",
        json={"chain": "ethereum", "asset": "USDT", "amount": 40, "to_address": "0x3535353535353535353535353535353535353535"},
        headers=headers,
    )
    assert created.status_code == 201, created.text
    assert created.json()["status"] == "pending"
    account = await service.balance(user_id, "ethereum", "USDT")
    assert account is not None and account.available == 60.0 and account.locked == 40.0

    canceled = await client.delete(f"{API}/wallets/withdrawals/{created.json()['id']}", headers=headers)
    assert canceled.status_code == 200 and canceled.json()["status"] == "canceled"
    account = await service.balance(user_id, "ethereum", "USDT")
    assert account is not None and account.available == 100.0 and account.locked == 0.0


async def test_withdrawal_admin_approve_broadcast_and_confirm(
    client, db, user_account, admin_account, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    from app.modules.wallets import service as service_module

    user_id = user_account["user"]["id"]
    await _approve_kyc(db, user_id)
    service = WalletService(db, get_settings())
    await service.credit(user_id, "ethereum", "USDT", 50.0, dedupe_key="dep:wd:2")
    created = await client.post(
        f"{API}/wallets/withdrawals",
        json={"chain": "ethereum", "asset": "USDT", "amount": 20, "to_address": "0x3535353535353535353535353535353535353535"},
        headers=user_account["headers"],
    )
    withdrawal_id = created.json()["id"]

    # Reject path unlocks funds.
    rejected = await client.post(
        f"{API}/wallets/admin/withdrawals/{withdrawal_id}/decision",
        json={"approve": False, "note": "AML review"},
        headers=admin_account["headers"],
    )
    assert rejected.status_code == 200 and rejected.json()["status"] == "rejected"
    account = await service.balance(user_id, "ethereum", "USDT")
    assert account is not None and account.locked == 0.0 and account.available == 50.0

    # Approve path broadcasts (signing/broadcast stubbed - no network in tests).
    again = await client.post(
        f"{API}/wallets/withdrawals",
        json={"chain": "ethereum", "asset": "USDT", "amount": 20, "to_address": "0x3535353535353535353535353535353535353535"},
        headers=user_account["headers"],
    )
    second_id = again.json()["id"]

    async def fake_broadcast(self, request, chain):  # type: ignore[no-untyped-def]
        return "0x" + "ab" * 32

    monkeypatch.setattr(WalletService, "_broadcast_evm", fake_broadcast)
    approved = await client.post(
        f"{API}/wallets/admin/withdrawals/{second_id}/decision",
        json={"approve": True},
        headers=admin_account["headers"],
    )
    assert approved.status_code == 200 and approved.json()["status"] == "broadcast"

    class FakeRpc:
        def __init__(self, url, **kwargs):  # type: ignore[no-untyped-def]
            pass

        async def aclose(self) -> None:
            pass

        async def receipt(self, tx_hash):  # type: ignore[no-untyped-def]
            return {"status": "0x1", "blockNumber": "0x10"}

        async def call(self, method, params=None):  # type: ignore[no-untyped-def]
            return hex(0x20)

    monkeypatch.setattr(service_module, "EvmRpc", FakeRpc)
    result = await WalletService(db, get_settings()).confirm_withdrawals()
    assert result["confirmed"] == 1
    account = await service.balance(user_id, "ethereum", "USDT")
    assert account is not None and account.locked == 0.0 and account.available == 30.0

    listing = await client.get(f"{API}/wallets/withdrawals", headers=user_account["headers"])
    statuses = {w["id"]: w["status"] for w in listing.json()["items"]}
    assert statuses[second_id] == WithdrawalStatus.CONFIRMED.value


async def test_ownership_isolation(client, db, user_account) -> None:  # type: ignore[no-untyped-def]
    service = WalletService(db, get_settings())
    await service.credit(user_account["user"]["id"], "bsc", "USDT", 5.0, dedupe_key="dep:iso:1")
    other = await register(client)
    other_headers = bearer(other["tokens"])
    listing = await client.get(f"{API}/wallets/transactions", headers=other_headers)
    assert listing.json()["total"] == 0
    wallets = await client.get(f"{API}/wallets", headers=other_headers)
    assert all(w["total"] == 0 for w in wallets.json())


def test_tron_signer_matches_reference_vector() -> None:
    import hashlib

    transaction = {"txID": hashlib.sha256(b"quantachain").hexdigest(), "raw_data": {}}
    signed = tron.sign_transaction(PRIVATE_KEY, transaction)
    assert signed["signature"][0] == (
        "c2b9e8ddf878caf888b9cfc77a8be7a74dd2bea186f2d2fbecfbb163f2ccef54"
        "167b4cdbd9166b0320019684cbc5ca66734812003adcf29c32eeddfe76ce8ea700"
    )


async def test_hot_wallet_addresses(db) -> None:  # type: ignore[no-untyped-def]
    service = WalletService(db, get_settings())
    assert service.hot_wallet_address(require_chain("ethereum")) == "0x7E5F4552091A69125d5DfCb7b8C2659029395Bdf"
    assert service.hot_wallet_address(require_chain("tron")) == "TDvSsdrNM5eeXNL3czpa6AxLDHZA9nwe9K"


async def test_tron_withdrawal_broadcasts(client, db, user_account, admin_account, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app.modules.wallets import service as service_module

    user_id = user_account["user"]["id"]
    await _approve_kyc(db, user_id)
    service = WalletService(db, get_settings())
    await service.credit(user_id, "tron", "USDT", 50.0, dedupe_key="dep:tron:1")
    created = await client.post(
        f"{API}/wallets/withdrawals",
        json={"chain": "tron", "asset": "USDT", "amount": 20, "to_address": "TUEZSdKsoDHQMeZwihtdoBiN46zxhGWYdH"},
        headers=user_account["headers"],
    )
    assert created.status_code == 201, created.text
    withdrawal_id = created.json()["id"]

    class FakeTron:
        def __init__(self, settings):  # type: ignore[no-untyped-def]
            pass

        async def aclose(self) -> None:
            pass

        async def create_trc20_transfer(self, owner, contract, to, amount):  # type: ignore[no-untyped-def]
            return {"txID": "ab" * 32, "raw_data": {}}

        async def create_native_transfer(self, owner, to, amount):  # type: ignore[no-untyped-def]
            return {"txID": "cd" * 32, "raw_data": {}}

        async def broadcast(self, tx):  # type: ignore[no-untyped-def]
            return tx["txID"]

    monkeypatch.setattr(service_module, "TronClient", FakeTron)
    approved = await client.post(
        f"{API}/wallets/admin/withdrawals/{withdrawal_id}/decision",
        json={"approve": True},
        headers=admin_account["headers"],
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["status"] == "broadcast"
    assert approved.json()["tx_hash"] == "ab" * 32


async def test_sweep_consolidates_deposits(client, db, user_account, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app.modules.wallets import service as service_module

    service = WalletService(db, get_settings())
    await service.ensure_addresses(user_account["user"]["id"])

    class FakeEvmRpc:
        def __init__(self, url, **kwargs):  # type: ignore[no-untyped-def]
            pass

        async def aclose(self) -> None:
            pass

        async def max_priority_fee(self) -> int:
            return 1_000_000_000

        async def base_fee(self) -> int:
            return 1_000_000_000

        async def gas_price(self) -> int:
            return 2_000_000_000

        async def chain_id(self) -> int:
            return 1

        async def nonce(self, address):  # type: ignore[no-untyped-def]
            return 0

        async def call(self, method, params=None):  # type: ignore[no-untyped-def]
            return "0x0"

        async def send_raw(self, raw):  # type: ignore[no-untyped-def]
            return "0x" + "11" * 32

    class FakeTron:
        def __init__(self, settings):  # type: ignore[no-untyped-def]
            pass

        async def aclose(self) -> None:
            pass

        async def trc20_balance(self, address, contract):  # type: ignore[no-untyped-def]
            return 5_000_000  # 5 USDT

        async def native_balance(self, address):  # type: ignore[no-untyped-def]
            return 100_000_000  # 100 TRX

        async def create_trc20_transfer(self, owner, contract, to, amount):  # type: ignore[no-untyped-def]
            return {"txID": "ab" * 32, "raw_data": {}}

        async def create_native_transfer(self, owner, to, amount):  # type: ignore[no-untyped-def]
            return {"txID": "cd" * 32, "raw_data": {}}

        async def broadcast(self, tx):  # type: ignore[no-untyped-def]
            return tx["txID"]

    monkeypatch.setattr(service_module, "EvmRpc", FakeEvmRpc)
    monkeypatch.setattr(service_module, "TronClient", FakeTron)
    stats = await service.sweep()
    assert stats["errors"] == 0
    assert stats["swept"] >= 1


async def test_scan_rotates_and_bounds_calls(client, db, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app.modules.wallets import service as service_module
    from app.modules.wallets.models import WalletAddress

    service = WalletService(db, get_settings())
    seed = get_settings().wallet_seed()
    for i in range(25):  # more addresses than the per-cycle window
        account = hd.derive_evm_account(seed, 1000 + i)
        await service.addresses.insert(
            WalletAddress(user_id=f"scan-user-{i}", chain="ethereum", address=account.address, derivation_index=1000 + i)
        )
    monkeypatch.setattr(service.settings, "wallet_scan_call_delay_ms", 0)
    queried: list[tuple[str, str]] = []

    class FakeExplorer:
        def __init__(self, settings, chain):  # type: ignore[no-untyped-def]
            self.chain = chain

        async def incoming(self, address):  # type: ignore[no-untyped-def]
            queried.append((self.chain.key, address))
            return []

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(service_module, "build_explorer", lambda settings, chain: FakeExplorer(settings, chain))

    await service.scan()
    per_chain: dict[str, int] = {}
    for chain_key, _ in queried:
        per_chain[chain_key] = per_chain.get(chain_key, 0) + 1
    assert per_chain, "expected at least one chain to be scanned"
    assert all(count <= 10 for count in per_chain.values())  # WALLET_SCAN_ADDRESSES_PER_CYCLE default
    first_cursor = service._scan_cursor.get("ethereum")

    queried.clear()
    await service.scan()
    assert service._scan_cursor.get("ethereum") != first_cursor  # the window advanced


async def test_gas_station_tops_up_token_only_address(client, db, user_account, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app.modules.wallets import service as service_module

    service = WalletService(db, get_settings())
    await service.ensure_addresses(user_account["user"]["id"])

    class FakeEvmRpc:
        def __init__(self, url, **kwargs):  # type: ignore[no-untyped-def]
            pass

        async def aclose(self) -> None:
            pass

        async def max_priority_fee(self) -> int:
            return 1_000_000_000

        async def base_fee(self) -> int:
            return 1_000_000_000

        async def gas_price(self) -> int:
            return 2_000_000_000

        async def chain_id(self) -> int:
            return 1

        async def nonce(self, address):  # type: ignore[no-untyped-def]
            return 0

        async def call(self, method, params=None):  # type: ignore[no-untyped-def]
            if method == "eth_call":
                return "0x" + format(5_000_000, "064x")  # 5 USDT, no native gas
            return "0x0"

        async def send_raw(self, raw):  # type: ignore[no-untyped-def]
            return "0x" + "22" * 32

    class FakeTron:
        def __init__(self, settings):  # type: ignore[no-untyped-def]
            pass

        async def aclose(self) -> None:
            pass

        async def trc20_balance(self, address, contract):  # type: ignore[no-untyped-def]
            return 0

        async def native_balance(self, address):  # type: ignore[no-untyped-def]
            return 0

        async def create_trc20_transfer(self, owner, contract, to, amount):  # type: ignore[no-untyped-def]
            return {"txID": "ab" * 32, "raw_data": {}}

        async def create_native_transfer(self, owner, to, amount):  # type: ignore[no-untyped-def]
            return {"txID": "cd" * 32, "raw_data": {}}

        async def broadcast(self, tx):  # type: ignore[no-untyped-def]
            return tx["txID"]

    monkeypatch.setattr(service_module, "EvmRpc", FakeEvmRpc)
    monkeypatch.setattr(service_module, "TronClient", FakeTron)
    stats = await service.sweep()
    assert stats["errors"] == 0
    assert stats["topped_up"] >= 1  # hot wallet funded the gas-less addresses
    assert stats["swept"] == 0  # token sweep waits for the next cycle


async def test_wallet_networks_can_be_restricted(db, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    settings = get_settings()
    monkeypatch.setattr(settings, "wallet_networks", "ethereum,tron")
    service = WalletService(db, settings)
    assert {network.key for network in service.networks()} == {"ethereum", "tron"}
    service._require_enabled_chain(require_chain("tron"))
    with pytest.raises(ValidationFailedError):
        service._require_enabled_chain(require_chain("bsc"))


async def test_hot_wallet_monitor_flags_low_gas(db, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app.modules.wallets import service as service_module

    service = WalletService(db, get_settings())

    class FakeEvmRpc:
        def __init__(self, url, **kwargs):  # type: ignore[no-untyped-def]
            pass

        async def aclose(self) -> None:
            pass

        async def call(self, method, params=None):  # type: ignore[no-untyped-def]
            return "0x0"

    class FakeTron:
        def __init__(self, settings):  # type: ignore[no-untyped-def]
            pass

        async def aclose(self) -> None:
            pass

        async def native_balance(self, address):  # type: ignore[no-untyped-def]
            return 0

    monkeypatch.setattr(service_module, "EvmRpc", FakeEvmRpc)
    monkeypatch.setattr(service_module, "TronClient", FakeTron)
    statuses = await service.hot_wallet_status()
    assert statuses and all(status["low"] for status in statuses)
    result = await service.monitor_hot_wallets()
    assert result["checked"] == len(statuses)
    assert result["low"] == len(statuses)


def test_btc_bip84_derivation_and_address_validation() -> None:
    seed = hd.mnemonic_to_seed(hd.TEST_MNEMONIC)
    account = hd.derive_btc_account(seed, 0)
    assert account.path == "m/84'/0'/0'/0/0"
    assert account.address == "bc1qcr8te4kr609gcawutmrza0j4xv80jy8z306fyu"
    assert hd.is_valid_btc_address(account.address)
    # Taproot (bc1p), Legacy (1...), P2SH (3...)
    assert hd.is_valid_btc_address("bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0")
    assert hd.is_valid_btc_address("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa")
    assert hd.is_valid_btc_address("3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy")
    assert not hd.is_valid_btc_address("bc1qcr8te4kr609gcawutmrza0j4xv80jy8z306fyX")
    assert not hd.is_valid_btc_address("tb1qcr8te4kr609gcawutmrza0j4xv80jy8z306fyu")
    assert not hd.is_valid_btc_address("0x9858EfFD232B4033E47d90003D41EC34EcaEda94")


def test_btc_p2wpkh_transaction_signing() -> None:
    from app.modules.wallets import btc

    seed = hd.mnemonic_to_seed(hd.TEST_MNEMONIC)
    account = hd.derive_btc_account(seed, 0)
    utxos = [{"txid": "11" * 32, "vout": 0, "value": 100_000, "status": {"confirmed": True}}]
    raw = btc.build_and_sign_p2wpkh(
        account.private_key,
        utxos,
        "bc1qcr8te4kr609gcawutmrza0j4xv80jy8z306fyu",
        50_000,
        fee_rate_sat_vb=10,
    )
    # SegWit version 2 + marker 0x00 + flag 0x01
    assert raw[:6] == bytes.fromhex("020000000001")
    assert len(raw) > 120


def test_solana_slip0010_derivation_and_signing() -> None:
    from cryptography.hazmat.primitives.asymmetric import ed25519

    from app.modules.wallets import solana

    seed = hd.mnemonic_to_seed(hd.TEST_MNEMONIC)
    acct0 = hd.derive_solana_account(seed, 0)
    acct1 = hd.derive_solana_account(seed, 1)
    assert acct0.path == "m/44'/501'/0'/0'"
    assert acct0.address != acct1.address
    assert hd.is_valid_solana_address(acct0.address)
    assert hd.is_valid_solana_address(acct1.address)
    assert not hd.is_valid_solana_address("0x9858EfFD232B4033E47d90003D41EC34EcaEda94")
    assert not hd.is_valid_solana_address("short")

    blockhash = hd.base58_encode(b"\x22" * 32)
    raw = solana.build_and_sign_sol_transfer(acct0.private_key, acct1.address, 1_000_000, blockhash)
    assert raw[0] == 1
    sig = raw[1:65]
    message = raw[65:]
    pubkey = ed25519.Ed25519PublicKey.from_public_bytes(hd.solana_public_key(acct0.private_key))
    pubkey.verify(sig, message)  # raises InvalidSignature if invalid


async def test_five_coin_networks_and_addresses_api(client, db, user_account) -> None:  # type: ignore[no-untyped-def]
    headers = user_account["headers"]
    networks = await client.get(f"{API}/wallets/networks", headers=headers)
    assert networks.status_code == 200
    keys = {n["key"] for n in networks.json()}
    symbols = {a["symbol"] for n in networks.json() for a in n["assets"]}
    assert {"bitcoin", "ethereum", "bsc", "solana", "tron"} <= keys
    assert {"BTC", "ETH", "SOL", "BNB", "USDT"} <= symbols

    btc_res = await client.get(f"{API}/wallets/bitcoin/address", headers=headers)
    assert btc_res.status_code == 200
    assert btc_res.json()["address"].startswith("bc1q")

    sol_res = await client.get(f"{API}/wallets/solana/address", headers=headers)
    assert sol_res.status_code == 200
    assert hd.is_valid_solana_address(sol_res.json()["address"])

    bsc_res = await client.get(f"{API}/wallets/bsc/address", headers=headers)
    assert bsc_res.status_code == 200
    assert bsc_res.json()["address"].startswith("0x")

    from app.modules.wallets.service import validate_destination

    assert validate_destination(require_chain("bitcoin"), "bc1qcr8te4kr609gcawutmrza0j4xv80jy8z306fyu").startswith("bc1q")
    assert validate_destination(require_chain("solana"), sol_res.json()["address"]) == sol_res.json()["address"]
    assert validate_destination(require_chain("bsc"), bsc_res.json()["address"]).startswith("0x")
    with pytest.raises(ValidationFailedError):
        validate_destination(require_chain("bitcoin"), "0x9858EfFD232B4033E47d90003D41EC34EcaEda94")
    with pytest.raises(ValidationFailedError):
        validate_destination(require_chain("solana"), "bc1qcr8te4kr609gcawutmrza0j4xv80jy8z306fyu")


async def test_trade_proceeds_return_to_funded_tron_chain(db, user_account) -> None:  # type: ignore[no-untyped-def]
    user_id = user_account["user"]["id"]
    service = WalletService(db, get_settings())
    await service.credit(user_id, "tron", "USDT", 3.0, dedupe_key="dep:tron:quote-test")

    assert await service.spend_quote(user_id, 3.0, note="Buy BTC") is True
    await service.receive_quote(user_id, 2.95, note="Sell BTC")

    tron_acct = await service.balance(user_id, "tron", "USDT")
    eth_acct = await service.balance(user_id, "ethereum", "USDT")
    assert tron_acct is not None and tron_acct.available == pytest.approx(2.95)
    assert eth_acct is None or eth_acct.available == 0.0
