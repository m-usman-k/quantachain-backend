"""Module 7 - Global Admin Search tests."""

from __future__ import annotations

from datetime import UTC, datetime

from conftest import API

from app.db.collections import Collections


async def test_global_search_requires_admin(client, user_account) -> None:  # type: ignore[no-untyped-def]
    res = await client.get(f"{API}/admin/search?q=admin", headers=user_account["headers"])
    assert res.status_code == 403


async def test_global_search_finds_users_wallets_audit_and_redacts_secrets(
    client, admin_account, user_account, db  # type: ignore[no-untyped-def]
) -> None:
    await db[Collections.WALLET_ADDRESSES].insert_one(
        {
            "user_id": user_account["user"]["id"],
            "chain": "tron",
            "address": "TJvkgsaRMLcV5azPRPdK3wZysww3QWJWe8",
            "derivation_index": 42,
            "created_at": datetime.now(UTC),
        }
    )

    # Search by user email
    res_user = await client.get(
        f"{API}/admin/search",
        params={"q": user_account["user"]["email"]},
        headers=admin_account["headers"],
    )
    assert res_user.status_code == 200
    body = res_user.json()
    assert body["total_matches"] >= 1
    assert body["took_ms"] >= 0
    user_groups = [g for g in body["groups"] if g["key"] == "users"]
    assert user_groups, body["groups"]
    hit = user_groups[0]["items"][0]
    assert hit["title"] == user_account["user"]["email"]
    assert hit["raw"].get("password_hash") == "[REDACTED]"

    # Search by wallet address
    res_wallet = await client.get(
        f"{API}/admin/search",
        params={"q": "TJvkgsaRMLcV5azPRPdK3wZysww3QWJWe8"},
        headers=admin_account["headers"],
    )
    assert res_wallet.status_code == 200
    w_body = res_wallet.json()
    wallet_groups = [g for g in w_body["groups"] if g["key"] == "wallets"]
    assert wallet_groups, w_body["groups"]
    assert "TJvkgsaRMLcV5azPRPdK3wZysww3QWJWe8" in wallet_groups[0]["items"][0]["title"]


async def test_global_search_category_filter_and_regex_safety(
    client, admin_account, user_account  # type: ignore[no-untyped-def]
) -> None:
    res_cat = await client.get(
        f"{API}/admin/search",
        params={"q": user_account["user"]["email"], "category": "users"},
        headers=admin_account["headers"],
    )
    assert res_cat.status_code == 200
    groups = res_cat.json()["groups"]
    assert all(g["key"] == "users" for g in groups)

    # Special regex metacharacters must not raise 500
    res_regex = await client.get(
        f"{API}/admin/search",
        params={"q": "BTC/USDT [test](1)+*?"},
        headers=admin_account["headers"],
    )
    assert res_regex.status_code == 200
    assert res_regex.json()["total_matches"] == 0


async def test_admin_env_vars_masks_secrets_and_audits_reveal(
    client, admin_account, user_account, db  # type: ignore[no-untyped-def]
) -> None:
    res_user = await client.get(f"{API}/admin/env", headers=user_account["headers"])
    assert res_user.status_code == 403

    res = await client.get(f"{API}/admin/env", headers=admin_account["headers"])
    assert res.status_code == 200
    body = res.json()
    assert body["total"] > 50
    secret_item = next(i for i in body["items"] if i["key"] == "SECRET_KEY")
    assert secret_item["is_secret"] is True
    assert "••••" in secret_item["value"]

    # Filter by q
    res_q = await client.get(f"{API}/admin/env", params={"q": "MONGODB_DB"}, headers=admin_account["headers"])
    assert res_q.status_code == 200
    assert any(i["key"] == "MONGODB_DB" for i in res_q.json()["items"])

    # Reveal secrets logs an audit entry
    res_rev = await client.get(
        f"{API}/admin/env",
        params={"reveal_secrets": "true", "q": "SECRET_KEY"},
        headers=admin_account["headers"],
    )
    assert res_rev.status_code == 200
    rev_item = next(i for i in res_rev.json()["items"] if i["key"] == "SECRET_KEY")
    assert "••••" not in rev_item["value"]
    audit_entry = await db[Collections.AUDIT_LOGS].find_one({"action": "admin.env_secrets_revealed"})
    assert audit_entry is not None


async def test_global_search_matches_document_keys_and_key_value_pairs(
    client, admin_account, user_account, db  # type: ignore[no-untyped-def]
) -> None:
    await db[Collections.WALLET_ADDRESSES].insert_one(
        {
            "user_id": user_account["user"]["id"],
            "chain": "tron",
            "address": "TTestKeySearchAddress9999999999999999",
            "derivation_index": 77,
            "created_at": datetime.now(UTC),
        }
    )

    # Search by document key name
    res_key = await client.get(
        f"{API}/admin/search",
        params={"q": "derivation_index"},
        headers=admin_account["headers"],
    )
    assert res_key.status_code == 200
    schema_groups = [g for g in res_key.json()["groups"] if g["key"] == "schema_keys"]
    assert schema_groups, res_key.json()["groups"]
    assert any(h["collection"] == Collections.WALLET_ADDRESSES for h in schema_groups[0]["items"])

    # Search by key:value across collections
    res_kv = await client.get(
        f"{API}/admin/search",
        params={"q": "chain:tron"},
        headers=admin_account["headers"],
    )
    assert res_kv.status_code == 200
    kv_groups = [g for g in res_kv.json()["groups"] if g["key"] == "kv_matches"]
    assert kv_groups, res_kv.json()["groups"]
    assert kv_groups[0]["count"] >= 1

    # Dataset explorer also matches document key name
    res_ds = await client.get(
        f"{API}/admin/dataset/{Collections.WALLET_ADDRESSES}",
        params={"q": "derivation_index"},
        headers=admin_account["headers"],
    )
    assert res_ds.status_code == 200
    assert res_ds.json()["total"] >= 1

