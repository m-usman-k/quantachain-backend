"""Tests for Admin KYC Review, Dataset Explorer, Live Feeds, and Admin Test Runner (Tasks 2 & 3)."""

from __future__ import annotations

from conftest import API


async def test_admin_dataset_explorer_and_redaction(client, user_account, admin_account) -> None:  # type: ignore[no-untyped-def]
    # Non-admin user is forbidden.
    forbidden = await client.get(f"{API}/admin/dataset/collections", headers=user_account["headers"])
    assert forbidden.status_code == 403

    cols = await client.get(f"{API}/admin/dataset/collections", headers=admin_account["headers"])
    assert cols.status_code == 200
    names = {c["name"] for c in cols.json()}
    assert "users" in names

    rows = await client.get(f"{API}/admin/dataset/users?page=1&page_size=10", headers=admin_account["headers"])
    assert rows.status_code == 200
    body = rows.json()
    assert body["total"] >= 1
    assert all(item.get("password_hash") == "[REDACTED]" for item in body["items"])

    exported = await client.get(f"{API}/admin/dataset/users/export?format=json&limit=5", headers=admin_account["headers"])
    assert exported.status_code == 200
    assert "[REDACTED]" in exported.text


async def test_admin_live_feeds_and_kyc_queue(client, user_account, admin_account) -> None:  # type: ignore[no-untyped-def]
    forbidden = await client.get(f"{API}/admin/feeds/live", headers=user_account["headers"])
    assert forbidden.status_code == 403

    feeds = await client.get(f"{API}/admin/feeds/live?limit=20", headers=admin_account["headers"])
    assert feeds.status_code == 200
    payload = feeds.json()
    assert "items" in payload and "platform_counts_24h" in payload

    kyc_list = await client.get(f"{API}/admin/kyc?limit=10", headers=admin_account["headers"])
    assert kyc_list.status_code == 200


async def test_admin_test_runner_catalog_permissions_and_lock(
    client, db, user_account, admin_account
) -> None:  # type: ignore[no-untyped-def]
    from app.core.timeutils import utcnow
    from app.modules.admin.test_runner import TestRun, TestRunRepository

    # Non-admin denied.
    assert (await client.get(f"{API}/admin/tests/catalog", headers=user_account["headers"])).status_code == 403
    assert (
        await client.post(f"{API}/admin/tests/run", json={"scope": "full"}, headers=user_account["headers"])
    ).status_code == 403

    catalog = await client.get(f"{API}/admin/tests/catalog", headers=admin_account["headers"])
    assert catalog.status_code == 200
    cat_body = catalog.json()
    assert cat_body["total_tests"] > 0
    assert all(f["covered"] for f in cat_body["feature_mapping"])

    # Simulate an active run to verify 409 concurrency lock without spawning recursive pytest.
    repo = TestRunRepository(db)
    active = await repo.insert(
        TestRun(scope="full", status="running", triggered_by="test@admin.local", triggered_at=utcnow())
    )
    conflict = await client.post(
        f"{API}/admin/tests/run", json={"scope": "full"}, headers=admin_account["headers"]
    )
    assert conflict.status_code == 409

    # Finish simulated run and verify history + detail endpoints.
    await repo.update(active.id or "", {"status": "passed", "total": 1, "passed": 1})
    runs = await client.get(f"{API}/admin/tests/runs", headers=admin_account["headers"])
    assert runs.status_code == 200 and len(runs.json()) >= 1
    detail = await client.get(f"{API}/admin/tests/runs/{active.id}", headers=admin_account["headers"])
    assert detail.status_code == 200 and detail.json()["status"] == "passed"
