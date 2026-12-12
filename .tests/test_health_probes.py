"""Tests for liveness, readiness, and detailed operational health probes."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from conftest import API
from httpx import AsyncClient

from app.api.health import DetailedHealthResponse, HealthResponse


@pytest.mark.asyncio
async def test_health_probe(client: AsyncClient) -> None:
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    parsed = HealthResponse.model_validate(data)
    assert parsed.status in {"ok", "degraded"}
    assert parsed.database["connected"] is True

    # Also available at /api/v1/health
    resp_v1 = await client.get(f"{API}/health")
    assert resp_v1.status_code == 200


@pytest.mark.asyncio
async def test_readiness_probe_healthy(client: AsyncClient) -> None:
    resp = await client.get("/health/ready")
    assert resp.status_code == 200
    data = resp.json()
    parsed = HealthResponse.model_validate(data)
    assert parsed.status == "ok"
    assert parsed.database["connected"] is True


@pytest.mark.asyncio
async def test_readiness_probe_degraded(client: AsyncClient) -> None:
    with patch("app.api.health.mongo.ping_ms", new=AsyncMock(return_value=None)):
        resp = await client.get("/health/ready")
        assert resp.status_code == 503
        data = resp.json()
        assert data["status"] == "degraded"
        assert data["database"]["connected"] is False


@pytest.mark.asyncio
async def test_liveness_probe(client: AsyncClient) -> None:
    resp = await client.get("/health/live")
    assert resp.status_code == 200
    assert resp.json() == {"status": "alive"}


@pytest.mark.asyncio
async def test_detailed_health_probe(client: AsyncClient) -> None:
    resp = await client.get("/health/detailed")
    assert resp.status_code == 200
    data = resp.json()
    parsed = DetailedHealthResponse.model_validate(data)
    assert parsed.system["pid"] > 0
    assert parsed.system["memory_rss_mb"] > 0
    assert parsed.collections_count is not None
