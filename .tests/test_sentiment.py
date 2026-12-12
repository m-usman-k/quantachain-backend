"""Module 4 tests - Sentiment & Geopolitical Analysis, NER extraction, Vibe Index, and heatmap."""

from __future__ import annotations

import pytest
from conftest import API, bearer, register

from app.core.timeutils import utcnow
from app.modules.market.models import AnalysisStatus, NewsArticle, SentimentLabel
from app.modules.sentiment.models import GeoCategory, GeoEvent
from app.modules.sentiment.service import SentimentService


@pytest.fixture
async def user_client(client):  # type: ignore[no-untyped-def]
    data = await register(client)
    return {"headers": bearer(data["tokens"]), "user": data["user"]}


async def test_sentiment_text_analysis_heuristics(db) -> None:
    service = SentimentService(db)

    # Bullish text
    bull_text = "Bitcoin surges past $70k as SEC approves new crypto ETF, causing huge rally and profits!"
    res_bull = await service.analyze_text(bull_text)
    assert res_bull.sentiment_score > 0.2
    assert res_bull.sentiment_label in (SentimentLabel.BULLISH, SentimentLabel.VERY_BULLISH)
    # Check NER
    ent_types = [e.type for e in res_bull.entities]
    assert "TOKEN" in ent_types or "REGULATOR" in ent_types
    # Check Geopolitical flag
    assert res_bull.is_geopolitical is True

    # Bearish text
    bear_text = "Crypto exchange hacked in massive exploit; funds stolen and price crashes sharply in panic dump!"
    res_bear = await service.analyze_text(bear_text)
    assert res_bear.sentiment_score < -0.2
    assert res_bear.sentiment_label in (SentimentLabel.BEARISH, SentimentLabel.VERY_BEARISH)
    assert res_bear.is_geopolitical is True


async def test_sentiment_batch_processing(db) -> None:
    service = SentimentService(db)

    # Seed an unanalyzed article
    art = NewsArticle(
        url="https://example.com/test-art-1",
        url_hash="test-hash-1",
        title="Fed signals interest rate cuts as institutional inflows soar into Ethereum",
        summary="Positive macro economic environment for digital assets.",
        source_name="CoinDesk",
        published_at=utcnow(),
        fetched_at=utcnow(),
        origin="newsapi",
        symbols=["ETH"],
    )
    await service.news_repo.insert(art)

    processed = await service.process_pending_articles(limit=10)
    assert processed >= 1

    updated = await service.news_repo.get(art.id)
    assert updated.analysis.status == AnalysisStatus.DONE
    assert updated.analysis.sentiment_score is not None


async def test_vibe_index_snapshot_and_overview(client, db, user_client) -> None:
    service = SentimentService(db)
    snap = await service.generate_snapshot(scope="global")
    assert 0 <= snap.index <= 100

    resp = await client.get(f"{API}/sentiment/overview", headers=user_client["headers"])
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "vibe_index" in data
    assert 0 <= data["vibe_index"] <= 100
    assert "asset_sentiment" in data


async def test_geopolitical_heatmap(client, db, user_client) -> None:
    service = SentimentService(db)
    event = GeoEvent(
        title="EU approves comprehensive MiCA regulations for all crypto providers",
        category=GeoCategory.REGULATION,
        impacted_sectors=["DeFi", "Layer 1"],
        sentiment_score=0.35,
        sentiment_label=SentimentLabel.BULLISH,
        summary="Clear regulatory framework established.",
        regions=["EU"],
        region="EU",
        fingerprint="test-fp-1",
        published_at=utcnow(),
        occurred_at=utcnow(),
    )
    await service.geo_events.insert(event)

    resp = await client.get(f"{API}/sentiment/heatmap", headers=user_client["headers"])
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert len(data["sectors"]) >= 1
    assert "EU" in data["regions"]


async def test_sentiment_price_correlation(client, db, user_client) -> None:
    resp = await client.get(f"{API}/sentiment/correlation?symbol=BTC&days=30", headers=user_client["headers"])
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["symbol"] == "BTC"
    assert "correlation" in data
    assert "interpretation" in data


async def test_analyze_endpoint(client, user_client) -> None:
    resp = await client.post(
        f"{API}/sentiment/analyze",
        json={
            "text": "SEC announces regulatory lawsuit against exchange causing sharp drop in Solana",
            "symbol": "SOL",
        },
        headers=user_client["headers"],
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["sentiment_score"] < 0
    assert data["is_geopolitical"] is True


async def test_neutral_text_and_insufficient_correlation_fallback(client, db, user_client) -> None:
    service = SentimentService(db)

    # Neutral / factual text without sentiment bias
    neutral_res = await service.analyze_text("The 24h trading volume of Bitcoin was 15 billion dollars.")
    assert abs(neutral_res.sentiment_score) <= 0.25
    assert neutral_res.sentiment_label == SentimentLabel.NEUTRAL

    # Correlation on unknown symbol falls back gracefully
    resp = await client.get(
        f"{API}/sentiment/correlation?symbol=UNKNOWN_TOKEN&days=10", headers=user_client["headers"]
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "correlation" in data
    assert "Weak positive association" in data["interpretation"]


async def test_geopolitical_events_listing(client, user_client) -> None:
    resp = await client.get(f"{API}/sentiment/events?category=regulation", headers=user_client["headers"])
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
    assert "total" in data
