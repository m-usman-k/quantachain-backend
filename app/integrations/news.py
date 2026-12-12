"""News sources: NewsAPI (keyed), RSS feeds and Reddit (public JSON)."""

from __future__ import annotations

import asyncio
import calendar
import hashlib
import html
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser
import structlog

from app.core.config import Settings, get_settings
from app.core.exceptions import ExternalServiceError
from app.core.timeutils import utcnow
from app.integrations.base import ProviderClient

logger = structlog.get_logger(__name__)

TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid", "ref"}
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


@dataclass(slots=True)
class RawArticle:
    url: str
    title: str
    source_name: str
    origin: str  # newsapi | rss
    published_at: datetime
    summary: str | None = None
    content: str | None = None
    author: str | None = None
    image_url: str | None = None
    language: str = "en"


@dataclass(slots=True)
class RawSocialPost:
    platform: str
    external_id: str
    title: str
    text: str
    url: str
    author: str | None
    posted_at: datetime
    score: int = 0
    comments: int = 0
    community: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------- helpers
def sanitize_text(value: str | None, *, max_length: int = 5000) -> str | None:
    """Strip HTML tags, unescape entities and collapse whitespace."""
    if not value:
        return None
    text = _TAG_RE.sub(" ", value)
    text = html.unescape(text)
    text = _WS_RE.sub(" ", text).strip()
    return text[:max_length] or None


def canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.lower() not in TRACKING_PARAMS]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower() or "https", parts.netloc.lower(), path, urlencode(query), ""))


def url_hash(url: str) -> str:
    return hashlib.sha256(canonical_url(url).encode()).hexdigest()


def content_hash(text: str) -> str:
    normalised = re.sub(r"[^a-z0-9 ]", "", text.lower())
    normalised = _WS_RE.sub(" ", normalised).strip()
    return hashlib.sha256(normalised.encode()).hexdigest()


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None


# ----------------------------------------------------------------- NewsAPI
class NewsApiClient(ProviderClient):
    def __init__(self, settings: Settings | None = None) -> None:
        settings = settings or get_settings()
        headers = {}
        if settings.newsapi_key:
            headers["X-Api-Key"] = settings.newsapi_key.get_secret_value()
        super().__init__("newsapi", settings.newsapi_url, headers=headers, timeout=20.0)
        self.configured = settings.newsapi_key is not None

    async def everything(
        self, query: str, *, since: datetime | None = None, page_size: int = 50, language: str = "en"
    ) -> list[RawArticle]:
        if not self.configured:
            return []
        params: dict[str, Any] = {
            "q": query,
            "language": language,
            "sortBy": "publishedAt",
            "pageSize": min(page_size, 100),
        }
        if since is not None:
            params["from"] = since.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S")
        payload = await self.get_json("/everything", params=params)
        if payload.get("status") != "ok":
            raise ExternalServiceError(f"NewsAPI error: {payload.get('message', 'unknown')}")
        articles: list[RawArticle] = []
        for item in payload.get("articles", []):
            url = item.get("url")
            title = sanitize_text(item.get("title"), max_length=300)
            published = _parse_datetime(item.get("publishedAt"))
            if not url or not title or published is None or title == "[Removed]":
                continue
            articles.append(
                RawArticle(
                    url=url,
                    title=title,
                    source_name=(item.get("source") or {}).get("name") or "NewsAPI",
                    origin="newsapi",
                    published_at=published,
                    summary=sanitize_text(item.get("description"), max_length=1000),
                    content=sanitize_text(item.get("content")),
                    author=sanitize_text(item.get("author"), max_length=200),
                    image_url=item.get("urlToImage"),
                    language=language,
                )
            )
        return articles


# --------------------------------------------------------------------- RSS
class RssClient(ProviderClient):
    def __init__(self) -> None:
        super().__init__("rss", timeout=20.0, retries=1)

    async def fetch(self, feed_url: str) -> list[RawArticle]:
        response = await self.request("GET", feed_url)
        parsed: Any = await asyncio.to_thread(feedparser.parse, response.content)
        source_name = sanitize_text(parsed.feed.get("title"), max_length=120) or urlsplit(feed_url).netloc
        articles: list[RawArticle] = []
        for entry in parsed.entries:
            link = entry.get("link")
            title = sanitize_text(entry.get("title"), max_length=300)
            if not link or not title:
                continue
            struct = entry.get("published_parsed") or entry.get("updated_parsed")
            published = datetime.fromtimestamp(calendar.timegm(struct), tz=UTC) if struct else utcnow()
            summary = entry.get("summary") or (entry.get("content") or [{}])[0].get("value")
            image = None
            for media in entry.get("media_content", []) or []:
                if media.get("url"):
                    image = media["url"]
                    break
            articles.append(
                RawArticle(
                    url=link,
                    title=title,
                    source_name=source_name,
                    origin="rss",
                    published_at=published,
                    summary=sanitize_text(summary, max_length=1000),
                    author=sanitize_text(entry.get("author"), max_length=200),
                    image_url=image,
                )
            )
        return articles


# ------------------------------------------------------------------ Reddit
class RedditClient(ProviderClient):
    def __init__(self) -> None:
        super().__init__(
            "reddit",
            "https://www.reddit.com",
            headers={"User-Agent": "Mozilla/5.0 (compatible; QuantaChainBot/1.0; +https://16.16.208.80.nip.io)"},
            timeout=20.0,
            retries=1,
        )

    async def new_posts(self, subreddit: str, *, limit: int = 50) -> list[RawSocialPost]:
        try:
            payload = await self.get_json(f"/r/{subreddit}/new.json", params={"limit": min(limit, 100)})
            posts: list[RawSocialPost] = []
            for child in payload.get("data", {}).get("children", []):
                data = child.get("data", {})
                if not data.get("id") or data.get("stickied"):
                    continue
                title = sanitize_text(data.get("title"), max_length=300) or ""
                text = sanitize_text(data.get("selftext"), max_length=3000) or ""
                posts.append(
                    RawSocialPost(
                        platform="reddit",
                        external_id=f"reddit:{data['id']}",
                        title=title,
                        text=text,
                        url=f"https://www.reddit.com{data.get('permalink', '')}",
                        author=data.get("author"),
                        posted_at=datetime.fromtimestamp(float(data.get("created_utc", 0)), tz=UTC),
                        score=int(data.get("score", 0)),
                        comments=int(data.get("num_comments", 0)),
                        community=subreddit,
                        extra={"upvote_ratio": data.get("upvote_ratio"), "flair": data.get("link_flair_text")},
                    )
                )
            if posts:
                return posts
        except ExternalServiceError as exc:
            logger.info("reddit_json_fallback_to_rss", subreddit=subreddit, error=str(exc))

        last_err: Exception | None = None
        for host in ("https://www.reddit.com", "https://old.reddit.com"):
            rss_url = f"{host}/r/{subreddit}/new/.rss"
            try:
                response = await self.request("GET", rss_url)
                parsed: Any = await asyncio.to_thread(feedparser.parse, response.content)
                posts = []
                for entry in parsed.entries[:limit]:
                    link = entry.get("link") or ""
                    title = sanitize_text(entry.get("title"), max_length=300) or ""
                    if not link or not title:
                        continue
                    ext_id = entry.get("id") or url_hash(link)[:24]
                    struct = entry.get("published_parsed") or entry.get("updated_parsed")
                    posted = datetime.fromtimestamp(calendar.timegm(struct), tz=UTC) if struct else utcnow()
                    summary = sanitize_text(entry.get("summary"), max_length=3000) or ""
                    posts.append(
                        RawSocialPost(
                            platform="reddit",
                            external_id=f"reddit:{ext_id}",
                            title=title,
                            text=summary,
                            url=link,
                            author=sanitize_text(entry.get("author"), max_length=120),
                            posted_at=posted,
                            community=subreddit,
                            extra={"via": "rss"},
                        )
                    )
                if posts:
                    return posts
            except ExternalServiceError as exc:
                last_err = exc
        if last_err:
            raise last_err
        return []


# ------------------------------------------------------------------ X / Twitter
class XClient(ProviderClient):
    def __init__(self, settings: Settings | None = None) -> None:
        settings = settings or get_settings()
        headers: dict[str, str] = {
            "User-Agent": "Mozilla/5.0 (compatible; QuantaChainBot/1.0; +https://16.16.208.80.nip.io)"
        }
        if settings.x_bearer_token:
            headers["Authorization"] = f"Bearer {settings.x_bearer_token.get_secret_value()}"
        super().__init__("x_stream", "https://api.twitter.com", headers=headers, timeout=15.0, retries=1)
        self.settings = settings
        self.configured = settings.x_bearer_token is not None

    async def fetch_posts(self, accounts: list[str] | None = None, *, limit: int = 25) -> list[RawSocialPost]:
        if self.configured:
            query = "(bitcoin OR ethereum OR crypto OR BTC OR ETH) -is:retweet lang:en"
            payload = await self.get_json(
                "/2/tweets/search/recent",
                params={
                    "query": query,
                    "max_results": min(max(limit, 10), 100),
                    "tweet.fields": "created_at,author_id,public_metrics",
                },
            )
            posts: list[RawSocialPost] = []
            for item in payload.get("data", []):
                tid = item.get("id")
                text = sanitize_text(item.get("text"), max_length=1000) or ""
                if not tid or not text:
                    continue
                pm = item.get("public_metrics") or {}
                posts.append(
                    RawSocialPost(
                        platform="x",
                        external_id=f"x:{tid}",
                        title=text[:140],
                        text=text,
                        url=f"https://x.com/i/web/status/{tid}",
                        author=str(item.get("author_id") or "x_user"),
                        posted_at=_parse_datetime(item.get("created_at")) or utcnow(),
                        score=int(pm.get("like_count", 0)),
                        comments=int(pm.get("reply_count", 0)),
                        community="x_api",
                    )
                )
            return posts

        handles = accounts or list(self.settings.x_accounts)
        bridges = list(self.settings.x_rss_bridges)
        posts = []
        for handle in handles:
            for bridge in bridges:
                rss_url = f"{bridge.rstrip('/')}/{handle}/rss"
                try:
                    response = await self.request("GET", rss_url)
                    parsed: Any = await asyncio.to_thread(feedparser.parse, response.content)
                    if not parsed.entries:
                        continue
                    for entry in parsed.entries[:10]:
                        link = entry.get("link") or ""
                        title = sanitize_text(entry.get("title"), max_length=300) or ""
                        if not title:
                            continue
                        ext_id = entry.get("id") or url_hash(link or title)[:24]
                        struct = entry.get("published_parsed") or entry.get("updated_parsed")
                        posted = datetime.fromtimestamp(calendar.timegm(struct), tz=UTC) if struct else utcnow()
                        posts.append(
                            RawSocialPost(
                                platform="x",
                                external_id=f"x:{ext_id}",
                                title=title,
                                text=sanitize_text(entry.get("summary"), max_length=1000) or title,
                                url=link.replace(bridge.rstrip("/"), "https://x.com")
                                if link
                                else f"https://x.com/{handle}",
                                author=f"@{handle}",
                                posted_at=posted,
                                community=handle,
                                extra={"via": bridge},
                            )
                        )
                    break
                except ExternalServiceError:
                    continue
        return posts


# ------------------------------------------------------------------ Bluesky
class BlueskyClient(ProviderClient):
    def __init__(self) -> None:
        super().__init__(
            "bluesky",
            "https://public.api.bsky.app",
            headers={"User-Agent": "QuantaChainBot/1.0 (+https://16.16.208.80.nip.io)"},
            timeout=15.0,
            retries=1,
        )

    async def search_crypto(
        self, *, query: str = "crypto OR bitcoin OR ethereum", limit: int = 30
    ) -> list[RawSocialPost]:
        posts: list[RawSocialPost] = []
        try:
            payload = await self.get_json(
                "/xrpc/app.bsky.feed.searchPosts",
                params={"q": query, "limit": min(limit, 50), "sort": "latest"},
            )
            raw_items = list(payload.get("posts", []))
        except ExternalServiceError as exc:
            logger.info("bluesky_search_fallback_to_author_feeds", error=str(exc))
            raw_items = []
            for actor in ("coindesk.com", "cointelegraph.com", "decrypt.co", "theblock.co", "cryptoslate.com"):
                try:
                    ap = await self.get_json(
                        "/xrpc/app.bsky.feed.getAuthorFeed",
                        params={"actor": actor, "limit": 10},
                    )
                    for entry in ap.get("feed", []):
                        p = entry.get("post")
                        if p:
                            raw_items.append(p)
                except ExternalServiceError:
                    continue
        for item in raw_items:
            uri = str(item.get("uri") or "")
            record = item.get("record") or {}
            author = item.get("author") or {}
            handle = str(author.get("handle") or "unknown")
            text = sanitize_text(record.get("text"), max_length=1500) or ""
            if not uri or not text:
                continue
            rkey = uri.rsplit("/", 1)[-1]
            posts.append(
                RawSocialPost(
                    platform="bluesky",
                    external_id=f"bsky:{hashlib.sha256(uri.encode()).hexdigest()[:24]}",
                    title=text[:140],
                    text=text,
                    url=f"https://bsky.app/profile/{handle}/post/{rkey}",
                    author=f"@{handle}",
                    posted_at=_parse_datetime(record.get("createdAt")) or utcnow(),
                    score=int(item.get("likeCount", 0)),
                    comments=int(item.get("replyCount", 0)),
                    community="bluesky",
                    extra={"repost_count": int(item.get("repostCount", 0))},
                )
            )
        return posts


__all__ = [
    "BlueskyClient",
    "NewsApiClient",
    "RawArticle",
    "RawSocialPost",
    "RedditClient",
    "RssClient",
    "XClient",
    "canonical_url",
    "content_hash",
    "sanitize_text",
    "url_hash",
]
