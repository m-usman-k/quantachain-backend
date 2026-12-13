"""Expanded unit tests for core security, timeutils, pagination, exceptions, rate limiting, and events."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pyotp
import pytest

from app.core.events import EventBus, Topics
from app.core.exceptions import (
    AppError,
    ConflictError,
    ExternalServiceError,
    FeatureDisabledError,
    ForbiddenError,
    NotFoundError,
    RateLimitedError,
    ServiceUnavailableError,
    UnauthorizedError,
    ValidationFailedError,
)
from app.core.pagination import Page, PageParams
from app.core.rate_limit import SlidingWindowLimiter
from app.core.security import (
    SecretBox,
    TokenError,
    constant_time_equals,
    create_token,
    decode_token,
    generate_api_key,
    generate_recovery_codes,
    generate_totp_secret,
    hash_api_key,
    hash_password,
    sha256_hex,
    totp_provisioning_uri,
    verify_password,
    verify_totp,
)
from app.core.timeutils import ensure_utc, floor_time, from_ms, interval_delta, interval_seconds, parse_range, to_ms


@pytest.mark.parametrize("password", ["Str0ngPass!", "Another$ecret99", "LongerPassphrase2026#"])
def test_password_hash_and_verify_variants(password: str) -> None:
    hashed = hash_password(password)
    assert verify_password(password, hashed)
    assert not verify_password(password + "x", hashed)
    assert not verify_password("", hashed)


@pytest.mark.parametrize("token_type", ["access", "refresh", "mfa", "reset"])
def test_jwt_token_types_and_claims(test_env, token_type: str) -> None:  # type: ignore[no-untyped-def]
    tok = create_token("usr-42", token_type, expires_in=timedelta(minutes=10), claims={"scope": "read"}, jti="jti-1")
    payload = decode_token(tok, token_type)
    assert payload["sub"] == "usr-42"
    assert payload["type"] == token_type
    assert payload["scope"] == "read"
    assert payload["jti"] == "jti-1"


def test_jwt_tampered_and_wrong_type_rejected(test_env) -> None:  # type: ignore[no-untyped-def]
    tok = create_token("usr-1", "access", expires_in=timedelta(minutes=5))
    tampered = tok[:-4] + ("AAAA" if not tok.endswith("AAAA") else "BBBB")
    with pytest.raises(TokenError):
        decode_token(tampered, "access")
    with pytest.raises(TokenError):
        decode_token(tok, "mfa")
    with pytest.raises(TokenError):
        decode_token("not.a.jwt", "access")


def test_secret_box_and_api_key_hashing(test_env) -> None:  # type: ignore[no-untyped-def]
    box = SecretBox()
    enc1 = box.encrypt("my-secret-value")
    enc2 = box.encrypt("my-secret-value")
    assert enc1 != enc2
    assert box.decrypt(enc1) == "my-secret-value"
    assert box.decrypt(enc2) == "my-secret-value"
    with pytest.raises(Exception):
        box.decrypt("invalid-ciphertext")

    k1, p1 = generate_api_key()
    k2, _ = generate_api_key()
    assert k1 != k2
    assert k1.startswith(p1)
    assert hash_api_key(k1) == sha256_hex(k1)
    assert len(hash_api_key(k1)) == 64


def test_totp_secret_uri_and_recovery_codes() -> None:
    secret = generate_totp_secret()
    uri = totp_provisioning_uri(secret, "alice@quantachain.io", "QuantaChain")
    assert uri.startswith("otpauth://totp/")
    assert "QuantaChain" in uri
    assert verify_totp(secret, pyotp.TOTP(secret).now())
    codes = generate_recovery_codes(count=10)
    assert len(codes) == 10
    assert len(set(codes)) == 10
    assert constant_time_equals("abc123", "abc123")
    assert not constant_time_equals("abc123", "abc124")


@pytest.mark.parametrize(
    ("interval", "expected_sec"),
    [("1m", 60), ("5m", 300), ("15m", 900), ("1h", 3600), ("4h", 14400), ("1d", 86400)],
)
def test_interval_seconds_and_delta_matrix(interval: str, expected_sec: int) -> None:
    assert interval_seconds(interval) == expected_sec
    assert interval_delta(interval) == timedelta(seconds=expected_sec)


@pytest.mark.parametrize("bad_interval", ["", "hourly", "fortnight", "5x"])
def test_invalid_interval_rejected(bad_interval: str) -> None:
    with pytest.raises(ValueError):
        interval_seconds(bad_interval)


@pytest.mark.parametrize(
    ("range_str", "expected_sec"),
    [("1h", 3600), ("24h", 86400), ("7d", 7 * 86400), ("30d", 30 * 86400)],
)
def test_parse_range_matrix(range_str: str, expected_sec: int) -> None:
    assert parse_range(range_str) == timedelta(seconds=expected_sec)


def test_timeutils_utc_and_ms_roundtrip() -> None:
    naive = datetime(2026, 5, 1, 14, 23, 59)
    aware = ensure_utc(naive)
    assert aware.tzinfo == UTC
    ms = to_ms(aware)
    assert from_ms(ms) == aware
    assert floor_time(aware, "5m") == datetime(2026, 5, 1, 14, 20, 0, tzinfo=UTC)
    assert floor_time(aware, "1d") == datetime(2026, 5, 1, 0, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("exc_cls", "expected_status"),
    [
        (AppError, 400),
        (ValidationFailedError, 422),
        (UnauthorizedError, 401),
        (ForbiddenError, 403),
        (NotFoundError, 404),
        (ConflictError, 409),
        (RateLimitedError, 429),
        (FeatureDisabledError, 501),
        (ExternalServiceError, 502),
        (ServiceUnavailableError, 503),
    ],
)
def test_exception_status_codes(exc_cls: type[AppError], expected_status: int) -> None:
    err = exc_cls("boom")
    assert err.status_code == expected_status
    assert "boom" in err.message


def test_pagination_and_sliding_window_and_eventbus() -> None:
    params = PageParams(limit=20, offset=40)
    page = Page(items=[1, 2, 3], total=100, limit=params.limit, offset=params.offset)
    assert page.total == 100
    assert len(page.items) == 3

    lim = SlidingWindowLimiter(limit=2, window_seconds=60)
    assert lim.check("ip1")[0] is True
    assert lim.check("ip1")[0] is True
    assert lim.check("ip1")[0] is False
    assert lim.check("ip2")[0] is True

    bus = EventBus()
    s1 = bus.subscribe(Topics.ALERT)
    s2 = bus.subscribe(Topics.ALERT)
    bus.publish(Topics.ALERT, {"id": "a1"})
    assert bus.subscriber_count == 2
    s1.close()
    s2.close()
    assert bus.subscriber_count == 0
