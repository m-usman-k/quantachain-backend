"""Unit tests for rich HTML + plain-text email alert templates and notification email dispatch."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.integrations.email_templates import (
    render_admin_alert_email,
    render_low_gas_alert_email,
    render_notification_email,
    render_password_reset_email,
)
from app.modules.notifications.models import NotificationType, Severity
from app.modules.notifications.service import NotificationService


@pytest.mark.parametrize(
    ("ntype", "severity", "expected_route"),
    [
        ("whale_alert", "warning", "/onchain"),
        ("fraud_alert", "critical", "/risk"),
        ("trade_signal", "info", "/forecasts"),
        ("order_update", "success", "/trading"),
        ("price_alert", "info", "/markets"),
        ("report_ready", "info", "/research"),
        ("system", "critical", "/admin"),
    ],
)
def test_notification_email_routes_and_badges(ntype: str, severity: str, expected_route: str) -> None:
    text, html = render_notification_email(
        notification_type=ntype,
        severity=severity,
        title="Test Alert Title",
        body="Test alert body message.",
        data={
            "symbol": "BTCUSDT",
            "chain": "ethereum",
            "tx_hash": "0x" + "a" * 64,
            "amount_usd": 1250000,
        },
        recipient_name="Usman",
        frontend_url="https://16.16.208.80.nip.io",
        environment="production",
        timestamp=datetime(2026, 12, 13, 10, 0, 0, tzinfo=UTC),
    )
    assert "Test Alert Title" in text
    assert "Test Alert Title" in html
    assert "$1,250,000.00" in html
    assert "https://etherscan.io/tx/0x" in html
    assert f"https://16.16.208.80.nip.io{expected_route}" in html
    assert "Next Steps" in html
    assert "2026-12-13 10:00:00 UTC" in html


def test_email_templates_escape_html_xss() -> None:
    text, html = render_notification_email(
        notification_type="fraud_alert",
        severity="critical",
        title='<script>alert("xss")</script>',
        body='<img src=x onerror="evil()">',
        data={"address": '0x123<script>bad()</script>'},
        recipient_name="<b>Admin</b>",
    )
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "<img" not in html
    assert "<b>Admin</b>" not in html
    assert "Test" not in text or "<script>" in text


def test_admin_alert_email_contains_metrics_table() -> None:
    text, html = render_admin_alert_email(
        severity="critical",
        title="[QuantaChain] 12 server errors in the last 5 min",
        body="High 5xx error rate detected.",
        metrics_details=[("Environment", "production"), ("P95 Latency", "142 ms")],
    )
    assert "P95 Latency" in text and "142 ms" in text
    assert "P95 Latency" in html and "142 ms" in html
    assert "/admin" in html


def test_password_reset_email_renders_cta_and_expiry() -> None:
    reset_url = "https://16.16.208.80.nip.io/auth/reset-password?token=tok123"
    text, html = render_password_reset_email(recipient_name="Sufian", reset_url=reset_url, expires_minutes=15)
    assert reset_url in text
    assert reset_url in html
    assert "15 minutes" in html
    assert "Reset Your Password" in html


def test_low_gas_alert_email_renders_multi_chain_table() -> None:
    text, html = render_low_gas_alert_email(
        low_wallets=[
            {"chain": "ethereum", "asset": "ETH", "balance": 0.0012, "min_balance": 0.05, "address": "0x1111"},
            {"chain": "tron", "asset": "TRX", "balance": 4.5, "min_balance": 50.0, "address": "T9999"},
        ]
    )
    assert "ETHEREUM" in html and "TRON" in html
    assert "https://etherscan.io/address/0x1111" in html
    assert "https://tronscan.org/#/address/T9999" in html
    assert "/admin/withdrawals" in text


async def test_notification_service_sends_multipart_html_email(db) -> None:  # type: ignore[no-untyped-def]
    mock_email = SimpleNamespace(configured=True, send=AsyncMock(return_value=True))
    service = NotificationService(db, email=mock_email)  # type: ignore[arg-type]
    fake_user = SimpleNamespace(
        email="trader@example.com",
        full_name="Usman",
        is_active=True,
        preferences=SimpleNamespace(notifications=SimpleNamespace(email_alerts=True)),
    )
    service.users = SimpleNamespace(get=AsyncMock(return_value=fake_user))  # type: ignore[assignment]

    await service._send_email_if_enabled(
        "user-1",
        "Whale Outflow Detected",
        "Large ETH outflow from exchange.",
        notification_type=str(NotificationType.WHALE_ALERT),
        severity=str(Severity.WARNING),
        data={"symbol": "ETH", "chain": "ethereum", "amount_usd": 500000},
    )
    assert mock_email.send.await_count == 1
    kwargs = mock_email.send.await_args.kwargs
    assert kwargs["to"] == ["trader@example.com"]
    assert "Whale Outflow Detected" in kwargs["subject"]
    assert "Next Steps" in kwargs["text"]
    assert "<!DOCTYPE html>" in kwargs["html"]
    assert "$500,000.00" in kwargs["html"]


@pytest.mark.parametrize("severity", ["info", "warning", "critical", "success"])
def test_base_email_severity_badges(severity: str) -> None:
    from app.integrations.email_templates import render_base_email

    text, html_out = render_base_email(
        category="system",
        severity=severity,
        title="Severity Check",
        body="Testing severity styling.",
    )
    assert severity.upper() in text
    assert severity.upper() in html_out
    assert "#0b0d10" in html_out
    assert "#12151a" in html_out
    assert "#10b981" in html_out
    assert "#06140e" in html_out
    assert "QuantaChain" in html_out


@pytest.mark.parametrize(
    ("chain", "tx_hash", "expected_prefix"),
    [
        ("ethereum", "0x" + "1" * 64, "https://etherscan.io/tx/0x"),
        ("bsc", "0x" + "2" * 64, "https://bscscan.com/tx/0x"),
        ("polygon", "0x" + "3" * 64, "https://polygonscan.com/tx/0x"),
        ("tron", "a" * 64, "https://tronscan.org/#/transaction/"),
    ],
)
def test_notification_email_explorer_tx_links(chain: str, tx_hash: str, expected_prefix: str) -> None:
    _, html_out = render_notification_email(
        notification_type="whale_alert",
        severity="warning",
        title="Explorer Link Test",
        body="Checking multi-chain explorer links.",
        data={"chain": chain, "tx_hash": tx_hash},
    )
    assert expected_prefix in html_out


@pytest.mark.parametrize(
    ("chain", "address", "expected_prefix"),
    [
        ("ethereum", "0x742d35Cc6634C0532925a3b844Bc454e4438f44e", "https://etherscan.io/address/"),
        ("bsc", "0x742d35Cc6634C0532925a3b844Bc454e4438f44e", "https://bscscan.com/address/"),
        ("polygon", "0x742d35Cc6634C0532925a3b844Bc454e4438f44e", "https://polygonscan.com/address/"),
        ("tron", "T9yD14Nj9j7xAB4dbGeiX9h8unkKHxuWwb", "https://tronscan.org/#/address/"),
    ],
)
def test_notification_email_explorer_address_links(chain: str, address: str, expected_prefix: str) -> None:
    _, html_out = render_notification_email(
        notification_type="fraud_alert",
        severity="critical",
        title="Address Link Test",
        body="Checking multi-chain address links.",
        data={"chain": chain, "address": address},
    )
    assert expected_prefix in html_out


@pytest.mark.parametrize("bad_to", [[], [""]])
async def test_email_client_guards_unconfigured_or_empty(bad_to: list[str]) -> None:
    from app.core.config import Settings
    from app.integrations.email import EmailClient

    client = EmailClient(Settings(smtp_host="", _env_file=None))
    assert not client.configured
    assert await client.send(bad_to if bad_to == [] else ["a@b.com"], "Subj", "Body") is False
    if bad_to == []:
        assert await client.send([], "Subj", "Body") is False


def test_signup_otp_email_renders_dark_emerald_code_box() -> None:
    from app.integrations.email_templates import render_signup_otp_email

    text, html_out = render_signup_otp_email(
        otp="739204",
        email="user@example.com",
        full_name="Usman",
        expires_minutes=10,
        frontend_url="https://16.16.208.80.nip.io",
    )
    assert "739204" in text
    body_html = html_out.split("</head>", 1)[-1]
    assert "739204" in body_html
    assert "ACCOUNT VERIFICATION" in body_html
    assert "SYSTEM HEALTH" not in body_html
    assert "10 min" in body_html
    assert "Verify Your QuantaChain Account" in body_html
