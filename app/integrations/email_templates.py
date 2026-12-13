"""Rich, email-client-safe HTML and plain-text alert templates for QuantaChain."""

from __future__ import annotations

import html
from datetime import UTC, datetime
from typing import Any

SEVERITY_STYLES: dict[str, dict[str, str]] = {
    "critical": {
        "accent": "#f87171",
        "bg": "#2a161a",
        "border": "#5c262d",
        "text": "#f87171",
        "label": "CRITICAL",
    },
    "warning": {
        "accent": "#fbbf24",
        "bg": "#2a2112",
        "border": "#594218",
        "text": "#fbbf24",
        "label": "WARNING",
    },
    "info": {
        "accent": "#38bdf8",
        "bg": "#10232f",
        "border": "#1e4a63",
        "text": "#38bdf8",
        "label": "INFO",
    },
    "success": {
        "accent": "#34d399",
        "bg": "#0e271f",
        "border": "#1b523f",
        "text": "#34d399",
        "label": "SUCCESS",
    },
}

CATEGORY_META: dict[str, dict[str, str]] = {
    "whale_alert": {
        "label": "WHALE ALERT",
        "route": "/onchain",
        "cta": "Inspect On-Chain Flow",
        "guidance": "Review wallet labels, exchange inflow/outflow direction, and 24h netflow impact before adjusting positions.",
    },
    "fraud_alert": {
        "label": "FRAUD & RISK ALERT",
        "route": "/risk",
        "cta": "Open Risk & Contract Scanner",
        "guidance": "Verify smart contract SWC findings, DEX liquidity depth, and AML blacklist status before interacting with this address.",
    },
    "trade_signal": {
        "label": "TRADE SIGNAL",
        "route": "/forecasts",
        "cta": "View Ensemble Forecast",
        "guidance": "Check the 95% bootstrap confidence interval, volatility regime, and realized accuracy before placing any order.",
    },
    "order_update": {
        "label": "ORDER EXECUTION",
        "route": "/trading",
        "cta": "Open Trading Terminal",
        "guidance": "Review your fill price, taker fee, and updated FIFO/WAC position cost basis in the trading terminal.",
    },
    "price_alert": {
        "label": "PRICE ALERT",
        "route": "/markets",
        "cta": "View Live Market",
        "guidance": "Inspect live order book depth, multi-timeframe candles, and technical indicators on the Markets page.",
    },
    "report_ready": {
        "label": "REPORT READY",
        "route": "/research",
        "cta": "Open Research Portal",
        "guidance": "Download your generated PDF forecast or research export directly from the Research and Forecasts views.",
    },
    "system": {
        "label": "SYSTEM ALERT",
        "route": "/admin",
        "cta": "Open Admin Health Console",
        "guidance": "Check API readiness probes, MongoDB latency, recent 5xx error logs, and background scheduler jobs in the Admin Console.",
    },
    "low_gas": {
        "label": "HOT WALLET GAS ALERT",
        "route": "/admin/withdrawals",
        "cta": "Manage Hot Wallets & Withdrawals",
        "guidance": "Top up native gas on the listed hot-wallet addresses promptly so user withdrawals and auto-sweeps do not stall.",
    },
    "password_reset": {
        "label": "SECURITY · PASSWORD RESET",
        "route": "/auth/login",
        "cta": "Reset Password",
        "guidance": "If you did not initiate this request, ignore this email and review active sessions and MFA settings in /settings.",
    },
}

EXPLORER_BASES: dict[str, str] = {
    "ethereum": "https://etherscan.io",
    "eth": "https://etherscan.io",
    "bsc": "https://bscscan.com",
    "polygon": "https://polygonscan.com",
    "matic": "https://polygonscan.com",
    "tron": "https://tronscan.org/#",
    "trx": "https://tronscan.org/#",
}


def _fmt_timestamp(ts: datetime | None) -> str:
    dt = ts or datetime.now(UTC)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _explorer_url(chain: str | None, *, tx_hash: str | None = None, address: str | None = None) -> str | None:
    if not chain:
        return None
    base = EXPLORER_BASES.get(chain.strip().lower())
    if not base:
        return None
    is_tron = chain.strip().lower() in ("tron", "trx")
    if tx_hash:
        return f"{base}/transaction/{tx_hash}" if is_tron else f"{base}/tx/{tx_hash}"
    if address:
        return f"{base}/address/{address}"
    return None


def _is_mono_key(key: str) -> bool:
    low = key.lower()
    return any(tok in low for tok in ("hash", "address", "tx", "id", "host", "symbol"))


def render_base_email(
    *,
    category: str,
    severity: str,
    title: str,
    body: str,
    details: list[tuple[str, str]] | None = None,
    links: list[tuple[str, str]] | None = None,
    table_headers: list[str] | None = None,
    table_rows: list[list[str]] | None = None,
    cta_label: str | None = None,
    cta_url: str | None = None,
    guidance: str | None = None,
    recipient_name: str | None = None,
    frontend_url: str = "https://16.16.208.80.nip.io",
    environment: str = "production",
    timestamp: datetime | None = None,
    extra_footer_note: str | None = None,
) -> tuple[str, str]:
    """Render a clean, responsive HTML + plain-text email pair."""
    sev_key = severity.lower() if severity.lower() in SEVERITY_STYLES else "info"
    sev = SEVERITY_STYLES[sev_key]
    cat_meta = CATEGORY_META.get(category, CATEGORY_META["system"])
    ts_str = _fmt_timestamp(timestamp)
    base_url = frontend_url.rstrip("/")
    resolved_cta_url = cta_url or f"{base_url}{cat_meta['route']}"
    resolved_cta_label = cta_label or cat_meta["cta"]
    resolved_guidance = guidance or cat_meta["guidance"]
    greeting = f"Hello {recipient_name}," if recipient_name else "Hello,"

    # Plain-text version
    txt_lines = [
        f"QuantaChain [{sev['label']} - {cat_meta['label']}]",
        title,
        "=" * min(64, max(24, len(title))),
        "",
        greeting,
        "",
        body.strip(),
    ]
    if details:
        txt_lines.append("")
        txt_lines.append("Details:")
        for k, v in details:
            txt_lines.append(f"  - {k}: {v}")
    if table_headers and table_rows:
        txt_lines.append("")
        txt_lines.append(" | ".join(table_headers))
        for r in table_rows:
            txt_lines.append(" | ".join(r))
    if links:
        txt_lines.append("")
        txt_lines.append("References:")
        for lbl, url in links:
            txt_lines.append(f"  - {lbl}: {url}")
    txt_lines.extend([
        "",
        f"Recommended Next Steps: {resolved_guidance}",
        f"Action Link ({resolved_cta_label}): {resolved_cta_url}",
        "",
        f"Timestamp: {ts_str} | Environment: {environment}",
        f"Manage alert preferences: {base_url}/settings",
    ])
    if extra_footer_note:
        txt_lines.append(extra_footer_note)
    plain_text = "\n".join(txt_lines)

    # HTML escaped values
    e_title = html.escape(title)
    e_body = "<br>".join(html.escape(line) for line in body.strip().splitlines())
    e_greeting = html.escape(greeting)
    e_env = html.escape(environment.upper())
    e_ts = html.escape(ts_str)
    e_badge = html.escape(f"{sev['label']} \u00b7 {cat_meta['label']}")
    e_guidance = html.escape(resolved_guidance)
    e_cta_label = html.escape(resolved_cta_label)
    e_cta_url = html.escape(resolved_cta_url, quote=True)
    e_settings_url = html.escape(f"{base_url}/settings", quote=True)
    e_home_url = html.escape(base_url, quote=True)

    details_html = ""
    if details:
        rows_html = []
        for idx, (k, v) in enumerate(details):
            bg = "#191d24" if idx % 2 == 0 else "#12151a"
            mono = "font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px;" if _is_mono_key(k) else ""
            rows_html.append(
                f'<tr>'
                f'<td style="padding: 9px 12px; background-color: {bg}; border-bottom: 1px solid #232933; color: #8b95a7; font-size: 12px; font-weight: 600; width: 34%; vertical-align: top;">{html.escape(k)}</td>'
                f'<td style="padding: 9px 12px; background-color: {bg}; border-bottom: 1px solid #232933; color: #f1f5f9; font-size: 13px; {mono} word-break: break-all; vertical-align: top;">{html.escape(v)}</td>'
                f'</tr>'
            )
        details_html = (
            '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
            'style="margin: 18px 0; border: 1px solid #232933; border-radius: 10px; border-collapse: separate; overflow: hidden;">'
            + "".join(rows_html)
            + "</table>"
        )

    grid_html = ""
    if table_headers and table_rows:
        th_cells = "".join(
            f'<th align="left" style="padding: 9px 10px; background-color: #191d24; border-bottom: 1px solid #353d4b; color: #cbd5e1; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;">{html.escape(h)}</th>'
            for h in table_headers
        )
        tr_cells = []
        for idx, r in enumerate(table_rows):
            bg = "#12151a" if idx % 2 == 0 else "#191d24"
            tds = "".join(
                f'<td style="padding: 8px 10px; background-color: {bg}; border-bottom: 1px solid #232933; color: #f1f5f9; font-size: 12px; word-break: break-all;">{html.escape(c)}</td>'
                for c in r
            )
            tr_cells.append(f"<tr>{tds}</tr>")
        grid_html = (
            '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
            'style="margin: 18px 0; border: 1px solid #232933; border-radius: 10px; border-collapse: separate; overflow: hidden;">'
            f"<thead><tr>{th_cells}</tr></thead><tbody>{''.join(tr_cells)}</tbody></table>"
        )

    links_html = ""
    if links:
        link_items = " &nbsp;|&nbsp; ".join(
            f'<a href="{html.escape(url, quote=True)}" style="color: #34d399; text-decoration: none; font-weight: 600;">{html.escape(lbl)} &rarr;</a>'
            for lbl, url in links
        )
        links_html = f'<p style="margin: 0 0 16px 0; font-size: 12px; color: #8b95a7;">Explorer / References: {link_items}</p>'

    extra_note_html = (
        f'<p style="margin: 8px 0 0 0; font-size: 11px; color: #8b95a7;">{html.escape(extra_footer_note)}</p>'
        if extra_footer_note
        else ""
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"></head>
<body style="margin: 0; padding: 0; background-color: #0b0d10; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; color: #f1f5f9;">
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background-color: #0b0d10; padding: 28px 12px;">
    <tr>
      <td align="center">
        <table role="presentation" width="600" cellpadding="0" cellspacing="0" style="max-width: 600px; width: 100%; background-color: #12151a; border: 1px solid #232933; border-radius: 14px; overflow: hidden;">
          <tr>
            <td style="height: 4px; background-color: {sev['accent']}; font-size: 0; line-height: 0;">&nbsp;</td>
          </tr>
          <tr>
            <td style="background-color: #090b0e; border-bottom: 1px solid #232933; padding: 20px 28px;">
              <table role="presentation" width="100%" cellpadding="0" cellspacing="0">
                <tr>
                  <td align="left" style="vertical-align: middle;">
                    <table role="presentation" cellpadding="0" cellspacing="0">
                      <tr>
                        <td style="vertical-align: middle; padding-right: 10px;">
                          <div style="width: 30px; height: 30px; line-height: 30px; text-align: center; border-radius: 9px; background-color: #1a3229; border: 1px solid #2d5c4a; color: #34d399; font-size: 15px; font-weight: 800;">Q</div>
                        </td>
                        <td style="vertical-align: middle;">
                          <span style="font-size: 18px; font-weight: 700; color: #f1f5f9; letter-spacing: -0.02em;">quantachain</span>
                          <span style="display: block; font-size: 11px; color: #8b95a7; margin-top: 2px;">Cryptocurrency Intelligence &amp; Risk Monitoring</span>
                        </td>
                      </tr>
                    </table>
                  </td>
                  <td align="right" style="vertical-align: middle;">
                    <span style="display: inline-block; padding: 4px 10px; border-radius: 999px; background-color: #191d24; border: 1px solid #353d4b; color: #34d399; font-size: 10px; font-weight: 700; letter-spacing: 0.06em;">{e_env}</span>
                  </td>
                </tr>
              </table>
            </td>
          </tr>
          <tr>
            <td style="padding: 26px 28px 20px 28px;">
              <div style="margin-bottom: 14px;">
                <span style="display: inline-block; padding: 4px 11px; border-radius: 999px; background-color: {sev['bg']}; border: 1px solid {sev['border']}; color: {sev['text']}; font-size: 11px; font-weight: 700; letter-spacing: 0.05em;">{e_badge}</span>
              </div>
              <h1 style="margin: 0 0 12px 0; font-size: 20px; line-height: 1.35; font-weight: 700; color: #f1f5f9;">{e_title}</h1>
              <p style="margin: 0 0 10px 0; font-size: 14px; line-height: 1.6; color: #cbd5e1;">{e_greeting}</p>
              <p style="margin: 0 0 16px 0; font-size: 14px; line-height: 1.65; color: #cbd5e1;">{e_body}</p>
              {details_html}
              {grid_html}
              {links_html}
              <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="margin: 16px 0 22px 0; background-color: #191d24; border: 1px solid #232933; border-left: 3px solid {sev['accent']}; border-radius: 8px;">
                <tr>
                  <td style="padding: 12px 14px;">
                    <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #34d399; margin-bottom: 4px;">Recommended Next Steps</div>
                    <div style="font-size: 13px; line-height: 1.55; color: #cbd5e1;">{e_guidance}</div>
                  </td>
                </tr>
              </table>
              <table role="presentation" cellpadding="0" cellspacing="0" style="margin: 0 0 8px 0;">
                <tr>
                  <td align="center" style="border-radius: 10px; background-color: #10b981; background: linear-gradient(155deg, #22c55e, #10b981);">
                    <a href="{e_cta_url}" style="display: inline-block; padding: 12px 22px; font-size: 13px; font-weight: 700; color: #06140e; text-decoration: none; border-radius: 10px;">{e_cta_label} &rarr;</a>
                  </td>
                </tr>
              </table>
            </td>
          </tr>
          <tr>
            <td style="background-color: #090b0e; border-top: 1px solid #232933; padding: 16px 28px;">
              <p style="margin: 0 0 6px 0; font-size: 11px; color: #8b95a7;">Event Timestamp: <strong style="color: #cbd5e1;">{e_ts}</strong></p>
              <p style="margin: 0; font-size: 11px; color: #8b95a7;">
                <a href="{e_home_url}" style="color: #34d399; text-decoration: none;">Open Dashboard</a>
                &nbsp;&middot;&nbsp;
                <a href="{e_settings_url}" style="color: #34d399; text-decoration: none;">Manage Alert Preferences</a>
              </p>
              {extra_note_html}
            </td>
          </tr>
        </table>
      </td>
    </tr>
  </table>
</body>
</html>"""
    return plain_text, html_doc


def render_notification_email(
    *,
    notification_type: str,
    severity: str,
    title: str,
    body: str,
    data: dict[str, Any] | None = None,
    recipient_name: str | None = None,
    frontend_url: str = "https://16.16.208.80.nip.io",
    environment: str = "production",
    timestamp: datetime | None = None,
) -> tuple[str, str]:
    payload = data or {}
    details: list[tuple[str, str]] = []
    label_map = {
        "symbol": "Asset",
        "chain": "Network",
        "amount_usd": "USD Value",
        "amount": "Amount",
        "flow_type": "Flow Type",
        "risk_score": "Risk Score",
        "risk_label": "Risk Level",
        "tx_hash": "Transaction Hash",
        "address": "Address",
        "pair_address": "Pair Address",
        "signal": "Signal",
        "horizon": "Horizon",
        "confidence": "Confidence",
        "order_id": "Order ID",
        "status": "Status",
    }
    for key, label in label_map.items():
        val = payload.get(key)
        if val is not None and str(val).strip() != "":
            if key == "amount_usd" and isinstance(val, (int, float)):
                details.append((label, f"${val:,.2f}"))
            else:
                details.append((label, str(val)))

    links: list[tuple[str, str]] = []
    chain = str(payload.get("chain") or "ethereum")
    tx_url = _explorer_url(chain, tx_hash=payload.get("tx_hash"))
    addr_url = _explorer_url(chain, address=payload.get("address") or payload.get("pair_address"))
    if tx_url:
        links.append(("View Transaction on Explorer", tx_url))
    if addr_url:
        links.append(("Inspect Address on Explorer", addr_url))

    return render_base_email(
        category=notification_type,
        severity=severity,
        title=title,
        body=body,
        details=details or None,
        links=links or None,
        recipient_name=recipient_name,
        frontend_url=frontend_url,
        environment=environment,
        timestamp=timestamp,
    )


def render_admin_alert_email(
    *,
    severity: str,
    title: str,
    body: str,
    metrics_details: list[tuple[str, str]] | None = None,
    frontend_url: str = "https://16.16.208.80.nip.io",
    environment: str = "production",
    timestamp: datetime | None = None,
) -> tuple[str, str]:
    return render_base_email(
        category="system",
        severity=severity,
        title=title,
        body=body,
        details=metrics_details,
        frontend_url=frontend_url,
        environment=environment,
        timestamp=timestamp,
        extra_footer_note="Sent to configured QuantaChain platform administrators.",
    )


def render_password_reset_email(
    *,
    recipient_name: str | None,
    reset_url: str,
    expires_minutes: int = 15,
    frontend_url: str = "https://16.16.208.80.nip.io",
    environment: str = "production",
    timestamp: datetime | None = None,
) -> tuple[str, str]:
    return render_base_email(
        category="password_reset",
        severity="warning",
        title="Password Reset Request",
        body=(
            "A password reset was requested for your QuantaChain account. "
            f"Use the button below to choose a new password. This link expires in {expires_minutes} minutes "
            "and can only be used once."
        ),
        details=[
            ("Link Validity", f"{expires_minutes} minutes"),
            ("Reset URL", reset_url),
        ],
        cta_label="Reset Your Password",
        cta_url=reset_url,
        recipient_name=recipient_name or "Trader",
        frontend_url=frontend_url,
        environment=environment,
        timestamp=timestamp,
        extra_footer_note="For your security, QuantaChain staff will never ask for your password or 2FA codes.",
    )


def render_low_gas_alert_email(
    *,
    low_wallets: list[dict[str, Any]],
    frontend_url: str = "https://16.16.208.80.nip.io",
    environment: str = "production",
    timestamp: datetime | None = None,
) -> tuple[str, str]:
    rows = [
        [
            str(w.get("chain", "")).upper(),
            str(w.get("asset", "")),
            f"{float(w.get('balance', 0.0)):.6g}",
            f"{float(w.get('min_balance', 0.0)):g}",
            str(w.get("address", "")),
        ]
        for w in low_wallets
    ]
    links: list[tuple[str, str]] = []
    for w in low_wallets[:3]:
        url = _explorer_url(str(w.get("chain", "")), address=str(w.get("address", "")))
        if url:
            links.append((f"{str(w.get('chain', '')).upper()} Explorer", url))

    return render_base_email(
        category="low_gas",
        severity="critical",
        title=f"Low Hot-Wallet Native Gas on {len(low_wallets)} Network(s)",
        body=(
            "One or more custodial hot wallets have dropped below their minimum native gas threshold. "
            "Pending user withdrawals and deposit address auto-sweeps may fail until gas is replenished."
        ),
        table_headers=["Network", "Gas Asset", "Current Balance", "Min Threshold", "Hot-Wallet Address"],
        table_rows=rows,
        links=links or None,
        frontend_url=frontend_url,
        environment=environment,
        timestamp=timestamp,
        extra_footer_note="Sent by QuantaChain Custodial Wallet Monitor.",
    )


__all__ = [
    "render_admin_alert_email",
    "render_base_email",
    "render_low_gas_alert_email",
    "render_notification_email",
    "render_password_reset_email",
]
