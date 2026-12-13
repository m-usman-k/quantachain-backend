"""Clean, modern HTML and plain-text email alert templates matching QuantaChain's dark emerald theme."""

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
        "label": "FRAUD & RISK",
        "route": "/risk",
        "cta": "Open Contract Scanner",
        "guidance": "Verify smart contract SWC findings, DEX liquidity depth, and AML blacklist status before interacting.",
    },
    "trade_signal": {
        "label": "TRADE SIGNAL",
        "route": "/forecasts",
        "cta": "View Ensemble Forecast",
        "guidance": "Check the 95% bootstrap confidence interval, volatility regime, and realized accuracy before placing an order.",
    },
    "order_update": {
        "label": "ORDER EXECUTION",
        "route": "/trading",
        "cta": "Open Trading Terminal",
        "guidance": "Review your fill price, taker fee, and updated FIFO/WAC position cost basis in the terminal.",
    },
    "price_alert": {
        "label": "PRICE ALERT",
        "route": "/markets",
        "cta": "View Live Market",
        "guidance": "Inspect live order book depth, multi-timeframe candles, and technical indicators on Markets.",
    },
    "report_ready": {
        "label": "REPORT READY",
        "route": "/research",
        "cta": "Open Research Portal",
        "guidance": "Download your generated PDF forecast or research export directly from Research or Forecasts.",
    },
    "system": {
        "label": "SYSTEM HEALTH",
        "route": "/admin",
        "cta": "Open Admin Console",
        "guidance": "Check API readiness probes, MongoDB latency, recent 5xx logs, and scheduler jobs in Admin.",
    },
    "low_gas": {
        "label": "WALLET GAS",
        "route": "/admin/withdrawals",
        "cta": "Manage Hot Wallets",
        "guidance": "Top up native gas on the listed hot-wallet addresses promptly so withdrawals and auto-sweeps do not stall.",
    },
    "password_reset": {
        "label": "ACCOUNT SECURITY",
        "route": "/auth/login",
        "cta": "Reset Password",
        "guidance": "If you did not request this reset, ignore this email and review your active sessions and 2FA in Settings.",
    },
}

EXPLORER_BASES: dict[str, str] = {
    "bitcoin": "https://mempool.space",
    "btc": "https://mempool.space",
    "ethereum": "https://etherscan.io",
    "eth": "https://etherscan.io",
    "bsc": "https://bscscan.com",
    "bnb": "https://bscscan.com",
    "solana": "https://solscan.io",
    "sol": "https://solscan.io",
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
    low_chain = chain.strip().lower()
    is_tron = low_chain in ("tron", "trx")
    is_solana = low_chain in ("solana", "sol")
    if tx_hash:
        return f"{base}/transaction/{tx_hash}" if is_tron else f"{base}/tx/{tx_hash}"
    if address:
        return f"{base}/account/{address}" if is_solana else f"{base}/address/{address}"
    return None


def _is_mono_key(key: str) -> bool:
    low = key.lower()
    return any(tok in low for tok in ("hash", "address", "tx", "id", "host", "symbol", "url"))


def render_base_email(
    *,
    category: str,
    severity: str,
    title: str,
    body: str,
    details: list[tuple[str, str]] | None = None,
    kpis: list[tuple[str, str]] | None = None,
    resource_cards: list[dict[str, str]] | None = None,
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
    """Render a clean, responsive dark-theme HTML + plain-text email pair."""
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
        f"quantachain [{sev['label']} - {cat_meta['label']}]",
        title,
        "=" * min(64, max(24, len(title))),
        "",
        greeting,
        "",
        body.strip(),
    ]
    if kpis:
        txt_lines.append("")
        txt_lines.append("Summary: " + " | ".join(f"{k}: {v}" for k, v in kpis))
    if details:
        txt_lines.append("")
        txt_lines.append("Details:")
        for k, v in details:
            txt_lines.append(f"  - {k}: {v}")
    if resource_cards:
        txt_lines.append("")
        for card in resource_cards:
            txt_lines.append(f"  * {card.get('title', '')} ({card.get('status', '')}) - {card.get('subtitle', '')}")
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
        f"Next Steps: {resolved_guidance}",
        f"{resolved_cta_label}: {resolved_cta_url}",
        "",
        f"Timestamp: {ts_str} | Environment: {environment}",
        f"Alert Preferences: {base_url}/settings",
    ])
    if extra_footer_note:
        txt_lines.append(extra_footer_note)
    plain_text = "\n".join(txt_lines)

    # Escaped HTML values
    e_title = html.escape(title)
    e_body = "<br>".join(html.escape(line) for line in body.strip().splitlines())
    e_greeting = html.escape(greeting)
    e_env = html.escape(environment.upper())
    e_ts = html.escape(ts_str)
    e_sev_lbl = html.escape(sev["label"])
    e_cat_lbl = html.escape(cat_meta["label"])
    e_guidance = html.escape(resolved_guidance)
    e_cta_label = html.escape(resolved_cta_label)
    e_cta_url = html.escape(resolved_cta_url, quote=True)
    e_settings_url = html.escape(f"{base_url}/settings", quote=True)
    e_home_url = html.escape(base_url, quote=True)
    e_preheader = html.escape(f"{sev['label']} {cat_meta['label']}: {title} - {body.strip()[:110]}")

    # Optional KPI strip (up to 3 clean stat tiles)
    kpis_html = ""
    if kpis:
        cols = []
        pct = max(30, 100 // max(1, len(kpis[:3])))
        for idx, (k, v) in enumerate(kpis[:3]):
            pad_l = "0" if idx == 0 else "6px"
            pad_r = "0" if idx == len(kpis[:3]) - 1 else "6px"
            cols.append(
                f'<td width="{pct}%" style="padding: 0 {pad_r} 0 {pad_l}; vertical-align: top;">'
                f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
                f'style="background-color: #171b22; border: 1px solid #232933; border-radius: 10px;">'
                f'<tr><td style="padding: 12px 14px;">'
                f'<div style="font-size: 11px; color: #8b95a7; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;">{html.escape(k)}</div>'
                f'<div style="font-size: 16px; color: #f1f5f9; font-weight: 700; margin-top: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;">{html.escape(v)}</div>'
                f'</td></tr></table></td>'
            )
        kpis_html = (
            '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="margin: 20px 0 6px 0;">'
            f'<tr>{"".join(cols)}</tr></table>'
        )

    # Stacked full-width resource cards (used for hot wallets & multi-item alerts)
    cards_html = ""
    if resource_cards:
        card_blocks = []
        for card in resource_cards:
            c_title = html.escape(card.get("title", ""))
            c_status = html.escape(card.get("status", ""))
            c_sub = html.escape(card.get("subtitle", ""))
            c_link_lbl = card.get("link_label")
            c_link_url = card.get("link_url")
            link_cell = (
                f'<td align="right" style="vertical-align: middle; white-space: nowrap;">'
                f'<a href="{html.escape(c_link_url, quote=True)}" style="font-size: 12px; font-weight: 600; color: #34d399; text-decoration: none;">{html.escape(c_link_lbl or "Explorer")} &rarr;</a>'
                f'</td>'
                if c_link_url
                else ""
            )
            card_blocks.append(
                '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
                'style="margin: 10px 0; background-color: #171b22; border: 1px solid #232933; border-radius: 10px;">'
                '<tr><td style="padding: 14px 16px;">'
                '<table role="presentation" width="100%" cellpadding="0" cellspacing="0">'
                '<tr>'
                f'<td align="left" style="font-size: 13px; font-weight: 700; color: #f1f5f9;">{c_title}</td>'
                f'<td align="right" style="font-size: 12px; font-weight: 700; color: {sev["text"]}; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;">{c_status}</td>'
                '</tr>'
                '</table>'
                '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="margin-top: 8px; padding-top: 8px; border-top: 1px solid #232933;">'
                '<tr>'
                f'<td align="left" style="font-size: 12px; color: #cbd5e1; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; word-break: break-all;">{c_sub}</td>'
                f'{link_cell}'
                '</tr>'
                '</table>'
                '</td></tr></table>'
            )
        cards_html = '<div style="margin: 14px 0 8px 0;">' + "".join(card_blocks) + "</div>"

    # Clean hairline-separated key-value list (no heavy outer box clutter)
    details_html = ""
    if details:
        rows_html = []
        for idx, (k, v) in enumerate(details):
            bdr = "border-bottom: 1px solid #1f252e;" if idx < len(details) - 1 else ""
            mono = "font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px;" if _is_mono_key(k) else "font-size: 13px;"
            rows_html.append(
                f'<tr>'
                f'<td style="padding: 10px 0; {bdr} color: #8b95a7; font-size: 12px; font-weight: 600; width: 36%; vertical-align: top;">{html.escape(k)}</td>'
                f'<td align="right" style="padding: 10px 0; {bdr} color: #f1f5f9; {mono} word-break: break-word; vertical-align: top;">{html.escape(v)}</td>'
                f'</tr>'
            )
        details_html = (
            '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
            'style="margin: 18px 0 6px 0; border-top: 1px solid #1f252e; border-bottom: 1px solid #1f252e;">'
            + "".join(rows_html)
            + "</table>"
        )

    # Optional fallback multi-column table if explicitly passed
    grid_html = ""
    if table_headers and table_rows:
        th_cells = "".join(
            f'<th align="left" style="padding: 8px 10px; border-bottom: 1px solid #232933; color: #8b95a7; font-size: 11px; font-weight: 700; text-transform: uppercase;">{html.escape(h)}</th>'
            for h in table_headers
        )
        tr_cells = []
        for r in table_rows:
            tds = "".join(
                f'<td style="padding: 8px 10px; border-bottom: 1px solid #1f252e; color: #cbd5e1; font-size: 12px;">{html.escape(c)}</td>'
                for c in r
            )
            tr_cells.append(f"<tr>{tds}</tr>")
        grid_html = (
            '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="margin: 16px 0;">'
            f"<thead><tr>{th_cells}</tr></thead><tbody>{''.join(tr_cells)}</tbody></table>"
        )

    links_html = ""
    if links:
        link_items = " &nbsp;&middot;&nbsp; ".join(
            f'<a href="{html.escape(url, quote=True)}" style="color: #34d399; text-decoration: none; font-weight: 600;">{html.escape(lbl)} &rarr;</a>'
            for lbl, url in links
        )
        links_html = f'<p style="margin: 14px 0 0 0; font-size: 12px; color: #8b95a7;">{link_items}</p>'

    extra_note_html = (
        f'<p style="margin: 6px 0 0 0; font-size: 11px; color: #8b95a7;">{html.escape(extra_footer_note)}</p>'
        if extra_footer_note
        else ""
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="color-scheme" content="dark">
  <meta name="supported-color-schemes" content="dark">
</head>
<body style="margin: 0; padding: 0; background-color: #0b0d10; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; color: #f1f5f9;">
  <span style="display: none; max-height: 0; overflow: hidden; opacity: 0; color: transparent;">{e_preheader}</span>
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background-color: #0b0d10; padding: 32px 12px;">
    <tr>
      <td align="center">
        <table role="presentation" width="600" cellpadding="0" cellspacing="0" style="max-width: 600px; width: 100%; background-color: #12151a; border: 1px solid #232933; border-radius: 16px; overflow: hidden;">
          <tr>
            <td style="height: 3px; background-color: {sev['accent']}; font-size: 0; line-height: 0;">&nbsp;</td>
          </tr>
          <tr>
            <td style="padding: 22px 32px; border-bottom: 1px solid #1f252e; background-color: #0e1116;">
              <table role="presentation" width="100%" cellpadding="0" cellspacing="0">
                <tr>
                  <td align="left" style="vertical-align: middle;">
                    <span style="display: inline-block; width: 8px; height: 8px; border-radius: 999px; background-color: #10b981; vertical-align: middle; margin-right: 8px;"></span>
                    <span style="font-size: 19px; font-weight: 700; color: #f1f5f9; letter-spacing: -0.03em; vertical-align: middle;">quantachain</span>
                  </td>
                  <td align="right" style="vertical-align: middle;">
                    <span style="display: inline-block; padding: 4px 10px; border-radius: 999px; background-color: #171b22; border: 1px solid #232933; color: #8b95a7; font-size: 10px; font-weight: 700; letter-spacing: 0.08em;">{e_env}</span>
                  </td>
                </tr>
              </table>
            </td>
          </tr>
          <tr>
            <td style="padding: 28px 32px 28px 32px;">
              <table role="presentation" cellpadding="0" cellspacing="0" style="margin-bottom: 14px;">
                <tr>
                  <td style="padding-right: 10px; vertical-align: middle;">
                    <span style="display: inline-block; padding: 4px 10px; border-radius: 999px; background-color: {sev['bg']}; border: 1px solid {sev['border']}; color: {sev['text']}; font-size: 10px; font-weight: 700; letter-spacing: 0.06em;">{e_sev_lbl}</span>
                  </td>
                  <td style="font-size: 11px; font-weight: 600; letter-spacing: 0.06em; color: #8b95a7; vertical-align: middle;">{e_cat_lbl}</td>
                </tr>
              </table>
              <h1 style="margin: 0 0 12px 0; font-size: 22px; line-height: 1.3; font-weight: 700; color: #f1f5f9; letter-spacing: -0.02em;">{e_title}</h1>
              <p style="margin: 0 0 8px 0; font-size: 14px; line-height: 1.6; color: #cbd5e1;">{e_greeting}</p>
              <p style="margin: 0; font-size: 14px; line-height: 1.65; color: #cbd5e1;">{e_body}</p>
              {kpis_html}
              {cards_html}
              {details_html}
              {grid_html}
              {links_html}
              <div style="margin: 22px 0 24px 0; padding: 2px 0 2px 14px; border-left: 2px solid {sev['accent']};">
                <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #34d399; margin-bottom: 4px;">Next Steps</div>
                <div style="font-size: 13px; line-height: 1.55; color: #cbd5e1;">{e_guidance}</div>
              </div>
              <table role="presentation" cellpadding="0" cellspacing="0">
                <tr>
                  <td align="center" style="border-radius: 10px; background-color: #10b981; background: linear-gradient(155deg, #22c55e, #10b981);">
                    <a href="{e_cta_url}" style="display: inline-block; padding: 13px 24px; font-size: 13px; font-weight: 700; color: #06140e; text-decoration: none; border-radius: 10px;">{e_cta_label} &rarr;</a>
                  </td>
                </tr>
              </table>
            </td>
          </tr>
          <tr>
            <td style="background-color: #090b0e; border-top: 1px solid #1f252e; padding: 18px 32px;">
              <p style="margin: 0 0 6px 0; font-size: 11px; color: #8b95a7;">Event Timestamp: <strong style="color: #cbd5e1;">{e_ts}</strong></p>
              <p style="margin: 0; font-size: 11px; color: #8b95a7;">
                <a href="{e_home_url}" style="color: #34d399; text-decoration: none;">Dashboard</a>
                &nbsp;&middot;&nbsp;
                <a href="{e_settings_url}" style="color: #34d399; text-decoration: none;">Alert Preferences</a>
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
    kpis: list[tuple[str, str]] = []
    if payload.get("symbol"):
        kpis.append(("Asset", str(payload["symbol"])))
    if isinstance(payload.get("amount_usd"), (int, float)):
        kpis.append(("USD Value", f"${payload['amount_usd']:,.2f}"))
    elif payload.get("risk_score") is not None:
        kpis.append(("Risk Score", f"{payload['risk_score']}/100"))
    if payload.get("chain"):
        kpis.append(("Network", str(payload["chain"]).upper()))

    details: list[tuple[str, str]] = []
    label_map = {
        "amount": "Amount",
        "flow_type": "Flow Type",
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
            details.append((label, str(val)))

    links: list[tuple[str, str]] = []
    chain = str(payload.get("chain") or "ethereum")
    tx_url = _explorer_url(chain, tx_hash=payload.get("tx_hash"))
    addr_url = _explorer_url(chain, address=payload.get("address") or payload.get("pair_address"))
    if tx_url:
        links.append(("View Transaction", tx_url))
    if addr_url:
        links.append(("Inspect Address", addr_url))

    return render_base_email(
        category=notification_type,
        severity=severity,
        title=title,
        body=body,
        kpis=kpis or None,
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
    kpis: list[tuple[str, str]] = []
    details: list[tuple[str, str]] = []
    for k, v in (metrics_details or []):
        if k in ("5xx Error Count", "P95 Latency", "Total Requests") and len(kpis) < 3:
            kpis.append((k, v.split(" ")[0] if k == "5xx Error Count" else v))
        else:
            details.append((k, v))

    return render_base_email(
        category="system",
        severity=severity,
        title=title,
        body=body,
        kpis=kpis or None,
        details=details or None,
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
        extra_footer_note="QuantaChain staff will never ask for your password or 2FA codes.",
    )


def render_low_gas_alert_email(
    *,
    low_wallets: list[dict[str, Any]],
    frontend_url: str = "https://16.16.208.80.nip.io",
    environment: str = "production",
    timestamp: datetime | None = None,
) -> tuple[str, str]:
    cards: list[dict[str, str]] = []
    for w in low_wallets:
        chain = str(w.get("chain", ""))
        asset = str(w.get("asset", ""))
        bal = float(w.get("balance", 0.0))
        min_bal = float(w.get("min_balance", 0.0))
        addr = str(w.get("address", ""))
        cards.append({
            "title": f"{chain.upper()} ({asset})",
            "status": f"{bal:.6g} {asset}  /  min {min_bal:g} {asset}",
            "subtitle": addr,
            "link_label": "Explorer",
            "link_url": _explorer_url(chain, address=addr) or "",
        })

    return render_base_email(
        category="low_gas",
        severity="critical",
        title=f"Low Hot-Wallet Native Gas ({len(low_wallets)} Network{'s' if len(low_wallets) != 1 else ''})",
        body=(
            "One or more custodial hot wallets have dropped below their minimum native gas threshold. "
            "Pending user withdrawals and deposit address sweeps may stall until native gas is replenished."
        ),
        kpis=[
            ("Networks Low", str(len(low_wallets))),
            ("Auto-Sweep", "Paused on Low Gas"),
        ],
        resource_cards=cards,
        frontend_url=frontend_url,
        environment=environment,
        timestamp=timestamp,
        extra_footer_note="Sent by QuantaChain Custodial Wallet Monitor.",
    )


def render_signup_otp_email(
    *,
    otp: str,
    email: str,
    full_name: str | None = None,
    expires_minutes: int = 10,
    frontend_url: str = "",
) -> tuple[str, str]:
    """Render a dark-emerald HTML and plain-text signup email OTP verification message."""
    greeting = f"Hi {full_name.strip()}," if full_name and full_name.strip() else "Welcome to QuantaChain,"
    safe_otp = html.escape(otp.strip())
    otp_card = (
        '<div style="margin: 18px 0; padding: 18px 16px; text-align: center; '
        'background-color: #06140e; border: 1px solid #10b981; border-radius: 10px;">'
        '<div style="font-size: 11px; letter-spacing: 1.5px; text-transform: uppercase; '
        'color: #34d399; margin-bottom: 8px; font-weight: 600;">Verification Code</div>'
        f'<div style="font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; '
        f'font-size: 32px; font-weight: 700; letter-spacing: 8px; color: #f8fafc;">{safe_otp}</div>'
        f'<div style="font-size: 12px; color: #94a3b8; margin-top: 8px;">Expires in {expires_minutes} minutes</div>'
        "</div>"
    )
    text_body, html_body = render_base_email(
        category="system",
        severity="success",
        title="Verify Your QuantaChain Account",
        body=(
            f"{greeting} use the 6-digit verification code below to confirm {email} "
            f"and activate your QuantaChain account. Do not share this code with anyone."
        ),
        kpis=[
            ("Account", email),
            ("Expires In", f"{expires_minutes} min"),
        ],
        cta_label="Open QuantaChain",
        cta_url=f"{frontend_url.rstrip('/')}/auth/register" if frontend_url else "",
        frontend_url=frontend_url,
        extra_footer_note="If you did not create a QuantaChain account, you can safely ignore this email.",
    )
    html_body = html_body.replace("<!-- RESOURCE_CARDS -->", otp_card)
    if otp_card not in html_body:
        html_body = html_body.replace(
            "Verify Your QuantaChain Account",
            f"Verify Your QuantaChain Account{otp_card}",
            1,
        )
    text_body = f"Your QuantaChain verification code is: {otp}\nThis code expires in {expires_minutes} minutes.\n\n{text_body}"
    return text_body, html_body


__all__ = [
    "render_admin_alert_email",
    "render_base_email",
    "render_low_gas_alert_email",
    "render_notification_email",
    "render_password_reset_email",
    "render_signup_otp_email",
]
