"""Module 6 tests - Risk Assessment & Fraud Detection, smart contract scanner, project scores, and alerts."""

from __future__ import annotations

import pytest
from conftest import API, bearer, register

from app.modules.fraud.models import (
    AlertSeverity,
    AlertType,
    FraudAlert,
    RiskLabel,
)
from app.modules.fraud.service import FraudService

VULNERABLE_CONTRACT = """
// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract VulnerableBank {
    mapping(address => uint256) public balances;
    address public owner;

    constructor() {
        owner = msg.sender;
    }

    function deposit() public payable {
        balances[msg.sender] += msg.value;
    }

    // SWC-107: Reentrancy vulnerability
    function withdraw(uint256 amount) public {
        require(balances[msg.sender] >= amount);
        (bool success, ) = msg.sender.call{value: amount}("");
        require(success);
        balances[msg.sender] -= amount;
    }

    // SWC-115: tx.origin authorization
    function transferOwnership(address newOwner) public {
        require(tx.origin == owner);
        owner = newOwner;
    }

    // SWC-106: Unprotected selfdestruct
    function destroy() public {
        selfdestruct(payable(owner));
    }
}
"""

SAFE_CONTRACT = """
// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract SafeVault {
    mapping(address => uint256) private _balances;

    event Deposited(address indexed account, uint256 amount);
    event Withdrawn(address indexed account, uint256 amount);

    function deposit() external payable {
        require(msg.value > 0, "Zero deposit");
        _balances[msg.sender] += msg.value;
        emit Deposited(msg.sender, msg.value);
    }

    function withdraw(uint256 amount) external {
        require(_balances[msg.sender] >= amount, "Insufficient");
        _balances[msg.sender] -= amount;
        (bool sent, ) = msg.sender.call{value: amount}("");
        require(sent, "Failed");
        emit Withdrawn(msg.sender, amount);
    }
}
"""


@pytest.fixture
async def user_client(client):  # type: ignore[no-untyped-def]
    data = await register(client)
    return {"headers": bearer(data["tokens"]), "user": data["user"]}


async def test_solidity_scanner_detects_vulnerabilities(client, user_client) -> None:
    resp = await client.post(
        f"{API}/fraud/scan",
        json={"source_code": VULNERABLE_CONTRACT, "contract_name": "VulnerableBank"},
        headers=user_client["headers"],
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["risk_score"] > 25
    assert data["risk_label"] in (RiskLabel.MEDIUM, RiskLabel.HIGH, RiskLabel.CRITICAL)
    findings = [f["id"] for f in data["findings"]]
    # Reentrancy or tx.origin or selfdestruct should be flagged
    assert any("reentrancy" in fid or "tx-origin" in fid or "selfdestruct" in fid for fid in findings)


async def test_solidity_scanner_safe_contract(client, user_client) -> None:
    resp = await client.post(
        f"{API}/fraud/scan",
        json={"source_code": SAFE_CONTRACT, "contract_name": "SafeVault"},
        headers=user_client["headers"],
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["risk_score"] < 50


async def test_fraud_alert_lifecycle(client, db, user_client) -> None:
    service = FraudService(db)
    alert = FraudAlert(
        type=AlertType.RUG_PULL,
        severity=AlertSeverity.CRITICAL,
        pair_address="0x1234567890123456789012345678901234567890",
        chain="ethereum",
        symbol="SCAM",
        title="Test Rug Pull Alert",
        body="90% liquidity removed by deployer",
        fingerprint="test_rug:1",
        risk_score=95,
    )
    saved = await service.create_alert(alert)
    assert saved is not None

    # List alerts
    resp = await client.get(f"{API}/fraud/alerts?severity=critical", headers=user_client["headers"])
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["total"] >= 1

    # Acknowledge alert
    ack_resp = await client.post(
        f"{API}/fraud/alerts/{saved.id}/acknowledge",
        json={"note": "Investigated and flagged"},
        headers=user_client["headers"],
    )
    assert ack_resp.status_code == 200, ack_resp.text
    assert ack_resp.json()["acknowledged_at"] is not None


async def test_aml_blacklist_management(client, db, admin_account) -> None:
    test_addr = "0x8888888888888888888888888888888888888888"
    admin_headers = bearer(admin_account["tokens"])

    # Add to blacklist
    add_resp = await client.post(
        f"{API}/fraud/blacklist",
        json={
            "address": test_addr,
            "chain": "eth",
            "reason": "Suspected Lazarus Group wallet",
            "risk_score": 95,
            "status": "blocked",
        },
        headers=admin_headers,
    )
    assert add_resp.status_code == 201, add_resp.text

    # Check blacklist
    chk_resp = await client.get(f"{API}/fraud/blacklist/check/{test_addr}", headers=admin_headers)
    assert chk_resp.status_code == 200, chk_resp.text
    assert chk_resp.json()["status"] == "blocked"


async def test_watched_pairs_management(client, user_client) -> None:
    pair_addr = "0x9999999999999999999999999999999999999999"
    resp = await client.post(
        f"{API}/fraud/watched-pairs",
        json={"chain": "ethereum", "pair_address": pair_addr, "base_symbol": "TOKEN", "quote_symbol": "WETH"},
        headers=user_client["headers"],
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["pair_address"] == pair_addr.lower()

    # List watched pairs
    list_resp = await client.get(f"{API}/fraud/watched-pairs", headers=user_client["headers"])
    assert list_resp.status_code == 200, list_resp.text
    assert any(p["pair_address"] == pair_addr.lower() for p in list_resp.json())


async def test_project_scores_and_stats(client, user_client) -> None:
    resp = await client.get(f"{API}/fraud/stats", headers=user_client["headers"])
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "total_scans" in data
    assert "monitored_pairs" in data


async def test_invalid_fraud_inputs(client, user_client, admin_account) -> None:
    admin_headers = bearer(admin_account["tokens"])

    # No source and no address to scan
    resp = await client.post(f"{API}/fraud/scan", json={}, headers=user_client["headers"])
    assert resp.status_code == 422

    # Malformed contract address
    resp_bad = await client.post(f"{API}/fraud/scan", json={"address": "0xbad"}, headers=user_client["headers"])
    assert resp_bad.status_code == 422

    # Malformed blacklist address
    resp_bl = await client.post(
        f"{API}/fraud/blacklist",
        json={"address": "not-an-address", "reason": "test"},
        headers=admin_headers,
    )
    assert resp_bl.status_code == 422

    # Malformed watched pair address
    resp_pair = await client.post(
        f"{API}/fraud/watched-pairs",
        json={"chain": "ethereum", "pair_address": "bad-pair"},
        headers=user_client["headers"],
    )
    assert resp_pair.status_code == 422


async def test_blacklist_updates_existing_entry(client, admin_account) -> None:
    admin_headers = bearer(admin_account["tokens"])
    target = "0x7777777777777777777777777777777777777777"

    # Add entry
    await client.post(
        f"{API}/fraud/blacklist",
        json={"address": target, "reason": "Initial reason", "risk_score": 70},
        headers=admin_headers,
    )

    # Update entry with higher risk score
    resp = await client.post(
        f"{API}/fraud/blacklist",
        json={"address": target, "reason": "Updated severity", "risk_score": 98},
        headers=admin_headers,
    )
    assert resp.status_code == 201
    assert resp.json()["risk_score"] == 98
    assert resp.json()["reason"] == "Updated severity"
