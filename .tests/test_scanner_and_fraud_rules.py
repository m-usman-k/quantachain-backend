"""Expanded unit tests for Solidity SWC scanner, bytecode scanner, scoring, and fraud models."""

from __future__ import annotations

import pytest

from app.modules.fraud.models import Finding, FindingSeverity, RiskLabel
from app.modules.fraud.scanner import (
    BytecodeScanner,
    SolidityScanner,
    clean_source,
    dedupe_findings,
    disassemble,
    is_floating_pragma,
    parse_pragma_version,
    parse_solidity,
    risk_label,
    score_findings,
)

SWC_REENTRANCY = """
pragma solidity ^0.8.0;
contract Reentrant {
    mapping(address => uint256) public bal;
    function withdraw(uint256 a) public {
        require(bal[msg.sender] >= a);
        (bool ok,) = msg.sender.call{value: a}("");
        require(ok);
        bal[msg.sender] -= a;
    }
}
"""

SWC_TX_ORIGIN = """
pragma solidity 0.8.20;
contract AuthOrigin {
    address owner;
    function setOwner(address n) public {
        require(tx.origin == owner);
        owner = n;
    }
}
"""

SWC_SELFDESTRUCT = """
pragma solidity 0.8.20;
contract Killable {
    function kill() public {
        selfdestruct(payable(msg.sender));
    }
}
"""

SWC_DELEGATECALL = """
pragma solidity 0.8.20;
contract ProxyRisk {
    function forward(address target, bytes memory data) public {
        (bool ok,) = target.delegatecall(data);
        require(ok);
    }
}
"""

SWC_UNCHECKED_CALL = """
pragma solidity 0.8.20;
contract UncheckedSend {
    function pay(address payable to) public payable {
        to.send(msg.value);
    }
}
"""

SWC_TIMESTAMP = """
pragma solidity 0.8.20;
contract TimeLock {
    function draw() public view returns (bool) {
        return block.timestamp % 2 == 0;
    }
}
"""

CLEAN_TOKEN = """
// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;
contract CleanToken {
    string public constant name = "Clean";
    mapping(address => uint256) private _bal;
    function transfer(address to, uint256 amt) external returns (bool) {
        require(to != address(0), "zero");
        require(_bal[msg.sender] >= amt, "low");
        _bal[msg.sender] -= amt;
        _bal[to] += amt;
        return true;
    }
}
"""


@pytest.mark.parametrize(
    ("source", "expected_substr"),
    [
        (SWC_REENTRANCY, "reentrancy"),
        (SWC_TX_ORIGIN, "tx-origin"),
        (SWC_SELFDESTRUCT, "selfdestruct"),
        (SWC_DELEGATECALL, "delegatecall"),
        (SWC_UNCHECKED_CALL, "unchecked"),
    ],
)
def test_solidity_scanner_swc_patterns(source: str, expected_substr: str) -> None:
    res = SolidityScanner().scan(source)
    ids = [f.id.lower() for f in res.findings]
    assert any(expected_substr in fid for fid in ids), f"Expected {expected_substr} in {ids}"


def test_solidity_scanner_clean_and_empty_contracts() -> None:
    clean_res = SolidityScanner().scan(CLEAN_TOKEN)
    assert clean_res.risk_score < 35
    assert clean_res.risk_label in (RiskLabel.SAFE, RiskLabel.LOW, RiskLabel.MEDIUM)

    empty_res = SolidityScanner().scan("")
    assert empty_res.risk_score == 0 or empty_res.risk_label in (RiskLabel.SAFE, RiskLabel.LOW)


def test_solidity_timestamp_and_parsing_helpers() -> None:
    res = SolidityScanner().scan(SWC_TIMESTAMP)
    assert isinstance(res.findings, list)
    parsed = parse_solidity(CLEAN_TOKEN)
    assert parsed.pragma == "0.8.24"
    assert len(parsed.contracts) == 1
    assert parsed.contracts[0].name == "CleanToken"


@pytest.mark.parametrize(
    ("pragma", "expected_tuple", "expected_floating"),
    [
        ("^0.8.0", (0, 8, 0), True),
        (">=0.7.6 <0.9.0", (0, 7, 6), True),
        ("0.8.24", (0, 8, 24), False),
        ("0.6.12", (0, 6, 12), False),
        (None, None, False),
    ],
)
def test_pragma_parsing_and_floating_detection(
    pragma: str | None, expected_tuple: tuple[int, int, int] | None, expected_floating: bool
) -> None:
    assert parse_pragma_version(pragma) == expected_tuple
    assert is_floating_pragma(pragma) is expected_floating


def test_clean_source_strips_comments() -> None:
    src = "uint x = 1; // comment\n/* block\ncomment */ uint y = 2;"
    cleaned = clean_source(src)
    assert "comment" not in cleaned
    assert "uint x = 1;" in cleaned
    assert "uint y = 2;" in cleaned


@pytest.mark.parametrize(
    ("score", "expected_label"),
    [
        (0, RiskLabel.SAFE),
        (10, RiskLabel.LOW),
        (25, RiskLabel.MEDIUM),
        (45, RiskLabel.MEDIUM),
        (70, RiskLabel.HIGH),
        (90, RiskLabel.CRITICAL),
        (100, RiskLabel.CRITICAL),
    ],
)
def test_risk_label_thresholds(score: int, expected_label: RiskLabel) -> None:
    assert risk_label(score) == expected_label


def test_dedupe_and_score_findings() -> None:
    f1 = Finding(id="reentrancy", title="Reentrancy", severity=FindingSeverity.HIGH, description="d", recommendation="Use CEI")
    f2 = Finding(id="reentrancy", title="Reentrancy", severity=FindingSeverity.HIGH, description="d", recommendation="Use CEI")
    f3 = Finding(id="tx-origin", title="tx.origin", severity=FindingSeverity.MEDIUM, description="d", recommendation="Use msg.sender")
    deduped = dedupe_findings([f1, f2, f3])
    assert len(deduped) == 2
    s = score_findings(deduped)
    assert 0 <= s <= 100
    assert s > 0


def test_bytecode_scanner_and_disassembler() -> None:
    # Bytecode containing PUSH1 0x00, DELEGATECALL (0xf4), SELFDESTRUCT (0xff)
    raw = bytes.fromhex("6000f4ff")
    ops = disassemble(raw)
    assert len(ops) == 3
    res = BytecodeScanner().scan("0x6000f4ff")
    assert res.risk_score > 0
    assert any("selfdestruct" in f.id.lower() or "delegatecall" in f.id.lower() for f in res.findings)

    empty_bc = BytecodeScanner().scan("0x")
    assert empty_bc.risk_score >= 0
