"""Admin-controlled automated test runner (Task 3).

Runs pytest against an isolated ephemeral MongoDB database (``MONGODB_TEST_URI``)
so production data is never touched. Enforces a single concurrent run via an
in-process lock + active-run check in MongoDB.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any

import structlog
from pymongo import DESCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings, get_settings
from app.core.exceptions import ConflictError, NotFoundError, ValidationFailedError
from app.core.timeutils import utcnow
from app.db.collections import Collections
from app.db.models import Document
from app.db.repository import Repository

logger = structlog.get_logger(__name__)

# Every implemented feature mapped to its automated test module(s).
FEATURE_TEST_MAP: list[dict[str, Any]] = [
    {"feature": "Core Security & Utilities", "modules": [".tests/test_core.py", ".tests/test_security_and_core_matrix.py", ".tests/test_email_templates.py", ".tests/test_api_contracts_and_invariants.py"]},
    {"feature": "Health & Readiness Probes", "modules": [".tests/test_health_probes.py"]},
    {"feature": "Authentication, RBAC, OAuth, MFA & Audit", "modules": [".tests/test_auth.py"]},
    {"feature": "KYC Verification & Admin Review", "modules": [".tests/test_admin_features.py", ".tests/test_coin_system_audit.py"]},
    {"feature": "Custodial Wallets, Deposits & Withdrawals", "modules": [".tests/test_wallets.py", ".tests/test_coin_system_audit.py", ".tests/test_wallets_and_crypto_vectors.py"]},
    {"feature": "Trading, Paper/Wallet Ledger & Order Execution", "modules": [".tests/test_trading.py", ".tests/test_coin_system_audit.py", ".tests/test_trading_and_domain_helpers.py"]},
    {"feature": "Multi-Source Market & News/Social Aggregation", "modules": [".tests/test_market.py", ".tests/test_trading_and_domain_helpers.py"]},
    {"feature": "Technical Indicators", "modules": [".tests/test_indicators.py", ".tests/test_forecasting_and_indicators_math.py"]},
    {"feature": "On-Chain & Whale Analytics", "modules": [".tests/test_onchain.py", ".tests/test_trading_and_domain_helpers.py"]},
    {"feature": "Sentiment Analysis", "modules": [".tests/test_sentiment.py", ".tests/test_trading_and_domain_helpers.py"]},
    {"feature": "Price Prediction & Signals", "modules": [".tests/test_prediction.py", ".tests/test_forecasting_and_indicators_math.py"]},
    {"feature": "Fraud Detection & Contract Scanning", "modules": [".tests/test_fraud.py", ".tests/test_scanner_and_fraud_rules.py"]},
    {"feature": "Research Assistant & Reports", "modules": [".tests/test_research.py", ".tests/test_trading_and_domain_helpers.py"]},
    {"feature": "Admin Monitoring, Jobs, Models & Users", "modules": [".tests/test_admin.py"]},
    {"feature": "Admin Dataset Explorer & Live Feeds", "modules": [".tests/test_admin_features.py"]},
    {"feature": "Admin Automated Test Runner", "modules": [".tests/test_admin_features.py"]},
    {"feature": "WebSocket Streams", "modules": [".tests/test_ws.py"]},
    {"feature": "CLI & Seed Scripts", "modules": [".tests/test_cli_tools.py"]},
]


class TestCaseResult(dict[str, Any]):
    pass


class TestRun(Document):
    scope: str  # full | module | test
    target: str | None = None
    status: str = "queued"  # queued | running | passed | failed | error
    triggered_by: str
    triggered_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_ms: float | None = None
    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    errors: int = 0
    cases: list[dict[str, Any]] = []
    raw_output: str = ""
    error_message: str | None = None


class TestRunRepository(Repository[TestRun]):
    collection_name = Collections.TEST_RUNS
    model = TestRun
    not_found_message = "Test run not found"


_run_lock = asyncio.Lock()
_catalog_cache: dict[str, Any] | None = None


def _parse_junit(xml_path: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cases: list[dict[str, Any]] = []
    counts = {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    if not os.path.exists(xml_path):
        return cases, counts
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for tc in root.findall(".//testcase"):
        classname = tc.attrib.get("classname", "")
        name = tc.attrib.get("name", "")
        duration_ms = round(float(tc.attrib.get("time", 0) or 0) * 1000, 2)
        failure = tc.find("failure")
        error = tc.find("error")
        skipped = tc.find("skipped")
        err_text: str | None = None
        if failure is not None:
            status = "failed"
            err_text = (failure.attrib.get("message", "") + "\n" + (failure.text or "")).strip()
            counts["failed"] += 1
        elif error is not None:
            status = "error"
            err_text = (error.attrib.get("message", "") + "\n" + (error.text or "")).strip()
            counts["errors"] += 1
        elif skipped is not None:
            status = "skipped"
            err_text = skipped.attrib.get("message") or skipped.text
            counts["skipped"] += 1
        else:
            status = "passed"
            counts["passed"] += 1
        counts["total"] += 1
        cases.append(
            {
                "nodeid": f"{classname}::{name}" if classname else name,
                "module": classname,
                "name": name,
                "status": status,
                "duration_ms": duration_ms,
                "error": err_text[:4000] if err_text else None,
            }
        )
    return cases, counts


class TestRunnerService:
    def __init__(self, db: AsyncDatabase[dict[str, Any]], settings: Settings | None = None) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.runs = TestRunRepository(db)

    async def catalog(self, *, refresh: bool = False) -> dict[str, Any]:
        global _catalog_cache
        if _catalog_cache is not None and not refresh:
            return _catalog_cache
        env = os.environ.copy()
        env.setdefault("PYTHONPATH", os.getcwd())
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        stdout, _ = await proc.communicate()
        lines = [line.strip() for line in stdout.decode("utf-8", "ignore").splitlines() if "::" in line]
        modules_map: dict[str, list[str]] = {}
        for nodeid in lines:
            mod = nodeid.split("::", 1)[0]
            modules_map.setdefault(mod, []).append(nodeid)

        available_mods = set(modules_map.keys())
        feature_mapping = []
        for entry in FEATURE_TEST_MAP:
            mods = entry["modules"]
            covered = any(m in available_mods for m in mods)
            test_count = sum(len(modules_map.get(m, [])) for m in mods)
            feature_mapping.append(
                {
                    "feature": entry["feature"],
                    "modules": mods,
                    "covered": covered,
                    "test_count": test_count,
                }
            )
        _catalog_cache = {
            "total_tests": len(lines),
            "modules": [{"module": m, "count": len(t), "tests": t} for m, t in sorted(modules_map.items())],
            "feature_mapping": feature_mapping,
        }
        return _catalog_cache

    async def list_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        docs = await self.runs.find({}, sort=[("triggered_at", DESCENDING)], limit=limit)
        return [
            {
                "id": d.id or "",
                "scope": d.scope,
                "target": d.target,
                "status": d.status,
                "triggered_by": d.triggered_by,
                "triggered_at": d.triggered_at,
                "started_at": d.started_at,
                "finished_at": d.finished_at,
                "duration_ms": d.duration_ms,
                "total": d.total,
                "passed": d.passed,
                "failed": d.failed,
                "skipped": d.skipped,
                "errors": d.errors,
            }
            for d in docs
        ]

    async def get_run(self, run_id: str) -> dict[str, Any]:
        d = await self.runs.get(run_id)
        if d is None:
            raise NotFoundError("Test run not found")
        return {
            "id": d.id or "",
            "scope": d.scope,
            "target": d.target,
            "status": d.status,
            "triggered_by": d.triggered_by,
            "triggered_at": d.triggered_at,
            "started_at": d.started_at,
            "finished_at": d.finished_at,
            "duration_ms": d.duration_ms,
            "total": d.total,
            "passed": d.passed,
            "failed": d.failed,
            "skipped": d.skipped,
            "errors": d.errors,
            "cases": d.cases,
            "raw_output": d.raw_output,
            "error_message": d.error_message,
        }

    async def start_run(self, *, scope: str, target: str | None, triggered_by: str) -> dict[str, Any]:
        if scope not in ("full", "module", "test"):
            raise ValidationFailedError("scope must be 'full', 'module', or 'test'")
        if scope in ("module", "test") and not (target and target.strip()):
            raise ValidationFailedError(f"target is required when scope='{scope}'")
        if target and (target.startswith("-") or ".." in target):
            raise ValidationFailedError("Invalid test target")

        if _run_lock.locked() or await self.runs.exists({"status": {"$in": ["queued", "running"]}}):
            raise ConflictError("A test run is already in progress. Wait for it to finish before starting another.")

        clean_target = target.strip() if target else None
        run = await self.runs.insert(
            TestRun(
                scope=scope,
                target=clean_target,
                status="queued",
                triggered_by=triggered_by,
                triggered_at=utcnow(),
            )
        )
        run_id = run.id or ""
        asyncio.create_task(self._execute(run_id, scope, clean_target), name=f"test-run-{run_id}")
        return await self.get_run(run_id)

    async def _execute(self, run_id: str, scope: str, target: str | None) -> None:
        async with _run_lock:
            started = utcnow()
            await self.runs.update(run_id, {"status": "running", "started_at": started})
            xml_path = os.path.join(tempfile.gettempdir(), f"qc_junit_{uuid.uuid4().hex}.xml")
            cmd = [sys.executable, "-m", "pytest", "-v", "--tb=short", f"--junitxml={xml_path}"]
            if scope in ("module", "test") and target:
                cmd.append(target)

            env = os.environ.copy()
            env.setdefault("PYTHONPATH", os.getcwd())
            env.setdefault("MONGODB_TEST_URI", self.settings.mongodb_uri)
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                )
                stdout_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=600)
                raw = stdout_bytes.decode("utf-8", "ignore")
                cases, counts = _parse_junit(xml_path)
                finished = utcnow()
                duration_ms = round((finished - started).total_seconds() * 1000, 2)
                ok = proc.returncode == 0
                await self.runs.update(
                    run_id,
                    {
                        "status": "passed" if ok else "failed",
                        "finished_at": finished,
                        "duration_ms": duration_ms,
                        "total": counts["total"],
                        "passed": counts["passed"],
                        "failed": counts["failed"],
                        "skipped": counts["skipped"],
                        "errors": counts["errors"],
                        "cases": cases,
                        "raw_output": raw[-30000:],
                        "error_message": None if ok else f"pytest exited with code {proc.returncode}",
                    },
                )
            except Exception as exc:
                finished = utcnow()
                await self.runs.update(
                    run_id,
                    {
                        "status": "error",
                        "finished_at": finished,
                        "duration_ms": round((finished - started).total_seconds() * 1000, 2),
                        "error_message": f"{type(exc).__name__}: {exc}",
                    },
                )
            finally:
                if os.path.exists(xml_path):
                    os.remove(xml_path)
