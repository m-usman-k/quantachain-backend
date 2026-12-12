"""Module 9 background work: order matching (paper + wallet) and portfolio snapshots."""

from __future__ import annotations

from app.modules.trading.paper import SOURCE_NAME, PaperMatcher
from app.modules.trading.portfolio import PortfolioService
from app.modules.wallets.service import WalletService
from app.workers.runtime import WorkerRuntime
from app.workers.scheduler import JobSpec


def register(runtime: WorkerRuntime) -> None:
    settings = runtime.settings
    runtime.tracker.register(
        SOURCE_NAME,
        label="Trading Engine",
        kind="engine",
        engine="Trade Execution",
        description="Matches paper and wallet-funded orders against live prices",
    )
    wallet = WalletService(runtime.db, settings)
    matcher = PaperMatcher(runtime.db, settings, tracker=runtime.tracker, bus=runtime.bus, wallet=wallet)
    portfolio = PortfolioService(runtime.db, settings, runtime.bus)

    runtime.add_stream("paper_matcher", matcher.run, module="trading")
    runtime.add_job(
        JobSpec(
            "paper_order_sweep",
            interval_seconds=15,
            func=matcher.sweep,
            module="trading",
            description="Safety sweep of working orders against the latest prices",
            run_on_start=False,
            timeout_seconds=60,
        )
    )
    runtime.add_job(
        JobSpec(
            "portfolio_snapshot",
            interval_seconds=60,
            func=portfolio.snapshot_all,
            module="trading",
            description="Record equity curve points for active paper accounts",
            run_on_start=False,
            timeout_seconds=120,
        )
    )
