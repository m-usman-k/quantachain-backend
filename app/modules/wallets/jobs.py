"""Wallet background work: deposit scanning and withdrawal confirmation."""

from __future__ import annotations

from app.modules.wallets.service import WalletService
from app.workers.runtime import WorkerRuntime
from app.workers.scheduler import JobSpec

SOURCE_NAME = "wallet_scanner"


def register(runtime: WorkerRuntime) -> None:
    settings = runtime.settings
    runtime.tracker.register(
        SOURCE_NAME,
        label="Custodial Wallet Scanner",
        kind="engine",
        engine="Wallet",
        description="Detects on-chain deposits and settles withdrawals",
    )
    service = WalletService(runtime.db, settings)
    runtime.add_job(
        JobSpec(
            "wallet_deposit_scan",
            interval_seconds=settings.wallet_scan_interval_seconds,
            func=service.scan,
            module="wallets",
            description="Credit confirmed incoming transfers to user wallets",
            run_on_start=False,
            timeout_seconds=120,
        )
    )
    runtime.add_job(
        JobSpec(
            "wallet_withdrawal_confirm",
            interval_seconds=60,
            func=service.confirm_withdrawals,
            module="wallets",
            description="Mark broadcast withdrawals confirmed once the chain settles them",
            run_on_start=False,
            timeout_seconds=120,
        )
    )
    runtime.add_job(
        JobSpec(
            "wallet_hot_sweep",
            interval_seconds=settings.wallet_sweep_interval_seconds,
            func=service.sweep,
            module="wallets",
            description="Consolidate user deposit balances into the hot wallet",
            run_on_start=False,
            timeout_seconds=300,
        )
    )
    runtime.add_job(
        JobSpec(
            "wallet_hot_wallet_monitor",
            interval_seconds=settings.wallet_hot_wallet_monitor_interval_seconds,
            func=service.monitor_hot_wallets,
            module="wallets",
            description="Warn (log + email) when a hot wallet runs low on native gas",
            run_on_start=False,
            timeout_seconds=120,
        )
    )


__all__ = ["SOURCE_NAME", "register"]
