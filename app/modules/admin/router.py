"""Module 7 - Admin Dashboard & System Monitoring endpoints (admin role required)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import Response, StreamingResponse

from app.api.deps import DB, AdminUser, SettingsDep
from app.core.pagination import Page, Pagination
from app.integrations.fcm import FCMClient
from app.modules.admin.monitoring import SystemMonitor
from app.modules.admin.schemas import (
    AdminEnvOut,
    AdminGlobalSearchOut,
    AdminOverview,
    AlertConfigOut,
    AlertTestOut,
    AuditLogAdminOut,
    DatasetCollectionInfo,
    DatasetPageOut,
    HealthDashboard,
    JobOut,
    KycReviewRequest,
    KycSubmissionAdminOut,
    LiveFeedResponse,
    LogRecordOut,
    MetricPoint,
    ModelControlOut,
    OverrideRequest,
    PauseRequest,
    ProviderOut,
    SystemMetricsOut,
    TestRunRequest,
    UserAdminOut,
    UserAdminUpdate,
)
from app.modules.admin.service import AdminService
from app.modules.auth.models import KycStatus, Role
from app.modules.auth.schemas import AuditChainVerification

router = APIRouter(prefix="/admin", tags=["admin"])


def get_admin_service(db: DB, settings: SettingsDep, admin: AdminUser) -> AdminService:
    return AdminService(db, settings, actor=admin)


Service = Annotated[AdminService, Depends(get_admin_service)]


def _monitor(request: Request) -> SystemMonitor | None:
    return getattr(request.app.state, "system_monitor", None)


# -------------------------------------------------------------- dashboards
@router.get("/overview", response_model=AdminOverview, summary="Admin landing cards (nodes, throughput, uptime, users)")
async def overview(service: Service) -> AdminOverview:
    return await service.overview()


@router.get("/health", response_model=HealthDashboard, summary="Centralised health dashboard")
async def health(service: Service) -> HealthDashboard:
    return await service.health_dashboard()


@router.get("/system/metrics", response_model=SystemMetricsOut, summary="Live CPU / RAM / process metrics")
async def system_metrics(request: Request, service: Service) -> SystemMetricsOut:
    return SystemMetricsOut(**await service.system_metrics(_monitor(request)))


@router.get("/system/metrics/history", response_model=list[MetricPoint], summary="Sampled system metrics series")
async def metrics_history(
    service: Service,
    range: Annotated[str, Query(pattern=r"^\d+[mhdw]$")] = "24h",
    interval: Annotated[str, Query(pattern=r"^\d+[mhd]$")] = "5m",
    role: Annotated[str, Query(pattern="^(api|worker)$")] = "api",
) -> list[MetricPoint]:
    return await service.metrics_history(range_=range, interval=interval, role=role)


@router.get("/providers", response_model=list[ProviderOut], summary="Third-party API usage and rate limits")
async def providers(_: Service) -> list[ProviderOut]:
    from app.core.metrics import metrics

    return [ProviderOut(**p) for p in metrics.snapshot()["providers"]]


# -------------------------------------------------------------------- jobs
@router.get("/jobs", response_model=list[JobOut], summary="Scheduler jobs and their state")
async def jobs(service: Service) -> list[JobOut]:
    return await service.list_jobs()


@router.post("/jobs/{name}/pause", response_model=JobOut)
async def pause_job(name: str, service: Service) -> JobOut:
    return await service.set_job_paused(name, True)


@router.post("/jobs/{name}/resume", response_model=JobOut)
async def resume_job(name: str, service: Service) -> JobOut:
    return await service.set_job_paused(name, False)


@router.post("/jobs/{name}/run", response_model=JobOut, summary="Ask the worker to run a job immediately")
async def run_job(name: str, service: Service) -> JobOut:
    return await service.request_job_run(name)


# ------------------------------------------------------------------ models
@router.get("/models", response_model=list[ModelControlOut], summary="AI model controls (pause / override)")
async def models(service: Service) -> list[ModelControlOut]:
    return await service.list_models()


@router.post("/models/{name}/pause", response_model=ModelControlOut)
async def pause_model(name: str, payload: PauseRequest, service: Service) -> ModelControlOut:
    return await service.pause_model(name, paused=True, reason=payload.reason)


@router.post("/models/{name}/resume", response_model=ModelControlOut)
async def resume_model(name: str, service: Service) -> ModelControlOut:
    return await service.pause_model(name, paused=False, reason=None)


@router.put(
    "/models/{name}/override", response_model=ModelControlOut, summary="Pin a manual value instead of model output"
)
async def override_model(name: str, payload: OverrideRequest, service: Service) -> ModelControlOut:
    return await service.override_model(name, payload.override, expires_in_minutes=payload.expires_in_minutes)


@router.delete("/models/{name}/override", response_model=ModelControlOut)
async def clear_override(name: str, service: Service) -> ModelControlOut:
    return await service.override_model(name, None, expires_in_minutes=None)


# ------------------------------------------------------------------- users
@router.get("/users", response_model=Page[UserAdminOut], summary="User & access management")
async def users(
    service: Service,
    page: Pagination,
    q: Annotated[str | None, Query()] = None,
    role: Annotated[Role | None, Query()] = None,
    active: Annotated[bool | None, Query()] = None,
) -> Page[UserAdminOut]:
    items, total = await service.list_users(page, query=q, role=role, active=active)
    return Page.build(items, total, page)


@router.get("/users/{user_id}", response_model=UserAdminOut)
async def user(user_id: str, service: Service) -> UserAdminOut:
    return await service.get_user(user_id)


@router.patch("/users/{user_id}", response_model=UserAdminOut, summary="Change role, activation or name")
async def update_user(user_id: str, payload: UserAdminUpdate, service: Service) -> UserAdminOut:
    return await service.update_user(
        user_id, role=payload.role, is_active=payload.is_active, full_name=payload.full_name
    )


@router.post("/users/{user_id}/reset-mfa", response_model=UserAdminOut)
async def reset_mfa(user_id: str, service: Service) -> UserAdminOut:
    return await service.reset_user_mfa(user_id)


@router.post("/users/{user_id}/revoke-sessions", response_model=dict[str, int])
async def revoke_sessions(user_id: str, service: Service) -> dict[str, int]:
    return {"revoked": await service.revoke_user_sessions(user_id)}


@router.delete(
    "/users/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Permanently delete a user account",
)
async def delete_user(user_id: str, service: Service) -> None:
    await service.delete_user(user_id)


# ------------------------------------------------------------------- audit
@router.get("/audit-logs", response_model=Page[AuditLogAdminOut], summary="Immutable audit trail")
async def audit_logs(
    service: Service,
    page: Pagination,
    actor_id: Annotated[str | None, Query()] = None,
    action: Annotated[str | None, Query(description="Prefix match, e.g. 'user.' or 'mfa.'")] = None,
    resource: Annotated[str | None, Query()] = None,
    outcome: Annotated[str | None, Query(pattern="^(success|failure)$")] = None,
    since: Annotated[datetime | None, Query()] = None,
    until: Annotated[datetime | None, Query()] = None,
) -> Page[AuditLogAdminOut]:
    filters = AdminService.audit_filters(
        actor_id=actor_id, action=action, resource=resource, since=since, until=until, outcome=outcome
    )
    items, total = await service.list_audit(page, filters)
    return Page.build([AuditLogAdminOut(**i.model_dump()) for i in items], total, page)


@router.get("/audit-logs/verify", response_model=AuditChainVerification, summary="Verify the audit hash chain")
async def verify_audit(service: Service) -> AuditChainVerification:
    return AuditChainVerification(**await service.verify_audit())


@router.get("/audit-logs/export", summary="Export audit logs as CSV or JSON")
async def export_audit(
    service: Service,
    format: Annotated[str, Query(pattern="^(csv|json)$")] = "csv",
    since: Annotated[datetime | None, Query()] = None,
    until: Annotated[datetime | None, Query()] = None,
    action: Annotated[str | None, Query()] = None,
) -> StreamingResponse:
    filters = AdminService.audit_filters(
        actor_id=None, action=action, resource=None, since=since, until=until, outcome=None
    )
    media = "text/csv" if format == "csv" else "application/json"
    filename = f"audit-logs-{datetime.now().strftime('%Y%m%d-%H%M%S')}.{format}"
    return StreamingResponse(
        service.export_audit(filters, format),
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# -------------------------------------------------------------------- logs
@router.get("/logs/recent", response_model=list[LogRecordOut], summary="Recent application log records")
async def recent_logs(
    service: Service,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    level: Annotated[str | None, Query(pattern="^(debug|info|warning|error|critical)$")] = None,
) -> list[LogRecordOut]:
    return [
        LogRecordOut(**{k: v for k, v in r.items() if k in LogRecordOut.model_fields})
        for r in service.recent_logs(limit, level)
    ]


@router.get("/logs/export", summary="Export recent application + ingestion logs")
async def export_logs(
    service: Service,
    format: Annotated[str, Query(pattern="^(csv|json)$")] = "csv",
    limit: Annotated[int, Query(ge=1, le=5000)] = 1000,
) -> Response:
    content = await service.export_logs(format, limit)
    media = "text/csv" if format == "csv" else "application/json"
    return Response(content, media_type=media, headers={"Content-Disposition": f'attachment; filename="logs.{format}"'})


# ------------------------------------------------------------------ alerts
@router.get("/alerts/config", response_model=AlertConfigOut, summary="Automated alert configuration")
async def alert_config(settings: SettingsDep, _: Service) -> AlertConfigOut:
    return AlertConfigOut(
        smtp_configured=bool(settings.smtp_host),
        recipients=[_mask_email(e) for e in settings.admin_alert_emails],
        error_alert_threshold=settings.error_alert_threshold,
        error_alert_window_seconds=settings.error_alert_window_seconds,
        error_alert_cooldown_seconds=settings.error_alert_cooldown_seconds,
        fcm_configured=FCMClient(settings).configured,
    )


@router.post(
    "/alerts/test",
    response_model=AlertTestOut,
    status_code=status.HTTP_200_OK,
    summary="Send a test alert to administrators",
)
async def test_alert(request: Request, db: DB, settings: SettingsDep, admin: AdminUser) -> AlertTestOut:
    import socket

    from app.core.metrics import metrics

    monitor = _monitor(request) or SystemMonitor(db, settings, role="api")
    result: dict[str, Any] = await monitor.notify_admins(
        "[QuantaChain] Test Alert & Telemetry Check",
        f"Test alert triggered by {admin.email}. The SMTP and in-app alerting pipeline is operational.",
        severity="info",
        metrics_details=[
            ("Triggered By", admin.email),
            ("Environment", settings.environment),
            ("Host", socket.gethostname()),
            ("P95 Latency", f"{metrics.latency_percentile(95)} ms"),
            ("Total Requests", str(metrics.requests_total)),
            ("SMTP Status", "Configured" if settings.smtp_host else "Disabled"),
        ],
    )
    return AlertTestOut(**result)


def _mask_email(email: str) -> str:
    name, _, domain = email.partition("@")
    return f"{name[:2]}***@{domain}" if domain else "***"


# --------------------------------------------------------------------- KYC
@router.get("/kyc", response_model=Page[KycSubmissionAdminOut], summary="List KYC submissions for admin review")
async def list_kyc(
    service: Service,
    page: Pagination,
    status_: Annotated[KycStatus | None, Query(alias="status")] = None,
    q: Annotated[str | None, Query()] = None,
) -> Page[KycSubmissionAdminOut]:
    items, total = await service.list_kyc(page, status_filter=status_, query=q)
    return Page.build(items, total, page)


@router.get("/kyc/{submission_id}", response_model=KycSubmissionAdminOut, summary="Full KYC submission with documents")
async def get_kyc(submission_id: str, service: Service) -> KycSubmissionAdminOut:
    return await service.get_kyc(submission_id)


@router.post(
    "/kyc/{submission_id}/review", response_model=KycSubmissionAdminOut, summary="Approve or reject KYC submission"
)
async def review_kyc(submission_id: str, payload: KycReviewRequest, service: Service) -> KycSubmissionAdminOut:
    return await service.review_kyc(
        submission_id,
        decision=payload.decision,
        review_notes=payload.review_notes,
        rejection_reason=payload.rejection_reason,
    )


# --------------------------------------------------------- Dataset Explorer
@router.get(
    "/dataset/collections",
    response_model=list[DatasetCollectionInfo],
    summary="List all MongoDB collections and counts",
)
async def dataset_collections(service: Service) -> list[DatasetCollectionInfo]:
    return await service.dataset_collections()


@router.get(
    "/dataset/{collection}",
    response_model=DatasetPageOut,
    summary="Traverse and filter any collection (secrets redacted)",
)
async def dataset_rows(
    collection: str,
    service: Service,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 25,
    q: Annotated[str | None, Query()] = None,
    sort_by: Annotated[str | None, Query()] = None,
    sort_dir: Annotated[str, Query(pattern="^(asc|desc)$")] = "desc",
    filter_field: Annotated[str | None, Query()] = None,
    filter_value: Annotated[str | None, Query()] = None,
) -> DatasetPageOut:
    return await service.dataset_query(
        collection,
        page=page,
        page_size=page_size,
        q=q,
        sort_by=sort_by,
        sort_dir=sort_dir,
        filter_field=filter_field,
        filter_value=filter_value,
    )


@router.get("/dataset/{collection}/export", summary="Export collection slice as redacted JSON or CSV")
async def dataset_export(
    collection: str,
    service: Service,
    format: Annotated[str, Query(pattern="^(json|csv)$")] = "json",
    limit: Annotated[int, Query(ge=1, le=2000)] = 1000,
) -> Response:
    content = await service.dataset_export(collection, fmt=format, limit=limit)
    media = "application/json" if format == "json" else "text/csv"
    return Response(
        content,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{collection}.{format}"'},
    )


# --------------------------------------------------------------- Live Feeds
@router.get(
    "/feeds/live", response_model=LiveFeedResponse, summary="Unified live feed from RSS, NewsAPI, Reddit, X and Bluesky"
)
async def live_feeds(
    service: Service,
    platform: Annotated[str | None, Query()] = None,
    symbol: Annotated[str | None, Query()] = None,
    q: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> LiveFeedResponse:
    return await service.live_feeds(platform=platform, symbol=symbol, q=q, limit=limit)


# -------------------------------------------------------------- Test Runner
@router.get("/tests/catalog", summary="List test modules, test cases, and feature-to-test mapping")
async def tests_catalog(db: DB, settings: SettingsDep, _: AdminUser, refresh: bool = False) -> dict[str, Any]:
    from app.modules.admin.test_runner import TestRunnerService

    return await TestRunnerService(db, settings).catalog(refresh=refresh)


@router.get("/tests/source", summary="Read source code for a test case")
async def test_source(
    nodeid: Annotated[str, Query(min_length=1)], db: DB, settings: SettingsDep, _: AdminUser
) -> dict[str, Any]:
    from app.modules.admin.test_runner import TestRunnerService

    return TestRunnerService(db, settings).get_test_source(nodeid)


@router.post("/tests/run", status_code=status.HTTP_202_ACCEPTED, summary="Trigger an isolated test suite run")
async def run_tests(payload: TestRunRequest, db: DB, settings: SettingsDep, admin: AdminUser) -> dict[str, Any]:
    from app.modules.admin.test_runner import TestRunnerService

    return await TestRunnerService(db, settings).start_run(
        scope=payload.scope, target=payload.target, triggered_by=admin.email
    )


@router.get("/tests/runs", summary="List past automated test runs")
async def list_test_runs(db: DB, settings: SettingsDep, _: AdminUser, limit: int = 25) -> list[dict[str, Any]]:
    from app.modules.admin.test_runner import TestRunnerService

    return await TestRunnerService(db, settings).list_runs(limit=min(max(limit, 1), 100))


@router.get("/tests/runs/{run_id}", summary="Inspect a single test run with case results and logs")
async def get_test_run(run_id: str, db: DB, settings: SettingsDep, _: AdminUser) -> dict[str, Any]:
    from app.modules.admin.test_runner import TestRunnerService

    return await TestRunnerService(db, settings).get_run(run_id)


# ----------------------------------------------------------- Global Search
@router.get(
    "/search",
    response_model=AdminGlobalSearchOut,
    summary="Search across every admin resource, collection, test, and log",
)
async def global_search(
    service: Service,
    q: Annotated[str, Query(min_length=1, max_length=200)],
    category: Annotated[str | None, Query()] = None,
    limit_per_group: Annotated[int, Query(ge=1, le=50)] = 10,
) -> AdminGlobalSearchOut:
    return await service.global_search(q=q, category=category, limit_per_group=limit_per_group)


# ----------------------------------------------------------- Environment
@router.get(
    "/env",
    response_model=AdminEnvOut,
    summary="Inspect active .env configuration variables (secrets masked by default)",
)
async def list_env(
    service: Service,
    reveal_secrets: bool = False,
    q: Annotated[str | None, Query()] = None,
    category: Annotated[str | None, Query()] = None,
) -> AdminEnvOut:
    return await service.list_env_vars(reveal_secrets=reveal_secrets, q=q, category=category)
