"""Module 7 - administration, monitoring and control plane."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
import time
from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote_plus

from pydantic import SecretStr
from pymongo import DESCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings, get_settings
from app.core.exceptions import NotFoundError, ValidationFailedError
from app.core.logging import log_buffer
from app.core.metrics import metrics
from app.core.pagination import PageParams
from app.core.timeutils import interval_seconds, parse_range, utcnow
from app.db.collections import Collections
from app.db.mongo import mongo
from app.modules.admin.controls import ModelControl, ModelControlService
from app.modules.admin.monitoring import SystemMonitor, collect_system_metrics
from app.modules.admin.schemas import (
    AdminEnvOut,
    AdminGlobalSearchOut,
    AdminOverview,
    AdminSearchGroup,
    AdminSearchHit,
    ApiHealth,
    DatabaseHealth,
    DatasetCollectionInfo,
    DatasetPageOut,
    EnvVarOut,
    HealthDashboard,
    JobOut,
    KycSubmissionAdminOut,
    LiveFeedItem,
    LiveFeedResponse,
    MetricPoint,
    ModelControlOut,
    ProviderOut,
    UserAdminOut,
)
from app.modules.auth.models import AuditLog, KycStatus, KycSubmission, Role, User
from app.modules.auth.repository import (
    ApiKeyRepository,
    AuditLogRepository,
    KycRepository,
    RefreshTokenRepository,
    UserRepository,
)

STALE_HEARTBEAT = timedelta(seconds=75)
DATA_VOLUME_COLLECTIONS = (
    Collections.USERS,
    Collections.CANDLES,
    Collections.PRICE_TICKS,
    Collections.NEWS_ARTICLES,
    Collections.SOCIAL_POSTS,
    Collections.WHALE_TRANSFERS,
    Collections.PREDICTIONS,
    Collections.FRAUD_ALERTS,
    Collections.ORDERS,
    Collections.AUDIT_LOGS,
)


class AdminService:
    def __init__(
        self, db: AsyncDatabase[dict[str, Any]], settings: Settings | None = None, *, actor: User | None = None
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.actor = actor
        self.users = UserRepository(db)
        self.audit = AuditLogRepository(db)
        self.refresh_tokens = RefreshTokenRepository(db)
        self.api_keys = ApiKeyRepository(db)
        self.kyc = KycRepository(db)
        self.controls = ModelControlService(db)

    async def _record(self, action: str, *, resource: str, resource_id: str | None = None, **metadata: Any) -> None:
        await self.audit.append(
            action=action,
            resource=resource,
            resource_id=resource_id,
            actor_id=self.actor.id if self.actor else None,
            actor_email=self.actor.email if self.actor else None,
            metadata=metadata,
        )

    # ------------------------------------------------------------- system
    async def system_metrics(self, monitor: SystemMonitor | None) -> dict[str, Any]:
        lag = await monitor.measure_loop_lag() if monitor else None
        return collect_system_metrics(loop_lag_ms=lag)

    async def metrics_history(self, *, range_: str, interval: str, role: str = "api") -> list[MetricPoint]:
        since = utcnow() - parse_range(range_)
        bucket = interval_seconds(interval)
        pipeline = [
            {"$match": {"ts": {"$gte": since}, "meta.role": role}},
            {
                "$group": {
                    "_id": {"$dateTrunc": {"date": "$ts", "unit": "second", "binSize": bucket}},
                    "cpu_percent": {"$avg": "$cpu_percent"},
                    "memory_percent": {"$avg": "$memory_percent"},
                    "process_rss_bytes": {"$avg": "$process_rss_bytes"},
                    "event_loop_lag_ms": {"$max": "$event_loop_lag_ms"},
                    "latency_p95_ms": {"$max": "$latency_p95_ms"},
                    "requests_total": {"$max": "$requests_total"},
                    "error_5xx": {"$max": "$error_5xx"},
                }
            },
            {"$sort": {"_id": 1}},
        ]
        cursor = await self.db[Collections.SYSTEM_METRICS].aggregate(pipeline)
        return [MetricPoint(ts=row["_id"], **{k: v for k, v in row.items() if k != "_id"}) async for row in cursor]

    async def uptime_pct_24h(self) -> float | None:
        """Share of expected one-minute API samples present in the last 24h."""
        since = utcnow() - timedelta(hours=24)
        samples = await self.db[Collections.SYSTEM_METRICS].count_documents(
            {"ts": {"$gte": since}, "meta.role": "api", "healthy": True}
        )
        window_minutes = min(24 * 60, max(1.0, metrics.uptime_seconds / 60))
        if samples == 0:
            return None
        return round(min(100.0, 100 * samples / window_minutes), 3)

    async def health_dashboard(self) -> HealthDashboard:
        now = utcnow()
        ping = await mongo.ping_ms() if mongo.connected else None
        stats = None
        if ping is not None:
            try:
                stats = await mongo.stats()
            except Exception:  # pragma: no cover - restricted deployments
                stats = None
        sources = (
            await self.db[Collections.INGESTION_SOURCES]
            .find({}, {"_id": 0, "name": 1, "status": 1, "heartbeat_at": 1, "events_per_minute": 1, "enabled": 1})
            .to_list(length=100)
        )
        live = [s for s in sources if s.get("heartbeat_at") and now - s["heartbeat_at"] <= STALE_HEARTBEAT]
        jobs = await self.list_jobs()
        controls = await self.controls.list()
        volume: dict[str, int] = {}
        for name in DATA_VOLUME_COLLECTIONS:
            try:
                volume[name] = await self.db[name].estimated_document_count()
            except Exception:  # pragma: no cover
                volume[name] = 0
        snapshot = metrics.snapshot()
        failing_jobs = [j.name for j in jobs if j.consecutive_errors >= 3]
        status = "ok"
        if ping is None:
            status = "critical"
        elif failing_jobs or (snapshot["error_rate"] > 0.05 and metrics.requests_total > 50):
            status = "degraded"
        return HealthDashboard(
            status=status,
            api=ApiHealth(
                uptime_seconds=snapshot["uptime_seconds"],
                uptime_pct_24h=await self.uptime_pct_24h(),
                requests_total=snapshot["requests_total"],
                error_rate=snapshot["error_rate"],
                latency_ms=snapshot["latency_ms"],
                websocket_connections=snapshot["websocket_connections"],
                responses_by_class=snapshot["responses_by_class"],
            ),
            database=DatabaseHealth(
                connected=ping is not None, ping_ms=ping, version=await mongo.server_version(), stats=stats
            ),
            worker_online=bool(live),
            ingestion={
                "sources_total": len(sources),
                "sources_live": len(live),
                "connected": sum(1 for s in live if s.get("status") in ("connected", "active")),
                "events_per_minute": round(sum(float(s.get("events_per_minute") or 0) for s in live), 1),
                "sources": sources,
            },
            jobs={
                "total": len(jobs),
                "running": sum(1 for j in jobs if j.running),
                "paused": sum(1 for j in jobs if j.paused),
                "failing": failing_jobs,
            },
            models={
                "total": len(controls),
                "paused": [c.name for c in controls if c.paused],
                "overridden": [c.name for c in controls if c.override_active],
            },
            providers=[ProviderOut(**p) for p in snapshot["providers"]],
            data_volume=volume,
            generated_at=now,
        )

    async def overview(self) -> AdminOverview:
        now = utcnow()
        sources = (
            await self.db[Collections.INGESTION_SOURCES]
            .find({}, {"status": 1, "heartbeat_at": 1, "events_per_minute": 1})
            .to_list(length=100)
        )
        live = [s for s in sources if s.get("heartbeat_at") and now - s["heartbeat_at"] <= STALE_HEARTBEAT]
        total_users = await self.users.count({})
        month_ago = now - timedelta(days=30)
        users_before = await self.users.count({"created_at": {"$lt": month_ago}})
        growth = round(100 * (total_users - users_before) / users_before, 1) if users_before else None
        active_24h = await self.users.count({"last_login_at": {"$gte": now - timedelta(hours=24)}})
        alerts_24h = await self.db[Collections.FRAUD_ALERTS].count_documents(
            {"created_at": {"$gte": now - timedelta(hours=24)}, "acknowledged_at": None}
        )
        return AdminOverview(
            sources_connected=sum(1 for s in live if s.get("status") in ("connected", "active")),
            sources_total=len(sources),
            events_per_minute=round(sum(float(s.get("events_per_minute") or 0) for s in live), 1),
            uptime_pct_24h=await self.uptime_pct_24h(),
            registered_users=total_users,
            users_growth_30d_pct=growth,
            active_users_24h=active_24h,
            open_alerts_24h=alerts_24h,
            generated_at=now,
        )

    # --------------------------------------------------------------- jobs
    async def list_jobs(self) -> list[JobOut]:
        rows = await self.db[Collections.SCHEDULER_JOBS].find({}).sort("name", 1).to_list(length=200)
        return [JobOut(**{k: v for k, v in row.items() if k in JobOut.model_fields}) for row in rows]

    async def set_job_paused(self, name: str, paused: bool) -> JobOut:
        result = await self.db[Collections.SCHEDULER_JOBS].find_one_and_update(
            {"name": name}, {"$set": {"paused": paused, "updated_at": utcnow()}}, return_document=True
        )
        if result is None:
            raise NotFoundError(f"Job '{name}' not found")
        await self._record("job.paused" if paused else "job.resumed", resource="job", resource_id=name)
        return JobOut(**{k: v for k, v in result.items() if k in JobOut.model_fields})

    async def request_job_run(self, name: str) -> JobOut:
        result = await self.db[Collections.SCHEDULER_JOBS].find_one_and_update(
            {"name": name}, {"$set": {"run_requested_at": utcnow(), "updated_at": utcnow()}}, return_document=True
        )
        if result is None:
            raise NotFoundError(f"Job '{name}' not found")
        await self._record("job.run_requested", resource="job", resource_id=name)
        return JobOut(**{k: v for k, v in result.items() if k in JobOut.model_fields})

    # ------------------------------------------------------------- models
    @staticmethod
    def _control_out(control: ModelControl) -> ModelControlOut:
        return ModelControlOut(
            name=control.name,
            module=control.module,
            description=control.description,
            paused=control.paused,
            paused_by=control.paused_by,
            paused_at=control.paused_at,
            pause_reason=control.pause_reason,
            override=control.override,
            override_active=control.override_active,
            override_by=control.override_by,
            override_expires_at=control.override_expires_at,
            last_run_at=control.last_run_at,
            last_run_status=control.last_run_status,
            runs=control.runs,
        )

    async def list_models(self) -> list[ModelControlOut]:
        return [self._control_out(c) for c in await self.controls.list()]

    async def pause_model(self, name: str, *, paused: bool, reason: str | None) -> ModelControlOut:
        control = await self.controls.set_paused(
            name, paused, actor=self.actor.email if self.actor else None, reason=reason
        )
        await self._record(
            "model.paused" if paused else "model.resumed", resource="model", resource_id=name, reason=reason
        )
        return self._control_out(control)

    async def override_model(
        self, name: str, override: dict[str, Any] | None, *, expires_in_minutes: int | None
    ) -> ModelControlOut:
        expires_at = utcnow() + timedelta(minutes=expires_in_minutes) if (override and expires_in_minutes) else None
        control = await self.controls.set_override(
            name, override, actor=self.actor.email if self.actor else None, expires_at=expires_at
        )
        await self._record(
            "model.override_set" if override else "model.override_cleared",
            resource="model",
            resource_id=name,
            override=override,
        )
        return self._control_out(control)

    # -------------------------------------------------------------- users
    async def _user_out(self, user: User) -> UserAdminOut:
        return UserAdminOut(
            id=user.id or "",
            email=user.email,
            full_name=user.full_name,
            role=user.role,
            is_active=user.is_active,
            is_verified=user.is_verified,
            kyc_status=user.kyc_status,
            kyc_verified_at=user.kyc_verified_at,
            mfa_enabled=user.mfa.enabled,
            oauth_providers=user.oauth_providers,
            api_keys=await self.api_keys.count({"user_id": user.id, "revoked_at": None}),
            login_count=user.login_count,
            last_login_at=user.last_login_at,
            created_at=user.created_at,
            locked_until=user.locked_until,
        )

    async def list_users(
        self, params: PageParams, *, query: str | None, role: Role | None, active: bool | None
    ) -> tuple[list[UserAdminOut], int]:
        filters: dict[str, Any] = {}
        if query:
            filters["$or"] = [
                {"email": {"$regex": query, "$options": "i"}},
                {"full_name": {"$regex": query, "$options": "i"}},
            ]
        if role is not None:
            filters["role"] = role
        if active is not None:
            filters["is_active"] = active
        users, total = await self.users.paginate(filters, params, sort=[("created_at", DESCENDING)])
        return [await self._user_out(u) for u in users], total

    async def get_user(self, user_id: str) -> UserAdminOut:
        return await self._user_out(await self.users.get_or_raise(user_id))

    async def update_user(
        self, user_id: str, *, role: Role | None, is_active: bool | None, full_name: str | None
    ) -> UserAdminOut:
        user = await self.users.get_or_raise(user_id)
        if self.actor and user.id == self.actor.id and (role == Role.USER or is_active is False):
            raise ValidationFailedError("You cannot demote or deactivate your own account")
        changes: dict[str, Any] = {}
        if role is not None and role != user.role:
            changes["role"] = role
        if is_active is not None and is_active != user.is_active:
            changes["is_active"] = is_active
        if full_name is not None:
            changes["full_name"] = full_name
        if not changes:
            return await self._user_out(user)
        inc = {"token_version": 1} if ("role" in changes or changes.get("is_active") is False) else None
        updated = await self.users.update(user_id, changes, inc=inc)
        if changes.get("is_active") is False:
            await self.refresh_tokens.revoke_all_for_user(user_id)
        await self._record(
            "admin.user_updated", resource="user", resource_id=user_id, changes={k: str(v) for k, v in changes.items()}
        )
        return await self._user_out(updated or user)

    async def reset_user_mfa(self, user_id: str) -> UserAdminOut:
        user = await self.users.get_or_raise(user_id)
        updated = await self.users.update(
            user_id,
            {
                "mfa.enabled": False,
                "mfa.secret_encrypted": None,
                "mfa.pending_secret_encrypted": None,
                "mfa.recovery_code_hashes": [],
                "mfa.enabled_at": None,
            },
        )
        await self._record("admin.user_mfa_reset", resource="user", resource_id=user_id)
        return await self._user_out(updated or user)

    async def revoke_user_sessions(self, user_id: str) -> int:
        await self.users.get_or_raise(user_id)
        revoked = await self.refresh_tokens.revoke_all_for_user(user_id)
        await self.users.update(user_id, inc={"token_version": 1})
        await self._record("admin.user_sessions_revoked", resource="user", resource_id=user_id, revoked=revoked)
        return revoked

    async def delete_user(self, user_id: str) -> None:
        user = await self.users.get_or_raise(user_id)
        if self.actor and user.id == self.actor.id:
            raise ValidationFailedError("You cannot delete your own account")
        await self.refresh_tokens.revoke_all_for_user(user_id)
        await self.api_keys.delete_many({"user_id": user_id})
        await self.users.delete(user_id)
        await self._record("admin.user_deleted", resource="user", resource_id=user_id, email=user.email)

    # --------------------------------------------------------------- audit
    @staticmethod
    def audit_filters(
        *,
        actor_id: str | None,
        action: str | None,
        resource: str | None,
        since: datetime | None,
        until: datetime | None,
        outcome: str | None,
    ) -> dict[str, Any]:
        filters: dict[str, Any] = {}
        if actor_id:
            filters["actor_id"] = actor_id
        if action:
            filters["action"] = {"$regex": f"^{action}", "$options": "i"}
        if resource:
            filters["resource"] = resource
        if outcome:
            filters["outcome"] = outcome
        if since or until:
            filters["created_at"] = {k: v for k, v in (("$gte", since), ("$lte", until)) if v}
        return filters

    async def list_audit(self, params: PageParams, filters: dict[str, Any]) -> tuple[list[AuditLog], int]:
        return await self.audit.paginate(filters, params, sort=[("seq", DESCENDING)])

    async def export_audit(self, filters: dict[str, Any], fmt: str) -> AsyncIterator[bytes]:
        cursor = self.audit.col.find(filters).sort("seq", 1)
        if fmt == "json":
            yield b"["
            first = True
            async for row in cursor:
                row["_id"] = str(row["_id"])
                chunk = json.dumps(row, default=str).encode()
                yield chunk if first else b"," + chunk
                first = False
            yield b"]"
            return
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "seq",
                "created_at",
                "actor_id",
                "actor_email",
                "action",
                "resource",
                "resource_id",
                "outcome",
                "ip",
                "user_agent",
                "metadata",
                "prev_hash",
                "hash",
            ]
        )
        async for row in cursor:
            writer.writerow(
                [
                    row.get("seq"),
                    row.get("created_at"),
                    row.get("actor_id"),
                    row.get("actor_email"),
                    row.get("action"),
                    row.get("resource"),
                    row.get("resource_id"),
                    row.get("outcome"),
                    row.get("ip"),
                    row.get("user_agent"),
                    json.dumps(row.get("metadata", {}), default=str),
                    row.get("prev_hash"),
                    row.get("hash"),
                ]
            )
            yield buffer.getvalue().encode()
            buffer.seek(0)
            buffer.truncate(0)
        if buffer.tell():
            yield buffer.getvalue().encode()

    async def verify_audit(self) -> dict[str, Any]:
        result = await self.audit.verify_chain()
        await self._record("audit.verified", resource="audit", valid=result["valid"], checked=result["checked"])
        return result

    # ---------------------------------------------------------------- logs
    @staticmethod
    def recent_logs(limit: int, level: str | None) -> list[dict[str, Any]]:
        return log_buffer.recent(limit, min_level=level)

    async def export_logs(self, fmt: str, limit: int) -> bytes:
        records = log_buffer.recent(limit)
        ingestion = (
            await self.db[Collections.INGESTION_LOGS].find({}).sort("_id", -1).limit(limit).to_list(length=limit)
        )
        for row in ingestion:
            records.append(
                {
                    "timestamp": row.get("ts").isoformat() if row.get("ts") else "",
                    "level": row.get("level", "info"),
                    "logger": f"ingestion.{row.get('source', '')}",
                    "event": row.get("message", ""),
                }
            )
        records.sort(key=lambda r: str(r.get("timestamp", "")))
        if fmt == "json":
            return json.dumps(records, default=str).encode()
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["timestamp", "level", "logger", "event", "request_id"])
        for r in records:
            writer.writerow([r.get("timestamp"), r.get("level"), r.get("logger"), r.get("event"), r.get("request_id")])
        return buffer.getvalue().encode()

    # ----------------------------------------------------------------- KYC
    @staticmethod
    def _kyc_out(sub: KycSubmission, *, include_docs: bool = False) -> KycSubmissionAdminOut:
        return KycSubmissionAdminOut(
            id=sub.id or "",
            user_id=sub.user_id,
            user_email=sub.user_email,
            status=sub.status,
            legal_full_name=sub.legal_full_name,
            date_of_birth=sub.date_of_birth,
            nationality=sub.nationality,
            country_of_residence=sub.country_of_residence,
            address_line=sub.address_line,
            city=sub.city,
            postal_code=sub.postal_code,
            id_type=sub.id_type,
            id_number=sub.id_number,
            id_front_data=sub.id_front_data if include_docs else None,
            id_back_data=sub.id_back_data if include_docs else None,
            selfie_data=sub.selfie_data if include_docs else None,
            source_of_funds=sub.source_of_funds,
            submitted_at=sub.submitted_at,
            reviewed_at=sub.reviewed_at,
            reviewed_by=sub.reviewed_by,
            reviewer_email=sub.reviewer_email,
            review_notes=sub.review_notes,
            rejection_reason=sub.rejection_reason,
        )

    async def list_kyc(
        self, params: PageParams, *, status_filter: KycStatus | None = None, query: str | None = None
    ) -> tuple[list[KycSubmissionAdminOut], int]:
        filters: dict[str, Any] = {}
        if status_filter is not None:
            filters["status"] = str(status_filter)
        if query:
            filters["$or"] = [
                {"user_email": {"$regex": query, "$options": "i"}},
                {"legal_full_name": {"$regex": query, "$options": "i"}},
                {"id_number": {"$regex": query, "$options": "i"}},
            ]
        items, total = await self.kyc.paginate(filters, params, sort=[("submitted_at", DESCENDING)])
        return [self._kyc_out(i, include_docs=False) for i in items], total

    async def get_kyc(self, submission_id: str) -> KycSubmissionAdminOut:
        sub = await self.kyc.get_or_raise(submission_id)
        return self._kyc_out(sub, include_docs=True)

    async def review_kyc(
        self,
        submission_id: str,
        *,
        decision: str,
        review_notes: str | None = None,
        rejection_reason: str | None = None,
    ) -> KycSubmissionAdminOut:
        sub = await self.kyc.get_or_raise(submission_id)
        if decision == "rejected" and not (rejection_reason and rejection_reason.strip()):
            raise ValidationFailedError("A rejection reason is required when rejecting a KYC submission.")
        now = utcnow()
        new_status = KycStatus.APPROVED if decision == "approved" else KycStatus.REJECTED
        sub_updates: dict[str, Any] = {
            "status": str(new_status),
            "reviewed_at": now,
            "reviewed_by": self.actor.id if self.actor else None,
            "reviewer_email": self.actor.email if self.actor else None,
            "review_notes": review_notes.strip() if review_notes else None,
            "rejection_reason": rejection_reason.strip() if (decision == "rejected" and rejection_reason) else None,
        }
        updated_sub = await self.kyc.update(submission_id, sub_updates) or sub
        user_updates: dict[str, Any] = {
            "kyc_status": str(new_status),
            "kyc_verified_at": now if new_status == KycStatus.APPROVED else None,
        }
        await self.users.update(sub.user_id, user_updates)
        await self._record(
            f"kyc.{decision}",
            resource="kyc_submission",
            resource_id=submission_id,
            user_id=sub.user_id,
            user_email=sub.user_email,
            rejection_reason=sub_updates["rejection_reason"],
        )
        try:
            from app.modules.notifications.service import NotificationService

            notif = NotificationService(self.db, self.settings)
            if new_status == KycStatus.APPROVED:
                await notif.notify_user(
                    sub.user_id,
                    title="KYC Verification Approved",
                    body="Your identity has been verified. Live trading, exchange API keys, and USDT deposits are now unlocked.",
                    category="system",
                    data={"submission_id": submission_id, "status": "approved"},
                )
            else:
                reason = sub_updates["rejection_reason"] or "Review requirements not met"
                await notif.notify_user(
                    sub.user_id,
                    title="KYC Verification Rejected",
                    body=f"Your verification could not be approved: {reason}. You may submit updated documents in Settings.",
                    category="system",
                    data={"submission_id": submission_id, "status": "rejected"},
                )
        except Exception:
            pass
        return self._kyc_out(updated_sub, include_docs=True)

    # ----------------------------------------------------- Dataset Explorer
    _REDACT_KEYS = frozenset(
        {
            "password_hash",
            "api_key_encrypted",
            "secret_encrypted",
            "passphrase_encrypted",
            "token_hash",
            "key_hash",
            "recovery_code_hashes",
            "pending_secret_encrypted",
        }
    )

    @classmethod
    def _sanitize_doc(cls, value: Any) -> Any:
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for k, v in value.items():
                if k in cls._REDACT_KEYS:
                    out[k] = "[REDACTED]"
                else:
                    out[k] = cls._sanitize_doc(v)
            return out
        if isinstance(value, list):
            return [cls._sanitize_doc(item) for item in value]
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, (bytes, bytearray)):
            return f"<{len(value)} bytes>"
        from bson import ObjectId

        if isinstance(value, ObjectId):
            return str(value)
        return value

    async def dataset_collections(self) -> list[DatasetCollectionInfo]:
        cursor = await self.db.list_collections()
        infos = await cursor.to_list(length=None)
        ts_names: set[str] = set()
        names: list[str] = []
        for info in infos:
            name = info.get("name", "")
            if not name or name.startswith("system."):
                continue
            names.append(name)
            if info.get("type") == "timeseries":
                ts_names.add(name)
        result: list[DatasetCollectionInfo] = []
        for name in sorted(names):
            col = self.db[name]
            count = await col.count_documents({})
            sample = await col.find_one({})
            sample_fields = sorted(sample.keys())[:20] if isinstance(sample, dict) else []
            result.append(
                DatasetCollectionInfo(
                    name=name,
                    count=count,
                    is_timeseries=name in ts_names,
                    sample_fields=sample_fields,
                )
            )
        return result

    async def dataset_query(
        self,
        collection: str,
        *,
        page: int = 1,
        page_size: int = 25,
        q: str | None = None,
        sort_by: str | None = None,
        sort_dir: str = "desc",
        filter_field: str | None = None,
        filter_value: str | None = None,
    ) -> DatasetPageOut:
        existing = set(await self.db.list_collection_names())
        if collection not in existing or collection.startswith("system."):
            raise NotFoundError(f"Collection '{collection}' not found")
        col = self.db[collection]
        filters: dict[str, Any] = {}
        if filter_field and filter_value is not None and filter_field not in self._REDACT_KEYS:
            filters[filter_field] = {"$regex": filter_value, "$options": "i"}
        if q:
            kv = self._parse_key_value_query(q)
            if kv is not None:
                kv_key, kv_val = kv
                if kv_key not in self._REDACT_KEYS:
                    filters.update(self._kv_mongo_filter(kv_key, kv_val))
            else:
                q_esc = re.escape(q.strip())
                q_low = q.strip().lower()
                samples = await col.find({}).limit(5).to_list(length=5)
                schema_keys: list[str] = []
                str_fields: list[str] = []
                for sdoc in samples:
                    if not isinstance(sdoc, dict):
                        continue
                    for k in self._collect_doc_keys(sdoc):
                        if k not in self._REDACT_KEYS and k not in schema_keys:
                            schema_keys.append(k)
                    for k, v in sdoc.items():
                        if isinstance(v, str) and k not in self._REDACT_KEYS and k not in str_fields:
                            str_fields.append(k)
                or_clauses: list[dict[str, Any]] = [{f: {"$regex": q_esc, "$options": "i"}} for f in str_fields[:12]]
                for sk in schema_keys:
                    if q_low in sk.lower():
                        or_clauses.append({sk: {"$exists": True}})
                if or_clauses:
                    filters["$or"] = or_clauses
        total = await col.count_documents(filters)
        order = 1 if sort_dir == "asc" else -1
        sort_field = sort_by if (sort_by and sort_by not in self._REDACT_KEYS) else "_id"
        skip = (page - 1) * page_size
        raw_docs = await col.find(filters).sort(sort_field, order).skip(skip).limit(page_size).to_list(length=page_size)
        items = [self._sanitize_doc(d) for d in raw_docs]
        fields_set: list[str] = []
        for item in items:
            if isinstance(item, dict):
                for k in item:
                    if k not in fields_set:
                        fields_set.append(k)
        pages = max(1, (total + page_size - 1) // page_size)
        return DatasetPageOut(
            collection=collection,
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            pages=pages,
            fields=fields_set,
        )

    async def dataset_export(self, collection: str, fmt: str = "json", limit: int = 2000) -> bytes:
        page_data = await self.dataset_query(collection, page=1, page_size=min(limit, 2000))
        if fmt == "json":
            return json.dumps(page_data.items, default=str, indent=2).encode()
        buffer = io.StringIO()
        fields = page_data.fields or (list(page_data.items[0].keys()) if page_data.items else [])
        writer = csv.writer(buffer)
        writer.writerow(fields)
        for item in page_data.items:
            writer.writerow(
                [
                    json.dumps(item.get(f), default=str) if isinstance(item.get(f), (dict, list)) else item.get(f, "")
                    for f in fields
                ]
            )
        return buffer.getvalue().encode()

    # ----------------------------------------------------------- Live Feeds
    async def live_feeds(
        self,
        *,
        platform: str | None = None,
        symbol: str | None = None,
        q: str | None = None,
        limit: int = 50,
    ) -> LiveFeedResponse:
        now = utcnow()
        since_24h = now - timedelta(hours=24)
        items: list[LiveFeedItem] = []

        news_filter: dict[str, Any] = {}
        social_filter: dict[str, Any] = {}
        if symbol:
            sym = symbol.upper().strip()
            news_filter["symbols"] = sym
            social_filter["symbols"] = sym
        if q:
            news_filter["$or"] = [
                {"title": {"$regex": q, "$options": "i"}},
                {"summary": {"$regex": q, "$options": "i"}},
            ]
            social_filter["$or"] = [{"title": {"$regex": q, "$options": "i"}}, {"text": {"$regex": q, "$options": "i"}}]

        want_news = platform in (None, "", "all", "rss", "newsapi")
        want_social = platform in (None, "", "all", "reddit", "x", "bluesky")
        if platform in ("rss", "newsapi"):
            news_filter["origin"] = platform
        if platform in ("reddit", "x", "bluesky"):
            social_filter["platform"] = platform

        if want_news:
            news_docs = (
                await self.db[Collections.NEWS_ARTICLES]
                .find(news_filter)
                .sort("published_at", DESCENDING)
                .limit(limit)
                .to_list(length=limit)
            )
            for doc in news_docs:
                analysis = doc.get("analysis") or {}
                items.append(
                    LiveFeedItem(
                        id=str(doc.get("_id", "")),
                        platform=str(doc.get("origin") or "rss"),
                        source_name=str(doc.get("source_name") or "News"),
                        title=str(doc.get("title") or ""),
                        summary=doc.get("summary"),
                        url=doc.get("url"),
                        author=doc.get("author"),
                        symbols=list(doc.get("symbols") or []),
                        sentiment_label=analysis.get("label"),
                        sentiment_score=analysis.get("score"),
                        published_at=doc.get("published_at") or doc.get("fetched_at") or now,
                    )
                )

        if want_social:
            social_docs = (
                await self.db[Collections.SOCIAL_POSTS]
                .find(social_filter)
                .sort("posted_at", DESCENDING)
                .limit(limit)
                .to_list(length=limit)
            )
            for doc in social_docs:
                analysis = doc.get("analysis") or {}
                items.append(
                    LiveFeedItem(
                        id=str(doc.get("_id", "")),
                        platform=str(doc.get("platform") or "social"),
                        source_name=f"{doc.get('platform', 'social')}/{doc.get('community') or doc.get('author') or 'feed'}",
                        title=str(doc.get("title") or doc.get("text") or "")[:240],
                        summary=(doc.get("text") or "")[:500] or None,
                        url=doc.get("url"),
                        author=doc.get("author"),
                        symbols=list(doc.get("symbols") or []),
                        sentiment_label=analysis.get("label"),
                        sentiment_score=analysis.get("score"),
                        published_at=doc.get("posted_at") or now,
                        community=doc.get("community"),
                        score=doc.get("score"),
                        comments=doc.get("comments"),
                    )
                )

        items.sort(key=lambda i: i.published_at, reverse=True)
        items = items[:limit]

        counts: dict[str, int] = {
            "rss": await self.db[Collections.NEWS_ARTICLES].count_documents(
                {"origin": "rss", "published_at": {"$gte": since_24h}}
            ),
            "newsapi": await self.db[Collections.NEWS_ARTICLES].count_documents(
                {"origin": "newsapi", "published_at": {"$gte": since_24h}}
            ),
            "reddit": await self.db[Collections.SOCIAL_POSTS].count_documents(
                {"platform": "reddit", "posted_at": {"$gte": since_24h}}
            ),
            "x": await self.db[Collections.SOCIAL_POSTS].count_documents(
                {"platform": "x", "posted_at": {"$gte": since_24h}}
            ),
            "bluesky": await self.db[Collections.SOCIAL_POSTS].count_documents(
                {"platform": "bluesky", "posted_at": {"$gte": since_24h}}
            ),
        }
        source_docs = await self.db[Collections.INGESTION_SOURCES].find({}).to_list(length=50)
        sources = [self._sanitize_doc(s) for s in source_docs]
        return LiveFeedResponse(
            items=items,
            platform_counts_24h=counts,
            sources=sources,
            generated_at=now,
        )

    # --------------------------------------------------------- Global Search
    @classmethod
    def _collect_doc_keys(cls, doc: dict[str, Any], prefix: str = "", depth: int = 0) -> list[str]:
        keys: list[str] = []
        for k, v in doc.items():
            if k in cls._REDACT_KEYS:
                continue
            full = f"{prefix}.{k}" if prefix else k
            keys.append(full)
            if depth < 1 and isinstance(v, dict):
                keys.extend(cls._collect_doc_keys(v, full, depth + 1))
        return keys

    @staticmethod
    def _parse_key_value_query(q: str) -> tuple[str, str] | None:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*):(.+)$", q.strip())
        if not m:
            return None
        key, val = m.group(1), m.group(2).strip()
        if key.lower() in ("http", "https", "ftp", "mongodb") or not val:
            return None
        return key, val

    @staticmethod
    def _kv_mongo_filter(key: str, val: str) -> dict[str, Any]:
        clauses: list[dict[str, Any]] = [{key: {"$regex": re.escape(val), "$options": "i"}}]
        low = val.lower()
        if low == "true":
            clauses.append({key: True})
        elif low == "false":
            clauses.append({key: False})
        else:
            try:
                num_f = float(val)
                clauses.append({key: num_f})
                if val.isdigit() or (val.startswith("-") and val[1:].isdigit()):
                    clauses.append({key: int(val)})
            except ValueError:
                pass
        return {"$or": clauses} if len(clauses) > 1 else clauses[0]

    @classmethod
    def _match_snippet(cls, doc: dict[str, Any], q_lower: str) -> tuple[str | None, str | None]:
        for key, val in doc.items():
            if key in cls._REDACT_KEYS:
                continue
            if isinstance(val, str):
                idx = val.lower().find(q_lower)
                if idx != -1:
                    start = max(0, idx - 40)
                    snippet = val[start : start + 160]
                    if start > 0:
                        snippet = "..." + snippet
                    if start + 160 < len(val):
                        snippet += "..."
                    return key, snippet
            elif isinstance(val, (int, float, bool)):
                s = str(val)
                if q_lower in s.lower():
                    return key, s[:160]
            elif isinstance(val, list):
                joined = ", ".join(str(x) for x in val[:20])
                if q_lower in joined.lower():
                    return key, joined[:160]
            elif isinstance(val, dict):
                sub_key, sub_snip = cls._match_snippet(val, q_lower)
                if sub_key:
                    return f"{key}.{sub_key}", sub_snip
        return None, None

    @staticmethod
    def _doc_timestamp(doc: dict[str, Any]) -> str | None:
        for k in (
            "created_at",
            "updated_at",
            "submitted_at",
            "published_at",
            "posted_at",
            "block_time",
            "triggered_at",
            "last_run_at",
            "last_login_at",
            "ts",
        ):
            val = doc.get(k)
            if val:
                return str(val)
        return None

    async def _search_collection(
        self,
        collection: str,
        fields: list[str],
        regex: str,
        q_raw: str,
        limit: int,
        *,
        include_object_id: bool = False,
        sort_field: str = "_id",
    ) -> tuple[int, list[dict[str, Any]]]:
        try:
            col = self.db[collection]
            or_clauses: list[dict[str, Any]] = [{f: {"$regex": regex, "$options": "i"}} for f in fields]
            if include_object_id:
                from bson import ObjectId

                if ObjectId.is_valid(q_raw):
                    or_clauses.append({"_id": ObjectId(q_raw)})
            filt: dict[str, Any] = {"$or": or_clauses} if len(or_clauses) > 1 else or_clauses[0]
            total = await col.count_documents(filt)
            if total == 0:
                return 0, []
            docs = await col.find(filt).sort(sort_field, DESCENDING).limit(limit).to_list(length=limit)
            return total, [self._sanitize_doc(d) for d in docs]
        except Exception:
            return 0, []

    async def _search_multi_collections(
        self,
        specs: list[tuple[str, list[str], str]],
        regex: str,
        q_raw: str,
        limit_per_group: int,
    ) -> list[tuple[str, str, int, list[dict[str, Any]]]]:
        per_col_limit = max(2, limit_per_group)
        tasks = [
            self._search_collection(col, fields, regex, q_raw, per_col_limit, sort_field=sort_f)
            for col, fields, sort_f in specs
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        out: list[tuple[str, str, int, list[dict[str, Any]]]] = []
        for (col, _, _), res in zip(specs, results, strict=False):
            if isinstance(res, tuple):
                total, docs = res
                if total > 0:
                    out.append((col, col, total, docs))
        return out

    async def global_search(
        self,
        q: str,
        *,
        category: str | None = None,
        limit_per_group: int = 10,
    ) -> AdminGlobalSearchOut:
        t0 = time.perf_counter()
        q_raw = q.strip()
        if not q_raw:
            return AdminGlobalSearchOut(query="", total_matches=0, took_ms=0.0, groups=[])

        regex = re.escape(q_raw)
        q_lower = q_raw.lower()
        url_q = quote_plus(q_raw)
        cat_filter = category.strip().lower() if category and category.strip().lower() != "all" else None

        explicit_collections = {
            Collections.USERS,
            Collections.KYC_SUBMISSIONS,
            Collections.WITHDRAWAL_REQUESTS,
            Collections.WALLET_ADDRESSES,
            Collections.WALLET_ACCOUNTS,
            Collections.WALLET_TRANSACTIONS,
            Collections.ORDERS,
            Collections.FILLS,
            Collections.POSITIONS,
            Collections.PAPER_ACCOUNTS,
            Collections.AUDIT_LOGS,
            Collections.NEWS_ARTICLES,
            Collections.SOCIAL_POSTS,
            Collections.FRAUD_ALERTS,
            Collections.CONTRACT_SCANS,
            Collections.WALLET_BLACKLIST,
            Collections.WHALE_TRANSFERS,
            Collections.PROJECT_SCORES,
            Collections.PREDICTIONS,
            Collections.TRADE_SIGNALS,
            Collections.REPORTS,
            Collections.CHAT_SESSIONS,
            Collections.GEO_EVENTS,
            Collections.SCHEDULER_JOBS,
            Collections.INGESTION_SOURCES,
            Collections.INGESTION_LOGS,
            Collections.MODEL_CONTROLS,
            Collections.ML_MODELS,
            Collections.TEST_RUNS,
        }

        def _wants(key: str) -> bool:
            return cat_filter is None or cat_filter == key

        def _make_hit(
            *,
            doc: dict[str, Any],
            cat_key: str,
            collection: str | None,
            title: str,
            subtitle: str | None,
            badge: str | None,
            href: str,
        ) -> AdminSearchHit:
            m_field, m_snip = self._match_snippet(doc, q_lower)
            return AdminSearchHit(
                id=str(doc.get("_id") or doc.get("id") or doc.get("name") or doc.get("run_id") or title),
                category=cat_key,
                collection=collection,
                title=title[:140] if title else "(untitled)",
                subtitle=subtitle[:180] if subtitle else None,
                badge=badge,
                matched_field=m_field,
                snippet=m_snip,
                href=href,
                timestamp=self._doc_timestamp(doc),
                raw=doc,
            )

        async def _search_users() -> AdminSearchGroup | None:
            if not _wants("users"):
                return None
            total, docs = await self._search_collection(
                Collections.USERS,
                ["email", "full_name", "role", "kyc_status"],
                regex,
                q_raw,
                limit_per_group,
                include_object_id=True,
                sort_field="created_at",
            )
            if total == 0:
                return None
            hits = [
                _make_hit(
                    doc=d,
                    cat_key="users",
                    collection=Collections.USERS,
                    title=str(d.get("email") or d.get("_id") or ""),
                    subtitle=f"{d.get('full_name') or 'No name'} - role: {d.get('role', 'user')} - KYC: {d.get('kyc_status', 'not_submitted')}",
                    badge=str(d.get("role") or "user").upper(),
                    href="/admin/users",
                )
                for d in docs
            ]
            return AdminSearchGroup(key="users", label="Users", count=total, href="/admin/users", items=hits)

        async def _search_kyc() -> AdminSearchGroup | None:
            if not _wants("kyc"):
                return None
            total, docs = await self._search_collection(
                Collections.KYC_SUBMISSIONS,
                ["user_email", "legal_full_name", "nationality", "country_of_residence", "id_type", "id_number", "status", "user_id"],
                regex,
                q_raw,
                limit_per_group,
                include_object_id=True,
                sort_field="submitted_at",
            )
            if total == 0:
                return None
            hits = [
                _make_hit(
                    doc=d,
                    cat_key="kyc",
                    collection=Collections.KYC_SUBMISSIONS,
                    title=str(d.get("legal_full_name") or d.get("user_email") or d.get("_id")),
                    subtitle=f"{d.get('user_email') or d.get('user_id')} - {d.get('id_type', 'id')} ({d.get('country_of_residence', '')})",
                    badge=str(d.get("status") or "pending").upper(),
                    href="/admin/kyc",
                )
                for d in docs
            ]
            return AdminSearchGroup(key="kyc", label="KYC Submissions", count=total, href="/admin/kyc", items=hits)

        async def _search_withdrawals() -> AdminSearchGroup | None:
            if not _wants("withdrawals"):
                return None
            total, docs = await self._search_collection(
                Collections.WITHDRAWAL_REQUESTS,
                ["user_id", "chain", "asset", "destination", "status", "tx_hash", "client_withdrawal_id"],
                regex,
                q_raw,
                limit_per_group,
                include_object_id=True,
                sort_field="created_at",
            )
            if total == 0:
                return None
            hits = [
                _make_hit(
                    doc=d,
                    cat_key="withdrawals",
                    collection=Collections.WITHDRAWAL_REQUESTS,
                    title=f"{d.get('amount', '')} {d.get('asset', '')} ({d.get('chain', '')})",
                    subtitle=f"To: {d.get('destination', '')} - User: {d.get('user_id', '')}",
                    badge=str(d.get("status") or "pending").upper(),
                    href="/admin/withdrawals",
                )
                for d in docs
            ]
            return AdminSearchGroup(key="withdrawals", label="Withdrawals", count=total, href="/admin/withdrawals", items=hits)

        async def _search_wallets() -> AdminSearchGroup | None:
            if not _wants("wallets"):
                return None
            res = await self._search_multi_collections(
                [
                    (Collections.WALLET_ADDRESSES, ["address", "chain", "user_id"], "created_at"),
                    (Collections.WALLET_ACCOUNTS, ["chain", "asset", "user_id"], "updated_at"),
                    (Collections.WALLET_TRANSACTIONS, ["chain", "asset", "tx_hash", "kind", "status", "user_id", "dedupe_key"], "created_at"),
                ],
                regex,
                q_raw,
                limit_per_group,
            )
            if not res:
                return None
            total = sum(r[2] for r in res)
            hits: list[AdminSearchHit] = []
            for col, _, _, docs in res:
                for d in docs:
                    if col == Collections.WALLET_ADDRESSES:
                        title = f"{d.get('chain', '').upper()}: {d.get('address', '')}"
                        sub = f"User {d.get('user_id', '')}"
                        badge = "ADDRESS"
                    elif col == Collections.WALLET_ACCOUNTS:
                        title = f"{d.get('asset', '')} on {d.get('chain', '')} (avail: {d.get('available', 0)})"
                        sub = f"User {d.get('user_id', '')}"
                        badge = "BALANCE"
                    else:
                        title = f"{d.get('kind', 'tx').upper()} {d.get('amount', '')} {d.get('asset', '')} ({d.get('chain', '')})"
                        sub = f"tx: {d.get('tx_hash') or d.get('dedupe_key') or '-'} - User: {d.get('user_id', '')}"
                        badge = str(d.get("status") or "confirmed").upper()
                    hits.append(
                        _make_hit(
                            doc=d,
                            cat_key="wallets",
                            collection=col,
                            title=title,
                            subtitle=sub,
                            badge=badge,
                            href=f"/admin/dataset?collection={quote_plus(col)}&q={url_q}",
                        )
                    )
            return AdminSearchGroup(
                key="wallets",
                label="Custodial Wallets & Ledger",
                count=total,
                href=f"/admin/dataset?collection={Collections.WALLET_TRANSACTIONS}&q={url_q}",
                items=hits[:limit_per_group],
            )

        async def _search_orders() -> AdminSearchGroup | None:
            if not _wants("orders"):
                return None
            res = await self._search_multi_collections(
                [
                    (Collections.ORDERS, ["symbol", "side", "type", "status", "mode", "user_id", "client_order_id"], "created_at"),
                    (Collections.FILLS, ["symbol", "side", "mode", "user_id", "order_id"], "created_at"),
                    (Collections.POSITIONS, ["symbol", "mode", "user_id"], "updated_at"),
                    (Collections.PAPER_ACCOUNTS, ["user_id"], "updated_at"),
                ],
                regex,
                q_raw,
                limit_per_group,
            )
            if not res:
                return None
            total = sum(r[2] for r in res)
            hits: list[AdminSearchHit] = []
            for col, _, _, docs in res:
                for d in docs:
                    if col == Collections.ORDERS:
                        title = f"{str(d.get('side', '')).upper()} {d.get('quantity', '')} {d.get('symbol', '')}"
                        sub = f"mode: {d.get('mode', 'paper')} - type: {d.get('type', 'market')} - user: {d.get('user_id', '')}"
                        badge = str(d.get("status") or "open").upper()
                    elif col == Collections.FILLS:
                        title = f"FILL {d.get('symbol', '')} @ {d.get('price', '')} (qty {d.get('quantity', '')})"
                        sub = f"order: {d.get('order_id', '')} - user: {d.get('user_id', '')}"
                        badge = str(d.get("mode") or "paper").upper()
                    elif col == Collections.POSITIONS:
                        title = f"POS {d.get('symbol', '')} qty={d.get('quantity', 0)}"
                        sub = f"avg_entry={d.get('avg_entry_price', 0)} - user: {d.get('user_id', '')}"
                        badge = str(d.get("mode") or "paper").upper()
                    else:
                        title = f"Demo Account (${d.get('cash_balance', 0):,.2f})" if isinstance(d.get("cash_balance"), (int, float)) else "Demo Account"
                        sub = f"user: {d.get('user_id', '')}"
                        badge = "DEMO"
                    hits.append(
                        _make_hit(
                            doc=d,
                            cat_key="orders",
                            collection=col,
                            title=title,
                            subtitle=sub,
                            badge=badge,
                            href=f"/admin/dataset?collection={quote_plus(col)}&q={url_q}",
                        )
                    )
            return AdminSearchGroup(
                key="orders",
                label="Trading Orders & Positions",
                count=total,
                href=f"/admin/dataset?collection={Collections.ORDERS}&q={url_q}",
                items=hits[:limit_per_group],
            )

        async def _search_audit() -> AdminSearchGroup | None:
            if not _wants("audit"):
                return None
            total, docs = await self._search_collection(
                Collections.AUDIT_LOGS,
                ["action", "resource", "resource_id", "actor_email", "actor_id", "outcome", "ip", "hash"],
                regex,
                q_raw,
                limit_per_group,
                sort_field="seq",
            )
            if total == 0:
                return None
            hits = [
                _make_hit(
                    doc=d,
                    cat_key="audit",
                    collection=Collections.AUDIT_LOGS,
                    title=f"#{d.get('seq', '?')} {d.get('action', '')}",
                    subtitle=f"{d.get('actor_email') or d.get('actor_id') or 'system'} -> {d.get('resource', '')}:{d.get('resource_id') or ''}",
                    badge=str(d.get("outcome") or "success").upper(),
                    href="/admin/audit",
                )
                for d in docs
            ]
            return AdminSearchGroup(key="audit", label="Audit Logs", count=total, href="/admin/audit", items=hits)

        async def _search_feeds() -> AdminSearchGroup | None:
            if not _wants("feeds"):
                return None
            res = await self._search_multi_collections(
                [
                    (Collections.NEWS_ARTICLES, ["title", "summary", "source_name", "author", "symbols", "origin"], "published_at"),
                    (Collections.SOCIAL_POSTS, ["title", "text", "platform", "author", "community", "symbols"], "posted_at"),
                ],
                regex,
                q_raw,
                limit_per_group,
            )
            if not res:
                return None
            total = sum(r[2] for r in res)
            hits: list[AdminSearchHit] = []
            for col, _, _, docs in res:
                for d in docs:
                    title = str(d.get("title") or d.get("text") or "(feed item)")[:140]
                    platform = str(d.get("origin") or d.get("platform") or col).upper()
                    sub = f"{d.get('source_name') or d.get('community') or ''} - {', '.join(d.get('symbols') or [])}"
                    hits.append(
                        _make_hit(
                            doc=d,
                            cat_key="feeds",
                            collection=col,
                            title=title,
                            subtitle=sub.strip(" -"),
                            badge=platform,
                            href="/admin/feeds",
                        )
                    )
            return AdminSearchGroup(key="feeds", label="News & Social Feeds", count=total, href="/admin/feeds", items=hits[:limit_per_group])

        async def _search_fraud() -> AdminSearchGroup | None:
            if not _wants("fraud"):
                return None
            res = await self._search_multi_collections(
                [
                    (Collections.FRAUD_ALERTS, ["token_address", "title", "reason", "severity", "chain", "symbol"], "created_at"),
                    (Collections.CONTRACT_SCANS, ["address", "chain", "risk_level", "user_id"], "created_at"),
                    (Collections.WALLET_BLACKLIST, ["address", "reason", "source", "chain"], "_id"),
                    (Collections.WHALE_TRANSFERS, ["tx_hash", "symbol", "from_address", "to_address", "risk_level"], "block_time"),
                    (Collections.PROJECT_SCORES, ["chain", "address", "symbol", "name"], "_id"),
                ],
                regex,
                q_raw,
                limit_per_group,
            )
            if not res:
                return None
            total = sum(r[2] for r in res)
            hits: list[AdminSearchHit] = []
            for col, _, _, docs in res:
                for d in docs:
                    title = str(d.get("title") or d.get("address") or d.get("token_address") or d.get("tx_hash") or col)
                    sub = str(d.get("reason") or d.get("symbol") or d.get("chain") or col)
                    badge = str(d.get("severity") or d.get("risk_level") or col).upper()
                    hits.append(
                        _make_hit(
                            doc=d,
                            cat_key="fraud",
                            collection=col,
                            title=title,
                            subtitle=sub,
                            badge=badge,
                            href=f"/admin/dataset?collection={quote_plus(col)}&q={url_q}",
                        )
                    )
            return AdminSearchGroup(
                key="fraud",
                label="On-Chain, Whales & Fraud",
                count=total,
                href=f"/admin/dataset?collection={Collections.FRAUD_ALERTS}&q={url_q}",
                items=hits[:limit_per_group],
            )

        async def _search_intelligence() -> AdminSearchGroup | None:
            if not _wants("intelligence"):
                return None
            res = await self._search_multi_collections(
                [
                    (Collections.PREDICTIONS, ["symbol", "horizon", "direction", "model"], "created_at"),
                    (Collections.TRADE_SIGNALS, ["symbol", "signal", "reason"], "created_at"),
                    (Collections.REPORTS, ["title", "user_id", "status", "format"], "created_at"),
                    (Collections.CHAT_SESSIONS, ["title", "user_id"], "updated_at"),
                    (Collections.GEO_EVENTS, ["region", "category", "summary", "title"], "occurred_at"),
                ],
                regex,
                q_raw,
                limit_per_group,
            )
            if not res:
                return None
            total = sum(r[2] for r in res)
            hits: list[AdminSearchHit] = []
            for col, _, _, docs in res:
                for d in docs:
                    title = str(d.get("title") or f"{d.get('symbol', '')} {d.get('signal') or d.get('direction') or d.get('horizon') or col}".strip())
                    sub = str(d.get("summary") or d.get("reason") or d.get("region") or d.get("user_id") or col)
                    hits.append(
                        _make_hit(
                            doc=d,
                            cat_key="intelligence",
                            collection=col,
                            title=title,
                            subtitle=sub,
                            badge=col.upper(),
                            href=f"/admin/dataset?collection={quote_plus(col)}&q={url_q}",
                        )
                    )
            return AdminSearchGroup(
                key="intelligence",
                label="AI Forecasts, Signals & Research",
                count=total,
                href=f"/admin/dataset?collection={Collections.PREDICTIONS}&q={url_q}",
                items=hits[:limit_per_group],
            )

        async def _search_jobs_sources() -> AdminSearchGroup | None:
            if not _wants("jobs_sources"):
                return None
            res = await self._search_multi_collections(
                [
                    (Collections.SCHEDULER_JOBS, ["name", "module", "description", "last_error"], "last_run_at"),
                    (Collections.INGESTION_SOURCES, ["name", "kind", "status", "last_error"], "_id"),
                    (Collections.INGESTION_LOGS, ["source", "level", "message", "error"], "_id"),
                ],
                regex,
                q_raw,
                limit_per_group,
            )
            if not res:
                return None
            total = sum(r[2] for r in res)
            hits: list[AdminSearchHit] = []
            for col, _, _, docs in res:
                for d in docs:
                    title = str(d.get("name") or d.get("source") or d.get("message") or col)
                    sub = str(d.get("description") or d.get("last_error") or d.get("message") or col)
                    badge = "PAUSED" if d.get("paused") else str(d.get("status") or d.get("level") or "ACTIVE").upper()
                    hits.append(
                        _make_hit(
                            doc=d,
                            cat_key="jobs_sources",
                            collection=col,
                            title=title,
                            subtitle=sub,
                            badge=badge,
                            href="/admin/sources",
                        )
                    )
            return AdminSearchGroup(key="jobs_sources", label="Jobs & Data Sources", count=total, href="/admin/sources", items=hits[:limit_per_group])

        async def _search_models() -> AdminSearchGroup | None:
            if not _wants("models"):
                return None
            res = await self._search_multi_collections(
                [
                    (Collections.MODEL_CONTROLS, ["name", "module", "description", "pause_reason", "last_run_status"], "_id"),
                    (Collections.ML_MODELS, ["name", "symbol", "version", "status"], "_id"),
                ],
                regex,
                q_raw,
                limit_per_group,
            )
            if not res:
                return None
            total = sum(r[2] for r in res)
            hits: list[AdminSearchHit] = []
            for col, _, _, docs in res:
                for d in docs:
                    title = str(d.get("name") or col)
                    sub = str(d.get("description") or f"{d.get('symbol', '')} v{d.get('version', '')}".strip() or d.get("module") or "")
                    badge = "PAUSED" if d.get("paused") else str(d.get("last_run_status") or d.get("status") or "ACTIVE").upper()
                    hits.append(
                        _make_hit(
                            doc=d,
                            cat_key="models",
                            collection=col,
                            title=title,
                            subtitle=sub,
                            badge=badge,
                            href="/admin/models",
                        )
                    )
            return AdminSearchGroup(key="models", label="AI Models & Policies", count=total, href="/admin/models", items=hits[:limit_per_group])

        async def _search_tests() -> AdminSearchGroup | None:
            if not _wants("tests"):
                return None
            hits: list[AdminSearchHit] = []
            total = 0
            try:
                from app.modules.admin.test_runner import TestRunnerService

                runner = TestRunnerService(self.db, self.settings)
                cat_data = await asyncio.wait_for(runner.catalog(refresh=False), timeout=3.0)
                cases = cat_data.get("tests") or []
                matched_cases = [
                    c
                    for c in cases
                    if q_lower in str(c.get("nodeid", "")).lower()
                    or q_lower in str(c.get("name", "")).lower()
                    or q_lower in str(c.get("module", "")).lower()
                    or q_lower in str(c.get("tool", "")).lower()
                    or q_lower in str(c.get("feature", "")).lower()
                ]
                total += len(matched_cases)
                for c in matched_cases[:limit_per_group]:
                    hits.append(
                        _make_hit(
                            doc=c,
                            cat_key="tests",
                            collection=None,
                            title=str(c.get("name") or c.get("nodeid") or "test"),
                            subtitle=f"{c.get('module', '')} ({c.get('feature', '')})",
                            badge=str(c.get("tool") or "pytest").upper(),
                            href="/admin/tests",
                        )
                    )
            except Exception:
                pass
            run_total, run_docs = await self._search_collection(
                Collections.TEST_RUNS,
                ["run_id", "scope", "target", "triggered_by", "status"],
                regex,
                q_raw,
                max(2, limit_per_group // 2),
                sort_field="triggered_at",
            )
            total += run_total
            for d in run_docs:
                if len(hits) >= limit_per_group:
                    break
                hits.append(
                    _make_hit(
                        doc=d,
                        cat_key="tests",
                        collection=Collections.TEST_RUNS,
                        title=f"Test Run {str(d.get('run_id', ''))[:8]} ({d.get('scope', 'full')})",
                        subtitle=f"by {d.get('triggered_by', '')} - target: {d.get('target') or 'all'}",
                        badge=str(d.get("status") or "").upper(),
                        href="/admin/tests",
                    )
                )
            if total == 0:
                return None
            return AdminSearchGroup(key="tests", label="Automated Tests & Runs", count=total, href="/admin/tests", items=hits)

        async def _search_logs() -> AdminSearchGroup | None:
            if not _wants("logs"):
                return None
            matched_logs = []
            for rec in log_buffer.recent(limit=250):
                blob = f"{rec.get('level', '')} {rec.get('logger', '')} {rec.get('event', '')} {rec.get('request_id', '')} {rec.get('source', '')} {rec.get('job', '')}"
                if q_lower in blob.lower():
                    matched_logs.append(rec)
            if not matched_logs:
                return None
            hits = [
                _make_hit(
                    doc=r,
                    cat_key="logs",
                    collection=None,
                    title=str(r.get("event") or r.get("logger") or "log"),
                    subtitle=f"{r.get('logger', '')} - req: {r.get('request_id') or '-'}",
                    badge=str(r.get("level") or "INFO").upper(),
                    href="/admin/audit",
                )
                for r in matched_logs[:limit_per_group]
            ]
            return AdminSearchGroup(key="logs", label="Recent Server Logs", count=len(matched_logs), href="/admin/audit", items=hits)

        async def _search_other_collections() -> AdminSearchGroup | None:
            if not _wants("other_collections"):
                return None
            try:
                cursor = await self.db.list_collections()
                infos = await cursor.to_list(length=None)
            except Exception:
                return None
            remaining = [
                info.get("name", "")
                for info in infos
                if info.get("name")
                and not str(info.get("name")).startswith("system.")
                and info.get("type") != "timeseries"
                and info.get("name") not in explicit_collections
            ]
            if not remaining:
                return None

            async def _sweep_one(col_name: str) -> tuple[str, int, list[dict[str, Any]]]:
                try:
                    col = self.db[col_name]
                    sample = await col.find_one({})
                    if not isinstance(sample, dict):
                        return col_name, 0, []
                    str_fields = [k for k, v in sample.items() if isinstance(v, str) and k not in self._REDACT_KEYS][:8]
                    if not str_fields:
                        return col_name, 0, []
                    total, docs = await self._search_collection(col_name, str_fields, regex, q_raw, 3)
                    return col_name, total, docs
                except Exception:
                    return col_name, 0, []

            swept = await asyncio.gather(*[_sweep_one(c) for c in sorted(remaining)], return_exceptions=True)
            total = 0
            hits: list[AdminSearchHit] = []
            for item in swept:
                if not isinstance(item, tuple):
                    continue
                col_name, col_total, docs = item
                if col_total <= 0:
                    continue
                total += col_total
                for d in docs:
                    title = str(d.get("title") or d.get("name") or d.get("symbol") or d.get("address") or d.get("_id") or col_name)
                    hits.append(
                        _make_hit(
                            doc=d,
                            cat_key="other_collections",
                            collection=col_name,
                            title=title,
                            subtitle=f"Collection: {col_name}",
                            badge=col_name.upper(),
                            href=f"/admin/dataset?collection={quote_plus(col_name)}&q={url_q}",
                        )
                    )
            if total == 0:
                return None
            return AdminSearchGroup(
                key="other_collections",
                label="Other Database Collections",
                count=total,
                href="/admin/dataset",
                items=hits[:limit_per_group],
            )

        async def _search_env() -> AdminSearchGroup | None:
            if not _wants("env"):
                return None
            env_res = await self.list_env_vars(reveal_secrets=False, q=q_raw)
            if not env_res.items:
                return None
            hits = [
                AdminSearchHit(
                    id=item.key,
                    category="env",
                    collection=None,
                    title=item.key,
                    subtitle=f"{item.category} - {item.value}",
                    badge="SECRET" if item.is_secret else item.source.upper(),
                    matched_field="key",
                    snippet=item.value[:160],
                    href="/admin/env",
                    timestamp=None,
                    raw=item.model_dump(),
                )
                for item in env_res.items[:limit_per_group]
            ]
            return AdminSearchGroup(
                key="env",
                label="Environment (.env)",
                count=len(env_res.items),
                href="/admin/env",
                items=hits,
            )

        async def _search_schema_keys() -> AdminSearchGroup | None:
            if not _wants("schema_keys"):
                return None
            try:
                cursor = await self.db.list_collections()
                infos = await cursor.to_list(length=None)
            except Exception:
                return None
            kv = self._parse_key_value_query(q_raw)
            key_needle = kv[0].lower() if kv else q_lower

            async def _inspect_col(info: dict[str, Any]) -> AdminSearchHit | None:
                cname = str(info.get("name") or "")
                if not cname or cname.startswith("system."):
                    return None
                is_ts = info.get("type") == "timeseries"
                try:
                    col = self.db[cname]
                    sample_limit = 1 if is_ts else 3
                    samples = await col.find({}).limit(sample_limit).to_list(length=sample_limit)
                    all_keys: list[str] = []
                    for sdoc in samples:
                        if isinstance(sdoc, dict):
                            for k in self._collect_doc_keys(sdoc):
                                if k not in all_keys:
                                    all_keys.append(k)
                    matched_keys = [k for k in all_keys if key_needle in k.lower()]
                    name_match = q_lower in cname.lower()
                    if not name_match and not matched_keys:
                        return None
                    doc_count = await col.count_documents({})
                    sample_san = self._sanitize_doc(samples[0]) if samples else {}
                    return AdminSearchHit(
                        id=f"schema:{cname}",
                        category="schema_keys",
                        collection=cname,
                        title=cname,
                        subtitle=(
                            f"Matched keys ({len(matched_keys)}): {', '.join(matched_keys[:8])}"
                            if matched_keys
                            else f"Collection name match ({len(all_keys)} fields)"
                        ),
                        badge="TIMESERIES" if is_ts else f"{doc_count} DOCS",
                        matched_field="schema_keys",
                        snippet=", ".join(matched_keys[:10]) if matched_keys else cname,
                        href=f"/admin/dataset?collection={quote_plus(cname)}&q={url_q}",
                        timestamp=None,
                        raw={
                            "collection": cname,
                            "count": doc_count,
                            "is_timeseries": is_ts,
                            "matched_keys": matched_keys,
                            "all_keys": all_keys[:40],
                            "sample": sample_san,
                        },
                    )
                except Exception:
                    return None

            inspected = await asyncio.gather(*[_inspect_col(i) for i in infos], return_exceptions=True)
            hits = [h for h in inspected if isinstance(h, AdminSearchHit)]
            if not hits:
                return None
            return AdminSearchGroup(
                key="schema_keys",
                label="Document Keys & Collections",
                count=len(hits),
                href="/admin/dataset",
                items=hits[:limit_per_group],
            )

        async def _search_kv_matches() -> AdminSearchGroup | None:
            if not _wants("kv_matches"):
                return None
            kv = self._parse_key_value_query(q_raw)
            if kv is None:
                return None
            kv_key, kv_val = kv
            if kv_key in self._REDACT_KEYS:
                return None
            try:
                cursor = await self.db.list_collections()
                infos = await cursor.to_list(length=None)
            except Exception:
                return None
            cols = [
                str(i.get("name"))
                for i in infos
                if i.get("name") and not str(i.get("name")).startswith("system.") and i.get("type") != "timeseries"
            ]
            kv_filt = self._kv_mongo_filter(kv_key, kv_val)

            async def _sweep_kv(cname: str) -> tuple[str, int, list[dict[str, Any]]]:
                try:
                    col = self.db[cname]
                    cnt = await col.count_documents(kv_filt)
                    if cnt <= 0:
                        return cname, 0, []
                    docs = await col.find(kv_filt).sort("_id", DESCENDING).limit(3).to_list(length=3)
                    return cname, cnt, [self._sanitize_doc(d) for d in docs]
                except Exception:
                    return cname, 0, []

            res = await asyncio.gather(*[_sweep_kv(c) for c in sorted(cols)], return_exceptions=True)
            total = 0
            hits: list[AdminSearchHit] = []
            for item in res:
                if not isinstance(item, tuple):
                    continue
                cname, cnt, docs = item
                if cnt <= 0:
                    continue
                total += cnt
                for d in docs:
                    title = str(d.get("email") or d.get("title") or d.get("name") or d.get("symbol") or d.get("address") or d.get("_id") or cname)
                    hits.append(
                        AdminSearchHit(
                            id=str(d.get("_id") or title),
                            category="kv_matches",
                            collection=cname,
                            title=title[:140],
                            subtitle=f"{cname} -> {kv_key}={d.get(kv_key, kv_val)}",
                            badge=cname.upper(),
                            matched_field=kv_key,
                            snippet=str(d.get(kv_key, kv_val))[:160],
                            href=f"/admin/dataset?collection={quote_plus(cname)}&q={url_q}",
                            timestamp=self._doc_timestamp(d),
                            raw=d,
                        )
                    )
            if total == 0:
                return None
            return AdminSearchGroup(
                key="kv_matches",
                label=f"Key:Value Matches ({kv_key}:{kv_val})",
                count=total,
                href="/admin/dataset",
                items=hits[:limit_per_group],
            )

        raw_groups = await asyncio.gather(
            _search_schema_keys(),
            _search_kv_matches(),
            _search_users(),
            _search_kyc(),
            _search_withdrawals(),
            _search_wallets(),
            _search_orders(),
            _search_audit(),
            _search_feeds(),
            _search_fraud(),
            _search_intelligence(),
            _search_jobs_sources(),
            _search_models(),
            _search_tests(),
            _search_logs(),
            _search_env(),
            _search_other_collections(),
            return_exceptions=True,
        )
        groups = [g for g in raw_groups if isinstance(g, AdminSearchGroup) and g.count > 0]
        total_matches = sum(g.count for g in groups)
        took_ms = round((time.perf_counter() - t0) * 1000, 1)
        return AdminGlobalSearchOut(query=q_raw, total_matches=total_matches, took_ms=took_ms, groups=groups)

    # ----------------------------------------------------------- Environment
    @staticmethod
    def _env_category(field_name: str) -> str:
        n = field_name.lower()
        if n.startswith("mongodb_"):
            return "Database"
        if n.startswith(("google_", "github_")):
            return "OAuth"
        if n.startswith(("secret_key", "jwt_", "access_token_", "refresh_token_", "mfa_", "encryption_key", "password_", "rate_limit_", "first_admin_email")):
            return "Security & Auth"
        if n.startswith(("alchemy_", "infura_", "moralis_", "etherscan_", "evm_", "onchain_", "whale_")):
            return "On-Chain & Whales"
        if n.startswith(("openai_", "llm_", "sentiment_", "prediction_", "lstm_", "signal_")):
            return "AI & Sentiment"
        if n.startswith(("dexscreener_", "fraud_", "rug_pull_", "pump_")):
            return "Fraud & Risk"
        if n.startswith(("fcm_", "smtp_", "admin_alert_", "error_alert_")):
            return "Notifications & SMTP"
        if n.startswith(("live_trading_", "paper_", "default_exchange")):
            return "Trading"
        if n.startswith(("wallet_", "bitcoin_", "solana_", "tron_")):
            return "Custodial Wallets"
        if n.startswith(("workers_", "run_workers_in_api", "backfill_", "tracked_symbols", "quote_asset", "binance_", "coingecko_", "fear_greed_", "news", "rss_", "reddit_", "x_", "social_")):
            return "Workers & Market Data"
        return "App & URLs"

    @staticmethod
    def _dotenv_keys() -> set[str]:
        keys: set[str] = set()
        env_path = Path(".env")
        if env_path.is_file():
            try:
                for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k = line.split("=", 1)[0].strip().upper()
                    if k:
                        keys.add(k)
            except Exception:
                pass
        return keys

    async def list_env_vars(
        self,
        *,
        reveal_secrets: bool = False,
        q: str | None = None,
        category: str | None = None,
    ) -> AdminEnvOut:
        dotenv_keys = self._dotenv_keys()
        os_keys = {k.upper() for k in os.environ}
        secret_markers = ("SECRET", "PASSWORD", "PRIVATE", "MNEMONIC", "SEED", "TOKEN", "API_KEY", "SERVICE_ACCOUNT")

        all_items: list[EnvVarOut] = []
        categories_seen: list[str] = []

        for field_name in Settings.model_fields:
            env_key = field_name.upper()
            cat = self._env_category(field_name)
            if cat not in categories_seen:
                categories_seen.append(cat)

            raw_val = getattr(self.settings, field_name, None)
            is_secret = isinstance(raw_val, SecretStr) or any(m in env_key for m in secret_markers) or env_key == "ENCRYPTION_KEY"

            if isinstance(raw_val, SecretStr):
                raw_str = raw_val.get_secret_value()
            elif isinstance(raw_val, list):
                raw_str = ", ".join(str(x) for x in raw_val)
            elif raw_val is None:
                raw_str = ""
            else:
                raw_str = str(raw_val)

            is_set = raw_val is not None and raw_str != ""
            source: Literal["env", "default"] = "env" if (env_key in os_keys or env_key in dotenv_keys) else "default"

            if not is_set:
                display_val = "(empty list)" if isinstance(raw_val, list) else "(not set)"
            elif is_secret and not reveal_secrets:
                display_val = f"•••••••• ({len(raw_str)} chars)"
            elif env_key == "MONGODB_URI" and not reveal_secrets:
                display_val = re.sub(r"://([^:/@]+):([^@]+)@", r"://\1:••••••@", raw_str)
            else:
                display_val = raw_str

            all_items.append(
                EnvVarOut(
                    key=env_key,
                    category=cat,
                    value=display_val,
                    is_secret=is_secret,
                    is_set=is_set,
                    source=source,
                )
            )

        if reveal_secrets and self.actor:
            await self._record("admin.env_secrets_revealed", resource="env", resource_id="settings")

        overridden_count = sum(1 for i in all_items if i.source == "env")
        secrets_total = sum(1 for i in all_items if i.is_secret)
        secrets_configured = sum(1 for i in all_items if i.is_secret and i.is_set)

        filtered = all_items
        if category and category.strip().lower() != "all":
            cat_lower = category.strip().lower()
            filtered = [i for i in filtered if i.category.lower() == cat_lower]
        if q and q.strip():
            q_lower = q.strip().lower()
            filtered = [
                i
                for i in filtered
                if q_lower in i.key.lower()
                or q_lower in i.category.lower()
                or (not i.is_secret and q_lower in i.value.lower())
            ]

        return AdminEnvOut(
            environment=str(self.settings.environment),
            total=len(all_items),
            overridden_count=overridden_count,
            secrets_configured=secrets_configured,
            secrets_total=secrets_total,
            categories=categories_seen,
            items=filtered,
        )


__all__ = ["DATA_VOLUME_COLLECTIONS", "STALE_HEARTBEAT", "AdminService"]
