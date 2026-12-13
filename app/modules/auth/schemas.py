"""Request/response schemas for the auth API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

from app.modules.auth.models import KycStatus, KycSubmission, Role, User, UserPreferences


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=120)

    @field_validator("password")
    @classmethod
    def _password_strength(cls, value: str) -> str:
        if value.lower() == value or not any(ch.isdigit() for ch in value):
            raise ValueError("Password must contain an uppercase letter and a digit")
        return value


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class UserPublic(BaseModel):
    id: str
    email: str
    full_name: str | None
    avatar_url: str | None
    role: Role
    is_active: bool
    is_verified: bool
    kyc_status: KycStatus = KycStatus.NOT_SUBMITTED
    kyc_verified_at: datetime | None = None
    mfa_enabled: bool
    oauth_providers: list[str]
    preferences: UserPreferences
    created_at: datetime
    last_login_at: datetime | None

    @classmethod
    def from_user(cls, user: User) -> UserPublic:
        return cls(
            id=user.id or "",
            email=user.email,
            full_name=user.full_name,
            avatar_url=user.avatar_url,
            role=user.role,
            is_active=user.is_active,
            is_verified=user.is_verified,
            kyc_status=user.kyc_status,
            kyc_verified_at=user.kyc_verified_at,
            mfa_enabled=user.mfa.enabled,
            oauth_providers=user.oauth_providers,
            preferences=user.preferences,
            created_at=user.created_at,
            last_login_at=user.last_login_at,
        )


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Access token lifetime in seconds")


class AuthResponse(BaseModel):
    """Login result: either tokens, or an MFA challenge to complete first."""

    mfa_required: bool = False
    verification_required: bool = False
    mfa_token: str | None = Field(default=None, description="Exchange with a TOTP code at /auth/mfa/verify")
    tokens: TokenPair | None = None
    user: UserPublic | None = None


class VerifyEmailOtpRequest(BaseModel):
    email: EmailStr
    code: str = Field(min_length=6, max_length=6, pattern=r"^\d{6}$")


class ResendEmailOtpRequest(BaseModel):
    email: EmailStr


class EmailOtpOut(BaseModel):
    message: str


class MFAVerifyRequest(BaseModel):
    mfa_token: str
    code: str = Field(min_length=6, max_length=16, description="TOTP code or a recovery code")


class RefreshRequest(BaseModel):
    refresh_token: str


class LogoutRequest(BaseModel):
    refresh_token: str | None = None
    all_devices: bool = False


class UserUpdateRequest(BaseModel):
    full_name: str | None = Field(default=None, max_length=120)
    avatar_url: str | None = Field(default=None, max_length=500)
    preferences: UserPreferences | None = None


class PasswordChangeRequest(BaseModel):
    current_password: str | None = Field(default=None, description="Omit for OAuth-only accounts without a password")
    new_password: str = Field(min_length=8, max_length=128)


class MFASetupResponse(BaseModel):
    secret: str
    otpauth_uri: str
    issuer: str


class MFACodeRequest(BaseModel):
    code: str = Field(min_length=6, max_length=16)


class MFADisableRequest(BaseModel):
    code: str | None = None
    password: str | None = None


class RecoveryCodesResponse(BaseModel):
    recovery_codes: list[str]
    message: str = "Store these codes safely; they are shown only once."


class OAuthStartResponse(BaseModel):
    provider: str
    authorization_url: str
    state: str


class SessionPublic(BaseModel):
    id: str
    created_at: datetime
    expires_at: datetime
    user_agent: str | None
    ip: str | None
    current: bool = False


class ApiKeyCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    scopes: list[str] = Field(default_factory=lambda: ["read"])
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)


class ApiKeyPublic(BaseModel):
    id: str
    name: str
    prefix: str
    scopes: list[str]
    created_at: datetime
    last_used_at: datetime | None
    expires_at: datetime | None
    revoked_at: datetime | None


class ApiKeyCreatedResponse(ApiKeyPublic):
    key: str = Field(description="Full API key; shown only once")


class AuditLogPublic(BaseModel):
    id: str
    seq: int
    actor_id: str | None
    actor_email: str | None
    action: str
    resource: str
    resource_id: str | None
    outcome: str
    metadata: dict[str, Any]
    ip: str | None
    created_at: datetime
    hash: str


class AuditChainVerification(BaseModel):
    valid: bool
    checked: int
    broken_at_seq: int | None
    reason: str | None


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class PasswordResetRequest(BaseModel):
    token: str = Field(min_length=10)
    new_password: str = Field(min_length=8, max_length=128)

    @field_validator("new_password")
    @classmethod
    def _password_strength(cls, value: str) -> str:
        if value.lower() == value or not any(ch.isdigit() for ch in value):
            raise ValueError("Password must contain an uppercase letter and a digit")
        return value


class PasswordRecoveryOut(BaseModel):
    message: str
    recovery_token: str | None = Field(default=None, description="Included in development/test mode")


class DeleteAccountRequest(BaseModel):
    password: str | None = None
    confirm: bool = True


class KycSubmitRequest(BaseModel):
    legal_full_name: str = Field(min_length=2, max_length=150)
    date_of_birth: str = Field(min_length=8, max_length=20, description="YYYY-MM-DD")
    nationality: str = Field(min_length=2, max_length=80)
    country_of_residence: str = Field(min_length=2, max_length=80)
    address_line: str = Field(min_length=4, max_length=250)
    city: str = Field(min_length=2, max_length=100)
    postal_code: str = Field(min_length=2, max_length=32)
    id_type: Literal["passport", "national_id", "drivers_license"]
    id_number: str = Field(min_length=4, max_length=64)
    id_front_data: str = Field(min_length=20, max_length=4_200_000)
    id_back_data: str | None = Field(default=None, max_length=4_200_000)
    selfie_data: str = Field(min_length=20, max_length=4_200_000)
    source_of_funds: str = Field(min_length=2, max_length=120)


class KycSubmissionPublic(BaseModel):
    id: str
    status: KycStatus
    legal_full_name: str
    date_of_birth: str
    nationality: str
    country_of_residence: str
    address_line: str
    city: str
    postal_code: str
    id_type: str
    id_number: str
    source_of_funds: str
    submitted_at: datetime
    reviewed_at: datetime | None
    review_notes: str | None
    rejection_reason: str | None

    @classmethod
    def from_model(cls, sub: KycSubmission) -> KycSubmissionPublic:
        return cls(
            id=sub.id or "",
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
            source_of_funds=sub.source_of_funds,
            submitted_at=sub.submitted_at,
            reviewed_at=sub.reviewed_at,
            review_notes=sub.review_notes,
            rejection_reason=sub.rejection_reason,
        )


class KycStatusResponse(BaseModel):
    kyc_status: KycStatus
    kyc_verified_at: datetime | None
    latest_submission: KycSubmissionPublic | None = None


__all__ = [name for name in globals() if name[0].isupper()]
