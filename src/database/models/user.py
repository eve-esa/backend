from datetime import datetime
from typing import Optional, ClassVar
from pydantic import Field, EmailStr, field_validator
from src.database.mongo_model import MongoModel
from src.schemas.rate_limit import DEFAULT_PLAN_ID, normalize_plan_id


class User(MongoModel):
    """Base user model for the application."""

    email: EmailStr = Field(..., description="User's email address")
    # Credentials are the identity provider's business now, so nothing in this
    # application writes these three any more. They stay on the model because
    # MongoModel.save() is a full replace_one of model_dump(): dropping a field
    # here erases it from every stored document on the next save, which fires on
    # every message. The prod migration Lambda still has to verify these hashes,
    # and rollback would be one-way without them. They go in the cleanup PR,
    # after the migration window closes, together with a one-off $unset sweep.
    password_hash: Optional[str] = Field(
        default=None, description="Legacy password hash, retained for migration only"
    )
    first_name: Optional[str] = Field(default=None, description="User's first name")
    last_name: Optional[str] = Field(default=None, description="User's last name")
    # Optional profile fields, free text, set only by the user through PATCH /users.
    # Rows written before they existed read as None.
    country: Optional[str] = Field(default=None, description="User's country")
    institution: Optional[str] = Field(
        default=None, description="User's institution or organisation"
    )
    is_active: bool = Field(
        default=False, description="Indicates if the user is active"
    )
    activation_code: Optional[str] = Field(
        default=None, description="6-character activation code for email verification"
    )
    rate_limit_group: str = Field(
        default=DEFAULT_PLAN_ID,
        description="The user's plan: a plan_id of the plans collection",
    )
    # Legacy token budget. Not written any more: model spend lives in the
    # usage_periods collection (src/services/token_rate_limiter.py). The
    # fields stay because save() is a full replace_one: dropping one here
    # would erase it from every stored document on the next save.
    rate_limit_tokens_used: int = Field(
        default=0,
        ge=0,
        description="Legacy: tokens charged in the period, before the money budget",
    )
    rate_limit_period_start: Optional[datetime] = Field(
        default=None,
        description="Legacy period start. Read as the anchor of the user's budget periods.",
    )
    rate_limit_period_end: Optional[datetime] = Field(
        default=None, description="Legacy period end. Not read."
    )
    private_document_count: int = Field(
        default=0,
        ge=0,
        description="Number of private documents owned by the user",
    )
    # No ``ge=0``: a delete of a file stored before the counter existed
    # subtracts bytes that were never added, and the initial fill corrects it.
    # Reads clamp a negative value at 0. Changed only with ``$inc`` / ``$set``,
    # never through ``save()``, which would write a stale copy over a concurrent
    # increment.
    storage_bytes_used: int = Field(
        default=0,
        description="Bytes currently stored for this user. May be negative before the initial fill.",
    )
    storage_notice_pending: bool = Field(
        default=False,
        description="A storage write was refused while no stream was open. The next turn sends the notice and clears this.",
    )
    # ``None`` = never gated (legacy rows, accounts adopted by linking, anything
    # an operator created), "approved" = holds a seat, "pending" = blocked until
    # somebody approves it in the back office. The default MUST stay None:
    # MongoModel.save() is a full replace_one of model_dump(), so a default of
    # "approved" would stamp every legacy row on its next save and eat seats.
    approval_status: Optional[str] = Field(
        default=None,
        description='Sign-up approval state: None, "approved" or "pending"',
    )

    collection_name: ClassVar[str] = "users"

    @field_validator("rate_limit_group", mode="before")
    @classmethod
    def _normalize_rate_limit_group(cls, value: object) -> str:
        return normalize_plan_id(value)
