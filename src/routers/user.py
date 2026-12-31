import asyncio
import csv
import io
import logging
from datetime import datetime, timezone
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Response
from pymongo import ReturnDocument

from src.config import API_KEY_MAX_ACTIVE_PER_USER
from src.database.models.user import User
from src.middlewares.auth import AuthContext, get_auth_context, get_current_user
from src.schemas.auth import (
    ApiKeyItem,
    ApiKeyUsageItem,
    ApiKeyUsageLogResponse,
    ApiKeyUsageResponse,
    CreateApiKeyRequest,
    CreateApiKeyResponse,
)
from src.schemas.user import (
    ConversationStorageResponse,
    StorageUsageResponse,
    TokenUsageResponse,
    UpdateUserRequest,
    UserPublic,
    to_user_public,
)
from src.services import api_keys
from src.services.api_key_usage import (
    EXPORT_LIMIT,
    KINDS,
    MAX_RANGE,
    OUTCOMES,
    USAGE_RANGE_DAYS,
    UsageFilter,
    decode_cursor,
    encode_cursor,
    get_log,
    get_models,
    get_usage_by_day,
    get_usage_by_key,
    get_usage_by_model,
    usage_since,
)
from src.services.storage_quota import (
    apply_storage_listing_delta,
    get_storage_usage_summary,
    list_conversation_storage,
    read_storage_listing,
)
from src.services.token_rate_limiter import get_token_usage_summary

router = APIRouter(prefix="/users")
logger = logging.getLogger(__name__)

# Upper bound on the primary read in ``me``. ``MONGO_PARAMS`` sets no
# ``serverSelectionTimeoutMS``, so during a failover the driver would wait its
# 30 s default for a primary. Past this the auth row is served instead.
PRIMARY_READ_TIMEOUT_S = 2.0


@router.get("/me", response_model=UserPublic)
async def me(user: User = Depends(get_current_user)) -> UserPublic:
    """
    Return the authenticated user's profile.

    The dependency may have read the row from a secondary, which can lag behind a
    ``PATCH /users`` sent just before. The profile is re-read on the primary so
    the caller sees what they saved. Only this route pays the primary read, the
    auth dependency stays on the secondary for every other request.

    If the primary has no row, the read fails or it takes longer than
    ``PRIMARY_READ_TIMEOUT_S``, the dependency's row is returned: the caller is
    already authenticated and that row is valid, at worst a moment old, which
    beats failing a profile read.

    Args:
        user (User): Authenticated user injected by dependency.

    Returns:
        The public subset of the current user's profile.
    """
    try:
        fresh = await asyncio.wait_for(
            User.find_by_id_on_primary(user.id), timeout=PRIMARY_READ_TIMEOUT_S
        )
    except Exception as exc:  # TimeoutError included
        # Class name only: the exception text may carry the row or the address.
        logger.warning("users.me primary read failed, serving the auth row: %s", type(exc).__name__)
        fresh = None
    return to_user_public(fresh or user)


@router.get("/me/storage-usage", response_model=StorageUsageResponse)
async def get_my_storage_usage(user: User = Depends(get_current_user)) -> StorageUsageResponse:
    """Bytes this user has stored, and the cap of their plan.

    The cap follows the same plan names as the token budget. A plan with no
    cap, including ``unlimited``, reports ``unlimited: true``.
    """
    return StorageUsageResponse.model_validate(await get_storage_usage_summary(user))


@router.post("/me/storage-usage/recount", response_model=StorageUsageResponse)
async def recount_my_storage_usage(user: User = Depends(get_current_user)) -> StorageUsageResponse:
    """List this user's stored objects and apply the difference to the counter.

    Same adjustment as ``reconcile_storage_usage --apply`` for one user. The
    counter is not replaced, so a write during the listing is kept.
    """
    try:
        counter, listed = await read_storage_listing(user.id)
        await apply_storage_listing_delta(user.id, counter, listed)
    except Exception as exc:
        logger.warning("storage.recount_failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Could not list your stored files.") from exc
    fresh = await User.find_by_id_on_primary(user.id)
    return StorageUsageResponse.model_validate(await get_storage_usage_summary(fresh or user))


@router.get("/me/storage-usage/conversations", response_model=ConversationStorageResponse)
async def get_my_conversation_storage(
    limit: int = Query(50, ge=1, le=200),
    user: User = Depends(get_current_user),
) -> ConversationStorageResponse:
    """The conversations that hold the most stored bytes, largest first.

    For choosing what to delete with ``DELETE /conversations/{id}``. A
    conversation with no stored files is not listed: deleting it frees nothing.
    """
    try:
        found = await list_conversation_storage(user.id, limit)
    except Exception as exc:
        logger.warning("storage.conversations_failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Could not list your stored files.") from exc
    return ConversationStorageResponse.model_validate(found)


@router.get("/me/token-usage", response_model=TokenUsageResponse)
async def get_my_token_usage(user: User = Depends(get_current_user)) -> TokenUsageResponse:
    """Current user's token budget for the active rate-limit window (see ``TokenUsageResponse``)."""
    return TokenUsageResponse.model_validate(await get_token_usage_summary(user))


@router.patch("", response_model=UserPublic)
async def update_user(
    request: UpdateUserRequest, user: User = Depends(get_current_user)
) -> UserPublic:
    """
    Update the authenticated user's profile.

    The two names are always written. ``country`` and ``institution`` are
    written only when the body carries them, so a client that sends just the
    names leaves them untouched; an empty string or null clears one. Only these
    fields are ever written: a ``$set`` of the request body, never a
    full-document replace, so a concurrent token-budget update on the same row
    is never clobbered.

    The answer is the row as stored after the write, returned by the same
    atomic update on the primary, so every field reflects the database and not
    the auth row, which may have been read from a lagging secondary.

    Args:
        request (UpdateUserRequest): New names and, optionally, country and institution.
        user (User): Authenticated user injected by dependency.

    Returns:
        The public subset of the updated user's profile.

    Raises:
        HTTPException: 404 if the row is gone.
    """
    fields = request.model_dump(
        include={"first_name", "last_name"} | (request.model_fields_set & {"country", "institution"})
    )
    stored = await User.get_collection().find_one_and_update(
        {"_id": ObjectId(user.id)},
        {"$set": fields},
        return_document=ReturnDocument.AFTER,
    )
    if stored is None:
        raise HTTPException(status_code=404, detail="User not found")
    return to_user_public(User.from_dict(stored))


@router.post("/api-keys", response_model=CreateApiKeyResponse, status_code=201)
async def create_api_key(
    response: Response,
    request: CreateApiKeyRequest | None = Body(default=None),
    auth: AuthContext = Depends(get_auth_context),
) -> CreateApiKeyResponse:
    """
    Create a new opaque API key for programmatic access.

    The raw token is returned exactly once and never stored. Every field is
    optional; an omitted expiry falls back to ``API_KEY_DEFAULT_EXPIRES_IN_DAYS``.

    Args:
        request (CreateApiKeyRequest | None): Optional name and expiry.
        auth (AuthContext): Authenticated caller, key or session.

    Returns:
        Key metadata and the raw token (shown once).
    """
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return await api_keys.create_api_key(request, auth)


@router.get("/api-keys", response_model=list[ApiKeyItem])
async def list_api_keys(
    response: Response,
    include_revoked: bool = Query(default=False),
    auth: AuthContext = Depends(get_auth_context),
) -> list[ApiKeyItem]:
    """
    List the authenticated user's API keys, newest first.

    Revoked keys are hidden by default.

    Args:
        include_revoked (bool): Include revoked keys in the response.
        auth (AuthContext): Authenticated caller, key or session.

    Returns:
        Up to 200 key metadata rows (no raw tokens).
    """
    response.headers["X-API-Key-Limit"] = str(API_KEY_MAX_ACTIVE_PER_USER)
    return await api_keys.list_api_keys(auth, include_revoked=include_revoked)


_RANGE_DOC = (
    "Range: ``start`` and ``end`` (both, end exclusive, at most 366 days), else the "
    "last ``days`` (7 or 30), else the current budget period."
)


def _bad(detail: str) -> HTTPException:
    return HTTPException(status_code=422, detail=detail)


async def _usage_range(
    user: User, days: Optional[int], start: Optional[datetime], end: Optional[datetime]
) -> tuple[datetime, Optional[datetime], Optional[datetime]]:
    """``(since, until, period_end)``; see ``_RANGE_DOC``. Raises 422 on a bad range."""
    if start is not None or end is not None:
        if start is None or end is None:
            raise _bad("start and end go together")
        start, end = (
            value if value.tzinfo else value.replace(tzinfo=timezone.utc) for value in (start, end)
        )
        if end <= start:
            raise _bad("end must be after start")
        if end - start > MAX_RANGE:
            raise _bad("the range can be at most 366 days")
        return start, end, None
    if days is not None and days not in USAGE_RANGE_DAYS:
        raise _bad("days must be 7 or 30")
    budget = await get_token_usage_summary(user)
    since = usage_since(budget["period_start"], days)
    in_budget_period = days is None and budget["period_start"] is not None
    return since, None, budget["period_end"] if in_budget_period else None


def _check_choice(name: str, value: Optional[str], allowed: tuple[str, ...]) -> None:
    if value is not None and value not in allowed:
        raise _bad(f"{name} must be one of {', '.join(allowed)}")


def _time_zone(tz: str) -> str:
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError):
        raise _bad("tz must be an IANA time zone, such as Europe/Rome") from None
    return tz


@router.get("/api-keys/usage", response_model=ApiKeyUsageResponse)
async def get_api_key_usage(
    days: Optional[int] = Query(None, description="The last 7 or 30 days."),
    start: Optional[datetime] = Query(None, description="Start of a custom range."),
    end: Optional[datetime] = Query(None, description="End of a custom range, exclusive."),
    key_id: Optional[str] = Query(None, description="Only this key."),
    model: Optional[str] = Query(None, description="Only calls that used this model."),
    tz: str = Query("UTC", description="Time zone of the days in by_day."),
    user: User = Depends(get_current_user),
) -> ApiKeyUsageResponse:
    """
    Requests and tokens of the user's API keys in a range: per key and kind, per day, per model.

    The range: ``start`` and ``end`` (both, at most 366 days), else the last
    ``days`` (7 or 30), else the current budget period, where ``period_end`` is
    when it resets. An account without a budget period gets the last 30 days.
    ``key_id`` and ``model`` narrow every part; toolkit calls use no model, so
    a model filter leaves them out. ``by_model`` holds the provider's counts of
    each model call, ``models`` every model used in the range for the filter.
    Keys, days and models without calls are left out.

    Args:
        days (Optional[int]): 7 or 30 for the last days.
        start (Optional[datetime]): Start of a custom range.
        end (Optional[datetime]): End of a custom range, exclusive.
        key_id (Optional[str]): Only this key.
        model (Optional[str]): Only calls that used this model.
        tz (str): IANA time zone the days of ``by_day`` are counted in.
        user (User): Authenticated caller, key or session.

    Returns:
        The range, the totals per key and kind, per day and per model.
    """
    tz = _time_zone(tz)
    since, until, period_end = await _usage_range(user, days, start, end)
    flt = UsageFilter(user_id=user.id, since=since, until=until, key_id=key_id, model=model)
    usage, by_day, by_model, models = await asyncio.gather(
        get_usage_by_key(user, since, flt),
        get_usage_by_day(flt, tz),
        get_usage_by_model(flt),
        get_models(flt),
    )
    return ApiKeyUsageResponse(
        period_start=since,
        period_end=period_end,
        days=days if start is None else None,
        range_end=until,
        keys=[
            ApiKeyUsageItem(
                id=usage_key,
                requests=sum(count["requests"] for count in kinds.values()),
                tokens=sum(count["tokens"] for count in kinds.values()),
                by_kind=kinds,
            )
            for usage_key, kinds in usage.items()
        ],
        by_day=by_day,
        by_model=by_model,
        models=models,
    )


async def _log_filter(
    user: User,
    days: Optional[int],
    start: Optional[datetime],
    end: Optional[datetime],
    key_id: Optional[str],
    model: Optional[str],
    kind: Optional[str],
    outcome: Optional[str],
) -> UsageFilter:
    _check_choice("kind", kind, KINDS)
    _check_choice("outcome", outcome, OUTCOMES)
    since, until, _ = await _usage_range(user, days, start, end)
    return UsageFilter(
        user_id=user.id,
        since=since,
        until=until,
        key_id=key_id,
        model=model,
        kind=kind,
        outcome=outcome,
    )


@router.get("/api-keys/usage/log", response_model=ApiKeyUsageLogResponse)
async def get_api_key_usage_log(
    days: Optional[int] = Query(None, description="The last 7 or 30 days."),
    start: Optional[datetime] = Query(None, description="Start of a custom range."),
    end: Optional[datetime] = Query(None, description="End of a custom range, exclusive."),
    key_id: Optional[str] = Query(None, description="Only this key."),
    model: Optional[str] = Query(None, description="Only calls that used this model."),
    kind: Optional[str] = Query(None, description="Only this kind of call."),
    outcome: Optional[str] = Query(None, description="success or error."),
    before: Optional[str] = Query(None, description="next_before of the previous page."),
    limit: int = Query(50, ge=1, le=100),
    user: User = Depends(get_current_user),
) -> ApiKeyUsageLogResponse:
    """
    The calls made with the user's API keys, one by one, newest first.

    Same range and filters as ``GET /users/api-keys/usage``, plus ``kind``
    (models, chat, retrieve, toolkits, upload) and ``outcome`` (success or
    error; calls recorded before outcomes were have none and match neither).
    Paged: pass ``next_before`` as ``before`` for the next page.

    Args:
        days, start, end: The range, as for the usage totals.
        key_id (Optional[str]): Only this key.
        model (Optional[str]): Only calls that used this model.
        kind (Optional[str]): Only this kind of call.
        outcome (Optional[str]): success or error.
        before (Optional[str]): Cursor from the previous page.
        limit (int): Calls per page, 1 to 100.
        user (User): Authenticated caller, key or session.

    Returns:
        One page of calls and the cursor of the next.
    """
    flt = await _log_filter(user, days, start, end, key_id, model, kind, outcome)
    try:
        cursor = decode_cursor(before) if before else None
    except (ValueError, InvalidId):
        raise _bad("before is not a cursor from this endpoint") from None
    items, more = await get_log(flt, limit, cursor)
    return ApiKeyUsageLogResponse(
        items=items,
        next_before=encode_cursor(items[-1]) if more and items else None,
    )


_CSV_COLUMNS = (
    "time_utc",
    "key_id",
    "type",
    "detail",
    "tokens",
    "status_code",
    "outcome",
    "duration_ms",
)


@router.get("/api-keys/usage/log.csv")
async def export_api_key_usage_log(
    days: Optional[int] = Query(None, description="The last 7 or 30 days."),
    start: Optional[datetime] = Query(None, description="Start of a custom range."),
    end: Optional[datetime] = Query(None, description="End of a custom range, exclusive."),
    key_id: Optional[str] = Query(None, description="Only this key."),
    model: Optional[str] = Query(None, description="Only calls that used this model."),
    kind: Optional[str] = Query(None, description="Only this kind of call."),
    outcome: Optional[str] = Query(None, description="success or error."),
    user: User = Depends(get_current_user),
) -> Response:
    """
    The same calls as ``GET /users/api-keys/usage/log``, as a CSV file.

    At most the newest 10,000 calls; the ``X-Truncated: true`` header says more
    matched.

    Args:
        days, start, end, key_id, model, kind, outcome: As for the log.
        user (User): Authenticated caller, key or session.

    Returns:
        ``text/csv`` with one line per call.
    """
    flt = await _log_filter(user, days, start, end, key_id, model, kind, outcome)
    items, more = await get_log(flt, EXPORT_LIMIT)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(_CSV_COLUMNS)
    for item in items:
        writer.writerow(
            [
                item["timestamp"].astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                item["api_key_id"] or "",
                item["kind"],
                _csv_safe(item["detail"] or ""),
                item["tokens"],
                item["status_code"] if item["status_code"] is not None else "",
                item["outcome"] or "",
                item["latency_ms"] if item["latency_ms"] is not None else "",
            ]
        )
    return Response(
        content=out.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="api-key-usage.csv"',
            "X-Truncated": "true" if more else "false",
        },
    )


def _csv_safe(value: str) -> str:
    """A cell a spreadsheet would run as a formula starts with a quote instead."""
    return f"'{value}" if value[:1] in ("=", "+", "-", "@") else value


@router.delete("/api-keys/{key_id}", status_code=204)
async def revoke_api_key(
    key_id: str,
    auth: AuthContext = Depends(get_auth_context),
) -> None:
    """
    Revoke an API key immediately, cascading to every key it created.

    Idempotent: revoking an already-revoked key still answers 204. A missing
    id and a foreign id both answer the same 404, so the response is never an
    existence oracle for another user's key.

    Args:
        key_id (str): ID of the key to revoke.
        auth (AuthContext): Authenticated caller, key or session.

    Raises:
        HTTPException: 404 if the key does not exist or belongs to another user.
    """
    await api_keys.revoke_api_key(key_id, auth)
