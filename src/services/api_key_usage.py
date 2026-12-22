"""What each API key was used for: recorded per request, read as totals or a log.

``/v1`` and ``/mcp`` calls already have their own rows, with ``api_key_id``, in
``openai_usage`` and ``mcp_usage``. This module records the other calls a key can
make (chat, document search, uploads) in ``api_key_usage`` and reads all three:
totals per key, type and day, the calls one by one, and (from ``llm_usage``) the
tokens per model.

Only calls made with a key are recorded: a signed-in session writes nothing here.

An ``api_key_usage`` row: ``user_id``, ``api_key_id``, ``kind`` (chat, retrieve,
upload), ``billed_tokens``, ``timestamp``, then once the response is sent
``status_code``, ``outcome`` (success or error) and ``latency_ms``, and
``models``, the models the call used.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from bson import ObjectId
from pymongo import ReadPreference

from src.database.models.user import User
from src.database.mongo import get_collection

logger = logging.getLogger(__name__)

COLLECTION = "api_key_usage"
# Rate limit classes recorded here. ``proxy`` and ``mcp`` have their own collections.
RECORDED_KINDS = frozenset({"chat", "retrieve", "upload"})
# Accounts without a budget period (no policy) show this many days instead.
FALLBACK_WINDOW = timedelta(days=30)
# The ranges a client can ask for instead of the budget period.
USAGE_RANGE_DAYS = (7, 30)

# The key of the current request, and its usage row. A turn that goes on in a
# background task keeps both: asyncio copies the context when it starts the task.
_api_key_id: ContextVar[Optional[str]] = ContextVar("api_key_id", default=None)
_usage_row: ContextVar[Optional[ObjectId]] = ContextVar("api_key_usage_row", default=None)


@dataclass
class _CallFinish:
    """Shared by the middleware and the route: the row to complete once the response is sent.

    A mutable holder, because a value set in a dependency's context does not
    always reach the middleware's.
    """

    started: float = field(default_factory=time.monotonic)
    row: Optional[ObjectId] = None


_call_finish: ContextVar[Optional[_CallFinish]] = ContextVar("api_key_call_finish", default=None)
_pending: set = set()


def set_calling_key(api_key_id: Optional[str]) -> None:
    """Remember which key made this request; None for a signed-in session."""
    _api_key_id.set(api_key_id)
    _usage_row.set(None)


async def record_call(user_id: str, kind: str) -> None:
    """Add the row of one call made with a key. Never fails the request."""
    api_key_id = _api_key_id.get()
    if api_key_id is None or kind not in RECORDED_KINDS:
        return
    try:
        result = await get_collection(COLLECTION).insert_one(
            {
                "user_id": user_id,
                "api_key_id": api_key_id,
                "kind": kind,
                "billed_tokens": 0,
                "timestamp": datetime.now(timezone.utc),
            }
        )
        _usage_row.set(result.inserted_id)
        finish = _call_finish.get()
        if finish is not None:
            finish.row = result.inserted_id
    except Exception as exc:  # noqa: BLE001 - usage must never fail a request
        logger.warning("api_key_usage.record_failed type=%s", type(exc).__name__)


async def add_tokens(token_count: int) -> None:
    """Add charged tokens to the current call's row. Never fails the request."""
    row = _usage_row.get()
    if row is None or token_count <= 0:
        return
    try:
        await get_collection(COLLECTION).update_one(
            {"_id": row}, {"$inc": {"billed_tokens": int(token_count)}}
        )
    except Exception as exc:  # noqa: BLE001 - usage must never fail a request
        logger.warning("api_key_usage.tokens_failed type=%s", type(exc).__name__)


async def _add_model(row: ObjectId, model: str) -> None:
    try:
        await get_collection(COLLECTION).update_one({"_id": row}, {"$addToSet": {"models": model}})
    except Exception as exc:  # noqa: BLE001 - usage must never fail a request
        logger.warning("api_key_usage.model_failed type=%s", type(exc).__name__)


def note_model(model: Optional[str]) -> None:
    """Add a model the current call used to its row, in the background.

    Called by the ``llm_usage`` callback, inline in the model call's context,
    which holds the row of the request (or of the turn it started).
    """
    row = _usage_row.get()
    if row is None or not model:
        return
    try:
        task = asyncio.get_running_loop().create_task(_add_model(row, model))
    except RuntimeError:  # a synchronous call in a worker thread: no loop here
        return
    _pending.add(task)
    task.add_done_callback(_pending.discard)


class CallFinishMiddleware:
    """Pure ASGI: once the response of a key's call is sent, stamp its row.

    Writes ``status_code``, ``outcome`` and ``latency_ms`` on the row the route
    created. A streamed answer is timed to its last byte. A request that made no
    row (a session, or a route that records nothing) costs one ContextVar set.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        finish = _CallFinish()
        token = _call_finish.set(finish)
        status = {"code": 500}

        async def send_and_watch(message: dict) -> None:
            if message["type"] == "http.response.start":
                status["code"] = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_and_watch)
        finally:
            _call_finish.reset(token)
            if finish.row is not None:
                await _complete_row(finish, status["code"])


async def _complete_row(finish: _CallFinish, status_code: int) -> None:
    try:
        await get_collection(COLLECTION).update_one(
            {"_id": finish.row},
            {
                "$set": {
                    "status_code": status_code,
                    "outcome": "success" if status_code < 400 else "error",
                    "latency_ms": int((time.monotonic() - finish.started) * 1000),
                }
            },
        )
    except Exception as exc:  # noqa: BLE001 - usage must never fail a request
        logger.warning("api_key_usage.finish_failed type=%s", type(exc).__name__)


# ── reading ─────────────────────────────────────────────────────────────────

# The kinds a client can filter on, and where each is stored.
KINDS = ("models", "chat", "retrieve", "toolkits", "upload")
OUTCOMES = ("success", "error")
# The longest custom range.
MAX_RANGE = timedelta(days=366)
# Most rows one CSV export holds.
EXPORT_LIMIT = 10_000


@dataclass(frozen=True)
class _Source:
    collection: str
    kind: Any  # a fixed kind, or the row's field
    tokens: Any
    fixed_kind: Optional[str] = None


_SOURCES = (
    # Rows older than ``billed_tokens`` only have the upstream total.
    _Source(
        "openai_usage",
        {"$literal": "models"},
        {"$ifNull": ["$billed_tokens", {"$ifNull": ["$total_tokens", 0]}]},
        fixed_kind="models",
    ),
    _Source("mcp_usage", {"$literal": "toolkits"}, {"$literal": 0}, fixed_kind="toolkits"),
    _Source(COLLECTION, "$kind", {"$ifNull": ["$billed_tokens", 0]}),
)


@dataclass(frozen=True)
class UsageFilter:
    """Which calls to read: always the user's own, made with a key, in ``[since, until)``."""

    user_id: str
    since: datetime
    until: Optional[datetime] = None
    key_id: Optional[str] = None
    model: Optional[str] = None
    kind: Optional[str] = None
    outcome: Optional[str] = None


def usage_since(period_start: Optional[datetime], days: Optional[int]) -> datetime:
    """Start of the usage range: the last ``days`` days, else the budget period."""
    now = datetime.now(timezone.utc)
    if days is not None:
        return now - timedelta(days=days)
    return period_start or now - FALLBACK_WINDOW


def _primary(collection: str):
    # The primary: a client reads its usage right after a call.
    return get_collection(collection).with_options(read_preference=ReadPreference.PRIMARY)


def _match(source: _Source, flt: UsageFilter) -> Optional[dict]:
    """The source's filter, or None when no row of that source can match."""
    if flt.kind and source.fixed_kind and flt.kind != source.fixed_kind:
        return None
    if flt.model and source.collection == "mcp_usage":
        return None  # a toolkit call uses no model
    window: dict = {"$gte": flt.since}
    if flt.until is not None:
        window["$lt"] = flt.until
    match: dict = {
        "user_id": flt.user_id,
        "timestamp": window,
        "api_key_id": flt.key_id if flt.key_id else {"$ne": None},
    }
    if flt.kind and not source.fixed_kind:
        match["kind"] = flt.kind
    if flt.model:
        match["model" if source.collection == "openai_usage" else "models"] = flt.model
    if flt.outcome:
        match["outcome"] = flt.outcome
    return match


async def get_usage_by_key(
    user: User, since: datetime, flt: Optional[UsageFilter] = None
) -> dict[str, dict[str, dict[str, int]]]:
    """``{key id: {kind: {requests, tokens}}}`` for the user's own calls since ``since``."""
    flt = flt or UsageFilter(user_id=user.id, since=since)
    usage: dict[str, dict[str, dict[str, int]]] = {}
    for source in _SOURCES:
        match = _match(source, flt)
        if match is None:
            continue
        rows = await _primary(source.collection).aggregate(
            [
                {"$match": match},
                {
                    "$group": {
                        "_id": {"key": "$api_key_id", "kind": source.kind},
                        "requests": {"$sum": 1},
                        "tokens": {"$sum": source.tokens},
                    }
                },
            ]
        ).to_list(length=None)
        for row in rows:
            usage.setdefault(row["_id"]["key"], {})[row["_id"]["kind"]] = {
                "requests": int(row["requests"]),
                "tokens": int(row["tokens"] or 0),
            }
    return usage


async def get_usage_by_day(flt: UsageFilter, tz: str) -> list[dict]:
    """``[{date, requests, tokens}]``, days in the ``tz`` time zone, oldest first; empty days left out."""
    days: dict[str, dict[str, int]] = {}
    for source in _SOURCES:
        match = _match(source, flt)
        if match is None:
            continue
        rows = await _primary(source.collection).aggregate(
            [
                {"$match": match},
                {
                    "$group": {
                        "_id": {
                            "$dateToString": {
                                "format": "%Y-%m-%d",
                                "date": "$timestamp",
                                "timezone": tz,
                            }
                        },
                        "requests": {"$sum": 1},
                        "tokens": {"$sum": source.tokens},
                    }
                },
            ]
        ).to_list(length=None)
        for row in rows:
            day = days.setdefault(row["_id"], {"requests": 0, "tokens": 0})
            day["requests"] += int(row["requests"])
            day["tokens"] += int(row["tokens"] or 0)
    return [{"date": date, **days[date]} for date in sorted(days)]


def _llm_match(flt: UsageFilter) -> dict:
    window: dict = {"$gte": flt.since}
    if flt.until is not None:
        window["$lt"] = flt.until
    match: dict = {
        "user_id": flt.user_id,
        "timestamp": window,
        "api_key_id": flt.key_id if flt.key_id else {"$ne": None},
    }
    if flt.model:
        match["response.model"] = flt.model
    return match


async def get_usage_by_model(flt: UsageFilter) -> list[dict]:
    """``[{model, calls, input_tokens, output_tokens}]`` from ``llm_usage``, most calls first.

    The provider's own counts of every model call a key's request made: a chat
    turn can call the model several times. A call the provider sent no usage
    for counts as a call with 0 tokens.
    """
    rows = await _primary("llm_usage").aggregate(
        [
            {"$match": _llm_match(flt)},
            {
                "$group": {
                    "_id": "$response.model",
                    "calls": {"$sum": 1},
                    "input_tokens": {"$sum": {"$ifNull": ["$response.usage.prompt_tokens", 0]}},
                    "output_tokens": {
                        "$sum": {"$ifNull": ["$response.usage.completion_tokens", 0]}
                    },
                }
            },
            {"$sort": {"calls": -1, "_id": 1}},
        ]
    ).to_list(length=None)
    return [
        {
            "model": row["_id"] or "unknown",
            "calls": int(row["calls"]),
            "input_tokens": int(row["input_tokens"]),
            "output_tokens": int(row["output_tokens"]),
        }
        for row in rows
    ]


async def get_models(flt: UsageFilter) -> list[str]:
    """Every model the user's keys used in the range, for the model filter."""
    base = UsageFilter(user_id=flt.user_id, since=flt.since, until=flt.until, key_id=flt.key_id)
    seen = set(await _primary("llm_usage").distinct("response.model", _llm_match(base)))
    openai = _match(_SOURCES[0], base)
    if openai is not None:
        seen |= set(await _primary("openai_usage").distinct("model", openai))
    return sorted(model for model in seen if model)


def _log_item(source: _Source, row: dict) -> dict:
    if source.collection == "openai_usage":
        kind, detail = "models", row.get("model")
        tokens = row.get("billed_tokens")
        if tokens is None:
            tokens = row.get("total_tokens") or 0
    elif source.collection == "mcp_usage":
        kind = "toolkits"
        detail = "/".join(part for part in (row.get("server_name"), row.get("tool_name")) if part)
        tokens = 0
    else:
        kind, detail = row.get("kind"), ", ".join(row.get("models") or [])
        tokens = row.get("billed_tokens") or 0
    # /v1 and toolkit rows store the duration with decimals.
    latency = row.get("latency_ms")
    timestamp = row["timestamp"]
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return {
        "id": str(row["_id"]),
        "timestamp": timestamp,
        "api_key_id": row.get("api_key_id"),
        "kind": kind,
        "detail": detail or None,
        "tokens": int(tokens),
        "status_code": row.get("status_code"),
        "outcome": row.get("outcome"),
        "latency_ms": round(latency) if isinstance(latency, (int, float)) else None,
    }


def encode_cursor(item: dict) -> str:
    return f"{item['timestamp'].isoformat()}|{item['id']}"


def decode_cursor(cursor: str) -> tuple[datetime, ObjectId]:
    """Raises ValueError on a cursor this module did not make."""
    stamp, _, oid = cursor.partition("|")
    when = datetime.fromisoformat(stamp)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when, ObjectId(oid)


async def get_log(
    flt: UsageFilter, limit: int, before: Optional[tuple[datetime, ObjectId]] = None
) -> tuple[list[dict], bool]:
    """The calls one by one, newest first, and whether more follow.

    Paged by ``(timestamp, _id)``: ObjectIds are unique across collections, so
    calls with the same timestamp keep one order and none is skipped.
    """
    items: list[dict] = []
    for source in _SOURCES:
        match = _match(source, flt)
        if match is None:
            continue
        if before is not None:
            stamp, oid = before
            match = {
                "$and": [
                    match,
                    {"$or": [{"timestamp": {"$lt": stamp}}, {"timestamp": stamp, "_id": {"$lt": oid}}]},
                ]
            }
        rows = (
            await _primary(source.collection)
            .find(match)
            .sort([("timestamp", -1), ("_id", -1)])
            .limit(limit + 1)
            .to_list(length=limit + 1)
        )
        items.extend(_log_item(source, row) for row in rows)
    items.sort(key=lambda item: (item["timestamp"], ObjectId(item["id"])), reverse=True)
    return items[:limit], len(items) > limit
