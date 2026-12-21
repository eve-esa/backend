"""What each API key was used for: recorded per request, read per budget period.

``/v1`` and ``/mcp`` calls already have their own rows, with ``api_key_id``, in
``openai_usage`` and ``mcp_usage``. This module records the other calls a key can
make (chat, document search, uploads) in ``api_key_usage`` and sums all three.

Only calls made with a key are recorded: a signed-in session writes nothing here.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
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

# The key of the current request, and its usage row. A turn that goes on in a
# background task keeps both: asyncio copies the context when it starts the task.
_api_key_id: ContextVar[Optional[str]] = ContextVar("api_key_id", default=None)
_usage_row: ContextVar[Optional[ObjectId]] = ContextVar("api_key_usage_row", default=None)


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


async def _sum_by_key(
    collection: str, user_id: str, since: datetime, kind: Any, tokens: Any
) -> list[dict]:
    # The primary: a client reads its usage right after a call.
    source = get_collection(collection).with_options(read_preference=ReadPreference.PRIMARY)
    return await source.aggregate(
        [
            {
                "$match": {
                    "user_id": user_id,
                    "timestamp": {"$gte": since},
                    "api_key_id": {"$ne": None},
                }
            },
            {
                "$group": {
                    "_id": {"key": "$api_key_id", "kind": kind},
                    "requests": {"$sum": 1},
                    "tokens": {"$sum": tokens},
                }
            },
        ]
    ).to_list(length=None)


async def get_usage_by_key(
    user: User, period_start: Optional[datetime]
) -> tuple[datetime, dict[str, dict[str, dict[str, int]]]]:
    """``(since, {key id: {kind: {requests, tokens}}})`` for the user's own calls."""
    since = period_start or datetime.now(timezone.utc) - FALLBACK_WINDOW
    rows = [
        # Rows older than ``billed_tokens`` only have the upstream total.
        *await _sum_by_key(
            "openai_usage",
            user.id,
            since,
            {"$literal": "models"},
            {"$ifNull": ["$billed_tokens", {"$ifNull": ["$total_tokens", 0]}]},
        ),
        *await _sum_by_key("mcp_usage", user.id, since, {"$literal": "toolkits"}, {"$literal": 0}),
        *await _sum_by_key(COLLECTION, user.id, since, "$kind", "$billed_tokens"),
    ]
    usage: dict[str, dict[str, dict[str, int]]] = {}
    for row in rows:
        usage.setdefault(row["_id"]["key"], {})[row["_id"]["kind"]] = {
            "requests": int(row["requests"]),
            "tokens": int(row["tokens"] or 0),
        }
    return since, usage
