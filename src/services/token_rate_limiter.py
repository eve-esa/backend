"""The model budget: money spent on model calls per plan period.

Each model call is priced from its provider ``usage`` (``model_prices``) and
charged where its ``llm_usage`` row is written, so every path that calls a
model is charged, including the system prompt, history, documents, tools,
subagents and summarization. The ``/v1`` gateway reserves an estimate before
the upstream call and settles it to the real cost after.

Spend lives in ``usage_periods``: one document per user and period, with
``spend_nano_usd``. A new period is a new document, so nothing is reset and
past periods stay as history. Lifetime spend is the sum of a user's periods.

Periods are computed, never stored on the user: they start at a fixed anchor
(``rate_limit_period_start`` for a user who had a token-budget period, else
the account's creation time) and last ``period_months`` of the user's plan.
Every request therefore agrees on the current period without a write.

The cap, ``limits.model_spend_usd`` on the user's plan row, is read live, so
an edit to the plan applies at once. Spend is counted for every plan; only a
plan with a cap, and the flag on, can refuse a request.

Users never see money: ``get_token_usage_summary`` and the 429 carry only
the plan, the ratio and the reset time.

The cap is soft: a turn that starts under it runs to the end, however much it
costs.
"""

from __future__ import annotations

import calendar
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import HTTPException
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from src.config import config
from src.database.models.usage_period import UsagePeriodDoc
from src.database.models.user import User
from src.services import plans as plans_service
from src.services.plans import Plan
from src.utils.helpers import str_token_counter

logger = logging.getLogger(__name__)

SPEND_FIELD = "spend_nano_usd"


def _rate_limit_settings() -> Dict[str, Any]:
    raw = config.get("token_rate_limit", default={})
    return raw if isinstance(raw, dict) else {}


def budget_enabled() -> bool:
    """``FEATURE_TOKEN_RATE_LIMIT``: whether a cap can refuse. Counting is always on."""
    return bool(_rate_limit_settings().get("enabled", False))


def _add_months(dt: datetime, months: int) -> datetime:
    month_index = (dt.month - 1) + months
    year = dt.year + (month_index // 12)
    month = (month_index % 12) + 1
    day = min(dt.day, calendar.monthrange(year, month)[1])
    return dt.replace(year=year, month=month, day=day)


def _to_utc_datetime(value: Any) -> Optional[datetime]:
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _cap_for(user: Any) -> Tuple[Optional[Plan], Optional[int]]:
    """``(plan, cap in nano-USD)``. The cap is ``None`` when nothing can refuse."""
    plan = plans_service.plan_for(user)
    if plan is None or not budget_enabled():
        return plan, None
    return plan, plan.model_spend_nano_usd


# ── Periods ─────────────────────────────────────────────────────────────────


def _anchor(user: Any, now: datetime) -> datetime:
    """Where the user's periods start counting from, in whole seconds.

    Whole seconds because MongoDB keeps milliseconds: a microsecond anchor
    would never match the ``period_start`` it was stored as.
    """
    anchor = (
        _to_utc_datetime(getattr(user, "rate_limit_period_start", None))
        or _to_utc_datetime(getattr(user, "timestamp", None))
        or now
    )
    return anchor.replace(microsecond=0)


def period_bounds(
    user: Any, plan: Optional[Plan], now: Optional[datetime] = None
) -> Tuple[datetime, datetime]:
    """``(start, end)`` of the user's period that contains *now*. End is exclusive."""
    now = _to_utc_datetime(now) or datetime.now(timezone.utc)
    months = max(int(plan.period_months if plan is not None else 1), 1)
    anchor = _anchor(user, now)
    # Floor division, so a time before the anchor gets the period before it.
    k = ((now.year - anchor.year) * 12 + (now.month - anchor.month)) // months
    start = _add_months(anchor, k * months)
    while start > now:
        k -= 1
        start = _add_months(anchor, k * months)
    end = _add_months(anchor, (k + 1) * months)
    while end <= now:
        k += 1
        start, end = end, _add_months(anchor, (k + 1) * months)
    return start, end


async def _inc_period(user_id: str, start: datetime, end: datetime, amount: int) -> None:
    """``$inc`` the period's spend, creating its document on first use.

    Two concurrent upserts of the same new period can both miss and both
    insert; the unique index refuses one, and its retry finds the document.
    """
    collection = UsagePeriodDoc.get_collection()
    for attempt in range(2):
        try:
            await collection.update_one(
                {"user_id": user_id, "period_start": start},
                {"$inc": {SPEND_FIELD: int(amount)}, "$setOnInsert": {"period_end": end}},
                upsert=True,
            )
            return
        except DuplicateKeyError:
            if attempt:
                raise


async def period_spend_nano_usd(user_id: str, start: datetime) -> int:
    doc = await UsagePeriodDoc.get_collection().find_one(
        {"user_id": user_id, "period_start": start}, projection={SPEND_FIELD: 1}
    )
    return int((doc or {}).get(SPEND_FIELD) or 0)


async def lifetime_spend_nano_usd(user_id: str) -> int:
    """Sum of the user's spend over every period."""
    rows = await UsagePeriodDoc.get_collection().aggregate(
        [
            {"$match": {"user_id": user_id}},
            {"$group": {"_id": None, "total": {"$sum": f"${SPEND_FIELD}"}}},
        ]
    ).to_list(length=1)
    return int(rows[0]["total"]) if rows else 0


def count_tokens_for_texts(*texts: str) -> int:
    """A tiktoken count of *texts*. Only the gateway uses it, for its estimate."""
    return sum(str_token_counter(text or "") for text in texts if text is not None)


@dataclass(frozen=True)
class TokenBudgetExceeded:
    """A plan whose period budget is used up: enough for the 429 body and Retry-After."""

    group: str
    reset_at: Optional[datetime]

    @property
    def message(self) -> str:
        detail = f"Usage limit reached for plan '{self.group}'."
        if self.reset_at is not None:
            detail += f" Resets at {self.reset_at.astimezone(timezone.utc).isoformat()}."
        return detail

    def retry_after_seconds(self, now: Optional[datetime] = None) -> Optional[int]:
        if self.reset_at is None:
            return None
        now = now or datetime.now(timezone.utc)
        return max(1, math.ceil((self.reset_at - now).total_seconds()))


def _retry_after_headers(exceeded: TokenBudgetExceeded) -> Optional[Dict[str, str]]:
    retry_after = exceeded.retry_after_seconds()
    return {"Retry-After": str(retry_after)} if retry_after is not None else None


def _exceeded(plan: Plan, reset_at: Any) -> TokenBudgetExceeded:
    return TokenBudgetExceeded(group=plan.plan_id, reset_at=_to_utc_datetime(reset_at))


async def check_token_budget(user: User) -> Optional[TokenBudgetExceeded]:
    """Say whether the user's spend in this period has reached their plan's cap. Reads only."""
    plan, cap = _cap_for(user)
    if plan is None or cap is None:
        return None
    start, end = period_bounds(user, plan)
    if await period_spend_nano_usd(user.id, start) < cap:
        return None
    return _exceeded(plan, end)


async def enforce_token_budget_or_raise(user: User) -> None:
    """429 with Retry-After when the budget is used up."""
    exceeded = await check_token_budget(user)
    if exceeded is None:
        return
    raise HTTPException(
        status_code=429,
        detail=exceeded.message,
        headers=_retry_after_headers(exceeded),
    )


async def enforce_turn_budget_or_raise(
    user: User, custom_model_id: Optional[str]
) -> None:
    """Budget check of an agentic turn.

    A turn on the user's own model is paid with their key, so the budget does
    not apply. Routes that ignore ``custom_model_id`` answer with an EVE model
    and must keep ``enforce_token_budget_or_raise``.
    """
    if custom_model_id:
        return
    await enforce_token_budget_or_raise(user)


_ANCHOR_FIELDS = {"rate_limit_period_start": 1, "timestamp": 1, "rate_limit_group": 1}


async def charge_spend(
    user_id: Optional[str], cost_nano_usd: int, at: Optional[datetime] = None
) -> None:
    """Add one call's cost to the user's period that contains *at* (default now).

    Reads the user's anchor and plan, then one atomic ``$inc`` on the period
    document. Never touches the user document.
    """
    if not user_id or cost_nano_usd <= 0:
        return
    try:
        oid = ObjectId(user_id)
    except (InvalidId, TypeError):
        return
    doc = await User.get_collection().find_one({"_id": oid}, projection=_ANCHOR_FIELDS)
    if doc is None:
        logger.warning("usage_spend.unknown_user user_id=%s", user_id)
        return
    owner = SimpleNamespace(**{k: doc.get(k) for k in _ANCHOR_FIELDS})
    start, end = period_bounds(owner, plans_service.plan_for(owner), at)
    await _inc_period(str(user_id), start, end, int(cost_nano_usd))


@dataclass(frozen=True)
class Reservation:
    """What ``reserve_token_budget`` claimed, and in which period, for the settle."""

    nano_usd: int = 0
    period_start: Optional[datetime] = None
    period_end: Optional[datetime] = None


async def reserve_token_budget(
    user: User, estimated_nano_usd: int
) -> Tuple[Optional[TokenBudgetExceeded], Reservation]:
    """Atomically claim ``estimated_nano_usd`` against the cap before a gateway call.

    A plain check then forward is check-then-act: every request of a
    concurrent batch could read the same stale spend and all be admitted.
    This folds the check and the claim into one conditional ``$inc`` on the
    period document: the filter only matches while it is still under the cap.

    Returns ``(None, reservation)`` with nothing claimed when no cap applies
    (the call is still charged at settle), ``(TokenBudgetExceeded,
    Reservation())`` when the cap is met, or ``(None, reservation)``. Either
    reservation names the period the call started in, so the settle lands
    there. The caller always settles afterwards with ``settle_reserved_tokens``.
    """
    plan, cap = _cap_for(user)
    start, end = period_bounds(user, plan)
    if cap is None:
        return None, Reservation(nano_usd=0, period_start=start, period_end=end)

    amount = max(int(estimated_nano_usd), 1)
    await _inc_period(user.id, start, end, 0)
    doc = await UsagePeriodDoc.get_collection().find_one_and_update(
        {"user_id": user.id, "period_start": start, SPEND_FIELD: {"$lt": cap}},
        {"$inc": {SPEND_FIELD: amount}},
        projection={SPEND_FIELD: 1},
        return_document=ReturnDocument.AFTER,
    )
    if doc is None:
        return _exceeded(plan, end), Reservation()
    return None, Reservation(nano_usd=amount, period_start=start, period_end=end)


async def settle_reserved_tokens(
    user: User, reservation: Reservation, actual_nano_usd: Optional[int]
) -> None:
    """Replace a reservation by the real cost, in one signed ``$inc``.

    ``actual_nano_usd`` is ``None`` on every no-charge path (an upstream
    error, a connection error): the reservation is refunded in full. The
    settle lands in the period the reservation was taken in, even when the
    call ended after it. With nothing reserved this is a plain charge.
    """
    actual = max(int(actual_nano_usd or 0), 0)
    reserved = max(int(reservation.nano_usd), 0)
    if reservation.period_start is None or reservation.period_end is None:
        if actual:
            await charge_spend(user.id, actual)
        return
    delta = actual - reserved
    if delta:
        await _inc_period(user.id, reservation.period_start, reservation.period_end, delta)


async def get_token_usage_summary(user: User) -> Dict[str, Any]:
    """The ``GET /users/me/token-usage`` payload: plan, ratios and period, no money."""
    plan, cap = _cap_for(user)
    plan_id = plan.plan_id if plan is not None else plans_service.plan_id_for(user)
    start, end = period_bounds(user, plan)

    summary: Dict[str, Any] = {
        "unlimited": cap is None,
        "rate_limit_group": plan_id,
        "used_ratio": None,
        "remaining_ratio": None,
        "period_start": start,
        "period_end": end,
    }
    if cap is not None:
        spent = await period_spend_nano_usd(user.id, start)
        used_ratio = min(max(spent / cap, 0.0), 1.0)
        summary["used_ratio"] = float(used_ratio)
        summary["remaining_ratio"] = float(1.0 - used_ratio)
    return summary
