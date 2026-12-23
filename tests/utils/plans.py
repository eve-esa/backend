"""Pin the plans and model prices a test runs against.

Both live in module caches (``plans._plans``, ``model_prices._prices``);
``monkeypatch`` restores them after the test.
"""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

from bson import ObjectId

from src.database.models.user import User
from src.services import model_prices, plans
from src.services.model_prices import Prices
from src.services.plans import Plan

# Mistral Small 3.2 on OpenRouter, the price of ``main``: 75 nano-USD per input token.
SMALL_PRICES = Prices(
    input=Decimal("0.000000075"),
    output=Decimal("0.0000002"),
    cached_input=Decimal("0.0000000075"),
)
USD = 10**9  # nano-USD per USD


def plan(
    plan_id: str = "free",
    *,
    spend_usd: Optional[float] = None,
    storage_gb: Optional[float] = None,
    period_months: int = 1,
    is_default: bool = False,
) -> Plan:
    limits = {}
    if spend_usd is not None:
        limits["model_spend_usd"] = spend_usd
    if storage_gb is not None:
        limits["storage_gb"] = storage_gb
    return Plan(
        plan_id=plan_id,
        display_name=plan_id,
        period_months=period_months,
        is_default=is_default,
        limits=limits,
    )


def use_plans(monkeypatch, *rows: Plan, enabled: bool = True) -> None:
    """Make *rows* the only plans, and turn the budget flag on or off."""
    monkeypatch.setattr(plans, "_plans", {row.plan_id: row for row in rows})
    monkeypatch.setattr(
        "src.services.token_rate_limiter._rate_limit_settings",
        lambda: {"enabled": enabled},
    )


def use_prices(monkeypatch, **by_endpoint: Prices) -> None:
    """Make *by_endpoint* the only prices, keyed by ``llm_type``."""
    monkeypatch.setattr(model_prices, "_prices", dict(by_endpoint))


async def seed_spend(user: User, *, spent_nano_usd: int, total_nano_usd: int = 0) -> None:
    """Give *user* a period that started a minute ago and has spent *spent_nano_usd*.

    ``total_nano_usd`` above that goes into an earlier period, so the lifetime
    spend is ``max(total, spent)``.
    """
    from src.database.models.usage_period import UsagePeriodDoc
    from src.services.token_rate_limiter import _add_months, period_bounds

    anchor = (datetime.now(timezone.utc) - timedelta(minutes=1)).replace(microsecond=0)
    await User.get_collection().update_one(
        {"_id": ObjectId(user.id)}, {"$set": {"rate_limit_period_start": anchor}}
    )
    user.rate_limit_period_start = anchor
    start, end = period_bounds(user, None)
    periods = UsagePeriodDoc.get_collection()
    await periods.delete_many({"user_id": user.id})
    await periods.insert_one(
        {"user_id": user.id, "period_start": start, "period_end": end, "spend_nano_usd": spent_nano_usd}
    )
    if total_nano_usd > spent_nano_usd:
        await periods.insert_one(
            {
                "user_id": user.id,
                "period_start": _add_months(start, -1),
                "period_end": start,
                "spend_nano_usd": total_nano_usd - spent_nano_usd,
            }
        )


async def stored_spend(user: User) -> tuple[int, int]:
    """``(current period, lifetime)`` spend as stored."""
    from src.services.token_rate_limiter import (
        lifetime_spend_nano_usd,
        period_bounds,
        period_spend_nano_usd,
    )

    doc = await User.get_collection().find_one({"_id": ObjectId(user.id)})
    owner = User.from_dict(doc)
    start, _ = period_bounds(owner, None)
    return (
        await period_spend_nano_usd(user.id, start),
        await lifetime_spend_nano_usd(user.id),
    )
