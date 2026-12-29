"""``src.services.token_rate_limiter`` in isolation: periods and the spend in ``usage_periods``.

``test_openai_proxy_budget.py`` covers the same mechanics through the real
``/v1`` dispatcher; this file is about the service functions directly, where
it is cheap to run many concurrent calls and to patch ``User.save`` to prove
nothing here ever rewrites the user document.

The cap is 100 nano-USD (``spend_usd=1e-7``) throughout.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from bson import ObjectId
from fastapi import HTTPException

from src.database.models.usage_period import UsagePeriodDoc
from src.database.models.user import User
from src.services.token_rate_limiter import (
    Reservation,
    TokenBudgetExceeded,
    _add_months,
    charge_spend,
    check_token_budget,
    enforce_token_budget_or_raise,
    get_token_usage_summary,
    period_bounds,
    reserve_token_budget,
    settle_reserved_tokens,
)
from tests.utils.cleaner import cleanup_models
from tests.utils.plans import plan, seed_spend, stored_spend, use_plans
from tests.utils.utils import create_test_user_and_token


@pytest.fixture
def pinned_budget(monkeypatch):
    use_plans(
        monkeypatch,
        plan("free", spend_usd=1e-7, is_default=True),
        plan("unlimited"),
    )


@pytest.fixture
async def user():
    user, _ = await create_test_user_and_token()
    yield user
    await cleanup_models([user])


# ── Atomic charge ────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_parallel_charges_end_at_the_exact_total(pinned_budget, user):
    """Ten concurrent charges of 7 land as 70 in the period and in the lifetime total."""
    await seed_spend(user, spent_nano_usd=0)

    await asyncio.gather(*(charge_spend(user.id, 7) for _ in range(10)))

    assert await stored_spend(user) == (70, 70)


@pytest.mark.asyncio
async def test_parallel_first_charges_open_one_period(pinned_budget, user):
    """No period document yet: ten concurrent charges still end in one document of 70."""
    await asyncio.gather(*(charge_spend(user.id, 7) for _ in range(10)))

    docs = await UsagePeriodDoc.get_collection().find({"user_id": user.id}).to_list(None)
    assert [d["spend_nano_usd"] for d in docs] == [70]


@pytest.mark.asyncio
async def test_a_charge_never_writes_the_user_document(pinned_budget, user):
    before = await User.get_collection().find_one({"_id": ObjectId(user.id)})
    await charge_spend(user.id, 10)
    after = await User.get_collection().find_one({"_id": ObjectId(user.id)})
    assert before == after


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id, cost", [(None, 5), ("not-an-id", 5), ("ok", 0), ("ok", -3)])
async def test_a_charge_with_no_user_or_no_cost_writes_nothing(pinned_budget, user, user_id, cost):
    await seed_spend(user, spent_nano_usd=0)
    await charge_spend(user.id if user_id == "ok" else user_id, cost)
    assert await stored_spend(user) == (0, 0)


# ── Periods ──────────────────────────────────────────────────────────────────────


@pytest.mark.no_db
def test_periods_count_from_the_anchor_and_clamp_short_months():
    """An anchor on the 31st: February's period starts on the 28th, March's on the 31st."""
    owner = SimpleNamespace(rate_limit_period_start=datetime(2026, 1, 31, 9, 30, tzinfo=timezone.utc))
    start, end = period_bounds(owner, None, datetime(2026, 3, 15, tzinfo=timezone.utc))
    assert start == datetime(2026, 2, 28, 9, 30, tzinfo=timezone.utc)
    assert end == datetime(2026, 3, 31, 9, 30, tzinfo=timezone.utc)


@pytest.mark.no_db
def test_without_a_legacy_period_the_account_creation_is_the_anchor():
    created = datetime(2026, 5, 10, 8, 0, 0, 123456, tzinfo=timezone.utc)
    owner = SimpleNamespace(rate_limit_period_start=None, timestamp=created)
    start, end = period_bounds(owner, None, datetime(2026, 7, 1, tzinfo=timezone.utc))
    assert start == datetime(2026, 6, 10, 8, 0, tzinfo=timezone.utc)  # whole seconds
    assert end == datetime(2026, 7, 10, 8, 0, tzinfo=timezone.utc)


@pytest.mark.no_db
def test_the_period_length_comes_from_the_plan():
    owner = SimpleNamespace(rate_limit_period_start=datetime(2026, 1, 1, tzinfo=timezone.utc))
    start, end = period_bounds(
        owner, plan("free", period_months=3), datetime(2026, 5, 2, tzinfo=timezone.utc)
    )
    assert (start, end) == (
        datetime(2026, 4, 1, tzinfo=timezone.utc),
        datetime(2026, 7, 1, tzinfo=timezone.utc),
    )


@pytest.mark.asyncio
async def test_a_new_period_starts_empty_and_keeps_the_last_one(pinned_budget, user):
    """Last period spent 999. This period starts at 0; the lifetime keeps both."""
    await seed_spend(user, spent_nano_usd=0, total_nano_usd=999)

    await asyncio.gather(*(charge_spend(user.id, 4) for _ in range(5)))

    assert await stored_spend(user) == (20, 1019)
    assert await check_token_budget(user) is None


@pytest.mark.asyncio
async def test_a_charge_lands_in_the_period_of_its_call(pinned_budget, user):
    await seed_spend(user, spent_nano_usd=0)
    start, end = period_bounds(user, None)
    await charge_spend(user.id, 9, at=start - timedelta(days=1))

    assert await stored_spend(user) == (0, 9)
    earlier = await UsagePeriodDoc.get_collection().find_one(
        {"user_id": user.id, "period_start": _add_months(start, -1)}
    )
    assert earlier["spend_nano_usd"] == 9


# ── check_token_budget / TokenBudgetExceeded ────────────────────────────────────


@pytest.mark.no_db
def test_the_refusal_names_the_plan_and_the_reset_but_no_money():
    reset_at = datetime.now(timezone.utc) + timedelta(seconds=30)
    exceeded = TokenBudgetExceeded(group="free", reset_at=reset_at)

    assert exceeded.message.startswith("Usage limit reached for plan 'free'. Resets at ")
    assert "$" not in exceeded.message and "USD" not in exceeded.message
    retry_after = exceeded.retry_after_seconds()
    assert retry_after is not None and 1 <= retry_after <= 30


@pytest.mark.no_db
def test_the_refusal_without_reset_at_omits_retry_after():
    exceeded = TokenBudgetExceeded(group="free", reset_at=None)
    assert "Resets at" not in exceeded.message
    assert exceeded.retry_after_seconds() is None


@pytest.mark.asyncio
async def test_check_returns_none_under_the_cap(pinned_budget, user):
    await seed_spend(user, spent_nano_usd=50)
    assert await check_token_budget(user) is None


@pytest.mark.asyncio
async def test_check_reports_the_plan_at_the_cap(pinned_budget, user):
    await seed_spend(user, spent_nano_usd=100)
    exceeded = await check_token_budget(user)
    assert exceeded is not None
    assert exceeded.group == "free"
    assert exceeded.reset_at is not None


@pytest.mark.asyncio
async def test_a_plan_without_a_spend_limit_is_never_refused(monkeypatch, user):
    use_plans(monkeypatch, plan("free", storage_gb=1, is_default=True))
    await seed_spend(user, spent_nano_usd=10**12)
    assert await check_token_budget(user) is None


@pytest.mark.asyncio
async def test_the_flag_off_refuses_nothing(monkeypatch, user):
    use_plans(monkeypatch, plan("free", spend_usd=1e-7, is_default=True), enabled=False)
    await seed_spend(user, spent_nano_usd=10**6)
    assert await check_token_budget(user) is None
    summary = await get_token_usage_summary(user)
    assert summary["unlimited"] is True


@pytest.mark.asyncio
async def test_an_unknown_plan_id_uses_the_default_row(monkeypatch, user):
    use_plans(monkeypatch, plan("starter", spend_usd=1e-7, is_default=True))
    user.rate_limit_group = "gold"  # no such row
    await seed_spend(user, spent_nano_usd=100)
    exceeded = await check_token_budget(user)
    assert exceeded is not None and exceeded.group == "starter"


@pytest.mark.asyncio
async def test_a_new_row_is_picked_up_for_a_user_on_that_plan(monkeypatch, user):
    """Plans are data: a user on ``gold`` gets gold's cap once the row exists."""
    use_plans(
        monkeypatch,
        plan("free", spend_usd=1e-7, is_default=True),
        plan("gold", spend_usd=1e-6),
    )
    user.rate_limit_group = "gold"
    await seed_spend(user, spent_nano_usd=500)
    assert await check_token_budget(user) is None
    await seed_spend(user, spent_nano_usd=1000)
    assert (await check_token_budget(user)).group == "gold"


# ── enforce_token_budget_or_raise ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_enforce_raises_429_with_retry_after(pinned_budget, user):
    await seed_spend(user, spent_nano_usd=100)

    with pytest.raises(HTTPException) as exc_info:
        await enforce_token_budget_or_raise(user)

    exc = exc_info.value
    assert exc.status_code == 429
    assert exc.detail.startswith("Usage limit reached for plan 'free'.")
    assert int(exc.headers["Retry-After"]) >= 1


@pytest.mark.asyncio
async def test_enforce_does_not_raise_under_the_cap(pinned_budget, user):
    await seed_spend(user, spent_nano_usd=0)
    await enforce_token_budget_or_raise(user)  # must not raise


# ── Reserve and settle (the gateway) ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_settle_replaces_the_reservation_by_the_real_cost(pinned_budget, user):
    await seed_spend(user, spent_nano_usd=10, total_nano_usd=10)
    exceeded, reserved = await reserve_token_budget(user, 30)
    assert exceeded is None and reserved.nano_usd == 30
    assert await stored_spend(user) == (40, 40)

    await settle_reserved_tokens(user, reserved, 12)
    assert await stored_spend(user) == (22, 22)


@pytest.mark.asyncio
async def test_settle_with_no_charge_refunds_the_reservation(pinned_budget, user):
    await seed_spend(user, spent_nano_usd=0)
    _, reserved = await reserve_token_budget(user, 30)
    await settle_reserved_tokens(user, reserved, None)
    assert await stored_spend(user) == (0, 0)


@pytest.mark.asyncio
async def test_with_no_cap_nothing_is_reserved_and_settle_still_charges(monkeypatch, user):
    use_plans(monkeypatch, plan("free", is_default=True))
    await seed_spend(user, spent_nano_usd=0)
    exceeded, reserved = await reserve_token_budget(user, 30)
    assert exceeded is None and reserved.nano_usd == 0 and reserved.period_start is not None
    assert await stored_spend(user) == (0, 0)
    await settle_reserved_tokens(user, reserved, 12)
    assert await stored_spend(user) == (12, 12)


@pytest.mark.asyncio
async def test_settle_without_a_reservation_charges_now(pinned_budget, user):
    await seed_spend(user, spent_nano_usd=0)
    await settle_reserved_tokens(user, Reservation(), 12)
    assert await stored_spend(user) == (12, 12)


@pytest.mark.asyncio
async def test_settle_lands_in_the_period_the_reservation_was_taken_in(pinned_budget, user):
    """A call that ends after its period ended still settles against that period."""
    await seed_spend(user, spent_nano_usd=0)
    start, _ = period_bounds(user, None)
    old_start = _add_months(start, -1)
    await UsagePeriodDoc.get_collection().insert_one(
        {"user_id": user.id, "period_start": old_start, "period_end": start, "spend_nano_usd": 30}
    )

    await settle_reserved_tokens(user, Reservation(30, old_start, start), 12)

    old = await UsagePeriodDoc.get_collection().find_one(
        {"user_id": user.id, "period_start": old_start}
    )
    assert old["spend_nano_usd"] == 12
    assert await stored_spend(user) == (0, 12)


@pytest.mark.asyncio
async def test_reserve_refuses_at_the_cap(pinned_budget, user):
    await seed_spend(user, spent_nano_usd=100)
    exceeded, reserved = await reserve_token_budget(user, 5)
    assert reserved == Reservation() and exceeded is not None and exceeded.group == "free"


# ── Unlimited plan ──────────────────────────────────────────────────────────────


async def _make_unlimited(user: User) -> None:
    await User.get_collection().update_one(
        {"_id": ObjectId(user.id)}, {"$set": {"rate_limit_group": "unlimited"}}
    )
    user.rate_limit_group = "unlimited"


@pytest.mark.asyncio
async def test_unlimited_plan_is_never_refused_and_still_counts(pinned_budget, user):
    await _make_unlimited(user)
    await seed_spend(user, spent_nano_usd=10_000)

    assert await check_token_budget(user) is None
    await enforce_token_budget_or_raise(user)  # must not raise
    exceeded, reserved = await reserve_token_budget(user, 500)
    assert exceeded is None and reserved.nano_usd == 0
    await charge_spend(user.id, 25)
    assert (await stored_spend(user))[0] == 10_025


# ── The usage summary: ratios only ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_summary_shows_the_ratio_and_no_money(pinned_budget, user):
    await seed_spend(user, spent_nano_usd=40)

    summary = await get_token_usage_summary(user)

    assert summary["unlimited"] is False
    assert summary["rate_limit_group"] == "free"
    assert summary["used_ratio"] == pytest.approx(0.4)
    assert summary["remaining_ratio"] == pytest.approx(0.6)
    assert summary["period_end"] is not None
    assert not {"used_tokens", "max_tokens", "remaining_tokens"} & summary.keys()


@pytest.mark.asyncio
async def test_the_summary_caps_the_ratio_at_one(pinned_budget, user):
    await seed_spend(user, spent_nano_usd=250)
    summary = await get_token_usage_summary(user)
    assert (summary["used_ratio"], summary["remaining_ratio"]) == (1.0, 0.0)


@pytest.mark.asyncio
async def test_unlimited_plan_usage_summary(pinned_budget, user):
    await _make_unlimited(user)
    await seed_spend(user, spent_nano_usd=10_000)

    summary = await get_token_usage_summary(user)

    assert summary["unlimited"] is True
    assert summary["rate_limit_group"] == "unlimited"
    assert summary["used_ratio"] is None


# ── No save() on the hot path ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_no_save_on_the_hot_path(monkeypatch, pinned_budget, user):
    """``User.save`` patched to raise: a check and a charge still work."""

    async def _raise_save(self):
        raise AssertionError("save() must not be called on the hot path")

    monkeypatch.setattr(User, "save", _raise_save)

    await enforce_token_budget_or_raise(user)  # no period document yet, under budget
    await charge_spend(user.id, 5)

    assert (await stored_spend(user))[0] == 5
