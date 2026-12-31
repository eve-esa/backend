"""``python -m src.commands.backfill_usage_spend``: price old rows, rebuild the periods."""

from datetime import datetime, timedelta, timezone

import pytest

from src.commands.backfill_usage_spend import backfill_usage_spend
from src.database.mongo import get_collection
from tests.utils.cleaner import cleanup_models
from tests.utils.plans import SMALL_PRICES, plan, seed_spend, stored_spend, use_plans, use_prices
from tests.utils.utils import create_test_user_and_token


@pytest.fixture
async def user(monkeypatch):
    use_plans(monkeypatch, plan("free", spend_usd=1, is_default=True))
    use_prices(monkeypatch, fallback=SMALL_PRICES)

    async def _keep_prices():  # the command reloads from Mongo; keep the test's prices
        return None

    monkeypatch.setattr("src.services.model_prices.load_prices", _keep_prices)
    monkeypatch.setattr("src.services.plans.load_plans", _keep_prices)
    user, _ = await create_test_user_and_token()
    await seed_spend(user, spent_nano_usd=0)
    yield user
    await get_collection("llm_usage").delete_many({"user_id": user.id})
    await cleanup_models([user])


def _row(user_id, cost=None, *, at=None):
    row = {
        "user_id": user_id,
        "timestamp": at or datetime.now(timezone.utc),
        "endpoint": "fallback",
        "purpose": "agent_step",
        "status": "ok",
        "response": {"usage": {"prompt_tokens": 1000, "completion_tokens": 100}},
    }
    if cost is not None:
        row["cost_nano_usd"] = cost
    return row


UNPRICED_COST = 1000 * 75 + 100 * 200  # SMALL_PRICES, in nano-USD per token


@pytest.mark.asyncio
async def test_dry_run_writes_nothing_then_apply_prices_and_charges_once(user):
    rows = get_collection("llm_usage")
    # 500 was charged live (it has a cost); the other row predates the budget.
    await rows.insert_many([_row(user.id, 500), _row(user.id)])

    assert await backfill_usage_spend(apply=False) == 1
    assert await rows.count_documents({"user_id": user.id, "cost_nano_usd": {"$exists": False}}) == 1
    assert await stored_spend(user) == (0, 0)

    assert await backfill_usage_spend(apply=True) == 0
    priced = await rows.find_one({"user_id": user.id, "cost_estimated": True})
    assert priced["cost_nano_usd"] == UNPRICED_COST
    assert await stored_spend(user) == (UNPRICED_COST, UNPRICED_COST)

    assert await backfill_usage_spend(apply=False) == 0
    await backfill_usage_spend(apply=True)  # a second run charges nothing again
    assert await stored_spend(user) == (UNPRICED_COST, UNPRICED_COST)


@pytest.mark.asyncio
async def test_a_live_charge_already_in_the_period_is_kept(user):
    await seed_spend(user, spent_nano_usd=40)
    await get_collection("llm_usage").insert_one(_row(user.id))

    await backfill_usage_spend(apply=True)

    assert await stored_spend(user) == (40 + UNPRICED_COST, 40 + UNPRICED_COST)


@pytest.mark.asyncio
async def test_rows_of_an_earlier_period_go_to_that_period(user):
    await get_collection("llm_usage").insert_many(
        [_row(user.id), _row(user.id, at=datetime.now(timezone.utc) - timedelta(days=40))]
    )

    await backfill_usage_spend(apply=True)

    assert await stored_spend(user) == (UNPRICED_COST, 2 * UNPRICED_COST)


@pytest.mark.asyncio
async def test_a_row_without_a_user_is_priced_but_charged_to_no_one(user):
    rows = get_collection("llm_usage")
    row = _row(None)
    row["marker"] = user.id
    await rows.insert_one(row)
    try:
        await backfill_usage_spend(apply=True)
        stored = await rows.find_one({"marker": user.id})
        assert stored["cost_nano_usd"] == UNPRICED_COST
        assert await stored_spend(user) == (0, 0)
    finally:
        await rows.delete_many({"marker": user.id})
