"""Charge the llm_usage rows written before the money budget existed.

The money budget (src/services/token_rate_limiter.py) keeps each user's spend
in ``usage_periods`` and adds each model call's cost there as its
``llm_usage`` row is written. Every row written by this release carries
``cost_nano_usd``, so a row without it was written before (backend #452
onwards) and was never charged. For each such row this:

1. prices it from its ``response.usage`` at the prices stored now on
   ``catalog_platform_models`` (OpenRouter keeps no price history), and sets
   ``cost_nano_usd`` with ``cost_estimated: true``;
2. adds that cost to the user's ``usage_periods`` document for the period the
   call was made in.

    python -m src.commands.backfill_usage_spend [--apply]

Defaults to a dry run that prints the totals and one line per user and
period: user id, period start, nano-USD to add (1e-9 USD). No email or other
personal data. ``--apply`` writes.

Step 1 is a conditional update on "no ``cost_nano_usd`` yet", and step 2 runs
only when that update won, so a row is charged once however many runs overlap
or repeat. Periods are only ever added to, never set, so a charge the live
path makes during the run is kept. A crash between the two steps leaves that
one call uncharged, never charged twice. Rows still written by an old worker
during a rolling deploy are picked up by a later run.

Spend before ``llm_usage`` existed is unknown and stays out. Run it after the
backend has started once with this release: that fills the prices on the
catalog rows and loads the plans.
"""

import argparse
import asyncio
import logging
import sys
from collections import defaultdict
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

from bson import ObjectId
from bson.errors import InvalidId

from src.config import configure_logging
from src.database.models.user import User
from src.database.mongo import async_mongo_manager, get_collection
from src.services import model_prices
from src.services import plans as plans_service
from src.services.token_rate_limiter import _inc_period, _to_utc_datetime, period_bounds

configure_logging()
logger = logging.getLogger(__name__)

_ANCHOR_FIELDS = {"rate_limit_period_start": 1, "timestamp": 1, "rate_limit_group": 1}

PeriodKey = Tuple[str, datetime]


async def _owner(user_id: str) -> Any:
    try:
        oid = ObjectId(user_id)
    except (InvalidId, TypeError):
        return None
    doc = await User.get_collection().find_one({"_id": oid}, projection=_ANCHOR_FIELDS)
    return SimpleNamespace(**{k: doc.get(k) for k in _ANCHOR_FIELDS}) if doc else None


async def backfill_usage_spend(apply: bool = False) -> int:
    """Price and charge every row without a cost. Returns the rows left to do."""
    # Reuse an already-open connection (the test suite's isolated database).
    if async_mongo_manager.database is None:
        await async_mongo_manager.connect(ensure_indexes=apply)
    await model_prices.load_prices()
    await plans_service.load_plans()

    rows = get_collection("llm_usage")
    owners: Dict[str, Any] = {}
    to_add: Dict[PeriodKey, int] = defaultdict(int)
    pending = priced = charged = 0
    total = 0
    cursor = rows.find(
        {"cost_nano_usd": {"$exists": False}},
        projection={"user_id": 1, "timestamp": 1, "endpoint": 1, "response.usage": 1},
    )
    async for row in cursor:
        pending += 1
        cost = model_prices.call_cost_nano_usd(
            row.get("endpoint"), (row.get("response") or {}).get("usage")
        )
        user_id: Optional[str] = str(row["user_id"]) if row.get("user_id") else None
        owner = None
        if user_id is not None:
            if user_id not in owners:
                owners[user_id] = await _owner(user_id)
            owner = owners[user_id]
        period = None
        if owner is not None and cost > 0:
            period = period_bounds(
                owner, plans_service.plan_for(owner), _to_utc_datetime(row.get("timestamp"))
            )
            to_add[(user_id, period[0])] += cost
            total += cost

        if not apply:
            continue
        won = await rows.update_one(
            {"_id": row["_id"], "cost_nano_usd": {"$exists": False}},
            {"$set": {"cost_nano_usd": cost, "cost_estimated": True}},
        )
        if won.modified_count != 1:
            continue  # another run priced and charged it
        priced += 1
        if period is not None:
            await _inc_period(user_id, period[0], period[1], cost)
            charged += 1

    print(
        f"{pending} llm_usage row(s) without a cost; {total} nano-USD to charge "
        f"to {len({u for u, _ in to_add})} user(s) in {len(to_add)} period(s)."
    )
    if to_add:
        print("user_id\tperiod_start\tto_add")
    for (user_id, start), amount in sorted(to_add.items()):
        print(f"{user_id}\t{start.isoformat()}\t{amount}")

    if not apply:
        if pending:
            print("Dry run: nothing written. Re-run with --apply to price and charge these rows.")
        return pending
    print(f"Priced {priced} row(s); charged {charged} of them to a user's period.")
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Price the llm_usage rows without a cost and charge them to usage_periods."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the costs and add them to the periods. Without this flag, runs as a dry run.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(backfill_usage_spend(apply=args.apply))
    sys.exit(0)
