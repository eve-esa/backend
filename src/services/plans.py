"""Plans: one ``plans`` row per plan, holding that plan's limits.

A user's ``rate_limit_group`` is a ``plan_id``. The rows replace the
``<PLAN>_TOKENS`` and ``<PLAN>_STORAGE_GB`` variables, so a limit changes
with a row edit, not an infra deploy.

Every worker keeps all rows in memory and reloads them every
``PLANS_REFRESH_SECONDS``, so the lookups are synchronous: the storage cap is
read from synchronous code. Until the first load, the cache holds the seed
file, so a script or a test that never starts the loop still sees plans.

A plan id with no row resolves to the row marked ``is_default`` (else
``free``), the same way an unknown group used to fall back to the default. A
new account is created on that same row's plan.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterable, List, Optional

import yaml

from src.config import config
from src.database.models.plan import PlanDoc
from src.schemas.rate_limit import (
    DEFAULT_PLAN_ID,
    UNLIMITED_PLAN_ID,
    apply_yaml_aliases,
    normalize_plan_id,
)

logger = logging.getLogger(__name__)

PLANS_SEED_PATH = os.getenv("PLANS_SEED_PATH", "plans.yaml")
REFRESH_S = max(int(os.getenv("PLANS_REFRESH_SECONDS", "60") or 60), 5)

GIB = 1024**3
NANO_USD_PER_USD = Decimal(10**9)

# Read once, when the collection is first seeded, so a deployed storage cap
# survives the move to rows. Ignored after that. The seed file has no
# storage_gb: unset here means no cap, as it was before the plan rows.
_LEGACY_STORAGE_ENV = {
    "free": "FREE_STORAGE_GB",
    "pro": "PRO_STORAGE_GB",
    "pro_plus": "PRO_PLUS_STORAGE_GB",
    "ultra": "ULTRA_STORAGE_GB",
}


def _positive_decimal(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number > 0 else None


@dataclass(frozen=True)
class Plan:
    plan_id: str
    display_name: str
    period_months: int = 1
    is_default: bool = False
    limits: Dict[str, Any] = field(default_factory=dict)

    @property
    def model_spend_nano_usd(self) -> Optional[int]:
        """The period's model spend cap in nano-USD, or ``None`` for no cap."""
        usd = _positive_decimal(self.limits.get("model_spend_usd"))
        return None if usd is None else int(usd * NANO_USD_PER_USD)

    @property
    def storage_bytes(self) -> Optional[int]:
        """The storage cap in bytes, or ``None`` for no cap."""
        gb = _positive_decimal(self.limits.get("storage_gb"))
        return None if gb is None else int(gb * GIB)


# What a user on ``unlimited`` gets when that row is missing: no limit at all.
_IMPLICIT_UNLIMITED = Plan(plan_id=UNLIMITED_PLAN_ID, display_name="Unlimited")

def plan_from_dict(data: Dict[str, Any]) -> Plan:
    limits = data.get("limits")
    return Plan(
        plan_id=normalize_plan_id(data.get("plan_id")),
        display_name=str(data.get("display_name") or data.get("plan_id") or ""),
        period_months=max(int(data.get("period_months") or 1), 1),
        is_default=bool(data.get("is_default")),
        limits=dict(limits) if isinstance(limits, dict) else {},
    )


def _read_seed() -> List[Dict[str, Any]]:
    try:
        with open(PLANS_SEED_PATH, encoding="utf-8") as file:
            raw = yaml.safe_load(file) or {}
    except OSError:
        logger.warning("plans: seed file %s not found", PLANS_SEED_PATH)
        return []
    rows = raw.get("plans") if isinstance(raw, dict) else None
    return [row for row in rows or [] if isinstance(row, dict) and row.get("plan_id")]


_plans: Dict[str, Plan] = {}


def set_plans(plans: Iterable[Plan]) -> None:
    """Replace the cached plans. The refresh loop and tests call this."""
    global _plans
    _plans = {plan.plan_id: plan for plan in plans}


def all_plans() -> List[Plan]:
    return list(_plans.values())


set_plans(plan_from_dict(row) for row in _read_seed())


def default_plan() -> Optional[Plan]:
    for plan in _plans.values():
        if plan.is_default:
            return plan
    return _plans.get(DEFAULT_PLAN_ID)


def default_plan_id() -> str:
    """The plan id a new account is created with."""
    plan = default_plan()
    return plan.plan_id if plan is not None else DEFAULT_PLAN_ID


def _aliases() -> Dict[str, Any]:
    settings = config.get("token_rate_limit", default={})
    aliases = settings.get("aliases") if isinstance(settings, dict) else None
    return aliases if isinstance(aliases, dict) else {}


def plan_id_for(user: Any) -> str:
    """The user's plan id after config aliases and legacy names."""
    raw = str(getattr(user, "rate_limit_group", "") or "")
    return normalize_plan_id(apply_yaml_aliases(raw, _aliases()) if raw.strip() else raw)


def plan_for(user: Any) -> Optional[Plan]:
    """The user's plan row, the default row when theirs is missing, else None.

    ``unlimited`` without a row is still unlimited: losing that row must not
    drop its users onto the default plan's caps.
    """
    plan_id = plan_id_for(user)
    plan = _plans.get(plan_id)
    if plan is None and plan_id == UNLIMITED_PLAN_ID:
        return _IMPLICIT_UNLIMITED
    return plan or default_plan()


# ── MongoDB ─────────────────────────────────────────────────────────────────


def _seed_row(row: Dict[str, Any]) -> Dict[str, Any]:
    plan = plan_from_dict(row)
    limits = dict(plan.limits)
    limits.pop("storage_gb", None)
    env_name = _LEGACY_STORAGE_ENV.get(plan.plan_id)
    raw = os.getenv(env_name) if env_name else None
    if raw is not None and raw.strip():
        try:
            limits["storage_gb"] = int(raw.strip())
        except ValueError:
            logger.warning("plans: ignoring invalid %s", env_name)
    return {
        "plan_id": plan.plan_id,
        "display_name": plan.display_name,
        "period_months": plan.period_months,
        "is_default": plan.is_default,
        "limits": limits,
    }


async def ensure_plans_seeded() -> None:
    """Write the seed file into an empty ``plans`` collection, then load the rows."""
    if await PlanDoc.count_documents({}) == 0:
        for row in _read_seed():
            try:
                await PlanDoc(**_seed_row(row)).save()
            except ValueError:
                logger.info("plans: %r already seeded by another worker", row.get("plan_id"))
        logger.info("plans: seeded the plans collection from %s", PLANS_SEED_PATH)
    await load_plans()


async def load_plans() -> None:
    """Replace the cache with the rows. No rows keeps the cache as it is."""
    docs = await PlanDoc.get_collection().find({}).to_list(length=None)
    plans = [plan_from_dict(doc) for doc in docs if doc.get("plan_id")]
    if plans:
        set_plans(plans)


# ── refresh loop ────────────────────────────────────────────────────────────

_task: Optional[asyncio.Task] = None


async def _loop() -> None:
    while True:
        await asyncio.sleep(REFRESH_S)
        try:
            await load_plans()
        except Exception as exc:  # the loop must outlive any one tick
            logger.warning("plans: refresh failed type=%s", type(exc).__name__)


def start() -> None:
    global _task
    if _task is not None and not _task.done():
        return
    _task = asyncio.create_task(_loop(), name="plans-refresh")


async def stop() -> None:
    global _task
    task, _task = _task, None
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
