"""Plans are rows of the ``plans`` collection; users point at one by id."""

import pytest

from src.database.models.plan import PlanDoc
from src.database.models.user import User
from src.schemas.rate_limit import normalize_plan_id
from src.services import plans
from src.services.plans import GIB, plan_from_dict
from tests.utils.plans import plan, use_plans

_LEGACY = {
    "eve_free": "free",
    "default": "free",
    "eve_standard": "pro",
    "eve_advanced": "pro_plus",
    "pro+": "pro_plus",
    "eve_enterprise": "ultra",
}


@pytest.mark.no_db
@pytest.mark.parametrize("raw,expected", list(_LEGACY.items()))
def test_legacy_plan_name_resolves(raw, expected):
    assert normalize_plan_id(raw) == expected


@pytest.mark.no_db
def test_plan_ids_are_lower_case_and_an_empty_one_is_free():
    assert normalize_plan_id(" Unlimited ") == "unlimited"
    assert normalize_plan_id("") == "free"
    assert normalize_plan_id(None) == "free"


@pytest.mark.no_db
def test_an_unknown_plan_id_is_kept_on_the_user():
    """So it starts working the moment someone adds that row."""
    assert normalize_plan_id("gold") == "gold"
    assert User(email="gold@example.com", rate_limit_group="Gold").rate_limit_group == "gold"


@pytest.mark.no_db
def test_stored_legacy_value_loads_as_the_new_plan():
    user = User(email="plan@example.com", rate_limit_group="eve_standard")
    assert user.rate_limit_group == "pro"


@pytest.mark.no_db
def test_plan_for_falls_back_to_the_default_row(monkeypatch):
    use_plans(monkeypatch, plan("free"), plan("basic", is_default=True), plan("pro"))
    assert plans.plan_for(User(email="a@example.com", rate_limit_group="pro")).plan_id == "pro"
    assert plans.plan_for(User(email="b@example.com", rate_limit_group="gold")).plan_id == "basic"


@pytest.mark.no_db
def test_without_a_default_row_free_is_the_default(monkeypatch):
    use_plans(monkeypatch, plan("free"), plan("pro"))
    assert plans.plan_for(User(email="c@example.com", rate_limit_group="gold")).plan_id == "free"


@pytest.mark.no_db
def test_a_config_alias_maps_to_a_plan(monkeypatch):
    use_plans(monkeypatch, plan("free", is_default=True), plan("pro"))
    monkeypatch.setattr(plans, "_aliases", lambda: {"campus": "pro"})
    assert plans.plan_for(User(email="d@example.com", rate_limit_group="campus")).plan_id == "pro"


@pytest.mark.no_db
@pytest.mark.parametrize(
    "limits, spend, storage",
    [
        ({"model_spend_usd": 1.5, "storage_gb": 2}, 1_500_000_000, 2 * GIB),
        ({"model_spend_usd": 1e-7}, 100, None),
        ({"model_spend_usd": 0, "storage_gb": 0}, None, None),
        ({"model_spend_usd": -1, "storage_gb": "x"}, None, None),
        ({}, None, None),
    ],
)
def test_limits_become_exact_caps_and_zero_is_no_cap(limits, spend, storage):
    row = plan_from_dict({"plan_id": "p", "display_name": "P", "limits": limits})
    assert row.model_spend_nano_usd == spend
    assert row.storage_bytes == storage


@pytest.mark.no_db
def test_the_seed_file_is_the_cache_before_mongo_loads():
    ids = {row["plan_id"] for row in plans._read_seed()}
    assert {"free", "pro", "pro_plus", "ultra", "unlimited"} <= ids
    [default] = [row for row in plans._read_seed() if row.get("is_default")]
    assert default["plan_id"] == "free"


# ── MongoDB ─────────────────────────────────────────────────────────────────


@pytest.fixture
async def empty_plans(monkeypatch):
    """An empty ``plans`` collection, and a cache restored after the test."""
    monkeypatch.setattr(plans, "_plans", dict(plans._plans))
    await PlanDoc.get_collection().delete_many({})
    yield
    await PlanDoc.get_collection().delete_many({})


@pytest.mark.asyncio
async def test_an_empty_collection_is_seeded_and_loaded(empty_plans, monkeypatch):
    monkeypatch.setenv("PRO_STORAGE_GB", "25")
    await plans.ensure_plans_seeded()

    rows = {doc["plan_id"]: doc async for doc in PlanDoc.get_collection().find({})}
    assert set(rows) >= {"free", "pro", "pro_plus", "ultra", "unlimited"}
    # A deployed storage cap moves into the row once, at seeding.
    assert rows["pro"]["limits"]["storage_gb"] == 25
    assert plans.plan_for(User(email="e@example.com", rate_limit_group="pro")).storage_bytes == 25 * GIB


@pytest.mark.asyncio
async def test_existing_rows_are_never_reseeded(empty_plans):
    await PlanDoc(plan_id="only", display_name="Only", is_default=True,
                  limits={"model_spend_usd": 2}).save()
    await plans.ensure_plans_seeded()

    assert await PlanDoc.count_documents({}) == 1
    assert [p.plan_id for p in plans.all_plans()] == ["only"]


@pytest.mark.asyncio
async def test_an_edited_row_is_picked_up_by_the_next_load(empty_plans):
    await plans.ensure_plans_seeded()
    await PlanDoc.get_collection().update_one(
        {"plan_id": "free"}, {"$set": {"limits.model_spend_usd": 3}}
    )
    await plans.load_plans()
    assert plans.plan_for(User(email="f@example.com")).model_spend_nano_usd == 3 * 10**9


@pytest.mark.asyncio
async def test_an_empty_collection_keeps_the_cache(empty_plans, monkeypatch):
    use_plans(monkeypatch, plan("kept", is_default=True))
    await plans.load_plans()
    assert [p.plan_id for p in plans.all_plans()] == ["kept"]


@pytest.mark.no_db
def test_unlimited_without_its_row_stays_unlimited(monkeypatch):
    use_plans(monkeypatch, plan("free", spend_usd=1, storage_gb=1, is_default=True))
    resolved = plans.plan_for(User(email="u@example.com", rate_limit_group="unlimited"))
    assert resolved.plan_id == "unlimited"
    assert resolved.model_spend_nano_usd is None and resolved.storage_bytes is None


@pytest.mark.asyncio
async def test_the_seed_sets_no_storage_cap_without_the_legacy_variable(empty_plans, monkeypatch):
    """Before the plan rows, an unset <PLAN>_STORAGE_GB meant no cap. It still does."""
    for name in ("FREE_STORAGE_GB", "PRO_STORAGE_GB", "PRO_PLUS_STORAGE_GB", "ULTRA_STORAGE_GB"):
        monkeypatch.delenv(name, raising=False)
    await plans.ensure_plans_seeded()

    async for doc in PlanDoc.get_collection().find({}):
        assert doc["limits"].get("storage_gb") is None, doc["plan_id"]
