"""Usage per API key: what is recorded, and GET /users/api-keys/usage."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from bson import ObjectId

from src.database.models.api_key import ApiKey
from src.database.mongo import get_collection
from src.services import api_key_usage
from src.services import llm_usage
from tests.test_api_key_management import create_key_row
from tests.utils.cleaner import cleanup_models
from tests.utils.openai_proxy import seed_active_window
from tests.utils.utils import create_test_user_and_token

COLLECTIONS = ("api_key_usage", "openai_usage", "mcp_usage", "llm_usage")


@pytest.fixture
async def owner():
    user, session = await create_test_user_and_token()
    await seed_active_window(user)
    yield user, session
    for name in COLLECTIONS:
        await get_collection(name).delete_many({"user_id": user.id})
    await ApiKey.delete_many({"user_id": user.id})
    await cleanup_models([user])


@pytest.fixture
def fake_retrieval(monkeypatch):
    async def no_rewrite(*args, **kwargs):
        return None, None, None

    async def no_documents(request):
        return "", [], {}, []

    monkeypatch.setattr("src.routers.message.should_use_rag", no_rewrite)
    monkeypatch.setattr("src.routers.message.setup_rag_and_context", no_documents)


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def usage_of(client, token: str, query: str = "") -> dict:
    response = await client.get(f"/users/api-keys/usage{query}", headers=bearer(token))
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.asyncio
async def test_a_retrieve_with_a_key_is_counted_with_its_model_tokens(
    async_client, owner, fake_retrieval
):
    """Tokens are what the call's model calls used. This one made none."""
    user, session = owner
    raw, key = await create_key_row(user.id)
    query = "ice loss of the glacier"
    response = await async_client.post("/retrieve", json={"query": query}, headers=bearer(raw))
    assert response.status_code == 200, response.text

    body = await usage_of(async_client, session)
    assert body["keys"] == [
        {
            "id": key.id,
            "requests": 1,
            "tokens": 0,
            "by_kind": {"retrieve": {"requests": 1, "tokens": 0}},
        }
    ]


@pytest.mark.asyncio
async def test_a_session_call_is_not_key_usage(async_client, owner, fake_retrieval):
    user, session = owner
    response = await async_client.post("/retrieve", json={"query": "ice"}, headers=bearer(session))
    assert response.status_code == 200, response.text
    assert await get_collection("api_key_usage").count_documents({"user_id": user.id}) == 0
    assert (await usage_of(async_client, session))["keys"] == []


def _model_row(user_id: str, total_tokens: int) -> dict:
    return llm_usage.usage_row(
        timestamp=datetime.now(timezone.utc),
        purpose="agent_step",
        endpoint="main",
        status="ok",
        response={"model": "m", "usage": {"total_tokens": total_tokens}},
        user_id=user_id,
    )


@pytest.mark.asyncio
async def test_a_background_turn_charges_the_call_that_started_it(owner):
    user, _ = owner
    _, key = await create_key_row(user.id)
    api_key_usage.set_calling_key(key.id)
    await api_key_usage.record_call(user.id, "chat")
    turn = asyncio.create_task(llm_usage._insert(_model_row(user.id, 7), charge=True))
    # The next request on this context is a session: the turn keeps its own key.
    api_key_usage.set_calling_key(None)
    await turn
    await llm_usage._insert(_model_row(user.id, 5), charge=True)

    rows = await get_collection("api_key_usage").find({"user_id": user.id}).to_list(length=None)
    assert [(r["api_key_id"], r["kind"], r["billed_tokens"]) for r in rows] == [(key.id, "chat", 7)]


@pytest.mark.asyncio
async def test_every_kind_adds_up_within_the_period_and_the_user(async_client, owner):
    user, session = owner
    _, key = await create_key_row(user.id)
    now = datetime.now(timezone.utc)
    mine = {"user_id": user.id, "api_key_id": key.id, "timestamp": now}
    old = {**mine, "timestamp": now - timedelta(days=400)}
    foreign = str(ObjectId())
    await get_collection("openai_usage").insert_many(
        [
            {**mine, "billed_tokens": 10, "total_tokens": 99},
            {**mine, "total_tokens": 4},  # before billed_tokens existed
            {**mine, "billed_tokens": 0, "total_tokens": None},  # upstream error
            {**mine, "api_key_id": None, "billed_tokens": 50},  # a session
            {**old, "billed_tokens": 1000},
        ]
    )
    await get_collection("mcp_usage").insert_one({**mine})
    await get_collection("api_key_usage").insert_many(
        [
            {**mine, "kind": "chat", "billed_tokens": 6},
            {**mine, "kind": "upload", "billed_tokens": 0},
            {**mine, "user_id": foreign, "kind": "chat", "billed_tokens": 500},
        ]
    )
    try:
        body = await usage_of(async_client, session)
    finally:
        await get_collection("api_key_usage").delete_many({"user_id": foreign})

    [usage] = body["keys"]
    assert usage["by_kind"] == {
        "models": {"requests": 3, "tokens": 14},
        "toolkits": {"requests": 1, "tokens": 0},
        "chat": {"requests": 1, "tokens": 6},
        "upload": {"requests": 1, "tokens": 0},
    }
    assert (usage["requests"], usage["tokens"]) == (6, 20)

    budget = (await async_client.get("/users/me/token-usage", headers=bearer(session))).json()
    parse = datetime.fromisoformat
    assert parse(body["period_start"]) == parse(budget["period_start"])
    assert parse(body["period_end"]) == parse(budget["period_end"])


@pytest.mark.asyncio
async def test_without_a_budget_period_the_last_30_days_are_used(owner):
    user, _ = owner
    since = api_key_usage.usage_since(None, None)
    assert await api_key_usage.get_usage_by_key(user, since) == {}
    assert abs(datetime.now(timezone.utc) - since - timedelta(days=30)) < timedelta(minutes=1)


@pytest.mark.asyncio
async def test_the_last_days_range_counts_only_those_days(async_client, owner):
    user, session = owner
    _, key = await create_key_row(user.id)
    now = datetime.now(timezone.utc)
    row = {"user_id": user.id, "api_key_id": key.id, "kind": "chat", "billed_tokens": 1}
    await get_collection("api_key_usage").insert_many(
        [
            {**row, "timestamp": now - timedelta(days=1)},
            {**row, "timestamp": now - timedelta(days=10)},
            {**row, "timestamp": now - timedelta(days=40)},
        ]
    )
    week = await usage_of(async_client, session, "?days=7")
    month = await usage_of(async_client, session, "?days=30")

    assert [k["requests"] for k in week["keys"]] == [1]
    assert [k["requests"] for k in month["keys"]] == [2]
    assert (week["days"], week["period_end"]) == (7, None)
    since = datetime.fromisoformat(week["period_start"])
    assert abs(now - since - timedelta(days=7)) < timedelta(minutes=1)


@pytest.mark.asyncio
async def test_only_7_or_30_days_can_be_asked(async_client, owner):
    _, session = owner
    response = await async_client.get(
        "/users/api-keys/usage?days=12", headers=bearer(session)
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_a_refused_call_is_not_usage(async_client, owner, monkeypatch):
    from src.services.request_rate_limiter import RequestRateLimited

    async def refuse(principal, route_class):
        raise RequestRateLimited(3)

    monkeypatch.setattr("src.services.request_rate_limiter.check_or_raise", refuse)
    user, _ = owner
    raw, _key = await create_key_row(user.id)
    response = await async_client.post("/retrieve", json={"query": "ice"}, headers=bearer(raw))
    assert response.status_code == 429
    assert await get_collection("api_key_usage").count_documents({"user_id": user.id}) == 0


@pytest.mark.asyncio
async def test_a_failing_store_never_fails_the_call(
    async_client, owner, fake_retrieval, monkeypatch
):
    def down(name):
        raise RuntimeError("store down")

    user, _ = owner
    raw, _key = await create_key_row(user.id)
    monkeypatch.setattr("src.services.api_key_usage.get_collection", down)
    response = await async_client.post("/retrieve", json={"query": "ice"}, headers=bearer(raw))
    assert response.status_code == 200, response.text
