"""Usage per API key, the views: result and duration, models, ranges, days, the log, CSV."""

import asyncio
import csv
import io
from datetime import datetime, timedelta, timezone

import pytest
from bson import ObjectId
from fastapi import HTTPException

from src.database.mongo import get_collection
from src.services import api_key_usage
from tests.test_api_key_management import create_key_row
from tests.test_api_key_usage import bearer, fake_retrieval, owner  # noqa: F401 - fixtures

NOW = datetime.now(timezone.utc)


async def get(client, token: str, path: str, **params):
    response = await client.get(f"/users/api-keys/{path}", params=params, headers=bearer(token))
    return response


async def body(client, token: str, path: str, **params) -> dict:
    response = await get(client, token, path, **params)
    assert response.status_code == 200, response.text
    return response.json()


async def wait_for(predicate) -> None:
    for _ in range(100):
        if await predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not met")


@pytest.mark.asyncio
async def test_a_call_gets_its_result_and_duration_once_answered(
    async_client, owner, fake_retrieval
):
    user, _ = owner
    raw, _ = await create_key_row(user.id)
    response = await async_client.post("/retrieve", json={"query": "ice"}, headers=bearer(raw))
    assert response.status_code == 200, response.text

    row = await get_collection("api_key_usage").find_one({"user_id": user.id})
    assert (row["status_code"], row["outcome"]) == (200, "success")
    assert row["latency_ms"] >= 0


@pytest.mark.asyncio
async def test_a_failed_call_is_an_error(async_client, owner, fake_retrieval, monkeypatch):
    async def down(request):
        raise HTTPException(status_code=503, detail="search is down")

    monkeypatch.setattr("src.routers.message.setup_rag_and_context", down)
    user, _ = owner
    raw, _ = await create_key_row(user.id)
    response = await async_client.post("/retrieve", json={"query": "ice"}, headers=bearer(raw))
    assert response.status_code == 503

    row = await get_collection("api_key_usage").find_one({"user_id": user.id})
    assert (row["status_code"], row["outcome"]) == (503, "error")


@pytest.mark.asyncio
async def test_the_models_a_call_used_are_listed_once(owner):
    user, _ = owner
    _, key = await create_key_row(user.id)
    api_key_usage.set_calling_key(key.id)
    await api_key_usage.record_call(user.id, "chat")
    for model in ("mistral-large", "eve-v1", "mistral-large", None):
        api_key_usage.note_model(model)
    api_key_usage.set_calling_key(None)
    api_key_usage.note_model("not-a-key-call")

    collection = get_collection("api_key_usage")

    async def listed():
        row = await collection.find_one({"user_id": user.id})
        return sorted(row.get("models", [])) == ["eve-v1", "mistral-large"]

    await wait_for(listed)


@pytest.fixture
async def seeded(owner):
    """Two keys of the owner, calls of each kind over three days, and model calls."""
    user, session = owner
    _, first = await create_key_row(user.id)
    _, second = await create_key_row(user.id)
    day = timedelta(days=1)
    mine = {"user_id": user.id, "api_key_id": first.id}
    await get_collection("openai_usage").insert_many(
        [
            {**mine, "model": "eve-v1", "billed_tokens": 10, "status_code": 200,
             "outcome": "success", "latency_ms": 899.6, "timestamp": NOW - 2 * day},
            {**mine, "model": "mistral-large", "billed_tokens": 0, "status_code": 502,
             "outcome": "error", "latency_ms": 40, "timestamp": NOW - day},
        ]
    )
    await get_collection("mcp_usage").insert_one(
        {**mine, "server_name": "wiley", "tool_name": "search", "outcome": "success",
         "status_code": 200, "latency_ms": 300, "timestamp": NOW - day}
    )
    await get_collection("api_key_usage").insert_many(
        [
            {"user_id": user.id, "api_key_id": second.id, "kind": "chat",
             "billed_tokens": 7, "models": ["eve-v1"], "status_code": 200,
             "outcome": "success", "latency_ms": 5000, "timestamp": NOW - timedelta(hours=1)},
            {"user_id": user.id, "api_key_id": second.id, "kind": "upload",
             "billed_tokens": 0, "timestamp": NOW - timedelta(hours=2)},  # before outcomes
        ]
    )
    usage = {"prompt_tokens": 100, "completion_tokens": 20}
    await get_collection("llm_usage").insert_many(
        [
            {"user_id": user.id, "api_key_id": first.id, "timestamp": NOW - day,
             "response": {"model": "eve-v1", "usage": usage}},
            {"user_id": user.id, "api_key_id": second.id, "timestamp": NOW - day,
             "response": {"model": "eve-v1", "usage": usage}},
            {"user_id": user.id, "api_key_id": second.id, "timestamp": NOW - day,
             "response": {"model": "mistral-large", "usage": None}},
            {"user_id": user.id, "api_key_id": None, "timestamp": NOW - day,
             "response": {"model": "session-only", "usage": usage}},
        ]
    )
    return session, first, second


@pytest.mark.asyncio
async def test_usage_by_model_counts_the_keys_model_calls(async_client, seeded):
    session, first, _ = seeded
    usage = await body(async_client, session, "usage", days=7)
    assert usage["by_model"] == [
        {"model": "eve-v1", "calls": 2, "input_tokens": 200, "output_tokens": 40},
        {"model": "mistral-large", "calls": 1, "input_tokens": 0, "output_tokens": 0},
    ]
    assert usage["models"] == ["eve-v1", "mistral-large"]

    one_key = await body(async_client, session, "usage", days=7, key_id=first.id)
    assert [m["calls"] for m in one_key["by_model"]] == [1]
    assert [k["id"] for k in one_key["keys"]] == [first.id]


@pytest.mark.asyncio
async def test_a_model_filter_keeps_the_calls_that_used_it(async_client, seeded):
    session, first, second = seeded
    usage = await body(async_client, session, "usage", days=7, model="eve-v1")
    by_key = {k["id"]: k["by_kind"] for k in usage["keys"]}
    assert by_key == {
        first.id: {"models": {"requests": 1, "tokens": 10}},
        second.id: {"chat": {"requests": 1, "tokens": 7}},
    }
    assert usage["models"] == ["eve-v1", "mistral-large"]  # the filter's choices stay


@pytest.mark.asyncio
async def test_usage_by_day_follows_the_time_zone(async_client, owner):
    user, session = owner
    _, key = await create_key_row(user.id)
    late = datetime(2026, 12, 10, 23, 30, tzinfo=timezone.utc)
    row = {"user_id": user.id, "api_key_id": key.id, "kind": "chat", "billed_tokens": 3}
    await get_collection("api_key_usage").insert_many(
        [{**row, "timestamp": late}, {**row, "timestamp": late + timedelta(hours=1)}]
    )
    rng = {"start": "2026-12-09T00:00:00Z", "end": "2026-12-13T00:00:00Z"}
    utc = await body(async_client, session, "usage", **rng)
    assert utc["by_day"] == [
        {"date": "2026-12-10", "requests": 1, "tokens": 3},
        {"date": "2026-12-11", "requests": 1, "tokens": 3},
    ]
    kolkata = await body(async_client, session, "usage", tz="Asia/Kolkata", **rng)
    assert kolkata["by_day"] == [{"date": "2026-12-11", "requests": 2, "tokens": 6}]
    assert kolkata["range_end"].startswith("2026-12-13T00:00:00")
    assert kolkata["period_end"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [
        {"start": "2026-12-01T00:00:00Z"},
        {"start": "2026-12-02T00:00:00Z", "end": "2026-12-01T00:00:00Z"},
        {"start": "2025-01-01T00:00:00Z", "end": "2026-12-01T00:00:00Z"},
        {"tz": "Mars/Olympus"},
    ],
)
async def test_a_bad_range_or_time_zone_is_refused(async_client, owner, params):
    _, session = owner
    assert (await get(async_client, session, "usage", **params)).status_code == 422


@pytest.mark.asyncio
async def test_the_log_lists_every_call_newest_first(async_client, seeded):
    session, first, second = seeded
    log = await body(async_client, session, "usage/log", days=7)
    rows = [(i["kind"], i["detail"], i["tokens"], i["outcome"]) for i in log["items"]]
    # The /v1 and toolkit calls share a timestamp: the later row id comes first.
    assert rows == [
        ("chat", "eve-v1", 7, "success"),
        ("upload", None, 0, None),
        ("toolkits", "wiley/search", 0, "success"),
        ("models", "mistral-large", 0, "error"),
        ("models", "eve-v1", 10, "success"),
    ]
    assert log["next_before"] is None
    assert log["items"][0]["api_key_id"] == second.id
    assert log["items"][0]["latency_ms"] == 5000
    assert log["items"][-1]["latency_ms"] == 900  # stored with decimals by the /v1 proxy


@pytest.mark.asyncio
async def test_the_log_filters_by_kind_result_and_model(async_client, seeded):
    session, *_ = seeded

    async def kinds(**params):
        log = await body(async_client, session, "usage/log", days=7, **params)
        return [item["kind"] for item in log["items"]]

    assert await kinds(kind="models") == ["models", "models"]
    assert await kinds(outcome="error") == ["models"]
    assert sorted(await kinds(outcome="success")) == ["chat", "models", "toolkits"]
    assert sorted(await kinds(model="eve-v1")) == ["chat", "models"]
    assert (await get(async_client, session, "usage/log", kind="cats")).status_code == 422
    assert (await get(async_client, session, "usage/log", outcome="maybe")).status_code == 422


@pytest.mark.asyncio
async def test_the_log_pages_without_skipping_calls_of_the_same_moment(async_client, owner):
    user, session = owner
    _, key = await create_key_row(user.id)
    same = NOW - timedelta(minutes=5)
    await get_collection("api_key_usage").insert_many(
        [
            {"user_id": user.id, "api_key_id": key.id, "kind": "retrieve",
             "billed_tokens": n, "timestamp": same}
            for n in range(5)
        ]
    )
    seen, before = [], None
    for _ in range(5):
        params = {"days": 7, "limit": 2, **({"before": before} if before else {})}
        page = await body(async_client, session, "usage/log", **params)
        seen += [item["tokens"] for item in page["items"]]
        before = page["next_before"]
        if before is None:
            break
    assert sorted(seen) == [0, 1, 2, 3, 4]
    bad = await get(async_client, session, "usage/log", before="nonsense")
    assert bad.status_code == 422


@pytest.mark.asyncio
async def test_the_csv_holds_the_filtered_log(async_client, seeded):
    session, *_ = seeded
    await get_collection("mcp_usage").update_one(
        {"tool_name": "search"}, {"$set": {"tool_name": "=HYPERLINK(1)"}}
    )
    response = await get(async_client, session, "usage/log.csv", days=7, kind="toolkits")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["x-truncated"] == "false"
    rows = list(csv.reader(io.StringIO(response.text)))
    assert rows[0] == [
        "time_utc", "key_id", "type", "detail", "tokens", "status_code", "outcome", "duration_ms"
    ]
    assert len(rows) == 2
    assert rows[1][2:] == ["toolkits", "wiley/=HYPERLINK(1)", "0", "200", "success", "300"]


@pytest.mark.asyncio
async def test_nobody_reads_another_users_usage(async_client, seeded):
    from tests.utils.utils import create_test_user_and_token

    other, other_session = await create_test_user_and_token()
    _, first, _ = seeded
    try:
        usage = await body(async_client, other_session, "usage", days=7, key_id=first.id)
        log = await body(async_client, other_session, "usage/log", days=7, key_id=first.id)
        assert (usage["keys"], usage["by_model"], log["items"]) == ([], [], [])
    finally:
        from tests.utils.cleaner import cleanup_models

        await cleanup_models([other])


def test_a_cursor_round_trips():
    item = {"timestamp": NOW, "id": str(ObjectId())}
    assert api_key_usage.decode_cursor(api_key_usage.encode_cursor(item)) == (
        NOW,
        ObjectId(item["id"]),
    )
