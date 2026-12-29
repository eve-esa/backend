"""GET /subagents lists the subagents of the configured agent graph."""

import pytest

from src.routers.subagent import available_subagents
from tests.utils.cleaner import cleanup_models
from tests.utils.utils import create_test_user_and_token


@pytest.mark.asyncio
async def test_list_subagents_requires_auth(async_client):
    response = await async_client.get("/subagents")
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_list_subagents_returns_the_graph_subagents(async_client, monkeypatch):
    monkeypatch.setattr(
        "src.routers.subagent.available_subagents",
        lambda: available_subagents("deep"),
    )
    me, token = await create_test_user_and_token()
    try:
        response = await async_client.get(
            "/subagents", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        names = [row["name"] for row in response.json()["data"]]
        assert names == ["general-purpose"]
        assert response.json()["data"][0]["description"]
    finally:
        await cleanup_models([me])


def test_only_the_deep_graph_has_subagents():
    assert available_subagents("react") == []
    assert [s.name for s in available_subagents("deep")] == ["general-purpose"]
