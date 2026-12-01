"""POST /users/custom-models/available: the live model list of a provider.

The provider is always called through httpx.MockTransport, so no test reaches
the network. The key is a distinctive string, checked against every log record
and every response body.
"""

import logging
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from src.database.models.catalog_provider import CatalogProviderDoc
from src.services import provider_models_live
from src.services.provider_catalog import (
    clear_provider_catalog_cache_for_tests,
    get_model_metadata,
)
from tests.utils.cleaner import cleanup_models
from tests.utils.utils import create_test_user_and_token

KEY = "sk-live-SECRET-key-4242"
URL = "/users/custom-models/available"


@pytest.fixture(autouse=True)
def _fresh_catalog():
    clear_provider_catalog_cache_for_tests()
    yield
    clear_provider_catalog_cache_for_tests()


@pytest.fixture
async def auth():
    user, token = await create_test_user_and_token()
    yield {"Authorization": f"Bearer {token}"}
    await cleanup_models([user])


def _mock(monkeypatch, handler):
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request):
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(
        provider_models_live, "_TRANSPORT", httpx.MockTransport(wrapped)
    )
    return seen


def _json(status: int, body) -> httpx.Response:
    return httpx.Response(status, json=body)


def _assert_key_absent(response, caplog):
    assert KEY not in response.text
    for record in caplog.records:
        assert KEY not in record.getMessage()
        assert KEY not in str(record.args or "")
        if record.exc_text:
            assert KEY not in record.exc_text


@pytest.mark.asyncio
async def test_anthropic_list_filters_and_headers(async_client, auth, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    seen = _mock(
        monkeypatch,
        lambda request: _json(
            200,
            {
                "data": [
                    {
                        "id": "claude-sonnet-5",
                        "display_name": "Claude Sonnet 5",
                        "type": "model",
                        "max_input_tokens": 900000,
                    },
                    {"id": "claude-sonnet-5", "display_name": "Claude Sonnet 5"},
                    {"id": "claude-new-x", "display_name": "Claude New X"},
                    {"id": "claude-gone", "display_name": "Gone", "lifecycle": "deprecated"},
                    {
                        "id": "claude-older",
                        "display_name": "Older",
                        "lifecycle": {"status": "retired"},
                    },
                ],
                "has_more": False,
            },
        ),
    )

    response = await async_client.post(
        URL, json={"provider_id": "claude", "api_key": f"  {KEY}  "}, headers=auth
    )

    assert response.status_code == 200, response.text
    models = response.json()["models"]
    assert [m["model_name"] for m in models] == ["claude-new-x", "claude-sonnet-5"]
    sonnet = models[1]
    assert sonnet["display_name"] == "Claude Sonnet 5"
    assert sonnet["context_window"] == 900000
    snapshot = get_model_metadata("claude", "claude-sonnet-5")
    assert sonnet["max_output_tokens"] == snapshot["max_output_tokens"]
    assert sonnet["vision"] == snapshot["vision"]
    assert models[0]["context_window"] is None
    assert models[0]["reasoning"] is None

    request = seen[0]
    assert request.url.host == "api.anthropic.com"
    assert request.url.path == "/v1/models"
    assert request.url.params["limit"] == "1000"
    assert request.headers["x-api-key"] == KEY
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in request.headers
    _assert_key_absent(response, caplog)


@pytest.mark.asyncio
async def test_mistral_list_keeps_chat_models_not_deprecated(async_client, auth, monkeypatch):
    seen = _mock(
        monkeypatch,
        lambda request: _json(
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": "mistral-small-latest",
                        "name": "mistral-small-latest",
                        "capabilities": {"completion_chat": True},
                        "max_context_length": 131072,
                        "deprecation": None,
                    },
                    {"id": "mistral-embed", "capabilities": {"completion_chat": False}},
                    {
                        "id": "mistral-old",
                        "capabilities": {"completion_chat": True},
                        "deprecation": "2026-01-01T00:00:00Z",
                    },
                    {
                        "id": "ft:my-tune",
                        "name": "My Fine Tune",
                        "capabilities": {"completion_chat": True},
                    },
                    {"id": "zz-unlisted", "capabilities": {"completion_chat": True}},
                ],
            },
        ),
    )

    response = await async_client.post(
        URL, json={"provider_id": "mistral", "api_key": KEY}, headers=auth
    )

    assert response.status_code == 200, response.text
    models = {m["model_name"]: m for m in response.json()["models"]}
    assert set(models) == {"mistral-small-latest", "ft:my-tune", "zz-unlisted"}
    small = models["mistral-small-latest"]
    assert small["display_name"] == get_model_metadata("mistral", "mistral-small-latest")["display_name"]
    assert small["context_window"] == 131072
    assert models["ft:my-tune"]["display_name"] == "My Fine Tune"
    assert models["zz-unlisted"]["display_name"] == "zz-unlisted"
    names = [m["display_name"] for m in response.json()["models"]]
    assert names == sorted(names, key=str.casefold)
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert seen[0].url.path == "/v1/models"


@pytest.mark.asyncio
async def test_openai_list_keeps_snapshot_chat_models(async_client, auth, monkeypatch):
    seen = _mock(
        monkeypatch,
        lambda request: _json(
            200,
            {
                "object": "list",
                "data": [
                    {"id": "gpt-5.4", "object": "model"},
                    {"id": "gpt-5.4-2026-03-05", "object": "model"},
                    {"id": "whisper-1", "object": "model"},
                    {"id": "text-embedding-3-large", "object": "model"},
                    {"id": "gpt-5.4", "object": "model"},
                ],
            },
        ),
    )

    response = await async_client.post(
        URL, json={"provider_id": "openai", "api_key": KEY}, headers=auth
    )

    assert response.status_code == 200, response.text
    models = response.json()["models"]
    assert sorted(m["model_name"] for m in models) == ["gpt-5.4", "gpt-5.4-2026-03-05"]
    snapshot = get_model_metadata("openai", "gpt-5.4")
    for model in models:
        assert model["display_name"] == snapshot["display_name"]
        assert model["context_window"] == snapshot["context_window"]
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert seen[0].url.host == "api.openai.com"


@pytest.mark.asyncio
async def test_empty_list_is_ok(async_client, auth, monkeypatch):
    _mock(monkeypatch, lambda request: _json(200, {"data": []}))
    response = await async_client.post(
        URL, json={"provider_id": "openai", "api_key": KEY}, headers=auth
    )
    assert response.status_code == 200
    assert response.json() == {"models": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_rejected_key(async_client, auth, monkeypatch, caplog, status):
    caplog.set_level(logging.DEBUG)
    _mock(
        monkeypatch,
        lambda request: _json(
            status, {"error": {"message": f"Incorrect API key provided: {KEY}"}}
        ),
    )
    response = await async_client.post(
        URL, json={"provider_id": "openai", "api_key": KEY}, headers=auth
    )
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail["code"] == "provider_rejected_key"
    assert str(status) in detail["message"]
    assert "Incorrect" not in detail["message"]
    _assert_key_absent(response, caplog)


def _raise(exc_type):
    def handler(request):
        raise exc_type("boom", request=request)

    return handler


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler",
    [
        pytest.param(_raise(httpx.ReadTimeout), id="timeout"),
        pytest.param(_raise(httpx.ConnectError), id="connect"),
        pytest.param(lambda r: _json(500, {"error": "down"}), id="500"),
        pytest.param(lambda r: _json(429, {"error": "slow down"}), id="429"),
        pytest.param(lambda r: httpx.Response(200, text="<html>oops</html>"), id="not-json"),
        pytest.param(
            lambda r: _json(200, {"error": {"message": f"bad key {KEY}"}}),
            id="error-in-200",
        ),
        pytest.param(
            lambda r: _json(200, {"type": "error", "error": {"type": "overloaded"}}),
            id="anthropic-error-in-200",
        ),
        pytest.param(lambda r: _json(200, ["not", "an", "object"]), id="list-body"),
        pytest.param(
            lambda r: httpx.Response(302, headers={"location": "https://evil.invalid/"}),
            id="redirect",
        ),
    ],
)
async def test_provider_unavailable(async_client, auth, monkeypatch, caplog, handler):
    caplog.set_level(logging.DEBUG)
    seen = _mock(monkeypatch, handler)
    response = await async_client.post(
        URL, json={"provider_id": "openai", "api_key": KEY}, headers=auth
    )
    assert response.status_code == 502, response.text
    assert response.json()["detail"]["code"] == "provider_unavailable"
    assert len(seen) == 1, "a redirect must never be followed with the key"
    _assert_key_absent(response, caplog)


@pytest.mark.asyncio
async def test_unknown_provider_is_404_without_a_call(async_client, auth, monkeypatch):
    seen = _mock(monkeypatch, lambda request: _json(200, {"data": []}))
    response = await async_client.post(
        URL, json={"provider_id": "nope", "api_key": KEY}, headers=auth
    )
    assert response.status_code == 404
    assert seen == []


@pytest.mark.asyncio
async def test_disabled_provider_is_404(async_client, auth, monkeypatch):
    seen = _mock(monkeypatch, lambda request: _json(200, {"data": []}))
    collection = CatalogProviderDoc.get_collection()
    await collection.update_one({"catalog_id": "mistral"}, {"$set": {"enabled": False}})
    clear_provider_catalog_cache_for_tests()
    try:
        response = await async_client.post(
            URL, json={"provider_id": "mistral", "api_key": KEY}, headers=auth
        )
        assert response.status_code == 404
        assert seen == []
    finally:
        await collection.update_one({"catalog_id": "mistral"}, {"$set": {"enabled": True}})
        clear_provider_catalog_cache_for_tests()


@pytest.mark.asyncio
async def test_calls_the_catalog_url_never_one_from_the_client(async_client, auth, monkeypatch):
    seen = _mock(monkeypatch, lambda request: _json(200, {"data": []}))
    response = await async_client.post(
        URL,
        json={
            "provider_id": "openai",
            "api_key": KEY,
            "base_url": "https://evil.invalid/v1",
        },
        headers=auth,
    )
    assert response.status_code == 200
    assert seen[0].url.host == "api.openai.com"


@pytest.mark.asyncio
async def test_requires_auth(async_client):
    response = await async_client.post(URL, json={"provider_id": "openai", "api_key": KEY})
    assert response.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"provider_id": "openai", "api_key": "   "},
        {"provider_id": "openai"},
        {"provider_id": "", "api_key": KEY},
        {"provider_id": "openai", "api_key": "x" * 501},
    ],
)
async def test_invalid_body_is_422(async_client, auth, monkeypatch, body):
    seen = _mock(monkeypatch, lambda request: _json(200, {"data": []}))
    response = await async_client.post(URL, json=body, headers=auth)
    assert response.status_code == 422
    assert seen == []


@pytest.mark.asyncio
async def test_rate_limiter_checks_the_chat_class(async_client, auth, monkeypatch):
    _mock(monkeypatch, lambda request: _json(200, {"data": []}))
    with patch(
        "src.services.request_rate_limiter.check_or_raise", new=AsyncMock()
    ) as check:
        response = await async_client.post(
            URL, json={"provider_id": "openai", "api_key": KEY}, headers=auth
        )
    assert response.status_code == 200
    check.assert_awaited_once()
    assert check.await_args.args[1] == "chat"


def test_timeout_is_ten_seconds():
    assert provider_models_live.LIVE_MODELS_TIMEOUT_S == 10.0
    assert provider_models_live.ANTHROPIC_VERSION == "2023-06-01"
