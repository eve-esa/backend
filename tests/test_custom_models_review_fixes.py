"""Custom models: the key never in a 422, one allowlist for the live list,
create and a turn, a disabled catalog model refused everywhere, one name
function, names unique per user, a safe index migration, the live call bounded,
and the provider YAML applied at startup."""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException
from pymongo.errors import OperationFailure

from src.database.indexes import (
    CUSTOM_MODEL_UNIQUE_INDEX,
    LEGACY_CUSTOM_MODEL_DISPLAY_NAME_INDEX,
    ensure_custom_model_unique_index,
)
from src.database.models.catalog_provider import CatalogProviderDoc
from src.database.models.user_custom_model import UserCustomModel
from src.database.mongo import get_collection
from src.services import provider_models_live
from src.services.custom_model_allowlist import (
    derive_display_name,
    is_chat_model_id,
    is_readable_name,
)
from src.services.custom_model_secrets import clear_secret_cache_for_tests
from src.services.custom_model_service import build_custom_model_llm
from src.services.provider_catalog import (
    CatalogModel,
    CatalogProvider,
    clear_provider_catalog_cache_for_tests,
    ensure_provider_catalog_seeded,
    get_catalog_provider,
)
from tests.utils.cleaner import cleanup_models
from tests.utils.utils import create_test_user_and_token

KEY = "sk-ECHO-CHECK-0123456789"
CREATE = "/users/custom-models"
AVAILABLE = "/users/custom-models/available"


@pytest.fixture(autouse=True)
def _clear_caches():
    clear_secret_cache_for_tests()
    clear_provider_catalog_cache_for_tests()
    yield
    clear_secret_cache_for_tests()
    clear_provider_catalog_cache_for_tests()


@pytest.fixture
async def owner():
    user, token = await create_test_user_and_token()
    with patch(
        "src.routers.custom_model.create_custom_model_secret",
        new=AsyncMock(return_value="encrypted-blob"),
    ), patch(
        "src.routers.custom_model.update_custom_model_secret",
        new=AsyncMock(return_value="rotated-blob"),
    ):
        yield user, {"Authorization": f"Bearer {token}"}
    await UserCustomModel.delete_many({"user_id": user.id})
    await cleanup_models([user])


def _mock(monkeypatch, handler):
    seen = []

    def wrapped(request):
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(provider_models_live, "_TRANSPORT", httpx.MockTransport(wrapped))
    return seen


def _list(*entries):
    return lambda request: httpx.Response(200, json={"data": list(entries)})


async def _set_enabled(provider_id: str, catalog_model_id: str, enabled: bool) -> None:
    await CatalogProviderDoc.get_collection().update_one(
        {"catalog_id": provider_id, "models.catalog_model_id": catalog_model_id},
        {"$set": {"models.$.enabled": enabled}},
    )
    clear_provider_catalog_cache_for_tests()


@pytest.fixture
async def sonnet_disabled():
    await _set_enabled("claude", "claude-sonnet-5", False)
    yield
    await _set_enabled("claude", "claude-sonnet-5", True)


# 1. The key never in a 422


LONG_KEY = KEY + "x" * 500


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,url,body",
    [
        ("post", CREATE, {"api_key": KEY, "model_name": "gpt-4o"}),
        ("post", CREATE, {"provider_id": "openai", "api_key": KEY}),
        (
            "post",
            CREATE,
            {"provider_id": "openai", "api_key": KEY, "model_name": "gpt-4o", "catalog_model_id": "x"},
        ),
        ("post", CREATE, {"provider_id": "openai", "api_key": LONG_KEY, "model_name": "gpt-4o"}),
        ("patch", f"{CREATE}/0123456789abcdef01234567", {"api_key": KEY, "model_name": "a", "catalog_model_id": "b"}),
        ("patch", f"{CREATE}/0123456789abcdef01234567", {"api_key": LONG_KEY}),
        ("post", AVAILABLE, {"api_key": KEY}),
        ("post", AVAILABLE, {"provider_id": "openai", "api_key": LONG_KEY}),
    ],
    ids=[
        "create-no-provider",
        "create-no-model",
        "create-both-models",
        "create-long-key",
        "update-both-models",
        "update-long-key",
        "available-no-provider",
        "available-long-key",
    ],
)
async def test_a_422_never_echoes_the_key(async_client, owner, method, url, body):
    _, headers = owner
    response = await getattr(async_client, method)(url, json=body, headers=headers)
    assert response.status_code == 422, response.text
    assert KEY not in response.text
    for error in response.json()["detail"]:
        assert set(error) <= {"loc", "msg", "type"}
        assert error["loc"] and error["msg"] and error["type"]


# 2. A disabled catalog model is refused everywhere


@pytest.mark.asyncio
async def test_a_turn_on_a_disabled_catalog_model_answers_the_old_422(owner, sonnet_disabled):
    user, _ = owner
    model = await UserCustomModel.create(
        user_id=user.id,
        display_name="Sonnet",
        provider_id="claude",
        catalog_model_id="claude-sonnet-5",
        model_name="claude-sonnet-5",
        encrypted_key="blob",
    )
    manager = MagicMock()
    with patch(
        "src.services.custom_model_service.get_custom_model_api_key",
        new=AsyncMock(return_value="sk-user"),
    ), patch("src.services.generate_answer.get_shared_llm_manager", return_value=manager):
        with pytest.raises(HTTPException) as caught:
            await build_custom_model_llm(model)
    assert caught.value.status_code == 422
    assert caught.value.detail == "Unknown model 'claude-sonnet-5' for provider 'claude'"
    manager.build_custom_client.assert_not_called()


@pytest.mark.asyncio
async def test_a_snapshot_row_named_by_a_disabled_catalog_entry_is_refused(owner, sonnet_disabled):
    user, _ = owner
    # Saved from the live list, before the back office disabled the entry.
    model = await UserCustomModel.create(
        user_id=user.id,
        display_name="Claude Sonnet 5",
        provider_id="claude",
        catalog_model_id="claude-sonnet-5-row",
        model_name="claude-sonnet-5",
        encrypted_key="blob",
    )
    with patch(
        "src.services.custom_model_service.get_custom_model_api_key",
        new=AsyncMock(return_value="sk-user"),
    ):
        with pytest.raises(HTTPException) as caught:
            await build_custom_model_llm(model)
    assert caught.value.status_code == 422


@pytest.mark.asyncio
async def test_a_removed_catalog_id_with_a_snapshot_model_still_runs(owner):
    user, _ = owner
    model = await UserCustomModel.create(
        user_id=user.id,
        display_name="Old",
        provider_id="openai",
        catalog_model_id="removed-catalog-id",
        model_name="gpt-4o",
        encrypted_key="blob",
    )
    manager = MagicMock()
    with patch(
        "src.services.custom_model_service.get_custom_model_api_key",
        new=AsyncMock(return_value="sk-user"),
    ), patch("src.services.generate_answer.get_shared_llm_manager", return_value=manager):
        await build_custom_model_llm(model)
    assert manager.build_custom_client.call_args.kwargs["model_name"] == "gpt-4o"


@pytest.mark.asyncio
async def test_a_row_on_a_model_outside_the_allowlist_is_refused(owner):
    user, _ = owner
    model = await UserCustomModel.create(
        user_id=user.id,
        display_name="Pro",
        provider_id="openai",
        catalog_model_id="gpt-5-pro",
        model_name="gpt-5-pro",
        encrypted_key="blob",
    )
    with pytest.raises(HTTPException) as caught:
        await build_custom_model_llm(model)
    assert caught.value.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reference",
    [{"catalog_model_id": "claude-sonnet-5"}, {"model_name": "claude-sonnet-5"}],
)
async def test_create_refuses_a_disabled_catalog_model(async_client, owner, sonnet_disabled, reference):
    _, headers = owner
    response = await async_client.post(
        CREATE, json={"provider_id": "claude", "api_key": KEY, **reference}, headers=headers
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "unknown_model"
    assert "claude-sonnet-5" not in response.text


@pytest.mark.asyncio
async def test_available_hides_a_disabled_catalog_model(async_client, owner, sonnet_disabled, monkeypatch):
    _, headers = owner
    _mock(
        monkeypatch,
        _list(
            {"id": "claude-sonnet-5", "display_name": "Claude Sonnet 5"},
            {"id": "claude-opus-4-8", "display_name": "Claude Opus 4.8"},
        ),
    )
    response = await async_client.post(
        AVAILABLE, json={"provider_id": "claude", "api_key": KEY}, headers=headers
    )
    assert response.status_code == 200, response.text
    assert [m["model_name"] for m in response.json()["models"]] == ["claude-opus-4-8"]


@pytest.mark.asyncio
async def test_the_catalog_keeps_disabled_entries_apart(sonnet_disabled):
    provider = await get_catalog_provider("claude")
    assert "claude-sonnet-5" not in {m.id for m in provider.models}
    assert "claude-sonnet-5" in {m.id for m in provider.disabled_models}


# 3 and 4. One allowlist, chat models only


@pytest.mark.asyncio
async def test_every_listed_model_can_be_saved(async_client, owner, monkeypatch):
    _, headers = owner
    _mock(
        monkeypatch,
        _list(
            {"id": "claude-opus-4-8", "display_name": "Claude Opus 4.8"},
            {"id": "claude-haiku-4-5-20251001", "display_name": "Claude Haiku 4.5"},
            {"id": "claude-brand-new", "display_name": "Claude Brand New"},
        ),
    )
    listed = await async_client.post(
        AVAILABLE, json={"provider_id": "claude", "api_key": KEY}, headers=headers
    )
    assert listed.status_code == 200, listed.text
    models = listed.json()["models"]
    assert "claude-brand-new" not in {m["model_name"] for m in models}
    for model in models:
        saved = await async_client.post(
            CREATE,
            json={"provider_id": "claude", "model_name": model["model_name"], "api_key": KEY},
            headers=headers,
        )
        assert saved.status_code == 201, saved.text
        assert saved.json()["display_name"] == model["display_name"]


@pytest.mark.asyncio
async def test_responses_only_openai_models_are_out(async_client, owner, monkeypatch):
    _, headers = owner
    _mock(
        monkeypatch,
        _list(
            {"id": "gpt-4o"},
            {"id": "gpt-5-pro"},
            {"id": "o3-pro"},
            {"id": "gpt-5.3-codex"},
            {"id": "o3-deep-research"},
            {"id": "computer-use-preview"},
        ),
    )
    listed = await async_client.post(
        AVAILABLE, json={"provider_id": "openai", "api_key": KEY}, headers=headers
    )
    assert [m["model_name"] for m in listed.json()["models"]] == ["gpt-4o"]
    for model_name in ("gpt-5-pro", "o3-pro", "gpt-5.3-codex"):
        saved = await async_client.post(
            CREATE,
            json={"provider_id": "openai", "model_name": model_name, "api_key": KEY},
            headers=headers,
        )
        assert saved.status_code == 422, model_name


@pytest.mark.asyncio
async def test_create_takes_exact_ids_only(async_client, owner):
    _, headers = owner
    saved = await async_client.post(
        CREATE,
        json={"provider_id": "openai", "model_name": "gpt-5.5-2099-01-01", "api_key": KEY},
        headers=headers,
    )
    assert saved.status_code == 422


@pytest.mark.asyncio
async def test_mistral_transcription_models_are_out(async_client, owner, monkeypatch):
    _, headers = owner
    _mock(
        monkeypatch,
        _list(
            {
                "id": "voxtral-small-latest",
                "name": "voxtral-small-2507",
                "capabilities": {"completion_chat": True, "audio_transcription": True},
            },
            {
                "id": "voxtral-mini-transcribe-2507",
                "capabilities": {"completion_chat": True},
            },
            {"id": "mistral-large-latest", "capabilities": {"completion_chat": True}},
        ),
    )
    listed = await async_client.post(
        AVAILABLE, json={"provider_id": "mistral", "api_key": KEY}, headers=headers
    )
    assert [m["model_name"] for m in listed.json()["models"]] == ["mistral-large-latest"]


@pytest.mark.parametrize(
    "model_name,chat",
    [
        ("gpt-5-pro", False),
        ("gpt-5.2-pro", False),
        ("o3-pro", False),
        ("gpt-5.3-codex", False),
        ("codex-mini-latest", False),
        ("o4-mini-deep-research", False),
        ("computer-use-preview", False),
        ("gpt-4o-transcribe", False),
        ("mistral-embed", False),
        ("gpt-5.5", True),
        ("claude-opus-4-8", True),
        ("mistral-small-latest", True),
        ("o3", True),
    ],
)
def test_is_chat_model_id(model_name, chat):
    assert is_chat_model_id(model_name) is chat


# 5. One name function


@pytest.mark.asyncio
async def test_dated_and_undated_ids_read_differently(async_client, owner, monkeypatch):
    _, headers = owner
    _mock(monkeypatch, _list({"id": "gpt-5.5"}, {"id": "gpt-5.5-2026-04-23"}))
    listed = await async_client.post(
        AVAILABLE, json={"provider_id": "openai", "api_key": KEY}, headers=headers
    )
    names = {m["model_name"]: m["display_name"] for m in listed.json()["models"]}
    assert names == {"gpt-5.5": "GPT-5.5", "gpt-5.5-2026-04-23": "GPT-5.5 (2026-04-23)"}
    saved = await async_client.post(
        CREATE,
        json={"provider_id": "openai", "catalog_model_id": "gpt-5.5-2026-04-23", "api_key": KEY},
        headers=headers,
    )
    assert saved.json()["display_name"] == "GPT-5.5 (2026-04-23)"


@pytest.mark.asyncio
async def test_mistral_aliases_collapse_on_the_latest_id(async_client, owner, monkeypatch):
    _, headers = owner
    _mock(
        monkeypatch,
        _list(
            {
                "id": "mistral-small-2603",
                "name": "mistral-small-2603",
                "aliases": ["mistral-small-latest"],
                "capabilities": {"completion_chat": True},
            },
            {
                "id": "mistral-small-latest",
                "name": "mistral-small-2603",
                "aliases": ["mistral-small-2603"],
                "capabilities": {"completion_chat": True},
                "max_context_length": 131072,
            },
        ),
    )
    listed = await async_client.post(
        AVAILABLE, json={"provider_id": "mistral", "api_key": KEY}, headers=headers
    )
    models = listed.json()["models"]
    assert [m["model_name"] for m in models] == ["mistral-small-latest"]
    assert models[0]["display_name"] == "Mistral Small (latest)"
    saved = await async_client.post(
        CREATE,
        json={"provider_id": "mistral", "model_name": "mistral-small-latest", "api_key": KEY},
        headers=headers,
    )
    assert saved.json()["display_name"] == models[0]["display_name"]


def test_name_order_snapshot_then_readable_provider_name_then_catalog():
    provider = CatalogProvider(
        id="no-snapshot-provider",
        display_name="Test",
        base_url="https://example.invalid/v1",
        models=[CatalogModel(id="m-1", display_name="Catalog M1", model_name="m-1")],
    )
    assert derive_display_name(provider, "m-1", "Provider M1") == "Provider M1"
    assert derive_display_name(provider, "m-1", "m-1") == "Catalog M1"
    assert derive_display_name(provider, "m-1", "lowercase-id-like") == "Catalog M1"
    assert derive_display_name(provider, "m-1") == "Catalog M1"
    assert is_readable_name("GPT 5") and is_readable_name("Mistral")
    assert not is_readable_name("mistral-small-2603")


# 6. Names unique per user, index migration


@pytest.mark.asyncio
async def test_a_derived_name_another_row_holds_gets_the_id(async_client, owner):
    user, headers = owner
    await UserCustomModel.create(
        user_id=user.id,
        display_name="GPT-4o",
        provider_id="mistral",
        catalog_model_id="mistral-small-latest",
        model_name="mistral-small-latest",
        encrypted_key="blob",
    )
    saved = await async_client.post(
        CREATE,
        json={"provider_id": "openai", "model_name": "gpt-4o", "api_key": KEY},
        headers=headers,
    )
    assert saved.status_code == 201, saved.text
    assert saved.json()["display_name"] == "GPT-4o (gpt-4o)"


@pytest.fixture
async def scratch():
    collection = get_collection("user_custom_models_index_fix_test")
    await collection.drop()
    yield collection
    await collection.drop()


async def _index_names(collection) -> set[str]:
    return {index["name"] async for index in collection.list_indexes()}


async def _legacy_index(collection):
    await collection.create_index(
        [("user_id", 1), ("display_name", 1)],
        name=LEGACY_CUSTOM_MODEL_DISPLAY_NAME_INDEX,
        unique=True,
        partialFilterExpression={"deleted_at": None},
    )


@pytest.mark.asyncio
async def test_duplicates_keep_the_old_index(scratch, caplog):
    await _legacy_index(scratch)
    row = {"user_id": "u1", "provider_id": "openai", "model_name": "gpt-4o", "deleted_at": None}
    await scratch.insert_many([dict(row, display_name="A"), dict(row, display_name="B")])
    caplog.set_level(logging.INFO)

    await ensure_custom_model_unique_index(scratch)

    names = await _index_names(scratch)
    assert LEGACY_CUSTOM_MODEL_DISPLAY_NAME_INDEX in names
    assert CUSTOM_MODEL_UNIQUE_INDEX not in names
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "reason=duplicate_rows" in warnings[0]


@pytest.mark.asyncio
async def test_any_build_failure_keeps_the_old_index_and_startup_goes_on(caplog):
    collection = MagicMock()
    collection.create_index = AsyncMock(
        side_effect=OperationFailure("Cannot build index", code=67)
    )
    collection.drop_index = AsyncMock()
    caplog.set_level(logging.INFO)

    await ensure_custom_model_unique_index(collection)

    collection.drop_index.assert_not_awaited()
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "reason=build_failed code=67" in warnings[0]


@pytest.mark.asyncio
async def test_the_old_index_goes_only_after_the_new_one_exists(scratch):
    await _legacy_index(scratch)
    await ensure_custom_model_unique_index(scratch)
    names = await _index_names(scratch)
    assert CUSTOM_MODEL_UNIQUE_INDEX in names
    assert LEGACY_CUSTOM_MODEL_DISPLAY_NAME_INDEX not in names


# 7. Rate limit class


@pytest.mark.asyncio
async def test_available_uses_the_always_enforced_credentials_class(async_client, owner, monkeypatch):
    from src.services.request_rate_limiter import ALWAYS_ENFORCED_CLASSES

    _, headers = owner
    _mock(monkeypatch, _list())
    with patch("src.services.request_rate_limiter.check_or_raise", new=AsyncMock()) as check:
        response = await async_client.post(
            AVAILABLE, json={"provider_id": "openai", "api_key": KEY}, headers=headers
        )
    assert response.status_code == 200
    assert check.await_args.args[1] == "credentials"
    assert "credentials" in ALWAYS_ENFORCED_CLASSES


# 8. The provider call is bounded


@pytest.mark.asyncio
async def test_a_dripping_body_ends_at_the_deadline(async_client, owner, monkeypatch):
    _, headers = owner
    monkeypatch.setattr(provider_models_live, "LIVE_MODELS_TIMEOUT_S", 0.3)

    async def drip():
        yield b'{"data": ['
        for _ in range(50):
            await asyncio.sleep(0.1)
            yield b" "

    _mock(monkeypatch, lambda request: httpx.Response(200, content=drip()))
    loop = asyncio.get_running_loop()
    started = loop.time()
    response = await async_client.post(
        AVAILABLE, json={"provider_id": "openai", "api_key": KEY}, headers=headers
    )
    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "provider_unavailable"
    assert loop.time() - started < 2.0


@pytest.mark.asyncio
async def test_a_body_over_the_cap_is_refused(async_client, owner, monkeypatch):
    _, headers = owner
    monkeypatch.setattr(provider_models_live, "LIVE_MODELS_MAX_BYTES", 1000)
    _mock(monkeypatch, _list(*[{"id": f"gpt-4o-{n}"} for n in range(200)]))
    response = await async_client.post(
        AVAILABLE, json={"provider_id": "openai", "api_key": KEY}, headers=headers
    )
    assert response.status_code == 502
    assert "too large" in response.json()["detail"]["message"]


@pytest.mark.asyncio
async def test_a_rejected_key_logs_at_info(async_client, owner, monkeypatch, caplog):
    _, headers = owner
    caplog.set_level(logging.INFO)
    _mock(monkeypatch, lambda request: httpx.Response(401, json={"error": "no"}))
    response = await async_client.post(
        AVAILABLE, json={"provider_id": "openai", "api_key": KEY}, headers=headers
    )
    assert response.status_code == 502
    lines = [r for r in caplog.records if "custom_models.available.failed" in r.getMessage()]
    assert lines and all(r.levelno == logging.INFO for r in lines)


# 9. The provider YAML reaches every env at startup


@pytest.mark.asyncio
async def test_startup_applies_the_yaml_to_an_existing_catalog_without_touching_enabled():
    rows = CatalogProviderDoc.get_collection()
    await rows.update_one(
        {"catalog_id": "claude"},
        {
            "$set": {
                "display_name": "Claude",
                "models.$[sonnet].enabled": False,
                "models.$[sonnet].context_window": None,
            },
        },
        array_filters=[{"sonnet.catalog_model_id": "claude-sonnet-5"}],
    )
    await rows.update_one(
        {"catalog_id": "claude"},
        {
            "$push": {
                "models": {
                    "catalog_model_id": "back-office-only",
                    "display_name": "Back office only",
                    "model_name": "back-office-only",
                    "enabled": True,
                }
            }
        },
    )
    await rows.update_one(
        {"catalog_id": "claude"},
        {"$pull": {"models": {"catalog_model_id": "claude-opus-4-8"}}},
    )
    try:
        await ensure_provider_catalog_seeded()
        stored = await rows.find_one({"catalog_id": "claude"})
        models = {m["catalog_model_id"]: m for m in stored["models"]}
        assert stored["display_name"] == "Anthropic"
        assert models["claude-sonnet-5"]["enabled"] is False
        assert models["claude-sonnet-5"]["context_window"] == 1000000
        assert models["claude-opus-4-8"]["enabled"] is True
        assert "back-office-only" in models
    finally:
        await rows.update_one(
            {"catalog_id": "claude"},
            {"$set": {"models.$[sonnet].enabled": True}},
            array_filters=[{"sonnet.catalog_model_id": "claude-sonnet-5"}],
        )
        await rows.update_one(
            {"catalog_id": "claude"},
            {"$pull": {"models": {"catalog_model_id": "back-office-only"}}},
        )
        clear_provider_catalog_cache_for_tests()
