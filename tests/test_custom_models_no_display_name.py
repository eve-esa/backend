"""Custom models without a user-typed name: the backend derives it.

Covers the create and update contract, the (user, provider, model_name) unique
index and its migration, and a turn on a model that is not in the catalog.
"""

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.database.indexes import (
    CUSTOM_MODEL_UNIQUE_INDEX,
    LEGACY_CUSTOM_MODEL_DISPLAY_NAME_INDEX,
    ensure_custom_model_unique_index,
)
from src.database.models.user_custom_model import UserCustomModel
from src.database.mongo import get_collection
from src.services.custom_model_secrets import clear_secret_cache_for_tests
from src.services.custom_model_service import (
    build_custom_model_llm,
    to_custom_model_public,
)
from src.services.provider_catalog import (
    clear_provider_catalog_cache_for_tests,
    get_model_metadata,
)
from tests.utils.cleaner import cleanup_models
from tests.utils.utils import create_test_user_and_token

URL = "/users/custom-models"
KEY = "sk-test-key-no-name"
# In the models.dev snapshot, not in provider_models.yaml.
SNAPSHOT_ONLY = "gpt-4o"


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


@pytest.mark.asyncio
async def test_create_with_model_name_from_the_snapshot(async_client, owner):
    user, headers = owner
    assert get_model_metadata("openai", SNAPSHOT_ONLY) is not None

    response = await async_client.post(
        URL,
        json={"provider_id": "openai", "model_name": SNAPSHOT_ONLY, "api_key": KEY},
        headers=headers,
    )

    assert response.status_code == 201, response.text
    body = response.json()
    expected = get_model_metadata("openai", SNAPSHOT_ONLY)["display_name"]
    assert body["display_name"] == expected
    assert body["model_display_name"] == expected
    assert body["model_name"] == SNAPSHOT_ONLY
    assert body["catalog_model_id"] == SNAPSHOT_ONLY
    assert body["provider_display_name"] == "OpenAI"
    row = await UserCustomModel.find_by_id(body["id"])
    assert row.model_name == SNAPSHOT_ONLY
    assert row.display_name == expected


@pytest.mark.asyncio
async def test_create_with_catalog_model_id_derives_the_name(async_client, owner):
    _, headers = owner
    response = await async_client.post(
        URL,
        json={
            "provider_id": "openai",
            "catalog_model_id": "gpt-5.4-2026-03-05",
            "api_key": KEY,
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    body = response.json()
    # The snapshot names the dated id like the undated gpt-5.4, so it carries its date.
    assert body["display_name"] == "GPT-5.4 (2026-03-05)"
    assert body["catalog_model_id"] == "gpt-5.4-2026-03-05"
    assert body["model_name"] == "gpt-5.4-2026-03-05"


@pytest.mark.asyncio
async def test_model_name_of_a_catalog_model_keeps_the_catalog_id(async_client, owner):
    _, headers = owner
    response = await async_client.post(
        URL,
        json={"provider_id": "claude", "model_name": "claude-sonnet-5", "api_key": KEY},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    assert response.json()["catalog_model_id"] == "claude-sonnet-5"
    assert response.json()["provider_display_name"] == "Anthropic"


@pytest.mark.asyncio
async def test_display_name_sent_by_the_client_is_ignored(async_client, owner):
    _, headers = owner
    response = await async_client.post(
        URL,
        json={
            "provider_id": "openai",
            "model_name": SNAPSHOT_ONLY,
            "display_name": "Typed by hand",
            "api_key": KEY,
        },
        headers=headers,
    )
    assert response.status_code == 201
    assert response.json()["display_name"] != "Typed by hand"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"model_name": SNAPSHOT_ONLY, "catalog_model_id": "gpt-5.4-2026-03-05"},
        {"model_name": "   "},
    ],
)
async def test_exactly_one_model_reference_is_required(async_client, owner, extra):
    _, headers = owner
    response = await async_client.post(
        URL, json={"provider_id": "openai", "api_key": KEY, **extra}, headers=headers
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_unknown_model_name_is_422_unknown_model(async_client, owner):
    _, headers = owner
    response = await async_client.post(
        URL,
        json={"provider_id": "openai", "model_name": "no-such-model-1", "api_key": KEY},
        headers=headers,
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "unknown_model"


@pytest.mark.asyncio
async def test_duplicate_is_409_without_an_error_log(async_client, owner, caplog):
    _, headers = owner
    first = await async_client.post(
        URL,
        json={"provider_id": "openai", "catalog_model_id": "gpt-5.4-2026-03-05", "api_key": KEY},
        headers=headers,
    )
    assert first.status_code == 201
    caplog.clear()
    caplog.set_level(logging.DEBUG)

    second = await async_client.post(
        URL,
        json={"provider_id": "openai", "model_name": "gpt-5.4-2026-03-05", "api_key": KEY},
        headers=headers,
    )

    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "custom_model_exists"
    assert second.json()["detail"]["message"]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.asyncio
async def test_race_past_the_precheck_is_409_without_an_error_log(async_client, owner, caplog):
    """Two creates that both pass the read check: the unique index decides."""
    _, headers = owner
    first = await async_client.post(
        URL,
        json={"provider_id": "openai", "model_name": SNAPSHOT_ONLY, "api_key": KEY},
        headers=headers,
    )
    assert first.status_code == 201
    caplog.clear()
    caplog.set_level(logging.DEBUG)
    with patch(
        "src.services.custom_model_service.find_active_duplicate",
        new=AsyncMock(return_value=None),
    ):
        second = await async_client.post(
            URL,
            json={"provider_id": "openai", "model_name": SNAPSHOT_ONLY, "api_key": KEY},
            headers=headers,
        )
    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "custom_model_exists"
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.asyncio
async def test_same_model_can_be_added_again_after_a_delete(async_client, owner):
    _, headers = owner
    payload = {"provider_id": "openai", "model_name": SNAPSHOT_ONLY, "api_key": KEY}
    first = await async_client.post(URL, json=payload, headers=headers)
    with patch("src.routers.custom_model.delete_custom_model_secret", new=AsyncMock()):
        deleted = await async_client.delete(f"{URL}/{first.json()['id']}", headers=headers)
    assert deleted.status_code == 204
    again = await async_client.post(URL, json=payload, headers=headers)
    assert again.status_code == 201


@pytest.mark.asyncio
async def test_same_model_name_on_two_providers_is_allowed(async_client, owner):
    user, headers = owner
    await UserCustomModel.create(
        user_id=user.id,
        display_name="Other provider",
        provider_id="mistral",
        catalog_model_id=SNAPSHOT_ONLY,
        model_name=SNAPSHOT_ONLY,
    )
    response = await async_client.post(
        URL,
        json={"provider_id": "openai", "model_name": SNAPSHOT_ONLY, "api_key": KEY},
        headers=headers,
    )
    assert response.status_code == 201


@pytest.mark.asyncio
async def test_update_ignores_display_name_and_changes_the_model(
    async_client, owner, monkeypatch
):
    _, headers = owner
    monkeypatch.setattr("src.routers.custom_model.ensure_key_accepted", AsyncMock())
    created = await async_client.post(
        URL,
        json={"provider_id": "openai", "catalog_model_id": "gpt-5.4-2026-03-05", "api_key": KEY},
        headers=headers,
    )
    model_id = created.json()["id"]
    original_name = created.json()["display_name"]

    renamed = await async_client.patch(
        f"{URL}/{model_id}", json={"display_name": "Renamed"}, headers=headers
    )
    assert renamed.status_code == 200
    assert renamed.json()["display_name"] == original_name

    moved = await async_client.patch(
        f"{URL}/{model_id}", json={"model_name": SNAPSHOT_ONLY}, headers=headers
    )
    assert moved.status_code == 200, moved.text
    assert moved.json()["model_name"] == SNAPSHOT_ONLY
    assert moved.json()["display_name"] == get_model_metadata("openai", SNAPSHOT_ONLY)["display_name"]

    back = await async_client.patch(
        f"{URL}/{model_id}",
        json={"catalog_model_id": "gpt-5.5-2026-04-23", "api_key": "sk-rotated"},
        headers=headers,
    )
    assert back.status_code == 200
    assert back.json()["model_name"] == "gpt-5.5-2026-04-23"

    unknown = await async_client.patch(
        f"{URL}/{model_id}", json={"model_name": "no-such-model-1"}, headers=headers
    )
    assert unknown.status_code == 422
    assert unknown.json()["detail"]["code"] == "unknown_model"


@pytest.mark.asyncio
async def test_update_onto_an_existing_model_is_409(async_client, owner, caplog):
    _, headers = owner
    await async_client.post(
        URL,
        json={"provider_id": "openai", "model_name": SNAPSHOT_ONLY, "api_key": KEY},
        headers=headers,
    )
    other = await async_client.post(
        URL,
        json={"provider_id": "openai", "catalog_model_id": "gpt-5.4-2026-03-05", "api_key": KEY},
        headers=headers,
    )
    caplog.clear()
    caplog.set_level(logging.DEBUG)
    response = await async_client.patch(
        f"{URL}/{other.json()['id']}", json={"model_name": SNAPSHOT_ONLY}, headers=headers
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "custom_model_exists"
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.asyncio
async def test_existing_rows_keep_their_stored_display_name(owner):
    user, _ = owner
    model = await UserCustomModel.create(
        user_id=user.id,
        display_name="My OpenAI",
        provider_id="openai",
        catalog_model_id="gpt-5.4-2026-03-05",
        model_name="gpt-5.4-2026-03-05",
        encrypted_key="blob",
    )
    public = await to_custom_model_public(model)
    assert public.display_name == "My OpenAI"
    assert public.model_display_name == "GPT-5.4 (2026-03-05)"


@pytest.mark.asyncio
async def test_a_turn_on_a_model_outside_the_catalog_uses_the_row_model_name(owner):
    user, _ = owner
    model = await UserCustomModel.create(
        user_id=user.id,
        display_name="GPT-4o",
        provider_id="openai",
        catalog_model_id=SNAPSHOT_ONLY,
        model_name=SNAPSHOT_ONLY,
        encrypted_key="blob",
    )
    manager = MagicMock()
    with patch(
        "src.services.custom_model_service.get_custom_model_api_key",
        new=AsyncMock(return_value="sk-user"),
    ), patch(
        "src.services.generate_answer.get_shared_llm_manager", return_value=manager
    ):
        await build_custom_model_llm(model)

    manager.build_custom_client.assert_called_once_with(
        base_url="https://api.openai.com/v1",
        model_name=SNAPSHOT_ONLY,
        api_key="sk-user",
    )
    public = await to_custom_model_public(model)
    assert public.model_display_name == get_model_metadata("openai", SNAPSHOT_ONLY)["display_name"]
    assert public.provider_display_name == "OpenAI"


@pytest.mark.asyncio
async def test_agentic_turn_resolves_a_model_outside_the_catalog(owner):
    """The runner's entry point, as a turn reaches it, not only the builder."""
    from src.schemas.generation_request import GenerationRequest
    from src.services.agents.core.runner import _resolve_agentic_llm_client

    user, _ = owner
    model = await UserCustomModel.create(
        user_id=user.id,
        display_name="GPT-4o",
        provider_id="openai",
        catalog_model_id=SNAPSHOT_ONLY,
        model_name=SNAPSHOT_ONLY,
        encrypted_key="blob",
    )
    manager = MagicMock()
    with patch(
        "src.services.custom_model_service.get_custom_model_api_key",
        new=AsyncMock(return_value="sk-user"),
    ), patch(
        "src.services.generate_answer.get_shared_llm_manager", return_value=manager
    ):
        llm, prompts = await _resolve_agentic_llm_client(
            GenerationRequest(query="hi", custom_model_id=model.id), user_id=user.id
        )
    assert llm is manager.build_custom_client.return_value
    assert manager.build_custom_client.call_args.kwargs["model_name"] == SNAPSHOT_ONLY
    assert prompts["custom_model_name"] == SNAPSHOT_ONLY


@pytest.mark.asyncio
async def test_a_turn_on_a_catalog_model_follows_the_catalog_model_name(owner):
    user, _ = owner
    model = await UserCustomModel.create(
        user_id=user.id,
        display_name="Sonnet",
        provider_id="claude",
        catalog_model_id="claude-sonnet-5",
        model_name="stale-name",
        encrypted_key="blob",
    )
    manager = MagicMock()
    with patch(
        "src.services.custom_model_service.get_custom_model_api_key",
        new=AsyncMock(return_value="sk-user"),
    ), patch(
        "src.services.generate_answer.get_shared_llm_manager", return_value=manager
    ):
        await build_custom_model_llm(model)
    assert manager.build_custom_client.call_args.kwargs["model_name"] == "claude-sonnet-5"


# Index migration, on a scratch collection so the shared one is left alone.


@pytest.fixture
async def scratch():
    collection = get_collection("user_custom_models_index_test")
    await collection.drop()
    yield collection
    await collection.drop()


async def _index_names(collection) -> set[str]:
    return {index["name"] async for index in collection.list_indexes()}


@pytest.mark.asyncio
async def test_index_migration_drops_the_display_name_index(scratch):
    await scratch.create_index(
        [("user_id", 1), ("display_name", 1)],
        name=LEGACY_CUSTOM_MODEL_DISPLAY_NAME_INDEX,
        unique=True,
        partialFilterExpression={"deleted_at": None},
    )
    await ensure_custom_model_unique_index(scratch)
    names = await _index_names(scratch)
    assert LEGACY_CUSTOM_MODEL_DISPLAY_NAME_INDEX not in names
    assert CUSTOM_MODEL_UNIQUE_INDEX in names
    # Idempotent: a second worker or a restart runs it again.
    await ensure_custom_model_unique_index(scratch)


@pytest.mark.asyncio
async def test_index_migration_skips_on_duplicates_without_crashing(scratch, caplog):
    row = {
        "user_id": "u1",
        "provider_id": "openai",
        "model_name": "gpt-4o",
        "deleted_at": None,
    }
    await scratch.insert_many([dict(row, display_name="A"), dict(row, display_name="B")])
    await scratch.insert_one(dict(row, display_name="C", deleted_at="2026-01-01"))
    caplog.set_level(logging.INFO)

    await ensure_custom_model_unique_index(scratch)

    assert CUSTOM_MODEL_UNIQUE_INDEX not in await _index_names(scratch)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("custom_models.unique_index_skipped" in r.getMessage() for r in warnings)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    await scratch.delete_one({"display_name": "B"})
    await ensure_custom_model_unique_index(scratch)
    assert CUSTOM_MODEL_UNIQUE_INDEX in await _index_names(scratch)
