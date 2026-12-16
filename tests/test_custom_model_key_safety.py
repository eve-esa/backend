"""A user's own key: never in a log or an error row, and tested before it is replaced."""

import io
import logging

import httpx
import pytest

from src.database.models.user_custom_model import UserCustomModel
from src.observability.redaction import RedactionFilter
from src.services import provider_models_live
from src.services.custom_model_secrets import (
    clear_secret_cache_for_tests,
    get_custom_model_api_key,
)
from src.services.provider_catalog import clear_provider_catalog_cache_for_tests
from src.utils import redaction
from src.utils.error_logger import ErrorLogger
from src.utils.redaction import redact_secrets, remember_secret
from tests.utils.cleaner import cleanup_models
from tests.utils.utils import create_test_user_and_token

# No prefix, like a Mistral key: no pattern recognises it.
OLD_KEY = "Qw7RtY2uIoP9aSdF4gHjKl1ZxCvBnM0e"
NEW_KEY = "Zx3CvB8nMq5WeR1tYuI6oPaS0dFgHj2k"


@pytest.fixture(autouse=True)
def _fresh_caches():
    clear_secret_cache_for_tests()
    clear_provider_catalog_cache_for_tests()
    yield
    clear_secret_cache_for_tests()
    clear_provider_catalog_cache_for_tests()


class _ProviderError(Exception):
    def __init__(self, key: str):
        super().__init__(f"401: key {key} is not valid")
        self.body = {"message": f"key {key} is not valid"}


def _log_output(error: Exception) -> str:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(RedactionFilter())
    log = logging.Logger("agents.graphs.deep.middleware")
    log.addHandler(handler)
    try:
        raise error
    except Exception as exc:
        log.warning("Model %s failed (%s: %s)", "m", type(exc).__name__, exc, exc_info=True)
    return stream.getvalue()


@pytest.mark.no_db
def test_a_key_the_provider_repeats_is_not_logged_or_stored():
    error = _ProviderError(OLD_KEY)
    assert OLD_KEY in _log_output(error)  # no pattern catches it

    remember_secret(OLD_KEY)

    logged = _log_output(error)
    assert OLD_KEY not in logged
    assert "is not valid" in logged
    row = ErrorLogger()._create_error_document(
        error, f"failed with {OLD_KEY}", kind="fallback", error_extra={"note": OLD_KEY}
    )
    assert OLD_KEY not in repr(row.model_dump())
    assert "is not valid" in row.error["message"]


@pytest.mark.no_db
def test_short_values_are_ignored_and_the_list_is_bounded():
    remember_secret("satellite")
    remember_secret(None)
    assert redact_secrets("a satellite image") == "a satellite image"

    for number in range(redaction._KNOWN_SECRETS_MAX + 5):
        remember_secret(f"user-key-number-{number:04d}")
    assert len(redaction._known_secrets) == redaction._KNOWN_SECRETS_MAX


@pytest.mark.no_db
def test_a_key_that_starts_with_another_is_replaced_whole():
    remember_secret(OLD_KEY + "TAIL")
    remember_secret(OLD_KEY)
    assert "TAIL" not in redact_secrets(f"key {OLD_KEY}TAIL refused")


@pytest.mark.no_db
@pytest.mark.asyncio
async def test_reading_a_stored_key_for_a_turn_masks_it(monkeypatch):
    monkeypatch.setattr(
        "src.services.custom_model_secrets._cipher.decrypt", lambda *_args: OLD_KEY
    )
    model = UserCustomModel.model_construct(
        id="m1", user_id="u1", provider_id="mistral", encrypted_key="blob", secret_arn=None
    )
    for _ in range(2):  # decrypted, then from the cache
        redaction.clear_known_secrets_for_tests()
        assert await get_custom_model_api_key(model) == OLD_KEY
        assert OLD_KEY not in redact_secrets(f"key {OLD_KEY} refused")


@pytest.fixture
async def saved_model(async_client, monkeypatch):
    # CI has no encryption key: a readable stand-in, so the stored key can be compared.
    cipher = "src.services.custom_model_secrets._cipher"
    monkeypatch.setattr(f"{cipher}.encrypt", lambda key, _context: f"blob:{key}")
    monkeypatch.setattr(
        f"{cipher}.decrypt", lambda blob, _context: blob.removeprefix("blob:")
    )
    user, token = await create_test_user_and_token()
    headers = {"Authorization": f"Bearer {token}"}
    created = await async_client.post(
        "/users/custom-models",
        json={
            "provider_id": "openai",
            "catalog_model_id": "gpt-5.4-2026-03-05",
            "api_key": OLD_KEY,
        },
        headers=headers,
    )
    assert created.status_code == 201, created.text
    yield created.json()["id"], headers
    await UserCustomModel.delete_many({"user_id": user.id})
    await cleanup_models([user])


async def _stored_key(model_id: str) -> str:
    clear_secret_cache_for_tests()
    return await get_custom_model_api_key(await UserCustomModel.find_by_id(model_id))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_status, status, stored",
    [
        (401, 502, OLD_KEY),
        (403, 502, OLD_KEY),
        (200, 200, NEW_KEY),
        # A provider that is down says nothing about the key.
        (503, 200, NEW_KEY),
    ],
)
async def test_a_new_key_is_tested_before_it_replaces_the_old_one(
    async_client, saved_model, monkeypatch, provider_status, status, stored
):
    model_id, headers = saved_model
    sent: list[str] = []

    def provider(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["authorization"])
        return httpx.Response(provider_status, json={"data": [], "echo": NEW_KEY})

    monkeypatch.setattr(
        provider_models_live, "_TRANSPORT", httpx.MockTransport(provider)
    )
    response = await async_client.patch(
        f"/users/custom-models/{model_id}", json={"api_key": NEW_KEY}, headers=headers
    )

    assert response.status_code == status, response.text
    assert sent == [f"Bearer {NEW_KEY}"]
    assert NEW_KEY not in response.text
    if status == 502:
        assert response.json()["detail"]["code"] == "provider_rejected_key"
    assert await _stored_key(model_id) == stored
