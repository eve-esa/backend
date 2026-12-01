"""Live model list of a catalog provider, read with the user's own API key.

Only ``<catalog base_url>/models`` is called, never a URL from the client, and
redirects are not followed, so the key reaches nothing but the catalog host.
The key is never stored or logged, and no provider text reaches the caller:
an error body can echo the key back.
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from src.schemas.custom_model import AvailableModel
from src.services.provider_catalog import (
    METADATA_FIELDS,
    CatalogProvider,
    get_model_metadata,
)

logger = logging.getLogger(__name__)

LIVE_MODELS_TIMEOUT_S = 10.0
ANTHROPIC_HOST = "api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
MISTRAL_HOST = "api.mistral.ai"
_RETIRED_LIFECYCLES = {"deprecated", "retired"}

# Tests swap in an httpx.MockTransport. None is the default network transport.
_TRANSPORT: Optional[httpx.AsyncBaseTransport] = None


class ProviderModelsError(Exception):
    """The provider refused the key or could not list its models."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _unavailable(reason: str) -> ProviderModelsError:
    return ProviderModelsError(
        "provider_unavailable",
        f"The provider could not list its models ({reason}).",
    )


def _host(base_url: str) -> str:
    return (urlparse(base_url).hostname or "").lower()


def _request_parts(provider: CatalogProvider, api_key: str) -> tuple[dict, dict]:
    if _host(provider.base_url) == ANTHROPIC_HOST:
        headers = {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION}
        return headers, {"limit": "1000"}
    return {"Authorization": f"Bearer {api_key}"}, {}


async def _fetch_entries(provider: CatalogProvider, api_key: str) -> list[dict]:
    headers, params = _request_parts(provider, api_key)
    url = f"{provider.base_url.rstrip('/')}/models"
    try:
        async with httpx.AsyncClient(
            timeout=LIVE_MODELS_TIMEOUT_S,
            follow_redirects=False,
            transport=_TRANSPORT,
        ) as client:
            response = await client.get(url, headers=headers, params=params)
    except httpx.TimeoutException:
        raise _unavailable("timeout") from None
    except httpx.HTTPError:
        raise _unavailable("connection error") from None

    status = response.status_code
    if status in (401, 403):
        raise ProviderModelsError(
            "provider_rejected_key",
            f"The provider did not accept this API key (HTTP {status}).",
        )
    if status != 200:
        raise _unavailable(f"HTTP {status}")
    try:
        body = response.json()
    except ValueError:
        raise _unavailable("HTTP 200, body is not JSON") from None
    if not isinstance(body, dict) or "error" in body or body.get("type") == "error":
        raise _unavailable("HTTP 200, error body")
    data = body.get("data")
    if not isinstance(data, list):
        raise _unavailable("HTTP 200, no model list")
    return [item for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)]


def _lifecycle_state(entry: dict) -> str:
    lifecycle = entry.get("lifecycle")
    if isinstance(lifecycle, dict):
        lifecycle = lifecycle.get("status") or lifecycle.get("state")
    return lifecycle.lower() if isinstance(lifecycle, str) else ""


def _keep(kind: str, entry: dict, provider: CatalogProvider, catalog_names: set[str]) -> bool:
    model_id = entry["id"]
    if kind == "anthropic":
        return _lifecycle_state(entry) not in _RETIRED_LIFECYCLES
    if kind == "mistral":
        capabilities = entry.get("capabilities")
        chat = isinstance(capabilities, dict) and capabilities.get("completion_chat") is True
        return chat and not entry.get("deprecation")
    # OpenAI and any other provider answer every model kind (embeddings, audio,
    # images). The snapshot holds chat models only, so it is the filter.
    return model_id in catalog_names or get_model_metadata(provider.id, model_id) is not None


def _positive_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _provider_name(kind: str, entry: dict) -> Optional[str]:
    field = {"anthropic": "display_name", "mistral": "name"}.get(kind)
    name = entry.get(field) if field else None
    if not isinstance(name, str) or not name.strip() or name.strip() == entry["id"]:
        return None
    return name.strip()


def _provider_window(kind: str, entry: dict) -> Optional[int]:
    field = {"anthropic": "max_input_tokens", "mistral": "max_context_length"}.get(kind)
    return _positive_int(entry.get(field)) if field else None


def _kind(provider: CatalogProvider) -> str:
    host = _host(provider.base_url)
    if host == ANTHROPIC_HOST:
        return "anthropic"
    if host == MISTRAL_HOST:
        return "mistral"
    return "openai"


async def list_available_models(
    provider: CatalogProvider, api_key: str
) -> list[AvailableModel]:
    """Chat models the key can use on this provider, sorted by display name.

    Raises :class:`ProviderModelsError` with ``provider_rejected_key`` or
    ``provider_unavailable``.
    """
    kind = _kind(provider)
    try:
        entries = await _fetch_entries(provider, api_key)
    except ProviderModelsError as exc:
        logger.warning(
            "custom_models.available.failed provider=%s code=%s reason=%s",
            provider.id,
            exc.code,
            exc.message,
        )
        raise

    catalog_by_name = {model.model_name: model for model in provider.models}
    models: dict[str, AvailableModel] = {}
    for entry in entries:
        model_name = entry["id"]
        if model_name in models or not _keep(kind, entry, provider, set(catalog_by_name)):
            continue
        snapshot = get_model_metadata(provider.id, model_name) or {}
        catalog_model = catalog_by_name.get(model_name)
        display_name = (
            _provider_name(kind, entry)
            or snapshot.get("display_name")
            or (catalog_model.display_name if catalog_model else None)
            or model_name
        )
        fields = {field: snapshot.get(field) for field in METADATA_FIELDS}
        fields["context_window"] = _provider_window(kind, entry) or fields["context_window"]
        models[model_name] = AvailableModel(
            model_name=model_name, display_name=display_name, **fields
        )
    return sorted(
        models.values(),
        key=lambda model: (model.display_name.casefold(), model.model_name),
    )
