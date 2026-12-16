"""Live model list of a catalog provider, read with the user's own API key.

Only ``<catalog base_url>/models`` is called, never a URL from the client, and
redirects are not followed, so the key reaches nothing but the catalog host.
The key is never stored or logged, and no provider text reaches the caller:
an error body can echo the key back.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from src.schemas.custom_model import AvailableModel
from src.services.custom_model_allowlist import NameBook
from src.services.provider_catalog import (
    METADATA_FIELDS,
    CatalogProvider,
    get_model_metadata,
)
from src.utils.redaction import remember_secret

logger = logging.getLogger(__name__)

# One deadline for the whole call (connect, headers, body): httpx's own timeout
# is per phase, so a host that drips the body would outlive it.
LIVE_MODELS_TIMEOUT_S = 10.0
# The three providers answer well under 100 KB. More is not a model list.
LIVE_MODELS_MAX_BYTES = 2 * 1024 * 1024
ANTHROPIC_HOST = "api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
MISTRAL_HOST = "api.mistral.ai"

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


def _kind(provider: CatalogProvider) -> str:
    host = _host(provider.base_url)
    if host == ANTHROPIC_HOST:
        return "anthropic"
    if host == MISTRAL_HOST:
        return "mistral"
    return "openai"


def _request_parts(kind: str, api_key: str) -> tuple[dict, dict]:
    if kind == "anthropic":
        headers = {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION}
        return headers, {"limit": "1000"}
    return {"Authorization": f"Bearer {api_key}"}, {}


async def _get_body(url: str, headers: dict, params: dict) -> bytes:
    async with httpx.AsyncClient(
        timeout=LIVE_MODELS_TIMEOUT_S,
        follow_redirects=False,
        transport=_TRANSPORT,
    ) as client:
        async with client.stream("GET", url, headers=headers, params=params) as response:
            status = response.status_code
            if status in (401, 403):
                raise ProviderModelsError(
                    "provider_rejected_key",
                    f"The provider did not accept this API key (HTTP {status}).",
                )
            if status != 200:
                raise _unavailable(f"HTTP {status}")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > LIVE_MODELS_MAX_BYTES:
                    raise _unavailable("HTTP 200, body too large")
            return bytes(body)


async def _fetch_entries(provider: CatalogProvider, kind: str, api_key: str) -> list[dict]:
    headers, params = _request_parts(kind, api_key)
    url = f"{provider.base_url.rstrip('/')}/models"
    try:
        raw = await asyncio.wait_for(
            _get_body(url, headers, params), timeout=LIVE_MODELS_TIMEOUT_S
        )
    except (asyncio.TimeoutError, httpx.TimeoutException):
        raise _unavailable("timeout") from None
    except httpx.HTTPError:
        raise _unavailable("connection error") from None
    try:
        body = json.loads(raw)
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


def _provider_side_ok(kind: str, entry: dict) -> bool:
    """What the provider itself says about the entry, before the allowlist."""
    if kind == "anthropic":
        # Anthropic marks state in `lifecycle`. An entry without one is kept:
        # the list endpoint omits the field on some API versions.
        return _lifecycle_state(entry) in ("", "active")
    if kind == "mistral":
        capabilities = entry.get("capabilities")
        if not isinstance(capabilities, dict):
            return False
        chat = capabilities.get("completion_chat") is True
        transcription = capabilities.get("audio_transcription") is True
        return chat and not transcription and not entry.get("deprecation")
    return True


def _positive_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


_NAME_FIELD = {"anthropic": "display_name", "mistral": "name"}
_WINDOW_FIELD = {"anthropic": "max_input_tokens", "mistral": "max_context_length"}


def _alias_groups(kind: str, entries: list[dict]) -> list[tuple[set[str], list[dict]]]:
    """Entries that name one model, merged: Mistral lists an alias
    (`mistral-small-latest`) next to its target, linked by `name` and `aliases`."""
    parent: dict[str, str] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def link(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    for entry in entries:
        find(entry["id"])
        if kind != "mistral":
            continue
        name = entry.get("name")
        if isinstance(name, str) and name.strip() and not any(c.isspace() for c in name):
            link(entry["id"], name.strip())
        for alias in entry.get("aliases") or []:
            if isinstance(alias, str) and alias.strip():
                link(entry["id"], alias.strip())

    groups: dict[str, tuple[set[str], list[dict]]] = {}
    for item in list(parent):
        groups.setdefault(find(item), (set(), []))[0].add(item)
    for entry in entries:
        groups[find(entry["id"])][1].append(entry)
    return list(groups.values())


def _pick(ids: set[str], entries: list[dict], allowed: set[str]) -> Optional[str]:
    """The id a group is saved under: a `*-latest` alias first, then a listed id."""
    candidates = sorted(ids & allowed)
    if not candidates:
        return None
    listed = {entry["id"] for entry in entries}
    candidates.sort(key=lambda name: (not name.endswith("-latest"), name not in listed, name))
    return candidates[0]


async def list_available_models(
    provider: CatalogProvider, api_key: str
) -> list[AvailableModel]:
    """Chat models the key can use on this provider and that create accepts,
    sorted by display name.

    Raises :class:`ProviderModelsError` with ``provider_rejected_key`` or
    ``provider_unavailable``.
    """
    kind = _kind(provider)
    remember_secret(api_key)
    try:
        entries = await _fetch_entries(provider, kind, api_key)
    except ProviderModelsError as exc:
        # A typo in a key is the user's, not a fault: INFO. WARNING for a provider that fails.
        level = logging.INFO if exc.code == "provider_rejected_key" else logging.WARNING
        logger.log(
            level,
            "custom_models.available.failed provider=%s code=%s reason=%s",
            provider.id,
            exc.code,
            exc.message,
        )
        raise

    book = NameBook(provider)
    kept = [entry for entry in entries if _provider_side_ok(kind, entry)]
    models: dict[str, AvailableModel] = {}
    for ids, group in _alias_groups(kind, kept):
        model_name = _pick(ids, group, book.allowed)
        if model_name is None or model_name in models:
            continue
        own = next((e for e in group if e["id"] == model_name), group[0])
        live_name = own.get(_NAME_FIELD[kind]) if kind in _NAME_FIELD else None
        snapshot = get_model_metadata(provider.id, model_name) or {}
        fields = {field: snapshot.get(field) for field in METADATA_FIELDS}
        window_field = _WINDOW_FIELD.get(kind)
        fields["context_window"] = (
            _positive_int(own.get(window_field)) if window_field else None
        ) or fields["context_window"]
        models[model_name] = AvailableModel(
            model_name=model_name,
            display_name=book.name_for(model_name, live_name),
            **fields,
        )
    _dedupe_names(models.values())
    return sorted(
        models.values(),
        key=lambda model: (model.display_name.casefold(), model.model_name),
    )


async def ensure_key_accepted(provider: CatalogProvider, api_key: str) -> None:
    """Raise ``provider_rejected_key`` when the provider refuses this key.

    A provider that cannot answer now does not block the caller: the key may be
    good, and a chat turn reports it if it is not.
    """
    try:
        await list_available_models(provider, api_key)
    except ProviderModelsError as exc:
        if exc.code == "provider_rejected_key":
            raise


def _dedupe_names(models) -> None:
    """A name two entries still share (a provider name equal to a snapshot name)
    gets the model id, so every entry of the list reads differently."""
    models = list(models)
    counts: dict[str, int] = {}
    for model in models:
        counts[model.display_name] = counts.get(model.display_name, 0) + 1
    shared = [model for model in models if counts[model.display_name] > 1]
    for model in shared:
        model.display_name = f"{model.display_name} ({model.model_name})"
