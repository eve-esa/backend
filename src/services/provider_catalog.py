"""Provider and platform model catalog loaded from MongoDB.

The catalog is seeded from ``provider_models.yaml`` on first startup when the
collections are empty. Back office can add or update providers/models in Mongo
without redeploying; changes are picked up after the in-memory cache TTL.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from typing import List, Optional
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, Field

from src import config
from src.config import EVE_JSC_BASE_URL, FALLBACK_MODEL_NAME, FEATURE_JSC_MODEL, IS_PROD
from src.database.models.catalog_platform_model import CatalogPlatformModelDoc
from src.database.models.catalog_provider import (
    CatalogProviderDoc,
)
from src.schemas.custom_model import (
    PlatformModel,
    ProviderCatalogModelPublic,
    ProviderCatalogPublic,
)

logger = logging.getLogger(__name__)

PROVIDER_MODELS_PATH = os.getenv("PROVIDER_MODELS_PATH", "provider_models.yaml")
PROVIDER_CATALOG_CACHE_TTL_SECONDS = float(
    os.getenv("PROVIDER_CATALOG_CACHE_TTL_SECONDS", "60")
)

JSC_PLATFORM_MODEL_ID = "eve-instruct-jsc"
JSC_LLM_TYPE = "eve_jsc"

# Snapshot fields copied onto a public catalog model. The display name stays the
# catalog's own.
METADATA_FIELDS = (
    "context_window",
    "max_output_tokens",
    "input_cost_per_mtok",
    "output_cost_per_mtok",
    "reasoning",
    "tool_call",
    "vision",
)
# A dated snapshot id (gpt-5.5-2026-04-23, claude-haiku-4-5-20251001) falls back
# to its undated model when models.dev lists only that one.
_DATE_SUFFIX = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|\d{8})$")


class CatalogModel(BaseModel):
    id: str
    display_name: str
    model_name: str


class CatalogProvider(BaseModel):
    id: str
    display_name: str
    base_url: str
    models: List[CatalogModel] = Field(default_factory=list)
    # Entries the back office switched off. Kept so a disabled model stays
    # refused at create and on a turn, even when the snapshot lists it.
    disabled_models: List[CatalogModel] = Field(default_factory=list)


class CatalogPlatformModel(BaseModel):
    id: str
    llm_type: str
    display_name: str
    description: str | None = None


class LoadedCatalog(BaseModel):
    platform: tuple[CatalogPlatformModel, ...]
    providers: tuple[CatalogProvider, ...]


_cache: LoadedCatalog | None = None
_cache_expires_at: float = 0.0
_cache_lock = asyncio.Lock()

_metadata: dict | None = None


def validate_provider_base_url(base_url: str, *, provider_id: str) -> str:
    normalized = base_url.strip().rstrip("/")
    parsed = urlparse(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"provider catalog: provider {provider_id!r} has invalid base_url"
        )
    if IS_PROD and parsed.scheme != "https":
        raise ValueError(
            f"provider catalog: provider {provider_id!r} must use HTTPS in production"
        )
    return normalized


def _read_yaml_seed() -> dict:
    with open(PROVIDER_MODELS_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _fallback_openrouter_id(raw: dict) -> Optional[str]:
    """The OpenRouter id of the model ``FALLBACK_MODEL_NAME`` names, if the YAML maps it."""
    ids = raw.get("fallback_openrouter_ids")
    if not isinstance(ids, dict):
        return None
    openrouter_id = ids.get(FALLBACK_MODEL_NAME)
    if not openrouter_id:
        logger.warning(
            "provider_catalog.fallback_unpriced model=%s action=add it to fallback_openrouter_ids",
            FALLBACK_MODEL_NAME,
        )
        return None
    return str(openrouter_id)


def _openrouter_ids(raw: dict) -> dict:
    ids = raw.get("openrouter_ids")
    out = {str(k): str(v) for k, v in ids.items() if v} if isinstance(ids, dict) else {}
    fallback = _fallback_openrouter_id(raw)
    if fallback:
        out["fallback"] = fallback
    return out


async def _backfill_openrouter_ids() -> None:
    """Set ``openrouter_id`` on platform rows that have none. Never overwrites one,

    except on ``fallback``: its model is ``FALLBACK_MODEL_NAME``, so its price
    follows that variable whenever it changes.
    """
    try:
        ids = _openrouter_ids(_read_yaml_seed())
        collection = CatalogPlatformModelDoc.get_collection()
        for llm_type, openrouter_id in ids.items():
            missing = {"openrouter_id": {"$in": [None, ""]}}
            other = {"openrouter_id": {"$ne": openrouter_id}}
            await collection.update_many(
                {"llm_type": llm_type, **(other if llm_type == "fallback" else missing)},
                {"$set": {"openrouter_id": openrouter_id}},
            )
    except Exception as exc:
        logger.warning("provider_catalog.openrouter_backfill_failed error=%s", type(exc).__name__)


async def ensure_provider_catalog_seeded() -> None:
    """Seed the platform models when empty and apply the provider YAML.

    Platform models are written only into an empty collection. Providers go
    through the same non-destructive apply as ``sync_provider_catalog --apply``
    on every startup, so a new label, base URL, sort order, context window or
    model in ``provider_models.yaml`` reaches every env without a manual step.
    It never deletes and never changes an ``enabled`` flag.
    """
    platform_count = await CatalogPlatformModelDoc.count_documents({})
    if platform_count == 0:
        raw = _read_yaml_seed()
        for index, item in enumerate(raw.get("platform", [])):
            doc = CatalogPlatformModelDoc(
                catalog_id=item["id"],
                llm_type=item["llm_type"],
                display_name=item["display_name"],
                description=item.get("description"),
                enabled=True,
                sort_order=index,
                openrouter_id=_openrouter_ids(raw).get(item["llm_type"]),
            )
            try:
                await doc.save()
            except ValueError:
                logger.info(
                    "Platform model %r already seeded by another worker, skipping",
                    item["id"],
                )
        logger.info(
            "Seeded %d platform model(s) into catalog_platform_models",
            len(raw.get("platform", [])),
        )

    await _backfill_openrouter_ids()

    # Late: the sync module imports this one.
    from src.services.provider_catalog_sync import apply_provider_catalog

    try:
        await apply_provider_catalog(path=PROVIDER_MODELS_PATH, apply=True)
    except Exception as exc:
        # The catalog already in Mongo keeps serving. The class only: a driver
        # message can carry the host.
        logger.warning(
            "provider_catalog.sync_failed path=%s error=%s",
            PROVIDER_MODELS_PATH,
            type(exc).__name__,
        )

    invalidate_catalog_cache()


def invalidate_catalog_cache() -> None:
    global _cache, _cache_expires_at
    _cache = None
    _cache_expires_at = 0.0


def clear_provider_catalog_cache_for_tests() -> None:
    # The lock is replaced, not only the cache: /models loads the catalog through
    # asyncio.gather, and a contended acquire binds the lock to the running event
    # loop. pytest-asyncio gives every test a fresh loop, so a binding left behind
    # by one test makes the next contended acquire raise "bound to a different
    # event loop".
    global _cache_lock
    invalidate_catalog_cache()
    _cache_lock = asyncio.Lock()
    clear_model_metadata_cache_for_tests()


def clear_model_metadata_cache_for_tests() -> None:
    global _metadata
    _metadata = None


def load_model_metadata() -> dict:
    """Providers of the models.dev snapshot, read once per process.

    The app calls it in the lifespan, so no request pays the file read.

    A missing or broken file logs one WARNING and leaves every lookup empty: the
    metadata is optional and nothing on the answer path depends on it.
    """
    global _metadata
    if _metadata is not None:
        return _metadata
    path = config.PROVIDER_MODEL_METADATA_PATH
    try:
        with open(path, encoding="utf-8") as file:
            providers = json.load(file)["providers"]
        if not isinstance(providers, dict):
            raise TypeError("providers is not an object")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning(
            "provider model metadata unreadable path=%s error=%s",
            path,
            type(exc).__name__,
        )
        providers = {}
    _metadata = providers
    return providers


def snapshot_model_names(provider_id: str) -> tuple[str, ...]:
    """The exact model ids the snapshot lists for a catalog provider."""
    models = load_model_metadata().get(provider_id)
    return tuple(models) if isinstance(models, dict) else ()


def get_model_metadata(provider_id: str, model_name: str) -> dict | None:
    """models.dev facts of one model of a catalog provider, or None.

    A dated id falls back to its undated entry, for metadata only: what a user
    may add is decided on exact ids (``snapshot_model_names``).
    """
    models = load_model_metadata().get(provider_id)
    if not isinstance(models, dict):
        return None
    entry = models.get(model_name)
    if entry is None:
        undated = _DATE_SUFFIX.sub("", model_name)
        if undated != model_name:
            entry = models.get(undated)
    return dict(entry) if isinstance(entry, dict) else None


def _public_metadata(provider_id: str, model_name: str) -> dict:
    entry = get_model_metadata(provider_id, model_name) or {}
    return {field: entry.get(field) for field in METADATA_FIELDS}


async def _fetch_catalog_from_mongo() -> LoadedCatalog:
    platform_docs = await CatalogPlatformModelDoc.find_all(
        filter_dict={"enabled": True},
        sort=[("sort_order", 1), ("catalog_id", 1)],
    )
    provider_docs = await CatalogProviderDoc.find_all(
        filter_dict={"enabled": True},
        sort=[("sort_order", 1), ("catalog_id", 1)],
    )

    platform = tuple(
        CatalogPlatformModel(
            id=doc.catalog_id,
            llm_type=doc.llm_type,
            display_name=doc.display_name,
            description=doc.description,
        )
        for doc in platform_docs
    )

    providers: list[CatalogProvider] = []
    for doc in provider_docs:

        def entries(enabled: bool) -> list[CatalogModel]:
            return [
                CatalogModel(
                    id=model.catalog_model_id,
                    display_name=model.display_name,
                    model_name=model.model_name,
                )
                for model in doc.models
                if bool(model.enabled) is enabled
            ]

        providers.append(
            CatalogProvider(
                id=doc.catalog_id,
                display_name=doc.display_name,
                base_url=doc.base_url,
                models=entries(True),
                disabled_models=entries(False),
            )
        )

    return LoadedCatalog(platform=platform, providers=tuple(providers))


async def _load_catalog() -> LoadedCatalog:
    global _cache, _cache_expires_at

    now = time.monotonic()
    if _cache is not None and now < _cache_expires_at:
        return _cache

    async with _cache_lock:
        now = time.monotonic()
        if _cache is not None and now < _cache_expires_at:
            return _cache

        catalog = await _fetch_catalog_from_mongo()
        _cache = catalog
        _cache_expires_at = now + PROVIDER_CATALOG_CACHE_TTL_SECONDS
        return catalog


def _should_inject_jsc(catalog: LoadedCatalog) -> bool:
    """Whether to prepend the JSC platform model at serve time.

    Injected here rather than seeded: the flag must be able to make the entry
    disappear, and a Mongo document would survive the flag being turned off.
    A blank base URL wins over the flag. If the back office ever inserts a JSC
    document into Mongo, that document wins and this injection steps aside.
    """
    if not (FEATURE_JSC_MODEL and EVE_JSC_BASE_URL):
        return False
    return not any(
        model.id == JSC_PLATFORM_MODEL_ID or model.llm_type == JSC_LLM_TYPE
        for model in catalog.platform
    )


def _transparent_jsc_default() -> bool:
    """Whether the default EVE model should transparently answer via JSC.

    On environments where JSC is configured but its picker entry is hidden
    (``FEATURE_JSC_MODEL`` off = staging/prod), the single "EVE-Instruct" pick
    IS the JSC endpoint: it maps to ``eve_jsc``, whose chain leads with JSC and
    fails over to RunPod/Mistral. The user sees one "EVE-Instruct" entry and
    never RunPod's cold start. When the flag is on (dev) the picker instead
    shows a separate "EVE-Instruct (JSC)" entry and the default stays ``main``.
    """
    return bool(EVE_JSC_BASE_URL and not FEATURE_JSC_MODEL)


def _configured_platform_rows(rows: list) -> list:
    """Drop rows whose endpoint could not answer here.

    A pick of such a row is answered by the fallback, and where the answered-by
    line is off the user cannot tell. So the env vars alone decide both the entry
    and the call. Listing models must not fail over this: if the manager cannot
    be built, every row stays.
    """
    # Late: generate_answer pulls in the whole pipeline.
    from src.services.generate_answer import get_shared_llm_manager

    try:
        manager = get_shared_llm_manager()
        return [row for row in rows if manager.is_configured(row.llm_type)]
    except Exception:
        logger.warning("Could not check platform models, listing all", exc_info=True)
        return rows


def _skipped_as_down(llm_type: str) -> bool:
    """True when the chain would leave *llm_type* out as DOWN, so its entry is
    unavailable. Asks the manager, so /models and routing agree: with no
    fallback configured a DOWN model still answers. Listing models must not
    fail over this: on any error the entry stays available.
    """
    # Late: generate_answer pulls in the whole pipeline.
    from src.services.generate_answer import get_shared_llm_manager

    try:
        return get_shared_llm_manager().skips_down(llm_type)
    except Exception:
        logger.warning(
            "Could not check model health, listing as available", exc_info=True
        )
        return False


async def list_platform_models() -> List[PlatformModel]:
    catalog = await _load_catalog()
    transparent_jsc = _transparent_jsc_default()
    # The transparent default answers through JSC, not the row's own llm_type, and
    # its base URL is already what makes it transparent: it is not checked here.
    remapped = [m for m in catalog.platform if transparent_jsc and m.llm_type == "main"]
    checked = _configured_platform_rows(
        [m for m in catalog.platform if m not in remapped]
    )
    # The transparent default keeps answering through the rest of its chain when
    # JSC is DOWN, so only entries whose own endpoint is the whole answer can be
    # unavailable.
    models = [
        PlatformModel(
            id=model.id,
            llm_type=(
                JSC_LLM_TYPE
                if transparent_jsc and model.llm_type == "main"
                else model.llm_type
            ),
            display_name=model.display_name,
            description=model.description,
            available=model in remapped or not _skipped_as_down(model.llm_type),
        )
        for model in catalog.platform
        if model in remapped or model in checked
    ]
    if _should_inject_jsc(catalog):
        models.insert(
            0,
            PlatformModel(
                id=JSC_PLATFORM_MODEL_ID,
                llm_type=JSC_LLM_TYPE,
                display_name="EVE-Instruct (JSC)",
                description=(
                    "EVE instruction-tuned model served by the "
                    "Jülich Supercomputing Centre"
                ),
                available=not _skipped_as_down(JSC_LLM_TYPE),
            ),
        )
    return models


async def list_provider_catalog() -> List[ProviderCatalogPublic]:
    catalog = await _load_catalog()
    return [
        ProviderCatalogPublic(
            id=provider.id,
            display_name=provider.display_name,
            models=[
                ProviderCatalogModelPublic(
                    id=model.id,
                    display_name=model.display_name,
                    model_name=model.model_name,
                    **_public_metadata(provider.id, model.model_name),
                )
                for model in provider.models
            ],
        )
        for provider in catalog.providers
    ]


async def get_catalog_provider(provider_id: str) -> CatalogProvider | None:
    """The enabled catalog provider with this id, or None."""
    catalog = await _load_catalog()
    return next((p for p in catalog.providers if p.id == provider_id), None)
