"""Apply ``provider_models.yaml`` to the ``catalog_providers`` collection.

One code path for the startup seed and ``python -m src.commands.sync_provider_catalog``.
Upserts each provider by ``catalog_id`` (display name, base URL, sort order and
models with their context window). An existing model keeps its ``enabled`` flag
and an existing provider keeps its own. Nothing is deleted: a provider or a
model that is only in the database stays as it is. Re-running changes nothing.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import yaml

from src.database.models.catalog_provider import (
    CatalogProviderDoc,
    CatalogProviderModelEntry,
)
from src.services.provider_catalog import (
    PROVIDER_MODELS_PATH,
    invalidate_catalog_cache,
    validate_provider_base_url,
)

logger = logging.getLogger(__name__)

PROVIDER_FIELDS = ("display_name", "base_url", "sort_order")
MODEL_FIELDS = ("display_name", "model_name", "context_window")


def _read_providers(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}
    return list(raw.get("providers") or [])


def _wanted_provider(item: dict, index: int) -> dict:
    provider_id = item["id"]
    return {
        "catalog_id": provider_id,
        "display_name": item["display_name"],
        "base_url": validate_provider_base_url(item["base_url"], provider_id=provider_id),
        "sort_order": index,
        "models": [
            {
                "catalog_model_id": model["id"],
                "display_name": model["display_name"],
                "model_name": model["model_name"],
                "context_window": model.get("context_window"),
            }
            for model in item.get("models") or []
        ],
    }


def _merge_models(
    stored: list[dict], wanted: list[dict]
) -> tuple[list[dict], list[str], list[str]]:
    """Stored models updated from the YAML, new ones appended, none dropped.

    Returns the merged list, the changes and notes on database-only models.
    """
    changes: list[str] = []
    notes: list[str] = []
    by_id = {model.get("catalog_model_id"): model for model in stored}
    merged: list[dict] = []
    seen: set[str] = set()

    for model in wanted:
        model_id = model["catalog_model_id"]
        seen.add(model_id)
        current = by_id.get(model_id)
        if current is None:
            merged.append(CatalogProviderModelEntry(**model, enabled=True).model_dump())
            changes.append(f"  add model {model_id} ({model['model_name']})")
            continue
        updated = dict(current)
        for field in MODEL_FIELDS:
            value = model[field]
            # A YAML model without a window keeps the one already stored.
            if field == "context_window" and value is None:
                continue
            if current.get(field) != value:
                changes.append(
                    f"  model {model_id}: {field} {current.get(field)!r} -> {value!r}"
                )
                updated[field] = value
        merged.append(updated)

    for model in stored:
        model_id = model.get("catalog_model_id")
        if model_id not in seen:
            merged.append(model)
            notes.append(f"  keep model {model_id}: only in the database")
    return merged, changes, notes


def _provider_changes(stored: dict, wanted: dict) -> tuple[Optional[dict], list[str]]:
    """The ``$set`` for a stored provider (None when nothing changes) and the diff."""
    changes: list[str] = []
    update: dict[str, Any] = {}
    for field in PROVIDER_FIELDS:
        if stored.get(field) != wanted[field]:
            changes.append(f"  {field} {stored.get(field)!r} -> {wanted[field]!r}")
            update[field] = wanted[field]
    models, model_changes, notes = _merge_models(stored.get("models") or [], wanted["models"])
    if model_changes:
        changes.extend(model_changes)
        update["models"] = models
    return (update or None), changes + notes


async def apply_provider_catalog(
    path: str = PROVIDER_MODELS_PATH,
    apply: bool = False,
    emit: Optional[Callable[[str], None]] = None,
) -> int:
    """Diff the YAML against the database and, with ``apply``, write it.

    ``emit`` gets every diff line (the command prints them). Without it one INFO
    line per written provider is logged. Returns the providers that differ.
    """
    rows = CatalogProviderDoc.get_primary_collection()
    changed = 0

    for index, item in enumerate(_read_providers(path)):
        wanted = _wanted_provider(item, index)
        provider_id = wanted["catalog_id"]
        stored = await rows.find_one({"catalog_id": provider_id})

        if stored is None:
            changed += 1
            lines = [f"create provider {provider_id} ({wanted['display_name']})"] + [
                f"  add model {m['catalog_model_id']} ({m['model_name']})"
                for m in wanted["models"]
            ]
            for line in lines if emit else ():
                emit(line)
            if apply:
                try:
                    await CatalogProviderDoc(
                        catalog_id=provider_id,
                        display_name=wanted["display_name"],
                        base_url=wanted["base_url"],
                        sort_order=wanted["sort_order"],
                        models=[
                            CatalogProviderModelEntry(**model, enabled=True)
                            for model in wanted["models"]
                        ],
                        enabled=True,
                    ).save()
                    logger.info("provider_catalog.created provider=%s", provider_id)
                except ValueError:
                    logger.info(
                        "provider_catalog.create_skipped provider=%s reason=exists",
                        provider_id,
                    )
            continue

        update, changes = _provider_changes(stored, wanted)
        if update is None:
            if emit:
                emit(f"provider {provider_id}: unchanged")
                for line in changes:
                    emit(line)
            continue
        changed += 1
        if emit:
            emit(f"update provider {provider_id}")
            for line in changes:
                emit(line)
        if not apply:
            continue
        # The models array read above is part of the filter: a back office edit
        # (or another worker) between the read and this write leaves it intact.
        result = await rows.update_one(
            {"catalog_id": provider_id, "models": stored.get("models")},
            {"$set": update},
        )
        if result.matched_count == 0:
            logger.info(
                "provider_catalog.update_skipped provider=%s reason=changed_since_read",
                provider_id,
            )
            if emit:
                emit(f"  conflict: provider {provider_id} changed since the read, not written")
        else:
            logger.info(
                "provider_catalog.updated provider=%s changes=%d",
                provider_id,
                sum(1 for line in changes if not line.lstrip().startswith("keep model")),
            )

    if apply:
        invalidate_catalog_cache()
    return changed
