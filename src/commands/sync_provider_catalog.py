"""Apply ``provider_models.yaml`` to the custom model providers of a database.

The startup seed writes the YAML only into an empty collection, so an
environment keeps the providers it was first seeded with. This command brings
an existing ``catalog_providers`` collection in line with the file:

    python -m src.commands.sync_provider_catalog [--apply] [--file PATH]

Defaults to a dry run that prints the diff per provider and model, which works
with the reader credential. ``--apply`` writes and needs the writer.

Upserts each provider by ``catalog_id`` (display name, base URL, sort order and
models with their context window). An existing model keeps its ``enabled`` flag
and an existing provider keeps its own. Nothing is deleted: a provider or a
model that is only in the database stays as it is. Re-running changes nothing.
Other workers see the change within PROVIDER_CATALOG_CACHE_TTL_SECONDS.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from typing import Any, Optional

import yaml
from pymongo.errors import OperationFailure

from src.config import configure_logging
from src.database.models.catalog_provider import (
    CatalogProviderDoc,
    CatalogProviderModelEntry,
)
from src.database.mongo import async_mongo_manager
from src.services.provider_catalog import (
    PROVIDER_MODELS_PATH,
    _validate_provider_base_url,
    invalidate_catalog_cache,
)

configure_logging()
logger = logging.getLogger(__name__)

UNAUTHORIZED_CODE = 13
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
        "base_url": _validate_provider_base_url(
            item["base_url"], provider_id=provider_id
        ),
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
            merged.append(
                CatalogProviderModelEntry(**model, enabled=True).model_dump()
            )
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


def _provider_changes(
    stored: dict, wanted: dict
) -> tuple[Optional[dict], list[str]]:
    """The ``$set`` for a stored provider (None when nothing changes) and the diff."""
    changes: list[str] = []
    update: dict[str, Any] = {}
    for field in PROVIDER_FIELDS:
        if stored.get(field) != wanted[field]:
            changes.append(
                f"  {field} {stored.get(field)!r} -> {wanted[field]!r}"
            )
            update[field] = wanted[field]
    models, model_changes, notes = _merge_models(
        stored.get("models") or [], wanted["models"]
    )
    if model_changes:
        changes.extend(model_changes)
        update["models"] = models
    return (update or None), changes + notes


async def sync_provider_catalog(
    apply: bool = False, path: str = PROVIDER_MODELS_PATH
) -> int:
    """Print the diff and, with ``apply``, write it. Returns the changed providers."""
    # Reuse an already-open connection (the test suite's isolated database).
    if async_mongo_manager.database is None:
        await async_mongo_manager.connect(ensure_indexes=apply)

    rows = CatalogProviderDoc.get_primary_collection()
    database = async_mongo_manager.database.name
    changed = 0

    for index, item in enumerate(_read_providers(path)):
        wanted = _wanted_provider(item, index)
        provider_id = wanted["catalog_id"]
        stored = await rows.find_one({"catalog_id": provider_id})

        if stored is None:
            changed += 1
            print(f"create provider {provider_id} ({wanted['display_name']})")
            for model in wanted["models"]:
                print(f"  add model {model['catalog_model_id']} ({model['model_name']})")
            if apply:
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
            continue

        update, changes = _provider_changes(stored, wanted)
        if update is None:
            print(f"provider {provider_id}: unchanged")
            for line in changes:
                print(line)
            continue
        changed += 1
        print(f"update provider {provider_id}")
        for line in changes:
            print(line)
        if apply:
            await rows.update_one({"catalog_id": provider_id}, {"$set": update})

    if not apply:
        print(f"Dry run on {database}: nothing written. Re-run with --apply to write it.")
    else:
        invalidate_catalog_cache()
        print(f"Done: {changed} provider(s) written in {database}.")
    return changed


async def main(apply: bool = False, path: str = PROVIDER_MODELS_PATH) -> int:
    """Run the command, a missing permission is a message, not a traceback."""
    try:
        await sync_provider_catalog(apply=apply, path=path)
    except OperationFailure as exc:
        if exc.code != UNAUTHORIZED_CODE:
            raise
        print("Not authorized: --apply needs the writer credential.")
        return 1
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply provider_models.yaml to catalog_providers."
    )
    parser.add_argument("--apply", action="store_true", help="Write. Default is a dry run.")
    parser.add_argument("--file", default=PROVIDER_MODELS_PATH, help="YAML to apply.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    sys.exit(asyncio.run(main(apply=args.apply, path=args.file)))
