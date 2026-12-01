"""Apply ``provider_models.yaml`` to the custom model providers of a database.

Startup already applies the file on every boot (``ensure_provider_catalog_seeded``).
This command shows what that apply would change, or writes it by hand:

    python -m src.commands.sync_provider_catalog [--apply] [--file PATH]

Defaults to a dry run that prints the diff per provider and model, which works
with the reader credential. ``--apply`` writes and needs the writer. The rules
(upsert, keep ``enabled``, delete nothing) live in
``src/services/provider_catalog_sync.py``. Other workers see the change within
PROVIDER_CATALOG_CACHE_TTL_SECONDS.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from pymongo.errors import OperationFailure

from src.config import configure_logging
from src.database.mongo import async_mongo_manager
from src.services.provider_catalog import PROVIDER_MODELS_PATH
from src.services.provider_catalog_sync import apply_provider_catalog

configure_logging()
logger = logging.getLogger(__name__)

UNAUTHORIZED_CODE = 13


async def sync_provider_catalog(
    apply: bool = False, path: str = PROVIDER_MODELS_PATH
) -> int:
    """Print the diff and, with ``apply``, write it. Returns the changed providers."""
    # Reuse an already-open connection (the test suite's isolated database).
    if async_mongo_manager.database is None:
        await async_mongo_manager.connect(ensure_indexes=apply)

    database = async_mongo_manager.database.name
    changed = await apply_provider_catalog(path=path, apply=apply, emit=print)
    if not apply:
        print(f"Dry run on {database}: nothing written. Re-run with --apply to write it.")
    else:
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
