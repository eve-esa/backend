"""Business logic for user-owned custom models."""

from __future__ import annotations

import logging
from typing import Any, Optional

from bson import ObjectId
from fastapi import HTTPException
from pydantic import BaseModel, ValidationError
from pymongo.errors import DuplicateKeyError

from src.config import CUSTOM_MODEL_MAX_PER_USER
from src.database.models.message import Message
from src.database.models.user_custom_model import UserCustomModel
from src.schemas.custom_model import CustomModelPublic
from src.services.custom_model_secrets import get_custom_model_api_key
from src.services.provider_catalog import (
    CatalogModel,
    CatalogProvider,
    get_catalog_provider,
    get_model_metadata,
)

logger = logging.getLogger(__name__)


def catalog_backed_custom_model_filter(user_id: str) -> dict[str, Any]:
    """Mongo filter for catalog-backed custom models (excludes legacy BYOM rows)."""
    return {
        "user_id": user_id,
        "deleted_at": None,
        "provider_id": {"$exists": True, "$nin": [None, ""]},
        "catalog_model_id": {"$exists": True, "$nin": [None, ""]},
    }


async def list_owned_catalog_custom_models(user_id: str) -> list[UserCustomModel]:
    """List active catalog-backed custom models, skipping invalid legacy documents."""
    collection = UserCustomModel.get_collection()
    cursor = collection.find(catalog_backed_custom_model_filter(user_id)).sort(
        "created_at", -1
    )
    models: list[UserCustomModel] = []
    async for doc in cursor:
        try:
            models.append(UserCustomModel.from_dict(doc))
        except ValidationError:
            logger.warning(
                "Skipping invalid custom model document id=%s user_id=%s",
                doc.get("_id"),
                user_id,
            )
    return models


_CUSTOM_MODEL_EXISTS = {
    "code": "custom_model_exists",
    "message": "This model is already in your list for this provider",
}


class ModelChoice(BaseModel):
    """A model a user may add: a catalog model, or one the snapshot lists."""

    provider: CatalogProvider
    catalog_model_id: str
    model_name: str
    display_name: str

    def row_fields(self) -> dict[str, str]:
        return {
            "provider_id": self.provider.id,
            "catalog_model_id": self.catalog_model_id,
            "model_name": self.model_name,
            "display_name": self.display_name,
            "base_url": self.provider.base_url,
        }


def _unknown_model(provider_id: str, reference: str) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={
            "code": "unknown_model",
            "message": f"Model {reference!r} is not offered by provider {provider_id!r}",
        },
    )


async def _require_provider(provider_id: str) -> CatalogProvider:
    provider = await get_catalog_provider(provider_id)
    if provider is None:
        raise HTTPException(status_code=422, detail=f"Unknown provider {provider_id!r}")
    return provider


def _catalog_model_by_id(
    provider: CatalogProvider, catalog_model_id: Optional[str]
) -> Optional[CatalogModel]:
    return next((m for m in provider.models if m.id == catalog_model_id), None)


async def resolve_model_choice(
    provider_id: str,
    *,
    catalog_model_id: Optional[str] = None,
    model_name: Optional[str] = None,
) -> ModelChoice:
    """Resolve what the user picked and name it.

    A ``model_name`` is accepted when the catalog or the models.dev snapshot
    lists it for this provider. No provider call here: the live list already
    showed the user what the key can reach. The name is the snapshot's, then
    the catalog's, then the model name.
    """
    provider = await _require_provider(provider_id)
    if catalog_model_id is not None:
        catalog_model = _catalog_model_by_id(provider, catalog_model_id)
        if catalog_model is None:
            raise _unknown_model(provider_id, catalog_model_id)
    else:
        catalog_model = next(
            (m for m in provider.models if model_name in (m.model_name, m.id)), None
        )
    resolved_name = catalog_model.model_name if catalog_model else str(model_name)
    snapshot = get_model_metadata(provider.id, resolved_name)
    if catalog_model is None and snapshot is None:
        raise _unknown_model(provider_id, resolved_name)
    display_name = (
        (snapshot or {}).get("display_name")
        or (catalog_model.display_name if catalog_model else None)
        or resolved_name
    )
    return ModelChoice(
        provider=provider,
        catalog_model_id=catalog_model.id if catalog_model else resolved_name,
        model_name=resolved_name,
        display_name=display_name,
    )


def apply_model_choice(model: UserCustomModel, choice: ModelChoice) -> None:
    """Point an existing row at another model of its provider, and rename it."""
    model.catalog_model_id = choice.catalog_model_id
    model.model_name = choice.model_name
    model.display_name = choice.display_name


async def find_active_duplicate(
    user_id: str, provider_id: str, model_name: str, exclude_id: Optional[str] = None
) -> Optional[dict]:
    """An active row of this user for the same provider and model, read on the primary."""
    query: dict[str, Any] = {
        "user_id": user_id,
        "provider_id": provider_id,
        "model_name": model_name,
        "deleted_at": None,
    }
    if exclude_id:
        query["_id"] = {"$ne": ObjectId(exclude_id)}
    return await UserCustomModel.get_primary_collection().find_one(query, {"_id": 1})


async def ensure_not_duplicate(
    user_id: str, provider_id: str, model_name: str, exclude_id: Optional[str] = None
) -> None:
    # The unique index decides a race. This read answers the common case, and
    # the only case on a database whose index build was skipped for old duplicates.
    if await find_active_duplicate(user_id, provider_id, model_name, exclude_id):
        raise HTTPException(status_code=409, detail=_CUSTOM_MODEL_EXISTS)


def _duplicate(model: UserCustomModel) -> HTTPException:
    # INFO, not ERROR: a user adding a model twice is not a fault.
    logger.info(
        "custom_models.duplicate provider=%s model=%s", model.provider_id, model.model_name
    )
    return HTTPException(status_code=409, detail=_CUSTOM_MODEL_EXISTS)


async def insert_custom_model(model: UserCustomModel) -> UserCustomModel:
    """Insert a new row. A unique index hit is a 409, without MongoModel.save's ERROR line."""
    try:
        result = await UserCustomModel.get_collection().insert_one(model.to_dict())
    except DuplicateKeyError:
        raise _duplicate(model) from None
    model.id = str(result.inserted_id)
    return model


async def replace_custom_model(model: UserCustomModel) -> UserCustomModel:
    """Write back an existing row, a unique index hit is a 409."""
    try:
        result = await UserCustomModel.get_collection().replace_one(
            {"_id": ObjectId(model.id)}, model.to_dict()
        )
    except DuplicateKeyError:
        raise _duplicate(model) from None
    if result.matched_count == 0:
        raise HTTPException(status_code=404, detail="Custom model not found")
    return model


async def custom_model_endpoint(model: UserCustomModel) -> tuple[str, str]:
    """Base URL and provider model id a turn calls for this row.

    The base URL always comes from the catalog provider. The model id follows
    the catalog model when the row points at one, else it is the row's own, for
    a model the user picked from the provider's live list.
    """
    invalid = HTTPException(
        status_code=422,
        detail="Custom model configuration is invalid or no longer available",
    )
    if not model.provider_id or not model.model_name:
        raise invalid
    provider = await get_catalog_provider(model.provider_id)
    if provider is None:
        raise invalid
    catalog_model = _catalog_model_by_id(provider, model.catalog_model_id)
    return provider.base_url, catalog_model.model_name if catalog_model else model.model_name


def ensure_custom_model_has_credentials(model: UserCustomModel) -> None:
    if not (model.encrypted_key or model.secret_arn):
        raise HTTPException(
            status_code=422,
            detail="Custom model has no stored credentials",
        )


def custom_model_metadata(model: UserCustomModel) -> dict[str, str]:
    """Agentic LLM client metadata for a resolved custom model."""
    return {
        "custom_model_id": model.id,
        "custom_model_display_name": model.display_name,
        "custom_model_name": model.model_name,
    }


async def build_custom_model_llm(model: UserCustomModel) -> Any:
    """Build a ChatOpenAI client for a user-owned custom model."""
    ensure_custom_model_has_credentials(model)
    base_url, model_name = await custom_model_endpoint(model)
    api_key = await get_custom_model_api_key(model)
    from src.services.generate_answer import get_shared_llm_manager

    return get_shared_llm_manager().build_custom_client(
        base_url=base_url,
        model_name=model_name,
        api_key=api_key,
    )


async def build_custom_model_llm_for_user(model_id: str, user_id: str) -> Any:
    """Load an owned custom model and build its LLM client."""
    model = await get_owned_custom_model(model_id, user_id, action="use")
    return await build_custom_model_llm(model)


def custom_model_id_from_messages(messages: list[Message]) -> Optional[str]:
    """Return the most recent custom model id referenced by conversation messages."""
    for message in reversed(messages):
        request_input = getattr(message, "request_input", None)
        custom_model_id = getattr(request_input, "custom_model_id", None)
        if custom_model_id:
            return custom_model_id
    return None


async def to_custom_model_public(model: UserCustomModel) -> CustomModelPublic:
    provider_display_name = model.provider_id
    model_display_name = model.catalog_model_id
    model_name = model.model_name

    provider = await get_catalog_provider(model.provider_id) if model.provider_id else None
    if provider is not None:
        provider_display_name = provider.display_name
        catalog_model = _catalog_model_by_id(provider, model.catalog_model_id)
        if catalog_model is not None:
            model_display_name = catalog_model.display_name
            model_name = catalog_model.model_name
        else:
            snapshot = get_model_metadata(provider.id, model.model_name) or {}
            model_display_name = snapshot.get("display_name") or model.model_name

    return CustomModelPublic(
        id=model.id,
        display_name=model.display_name,
        provider_id=model.provider_id,
        catalog_model_id=model.catalog_model_id,
        provider_display_name=provider_display_name,
        model_display_name=model_display_name,
        model_name=model_name,
        has_api_key=bool(model.encrypted_key or model.secret_arn),
        created_at=model.created_at,
        updated_at=model.updated_at,
    )


async def get_owned_custom_model(
    model_id: str,
    user_id: str,
    *,
    action: str = "access",
) -> UserCustomModel:
    model = await UserCustomModel.find_by_id(model_id)
    if not model or model.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Custom model not found")
    if model.user_id != user_id:
        raise HTTPException(
            status_code=403,
            detail=f"Not allowed to {action} this custom model",
        )
    if action == "use":
        ensure_custom_model_has_credentials(model)
    return model


async def count_active_custom_models(user_id: str) -> int:
    return await UserCustomModel.count_documents(
        catalog_backed_custom_model_filter(user_id)
    )


async def list_custom_models_public(user_id: str) -> list[CustomModelPublic]:
    """List a user's catalog-backed custom models as public API objects."""
    models = await list_owned_catalog_custom_models(user_id)
    return [await to_custom_model_public(model) for model in models]


async def ensure_custom_model_quota(user_id: str) -> None:
    count = await count_active_custom_models(user_id)
    if count >= CUSTOM_MODEL_MAX_PER_USER:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum of {CUSTOM_MODEL_MAX_PER_USER} custom models allowed",
        )
