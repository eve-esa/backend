import asyncio
import logging
from datetime import datetime, timezone

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException

from src.database.models.user import User
from src.database.models.user_custom_model import UserCustomModel
from src.middlewares.auth import get_current_user
from src.schemas.custom_model import (
    AvailableModelsRequest,
    AvailableModelsResponse,
    CreateCustomModelRequest,
    CustomModelPublic,
    ModelListResponse,
    UpdateCustomModelRequest,
)
from src.services.custom_model_secrets import (
    create_custom_model_secret,
    delete_custom_model_secret,
    update_custom_model_secret,
)
from src.services.custom_model_service import (
    apply_model_choice,
    ensure_custom_model_has_credentials,
    ensure_custom_model_quota,
    ensure_not_duplicate,
    get_owned_custom_model,
    insert_custom_model,
    list_custom_models_public,
    replace_custom_model,
    resolve_model_choice,
    to_custom_model_public,
    unique_display_name,
)
from src.services.provider_catalog import (
    get_catalog_provider,
    list_platform_models,
    list_provider_catalog,
)
from src.services.provider_models_live import (
    ProviderModelsError,
    ensure_key_accepted,
    list_available_models,
)
from src.services.request_rate_limiter import enforce_request_rate

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/models", response_model=ModelListResponse)
async def list_models(
    requesting_user: User = Depends(get_current_user),
) -> ModelListResponse:
    """List platform models, provider catalog, and the user's custom models."""
    platform, providers, custom = await asyncio.gather(
        list_platform_models(),
        list_provider_catalog(),
        list_custom_models_public(requesting_user.id),
    )
    return ModelListResponse(platform=platform, providers=providers, custom=custom)


@router.post(
    "/users/custom-models/available",
    response_model=AvailableModelsResponse,
    # Always enforced, like toolkit credential saves: each call tests a key
    # against a third party from EVE's address.
    dependencies=[Depends(enforce_request_rate("credentials"))],
)
async def list_available_custom_models(
    request: AvailableModelsRequest,
    requesting_user: User = Depends(get_current_user),
) -> AvailableModelsResponse:
    """Models the user's key reaches on a catalog provider. The key is not stored."""
    provider = await get_catalog_provider(request.provider_id)
    if provider is None:
        raise HTTPException(status_code=404, detail="Unknown provider")
    try:
        models = await list_available_models(provider, request.api_key)
    except ProviderModelsError as exc:
        raise HTTPException(
            status_code=502, detail={"code": exc.code, "message": exc.message}
        ) from None
    return AvailableModelsResponse(models=models)


@router.post("/users/custom-models", response_model=CustomModelPublic, status_code=201)
async def create_custom_model(
    request: CreateCustomModelRequest,
    requesting_user: User = Depends(get_current_user),
) -> CustomModelPublic:
    """Register a user-owned custom model. The API key is envelope-encrypted on the row.

    The name is derived from the model, a ``display_name`` in the body is ignored.
    """
    await ensure_custom_model_quota(requesting_user.id)
    choice = await resolve_model_choice(
        request.provider_id,
        catalog_model_id=request.catalog_model_id,
        model_name=request.model_name,
    )
    await ensure_not_duplicate(requesting_user.id, choice.provider.id, choice.model_name)
    choice.display_name = await unique_display_name(
        requesting_user.id, choice.display_name, choice.model_name
    )
    model = await insert_custom_model(
        UserCustomModel(user_id=requesting_user.id, **choice.row_fields())
    )

    try:
        model.encrypted_key = await create_custom_model_secret(
            user_id=requesting_user.id,
            provider_id=choice.provider.id,
            model_id=model.id,
            api_key=request.api_key,
        )
        model.updated_at = datetime.now(timezone.utc)
        await model.save()
    except Exception:
        logger.exception("Failed to store custom model credentials for model_id=%s", model.id)
        await UserCustomModel.delete_many({"_id": ObjectId(model.id)})
        raise HTTPException(
            status_code=500,
            detail="Failed to store custom model credentials",
        )

    from src.core.model_limits import schedule_window_lookup

    schedule_window_lookup(choice.provider.base_url, choice.model_name, request.api_key)
    return await to_custom_model_public(model)


@router.patch(
    "/users/custom-models/{model_id}",
    response_model=CustomModelPublic,
    # A new key is tested against the provider, as in /available.
    dependencies=[Depends(enforce_request_rate("credentials"))],
)
async def update_custom_model(
    model_id: str,
    request: UpdateCustomModelRequest,
    requesting_user: User = Depends(get_current_user),
) -> CustomModelPublic:
    """Point the row at another model of its provider, or rotate the API key.

    A ``display_name`` in the body is ignored: the name follows the model. A key
    the provider refuses is not saved, so the old one keeps working.
    """
    model = await get_owned_custom_model(model_id, requesting_user.id, action="update")

    if request.catalog_model_id is not None or request.model_name is not None:
        choice = await resolve_model_choice(
            model.provider_id,
            catalog_model_id=request.catalog_model_id,
            model_name=request.model_name,
        )
        await ensure_not_duplicate(
            requesting_user.id, model.provider_id, choice.model_name, exclude_id=model.id
        )
        choice.display_name = await unique_display_name(
            requesting_user.id, choice.display_name, choice.model_name, exclude_id=model.id
        )
        apply_model_choice(model, choice)
    if request.api_key is not None:
        ensure_custom_model_has_credentials(model)
        provider = await get_catalog_provider(model.provider_id)
        if provider is not None:
            try:
                await ensure_key_accepted(provider, request.api_key)
            except ProviderModelsError as exc:
                raise HTTPException(
                    status_code=502, detail={"code": exc.code, "message": exc.message}
                ) from None
        try:
            model.encrypted_key = await update_custom_model_secret(
                user_id=requesting_user.id,
                provider_id=model.provider_id,
                model_id=model.id,
                api_key=request.api_key,
            )
        except Exception:
            logger.exception("Failed to rotate custom model secret model_id=%s", model.id)
            raise HTTPException(
                status_code=500,
                detail="Failed to update custom model credentials",
            )

    model.updated_at = datetime.now(timezone.utc)
    await replace_custom_model(model)
    return await to_custom_model_public(model)


@router.delete("/users/custom-models/{model_id}", status_code=204)
async def delete_custom_model(
    model_id: str,
    requesting_user: User = Depends(get_current_user),
) -> None:
    """Soft-delete a custom model, best-effort clearing any legacy Secrets Manager entry."""
    model = await get_owned_custom_model(model_id, requesting_user.id, action="delete")

    try:
        await delete_custom_model_secret(model)
    except Exception:
        logger.exception("Failed to delete custom model secret model_id=%s", model.id)
        raise HTTPException(
            status_code=500,
            detail="Failed to delete custom model credentials",
        )

    # Drop the key material from the soft-deleted row: the ciphertext (or a
    # legacy secret pointer) must not outlive the delete. The row is kept only
    # for its id/audit trail, never for its credentials.
    model.encrypted_key = None
    model.secret_arn = None
    model.deleted_at = datetime.now(timezone.utc)
    model.updated_at = datetime.now(timezone.utc)
    await model.save()
