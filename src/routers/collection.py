import asyncio
import logging
from typing import List

import anyio
from fastapi import APIRouter, Depends, HTTPException

from src.constants import (
    DEFAULT_EMBEDDING_MODEL,
    WILEY_PUBLIC_COLLECTIONS,
)
from src.core.vector_store_manager import VectorStoreManager
from src.database.models.collection import Collection
from src.database.models.document import Document
from src.database.models.user import User
from src.database.mongo_model import PaginatedResponse, get_pagination_metadata
from src.middlewares.auth import get_current_user
from src.schemas.collection import CollectionRequest, CollectionUpdate
from src.schemas.common import Pagination
from src.services.document_ingest import delete_document_files
from src.services.private_document_limit import release_private_document_slots

logger = logging.getLogger(__name__)
vector_store = VectorStoreManager()

router = APIRouter()


async def _count_points_for_collection(user_id: str, collection_id: str) -> int:
    """Count Qdrant points for a private collection in a worker thread."""

    def _count() -> int:
        return vector_store.count_points_for_collection(user_id, collection_id)

    return await anyio.to_thread.run_sync(_count)


async def _get_counts_for_id(user_id: str, collection_id: str):
    """Return (documents_count, points_count) for a single collection id."""
    documents_count_coro = Document.count_documents({"collection_id": collection_id})
    points_count_coro = _count_points_for_collection(user_id, collection_id)
    documents_count, points_count = await asyncio.gather(
        documents_count_coro, points_count_coro
    )
    return documents_count, points_count


@router.get("/collections/public", response_model=PaginatedResponse[Collection])
async def list_public_collections(
    pagination: Pagination = Depends(),
) -> PaginatedResponse[Collection]:
    """
    List public collections with pagination.

    Combines Wiley and platform-curated public collections, then paginates
    the combined list. The catalog is the same in every environment.

    Args:
        pagination (Pagination): Pagination parameters.

    Returns:
        Paginated list of public collections.
    """
    public_collections, _qdrant_total = await vector_store.list_public_collections()

    combined: List[dict] = list(WILEY_PUBLIC_COLLECTIONS)
    seen = {item["name"] for item in WILEY_PUBLIC_COLLECTIONS if item.get("name")}
    for collection in public_collections:
        name = collection.get("name")
        if not name or name in seen:
            continue
        seen.add(name)
        combined.append(collection)

    start = (pagination.page - 1) * pagination.limit
    end = start + pagination.limit
    page_items = combined[start:end]
    total_count = len(combined)
    return PaginatedResponse(
        data=[
            Collection(
                id=collection["name"],
                name=collection.get("alias") or collection["name"],
                description=collection["description"],
                user_id=None,
                embeddings_model=DEFAULT_EMBEDDING_MODEL,
            )
            for collection in page_items
        ],
        meta=get_pagination_metadata(total_count, pagination.page, pagination.limit),
    )


@router.get("/collections", response_model=PaginatedResponse[Collection])
async def list_collections(
    request: Pagination = Depends(), request_user: User = Depends(get_current_user)
) -> PaginatedResponse[Collection]:
    """
    List collections owned by the current user.

    Collections holding a conversation's attached documents are left out: they
    belong to that conversation, not to My collections.

    Args:
        request (Pagination): Pagination parameters.
        request_user (User): Authenticated user injected by dependency.

    Returns:
        Paginated list of user collections.
    """
    return await Collection.find_all_with_pagination(
        limit=request.limit,
        page=request.page,
        # None matches rows without the field, so every older row stays listed.
        filter_dict={"user_id": request_user.id, "conversation_id": None},
        sort=[("timestamp", -1)],
    )


@router.get("/collections/{collection_id}")
async def get_collection(
    collection_id: str,
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Get a collection by id with document and vector counts.

    Args:
        collection_id (str): Target collection identifier.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Collection data including documents_count and points_count.

    Raises:
        HTTPException: 404 if collection is not found.
        HTTPException: 403 if the collection is owned by another user.
    """
    collection = await Collection.find_by_id(collection_id)
    if not collection:
        raise HTTPException(status_code=404, detail="Collection not found")

    if collection.user_id is not None and collection.user_id != requesting_user.id:
        raise HTTPException(
            status_code=403,
            detail="You are not allowed to access this collection",
        )

    documents_count, points_count = await _get_counts_for_id(
        requesting_user.id, collection_id
    )

    return {
        **collection.model_dump(),
        "documents_count": documents_count,
        "points_count": points_count,
    }


@router.post("/collections", response_model=Collection)
async def create_collection(
    request: CollectionRequest,
    requesting_user: User = Depends(get_current_user),
) -> Collection:
    """
    Create a private collection. Vector points live in the environment's
    shared Qdrant collection (``private-collections`` in prod,
    ``private-collections-staging`` / ``private-collections-dev`` otherwise),
    partitioned by user_id and collection_id.

    The new collection is private to its creator. MongoDB remains the source of
    truth for collection metadata; Qdrant is only ensured to exist.

    Args:
        request (CollectionRequest): New collection parameters.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Created collection.

    Raises:
        HTTPException: 500 if vector collection creation fails or on server errors.
    """
    collection = Collection(
        name=request.name,
        user_id=requesting_user.id,
        description=request.description,
        embeddings_model=request.embeddings_model,
    )
    await collection.save()

    try:
        await anyio.to_thread.run_sync(
            VectorStoreManager(
                embeddings_model=request.embeddings_model
            ).ensure_private_collection
        )
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.warning(
            f"Warning: failed to ensure Qdrant private collection for {collection.id}: {e}"
        )
        await collection.delete()
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create vector collection: {str(e)}",
        )

    return collection


@router.patch("/collections/{collection_id}")
async def update_collection(
    request: CollectionUpdate,
    collection_id: str,
    requesting_user: User = Depends(get_current_user),
) -> Collection:
    """
    Update a collection's mutable fields.

    Args:
        request (CollectionUpdate): Update payload (e.g., name).
        collection_id (str): Collection identifier.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Updated collection.

    Raises:
        HTTPException: 404 if not found; 403 if update is forbidden; 500 for server errors.
    """
    try:
        collection = await Collection.find_by_id(collection_id)
        if not collection:
            raise HTTPException(status_code=404, detail="Collection not found")

        if collection.user_id != requesting_user.id:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to update this collection",
            )

        collection.name = request.name
        updated_collection = await collection.save()
        return updated_collection

    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")


@router.delete("/collections/{collection_id}")
async def delete_collection(
    collection_id: str,
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Delete a collection and its related resources.

    Deletes documents in the collection, removes matching points from the shared
    private Qdrant collection, and finally deletes the collection record.

    Args:
        collection_id (str): Collection identifier.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Confirmation message.

    Raises:
        HTTPException: 404 if not found; 403 if deletion is forbidden; 500 for server errors.
    """
    try:
        collection = await Collection.find_by_id(collection_id)
        if not collection:
            raise HTTPException(status_code=404, detail="Collection not found")
        if collection.user_id != requesting_user.id:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to delete this collection",
            )

        try:
            await anyio.to_thread.run_sync(
                vector_store.delete_points_for_collection,
                requesting_user.id,
                collection_id,
            )
        except Exception as e:
            logger.error(
                "Failed to delete Qdrant points for collection %s: %s",
                collection_id,
                e,
            )
            raise HTTPException(
                status_code=500,
                detail=f"Failed to delete vector points: {str(e)}",
            )

        stored = await Document.get_primary_collection().find(
            {"collection_id": collection_id}, {"_id": 1, "storage_key": 1, "storage_bytes": 1}
        ).to_list(length=None)
        documents_deleted = await Document.delete_many({"collection_id": collection_id})
        if documents_deleted:
            await release_private_document_slots(
                requesting_user.id, documents_deleted
            )
        # Originals and parser files of the deleted documents (best effort, as the points).
        for row in stored:
            await delete_document_files(
                requesting_user.id,
                str(row["_id"]),
                row.get("storage_key"),
                row.get("storage_bytes"),
            )

        await collection.delete()
        return {"message": "Collection deleted successfully"}

    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")
