"""RESTful document endpoints for collections."""

import os
import logging
from functools import partial
from typing import List, Optional

import anyio
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends, Path, Response
from fastapi.responses import StreamingResponse
from bson import ObjectId

from src import config
from src.schemas.documents import AddDocumentRequest
from src.services.document import DocumentService
from src.database.models.collection import Collection
from src.database.models.conversation import Conversation
from src.database.models.user import User
from src.database.models.document import Document as DocumentModel
from src.middlewares.auth import get_current_user
from src.core.vector_store_manager import VectorStoreManager
from src.database.mongo_model import PaginatedResponse
from src.constants import (
    CONVERSATION_DOCUMENT_DEADLINE_SECONDS,
    CONVERSATION_DOCUMENT_EXTENSIONS,
    CONVERSATION_DOCUMENT_QDRANT_TIMEOUT_SECONDS,
    CONVERSATION_DOCUMENT_ROLLBACK_SECONDS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    MAX_CONVERSATION_DOCUMENT_BYTES,
    MAX_INLINE_CONVERSATION_DOCUMENT_BYTES,
    MAX_CONVERSATION_DOCUMENT_CHUNKS,
    MAX_CONVERSATION_DOCUMENTS,
)
from src.schemas.common import Pagination
from src.services.private_document_limit import (
    reserve_private_document_slots,
    release_private_document_slots,
)
from src.services.request_rate_limiter import enforce_request_rate
from src.database.models.document_ingest_job import JOB_DONE, DocumentIngestJob
from src.services.document_ingest import (
    DOCUMENT_QUEUED,
    DOCUMENT_READY,
    delete_document_files,
    document_outcomes,
    enqueue_upload,
    upload_size,
)
from src.services.conversation_documents import (
    count_attached_documents,
    delete_conversation_collection_if_empty,
    delete_conversation_document as delete_attached_document,
    get_conversation_collection,
    get_or_create_conversation_collection,
    keep_conversation_collection,
    list_conversation_documents as list_attached_documents,
    list_conversation_documents_with_pending,
)

# Setup
router = APIRouter()
logger = logging.getLogger(__name__)
document_service = DocumentService()


async def get_collection_and_validate_ownership(
    collection_id: str, requesting_user: User
) -> Collection:
    """Get collection and validate user ownership."""
    collection = await Collection.find_by_id(collection_id)
    if not collection:
        raise HTTPException(status_code=404, detail="Collection not found")

    if collection.user_id != requesting_user.id:
        raise HTTPException(
            status_code=403, detail="You are not allowed to access this collection"
        )

    return collection


async def _rollback_uploaded_docs(
    user_id: str,
    collection_id: str,
    created_docs: List[DocumentModel],
    *,
    qdrant_timeout_s: Optional[float] = None,
    abandon_on_cancel: bool = False,
) -> int:
    """Remove Mongo rows and any Qdrant points written for a failed upload.

    Returns how many rows this call deleted (0 if the row delete failed): a
    delete that ran meanwhile may have removed some of them and released their
    slots already.

    ``qdrant_timeout_s`` and ``abandon_on_cancel`` let a caller with a deadline
    bound the rollback: a delete still running when the caller gives up is left
    to finish on its own thread.
    """
    if not created_docs:
        return 0
    vector_store = (
        VectorStoreManager()
        if qdrant_timeout_s is None
        else VectorStoreManager(qdrant_timeout_s=qdrant_timeout_s)
    )
    for doc in created_docs:
        try:
            await anyio.to_thread.run_sync(
                partial(
                    vector_store.delete_private_docs,
                    user_id=user_id,
                    collection_id=collection_id,
                    metadata={"metadata.document_id": doc.id},
                ),
                abandon_on_cancel=abandon_on_cancel,
            )
        except Exception:
            logger.warning(
                "Failed to roll back Qdrant points for document %s",
                doc.id,
                exc_info=True,
            )
    try:
        return await DocumentModel.delete_many(
            {"_id": {"$in": [ObjectId(doc.id) for doc in created_docs]}}
        )
    except Exception:
        logger.warning(
            "Failed to roll back Mongo documents after upload error",
            exc_info=True,
        )
        return 0


@router.get(
    "/collections/{collection_id}/documents",
    response_model=PaginatedResponse[DocumentModel],
)
async def list_documents(
    collection_id: str = Path(..., description="Collection ID"),
    pagination: Pagination = Depends(),
    requesting_user: User = Depends(get_current_user),
) -> PaginatedResponse[DocumentModel]:
    """
    List documents in a collection.

    Args:
        collection_id (str): Collection identifier.
        pagination (Pagination): Pagination parameters.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Paginated documents for the collection.

    Raises:
        HTTPException: 404 if collection is not found; 403 if access is forbidden.
    """
    await get_collection_and_validate_ownership(collection_id, requesting_user)

    return await DocumentModel.find_all_with_pagination(
        filter_dict={"collection_id": collection_id},
        limit=pagination.limit,
        page=pagination.page,
        sort=[("timestamp", -1)],
    )


@router.get(
    "/collections/{collection_id}/documents/{document_id}", response_model=DocumentModel
)
async def get_document(
    collection_id: str = Path(..., description="Collection ID"),
    document_id: str = Path(..., description="Document ID"),
    requesting_user: User = Depends(get_current_user),
) -> DocumentModel:
    """
    Get a specific document from a collection.

    Args:
        collection_id (str): Collection identifier.
        document_id (str): Document identifier.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Document details.

    Raises:
        HTTPException: 404 if not found; 400 if document not in collection; 403 if access is forbidden.
    """
    await get_collection_and_validate_ownership(collection_id, requesting_user)

    document = await DocumentModel.find_by_id(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    if document.collection_id != collection_id:
        raise HTTPException(
            status_code=400, detail="Document does not belong to this collection"
        )

    if document.user_id != requesting_user.id:
        raise HTTPException(
            status_code=403, detail="You are not allowed to access this document"
        )

    return document


@router.post(
    "/collections/{collection_id}/documents",
    dependencies=[Depends(enforce_request_rate("upload"))],
)
async def upload_documents(
    response: Response,
    collection_id: str = Path(..., description="Collection ID"),
    files: List[UploadFile] = File(...),
    metadata_urls: Optional[List[str] | str] = Form(default=None),
    metadata_names: Optional[List[str] | str] = Form(default=None),
    embeddings_model: str = Form(default=DEFAULT_EMBEDDING_MODEL),
    chunk_size: int = Form(default=DEFAULT_CHUNK_SIZE),
    chunk_overlap: int = Form(default=DEFAULT_CHUNK_OVERLAP),
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Upload documents to a collection.

    Stores document records and triggers asynchronous parsing, chunking, and vectorization for retrieval.

    Args:
        collection_id (str): Collection identifier.
        files (list[UploadFile]): One or more files to ingest.
        metadata_urls (list[str] | str | None): Optional list or single URL per file.
        metadata_names (list[str] | str | None): Optional list or single display name per file.
        embeddings_model (str): Embeddings model to use for vectorization.
        chunk_size (int): Chunk size for splitting documents.
        chunk_overlap (int): Overlap between chunks.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Service response with ingestion details.

    Raises:
        HTTPException: 404 if collection is not found; 403 if access is forbidden; 400 if the private document limit is exceeded; 500 for processing errors.
    """
    collection = await get_collection_and_validate_ownership(
        collection_id, requesting_user
    )
    # Attached documents go through POST /conversations/{id}/documents, which
    # enforces the per-conversation caps this route does not know about.
    if collection.conversation_id:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "conversation_collection",
                "message": "Attach documents to this conversation instead.",
            },
        )

    file_count = len(files)
    slots_reserved = False
    created_docs: List[DocumentModel] = []
    try:
        await reserve_private_document_slots(requesting_user.id, file_count)
        slots_reserved = True

        logger.info(
            f"Received {file_count} files for processing in collection {collection_id}"
        )

        docs_data = [
            DocumentModel(
                user_id=requesting_user.id,
                collection_id=collection_id,
                name=file.filename,
                filename=file.filename,
                file_type=os.path.splitext(file.filename)[1].lstrip("."),
                source_url=metadata_urls[i] if metadata_urls else None,
                status=DOCUMENT_QUEUED if config.FEATURE_BACKGROUND_INGEST else None,
            )
            for i, file in enumerate(files)
        ]

        created_docs = await DocumentModel.bulk_create(docs_data)

        effective_model = collection.embeddings_model or embeddings_model
        if config.FEATURE_BACKGROUND_INGEST:
            job = await enqueue_upload(
                user_id=requesting_user.id,
                collection_id=collection_id,
                files=files,
                documents=created_docs,
                embeddings_model=effective_model,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                source_urls=metadata_urls if isinstance(metadata_urls, list) else None,
            )
            response.status_code = 202
            return _queued_response(job, collection_id, created_docs)

        result = await document_service.add_documents(
            collection_id=collection_id,
            user_id=requesting_user.id,
            files=files,
            request=AddDocumentRequest(
                embeddings_model=effective_model,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                metadata_urls=metadata_urls,
                metadata_names=metadata_names,
            ),
            metadata_urls=metadata_urls,
            metadata_names=metadata_names,
            document_ids=[doc.id for doc in created_docs],
        )

        if not result.success:
            await _rollback_uploaded_docs(
                requesting_user.id, collection_id, created_docs
            )
            created_docs = []
            raise HTTPException(status_code=500, detail=result.error)

        result_data = dict(result.data or {})
        result_data.pop("chunk_counts", None)
        ingested_ids = result_data.pop("ingested_document_ids", None)
        if ingested_ids is not None:
            ingested_set = set(ingested_ids)
            skipped_docs = [doc for doc in created_docs if doc.id not in ingested_set]
            if skipped_docs:
                await _rollback_uploaded_docs(
                    requesting_user.id, collection_id, skipped_docs
                )
                await release_private_document_slots(
                    requesting_user.id, len(skipped_docs)
                )
                created_docs = [
                    doc for doc in created_docs if doc.id in ingested_set
                ]

        return result_data
    except Exception as e:
        if created_docs:
            await _rollback_uploaded_docs(
                requesting_user.id, collection_id, created_docs
            )
            created_docs = []
        if slots_reserved:
            await release_private_document_slots(requesting_user.id, file_count)
        if isinstance(e, HTTPException):
            raise
        logger.error(f"Error processing documents: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Error processing documents: {str(e)}"
        )


def _queued_response(
    job: DocumentIngestJob, collection_id: str, documents: List[DocumentModel]
) -> dict:
    return {
        "job_id": job.id,
        "status": job.status,
        "collection_id": collection_id,
        "documents": [
            {
                "document_id": doc.id,
                "name": doc.name,
                # A text-only upload read in the sandbox is written done: ready already.
                "status": DOCUMENT_READY if job.status == JOB_DONE else DOCUMENT_QUEUED,
            }
            for doc in documents
        ],
    }


@router.get("/document-ingest-jobs/{job_id}")
async def get_document_ingest_job(
    job_id: str = Path(..., description="Job ID"),
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Progress of a background document upload.

    Args:
        job_id (str): The ``job_id`` the upload answered with.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        The status (queued, running, parsing, done or failed), the error code
        when it failed, the chunk count per ready document, and ``documents``:
        per file its ``document_id``, ``status`` (queued, processing, ready or
        failed) and ``error_code``, plus ``pages_done`` and ``pages_total``
        while the parser reads it, and ``pages`` and ``parse_seconds`` once it
        has. A done job can hold failed files.

    Raises:
        HTTPException: 404 if the job is not found or belongs to another user.
    """
    job = await DocumentIngestJob.find_by_id_on_primary(job_id)
    if not job or job.user_id != requesting_user.id:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job.id,
        "status": job.status,
        "error_code": job.error_code,
        "chunk_counts": job.chunk_counts,
        "documents": await _with_parse_stats(document_outcomes(job)),
    }


async def _with_parse_stats(outcomes: List[dict]) -> List[dict]:
    """*outcomes* with the ``pages`` and ``parse_seconds`` of each ready document."""
    ready = [ObjectId(doc["document_id"]) for doc in outcomes if doc["status"] == "ready"]
    if not ready:
        return outcomes
    rows = await DocumentModel.get_primary_collection().find(
        {"_id": {"$in": ready}}, {"pages": 1, "parse_seconds": 1}
    ).to_list(length=len(ready))
    stats = {str(row["_id"]): row for row in rows}
    return [
        {
            **doc,
            "pages": stats[doc["document_id"]].get("pages"),
            "parse_seconds": stats[doc["document_id"]].get("parse_seconds"),
        }
        if doc["document_id"] in stats
        else doc
        for doc in outcomes
    ]


def _conversation_document_error(status_code: int, code: str, message: str):
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}
    )


def _conversation_document_limit() -> int:
    """Largest file the conversation route takes: 100 MB when the parser reads it in the
    background, 10 MB on the inline path, which reads and parses every file in the request."""
    if config.FEATURE_BACKGROUND_INGEST:
        return MAX_CONVERSATION_DOCUMENT_BYTES
    return MAX_INLINE_CONVERSATION_DOCUMENT_BYTES


async def _validate_conversation_files(files: List[UploadFile]) -> None:
    """Reject a wrong type (415) or an oversize file (413) before any slot is taken."""
    limit = _conversation_document_limit()
    for file in files:
        extension = os.path.splitext(file.filename or "")[1].lower()
        if extension not in CONVERSATION_DOCUMENT_EXTENSIONS:
            raise _conversation_document_error(
                415,
                "conversation_document_type",
                f"{file.filename} is not a PDF, TXT or MD file.",
            )
        if await upload_size(file) > limit:
            raise _conversation_document_error(
                413,
                "conversation_document_size",
                f"{file.filename} is larger than {limit // (1024 * 1024)} MB.",
            )


@router.post(
    "/conversations/{conversation_id}/documents",
    dependencies=[Depends(enforce_request_rate("upload"))],
)
async def upload_conversation_documents(
    response: Response,
    conversation_id: str = Path(..., description="Conversation ID"),
    files: List[UploadFile] = File(...),
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Attach documents to one conversation.

    The files are parsed, chunked and embedded into a collection that belongs to
    the conversation: chat in it searches them, and GET /collections does not
    list it. Each file also takes one of the user's private document slots.

    Args:
        conversation_id (str): Conversation identifier.
        files (list[UploadFile]): PDF, TXT or MD files, at most 10 MB each
            (100 MB with FEATURE_BACKGROUND_INGEST).
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        The collection id and, per document, its id, name and chunk count.

    Raises:
        HTTPException: 404 if the feature is off or the conversation is not
        found or belongs to another user; 415 for a file type other than pdf,
        txt or md; 413 for a file over 10 MB (100 MB with
        FEATURE_BACKGROUND_INGEST), or files that split into more
        than 600 chunks together; 400 ``conversation_document_limit`` past 10 documents in
        the conversation, or the private document limit; 422 if no file yields
        any text; 504 ``conversation_document_timeout`` past the upload
        deadline; 500 ``conversation_document_failed`` for anything else.
    """
    if not config.FEATURE_CONVERSATION_DOCUMENTS:
        raise HTTPException(status_code=404, detail="Not Found")

    # Primary: a client may create the conversation and attach a file right away,
    # before a secondary has the new row (backend #281, #288).
    conversation = await Conversation.find_by_id_on_primary(conversation_id)
    # Another user's conversation answers like a missing one, so the route never
    # confirms that an id exists.
    if not conversation or conversation.user_id != requesting_user.id:
        raise HTTPException(status_code=404, detail="Conversation not found")

    await _validate_conversation_files(files)

    # Counted without creating the collection: an upload refused below must not
    # leave an empty collection behind for every chat turn to search.
    existing = await get_conversation_collection(requesting_user.id, conversation_id)
    attached = await count_attached_documents(existing.id) if existing else 0
    # Two uploads racing past this count can exceed the cap by the smaller
    # batch; the private document counter below stays exact either way.
    if attached + len(files) > MAX_CONVERSATION_DOCUMENTS:
        raise _conversation_document_error(
            400,
            "conversation_document_limit",
            f"A conversation holds at most {MAX_CONVERSATION_DOCUMENTS} documents "
            f"({attached} already attached).",
        )

    file_count = len(files)
    slots_held = 0
    collection: Optional[Collection] = None
    created_docs: List[DocumentModel] = []
    try:
        await reserve_private_document_slots(requesting_user.id, file_count)
        slots_held = file_count
        collection = await get_or_create_conversation_collection(
            requesting_user.id, conversation_id
        )
        # Before the deadline: a deadline hitting inside insert_many would leave
        # rows that created_docs does not know about, so nothing rolls them back.
        created_docs = await DocumentModel.bulk_create(
            [
                DocumentModel(
                    user_id=requesting_user.id,
                    collection_id=collection.id,
                    name=file.filename,
                    filename=file.filename,
                    file_type=os.path.splitext(file.filename)[1].lstrip("."),
                    file_size=file.size,
                    status=DOCUMENT_QUEUED if config.FEATURE_BACKGROUND_INGEST else None,
                )
                for file in files
            ]
        )
        # A delete of the conversation's last document may have dropped the
        # collection between get_or_create and the insert above: put it back,
        # or these rows would sit under a collection nothing can find.
        await keep_conversation_collection(collection)
        if config.FEATURE_BACKGROUND_INGEST:
            job = await enqueue_upload(
                user_id=requesting_user.id,
                collection_id=collection.id,
                files=files,
                documents=created_docs,
                embeddings_model=collection.embeddings_model,
                chunk_size=DEFAULT_CHUNK_SIZE,
                chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                max_chunks=MAX_CONVERSATION_DOCUMENT_CHUNKS,
            )
            response.status_code = 202
            return _queued_response(job, collection.id, created_docs)
        names = [file.filename for file in files]
        with anyio.fail_after(CONVERSATION_DOCUMENT_DEADLINE_SECONDS):
            result = await document_service.add_documents(
                collection_id=collection.id,
                user_id=requesting_user.id,
                files=files,
                request=AddDocumentRequest(
                    embeddings_model=collection.embeddings_model,
                    chunk_size=DEFAULT_CHUNK_SIZE,
                    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                    metadata_names=names,
                ),
                # add_documents skips a file without a source name.
                metadata_names=names,
                document_ids=[doc.id for doc in created_docs],
                max_chunks=MAX_CONVERSATION_DOCUMENT_CHUNKS,
                qdrant_timeout_s=CONVERSATION_DOCUMENT_QDRANT_TIMEOUT_SECONDS,
            )

        if not result.success:
            if result.message == "too_many_chunks":
                raise _conversation_document_error(
                    413,
                    "conversation_document_chunks",
                    "The files are too long: one upload holds at most "
                    f"{MAX_CONVERSATION_DOCUMENT_CHUNKS} chunks in total.",
                )
            if result.error:
                raise RuntimeError(result.error)
            raise _conversation_document_error(
                422,
                "conversation_document_unreadable",
                "No text could be read from the uploaded files.",
            )

        result_data = result.data or {}
        ingested = set(result_data.get("ingested_document_ids") or [])
        chunk_counts = result_data.get("chunk_counts") or {}
        skipped_docs = [doc for doc in created_docs if doc.id not in ingested]
        if skipped_docs:
            created_docs = [doc for doc in created_docs if doc.id in ingested]
            removed = await _rollback_conversation_upload(
                requesting_user.id, collection.id, skipped_docs
            )
            if removed:
                await release_private_document_slots(requesting_user.id, removed)
                slots_held -= removed

        for doc in created_docs:
            await DocumentModel.get_collection().update_one(
                {"_id": ObjectId(doc.id)},
                {"$set": {"chunk_count": chunk_counts.get(doc.id, 0)}},
            )
        stored = await DocumentModel.get_primary_collection().find(
            {"_id": {"$in": [ObjectId(doc.id) for doc in created_docs]}}
        ).to_list(length=None)

        return {
            "collection_id": collection.id,
            "documents": [
                {
                    "document_id": str(row["_id"]),
                    "name": row.get("name"),
                    "chunk_count": row.get("chunk_count"),
                }
                for row in stored
            ],
            "skipped": [doc.name for doc in skipped_docs],
        }
    except Exception as e:
        # Slots go back only with the rows this upload removed itself: rows the
        # rollback could not remove keep theirs, and rows a delete removed
        # meanwhile were released by that delete. Before any row exists, the
        # whole reservation goes back.
        to_release = slots_held
        if created_docs:
            to_release = await _rollback_conversation_upload(
                requesting_user.id, collection.id, created_docs
            )
        if to_release:
            await release_private_document_slots(requesting_user.id, to_release)
        if collection is not None:
            await delete_conversation_collection_if_empty(collection)
        if isinstance(e, TimeoutError):
            raise _conversation_document_error(
                504,
                "conversation_document_timeout",
                "The documents took too long to process. Try fewer or smaller files.",
            )
        if isinstance(e, HTTPException):
            raise
        logger.error(
            "Error attaching documents to conversation %s",
            conversation_id,
            exc_info=True,
        )
        raise _conversation_document_error(
            500,
            "conversation_document_failed",
            "The documents could not be processed. Try again.",
        )


async def _rollback_conversation_upload(
    user_id: str, collection_id: str, docs: List[DocumentModel]
) -> int:
    """Roll back an attached-documents upload within its time budget.

    Returns how many rows it deleted, 0 when the budget runs out first: the
    request still answers in time, and the log names the documents left for a
    manual cleanup.
    """
    removed = 0
    with anyio.move_on_after(CONVERSATION_DOCUMENT_ROLLBACK_SECONDS) as scope:
        removed = await _rollback_uploaded_docs(
            user_id,
            collection_id,
            docs,
            qdrant_timeout_s=CONVERSATION_DOCUMENT_QDRANT_TIMEOUT_SECONDS,
            abandon_on_cancel=True,
        )
    if scope.cancelled_caught:
        logger.error(
            "conversation_document_rollback_incomplete collection_id=%s documents=%s",
            collection_id,
            ",".join(doc.id for doc in docs),
        )
        return 0
    return removed


async def _require_own_conversation(conversation_id: str, user: User) -> None:
    """404 when the feature is off, or the conversation is missing or not the user's."""
    if not config.FEATURE_CONVERSATION_DOCUMENTS:
        raise HTTPException(status_code=404, detail="Not Found")
    # Primary and 404 for the same reasons as the upload route above.
    conversation = await Conversation.find_by_id_on_primary(conversation_id)
    if not conversation or conversation.user_id != user.id:
        raise HTTPException(status_code=404, detail="Conversation not found")


@router.get("/conversations/{conversation_id}/documents")
async def list_conversation_documents(
    conversation_id: str = Path(..., description="Conversation ID"),
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    List the documents attached to one conversation, oldest first.

    A document appears once its upload has finished, so every entry has a
    ``chunk_count`` above 0. With background ingest, documents still being
    processed are listed too, with ``status`` "queued" and no ``chunk_count``.

    Args:
        conversation_id (str): Conversation identifier.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Per document: its id, name, chunk count, file type and size.

    Raises:
        HTTPException: 404 if the feature is off or the conversation is not
        found or belongs to another user.
    """
    await _require_own_conversation(conversation_id, requesting_user)
    if config.FEATURE_BACKGROUND_INGEST:
        documents = await list_conversation_documents_with_pending(
            requesting_user.id, conversation_id
        )
    else:
        documents = await list_attached_documents(requesting_user.id, conversation_id)
    return {
        "documents": [
            {
                "document_id": doc.id,
                "name": doc.name,
                "chunk_count": doc.chunk_count,
                "file_type": doc.file_type,
                "file_size": doc.file_size,
                "status": doc.status or ("ready" if doc.chunk_count else None),
                "pages": doc.pages,
                "parser": doc.parser,
            }
            for doc in documents
        ]
    }


@router.delete("/conversations/{conversation_id}/documents/{document_id}")
async def delete_conversation_document(
    conversation_id: str = Path(..., description="Conversation ID"),
    document_id: str = Path(..., description="Document ID"),
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Remove one document from a conversation: its points, its row and its slot.

    Args:
        conversation_id (str): Conversation identifier.
        document_id (str): Document identifier.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Confirmation message.

    Raises:
        HTTPException: 404 if the feature is off, the conversation is not found
        or belongs to another user, or the document is not attached to it or
        its upload is still running; 500 ``conversation_document_cleanup_failed``
        if it could not be deleted, which a retry can finish. A retry may
        answer 404 when an earlier request already deleted the document.
    """
    await _require_own_conversation(conversation_id, requesting_user)
    if not await delete_attached_document(
        requesting_user.id, conversation_id, document_id
    ):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": "Document deleted successfully"}


# Originals the conversation route accepts (CONVERSATION_DOCUMENT_EXTENSIONS).
_DOCUMENT_MEDIA_TYPES = {".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown"}


@router.get("/conversations/{conversation_id}/documents/{document_id}/file")
async def download_conversation_document(
    conversation_id: str = Path(..., description="Conversation ID"),
    document_id: str = Path(..., description="Document ID"),
    requesting_user: User = Depends(get_current_user),
) -> Response:
    """
    The original file of one document of a conversation, from object storage.

    Raises:
        HTTPException: 404 if the conversation, the document or its stored
        original is not found, or belongs to another user.
    """
    await _require_own_conversation(conversation_id, requesting_user)
    collection = await get_conversation_collection(requesting_user.id, conversation_id)
    row = await DocumentModel.find_by_id(document_id) if ObjectId.is_valid(document_id) else None
    if (
        not collection
        or not row
        or row.collection_id != collection.id
        or row.user_id != requesting_user.id
        or not row.storage_key
    ):
        raise HTTPException(status_code=404, detail="Document not found")
    from src.services.storage import ObjectNotFoundError, storage_service

    from src.routers.artifact import content_disposition

    try:
        obj = await storage_service.get_object(row.storage_key)
    except ObjectNotFoundError:
        raise HTTPException(status_code=404, detail="Document not found")
    # As artifact.py serves a file: streamed (up to 100 MB, never held in memory), a
    # Content-Disposition any name can travel in (a raw "論文.pdf" made the latin-1 header
    # raise), and the type from the extension we accepted, not the upload's claim.
    extension = os.path.splitext(row.storage_key)[1].lower()
    headers = {
        "Cache-Control": "private, no-cache",
        "Vary": "Authorization",
        "X-Content-Type-Options": "nosniff",
        "Content-Disposition": content_disposition("attachment", row.name or "document"),
    }
    if obj.get("ContentLength") is not None:
        headers["Content-Length"] = str(obj["ContentLength"])
    return StreamingResponse(
        storage_service.stream_body(obj["Body"]),
        media_type=_DOCUMENT_MEDIA_TYPES.get(extension, "application/octet-stream"),
        headers=headers,
    )


@router.delete("/collections/{collection_id}/documents/{document_id}")
async def delete_document(
    collection_id: str = Path(..., description="Collection ID"),
    document_id: str = Path(..., description="Document ID"),
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Delete a document from a collection.

    Removes the document record and attempts to delete associated vectors.

    Args:
        collection_id (str): Collection identifier.
        document_id (str): Document identifier.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Confirmation message.

    Raises:
        HTTPException: 404 if not found; 400 if document not in collection; 403 if deletion is forbidden.
    """
    await get_collection_and_validate_ownership(collection_id, requesting_user)

    document = await DocumentModel.find_by_id(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    if document.collection_id != collection_id:
        raise HTTPException(
            status_code=400, detail="Document does not belong to this collection"
        )

    if document.user_id != requesting_user.id:
        raise HTTPException(
            status_code=403, detail="You are not allowed to delete this document"
        )

    vector_store = VectorStoreManager()
    try:
        await anyio.to_thread.run_sync(
            partial(
                vector_store.delete_private_docs,
                user_id=requesting_user.id,
                collection_id=collection_id,
                metadata={"metadata.document_id": document_id},
            )
        )
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Failed to delete vectors for document {document_id}: {e}")

    await document.delete()
    await release_private_document_slots(requesting_user.id, 1)
    await delete_document_files(
        requesting_user.id, document_id, document.storage_key, document.storage_bytes
    )
    return {"message": "Document and embeddings deleted successfully"}
