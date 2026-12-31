"""Files attached in the composer and parsed before Send (src/services/document_drafts.py)."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile

from src import config
from src.constants import MAX_CONVERSATION_DOCUMENTS
from src.database.models.user import User
from src.middlewares.auth import get_current_user
from src.routers.document import (
    _conversation_document_error,
    _require_own_conversation,
    _validate_conversation_files,
)
from src.services import document_drafts
from src.services.conversation_documents import count_attached_documents, get_conversation_collection
from src.services.document_ingest import document_outcomes
from src.services.request_rate_limiter import enforce_request_rate

router = APIRouter()
logger = logging.getLogger(__name__)


def _require_feature() -> None:
    if not (config.FEATURE_CONVERSATION_DOCUMENTS and config.FEATURE_BACKGROUND_INGEST):
        raise HTTPException(status_code=404, detail="Not Found")


@router.post("/document-drafts", dependencies=[Depends(enforce_request_rate("upload"))])
async def create_document_draft(
    file: UploadFile, requesting_user: User = Depends(get_current_user)
) -> dict:
    """
    Start parsing a file before its message is sent.

    Returns:
        ``token``, for the three routes below.

    Raises:
        HTTPException: 404 if conversation documents or background ingest are
        off; 415 or 413 for the file's type or size; 422 for an empty file; 429
        past 10 drafts; 403 ``storage_quota_exceeded``.
    """
    _require_feature()
    await _validate_conversation_files([file])
    draft = await document_drafts.create_draft(requesting_user, file)
    return {"token": draft.id}


@router.get("/document-drafts/{token}")
async def get_document_draft(
    token: str, response: Response, requesting_user: User = Depends(get_current_user)
) -> dict:
    """
    Progress of a draft.

    Returns:
        ``stage``: queued, inspect, extract (with ``done`` and ``total`` pages),
        ready (with ``total`` pages and ``parse_seconds``) or failed (with
        ``message``).

    Raises:
        HTTPException: 404 if the draft expired or belongs to another user.
    """
    _require_feature()
    response.headers["Cache-Control"] = "no-store"
    return await document_drafts.draft_status(requesting_user.id, token)


@router.delete("/document-drafts/{token}")
async def delete_document_draft(
    token: str, requesting_user: User = Depends(get_current_user)
) -> dict:
    """Remove a draft and its files. ``removed`` is false when there was none."""
    return {"removed": await document_drafts.delete_draft(requesting_user.id, token)}


@router.post("/document-drafts/{token}/attach/{conversation_id}")
async def attach_document_draft(
    token: str,
    conversation_id: str,
    response: Response,
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Make a ready draft a document of a conversation, without parsing it again.

    Returns:
        202 with the same body as POST /conversations/{id}/documents.

    Raises:
        HTTPException: 404 if the draft or the conversation is not found or
        belongs to another user; 409 if the draft is not ready or was attached
        already; 400 ``conversation_document_limit`` past 10 documents in the
        conversation, or the private document limit; 500
        ``conversation_document_failed`` for anything else.
    """
    _require_feature()
    await _require_own_conversation(conversation_id, requesting_user)
    collection = await get_conversation_collection(requesting_user.id, conversation_id)
    attached = await count_attached_documents(collection.id) if collection else 0
    if attached >= MAX_CONVERSATION_DOCUMENTS:
        raise _conversation_document_error(
            400,
            "conversation_document_limit",
            f"A conversation holds at most {MAX_CONVERSATION_DOCUMENTS} documents "
            f"({attached} already attached).",
        )
    try:
        job = await document_drafts.attach_draft(requesting_user.id, token, conversation_id)
    except HTTPException:
        raise
    except Exception:
        logger.error("Error attaching draft to conversation %s", conversation_id, exc_info=True)
        raise _conversation_document_error(
            500, "conversation_document_failed", "The documents could not be processed. Try again."
        )
    response.status_code = 202
    names = {file.document_id: file.filename for file in job.files}
    return {
        "job_id": job.id,
        "status": job.status,
        "collection_id": job.collection_id,
        "documents": [
            {"document_id": d["document_id"], "name": names[d["document_id"]], "status": d["status"]}
            for d in document_outcomes(job)
        ],
    }
