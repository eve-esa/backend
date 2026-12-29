"""Documents parsed while they are still attached to the composer, before Send.

POST /document-drafts stores the file and sends the same parse job as an upload; the browser
polls the draft for its progress. The files live under the task's layout with "drafts" in the
place of the conversation, so the parser and its permissions need nothing new:
``users/<user>/conversations/drafts/uploads/<draft>/``. Send attaches a ready draft: its files
are copied to the conversation's folder and the parser's result is handled as any other
(document_ingest.py), under the same document id.

A draft is removed by its owner, by Send, or DRAFT_TTL_S after the browser's last poll.
"""

from __future__ import annotations

import asyncio
import logging
import random
from datetime import datetime, timedelta, timezone
from typing import Optional

from bson import ObjectId
from fastapi import HTTPException, UploadFile
from pymongo import ReturnDocument

from src import config
from src.constants import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MAX_CONVERSATION_DOCUMENT_CHUNKS,
    MAX_CONVERSATION_DOCUMENTS,
)
from src.database.models.collection import Collection
from src.database.models.document import Document
from src.database.models.document_draft import (
    DRAFT_ATTACHING,
    DRAFT_DELETED,
    DRAFT_FAILED,
    DRAFT_PROCESSING,
    DRAFT_QUEUED,
    DRAFT_READY,
    DRAFT_UPLOADING,
    DocumentDraft,
)
from src.database.models.document_ingest_job import (
    JOB_DONE,
    JOB_PARSING,
    PARSE_DONE,
    PARSE_PROCESSING,
    DocumentIngestJob,
    IngestJobFile,
)
from src.database.models.user import User
from src.services import document_ingest as ingest
from src.services import document_parser_queue as parser_queue
from src.services.conversation_documents import (
    delete_conversation_collection_if_empty,
    documents_in_sandbox,
    get_or_create_conversation_collection,
    keep_conversation_collection,
)
from src.services.private_document_limit import (
    release_private_document_slots,
    reserve_private_document_slots,
)
from src.services.storage_quota import (
    quota_bytes_for,
    release_storage,
    reserve_storage,
    storage_quota_http,
)

logger = logging.getLogger(__name__)

DRAFT_FOLDER = "drafts"
DRAFT_TTL_S = 3600
SWEEP_S = 300
# A poll renews seen_at at most this often.
SEEN_EVERY_S = 60

_WAITING = (DRAFT_QUEUED, DRAFT_PROCESSING)
_HIDDEN = (DRAFT_UPLOADING, DRAFT_DELETED)

_ERRORS = {
    ingest.ERROR_UNREADABLE: "Could not read the file. Check that it opens and is unlocked.",
    ingest.ERROR_TOO_MANY_PAGES: "This file has too many pages.",
    ingest.ERROR_PARSER_UNAVAILABLE: "Reading documents is not available right now. Try again later.",
}
_ERROR_DEFAULT = "Processing failed. Please retry."


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _prefix(draft: DocumentDraft) -> str:
    return ingest.document_prefix(draft.user_id, draft.id, DRAFT_FOLDER)


def _gone() -> HTTPException:
    return HTTPException(404, "Attachment expired. Retry to prepare it again.")


async def _set(draft_id: str, **fields) -> None:
    await DocumentDraft.get_collection().update_one({"_id": ObjectId(draft_id)}, {"$set": fields})


async def create_draft(user: User, file: UploadFile) -> DocumentDraft:
    """Store *file* and send it to the parser. The caller checked its type and size."""
    size = await ingest.upload_size(file)
    if not size:
        raise HTTPException(422, "This file is empty.")
    held = await DocumentDraft.get_primary_collection().count_documents(
        {"user_id": user.id, "status": {"$nin": [DRAFT_DELETED, DRAFT_ATTACHING]}}
    )
    if held >= MAX_CONVERSATION_DOCUMENTS:
        raise HTTPException(429, "Remove an attachment before adding more.")
    now = _now()
    draft = await DocumentDraft.create(
        user_id=user.id,
        filename=file.filename,
        content_type=file.content_type or "application/octet-stream",
        file_size=size,
        queued_at=now,
        seen_at=now,
    )
    cap = quota_bytes_for(user)
    accepted, used = await reserve_storage(user.id, size, cap)
    if not accepted:
        await DocumentDraft.get_collection().delete_one({"_id": ObjectId(draft.id)})
        raise storage_quota_http(used, cap or 0, size)
    try:
        draft.storage_key = ingest._storage_key(user.id, draft.id, draft.filename, DRAFT_FOLDER)
        await _set(draft.id, storage_key=draft.storage_key, storage_bytes=size)
    except BaseException:
        await release_storage(user.id, size)
        raise
    try:
        await file.seek(0)
        body = await file.read()
        await ingest.storage_service.put_object(draft.storage_key, body, draft.content_type)
        del body
        if documents_in_sandbox() and ingest._is_text(_job_file(draft, draft.storage_key)):
            # Its original is the text: nothing to parse.
            await _set(draft.id, status=DRAFT_READY)
            return draft
        # Before the send: the first result can arrive at once.
        await _set(draft.id, status=DRAFT_QUEUED)
        await parser_queue.send_jobs(
            [
                parser_queue.job_body(
                    document_id=draft.id,
                    key=draft.storage_key,
                    filename=draft.filename,
                    user_id=user.id,
                    collection_id="",
                )
            ]
        )
    except BaseException:
        await delete_draft(user.id, draft.id)
        raise
    logger.info("document_drafts.sent_to_parser draft_id=%s", draft.id)
    return draft


async def find_draft(user_id: str, draft_id: str) -> DocumentDraft:
    """The user's draft, or 404."""
    draft = await DocumentDraft.find_by_id_on_primary(draft_id) if ObjectId.is_valid(draft_id) else None
    if draft is None or draft.user_id != user_id or draft.status in _HIDDEN:
        raise _gone()
    return draft


def _failed(code: Optional[str]) -> dict:
    ours = ingest._PARSER_ERRORS.get(code or "", ingest.ERROR_INTERNAL)
    return {"stage": "failed", "message": _ERRORS.get(ours, _ERROR_DEFAULT)}


async def draft_status(user_id: str, draft_id: str) -> dict:
    """The stage the composer shows, with the pages read so far or the parsing time."""
    draft = await find_draft(user_id, draft_id)
    now = _now()
    await DocumentDraft.get_collection().update_one(
        {"_id": ObjectId(draft.id), "seen_at": {"$lt": now - timedelta(seconds=SEEN_EVERY_S)}},
        {"$set": {"seen_at": now}},
    )
    if draft.status in _WAITING:
        queued_at = draft.queued_at
        if queued_at.tzinfo is None:
            queued_at = queued_at.replace(tzinfo=timezone.utc)
        if (now - queued_at).total_seconds() > config.PARSE_TIMEOUT_SECONDS:
            return _failed("parse_timeout")
    if draft.status == DRAFT_FAILED:
        return _failed(draft.error_code)
    if draft.status == DRAFT_QUEUED:
        return {"stage": "queued"}
    if draft.status == DRAFT_PROCESSING:
        if draft.pages_total is None:
            return {"stage": "inspect"}
        return {"stage": "extract", "done": draft.pages_done, "total": draft.pages_total}
    result = draft.result or {}
    status = {"stage": "ready"}
    if result.get("pages"):
        status["total"] = result["pages"]
    if result.get("seconds") is not None:
        status["parse_seconds"] = result["seconds"]
    return status


async def take_draft_result(result: dict) -> None:
    """A message from parse-results whose document no ingest job waits for."""
    if not ObjectId.is_valid(result["document_id"]):
        return
    waiting = {"_id": ObjectId(result["document_id"]), "status": {"$in": list(_WAITING)}}
    status = result["status"]
    if status == "processing":
        update = {"$set": {"status": DRAFT_PROCESSING}}
        pages = ingest.reported_pages(result)
        if pages:
            # $max: SQS can deliver an older count after a newer one.
            update["$max"] = {"pages_done": pages[0]}
            update["$set"]["pages_total"] = pages[1]
    elif status == "ready":
        update = {"$set": {"status": DRAFT_READY, "result": result}}
    else:
        update = {"$set": {"status": DRAFT_FAILED, "error_code": result.get("error_code")}}
    taken = await DocumentDraft.get_collection().update_one(waiting, update)
    if taken.matched_count and status != "processing":
        logger.info(
            "document_drafts.%s draft_id=%s pages=%s seconds=%s code=%s",
            status, result["document_id"], result.get("pages"), result.get("seconds"),
            result.get("error_code"),
        )


async def delete_draft(user_id: str, draft_id: str) -> bool:
    """Remove a draft's files and give its bytes back. False when there is none to remove."""
    if not ObjectId.is_valid(draft_id):
        return False
    row = await DocumentDraft.get_primary_collection().find_one_and_update(
        {
            "_id": ObjectId(draft_id),
            "user_id": user_id,
            "status": {"$nin": [DRAFT_DELETED, DRAFT_ATTACHING]},
        },
        {"$set": {"status": DRAFT_DELETED, "storage_bytes": 0}},
        return_document=ReturnDocument.BEFORE,
    )
    if row is None:
        return False
    draft = DocumentDraft.from_dict(row)
    await ingest._delete_prefix(user_id, _prefix(draft), draft.id, draft.storage_bytes)
    return True


def _job_file(draft: DocumentDraft, key: str) -> IngestJobFile:
    return IngestJobFile(document_id=draft.id, filename=draft.filename, storage_key=key)


async def attach_draft(user_id: str, draft_id: str, conversation_id: str) -> DocumentIngestJob:
    """Make a ready draft a document of the conversation. The caller checked the conversation.

    Returns the document's ingest job, finished. Refused or failed before the document exists,
    the draft is ready again for another Send.
    """
    draft = await find_draft(user_id, draft_id)
    row = await DocumentDraft.get_primary_collection().find_one_and_update(
        {"_id": ObjectId(draft.id), "status": DRAFT_READY},
        {"$set": {"status": DRAFT_ATTACHING}},
        return_document=ReturnDocument.AFTER,
    )
    if row is None:
        if draft.status == DRAFT_ATTACHING:
            raise HTTPException(409, "This file has already been attached.")
        raise HTTPException(409, "Wait for the attachment to finish processing.")
    draft = DocumentDraft.from_dict(row)
    charged = draft.storage_bytes
    folder = ingest.document_prefix(user_id, draft.id, conversation_id)
    file = _job_file(draft, folder + draft.storage_key.rsplit("/", 1)[1])
    collection: Optional[Collection] = None
    slot = False
    try:
        await reserve_private_document_slots(user_id, 1)
        slot = True
        collection = await get_or_create_conversation_collection(user_id, conversation_id)
        records = await ingest._folder_bytes(_prefix(draft))
        await asyncio.gather(
            *(
                ingest.storage_service.copy_object(r["key"], folder + r["key"][len(_prefix(draft)):])
                for r in records
            )
        )
        document = Document(
            user_id=user_id,
            collection_id=collection.id,
            name=draft.filename,
            filename=draft.filename,
            file_type=file.storage_key.rsplit(".", 1)[1],
            file_size=draft.file_size,
            status=ingest.DOCUMENT_QUEUED,
            storage_key=file.storage_key,
            storage_bytes=charged,
        )
        await Document.get_collection().insert_one({**document.to_dict(), "_id": ObjectId(draft.id)})
        await _set(draft.id, storage_bytes=0)  # the document's charge now
        # A delete of the conversation's last document may have dropped the collection.
        await keep_conversation_collection(collection)
        parsed = draft.result is not None
        if not parsed:
            await ingest._set_ready(draft.id, pages=1)
        now = _now()
        job = await DocumentIngestJob.create(
            user_id=user_id,
            collection_id=collection.id,
            files=[file],
            embeddings_model=collection.embeddings_model,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
            max_chunks=MAX_CONVERSATION_DOCUMENT_CHUNKS,
            embed=not documents_in_sandbox(),
            available_at=now,
            status=JOB_PARSING if parsed else JOB_DONE,
            lease_expires_at=now + timedelta(seconds=config.PARSE_TIMEOUT_SECONDS) if parsed else None,
            finished_at=None if parsed else now,
            parse_state={draft.id: PARSE_PROCESSING if parsed else PARSE_DONE},
        )
    except BaseException:
        await Document.get_collection().delete_one({"_id": ObjectId(draft.id)})
        if slot:
            await release_private_document_slots(user_id, 1)
        await ingest._delete_prefix(user_id, folder, draft.id)
        if collection is not None:
            await delete_conversation_collection_if_empty(collection)
        await _set(draft.id, status=DRAFT_READY, storage_bytes=charged)
        raise
    try:
        if not parsed:
            ingest.log_outcome(job, JOB_DONE)
        else:
            outputs = {
                name: folder + key.rsplit("/", 1)[1]
                for name, key in (draft.result.get("outputs") or {}).items()
            }
            await ingest.handle_parse_result({**draft.result, "outputs": outputs})
    except Exception:
        await ingest._fail(job, ingest.ERROR_INTERNAL)
        raise
    finally:
        # The document has its own copy, or the job failed and dropped it.
        await DocumentDraft.get_collection().delete_one({"_id": ObjectId(draft.id)})
        await ingest._delete_prefix(user_id, _prefix(draft), draft.id)
    logger.info("document_drafts.attached document_id=%s job_id=%s", draft.id, job.id)
    return await DocumentIngestJob.find_by_id_on_primary(job.id) or job


async def expire_drafts(older_than_s: float = DRAFT_TTL_S) -> int:
    """Remove the drafts no browser has asked about for *older_than_s*."""
    removed = 0
    while True:
        row = await DocumentDraft.get_primary_collection().find_one_and_delete(
            {"seen_at": {"$lte": _now() - timedelta(seconds=older_than_s)}}
        )
        if row is None:
            return removed
        draft = DocumentDraft.from_dict(row)
        await ingest._delete_prefix(draft.user_id, _prefix(draft), draft.id, draft.storage_bytes)
        removed += 1


async def sweep_loop() -> None:
    while True:
        # Jitter: workers across tasks should not sweep in step.
        await asyncio.sleep(SWEEP_S * random.uniform(0.5, 1.5))
        try:
            removed = await expire_drafts()
            if removed:
                logger.info("document_drafts.expired count=%s", removed)
        except Exception as exc:
            logger.warning("document_drafts.sweep_failed error=%s", type(exc).__name__)
