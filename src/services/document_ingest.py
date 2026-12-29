"""Parse and embed uploads outside the request (FEATURE_BACKGROUND_INGEST).

A request stores each original in object storage, writes one job and answers 202; the
document is ``queued``. A worker claims the job from Mongo with a lease and sends one message
per document to eve-esa/document-parser through SQS (parse-jobs), and the job waits in
``parsing``. The parser has every page read by the OCR model (Blablador alias-ocr) and writes
document.json and document.md next to the original. A result consumer
(parse-results) chunks each document.json by section, tables whole, every chunk with its page
numbers, embeds it, and marks the document ``ready``; a failed result marks it failed. The job
closes once every file is ready or failed.

A conversation's documents read in the sandbox (``documents_in_sandbox``, fixed on the job as
``embed`` False) skip the chunks and points: the parser's result marks the file ready as it is,
and a TXT or MD file is ready without going to the parser, its original being the text. A job with no final result after
PARSE_TIMEOUT_SECONDS fails as document_parser_unavailable.

Originals live under the task's layout:
``users/<user>/conversations/<conversation>/uploads/<document>/original.<ext>`` for a
conversation's documents, ``users/<user>/documents/<document>/`` for a private collection's.

A worker that dies mid job loses its lease and the job runs again; every attempt first removes
the points of the one before, so a retry cannot duplicate them. Slots and document rows stay
reserved while a job is pending, and go back only when it fails for good, so
``private_document_count`` always matches the document rows.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import traceback
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Dict, List, Optional, Tuple

import anyio
from bson import ObjectId
from fastapi import UploadFile
from langchain_core.documents import Document as ChunkDocument
from pymongo import ReturnDocument

from src import config
from src.core.vector_store_manager import VectorStoreManager
from src.database.models.collection import Collection
from src.database.models.document import Document
from src.database.models.user import User
from src.database.models.document_ingest_job import (
    JOB_DONE,
    JOB_FAILED,
    JOB_PARSING,
    JOB_QUEUED,
    JOB_RUNNING,
    PARSE_DONE,
    PARSE_EMBEDDING,
    PARSE_FAILED,
    PARSE_PROCESSING,
    PARSE_QUEUED,
    DocumentIngestJob,
    IngestJobFile,
)
from src.services import document_parser_queue as parser_queue
from src.services.conversation_documents import (
    delete_conversation_collection_if_empty,
    documents_in_sandbox,
)
from src.services.docling_chunks import chunks_from_docling, page_count
from src.services.private_document_limit import release_private_document_slots
from src.services.storage import storage_service
from src.services.storage_quota import (
    count_storage,
    quota_bytes_for,
    release_storage,
    reserve_storage,
    storage_quota_http,
)

logger = logging.getLogger(__name__)

DOCUMENT_QUEUED = "queued"
DOCUMENT_READY = "ready"

MAX_ATTEMPTS = 3
# The lease outlives the job timeout: a job is never re-claimed while it can run.
JOB_TIMEOUT_S = config.INGEST_JOB_TIMEOUT_SECONDS
LEASE_S = JOB_TIMEOUT_S + 60
RETRY_BACKOFF_S = 15
QDRANT_TIMEOUT_S = 30.0
ERROR_INTERNAL = "document_ingest_failed"
ERROR_UNREADABLE = "document_unreadable"
ERROR_TOO_MANY_CHUNKS = "document_too_many_chunks"
ERROR_PARSER_UNAVAILABLE = "document_parser_unavailable"
ERROR_TOO_MANY_PAGES = "document_too_many_pages"

# document-parser error codes -> ours (stable, safe to show).
_PARSER_ERRORS = {
    "unsupported_type": ERROR_UNREADABLE,
    "file_missing": ERROR_UNREADABLE,
    "corrupt_file": ERROR_UNREADABLE,
    "encrypted_file": ERROR_UNREADABLE,
    "file_too_large": ERROR_UNREADABLE,
    "ocr_unreadable": ERROR_UNREADABLE,
    "too_many_pages": ERROR_TOO_MANY_PAGES,
    # The OCR service (Blablador alias-ocr) was rate limited or down: worth trying again later.
    "ocr_rate_limited": ERROR_PARSER_UNAVAILABLE,
    "ocr_unavailable": ERROR_PARSER_UNAVAILABLE,
    # The parser ran out of Lambda time, or the OCR key / model is wrong: an operator fixes it.
    "parse_timeout": ERROR_PARSER_UNAVAILABLE,
    "ocr_misconfigured": ERROR_PARSER_UNAVAILABLE,
}
# A file not final yet: with the parser, or being embedded.
_UNFINISHED = (PARSE_QUEUED, PARSE_PROCESSING, PARSE_EMBEDDING)
# When every file of a job failed, the job reports the most specific reason.
_ERROR_PRIORITY = [
    ERROR_TOO_MANY_CHUNKS,
    ERROR_TOO_MANY_PAGES,
    ERROR_UNREADABLE,
    ERROR_PARSER_UNAVAILABLE,
    ERROR_INTERNAL,
]



def _now() -> datetime:
    return datetime.now(timezone.utc)


def _folder(file: IngestJobFile) -> str:
    """The folder of a file's original: its parser outputs sit next to it."""
    return file.storage_key.rsplit("/", 1)[0] + "/"


def document_prefix(user_id: str, document_id: str, conversation_id: Optional[str] = None) -> str:
    """Where a document's original and the parser's files live in object storage."""
    if conversation_id:
        return f"users/{user_id}/conversations/{conversation_id}/uploads/{document_id}/"
    return f"users/{user_id}/documents/{document_id}/"


def _storage_key(
    user_id: str, document_id: str, filename: str, conversation_id: Optional[str] = None
) -> str:
    extension = os.path.splitext(filename or "")[1].lower() or ".bin"
    return f"{document_prefix(user_id, document_id, conversation_id)}original{extension}"


async def _delete_prefix(user_id: str, prefix: str, document_id: str, charged: int = 0) -> None:
    """Best effort: delete a document's folder and give back the bytes it was charged.

    ``charged`` is the Document row's ``storage_bytes``: what the upload reserved for the
    original plus the parser files counted when the result was taken. Not what the folder
    holds: parser files of a failed, timed-out or deleted parse were never counted, and giving
    them back pushed ``storage_bytes_used`` below what is stored, below zero if repeated. A
    folder whose row is already gone was given back with its row: 0. A row from before
    ``storage_bytes`` existed gives back 0 too (the reconcile command corrects the counter).
    """
    try:
        await storage_service.delete_prefix(prefix)
    except Exception:
        logger.warning("document_ingest.objects_delete_failed document_id=%s", document_id)
        return
    await release_storage(user_id, int(charged or 0))


# One page of a listing: a document folder holds the original and the parser's files (parsers
# before 2026-12 also wrote one images/ object per picture, up to hundreds).
_FOLDER_LIST_MAX = 1000


async def _folder_bytes(prefix: str) -> List[dict]:
    """The objects of one document folder with their sizes."""
    records, _more = await anyio.to_thread.run_sync(
        partial(storage_service.list_key_records, prefix, _FOLDER_LIST_MAX, scan_limit=_FOLDER_LIST_MAX)
    )
    return records


async def delete_document_files(
    user_id: str, document_id: str, storage_key: Optional[str] = None, charged: Optional[int] = 0
) -> None:
    """Best effort: remove a deleted document's original and parser files.

    The folder of its stored original when the row has one (conversation or private
    collection), otherwise the private-collection layout. ``charged``: the deleted row's
    ``storage_bytes``, given back to the quota.
    """
    if storage_key and "/" in storage_key:
        await _delete_prefix(user_id, storage_key.rsplit("/", 1)[0] + "/", document_id, charged or 0)
    else:
        await _delete_prefix(user_id, document_prefix(user_id, document_id), document_id, charged or 0)


def document_outcomes(job: DocumentIngestJob) -> List[dict]:
    """Per file of *job*: ``document_id``, ``status`` (queued, processing, ready or failed) and
    ``error_code`` (one of ours, or None). A file being read also has ``pages_done`` and
    ``pages_total`` once the parser reports them. A ``done`` job can hold failed files."""
    outcomes = []
    for file in job.files:
        document_id = file.document_id
        error = None
        if job.parse_state:
            state = job.parse_state.get(document_id, PARSE_QUEUED)
            status = {PARSE_DONE: "ready", PARSE_EMBEDDING: "processing"}.get(state, state)
            if job.status in (JOB_DONE, JOB_FAILED) and status not in ("ready", "failed"):
                status = "failed"  # closed before this file was final
            if status == "failed":
                error = job.parse_errors.get(document_id) or (
                    job.error_code if job.status == JOB_FAILED else None
                )
        elif document_id in job.chunk_counts:
            status = "ready"
        elif job.status in (JOB_DONE, JOB_FAILED):
            status = "failed"
            error = job.error_code
        else:
            status = "processing" if job.status == JOB_RUNNING else "queued"
        outcome = {"document_id": document_id, "status": status, "error_code": error}
        progress = job.parse_progress.get(document_id)
        if status == "processing" and progress:
            outcome.update(pages_done=progress.get("done"), pages_total=progress.get("total"))
        outcomes.append(outcome)
    return outcomes


async def delete_document_objects(
    user_id: str, document_id: str, conversation_id: Optional[str] = None, charged: Optional[int] = 0
) -> None:
    """Best effort: remove a document's original and the parser's files, and give back the
    deleted row's ``storage_bytes``."""
    await _delete_prefix(
        user_id, document_prefix(user_id, document_id, conversation_id), document_id, charged or 0
    )


async def upload_size(file: UploadFile) -> int:
    """An upload's size without reading it into memory: Starlette spools large uploads to disk."""
    if file.size is not None:
        return int(file.size)

    def measure() -> int:
        size = file.file.seek(0, os.SEEK_END)
        file.file.seek(0)
        return size

    return int(await anyio.to_thread.run_sync(measure))


async def enqueue_upload(
    *,
    user_id: str,
    collection_id: str,
    files: List[UploadFile],
    documents: List[Document],
    embeddings_model: str,
    chunk_size: int,
    chunk_overlap: int,
    source_urls: Optional[List[str]] = None,
    max_chunks: Optional[int] = None,
) -> DocumentIngestJob:
    """Store the files and write the job. The caller already holds the slots.

    The originals count against the user's storage quota (storage_quota.py): the bytes are
    reserved before the first write, and an upload past the cap is refused with 403
    storage_quota_exceeded before anything is stored. A failed upload gives them back.
    """
    job_files: List[IngestJobFile] = []
    collection = await Collection.find_by_id_on_primary(collection_id)
    conversation_id = collection.conversation_id if collection is not None else None
    embed = not (conversation_id and documents_in_sandbox())
    # Sizes first, bodies one at a time: files go up to MAX_CONVERSATION_DOCUMENT_BYTES (100 MB)
    # and an upload holds up to ten, so reading them all before the reservation would hold the
    # whole upload in memory at once.
    sizes = [await upload_size(file) for file in files]
    total = sum(sizes)
    user = await User.find_by_id(user_id)
    cap = quota_bytes_for(user) if user is not None else None
    accepted, used = await reserve_storage(user_id, total, cap)
    if not accepted:
        raise storage_quota_http(used, cap or 0, total)
    try:
        for index, (file, document) in enumerate(zip(files, documents)):
            key = _storage_key(user_id, document.id, file.filename or document.name, conversation_id)
            await file.seek(0)
            body = await file.read()
            if len(body) != sizes[index]:  # the reservation was for the announced size
                raise ValueError("upload size changed while reading")
            await storage_service.put_object(
                key, body, file.content_type or "application/octet-stream"
            )
            del body
            job_files.append(
                IngestJobFile(
                    document_id=document.id,
                    filename=file.filename or document.name,
                    storage_key=key,
                    source_url=(source_urls[index] if source_urls else "") or "",
                )
            )
            # storage_bytes: what this document holds of the reservation; a delete gives
            # back exactly this, plus the parser files counted later.
            await Document.get_collection().update_one(
                {"_id": ObjectId(document.id)}, {"$set": {"storage_key": key, "storage_bytes": sizes[index]}}
            )
        # Read in the sandbox, an upload of TXT and MD files only has nothing to wait for: its
        # documents are ready now and the job is written done, so the first poll ends the wait.
        done_now = not embed and all(_is_text(file) for file in job_files)
        if done_now:
            for file in job_files:
                await _set_ready(file.document_id, pages=1)
        job = await DocumentIngestJob.create(
            user_id=user_id,
            collection_id=collection_id,
            files=job_files,
            embeddings_model=embeddings_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_chunks=max_chunks,
            embed=embed,
            available_at=_now(),
            **(
                {
                    "status": JOB_DONE,
                    "finished_at": _now(),
                    "parse_state": {file.document_id: PARSE_DONE for file in job_files},
                }
                if done_now
                else {}
            ),
        )
        if done_now:
            logger.info("document_ingest.text_ready job_id=%s files=%s", job.id, len(job_files))
            log_outcome(job, JOB_DONE)
        return job
    except Exception:
        for stored in job_files:
            await _delete_object(stored.storage_key)
        await release_storage(user_id, total)
        # Given back above: a later delete of these rows must not give it back again.
        await Document.get_collection().update_many(
            {"_id": {"$in": [ObjectId(d.id) for d in documents]}}, {"$unset": {"storage_bytes": ""}}
        )
        raise


async def claim_next_job() -> Optional[DocumentIngestJob]:
    """Take the oldest job that is due, or one whose worker lost its lease."""
    now = _now()
    doc = await DocumentIngestJob.get_primary_collection().find_one_and_update(
        {
            "$or": [
                {"status": JOB_QUEUED, "available_at": {"$lte": now}},
                {"status": JOB_RUNNING, "lease_expires_at": {"$lt": now}},
                # Sent to the parser, no final result before its deadline.
                {"status": JOB_PARSING, "lease_expires_at": {"$lt": now}},
            ]
        },
        {
            "$set": {
                "status": JOB_RUNNING,
                "lease_expires_at": now + timedelta(seconds=LEASE_S),
            },
            "$inc": {"attempts": 1},
        },
        sort=[("available_at", 1)],
        return_document=ReturnDocument.AFTER,
    )
    return DocumentIngestJob.from_dict(doc) if doc else None


async def _delete_object(key: str) -> None:
    try:
        await storage_service.delete_object(key)
    except Exception:
        logger.warning("document_ingest.object_delete_failed key=%s", key, exc_info=True)


async def _delete_points(job: DocumentIngestJob, document_ids: List[str]) -> None:
    if not job.embed:
        return  # read in the sandbox: no points were written
    store = VectorStoreManager(qdrant_timeout_s=QDRANT_TIMEOUT_S)
    for document_id in document_ids:
        await anyio.to_thread.run_sync(
            partial(
                store.delete_private_docs,
                user_id=job.user_id,
                collection_id=job.collection_id,
                metadata={"metadata.document_id": document_id},
            )
        )


async def _existing_document_ids(job: DocumentIngestJob) -> List[str]:
    """Rows still present: the user may have deleted them while the job waited."""
    wanted = [ObjectId(file.document_id) for file in job.files]
    rows = await Document.get_primary_collection().find(
        {"_id": {"$in": wanted}}, {"_id": 1}
    ).to_list(length=None)
    return [str(row["_id"]) for row in rows]


def log_outcome(job: DocumentIngestJob, status: str, error_code: Optional[str] = None) -> None:
    """One ``document_ingest.finished`` line per closed job, for dashboards. Never raises.

    ``eve.ingest.failed_files`` counts the files the parser failed in a job that
    ended done with the others. No filename and no user: ids are enough to look up.
    """
    try:
        attributes = {
            "eve.ingest.job_id": str(job.id),
            "eve.ingest.status": status,
            "eve.ingest.files": len(job.files),
            "eve.ingest.failed_files": len(job.files) if status == JOB_FAILED else len(job.parse_errors),
            "eve.ingest.attempts": job.attempts,
            "eve.ingest.embedded": job.embed,
        }
        started = job.timestamp
        if started is not None:
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            attributes["eve.ingest.seconds"] = round(max((_now() - started).total_seconds(), 0.0), 3)
        if error_code:
            attributes["eve.ingest.error_code"] = error_code
        logger.info(
            "document_ingest.finished job_id=%s status=%s error_code=%s",
            job.id, status, error_code or "-", extra=attributes,
        )
    except Exception:  # pragma: no cover - a log line must not fail the job
        logger.debug("document_ingest.finished not logged", exc_info=True)

async def _finish(job: DocumentIngestJob, status: str, **fields) -> None:
    """Close the job, once. The originals stay: they belong to the documents now.

    A job already closed keeps its result: an error after the close must not turn a done job
    into a failed one, nor log a second outcome.
    """
    closed = await DocumentIngestJob.get_collection().update_one(
        {"_id": ObjectId(job.id), **_OPEN_JOBS},
        {"$set": {"status": status, "finished_at": _now(), "lease_expires_at": None, **fields}},
    )
    if closed.modified_count == 1:
        log_outcome(job, status, fields.get("error_code"))


async def _drop_documents(job: DocumentIngestJob, document_ids: List[str]) -> None:
    """Remove documents that will never be ready, with their points and slots."""
    if not document_ids:
        return
    await _delete_points(job, document_ids)
    # One row at a time, taking each row's charge with it: a user deleting the same document
    # at once gives its bytes back only once, whichever delete gets the row.
    charged: Dict[str, int] = {}
    for document_id in document_ids:
        row = await Document.get_primary_collection().find_one_and_delete(
            {"_id": ObjectId(document_id)}, projection={"storage_bytes": 1}
        )
        if row is not None:
            charged[document_id] = int(row.get("storage_bytes") or 0)
    await release_private_document_slots(job.user_id, len(charged))
    folders = {f.document_id: _folder(f) for f in job.files}
    for document_id in document_ids:
        if document_id in folders:
            await _delete_prefix(job.user_id, folders[document_id], document_id, charged.get(document_id, 0))


async def _fail(job: DocumentIngestJob, code: str) -> None:
    await _drop_documents(job, await _existing_document_ids(job))
    # Folders of files whose rows were already gone; a folder deleted above releases nothing twice.
    for file in job.files:
        await _delete_prefix(job.user_id, _folder(file), file.document_id)
    await _finish(job, JOB_FAILED, error_code=code)
    collection = await Collection.find_by_id_on_primary(job.collection_id)
    if collection is not None and collection.conversation_id:
        await delete_conversation_collection_if_empty(collection)


async def _parse_timed_out(job: DocumentIngestJob, existing: List[str]) -> None:
    """Claimed again after PARSE_TIMEOUT_SECONDS: the files with no final result fail as
    document_parser_unavailable. Files already ready keep their points and rows."""
    unfinished = [d for d in existing if job.parse_state.get(d) in _UNFINISHED]
    logger.warning("document_ingest.parser_timeout job_id=%s files=%s", job.id, len(unfinished))
    if unfinished:
        updates = {f"parse_state.{d}": PARSE_FAILED for d in unfinished}
        updates.update({f"parse_errors.{d}": ERROR_PARSER_UNAVAILABLE for d in unfinished})
        await DocumentIngestJob.get_collection().update_one({"_id": ObjectId(job.id)}, {"$set": updates})
        job.parse_state.update({d: PARSE_FAILED for d in unfinished})
        job.parse_errors.update({d: ERROR_PARSER_UNAVAILABLE for d in unfinished})
    await _settle(job, existing)


# Uploads whose original is already text: read in the sandbox, they skip the parser.
_TEXT_SUFFIXES = {".txt", ".md"}


def _is_text(file: IngestJobFile) -> bool:
    return os.path.splitext(file.storage_key)[1].lower() in _TEXT_SUFFIXES


async def _set_ready(document_id: str, **fields) -> None:
    await Document.get_collection().update_one(
        {"_id": ObjectId(document_id)}, {"$set": {"status": DOCUMENT_READY, **fields}}
    )


async def _ingest_via_queue(job: DocumentIngestJob, document_ids: List[str]) -> None:
    """Hand the files to document-parser. The job then waits in parsing for the results.

    Read in the sandbox, a TXT or MD file is ready at once: the model reads its original. An
    upload of text files only never gets here (enqueue_upload writes its job done).
    """
    files = [file for file in job.files if file.document_id in document_ids]
    text = [] if job.embed else [file for file in files if _is_text(file)]
    sent = [file for file in files if file not in text]
    # Sent before the job is marked: a failed send is retried like any other attempt.
    if sent:
        await parser_queue.send_jobs(
            [
                parser_queue.job_body(
                    document_id=file.document_id,
                    key=file.storage_key,
                    filename=file.filename,
                    user_id=job.user_id,
                    collection_id=job.collection_id,
                )
                for file in sent
            ]
        )
    for file in text:
        await _set_ready(file.document_id, pages=1)
    state = {file.document_id: PARSE_QUEUED for file in sent}
    state.update({file.document_id: PARSE_DONE for file in text})
    await DocumentIngestJob.get_collection().update_one(
        {"_id": ObjectId(job.id)},
        {
            "$set": {
                "status": JOB_PARSING,
                "lease_expires_at": _now() + timedelta(seconds=config.PARSE_TIMEOUT_SECONDS),
                "parse_state": state,
                "parse_errors": {},
            }
        },
    )
    logger.info(
        "document_ingest.sent_to_parser job_id=%s files=%s text=%s", job.id, len(sent), len(text)
    )
    if text:
        await _close_parsed_job(job.id)  # closes it when nothing went to the parser


async def _ingest(job: DocumentIngestJob, document_ids: List[str]) -> None:
    await _ingest_via_queue(job, document_ids)


async def process_job(job: DocumentIngestJob) -> None:
    """Run one claimed job; a transient failure goes back in the queue."""
    try:
        document_ids = await _existing_document_ids(job)
        # Deleted while the job waited: their stored files go with them.
        for file in job.files:
            if file.document_id not in document_ids:
                await _delete_prefix(job.user_id, _folder(file), file.document_id)
        if not document_ids:
            await _finish(job, JOB_DONE)
            return
        if job.parse_state:
            # Sent to the parser before and no final result came back in time. Before the
            # points cleanup below: ready files keep theirs.
            await _parse_timed_out(job, document_ids)
            return
        # A previous attempt may have written some batches.
        if job.attempts > 1:
            await _delete_points(job, document_ids)
        await _ingest(job, document_ids)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # The class only: provider and Mongo errors can quote the user's text.
        logger.warning(
            "document_ingest.attempt_failed job_id=%s attempt=%s error=%s",
            job.id,
            job.attempts,
            type(exc).__name__,
        )
        if job.attempts >= MAX_ATTEMPTS:
            logger.error("document_ingest.failed job_id=%s", job.id)
            try:
                await _fail(job, ERROR_INTERNAL)
            except Exception as cleanup:
                logger.error(
                    "document_ingest.cleanup_failed job_id=%s error=%s",
                    job.id,
                    type(cleanup).__name__,
                )
            return
        # Only an open job: an error raised after the close must not run it again.
        await DocumentIngestJob.get_collection().update_one(
            {"_id": ObjectId(job.id), **_OPEN_JOBS},
            {
                "$set": {
                    "status": JOB_QUEUED,
                    "lease_expires_at": None,
                    "available_at": _now() + timedelta(seconds=RETRY_BACKOFF_S * job.attempts),
                }
            },
        )


# --- Results from document-parser (parse-results) -----------------------------------------


def _parsed_key_allowed(file: IngestJobFile, key: Optional[str]) -> bool:
    """The result may only point at the document's own folder."""
    folder = file.storage_key.rsplit("/", 1)[0] + "/"
    return bool(key) and key.startswith(folder) and ".." not in key.split("/")


def _chunk_parsed(file: IngestJobFile, parsed: dict, engine: str, chunk_size: int) -> List[ChunkDocument]:
    extension = os.path.splitext(file.filename)[1].lower().lstrip(".")
    uploaded = _now().isoformat()
    documents = []
    for chunk in chunks_from_docling(parsed, max_chars=max(chunk_size, 1500)):
        heading = file.filename + (f" > {chunk.section}" if chunk.section else "")
        documents.append(
            ChunkDocument(
                page_content=f"{heading}\n{chunk.text}",
                metadata={
                    "source": file.source_url,
                    "source_name": file.filename,
                    "filename": file.filename,
                    "file_type": extension,
                    "upload_time": uploaded,
                    "document_id": file.document_id,
                    "page": chunk.page,
                    "pages": chunk.pages,
                    "section": chunk.section,
                    "element_type": chunk.element_type,
                    "parser": engine,
                },
            )
        )
    return documents


async def _mark(job: DocumentIngestJob, document_id: str, state: str, **fields) -> bool:
    """Move one file on, unless it is already final (a result can arrive twice)."""
    result = await DocumentIngestJob.get_collection().update_one(
        {
            "_id": ObjectId(job.id),
            "status": JOB_PARSING,
            f"parse_state.{document_id}": {"$nin": [PARSE_DONE, PARSE_FAILED]},
        },
        {"$set": {f"parse_state.{document_id}": state, **fields}},
    )
    return result.modified_count == 1


async def _claim(job: DocumentIngestJob, document_id: str, state: str, **fields) -> bool:
    """Move a file to *state* only if no one else holds it (final, or being embedded)."""
    result = await DocumentIngestJob.get_collection().update_one(
        {
            "_id": ObjectId(job.id),
            "status": JOB_PARSING,
            f"parse_state.{document_id}": {"$nin": [PARSE_DONE, PARSE_FAILED, PARSE_EMBEDDING]},
        },
        {"$set": {f"parse_state.{document_id}": state, **fields}},
    )
    return result.modified_count == 1


async def _embed_parsed(job: DocumentIngestJob, file: IngestJobFile, result: dict) -> None:
    document_id = file.document_id
    outputs = result.get("outputs") or {}
    if not await Document.get_primary_collection().find_one({"_id": ObjectId(document_id)}, {"_id": 1}):
        await _mark(job, document_id, PARSE_FAILED)  # deleted while parsing
        return
    key = outputs.get("json")
    if not _parsed_key_allowed(file, key):
        logger.warning("document_ingest.parsed_key_rejected document_id=%s", document_id)
        await _mark(job, document_id, PARSE_FAILED, **{f"parse_errors.{document_id}": ERROR_INTERNAL})
        return
    stored = await storage_service.get_object(key)
    parsed = json.loads(b"".join([c async for c in storage_service.stream_body(stored["Body"])]))
    engine = result.get("engine") or "document-parser"
    documents = _chunk_parsed(file, parsed, engine, job.chunk_size)
    if not documents:
        await _mark(job, document_id, PARSE_FAILED, **{f"parse_errors.{document_id}": ERROR_UNREADABLE})
        return
    already = sum(int(n) for d, n in job.chunk_counts.items() if d != document_id)
    if job.max_chunks and already + len(documents) > job.max_chunks:
        await _mark(job, document_id, PARSE_FAILED, **{f"parse_errors.{document_id}": ERROR_TOO_MANY_CHUNKS})
        return

    store = VectorStoreManager(embeddings_model=job.embeddings_model, qdrant_timeout_s=QDRANT_TIMEOUT_S)
    # The collection first: on a fresh Qdrant the delete below answers 404 and the result would
    # fail on every retry.
    await anyio.to_thread.run_sync(store.ensure_private_collection)
    # A result handled twice must not leave two copies of the points.
    await _delete_points(job, [document_id])
    with anyio.fail_after(JOB_TIMEOUT_S):
        await store.add_document_list(documents, user_id=job.user_id, collection_id=job.collection_id)
    pages = result.get("pages") or page_count(parsed)
    await Document.get_collection().update_one(
        {"_id": ObjectId(document_id)},
        {
            "$set": {
                "status": DOCUMENT_READY,
                "chunk_count": len(documents),
                "pages": pages,
                "parser": engine,
                # How long the parser read it: shown as the document's step after a reload.
                "parse_seconds": result.get("seconds"),
            }
        },
    )
    if await _mark(job, document_id, PARSE_DONE, **{f"chunk_counts.{document_id}": len(documents)}):
        await _count_parser_outputs(job.user_id, file)
    logger.info(
        "document_ingest.parsed document_id=%s pages=%s chunks=%s seconds=%s engine=%s flagged=%s",
        document_id, pages, len(documents), result.get("seconds"), engine,
        len(result.get("flagged_pages") or []),
    )


async def _take_parsed(job: DocumentIngestJob, file: IngestJobFile, result: dict) -> None:
    """Read in the sandbox: the file is ready once the parser wrote its Markdown. No chunks,
    no points; the turn copies document.md into the sandbox."""
    document_id = file.document_id
    if not await _document_exists(document_id):
        await _mark(job, document_id, PARSE_FAILED)  # deleted while parsing
        return
    if not _parsed_key_allowed(file, (result.get("outputs") or {}).get("markdown")):
        logger.warning("document_ingest.parsed_key_rejected document_id=%s", document_id)
        await _mark(job, document_id, PARSE_FAILED, **{f"parse_errors.{document_id}": ERROR_INTERNAL})
        return
    engine = result.get("engine") or "document-parser"
    await _set_ready(
        document_id, pages=result.get("pages"), parser=engine, parse_seconds=result.get("seconds")
    )
    if await _mark(job, document_id, PARSE_DONE):
        await _count_parser_outputs(job.user_id, file)
    logger.info(
        "document_ingest.parsed document_id=%s pages=%s seconds=%s engine=%s flagged=%s sandbox=true",
        document_id, result.get("pages"), result.get("seconds"), engine,
        len(result.get("flagged_pages") or []),
    )


async def _count_parser_outputs(user_id: str, file: IngestJobFile) -> None:
    """Add the parser's files (document.json, document.md; pages.json and images/ from earlier parsers) to the storage quota.

    The parser writes them, not the backend, so nothing reserved them. Counted once, when the
    result is taken (the ready mark succeeds once per file), and without a cap: they exist
    already, refusing them frees nothing. Best effort: the reconcile command corrects a miss.
    """
    try:
        records = await _folder_bytes(_folder(file))
    except Exception:
        logger.warning("document_ingest.outputs_count_failed document_id=%s", file.document_id)
        return
    outputs = sum(int(r.get("size") or 0) for r in records if r.get("key") != file.storage_key)
    if outputs <= 0:
        return
    # On the row first: what the counter gains, a delete gives back. A row deleted meanwhile
    # charges nothing (its delete gave back what it held, and took its folder).
    added = await Document.get_primary_collection().update_one(
        {"_id": ObjectId(file.document_id)}, {"$inc": {"storage_bytes": outputs}}
    )
    if added.matched_count:
        await count_storage(user_id, outputs)


async def _close_parsed_job(job_id: str) -> None:
    """Finish the job once no file is still with the parser."""
    row = await DocumentIngestJob.get_primary_collection().find_one({"_id": ObjectId(job_id)})
    if row is None or row.get("status") != JOB_PARSING:
        return
    job = DocumentIngestJob.from_dict(row)
    existing = await _existing_document_ids(job)
    states = job.parse_state
    if any(states.get(d) in _UNFINISHED for d in existing):
        return
    # One closer only: the first consumer to take the job out of parsing.
    taken = await DocumentIngestJob.get_collection().update_one(
        {"_id": ObjectId(job_id), "status": JOB_PARSING},
        {"$set": {"status": JOB_RUNNING, "lease_expires_at": _now() + timedelta(seconds=LEASE_S)}},
    )
    if taken.modified_count != 1:
        return
    await _settle(job, existing)


async def _document_exists(document_id: str) -> bool:
    row = await Document.get_primary_collection().find_one({"_id": ObjectId(document_id)}, {"_id": 1})
    return row is not None


async def _close_deleted(job: DocumentIngestJob) -> None:
    """Every file of the job was deleted while it ran: done, not failed.

    The deletes gave back each document's charge and took its folder; a parser that wrote
    after a delete leaves files there, so the folders go again, charging nothing.
    """
    for file in job.files:
        await _delete_prefix(job.user_id, _folder(file), file.document_id)
    await _finish(job, JOB_DONE)
    logger.info("document_ingest.job_deleted job_id=%s files=%s", job.id, len(job.files))
    collection = await Collection.find_by_id_on_primary(job.collection_id)
    if collection is not None and collection.conversation_id:
        await delete_conversation_collection_if_empty(collection)


async def _settle(job: DocumentIngestJob, existing: List[str]) -> None:
    """Close a job whose files are all final: done with the ready ones, the others dropped;
    failed with the most specific reason when none is ready."""
    states = job.parse_state
    if not existing:
        await _close_deleted(job)
        return
    done = [d for d in existing if states.get(d) == PARSE_DONE]
    if not done:
        errors = set(job.parse_errors.values())
        await _fail(job, next((code for code in _ERROR_PRIORITY if code in errors), ERROR_UNREADABLE))
        return
    await _drop_documents(job, [d for d in existing if d not in done])
    gone = [d for d in job.chunk_counts if d not in existing]
    if gone:
        await _delete_points(job, gone)
    await _finish(job, JOB_DONE, chunk_counts={d: job.chunk_counts[d] for d in done if d in job.chunk_counts})


def reported_pages(result: dict) -> Optional[Tuple[int, int]]:
    """(pages read, pages in the file) of a processing message, when it has them."""
    done, total = result.get("pages_done"), result.get("pages_total")
    if type(done) is int and type(total) is int and 0 <= done <= total:
        return done, total
    return None


async def handle_parse_result(result: dict) -> None:
    """One message from parse-results. Raises to leave it on the queue for another try."""
    document_id = result["document_id"]
    row = await DocumentIngestJob.get_primary_collection().find_one(
        {"status": JOB_PARSING, "files.document_id": document_id}
    )
    if row is None:
        from src.services.document_drafts import take_draft_result

        # A file still in the composer; otherwise finished, timed out or deleted, and nothing
        # waits for this result.
        await take_draft_result(result)
        return
    job = DocumentIngestJob.from_dict(row)
    file = next(f for f in job.files if f.document_id == document_id)
    status = result["status"]
    if status == "processing":
        await DocumentIngestJob.get_collection().update_one(
            {"_id": ObjectId(job.id), f"parse_state.{document_id}": PARSE_QUEUED},
            {"$set": {f"parse_state.{document_id}": PARSE_PROCESSING}},
        )
        pages = reported_pages(result)
        if pages:
            done, total = pages
            # $max: SQS can deliver an older count after a newer one.
            await DocumentIngestJob.get_collection().update_one(
                {"_id": ObjectId(job.id)},
                {
                    "$max": {f"parse_progress.{document_id}.done": done},
                    "$set": {f"parse_progress.{document_id}.total": total},
                },
            )
        return
    if job.parse_state.get(document_id) in (PARSE_DONE, PARSE_FAILED, PARSE_EMBEDDING):
        return
    if status == "failed" and not await _document_exists(document_id):
        # Deleted while the parser worked on it: its original went with it, so the parser
        # answers file_missing. Not a failure of anything: no error code, no warning.
        logger.info(
            "document_ingest.result_for_deleted_document document_id=%s code=%s",
            document_id,
            result.get("error_code"),
        )
        if not await _claim(job, document_id, PARSE_FAILED):
            return
    elif status == "failed":
        code = _PARSER_ERRORS.get(result.get("error_code") or "", ERROR_INTERNAL)
        logger.warning(
            "document_ingest.parser_failed document_id=%s code=%s", document_id, result.get("error_code")
        )
        if not await _claim(job, document_id, PARSE_FAILED, **{f"parse_errors.{document_id}": code}):
            return
    else:
        # One embedder per document: a second delivery of this result, here or on another
        # worker, cannot claim it and skips.
        previous = job.parse_state.get(document_id)
        if not await _claim(job, document_id, PARSE_EMBEDDING):
            return
        try:
            if job.embed:
                await _embed_parsed(job, file, result)
            else:
                await _take_parsed(job, file, result)
        except BaseException:
            # Give the file back so the redelivered result can try again. A process killed
            # mid-embedding leaves it claimed: the job's parse timeout fails it.
            await DocumentIngestJob.get_collection().update_one(
                {"_id": ObjectId(job.id), f"parse_state.{document_id}": PARSE_EMBEDDING},
                {"$set": {f"parse_state.{document_id}": previous or PARSE_PROCESSING}},
            )
            raise
    await _close_parsed_job(job.id)


async def _result_loop() -> None:
    while True:
        try:
            messages = await parser_queue.receive_results(wait_seconds=10)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("document_ingest.results_receive_failed error=%s", type(exc).__name__)
            await asyncio.sleep(5)
            continue
        for receipt, body in messages:
            result = parser_queue.parse_result(body)
            try:
                if result is not None:
                    await handle_parse_result(result)
                else:
                    logger.warning("document_ingest.result_ignored")
                await parser_queue.delete_result(receipt)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Left on the queue: it comes back after the visibility timeout. The class and
                # the line it was raised on, never the message: it can quote the user's text.
                frames = traceback.extract_tb(exc.__traceback__)
                where = f"{os.path.basename(frames[-1].filename)}:{frames[-1].lineno}" if frames else "?"
                logger.warning(
                    "document_ingest.result_failed document_id=%s error=%s at=%s",
                    (result or {}).get("document_id"), type(exc).__name__, where,
                )


async def _worker_loop(poll_s: float) -> None:
    while True:
        try:
            job = await claim_next_job()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("document_ingest.claim_failed error=%s", type(exc).__name__)
            job = None
        if job is None:
            # Jitter: workers across tasks should not poll Mongo in step.
            await asyncio.sleep(poll_s * random.uniform(0.5, 1.5))
            continue
        try:
            await process_job(job)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # The class only: the message can quote the user's text. The job keeps its lease
            # and is claimed again when it expires.
            logger.error("document_ingest.worker_error job_id=%s error=%s", job.id, type(exc).__name__)


_OPEN_JOBS = {"status": {"$in": [JOB_QUEUED, JOB_RUNNING, JOB_PARSING]}}


async def _drain(poll_s: float) -> None:
    """Flag off: finish the jobs already started (they hold slots and rows), then stop.

    New uploads take the synchronous route, so no new job appears. Drafts cannot be attached
    any more: they go, with the storage they hold.
    """
    from src.services.document_drafts import expire_drafts

    try:
        await expire_drafts(0)
        if not await DocumentIngestJob.get_primary_collection().count_documents(_OPEN_JOBS, limit=1):
            return
    except Exception as exc:
        logger.warning("document_ingest.drain_check_failed error=%s", type(exc).__name__)
        return
    logger.info("document_ingest.draining")
    loops = [asyncio.create_task(_worker_loop(poll_s)), asyncio.create_task(_result_loop())]
    try:
        while True:
            await asyncio.sleep(max(poll_s, 1.0) * 5)
            try:
                if not await DocumentIngestJob.get_primary_collection().count_documents(_OPEN_JOBS, limit=1):
                    break
            except Exception as exc:
                logger.warning("document_ingest.drain_check_failed error=%s", type(exc).__name__)
        logger.info("document_ingest.drained")
    finally:
        for loop in loops:
            loop.cancel()
        await asyncio.gather(*loops, return_exceptions=True)


def start_workers(concurrency: Optional[int] = None) -> List[asyncio.Task]:
    """Start the claim loops of this process. With the feature off, only a drain of the jobs
    already started."""
    count = config.INGEST_WORKER_CONCURRENCY if concurrency is None else concurrency
    if count <= 0:
        return []
    if not config.FEATURE_BACKGROUND_INGEST:
        return [asyncio.create_task(_drain(config.INGEST_POLL_SECONDS))]
    from src.services.document_drafts import sweep_loop

    tasks = [
        asyncio.create_task(_worker_loop(config.INGEST_POLL_SECONDS))
        for _ in range(count)
    ]
    tasks.append(asyncio.create_task(sweep_loop()))
    tasks += [
        asyncio.create_task(_result_loop()) for _ in range(max(1, config.PARSE_RESULT_CONSUMERS))
    ]
    return tasks


async def stop_workers(tasks: List[asyncio.Task]) -> None:
    """Stop the loops. A running job keeps its lease and is retried after it expires."""
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
