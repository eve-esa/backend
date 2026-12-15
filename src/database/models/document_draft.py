from datetime import datetime
from typing import ClassVar, Optional

from pydantic import Field

from src.database.mongo_model import MongoModel

DRAFT_UPLOADING = "uploading"
DRAFT_QUEUED = "queued"
DRAFT_PROCESSING = "processing"
DRAFT_READY = "ready"
DRAFT_FAILED = "failed"
# Claimed by one Send: its files are moving to the conversation.
DRAFT_ATTACHING = "attaching"
# Removed by the user. The row stays until it expires: a parser still running can write files
# after the removal, and the sweep deletes those too.
DRAFT_DELETED = "deleted"


class DocumentDraft(MongoModel):
    """A file attached in the composer and parsed before Send. Its id becomes the document's."""

    user_id: str
    filename: str
    content_type: str
    file_size: int
    status: str = DRAFT_UPLOADING
    storage_key: str = ""
    # Charged on the storage quota: given back when the draft goes, or moved to the document.
    storage_bytes: int = 0
    queued_at: datetime
    # Last poll of the browser: a draft nobody asks about expires.
    seen_at: datetime

    pages_done: int = 0
    pages_total: Optional[int] = None
    # The parser's ready message, replayed for the conversation's document on Send.
    result: Optional[dict] = None
    # document-parser's error code.
    error_code: Optional[str] = None

    collection_name: ClassVar[str] = "document_drafts"
