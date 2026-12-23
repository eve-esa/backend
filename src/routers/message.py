import asyncio
import contextlib
import json
import logging
import time
from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from bson import ObjectId
from pydantic import BaseModel, Field

from src.config import (
    AGENTIC_TURN_DEADLINE,
    CLASSIC_GENERATION_TIMEOUT,
    IS_PROD,
    MODEL_TIMEOUT,
)
from src.core.llm_manager import LLMType
from src.database.models.co2eq_comparison import CO2EQComparison
from src.database.models.collection import Collection as CollectionModel
from src.database.models.conversation import Conversation
from src.database.models.mcp_server import MCPServer
from src.services.mcp import user_credentials
from src.database.models.skill import Skill
from src.database.models.message import Message
from src.database.models.user import User
from src.middlewares.auth import get_bearer_token, get_current_user
from src.schemas.co2 import CO2EquivalenceComparison, CO2EquivalenceResult
from src.schemas.generation_request import GenerationRequest
from src.schemas.message import CreateMessageResponse, MessageUpdate
from src.services.cancel_manager import get_cancel_manager
from src.services.conversation_documents import (
    collection_for_chat,
    documents_in_sandbox,
)
from src.services.generate_answer import (
    build_empty_answer_payload,
    build_error_payload,
    error_event,
    finish_turn_if_cancelled_unstarted,
    generate_answer,
    get_shared_llm_manager,
    is_empty_answer,
    is_terminal_event,
    maybe_rollup_and_trim_history,
    persist_message_state,
    resolve_generated_model_name,
    run_generation_to_bus,
    setup_rag_and_context,
    should_use_rag,
)
from src.database.models.artifact import Artifact
from src.routers.artifact import move_to_conversation
from src.services.generate_answer_agentic import (
    generate_answer_agentic,
    run_agentic_generation_to_bus,
)
from src.services.agentic_utils import is_agentic_generation_request
from src.services.custom_model_service import get_owned_custom_model
from src.services.hallucination_detector import (
    HallucinationDetector,
    answer_clock_time,
    build_tool_evidence,
    hallucination_answer_prompt,
    load_new_turn_history_prefix,
)
from src.services.langfuse_scores import schedule_feedback_scores
from src.services.llm_inference import invoke_llm_and_consume_tokens
from src.services.load_shedding import acquire_generation_slot_or_raise
from src.services.request_rate_limiter import enforce_request_rate
from src.services.stream_bus import get_stream_bus
from src.services.token_rate_limiter import (
    consume_tokens_for_user,
    count_tokens_for_texts,
    check_token_budget,
    enforce_token_budget_or_raise,
    enforce_turn_budget_or_raise,
)
from src.observability.context import current_trace_id
from src.utils.error_logger import (
    Component,
    PipelineStage,
    get_error_logger,
    set_conversation_context,
    set_message_context,
    set_user_context,
)
from src.utils.helpers import (
    build_context,
    extract_document_data,
    extract_year_range_from_filters,
    get_co2_usage_kg,
    normalize_public_collections_selection,
    pluralize,
)
from src.utils.sse_keepalive import with_sse_keepalive

logger = logging.getLogger(__name__)

router = APIRouter()

# Per-user request rate limit (src/services/request_rate_limiter.py): resolved
# after get_current_user (cached per request) and before the body runs, so a
# refused request takes no generation slot and spends no token budget.
CHAT_RATE_LIMIT = Depends(enforce_request_rate("chat"))
RETRIEVE_RATE_LIMIT = Depends(enforce_request_rate("retrieve"))

# How long a retry waits for the generation it pre-empts to unwind. Two runs
# on one conversation write to the same checkpoint thread.
RETRY_PREEMPT_TIMEOUT_S = 30.0


async def _signal_stop(conversation_id: str) -> Optional[str]:
    """Cancel the conversation's in-flight generation; return its message id."""
    cancel_mgr = get_cancel_manager()
    # Prefer async lookup to support Redis-backed mapping across workers
    try:
        message_id = await cancel_mgr.get_message_for_conversation_async(
            conversation_id
        )  # type: ignore
    except Exception:
        message_id = cancel_mgr.get_message_for_conversation(conversation_id)
    if not message_id:
        return None

    cancel_mgr.cancel(message_id)
    try:
        bus = get_stream_bus()
        await bus.stop(message_id, f"data: {json.dumps({'type': 'stopped'})}\n\n")
    except Exception as e:
        logger.warning(
            "generation.stop.signal_failed conversation_id=%s message_id=%s err=%s",
            conversation_id,
            message_id,
            str(e),
        )
    return message_id


async def stop_active_generation(conversation_id: str, timeout_s: float) -> bool:
    """Stop the conversation's in-flight generation (the /stop path) and wait.

    Returns True when nothing runs any more, False when the turn did not
    unwind within ``timeout_s``.
    """
    message_id = await _signal_stop(conversation_id)
    if not message_id:
        return True
    return await get_cancel_manager().wait_until_finished(
        conversation_id, message_id, timeout_s
    )


async def _preempt_active_generation(conversation_id: str) -> None:
    """Stop the conversation's in-flight generation and wait for it to end."""
    message_id = await _signal_stop(conversation_id)
    if not message_id:
        return
    logger.info(
        "generation.retry.preempting conversation_id=%s message_id=%s",
        conversation_id,
        message_id,
    )
    finished = await get_cancel_manager().wait_until_finished(
        conversation_id, message_id, RETRY_PREEMPT_TIMEOUT_S
    )
    if not finished:
        logger.warning(
            "generation.retry.preempt_timeout conversation_id=%s message_id=%s",
            conversation_id,
            message_id,
        )


def _empty_answer_http_error() -> HTTPException:
    """An agentic turn that left nothing to show, as the sync routes report a
    failed generation: HTTP 500 with ``detail: {"code", "message"}``."""
    payload = build_empty_answer_payload()
    return HTTPException(
        status_code=500,
        detail={"code": payload["code"], "message": payload["message"]},
    )


def _agent_summarizes(prompts: Any) -> bool:
    """True when the agentic turn ran the deep graph.

    That graph writes its own summary and the runner stores it, so the
    rolling summary would overwrite it.
    """
    return isinstance(prompts, dict) and prompts.get("agent_graph_type") == "deep"


async def resolve_artifact_attachments(
    artifact_ids: Optional[list], conversation_id: str, requesting_user: User
) -> Optional[list]:
    """Resolve requested artifact IDs into attachment records for a message.

    The request field is named ``artifact_ids`` (the legacy alias ``image_ids``
    is still accepted for backward compatibility). Validates that each artifact
    exists and belongs to the requesting user, binds it to the conversation
    (moving its object into the conversation's ``artifacts/`` folder), and
    returns the attachment payloads to be persisted on the message.

    Args:
        artifact_ids (list | None): IDs of previously uploaded artifacts to attach.
        conversation_id (str): Conversation the message belongs to.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        A list of attachment dicts, or None if no artifacts were requested.

    Raises:
        HTTPException: 404 if any artifact is missing or belongs to another user.
    """
    if not artifact_ids:
        return None

    # Dedupe (preserving order) so repeated ids can't multiply Mongo round-trips.
    unique_artifact_ids = list(dict.fromkeys(artifact_ids))

    attachments = []
    for artifact_id in unique_artifact_ids:
        # Primary: the upload may be the previous request, and a secondary
        # that has not caught up would answer "not found". Another user's
        # artifact answers the same 404, so its existence is not confirmed.
        artifact = await Artifact.find_by_id_on_primary(artifact_id)
        if not artifact or artifact.user_id != requesting_user.id:
            raise HTTPException(
                status_code=404, detail=f"Image {artifact_id} not found"
            )
        await move_to_conversation(artifact, conversation_id)
        attachments.append(
            {
                "image_id": artifact.id,
                "url": f"/artifacts/{artifact.id}",
                "filename": artifact.filename,
                "content_type": artifact.content_type,
                "size_bytes": artifact.size_bytes,
                "source": artifact.source.model_dump(),
            }
        )
    return attachments


async def resolve_document_attachments(
    document_ids: Optional[list], conversation_id: str, requesting_user: User
) -> list:
    """Attachment records for the conversation documents sent with a message.

    Only the user's ready documents of this conversation are kept; any other id
    is dropped, not refused: the documents were checked when they were uploaded
    and a stale id must not fail the turn. The record carries what the client
    shows after a reload: the file chip and the document's steps.
    """
    if not document_ids:
        return []
    from src.services.conversation_documents import (
        get_conversation_collection,
        ingested_documents,
    )

    collection = await get_conversation_collection(requesting_user.id, conversation_id)
    if collection is None:
        return []
    ids = [ObjectId(d) for d in dict.fromkeys(document_ids) if ObjectId.is_valid(d)]
    from src.database.models.document import Document as DocumentModel

    rows = await DocumentModel.get_primary_collection().find(
        {
            **ingested_documents(collection.id),
            "_id": {"$in": ids},
            "user_id": requesting_user.id,
        }
    ).to_list(length=len(ids))
    by_id = {str(row["_id"]): row for row in rows}
    attachments = []
    for document_id in dict.fromkeys(document_ids):
        row = by_id.get(document_id)
        if row is None:
            continue
        attachments.append(
            {
                "kind": "document",
                "document_id": document_id,
                "url": f"/conversations/{conversation_id}/documents/{document_id}/file",
                "filename": row.get("name") or row.get("filename") or "document",
                "content_type": _DOCUMENT_CONTENT_TYPES.get(
                    str(row.get("file_type") or "").lower(), "application/octet-stream"
                ),
                "size_bytes": row.get("file_size"),
                "pages": row.get("pages"),
                "parser": row.get("parser"),
                "parse_seconds": row.get("parse_seconds"),
            }
        )
    return attachments


_DOCUMENT_CONTENT_TYPES = {"pdf": "application/pdf", "txt": "text/plain", "md": "text/markdown"}


async def resolve_message_attachments(
    request: Any, conversation_id: str, requesting_user: User
) -> Optional[list]:
    """The attachments a message is stored with: its artifacts, then its documents."""
    attachments = await resolve_artifact_attachments(
        getattr(request, "artifact_ids", None), conversation_id, requesting_user
    )
    documents = await resolve_document_attachments(
        getattr(request, "document_ids", None), conversation_id, requesting_user
    )
    if not documents:
        return attachments
    return [*(attachments or []), *documents]


async def get_lower_bound(usage_kg: float) -> Optional[CO2EquivalenceComparison]:
    """Find the largest co2eq_kg <= usage_kg."""
    try:
        col = CO2EQComparison.get_collection()

        query = {"enabled": True, "co2eq_kg": {"$lte": usage_kg}}
        doc = await col.find_one(query, sort=[("co2eq_kg", -1)], projection={"_id": 0})

        if doc:
            return CO2EquivalenceComparison(**doc)
        return None
    except Exception as e:
        logger.error(f"Error in get_lower_bound: {str(e)}", exc_info=True)
        return None


async def closest_with_direction(usage_kg: float) -> Optional[CO2EquivalenceComparison]:
    """
    Returns either lower bound or upper bound if lower is missing (usage smaller than min >0).
    """
    try:
        lower = await get_lower_bound(usage_kg)
        if lower and lower.co2eq_kg > 0:
            return lower

        col = CO2EQComparison.get_collection()
        upper_doc = await col.find_one(
            {"enabled": True, "co2eq_kg": {"$gt": usage_kg}},
            sort=[("co2eq_kg", 1)],
            projection={"_id": 0},
        )
        if upper_doc:
            return CO2EquivalenceComparison(**upper_doc)
        return None
    except Exception as e:
        logger.error(f"Error in closest_with_direction: {str(e)}", exc_info=True)
        return None


class NoComparisonItemsError(RuntimeError):
    """No enabled row in `co2eq_comparisons`: an empty collection, not a failure."""


_no_comparison_items_logged = False


async def build_equivalence_sentence(usage_kg: float) -> CO2EquivalenceResult:
    """Build an equivalence sentence for CO2 usage."""
    doc = await closest_with_direction(usage_kg)
    if not doc:
        raise NoComparisonItemsError("No comparison items in DB")
    base = doc.co2eq_kg
    title = doc.title

    if base == 0:
        text = ""
        return CO2EquivalenceResult(
            title=title, co2eq_kg=base, equivalent_count=None, text=text
        )

    count = max(1, int(round(usage_kg / base)))
    unit = pluralize(count, doc.unit_singular, doc.unit_plural)

    text = f"This is equivalent to: {count} {unit}"

    return CO2EquivalenceResult(
        title=title, co2eq_kg=base, equivalent_count=count, text=text
    )


async def apply_private_collections_to_request(
    request: GenerationRequest,
    user_id: str,
    conversation_id: Optional[str] = None,
) -> None:
    """Resolve private collection IDs and finalize collection_ids on the request.

    With a conversation_id, the documents attached to that conversation are
    searched too, without the user selecting them.
    """
    collection_object_ids = []
    for collection_id in request.private_collections:
        try:
            collection_object_ids.append(ObjectId(collection_id))
        except Exception:
            continue

    user_collections = []
    if collection_object_ids:
        user_collections = await CollectionModel.find_all(
            filter_dict={"user_id": user_id, "_id": {"$in": collection_object_ids}}
        )
        # The agent's retrieve call reaches POST /retrieve with the conversation
        # collection in private_collections and no conversation id. On the turn
        # right after the upload that created it, a secondary may not have the
        # row yet, and a collection missing from private_collections_map is not
        # searched. Only the ids the secondary did not return go to the primary.
        found = {c.id for c in user_collections}
        missing = [oid for oid in collection_object_ids if str(oid) not in found]
        if missing:
            user_collections += await CollectionModel.find_all(
                filter_dict={"user_id": user_id, "_id": {"$in": missing}},
                primary=True,
            )

    attached = await collection_for_chat(user_id, conversation_id)
    request.attached_collection_id = attached.id if attached is not None else None
    # Read in the sandbox, the documents have no points: the turn copies them in
    # (runner._attached_document_files) and the retrieve tool does not search them.
    if attached is not None and not documents_in_sandbox():
        if attached.id not in {c.id for c in user_collections}:
            user_collections.append(attached)
        # The agentic runner hands private_collections, not collection_ids, to
        # the retrieve tool (_rag_mcp_tool_defaults), so the id goes in both.
        if attached.id not in request.private_collections:
            request.private_collections = list(request.private_collections) + [
                attached.id
            ]

    request.private_collections_map = {c.id: c.name for c in user_collections}
    # Attached documents have no year or citation count, so the UI filters on
    # those fields would hide them while the prompt says they are searched.
    # Known by the row, so POST /retrieve (no conversation id) does the same.
    request.unfiltered_private_collections = [
        c.id for c in user_collections if getattr(c, "conversation_id", None)
    ]
    request.user_id = user_id
    if user_collections:
        request.collection_ids = request.collection_ids + [
            c.id for c in user_collections
        ]
    request.collection_ids = [
        c for c in request.collection_ids if c != "Wiley AI Gateway"
    ]
    logger.info(f"Collection IDs: {request.collection_ids}")


class SourceLogsRequest(BaseModel):
    source_id: str = Field(default=None, description="Source ID")
    source_url: str = Field(default=None, description="Source URL")
    source_title: str = Field(default=None, description="Source title")
    source_collection_name: str = Field(
        default=None, description="Source collection name"
    )


class HallucinationDetectResponse(BaseModel):
    label: int
    reason: str
    original_question: str
    rewritten_question: Optional[str] = None
    final_answer: Optional[str] = None
    latencies: Optional[Dict[str, Optional[float]]] = None


class GenerateLLMRequest(BaseModel):
    """Request body for LLM-only generation (EVE-Instruct v5, no RAG, no conversation)."""

    query: str = Field(..., description="User prompt to send to the LLM")


@router.get("/conversations/messages/average-latencies")
async def get_average_latencies(
    start_date: datetime | None = None, end_date: datetime | None = None
) -> dict:
    """
    Return average latencies aggregated across all messages.

    Optionally filters the aggregation by a timestamp window.

    Args:
        start_date (datetime | None): Optional start of the time window (inclusive).
        end_date (datetime | None): Optional end of the time window (inclusive).

    Returns:
        Mapping of latency metric name to average value.

    Raises:
        HTTPException: 500 for server errors during aggregation.
    """
    try:
        messages_col = Message.get_collection()
        pipeline = []
        if start_date is not None or end_date is not None:
            time_filter = {}
            if start_date is not None:
                time_filter["$gte"] = start_date
            if end_date is not None:
                time_filter["$lte"] = end_date
            pipeline.append({"$match": {"timestamp": time_filter}})
        pipeline.append(
            {
                "$group": {
                    "_id": None,
                    "rag_decision_latency": {
                        "$avg": "$metadata.latencies.rag_decision_latency"
                    },
                    "query_embedding_latency": {
                        "$avg": "$metadata.latencies.query_embedding_latency"
                    },
                    "qdrant_retrieval_latency": {
                        "$avg": "$metadata.latencies.qdrant_retrieval_latency"
                    },
                    "mcp_retrieval_latency": {
                        "$avg": "$metadata.latencies.mcp_retrieval_latency"
                    },
                    "reranking_latency": {
                        "$avg": "$metadata.latencies.reranking_latency"
                    },
                    "first_token_latency": {
                        "$avg": "$metadata.latencies.first_token_latency"
                    },
                    "mistral_first_token_latency": {
                        "$avg": "$metadata.latencies.mistral_first_token_latency"
                    },
                    "base_generation_latency": {
                        "$avg": "$metadata.latencies.base_generation_latency"
                    },
                }
            }
        )
        cursor = messages_col.aggregate(pipeline, allowDiskUse=True)
        results = await cursor.to_list(length=1)
        return results[0]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")


@router.get("/conversations/messages/me/stats")
async def get_my_message_stats(
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Return counts and character totals for the current user's messages.

    Aggregates across all messages belonging to conversations owned by the user.

    Args:
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Aggregated stats including counts and character sums.

    Raises:
        HTTPException: 500 for server errors during aggregation.
    """
    try:
        messages_col = Message.get_collection()

        # Fetch conversation IDs owned by the current user (avoid $lookup pipelines unsupported by DocumentDB)
        user_conversations = await Conversation.find_all(
            filter_dict={"user_id": requesting_user.id}
        )
        conversation_ids = [c.id for c in user_conversations if getattr(c, "id", None)]

        if not conversation_ids:
            return {
                "message_count": 0,
                "input_characters": 0,
                "output_characters": 0,
                "total_characters": 0,
                "co2eq_kg": 0.0,
                "text": "",
            }

        pipeline = [
            {"$match": {"conversation_id": {"$in": conversation_ids}}},
            {
                "$group": {
                    "_id": None,
                    "message_count": {"$sum": 1},
                    "input_characters": {
                        "$sum": {
                            "$strLenCP": {
                                "$ifNull": [
                                    "$metadata.prompts.generation_prompt",
                                    "",
                                ]
                            }
                        }
                    },
                    "output_characters": {
                        "$sum": {"$strLenCP": {"$ifNull": ["$output", ""]}}
                    },
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "message_count": 1,
                    "input_characters": 1,
                    "output_characters": 1,
                    "total_characters": {
                        "$add": ["$input_characters", "$output_characters"],
                    },
                }
            },
        ]

        cursor = messages_col.aggregate(pipeline, allowDiskUse=True)
        results = await cursor.to_list(length=1)

        if results:
            stats = results[0]
        else:
            stats = {
                "message_count": 0,
                "input_characters": 0,
                "output_characters": 0,
                "total_characters": 0,
            }

        total_chars = stats.get("total_characters", 0)
        usage_kg = get_co2_usage_kg(total_chars=total_chars)

        # Get CO2 equivalence data
        text = ""
        try:
            equivalence_data = await build_equivalence_sentence(usage_kg)
            text = equivalence_data.text
        except NoComparisonItemsError:
            # An empty comparison set is an expected state (the rows are seeded by hand):
            # say so once per process and answer the totals without the comparison text.
            global _no_comparison_items_logged
            if not _no_comparison_items_logged:
                _no_comparison_items_logged = True
                logger.warning(
                    "No enabled rows in co2eq_comparisons: stats answer without the CO2 comparison text"
                )
        except Exception as e:
            logger.error(f"Failed to get CO2 equivalence data: {str(e)}", exc_info=True)

        # Add CO2 data to response
        stats["co2eq_kg"] = usage_kg
        stats["text"] = text

        return stats
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")


@router.post(
    "/conversations/{conversation_id}/messages", response_model=CreateMessageResponse,
    dependencies=[CHAT_RATE_LIMIT],
    deprecated=True,
)
async def create_message(
    request: GenerationRequest,
    conversation_id: str,
    background_tasks: BackgroundTasks,
    requesting_user: User = Depends(get_current_user),
) -> CreateMessageResponse:
    """
    Create a new message in a conversation and generate an answer.

    Deprecated since 1.2 and removed in a later release: use `POST /conversations/{conversation_id}/generate-agentic` instead.

    Validates conversation ownership, normalizes requested public collections, persists a placeholder `Message`, runs generation, updates the message with answer and retrieval metadata, and schedules rollup/trimming of history.

    Args:
        request (GenerationRequest): Generation parameters including query, collections, and model settings.
        conversation_id (str): Target conversation identifier.
        background_tasks (BackgroundTasks): Background task runner used to schedule rollups.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Message id, query, answer, documents, flags, and metadata.

    Raises:
        HTTPException: 404 if conversation is not found; 403 if ownership/collections invalid; 429 ``overloaded`` past the worker's in-flight cap; 500 for server errors.
    """
    set_user_context(requesting_user.id)
    set_conversation_context(conversation_id)
    slot = await acquire_generation_slot_or_raise("messages")

    message = None
    try:
        conversation = await Conversation.find_by_id(conversation_id)
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")

        if conversation.user_id != requesting_user.id:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to add a message to this conversation",
            )
        await enforce_token_budget_or_raise(requesting_user)
        original_query = request.query

        # Normalize and validate requested public collections against allowed lists
        request.public_collections = normalize_public_collections_selection(
            request.public_collections,
            is_prod=IS_PROD,
        )

        # lookup query to check if some of the collection ids from other users are in the request.collection_ids
        other_users_collections = await CollectionModel.find_all(
            filter_dict={
                "id": {"$in": request.public_collections},
                "user_id": {"$ne": requesting_user.id},
            }
        )

        if len(other_users_collections) > 0:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to use collections from other users",
            )

        request.collection_ids = request.collection_ids + request.public_collections

        await apply_private_collections_to_request(
            request, requesting_user.id, conversation_id
        )

        # Extract year range from filters for MCP usage
        try:
            filter_year = extract_year_range_from_filters(request.filters)
            if filter_year is not None:
                request.year = filter_year
        except Exception:
            request.year = None

        attachments = await resolve_message_attachments(
            request, conversation_id, requesting_user
        )

        message = await Message.create(
            conversation_id=conversation_id,
            input=request.query,
            output="",
            documents=[],
            use_rag=False,
            request_input=request,
            metadata={},
            attachments=attachments,
        )

        set_message_context(message.id)

        (
            answer,
            results,
            is_rag,
            latencies,
            prompts,
            retrieved_docs,
        ) = await generate_answer(
            request, conversation_id=conversation_id, user_id=requesting_user.id
        )

        documents_data = []
        if results:
            documents_data = [extract_document_data(result) for result in results]

        message.output = answer
        message.documents = documents_data
        message.use_rag = is_rag
        # Same trace as the invoke_agent span generate_answer opened.
        message.trace_id = current_trace_id()
        existing_metadata = dict(getattr(message, "metadata", {}) or {})
        # Same lift as the retry branches: metadata.endpoint is the contract
        # location, prompts is only the transport out of generate_answer.
        endpoint = prompts.pop("endpoint", None) if isinstance(prompts, dict) else None
        existing_metadata.update(
            {
                "latencies": latencies,
                "prompts": prompts,
                "retrieved_docs": retrieved_docs,
            }
        )
        if endpoint:
            existing_metadata["endpoint"] = endpoint
            existing_metadata["generated_model_name"] = resolve_generated_model_name(
                endpoint
            )
        message.metadata = existing_metadata
        await message.save()
        await consume_tokens_for_user(
            requesting_user, count_tokens_for_texts(original_query, answer)
        )

        # Schedule rollup as background task to avoid blocking response
        background_tasks.add_task(maybe_rollup_and_trim_history, conversation_id)

        return {
            "id": message.id,
            "query": request.query,
            "answer": answer,
            "documents": documents_data,
            "use_rag": is_rag,
            "conversation_id": conversation_id,
            "collection_ids": request.collection_ids,
            "metadata": {
                "latencies": latencies,
            },
        }
    except HTTPException as http_exc:
        if message:
            try:
                existing_metadata = dict(getattr(message, "metadata", {}) or {})
                existing_metadata["error"] = build_error_payload(http_exc)
                message.metadata = existing_metadata
                await message.save()
            except Exception:
                pass
        raise
    except Exception as e:
        if message:
            try:
                existing_metadata = dict(getattr(message, "metadata", {}) or {})
                existing_metadata["error"] = build_error_payload(e)
                message.metadata = existing_metadata
                await message.save()
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")
    finally:
        slot.release()


@router.post(
    "/conversations/{conversation_id}/messages/{message_id}/retry",
    dependencies=[CHAT_RATE_LIMIT],
)
async def retry(
    conversation_id: str,
    message_id: str,
    background_tasks: BackgroundTasks,
    requesting_user: User = Depends(get_current_user),
    bearer_token: str = Depends(get_bearer_token),
) -> dict:
    """
    Retry generation for an existing message.

    Re-validates conversation ownership and message relationship, reuses the original `request_input` stored on the message, regenerates the answer, and updates message content, documents, and metadata.

    Args:
        conversation_id (str): Conversation identifier.
        message_id (str): Message identifier to retry.
        background_tasks (BackgroundTasks): Background task runner used to schedule rollups.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Response payload mirroring create_message with updated answer and metadata.

    Raises:
        HTTPException: 404 if conversation/message not found; 403 if ownership invalid; 400 if message cannot be retried; 429 ``overloaded`` past the worker's in-flight cap; 500 for server errors, and 500 ``empty_answer`` when an agentic retry left no text and no artifact (stored as ``metadata.error``).
    """
    slot = await acquire_generation_slot_or_raise("retry")
    # Hoisted so the failure handler reads plain locals. ownership_validated
    # arms the error persist only after the caller's right to touch this
    # message is proven; generation_persisted disarms it once a fresh answer
    # is saved, so post-save bookkeeping failures cannot stamp an error onto a
    # good answer.
    ownership_validated = False
    generation_persisted = False
    try:
        conversation = await Conversation.find_by_id(conversation_id)
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")

        if conversation.user_id != requesting_user.id:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to add a message to this conversation",
            )

        message = await Message.find_by_id(message_id)
        if not message:
            raise HTTPException(status_code=404, detail="Message not found")

        if message.conversation_id != conversation_id:
            raise HTTPException(
                status_code=404, detail="Message not found in this conversation"
            )

        if not message.request_input:
            raise HTTPException(
                status_code=400,
                detail="This message cannot be retried",
            )
        ownership_validated = True
        # A stored custom model always retries on the agentic pipeline.
        await enforce_turn_budget_or_raise(
            requesting_user, message.request_input.custom_model_id
        )
        await _preempt_active_generation(conversation_id)

        if is_agentic_generation_request(message.request_input, message):
            request = await _prepare_agentic_request(
                message.request_input, requesting_user, message.conversation_id
            )
            request.mcp_proxy_bearer_token = bearer_token
            request.mcp_user_id = str(requesting_user.id)
            set_message_context(message.id)
            (
                answer,
                documents,
                use_rag,
                latencies,
                prompts,
                trace_entries,
                artifact_ids,
            ) = await generate_answer_agentic(
                request,
                user_id=requesting_user.id,
                conversation_id=conversation_id,
                message_id=message.id,
            )
            empty_answer = is_empty_answer(answer, artifact_ids)
            if empty_answer:
                answer = ""

            message.output = answer
            message.documents = documents
            message.use_rag = use_rag
            message.stopped = False
            message.trace = trace_entries if trace_entries else None
            message.artifact_ids = artifact_ids if artifact_ids else None
            message.trace_id = current_trace_id()
            existing_metadata = dict(getattr(message, "metadata", {}) or {})
            # A retry that lands on another endpoint must re-stamp attribution,
            # or the message keeps the failed endpoint from the first attempt.
            endpoint = (
                prompts.pop("endpoint", None) if isinstance(prompts, dict) else None
            )
            notices = prompts.pop("notices", None) if isinstance(prompts, dict) else None
            existing_metadata.update({"latencies": latencies, "prompts": prompts})
            if endpoint:
                existing_metadata["endpoint"] = endpoint
                existing_metadata["generated_model_name"] = (
                    resolve_generated_model_name(endpoint)
                )
            elif isinstance(prompts, dict) and prompts.get("custom_model_id"):
                # The custom model answered this time: it has no endpoint
                # payload, so the first attempt's fallback attribution goes,
                # or the footer names the fallback model for this answer.
                existing_metadata.pop("endpoint", None)
                existing_metadata.pop("generated_model_name", None)
            if empty_answer:
                # An empty regeneration is not a success: without a marker the
                # frontend would render a blank bubble with no explanation.
                existing_metadata["error"] = build_empty_answer_payload()
            else:
                existing_metadata.pop("error", None)
            message.metadata = existing_metadata
            await message.save()
            generation_persisted = True
            await consume_tokens_for_user(
                requesting_user, count_tokens_for_texts(message.input, answer)
            )
            if empty_answer:
                # Persisted above; the caller gets the failed retry's shape.
                raise _empty_answer_http_error()

            if not _agent_summarizes(prompts):
                background_tasks.add_task(maybe_rollup_and_trim_history, conversation_id)

            return {
                "id": message.id,
                "query": message.input,
                "answer": answer,
                "documents": documents,
                "use_rag": use_rag,
                "conversation_id": conversation_id,
                "collection_ids": request.collection_ids,
                "trace": trace_entries if trace_entries else None,
                "metadata": {
                    "latencies": latencies,
                    "prompts": prompts,
                },
                **({"notices": notices} if notices else {}),
            }

        if message.request_input is not None:
            message.request_input.user_id = requesting_user.id

        (
            answer,
            results,
            is_rag,
            latencies,
            prompts,
            retrieved_docs,
        ) = await generate_answer(
            message.request_input, conversation_id=conversation_id
        )

        documents_data = []
        if results:
            documents_data = [extract_document_data(result) for result in results]

        message.output = answer
        message.documents = documents_data
        message.use_rag = is_rag
        message.stopped = False
        message.trace_id = current_trace_id()
        existing_metadata = dict(getattr(message, "metadata", {}) or {})
        # Same re-stamp as the agentic branch above: stale attribution outlives
        # the answer it described otherwise.
        endpoint = prompts.pop("endpoint", None) if isinstance(prompts, dict) else None
        existing_metadata.update(
            {
                "latencies": latencies,
                "prompts": prompts,
                "retrieved_docs": retrieved_docs,
            }
        )
        if endpoint:
            existing_metadata["endpoint"] = endpoint
            existing_metadata["generated_model_name"] = resolve_generated_model_name(
                endpoint
            )
        if answer:
            existing_metadata.pop("error", None)
        else:
            existing_metadata["error"] = build_empty_answer_payload()
        message.metadata = existing_metadata
        await message.save()
        generation_persisted = True
        await consume_tokens_for_user(
            requesting_user, count_tokens_for_texts(message.input, answer)
        )

        # Schedule rollup as background task to avoid blocking response
        background_tasks.add_task(maybe_rollup_and_trim_history, conversation_id)

        return {
            "id": message.id,
            "query": message.input,
            "answer": answer,
            "documents": documents_data,
            "use_rag": is_rag,
            "conversation_id": conversation_id,
            "collection_ids": message.request_input.collection_ids,
            "metadata": {
                "latencies": latencies,
                "prompts": prompts,
                "retrieved_docs": retrieved_docs,
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        # A failed retry must stay visible as a failure: without this write the
        # document keeps its pre-retry state and the frontend cannot tell the
        # retry ever happened, let alone that it failed. stopped is reset too,
        # or a retried stopped message that fails again would render as a dead
        # end (no error text, no retry affordance).
        error_info = build_error_payload(e)
        if ownership_validated and not generation_persisted:
            await persist_message_state(
                message_id, stopped=False, error=error_info
            )
        raise HTTPException(
            status_code=500,
            detail={"code": error_info["code"], "message": error_info["message"]},
        ) from e
    finally:
        slot.release()


@router.patch("/conversations/{conversation_id}/messages/{message_id}")
async def update_message(
    conversation_id: str,
    message_id: str,
    request: MessageUpdate,
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Update message feedback and related annotations.

    Supports updating fields such as `feedback`, `feedback_reason`, `was_copied`, and hallucination feedback metadata on the target message.

    Args:
        conversation_id (str): Conversation identifier.
        message_id (str): Message identifier to update.
        request (MessageUpdate): Partial update payload for feedback fields.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Success message upon update.

    Raises:
        HTTPException: 404 if conversation/message not found or mismatched; 403 if ownership invalid; 500 for server errors.
    """
    try:
        conversation = await Conversation.find_by_id(conversation_id)
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")

        message = await Message.find_by_id(message_id)
        if not message:
            raise HTTPException(status_code=404, detail="Message not found")

        if message.conversation_id != conversation_id:
            raise HTTPException(
                status_code=404, detail="Message not found in this conversation"
            )

        if conversation.user_id != requesting_user.id:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to update feedback for this message",
            )

        if request.feedback is not None:
            message.feedback = request.feedback.value

        if request.was_copied is not None:
            message.was_copied = request.was_copied

        if request.feedback_reason is not None:
            message.feedback_reason = request.feedback_reason

        if request.hallucination_feedback is not None:
            if message.hallucination is None:
                message.hallucination = {}
            message.hallucination["feedback"] = request.hallucination_feedback.value

        if request.hallucination_feedback_reason is not None:
            if message.hallucination is None:
                message.hallucination = {}
            message.hallucination["feedback_reason"] = (
                request.hallucination_feedback_reason
            )

        if request.hallucination_was_copied is not None:
            if message.hallucination is None:
                message.hallucination = {}
            message.hallucination["was_copied"] = request.hallucination_was_copied

        await message.save()
        # Off by default; without a trace_id there is nothing to attach to.
        schedule_feedback_scores(message)

        return {"message": "Feedback updated successfully"}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")


@router.post(
    "/conversations/{conversation_id}/stream_messages",
    response_class=StreamingResponse,
    dependencies=[CHAT_RATE_LIMIT],
    deprecated=True,
)
async def create_message_stream(
    request: GenerationRequest,
    conversation_id: str,
    background_tasks: BackgroundTasks,
    requesting_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """
    Create a new message and stream generation via Server-Sent Events (SSE).

    Deprecated since 1.2 and removed in a later release: use `POST /conversations/{conversation_id}/stream-generate-agentic` instead.

    Sets up a per-message stream bus and runs generation in a decoupled task. Yields SSE-formatted chunks including status updates, tokens, and final payloads.

    Args:
        request (GenerationRequest): Generation parameters including query, collections, and model settings.
        conversation_id (str): Target conversation identifier.
        background_tasks (BackgroundTasks): Background task runner used to schedule rollups.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        SSE stream for the generation lifecycle.

    Raises:
        HTTPException: 404 if conversation is not found; 403 if ownership/collections invalid; 429 ``overloaded`` past the worker's in-flight cap; 500 for server errors.
    """
    set_user_context(requesting_user.id)
    set_conversation_context(conversation_id)
    # Held by the generation task once it exists (it outlives a client that
    # goes away), released here if the request fails before that.
    slot = await acquire_generation_slot_or_raise("stream_messages")
    gen_task = None

    message = None
    try:
        conversation = await Conversation.find_by_id(conversation_id)
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")

        if conversation.user_id != requesting_user.id:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to add a message to this conversation",
            )
        await enforce_token_budget_or_raise(requesting_user)

        # Normalize and validate requested public collections against allowed lists
        request.public_collections = normalize_public_collections_selection(
            request.public_collections,
            is_prod=IS_PROD,
        )

        # lookup query to check if some of the collection ids from other users are in the request.collection_ids
        other_users_collections = await CollectionModel.find_all(
            filter_dict={
                "id": {"$in": request.public_collections},
                "user_id": {"$ne": requesting_user.id},
            }
        )

        if len(other_users_collections) > 0:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to use collections from other users",
            )

        request.collection_ids = request.collection_ids + request.public_collections

        await apply_private_collections_to_request(
            request, requesting_user.id, conversation_id
        )

        # Extract year range from filters for MCP usage
        try:
            filter_year = extract_year_range_from_filters(request.filters)
            if filter_year is not None:
                request.year = filter_year
        except Exception:
            request.year = None

        attachments = await resolve_message_attachments(
            request, conversation_id, requesting_user
        )

        message = await Message.create(
            conversation_id=conversation_id,
            input=request.query,
            output="",
            documents=[],
            use_rag=False,
            request_input=request,
            metadata={},
            attachments=attachments,
        )

        set_message_context(message.id)

        # Ensure SSE subscriber is active before generation publishes (Redis pub/sub
        # drops messages published before subscribe; gunicorn multi-worker needs Redis).
        stream_ready = asyncio.Event()
        bus = get_stream_bus()

        cancel_mgr = get_cancel_manager()
        cancel_event = cancel_mgr.create(message.id)
        cancel_mgr.link_conversation(conversation_id, message.id)
        gen_task = asyncio.create_task(
            run_generation_to_bus(
                request=request,
                conversation_id=conversation_id,
                message_id=message.id,
                background_tasks=background_tasks,
                cancel_event=cancel_event,
                user_id=requesting_user.id,
                stream_ready=stream_ready,
                deadline_seconds=(
                    CLASSIC_GENERATION_TIMEOUT
                    if CLASSIC_GENERATION_TIMEOUT > 0
                    else None
                ),
            )
        )
        slot.release_when_done(gen_task)
        cancel_mgr.set_task(message.id, gen_task)
        finish_turn_if_cancelled_unstarted(
            gen_task, conversation_id, message.id, cancel_event
        )

        async def _gen():
            # Optional catch-up from currently saved output (usually empty right after create)
            try:
                if message.output:
                    yield f"data: {json.dumps({'type': 'partial', 'content': message.output})}\n\n"
            except Exception:
                pass
            # Nothing after the terminal event is forwarded (a Stop landing
            # during the clean-up), but the stream stays open until the runner
            # closes the bus after the token charge, so a client that refreshes
            # its usage when the stream ends reads the charged value.
            async with contextlib.aclosing(
                bus.subscribe(message.id, ready=stream_ready)
            ) as events:
                finished = False
                async for data in events:
                    if finished:
                        continue
                    yield data
                    finished = is_terminal_event(data)

        response = StreamingResponse(
            with_sse_keepalive(_gen()), media_type="text/event-stream"
        )
        # Set SSE-friendly headers to prevent proxy/client reconnect loops
        response.headers["Cache-Control"] = "no-cache"
        response.headers["Connection"] = "keep-alive"
        response.headers["X-Accel-Buffering"] = "no"  # Nginx buffering off if present
        return response
    except HTTPException as http_exc:
        if message:
            error_logger = get_error_logger()
            await error_logger.log_error_sync(
                error=http_exc,
                component=Component.ROUTER,
                pipeline_stage=PipelineStage.ROUTER,
                description="HTTPException in create_message_stream",
                error_type=type(http_exc).__name__,
            )
        raise http_exc
    except Exception as e:
        if message:
            error_logger = get_error_logger()
            await error_logger.log_error_sync(
                error=e,
                component=Component.ROUTER,
                pipeline_stage=PipelineStage.ROUTER,
                description="Exception in create_message_stream",
                error_type=type(e).__name__,
            )
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")
    finally:
        if gen_task is None:
            slot.release()


@router.post("/conversations/{conversation_id}/stop")
async def stop_conversation(
    conversation_id: str,
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Signal cancellation for the active generation within a conversation.

    Uses the cancel manager to locate the in-flight message/task and requests cooperative cancellation, also notifying downstream subscribers via the stream bus.

    Args:
        conversation_id (str): Conversation identifier to stop generation for.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Status payload indicating stop state or absence of active generation.

    Raises:
        HTTPException: 404 if conversation is not found; 403 if ownership invalid; 500 for server errors.
    """
    try:
        logger.info(
            "generation.stop.requested user_id=%s conversation_id=%s",
            requesting_user.id,
            conversation_id,
        )
        conversation = await Conversation.find_by_id(conversation_id)
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
        if conversation.user_id != requesting_user.id:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to access this conversation",
            )

        message_id = await _signal_stop(conversation_id)
        if not message_id:
            # Nothing active to stop; respond success for idempotency
            logger.info(
                "generation.stop.no_active user_id=%s conversation_id=%s",
                requesting_user.id,
                conversation_id,
            )
            return {"status": "no_active_generation"}
        logger.info(
            "generation.stop.signaled user_id=%s conversation_id=%s message_id=%s",
            requesting_user.id,
            conversation_id,
            message_id,
        )
        return {"status": "stopping", "message_id": message_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")


@router.post("/conversations/{conversation_id}/messages/{message_id}/source_logs")
async def get_source_logs(
    conversation_id: str,
    message_id: str,
    request: SourceLogsRequest,
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Append a source log entry to a message's metadata.

    Stores user-attributed source inspection information such as id, url, title, and collection name, with a server-side timestamp.

    Args:
        conversation_id (str): Conversation identifier.
        message_id (str): Message identifier.
        request (SourceLogsRequest): Source log details to append.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Confirmation message upon successful append.

    Raises:
        HTTPException: 404 if conversation/message not found or mismatched, or if the conversation belongs to another user; 500 for server errors.
    """
    try:
        conversation = await Conversation.find_by_id(conversation_id)
        # Another user's conversation answers like a missing one: a 403 would
        # confirm that the id exists.
        if not conversation or conversation.user_id != requesting_user.id:
            raise HTTPException(status_code=404, detail="Conversation not found")

        message = await Message.find_by_id(message_id)
        if not message:
            raise HTTPException(status_code=404, detail="Message not found")

        if message.conversation_id != conversation_id:
            raise HTTPException(
                status_code=404, detail="Message not found in this conversation"
            )

        # store source logs as an array and append each new entry
        existing_metadata = dict(getattr(message, "metadata", {}) or {})
        source_logs = list(existing_metadata.get("source_logs") or [])
        source_logs.append(
            {
                **request.model_dump(),
                "timestamp": datetime.now().isoformat(),
                "user_id": requesting_user.id,
            }
        )
        existing_metadata["source_logs"] = source_logs
        message.metadata = existing_metadata
        await message.save()
        return {"message": "Source logs stored successfully"}
    except HTTPException:
        raise
    except Exception:
        logger.exception("source_logs failed message_id=%s", message_id)
        raise HTTPException(status_code=500, detail="Server error")


# Not load shed yet: the hallucination routes below, /generate and /generate-llm
# call models without a generation slot, as does the /v1 OpenAI proxy
# (routers/openai_proxy.py). Follow-up, logged in the backlog.
@router.post(
    "/conversations/{conversation_id}/messages/{message_id}/hallucination",
    response_model=HallucinationDetectResponse,
    dependencies=[CHAT_RATE_LIMIT],
)
async def hallucination_detect(
    conversation_id: str,
    message_id: str,
    requesting_user: User = Depends(get_current_user),
) -> HallucinationDetectResponse:
    """
    Detect and persist hallucination analysis for a message.

    Runs a multi-step pipeline (detect, optionally rewrite, retrieve, answer) and stores the result and latency breakdown on the message metadata.

    Args:
        conversation_id (str): Conversation identifier.
        message_id (str): Message identifier to analyze.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Structured hallucination analysis with optional final answer.

    Raises:
        HTTPException: 404 if conversation/message not found or mismatched; 403 if ownership invalid; 500 for server errors.
    """
    # Validate conversation ownership and message relationship
    conversation = await Conversation.find_by_id(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if conversation.user_id != requesting_user.id:
        raise HTTPException(
            status_code=403,
            detail="You are not allowed to access this conversation",
        )

    message = await Message.find_by_id(message_id)
    if not message:
        raise HTTPException(status_code=404, detail="Message not found")
    if message.conversation_id != conversation_id:
        raise HTTPException(
            status_code=400, detail="Message does not belong to this conversation"
        )

    try:
        total_start = time.perf_counter()
        detector = HallucinationDetector()
        conversation_prefix = await load_new_turn_history_prefix(
            conversation_id,
            request=message.request_input,
            before_message=message,
        )

        (
            label,
            reason,
            _orig_q,
            rewritten_question,
            final_answer,
            latencies,
        ) = await detector.run(
            query=message.input,
            model_response=message.output,
            docs=build_context(message.documents),
            llm_type=message.request_input.llm_type,
            conversation=conversation_prefix,
            tool_evidence=build_tool_evidence(getattr(message, "trace", None)),
            now=answer_clock_time(message),
        )
        total_latency = time.perf_counter() - total_start

        # Persist hallucination result to Message
        try:
            existing_metadata = dict(getattr(message, "metadata", {}) or {})
            hallucination_payload = {
                "label": label,
                "reason": reason,
                "rewritten_question": rewritten_question,
                "final_answer": final_answer,
                "latencies": {
                    "detect": latencies.get("detect") if latencies else None,
                    "rewrite": latencies.get("rewrite") if latencies else None,
                    "final_answer": (
                        latencies.get("final_answer") if latencies else None
                    ),
                    "total": total_latency,
                },
            }
            existing_metadata["hallucination"] = hallucination_payload
            message.metadata = existing_metadata
            await message.save()
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to update Message with hallucination result: {e}")

        return HallucinationDetectResponse(
            label=label,
            reason=reason,
            original_question=message.input,
            rewritten_question=rewritten_question,
            final_answer=final_answer,
            latencies=latencies,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Hallucination detection failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")


@router.post(
    "/conversations/{conversation_id}/messages/{message_id}/stream-hallucination",
    response_class=StreamingResponse,
    dependencies=[CHAT_RATE_LIMIT],
)
async def stream_hallucination(
    conversation_id: str,
    message_id: str,
    requesting_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """
    Stream hallucination handling result as Server-Sent Events (SSE).

    Streams structured events for detection, optional rewriting, retrieval, and answer generation steps.

    - If label == 0 (factual), emits a final event with the reason.
    - If label == 1 (hallucination), streams tokens for the final answer and then a final event.

    Args:
        conversation_id (str): Conversation identifier.
        message_id (str): Message identifier to analyze.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        SSE events for the detection workflow.

    Raises:
        HTTPException: 404 if conversation/message not found or mismatched; 403 if access is forbidden; 500 for streaming errors.
    """
    # Validate conversation ownership and message relationship
    conversation = await Conversation.find_by_id(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if conversation.user_id != requesting_user.id:
        raise HTTPException(
            status_code=403,
            detail="You are not allowed to access this conversation",
        )

    message = await Message.find_by_id(message_id)
    if not message:
        raise HTTPException(status_code=404, detail="Message not found")
    if message.conversation_id != conversation_id:
        raise HTTPException(
            status_code=400, detail="Message does not belong to this conversation"
        )
    await enforce_token_budget_or_raise(requesting_user)

    async def _generator():
        import json
        import time

        total_start = time.perf_counter()
        detector = HallucinationDetector()
        try:
            # Emit an initial status event early to start the stream promptly
            yield f"data: {json.dumps({'type': 'status', 'content': 'hallucination detection started...'})}\n\n"
            conversation_prefix = await load_new_turn_history_prefix(
                conversation_id,
                request=message.request_input,
                before_message=message,
            )
            # Step 1: Detect
            t0 = time.perf_counter()
            label, reason = await detector.detect(
                query=message.input,
                model_response=message.output,
                docs=build_context(message.documents),
                llm_type=message.request_input.llm_type,
                conversation=conversation_prefix,
                tool_evidence=build_tool_evidence(getattr(message, "trace", None)),
                now=answer_clock_time(message),
            )
            detect_latency = time.perf_counter() - t0

            yield f"data: {json.dumps({'type': 'label', 'content': label})}\n\n"
            yield f"data: {json.dumps({'type': 'reason', 'content': reason})}\n\n"

            # If factual (label == 0), emit reason and finish
            if label == 0:
                total_latency = time.perf_counter() - total_start
                latencies = {
                    "detect": detect_latency,
                    "rewrite": None,
                    "final_answer": None,
                    "total": total_latency,
                }
                # Persist to message metadata
                try:
                    message.hallucination = {
                        "label": label,
                        "reason": reason,
                        "rewritten_question": None,
                        "final_answer": None,
                        "latencies": latencies,
                    }
                    await message.save()
                except Exception:
                    pass
                try:
                    await consume_tokens_for_user(
                        requesting_user,
                        count_tokens_for_texts(message.input, reason),
                    )
                except Exception as consume_error:
                    logger.warning(
                        "Failed to apply token usage for streamed hallucination: %s",
                        consume_error,
                    )

                final_payload = {
                    "type": "final",
                    "label": label,
                    "reason": reason,
                    "rewritten_question": None,
                    "answer": None,
                    "latencies": latencies,
                    "top_k_retrieved_docs": None,
                    "trace_id": current_trace_id(),
                }
                yield f"data: {json.dumps(final_payload)}\n\n"
                return

            # Step 2: Rewrite (for hallucination)
            # Transparency: emit rewriting step
            yield f"data: {json.dumps({'type': 'status', 'content': 'Rewriting query...'})}\n\n"
            t1 = time.perf_counter()
            _orig_q, rewritten_question = await detector.rewrite_query(
                query=message.input,
                answer=message.output,
                reason=reason,
                llm_type=message.request_input.llm_type,
                conversation=conversation_prefix,
            )
            rewrite_latency = time.perf_counter() - t1
            yield f"data: {json.dumps({'type': 'rewritten_question', 'content': rewritten_question})}\n\n"

            # Step 3: Retrieve docs for rewritten_question (Qdrant + Wiley MCP)
            # Transparency: emit retrieving step
            yield f"data: {json.dumps({'type': 'status', 'content': 'Retrieving relevant documents...'})}\n\n"
            # Build a new GenerationRequest based on original, overriding the query
            req_in = message.request_input or GenerationRequest(query=message.input)
            rewritten_request = GenerationRequest(
                query=rewritten_question or message.input,
                year=getattr(req_in, "year", None),
                filters=getattr(req_in, "filters", None),
                llm_type=getattr(req_in, "llm_type", None),
                embeddings_model=getattr(req_in, "embeddings_model", None),
                k=getattr(req_in, "k", 5),
                temperature=getattr(req_in, "temperature", 0.3),
                score_threshold=getattr(req_in, "score_threshold", 0.7),
                max_new_tokens=getattr(req_in, "max_new_tokens", 1024),
                public_collections=list(
                    getattr(req_in, "public_collections", []) or []
                ),
            )
            try:
                rewritten_request.collection_ids = list(
                    getattr(req_in, "collection_ids", []) or []
                )
            except Exception:
                pass
            try:
                rewritten_request.private_collections_map = dict(
                    getattr(req_in, "private_collections_map", {}) or {}
                )
            except Exception:
                pass
            rewritten_request.user_id = requesting_user.id

            context = ""
            retrieved_docs = []
            rag_latencies = {}
            try:
                (
                    context,
                    results,
                    rag_latencies,
                    retrieved_docs,
                ) = await setup_rag_and_context(rewritten_request)
            except Exception as e:
                # Soft-fail RAG retrieval; proceed without new docs
                rag_latencies = {"rag_error": str(e)}
                retrieved_docs = []
                context = ""

            # Step 4: Stream final answer from LLM using the hallucination answer template
            # Inject retrieved context for better grounding
            prompt = hallucination_answer_prompt(
                rewritten_question or message.input, answer_clock_time(message)
            )
            if context:
                prompt = f"{prompt}\n\nContext:\n{context}"

            yield f"data: {json.dumps({'type': 'status', 'content': 'Generating answer...'})}\n\n"
            final_answer_chunks = []
            t2 = time.perf_counter()
            # Try primary provider streaming first with a first-token timeout, then fallback to Mistral
            llm = detector.llm_manager.get_client_for_model(
                message.request_input.llm_type
            )
            used_stream = False
            try:
                astream = llm.astream(prompt)
                # Enforce first token timeout similar to generate_answer
                llm_instruct_timeout = MODEL_TIMEOUT
                async with asyncio.timeout(llm_instruct_timeout):
                    first = await astream.__anext__()
                    first_text = getattr(first, "content", None)
                    if first_text:
                        final_answer_chunks.append(first_text)
                        yield f"data: {json.dumps({'type': 'token', 'content': first_text})}\n\n"
                # Continue without timeout
                async for token in astream:
                    text = getattr(token, "content", None)
                    if not text:
                        continue
                    final_answer_chunks.append(text)
                    yield f"data: {json.dumps({'type': 'token', 'content': text})}\n\n"
                used_stream = True
            except Exception:
                used_stream = False

            # Fallback to Mistral streaming if needed
            if not used_stream:
                logger.info("Hallucination Falling back to Mistral streaming")
                async for (
                    token,
                    _prompt,
                ) in detector.llm_manager.generate_answer_mistral_stream(
                    query=rewritten_question or message.input,
                    context=context or "",
                    temperature=getattr(message.request_input, "temperature", 0.3),
                    conversation_context="",
                ):
                    if not token:
                        continue
                    final_answer_chunks.append(str(token))
                    yield f"data: {json.dumps({'type': 'token', 'content': str(token)})}\n\n"

            final_latency = time.perf_counter() - t2

            final_answer = "".join(final_answer_chunks)
            try:
                await consume_tokens_for_user(
                    requesting_user,
                    count_tokens_for_texts(message.input, final_answer),
                )
            except Exception as consume_error:
                logger.warning(
                    "Failed to apply token usage for streamed hallucination: %s",
                    consume_error,
                )
            total_latency = time.perf_counter() - total_start
            latencies = {
                "detect": detect_latency,
                "rewrite": rewrite_latency,
                **(rag_latencies or {}),
                "final_answer": final_latency,
                "total": total_latency,
            }

            # Persist to message.hallucination
            try:
                message.hallucination = {
                    "label": label,
                    "reason": reason,
                    "rewritten_question": rewritten_question,
                    "final_answer": final_answer,
                    "latencies": latencies,
                    "top_k_retrieved_docs": results,
                    "retrieved_docs": retrieved_docs,
                }
                await message.save()
            except Exception:
                pass

            final_payload = {
                "type": "final",
                "label": label,
                "reason": reason,
                "rewritten_question": rewritten_question,
                "answer": final_answer,
                "latencies": latencies,
                "top_k_retrieved_docs": results,
                "trace_id": current_trace_id(),
            }
            yield f"data: {json.dumps(final_payload)}\n\n"
        except Exception as e:
            # Persist error and stream error event. Namespaced key: a failed
            # hallucination check on a good answer must not plant a generation
            # error that a later retry would clear. Same projection on both
            # channels, per docs/api/generation-errors.md.
            error_info = build_error_payload(e)
            try:
                existing_metadata = dict(getattr(message, "metadata", {}) or {})
                existing_metadata["hallucination_error"] = error_info
                message.metadata = existing_metadata
                await message.save()
            except Exception:
                pass
            yield error_event(error_info)

    response = StreamingResponse(
        with_sse_keepalive(_generator()), media_type="text/event-stream"
    )
    response.headers["Cache-Control"] = "no-cache"
    response.headers["Connection"] = "keep-alive"
    response.headers["X-Accel-Buffering"] = "no"
    return response


# Not load shed yet, with /generate: see the note above hallucination_detect.
@router.post(
    "/generate-llm",
    dependencies=[CHAT_RATE_LIMIT],
)
async def generate_llm(
    request: GenerateLLMRequest,
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Call EVE-Instruct (v5) (Main model) with a single query. No RAG, no conversation context.

    Body: query. Returns the model reply only.
    """
    try:
        content = await invoke_llm_and_consume_tokens(
            user=requesting_user,
            model=LLMType.Main.value,
            messages=[HumanMessage(content=request.query)],
            prompt_for_token_count=request.query,
        )
        return {"answer": content}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("generate_llm failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/generate",
    dependencies=[CHAT_RATE_LIMIT],
)
async def generate(
    request: GenerationRequest,
    requesting_user: User = Depends(get_current_user),
) -> dict:
    """
    Run a one-off generation (testing only) and return the full answer and metadata.

    Normalizes and validates requested public collections against allowed lists,
    ensures the user does not reference other users' collections, merges the user's
    collections and public collections (excluding "Wiley AI Gateway"), extracts year
    range from filters, then runs the full generation pipeline via generate_answer
    and returns the answer, documents, RAG flag, latencies, prompts, and retrieved docs.

    Args:
        request (GenerationRequest): Generation parameters including query, collections,
            and model settings.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Dictionary containing:
            - answer: Generated answer text.
            - documents: Extracted document data from retrieval results.
            - use_rag: Whether RAG was used for this generation.
            - latencies: Timing information for pipeline steps.
            - prompts: Prompt data from generation.
            - retrieved_docs: Raw retrieved documents from RAG.

    Raises:
        HTTPException: 403 if the request references collections owned by other users.
        HTTPException: 500 for server errors during generation.
    """
    message = None
    try:
        await enforce_token_budget_or_raise(requesting_user)
        original_query = request.query
        # Normalize and validate requested public collections against allowed lists
        request.public_collections = normalize_public_collections_selection(
            request.public_collections,
            is_prod=IS_PROD,
        )

        # lookup query to check if some of the collection ids from other users are in the request.collection_ids
        other_users_collections = await CollectionModel.find_all(
            filter_dict={
                "id": {"$in": request.public_collections},
                "user_id": {"$ne": requesting_user.id},
            }
        )

        if len(other_users_collections) > 0:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to use collections from other users",
            )

        request.collection_ids = request.collection_ids + request.public_collections

        await apply_private_collections_to_request(request, requesting_user.id)

        # Extract year range from filters for MCP usage
        try:
            filter_year = extract_year_range_from_filters(request.filters)
            if filter_year is not None:
                request.year = filter_year
        except Exception:
            request.year = None

        (
            answer,
            results,
            is_rag,
            latencies,
            prompts,
            retrieved_docs,
        ) = await generate_answer(request)
        await consume_tokens_for_user(
            requesting_user, count_tokens_for_texts(original_query, answer)
        )

        documents_data = []
        if results:
            documents_data = [extract_document_data(result) for result in results]

        return {
            "answer": answer,
            "documents": documents_data,
            "use_rag": is_rag,
            "latencies": latencies,
            "prompts": prompts,
            "retrieved_docs": retrieved_docs,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")


# Uncapped on purpose: inside an agentic turn the eve_retrieval tool on AgentCore
# calls back into /retrieve while the turn holds a generation slot, so a cap
# here would deadlock every worker at the limit.
@router.post(
    "/retrieve",
    dependencies=[RETRIEVE_RATE_LIMIT],
)
async def retrieve(
    request: GenerationRequest, requesting_user: User = Depends(get_current_user)
) -> dict:
    """
    Run the entire retrieval pipeline and return all documents.

    Runs the requery/rewrite step (same as generate_answer) to refine the query
    for retrieval, then executes the RAG retrieval pipeline using
    setup_rag_and_context and returns all retrieved documents.

    Args:
        request (GenerationRequest): Generation parameters including query, collections, and model settings.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Dictionary containing:
            - retrieved_docs: All formatted documents from the retrieval pipeline
            - latencies: Timing information (includes rewrite and retrieval operations)
            - original_query: The query as sent in the request
            - requery: The rewritten query used for retrieval (or original if rewrite skipped/failed)
    """
    try:
        await enforce_token_budget_or_raise(requesting_user)
        request.public_collections = normalize_public_collections_selection(
            request.public_collections,
            is_prod=IS_PROD,
        )

        other_users_collections = await CollectionModel.find_all(
            filter_dict={
                "id": {"$in": request.public_collections},
                "user_id": {"$ne": requesting_user.id},
            }
        )

        if len(other_users_collections) > 0:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to use collections from other users",
            )

        request.collection_ids = request.collection_ids + request.public_collections

        await apply_private_collections_to_request(request, requesting_user.id)

        try:
            filter_year = extract_year_range_from_filters(request.filters)
            if filter_year is not None:
                request.year = filter_year
        except Exception:
            request.year = None

        original_query = request.query
        rewrite_latency = None
        requery = None
        try:
            t_rewrite = time.perf_counter()
            llm_manager = get_shared_llm_manager()
            rag_decision_result, _rag_prompt, _ = await should_use_rag(
                llm_manager,
                request.query,
                conversation="",
                llm_type=request.llm_type,
            )
            rewrite_latency = time.perf_counter() - t_rewrite
            if rag_decision_result and getattr(rag_decision_result, "requery", None):
                requery = rag_decision_result.requery
                request.query = requery
        except Exception as e:
            logger.warning(
                f"Requery/rewrite failed in /retrieve, using original query: {e}"
            )
            requery = None

        _context, results, latencies, _formated_results = await setup_rag_and_context(
            request
        )

        if rewrite_latency is not None:
            latencies = dict(latencies) if latencies else {}
            latencies["rewrite"] = rewrite_latency

        token_usage_inputs = [original_query]
        if requery and requery != original_query:
            token_usage_inputs.append(requery)
        await consume_tokens_for_user(
            requesting_user, count_tokens_for_texts(*token_usage_inputs)
        )

        return {
            "retrieved_docs": results,
            "latencies": latencies,
            "original_query": original_query,
            "requery": requery or original_query,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")


# ─── Agentic endpoints ────────────────────────────────────────────────────────


async def _auto_mcp_servers(user_id: str) -> list[MCPServer]:
    """Every enabled MCP server the user may use, for auto mode.

    Same ownership clause as a named request. A server that declares user
    credentials the user has not saved (or saved before a field was added) is
    left out when the spec marks them required: the agent could only call it
    into an authentication error. Optional credentials do not block, as in the
    Toolkits panel.
    """
    mcp_docs = await MCPServer.find_all(
        filter_dict={
            "enabled": True,
            "deleted_at": None,
            "$or": [{"user_id": user_id}, {"user_id": None}],
        }
    )
    specs = {s.id: user_credentials.effective_spec(s) for s in mcp_docs}
    needs = [sid for sid, spec in specs.items() if spec is not None and spec.required]
    saved = await user_credentials.status_for(user_id=user_id, server_ids=needs)
    usable = []
    for server in mcp_docs:
        spec = specs[server.id]
        if spec is not None and spec.required:
            row = saved.get(server.id)
            if row is None or not user_credentials.is_complete(row, spec):
                continue
        usable.append(server)
    return usable


async def _prepare_agentic_request(
    request: GenerationRequest,
    requesting_user: User,
    conversation_id: Optional[str] = None,
) -> GenerationRequest:
    """Normalise collections and resolve MCP servers and skills on the request."""
    request.public_collections = normalize_public_collections_selection(
        request.public_collections,
        is_prod=IS_PROD,
    )
    request.collection_ids = request.collection_ids + request.public_collections

    # Only the private collections the user actually selected in the UI, like
    # the classic endpoints do. Appending every collection the user owns would
    # make the retrieval tool search collections nobody asked for.
    await apply_private_collections_to_request(
        request, requesting_user.id, conversation_id
    )

    # The retry path re-prepares an already prepared request, so the same ids
    # would pile up on every attempt without this.
    seen: set[str] = set()
    deduped: list[str] = []
    for collection_id in request.collection_ids:
        if collection_id in seen:
            continue
        seen.add(collection_id)
        deduped.append(collection_id)
    request.collection_ids = deduped

    logger.info(
        "Agentic effective public collections: %s", request.public_collections
    )

    try:
        filter_year = extract_year_range_from_filters(request.filters)
        if filter_year is not None:
            request.year = filter_year
    except Exception:
        request.year = None

    # Resolve MCP servers by name from MongoDB. The ownership clause is the same
    # one the MCP proxy already applies (routers/mcp_proxy.py): without it any
    # authenticated user could name another user's enabled server and have it
    # attached to their own run. user_id None means a globally managed server and
    # stays available to everybody. A soft-deleted row is left out, as in the
    # Toolkits list and the proxy: the proxy would refuse it anyway.
    if request.auto_select:
        request.mcp_server_configs = await _auto_mcp_servers(requesting_user.id)
        logger.info(
            "Auto mode: resolved %d MCP server(s): %s",
            len(request.mcp_server_configs),
            [s.name for s in request.mcp_server_configs],
        )
    elif request.public_mcp_servers:
        mcp_docs = await MCPServer.find_all(
            filter_dict={
                "name": {"$in": request.public_mcp_servers},
                "enabled": True,
                "deleted_at": None,
                "$or": [{"user_id": requesting_user.id}, {"user_id": None}],
            }
        )
        found_names = {s.name for s in mcp_docs}
        missing = set[str](request.public_mcp_servers) - found_names
        if missing:
            logger.warning("Requested MCP servers not found or disabled: %s", missing)
        request.mcp_server_configs = list(mcp_docs)
        logger.info(
            "Resolved %d MCP server(s): %s",
            len(mcp_docs),
            [s.name for s in mcp_docs],
        )

    # Same ownership rule as MCP servers. An empty list loads no Mongo skills.
    # Packaged skills are not filtered here; the loader always adds them.
    if request.auto_select:
        skill_docs = await Skill.find_all(
            filter_dict={
                "enabled": True,
                "deleted_at": None,
                "$or": [{"user_id": requesting_user.id}, {"user_id": None}],
            }
        )
        request.skill_configs = list(skill_docs)
        logger.info(
            "Auto mode: resolved %d skill(s): %s",
            len(skill_docs),
            [skill.name for skill in skill_docs],
        )
    elif request.skills:
        skill_docs = await Skill.find_all(
            filter_dict={
                "name": {"$in": request.skills},
                "enabled": True,
                "deleted_at": None,
                "$or": [{"user_id": requesting_user.id}, {"user_id": None}],
            }
        )
        found_names = {skill.name for skill in skill_docs}
        missing = set[str](request.skills) - found_names
        if missing:
            logger.warning("Requested skills not found or disabled: %s", missing)
        request.skill_configs = list(skill_docs)
        logger.info(
            "Resolved %d skill(s): %s",
            len(skill_docs),
            [skill.name for skill in skill_docs],
        )

    if request.custom_model_id:
        request.resolved_custom_model = await get_owned_custom_model(
            request.custom_model_id,
            requesting_user.id,
            action="use",
        )
        # The EVE fallback model costs EVE tokens. With the budget spent, a
        # broken key must not turn into free EVE answers.
        request.platform_fallback_allowed = (
            await check_token_budget(requesting_user) is None
        )

    return request


@router.post(
    "/conversations/{conversation_id}/generate-agentic",
    response_model=CreateMessageResponse,
    dependencies=[CHAT_RATE_LIMIT],
)
async def create_agentic_message(
    request: GenerationRequest,
    conversation_id: str,
    background_tasks: BackgroundTasks,
    requesting_user: User = Depends(get_current_user),
    bearer_token: str = Depends(get_bearer_token),
) -> CreateMessageResponse:
    """
    Create a new message using the fully agentic LangGraph pipeline.

    The agent autonomously decides when to search the knowledge base or the
    Wiley AI Gateway (via tool calls) and loops until it produces a final answer.

    ``public_mcp_servers`` controls which MCP servers are available for this
    request. Pass server names in ``request.public_mcp_servers``; only enabled
    servers found in the MCP server store are resolved and attached to the
    request as tool configs before generation starts.

    With ``auto_select`` true, every enabled MCP server and skill the user may
    use is attached instead, and ``public_mcp_servers`` and ``skills`` are
    ignored. A server whose required user credentials are not saved is left out.

    Args:
        request (GenerationRequest): Generation parameters including query, collections, and model settings.
        conversation_id (str): Target conversation identifier.
        background_tasks (BackgroundTasks): Background task runner used to schedule rollups.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        Message id, query, answer, documents, flags, and metadata.
        ``trace`` contains the agentic execution steps captured during generation.

    Raises:
        HTTPException: 404 if conversation is not found; 403 if ownership invalid; 429 ``overloaded`` past the worker's in-flight cap; 500 for server errors, and 500 ``empty_answer`` when the turn left no text and no artifact (stored as ``metadata.error``).
    """
    set_user_context(requesting_user.id)
    set_conversation_context(conversation_id)
    slot = await acquire_generation_slot_or_raise(
        "generate-agentic", slow_after=AGENTIC_TURN_DEADLINE
    )

    message = None
    # Set once the turn is saved: a later HTTPException (the empty answer) must
    # not replace the stored metadata.error.
    generation_persisted = False
    try:
        conversation = await Conversation.find_by_id(conversation_id)
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
        if conversation.user_id != requesting_user.id:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to add a message to this conversation",
            )
        await enforce_turn_budget_or_raise(requesting_user, request.custom_model_id)

        other_users_collections = await CollectionModel.find_all(
            filter_dict={
                "id": {"$in": request.public_collections},
                "user_id": {"$ne": requesting_user.id},
            }
        )
        if other_users_collections:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to use collections from other users",
            )

        request = await _prepare_agentic_request(
            request, requesting_user, conversation_id
        )
        request.mcp_proxy_bearer_token = bearer_token
        request.mcp_user_id = str(requesting_user.id)
        logger.info("Agentic collection IDs: %s", request.collection_ids)

        attachments = await resolve_message_attachments(
            request, conversation_id, requesting_user
        )

        message = await Message.create(
            conversation_id=conversation_id,
            input=request.query,
            output="",
            documents=[],
            use_rag=False,
            request_input=request,
            metadata={"pipeline": "agentic"},
            attachments=attachments,
        )
        set_message_context(message.id)

        (
            answer,
            documents,
            use_rag,
            latencies,
            prompts,
            trace_entries,
            artifact_ids,
        ) = await generate_answer_agentic(
            request,
            user_id=requesting_user.id,
            conversation_id=conversation_id,
            message_id=message.id,
        )
        empty_answer = is_empty_answer(answer, artifact_ids)
        if empty_answer:
            answer = ""

        message.output = answer
        message.documents = documents
        message.use_rag = use_rag
        message.trace = trace_entries if trace_entries else None
        message.artifact_ids = artifact_ids if artifact_ids else None
        # Same trace as the invoke_agent span generate_answer_agentic opened.
        message.trace_id = current_trace_id()
        existing_metadata = dict(getattr(message, "metadata", {}) or {})
        # Same lift as the retry branches: metadata.endpoint is the contract
        # location, prompts is only the transport out of the generator.
        endpoint = prompts.pop("endpoint", None) if isinstance(prompts, dict) else None
        notices = prompts.pop("notices", None) if isinstance(prompts, dict) else None
        existing_metadata.update({"latencies": latencies, "prompts": prompts})
        if endpoint:
            existing_metadata["endpoint"] = endpoint
            existing_metadata["generated_model_name"] = resolve_generated_model_name(
                endpoint
            )
        if empty_answer:
            # Same marker as the stream: the turn ended with nothing to show.
            existing_metadata["error"] = build_empty_answer_payload()
        message.metadata = existing_metadata
        await message.save()
        generation_persisted = True
        await consume_tokens_for_user(
            requesting_user, count_tokens_for_texts(request.query, answer)
        )
        if empty_answer:
            # Persisted above; an API client must not read it as a success.
            raise _empty_answer_http_error()

        if not _agent_summarizes(prompts):
            background_tasks.add_task(maybe_rollup_and_trim_history, conversation_id)

        return {
            "id": message.id,
            "query": request.query,
            "answer": answer,
            "documents": documents,
            "use_rag": use_rag,
            "conversation_id": conversation_id,
            "collection_ids": request.collection_ids,
            "trace": trace_entries if trace_entries else None,
            "metadata": {"latencies": latencies},
            **({"notices": notices} if notices else {}),
        }
    except HTTPException as http_exc:
        if message and not generation_persisted:
            try:
                existing_metadata = dict(getattr(message, "metadata", {}) or {})
                existing_metadata["error"] = build_error_payload(http_exc)
                message.metadata = existing_metadata
                await message.save()
            except Exception:
                pass
        raise
    except Exception as e:
        if message:
            try:
                existing_metadata = dict(getattr(message, "metadata", {}) or {})
                existing_metadata["error"] = build_error_payload(e)
                message.metadata = existing_metadata
                await message.save()
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")
    finally:
        slot.release()


@router.post(
    "/conversations/{conversation_id}/stream-generate-agentic",
    response_class=StreamingResponse,
    dependencies=[CHAT_RATE_LIMIT],
)
async def create_agentic_message_stream(
    request: GenerationRequest,
    conversation_id: str,
    background_tasks: BackgroundTasks,
    requesting_user: User = Depends(get_current_user),
    bearer_token: str = Depends(get_bearer_token),
) -> StreamingResponse:
    """
    Create a new message using the agentic pipeline and stream the result via SSE.

    ``public_mcp_servers`` controls which MCP servers are available for this
    request. Pass server names in ``request.public_mcp_servers``; only enabled
    servers found in the MCP server store are resolved and attached to the
    request as tool configs before streaming generation starts.

    With ``auto_select`` true, every enabled MCP server and skill the user may
    use is attached instead, and ``public_mcp_servers`` and ``skills`` are
    ignored. A server whose required user credentials are not saved is left out.

    Streams structured events:
    - ``tool_call``   — agent is searching (with the query used)
    - ``tool_result`` — tool returned a preview
    - ``token``       — LLM final-answer token
    - ``final``       — complete answer + latencies
    - ``stopped``     — generation cancelled by client
    - ``error``       — unhandled exception

    Args:
        request (GenerationRequest): Generation parameters including query, collections, and model settings.
        conversation_id (str): Target conversation identifier.
        background_tasks (BackgroundTasks): Background task runner used to schedule rollups.
        requesting_user (User): Authenticated user injected by dependency.

    Returns:
        SSE stream for the agentic generation lifecycle.
        The ``final`` event includes ``trace`` with the agentic execution steps captured during generation.

    Raises:
        HTTPException: 404 if conversation is not found; 403 if ownership invalid; 429 ``overloaded`` past the worker's in-flight cap; 500 for server errors.
    """
    set_user_context(requesting_user.id)
    set_conversation_context(conversation_id)
    # Same hand-off as create_message_stream: the generation task holds it.
    slot = await acquire_generation_slot_or_raise(
        "stream-generate-agentic", slow_after=AGENTIC_TURN_DEADLINE
    )
    gen_task = None

    message = None
    try:
        conversation = await Conversation.find_by_id(conversation_id)
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
        if conversation.user_id != requesting_user.id:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to add a message to this conversation",
            )
        await enforce_turn_budget_or_raise(requesting_user, request.custom_model_id)

        other_users_collections = await CollectionModel.find_all(
            filter_dict={
                "id": {"$in": request.public_collections},
                "user_id": {"$ne": requesting_user.id},
            }
        )
        if other_users_collections:
            raise HTTPException(
                status_code=403,
                detail="You are not allowed to use collections from other users",
            )

        request = await _prepare_agentic_request(
            request, requesting_user, conversation_id
        )
        request.mcp_proxy_bearer_token = bearer_token
        request.mcp_user_id = str(requesting_user.id)
        logger.info("Agentic stream collection IDs: %s", request.collection_ids)

        attachments = await resolve_message_attachments(
            request, conversation_id, requesting_user
        )

        message = await Message.create(
            conversation_id=conversation_id,
            input=request.query,
            output="",
            documents=[],
            use_rag=False,
            request_input=request,
            metadata={"pipeline": "agentic"},
            attachments=attachments,
        )
        set_message_context(message.id)

        cancel_mgr = get_cancel_manager()
        cancel_event = cancel_mgr.create(message.id)
        cancel_mgr.link_conversation(conversation_id, message.id)
        subscriber_ready = asyncio.Event()
        # Cuts the turn at AGENTIC_TURN_DEADLINE. AGENTIC_TIMEOUT only bounds
        # the wait for the next answer token, and restarts on each tool step.
        gen_task = asyncio.create_task(
            run_agentic_generation_to_bus(
                request=request,
                conversation_id=conversation_id,
                message_id=message.id,
                user_id=requesting_user.id,
                background_tasks=background_tasks,
                cancel_event=cancel_event,
                subscriber_ready=subscriber_ready,
                deadline_seconds=AGENTIC_TURN_DEADLINE,
            )
        )
        slot.release_when_done(gen_task)
        cancel_mgr.set_task(message.id, gen_task)
        finish_turn_if_cancelled_unstarted(
            gen_task, conversation_id, message.id, cancel_event
        )

        bus = get_stream_bus()

        async def _gen():
            try:
                if message.output:
                    yield f"data: {json.dumps({'type': 'partial', 'content': message.output})}\n\n"
            except Exception:
                pass
            # Nothing after the terminal event is forwarded (a Stop landing
            # during the clean-up), but the stream stays open until the runner
            # closes the bus after the token charge, so a client that refreshes
            # its usage when the stream ends reads the charged value.
            async with contextlib.aclosing(
                bus.subscribe(message.id, ready=subscriber_ready)
            ) as events:
                finished = False
                async for data in events:
                    if finished:
                        continue
                    yield data
                    finished = is_terminal_event(data)

        response = StreamingResponse(
            with_sse_keepalive(_gen()), media_type="text/event-stream"
        )
        response.headers["Cache-Control"] = "no-cache"
        response.headers["Connection"] = "keep-alive"
        response.headers["X-Accel-Buffering"] = "no"
        return response

    except HTTPException as http_exc:
        if message:
            error_logger = get_error_logger()
            await error_logger.log_error_sync(
                error=http_exc,
                source="router",
                kind="error_handler",
                description="HTTPException in create_agentic_message_stream",
                error_type=type(http_exc).__name__,
            )
        raise http_exc
    except Exception as e:
        if message:
            error_logger = get_error_logger()
            await error_logger.log_error_sync(
                error=e,
                source="router",
                kind="error_handler",
                description="Exception in create_agentic_message_stream",
                error_type=type(e).__name__,
            )
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")
    finally:
        if gen_task is None:
            slot.release()
