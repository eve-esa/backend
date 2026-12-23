"""Endpoint to generate an answer using a language model and vector store."""

import asyncio
import contextlib
import json
import logging
import re
import time
from typing import Any, Dict, List, Mapping, Optional

from bson import ObjectId
from fastapi import BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from src.config import (
    EVE_JSC_MODEL_NAME,
    JSC_LARGE_MODEL_NAME,
    FALLBACK_MODEL_NAME,
    MAIN_MODEL_NAME,
    SATCOM_LARGE_MODEL_NAME,
    SATCOM_SMALL_MODEL_NAME,
    SCRAPING_DOG_API_KEY,
    WILEY_MCP_TIMEOUT_S,
)
from src.constants import (
    DEFAULT_MAX_NEW_TOKENS,
    MCP_MAX_TOP_N,
    POLICY_PROMPT,
    SCRAPING_DOG_ALL_URLS,
)
from src.core.llm_health import is_endpoint_failure
from src.core.llm_manager import (
    LLMManager,
    LLMType,
    canonical_llm_type,
    endpoint_timeout,
)
from src.core.vector_store_manager import VectorStoreManager
from src.database.models.conversation import Conversation
from src.database.models.message import Message
from src.database.models.user import User
from src.observability.context import (
    add_span_event,
    agent_span,
    child_span,
    context_without_stop,
    log_turn_latencies,
    mark_error,
    mark_turn_stopped,
    set_llm_attributes,
    span_trace_id,
)
from src.schemas.generation_request import GenerationRequest
from src.services.cancel_manager import get_cancel_manager
from src.services.checkpoint_retention import build_mongo_checkpointer
from src.services.custom_model_service import (
    build_custom_model_llm_for_user,
    custom_model_id_from_messages,
)
from src.services.mcp_client_service import MultiServerMCPClientService
from src.services.rerank import rerank_candidates
from src.services.stream_bus import get_stream_bus
from src.services.token_rate_limiter import (
    consume_tokens_for_user,
    count_tokens_for_texts,
)
from src.utils.error_logger import (
    Component,
    PipelineStage,
    get_error_logger,
)
from src.services.image_catalog import append_image_context, rewrite_catalog_image_urls
from src.utils.helpers import (
    build_context,
    build_conversation_context,
    extract_document_data,
    extract_documents_from_retrieval_payload,
    extract_year_bounds_from_filters,
    get_mongodb_uri,
    tiktoken_counter,
)
from src.utils.scraping_dog_crawler import ScrapingDogCrawler
from src.utils.template_loader import get_template
from src.services.llm_usage import llm_purpose

logger = logging.getLogger(__name__)

# Shared LLMManager instance for this module
_shared_llm_manager: Optional[LLMManager] = None


def get_shared_llm_manager() -> LLMManager:
    """Return a process-wide shared LLMManager instance."""
    global _shared_llm_manager
    if _shared_llm_manager is None:
        _shared_llm_manager = LLMManager()
    return _shared_llm_manager


# No direct OpenAI client usage; we use Runpod-backed ChatOpenAI via LLMManager


class ShouldUseRagDecision(BaseModel):
    """Schema for deciding whether to use RAG."""

    use_rag: bool = Field(
        description="True if the query should use RAG; False for casual/generic queries."
    )
    reason: str = Field(description="Brief justification for the decision.")
    requery: str = Field(
        description="The rewritten/refined query string based on the last query and conversation history. This should be a clear, concise query string suitable for retrieval/search, NOT the word 'RAG' or any other value. Follow the rewriting rules provided in the prompt to create an optimized search query."
    )


class PolicyCheck(BaseModel):
    violation: bool = Field(
        description="True if the input violates policies otherwise False"
    )
    reason: str = Field(description="Reason for the violation")


def _extract_final_assistant_content(messages_out: Any) -> Optional[str]:
    """Extract the last assistant response content from LangGraph/LC messages."""
    content: Optional[str] = None
    try:
        if isinstance(messages_out, list):
            # Prefer LangChain AIMessage instances
            if AIMessage:
                for msg in reversed(messages_out):
                    try:
                        if isinstance(msg, AIMessage):
                            content = getattr(msg, "content", None)
                            if content:
                                break
                    except Exception:
                        continue
            # Fallback for dict-style messages
            if not content:
                for msg in reversed(messages_out):
                    if isinstance(msg, dict) and msg.get("role") in (
                        "assistant",
                        "ai",
                    ):
                        content = msg.get("content")
                        if content:
                            break
        elif hasattr(messages_out, "content"):
            content = getattr(messages_out, "content", None)
    except Exception:
        content = None
    return content


def _filter_null_values(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively filter out null values from a dictionary.
    Returns a new dictionary with only non-null values.
    """
    if not isinstance(data, dict):
        return data
    result = {}
    for key, value in data.items():
        if value is None:
            continue
        if isinstance(value, dict):
            filtered = _filter_null_values(value)
            if filtered:
                result[key] = filtered
        else:
            result[key] = value
    return result


_TIMEOUT_ERROR_NAMES = {
    "NodeTimeoutError",
    "TimeoutError",
    "APITimeoutError",
    "ReadTimeout",
    "ConnectTimeout",
    "TimeoutException",
}


def build_error_payload(exc: BaseException) -> Dict[str, Any]:
    """Shape an exception for Message.metadata.error and the SSE error event.

    ``code`` is what the frontend keys its copy on: "timeout" almost always
    means a serverless cold start (retry succeeds once the endpoint is warm),
    "empty_answer" a generation that finished with nothing, anything else a
    generic upstream failure. ``message`` is developer-facing diagnostics; user
    copy derives from ``code`` only. "turn_deadline" is the whole turn cut at its
    deadline, which says nothing about the model being cold. ``limit_s``, when
    the exception knows its limit, lets the client name it ("30 minutes").
    Contract: docs/api/generation-errors.md.
    """
    mro_names = {c.__name__ for c in type(exc).__mro__}
    if isinstance(exc, GenerationDeadlineExceeded):
        code = "turn_deadline"
    elif isinstance(exc, TimeoutError) or (mro_names & _TIMEOUT_ERROR_NAMES):
        code = "timeout"
    else:
        code = "upstream_error"
    payload: Dict[str, Any] = {
        "code": code,
        "type": type(exc).__name__,
        "message": str(exc)[:500],
    }
    limit_s = getattr(exc, "limit_s", None)
    if isinstance(limit_s, (int, float)) and not isinstance(limit_s, bool) and limit_s > 0:
        payload["limit_s"] = limit_s
    return payload


def error_event(error_info: Mapping[str, Any]) -> str:
    """The SSE ``error`` frame for *error_info*: code, message and, when known, limit_s."""
    event: Dict[str, Any] = {
        "type": "error",
        "code": error_info["code"],
        "message": error_info["message"],
    }
    if "limit_s" in error_info:
        event["limit_s"] = error_info["limit_s"]
    return f"data: {json.dumps(event)}\n\n"


class EmptyAnswer(Exception):
    """A generation that finished without an error and with nothing to show.

    Never raised: recorded on the answer's root span, so the trace reads as the
    failure the user sees.
    """


def build_empty_answer_payload() -> Dict[str, Any]:
    """Marker for a generation that completed without producing an answer."""
    return {
        "code": "empty_answer",
        "type": EmptyAnswer.__name__,
        "message": "The model returned an empty answer",
    }


def is_empty_answer(
    answer: Optional[str], artifact_ids: Optional[List[str]] = None
) -> bool:
    """True when an agentic turn leaves the user nothing: no visible text, no artifact.

    Whitespace is not an answer. An artifact is: a tool that saved a file or an
    image answered even when the model wrote no text.
    """
    return not (answer or "").strip() and not artifact_ids


def build_endpoint_metadata(
    *,
    requested: Optional[str],
    chain: List[str],
    answered: Optional[str],
    attempts: Optional[List[Dict[str, str]]] = None,
    circuit_open: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Shape Message.metadata.endpoint: which endpoint answered, and at what cost.

    ``requested`` is stored canonicalised, so a legacy "runpod" reads as "main"
    and ``substituted`` stays a plain comparison. ``substituted`` is only true
    when the request named an endpoint and a different one answered: an
    unnamed request has nothing to be substituted for. Contract:
    docs/api/generation-errors.md.
    """
    canonical_requested = canonical_llm_type(requested)
    return {
        "requested": canonical_requested,
        "chain": list(chain),
        "answered": answered,
        "attempts": attempts or [],
        "circuit_open": circuit_open or [],
        "substituted": bool(
            canonical_requested and answered and answered != canonical_requested
        ),
    }


def endpoint_answered_by(
    endpoint: Optional[Dict[str, Any]], answered: str
) -> Optional[Dict[str, Any]]:
    """Re-point an endpoint payload at the endpoint that actually answered."""
    if not endpoint:
        return endpoint
    return build_endpoint_metadata(
        requested=endpoint.get("requested"),
        chain=endpoint.get("chain") or [],
        answered=answered,
        attempts=endpoint.get("attempts"),
        circuit_open=endpoint.get("circuit_open"),
    )


def resolve_generated_model_name(endpoint: Optional[Dict[str, Any]]) -> Optional[str]:
    """Model name of the endpoint that answered, for metadata.generated_model_name."""
    answered = (endpoint or {}).get("answered")
    return _resolve_model_name_for_llm_type(answered) if answered else None


async def persist_message_state(
    message_id: str,
    *,
    output: Optional[str] = None,
    documents: Optional[List[Any]] = None,
    use_rag: Optional[bool] = None,
    latencies: Optional[Dict[str, Any]] = None,
    prompts: Optional[Dict[str, Any]] = None,
    retrieved_docs: Optional[List[Any]] = None,
    generated_model_name: Optional[str] = None,
    stopped: Optional[bool] = None,
    error: Optional[Dict[str, Any]] = None,
    trace: Optional[List[Dict[str, Any]]] = None,
    artifact_ids: Optional[List[str]] = None,
    endpoint: Optional[Dict[str, Any]] = None,
    trace_id: Optional[str] = None,
    clear_error: bool = False,
    citations: Optional[List[Dict[str, Any]]] = None,
    sources_retrieved: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """
    Best-effort persistence helper for Message state.
    - Merges metadata fields (latencies, prompts, retrieved_docs, generated_model_name, endpoint, error) without clobbering others.
    - Updates output/documents/use_rag if provided.
    - Sets Message.stopped if provided.
    - Filters out null values from error dictionaries before saving.
    - Sets Message.trace (agentic execution trace) if provided.
    - Sets Message.artifact_ids (MCP-produced artifacts from this run) if provided.
    - Sets Message.trace_id (OpenTelemetry trace of this run) if provided.
    - Drops metadata.error when clear_error is set and no new error is given.
    - Sets metadata.citations and metadata.sources_retrieved (inline citations,
      FEATURE_INLINE_CITATIONS) if provided, each replaced whole.
    """
    if stopped:
        # The answer's root span reads it: a stopped turn, not a failed one.
        mark_turn_stopped()
    log_turn_latencies(message_id, latencies, documents, stopped)
    try:
        # On the primary: this reads then replaces the whole document, often
        # right after Message.create, and a lagging secondary would return
        # nothing (write lost) or a stale copy (newer fields overwritten).
        message = await Message.find_by_id_on_primary(message_id)
        if message is None:
            return
        if stopped is not None:
            message.stopped = bool(stopped)
        if output is not None:
            message.output = rewrite_catalog_image_urls(output)
        if documents is not None:
            message.documents = [extract_document_data(d) for d in documents]
        if use_rag is not None:
            message.use_rag = bool(use_rag)
        if trace is not None:
            message.trace = trace
        if artifact_ids is not None:
            message.artifact_ids = artifact_ids
        if trace_id is not None:
            message.trace_id = trace_id
        existing_metadata = dict(getattr(message, "metadata", {}) or {})
        if latencies is not None:
            existing_metadata["latencies"] = latencies
        if prompts is not None:
            existing_metadata["prompts"] = prompts
        if retrieved_docs is not None:
            existing_metadata["retrieved_docs"] = retrieved_docs
        if generated_model_name is not None:
            existing_metadata["generated_model_name"] = generated_model_name
        if endpoint is not None:
            existing_metadata["endpoint"] = endpoint
        if citations is not None:
            existing_metadata["citations"] = citations
        if sources_retrieved is not None:
            existing_metadata["sources_retrieved"] = sources_retrieved
        if error is not None:
            filtered_error = _filter_null_values(error)
            if filtered_error:
                # Replace, never merge: build_error_payload always emits the
                # full shape, merging would keep stale keys from earlier
                # failures, and legacy documents store a plain string here
                # that a dict merge would crash on.
                existing_metadata["error"] = filtered_error
        elif clear_error:
            # The same message can be written by an overlapping retry, so a
            # successful answer must not inherit that run's failure marker.
            existing_metadata.pop("error", None)
        if stopped:
            reason = _stop_reason(message_id)
            if reason:
                existing_metadata["stop_reason"] = reason
            else:
                existing_metadata.pop("stop_reason", None)
        message.metadata = existing_metadata
        await message.save()
    except Exception as e:
        logger.error(f"Failed to persist message state: {e}")
        return


def _resolve_model_name_for_llm_type(llm_type: str) -> Optional[str]:
    """Resolve configured model name for a canonical llm_type."""
    if llm_type == LLMType.Main.value:
        return MAIN_MODEL_NAME
    if llm_type == LLMType.Fallback.value:
        return FALLBACK_MODEL_NAME
    if llm_type == LLMType.Satcom_Small.value:
        return SATCOM_SMALL_MODEL_NAME
    if llm_type == LLMType.Satcom_Large.value:
        return SATCOM_LARGE_MODEL_NAME
    if llm_type == LLMType.Eve_Jsc.value:
        return EVE_JSC_MODEL_NAME
    if llm_type == LLMType.Jsc_Large.value:
        return JSC_LARGE_MODEL_NAME or None
    return None


# LangGraph / LangGraph MongoDB checkpointer (optional dependency)
# We use short-term memory per conversation via a thread_id equal to the conversation_id.
# A turn without a conversation runs on the stateless graph: no thread, no checkpoint.
_langgraph_available = False
try:
    from langchain_core.messages import (
        AIMessage,
        HumanMessage,
        SystemMessage,
        trim_messages,
    )
    from langgraph.checkpoint.mongodb import MongoDBSaver
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.graph.message import add_messages

    _langgraph_available = True
except Exception:
    # If not installed in the environment, we will fall back to non-memory generation.
    pass

# LangChain message classes for compatibility
try:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
except Exception:
    HumanMessage = None
    SystemMessage = None
    AIMessage = None


# Unified message factory to avoid branching at call sites
def _make_message(role: str, content: str) -> Any:
    """Create a message compatible with LangChain if available, else dict style."""
    try:
        if role == "system" and SystemMessage:
            return SystemMessage(content=content)
        if role == "user" and HumanMessage:
            return HumanMessage(content=content)
        if role == "assistant" and AIMessage:
            return AIMessage(content=content)
    except Exception:
        pass
    return {"role": role, "content": content}


# --- System prompt resolution (default vs. satcom) ---
try:
    _DEFAULT_SYSTEM_PROMPT: Optional[str] = get_template(
        "system_prompt", filename="system.yaml"
    )
except Exception:
    _DEFAULT_SYSTEM_PROMPT = None


def _resolve_system_prompt(llm_type: Optional[str]) -> Optional[str]:
    """Return the appropriate system prompt for the given llm_type.

    Uses satcom-specific system prompt when llm_type is satcom,
    otherwise falls back to the default system prompt loaded above.
    """
    try:
        if llm_type in (LLMType.Satcom_Small.value, LLMType.Satcom_Large.value):
            return get_template("system_prompt", filename="satcom/system.yaml")
    except Exception:
        # Fallback to default if satcom template is missing or fails to load
        pass
    return _DEFAULT_SYSTEM_PROMPT


# --- Lazy singletons for compiled LangGraph and checkpointers ---
_compiled_graph = None  # Mongo-backed compiled graph
_compiled_graph_mode = None  # "mongo" or "memory"
_mongo_checkpointer_cm = None  # context manager kept open for process lifetime
_mongo_checkpointer = None  # active MongoDBSaver instance
_inmemory_compiled_graph = None  # Fallback compiled graph using InMemorySaver
_stateless_compiled_graph = None  # Same graph without a checkpointer
_graph_init_lock = asyncio.Lock()


async def _get_or_create_compiled_graph():
    """Lazily compile LangGraph once and reuse across calls.

    Tries MongoDB checkpointer first and keeps it open for the process lifetime.
    Falls back to a single in-memory compiled graph if Mongo is unavailable.
    Returns a tuple: (graph, mode) where mode in {"mongo", "memory"}.
    """
    global _compiled_graph, _compiled_graph_mode
    global _mongo_checkpointer_cm, _mongo_checkpointer
    global _inmemory_compiled_graph, _stateless_compiled_graph

    if not _langgraph_available:
        return None, None

    async with _graph_init_lock:
        # If already compiled, reuse it.
        if _compiled_graph is not None and _compiled_graph_mode == "mongo":
            return _compiled_graph, _compiled_graph_mode
        if _inmemory_compiled_graph is not None and _compiled_graph_mode == "memory":
            return _inmemory_compiled_graph, _compiled_graph_mode

        # Define a custom state so we can carry sampling params alongside messages
        class GenerationState(MessagesState):
            temperature: Optional[float]
            max_tokens: Optional[int]
            conversation_summary: Optional[str]
            is_streaming: Optional[bool]
            llm_type: Optional[str]

        async def call_model(state: GenerationState):
            # Get conversation summary and all messages
            conversation_summary = state.get("conversation_summary")
            all_messages = state["messages"]

            available_tokens = DEFAULT_MAX_NEW_TOKENS

            system_prompt = _resolve_system_prompt(state.get("llm_type"))
            if system_prompt:
                all_messages = [_make_message("system", system_prompt)] + all_messages

            if conversation_summary:
                summary_context = f"""Previous conversation summary: {conversation_summary}

Please continue the conversation using this summary as context for understanding the conversation history."""
                all_messages = [_make_message("user", summary_context)] + all_messages

            context_messages = trim_messages(
                all_messages,
                max_tokens=available_tokens,
                strategy="last",
                token_counter=tiktoken_counter,
                include_system=False,
                start_on="human",
                end_on=("human", "tool"),
            )
            bind_kwargs = {
                # "max_tokens": MODEL_CONTEXT_SIZE - tiktoken_counter(context_messages)
            }
            try:
                temperature_val = state.get("temperature")
                bind_kwargs["temperature"] = temperature_val
            except Exception:
                pass

            # Optimize for streaming performance
            try:
                is_streaming = state.get("is_streaming")
                if is_streaming:
                    bind_kwargs.update(
                        {
                            "stream": True,  # Enable streaming
                        }
                    )
            except Exception:
                pass

            logger.info(f"bind_kwargs: {bind_kwargs}")
            llm_manager = get_shared_llm_manager()
            # The candidate's own client, never a silent substitute: inside a
            # rate limit window the JSC client refuses, and the caller's chain
            # walk moves to the fallback and records it.
            llm = llm_manager.client_for_candidate(
                state.get("llm_type") or llm_manager.resolve_chain(None)[0]
            )
            bound_llm = llm.bind(**bind_kwargs)

            final_messages = context_messages
            system_prompt = _resolve_system_prompt(state.get("llm_type"))
            if system_prompt:
                final_messages = [_make_message("system", system_prompt)] + list(
                    context_messages
                )

            response = await bound_llm.ainvoke(final_messages)
            return {"messages": [response]}

        builder = StateGraph(GenerationState)
        builder.add_node(call_model)
        builder.add_edge(START, "call_model")
        # In memory only, no I/O: for turns that must remember nothing.
        _stateless_compiled_graph = builder.compile()

        # Try Mongo-backed checkpointer first, keep it open
        try:
            from pymongo import MongoClient

            uri = get_mongodb_uri()
            client = MongoClient(uri)
            # Off the event loop: a TTL index build can take a while.
            checkpointer = await asyncio.to_thread(build_mongo_checkpointer, client)
            graph = builder.compile(checkpointer=checkpointer)

            _mongo_checkpointer_cm = None
            _mongo_checkpointer = checkpointer
            _compiled_graph = graph
            _compiled_graph_mode = "mongo"
            return graph, "mongo"
        except Exception:
            # Fall back to a single shared in-memory saver (persists within process)
            try:
                from langgraph.checkpoint.memory import InMemorySaver

                if _inmemory_compiled_graph is None:
                    _inmemory_compiled_graph = builder.compile(
                        checkpointer=InMemorySaver()
                    )
                _compiled_graph_mode = "memory"
                return _inmemory_compiled_graph, "memory"
            except Exception:
                # As a last resort, no graph
                return None, None


async def _get_or_create_stateless_graph():
    """The generation graph without a checkpointer, for a turn with no conversation.

    No conversation, no thread: the turn runs without a checkpointer and stores
    nothing in ``checkpointing_db``.
    """
    if _stateless_compiled_graph is None:
        await _get_or_create_compiled_graph()
    return _stateless_compiled_graph


# How many prior messages the agent instruction prefix includes.
# A new turn skips the in-progress row. Hallucination passes that row as before_message.
_CONVERSATION_HISTORY_WINDOW = 1


def _history_before_message_filter(
    conversation_id: str, before_message: Any
) -> Dict[str, Any]:
    """Messages strictly before ``before_message``, in conversation order.

    Same timestamp: the smaller Mongo id is earlier. Missing id falls back to
    a strict timestamp comparison.
    """
    from bson import ObjectId

    timestamp = getattr(before_message, "timestamp", None)
    message_id = getattr(before_message, "id", None)
    if timestamp is None:
        filt: Dict[str, Any] = {"conversation_id": conversation_id}
        if message_id:
            filt["_id"] = {"$ne": ObjectId(message_id)}
        return filt
    earlier_than_timestamp = {"timestamp": {"$lt": timestamp}}
    if not message_id:
        return {"conversation_id": conversation_id, **earlier_than_timestamp}
    return {
        "conversation_id": conversation_id,
        "$or": [
            earlier_than_timestamp,
            {"timestamp": timestamp, "_id": {"$lt": ObjectId(message_id)}},
        ],
    }


async def _get_conversation_history_from_db(
    conversation_id: str,
    *,
    before_message: Optional[Any] = None,
) -> tuple[List[Any], Optional[str]]:
    """Get conversation history and summary from database for fallback when LangGraph is not available.

    ``before_message`` is the turn being judged. The window is then the prior
    messages only, so a check on an older turn does not pick up later ones.
    Generation leaves it unset and skips the newest row, which is the turn
    in progress.
    """
    try:
        summary = None
        try:
            conversation = await Conversation.find_by_id(conversation_id)
            if conversation and getattr(conversation, "summary", None):
                summary = conversation.summary
        except Exception:
            summary = None

        if before_message is not None:
            messages = await Message.find_all(
                filter_dict=_history_before_message_filter(
                    conversation_id, before_message
                ),
                sort=[("timestamp", -1)],
                limit=_CONVERSATION_HISTORY_WINDOW,
            )
        else:
            messages = await Message.find_all(
                filter_dict={"conversation_id": conversation_id},
                sort=[("timestamp", -1)],
                limit=_CONVERSATION_HISTORY_WINDOW,
                skip=1,
            )
        # Convert to LangChain-compatible message format
        history = []
        for msg in messages:
            if getattr(msg, "input", None):
                history.append(_make_message("user", msg.input))
            if getattr(msg, "output", None):
                history.append(_make_message("assistant", msg.output))

        return history, summary
    except Exception as e:
        logger.warning(f"Failed to get conversation history from database: {e}")
        return [], None


def _extract_result_text_for_dedup(item: Any) -> str:
    """Extract a normalized text key from heterogeneous result items for deduplication.

    Supports objects with `.payload`, plain dicts with `text`/`page_content`/`content`,
    and falls back to common attributes. Returns a whitespace-collapsed string.
    """
    try:
        # Dict-shaped item
        if isinstance(item, dict):
            value = item.get("text") or item.get("page_content") or item.get("content")
            if not value:
                payload = item.get("payload") or {}
                if isinstance(payload, dict):
                    value = (
                        payload.get("page_content")
                        or payload.get("text")
                        or payload.get("content")
                        or (payload.get("metadata") or {}).get("page_content")
                    )
            if value:
                return " ".join(str(value).strip())

        # Object with `.payload`
        payload = getattr(item, "payload", None)
        if isinstance(payload, dict):
            value = (
                payload.get("page_content")
                or payload.get("text")
                or payload.get("content")
                or (payload.get("metadata") or {}).get("page_content")
            )
            if value:
                return " ".join(str(value).strip())

        # Common attributes as a fallback
        for attr in ("text", "page_content", "content", "document"):
            v = getattr(item, attr, None)
            if v:
                return " ".join(str(v).strip())
    except Exception:
        pass
    return ""


def _deduplicate_results(items: List[Any]) -> List[Any]:
    """Remove duplicate items by comparing their extracted text content key.

    Two items are considered duplicates if their extracted content (from
    `text`, `payload.page_content`, `page_content`, or `content`) matches
    after trimming and collapsing whitespace (case-sensitive by default).
    """
    seen: set[str] = set()
    deduped: List[Any] = []
    for it in items:
        key = _extract_result_text_for_dedup(it)
        # Keep at most one empty-key item
        if key in seen:
            continue
        seen.add(key)
        deduped.append(it)
    return deduped


def _select_top_k_unique_results(
    formatted_results: List[Dict[str, Any]],
    reranked: List[Dict[str, Any]],
    top_k: int,
) -> List[Dict[str, Any]]:
    """Select up to ``top_k`` unique results while preserving reranker order."""
    ranked_results = [formatted_results[item["index"]] for item in reranked]
    return _deduplicate_results(ranked_results)[:top_k]


# Wiley search_wiley_fulltext can express a publication-year window and nothing else.
# start_year / end_year are the tool arguments for a ``year`` condition.
_WILEY_SUPPORTED_FILTER_KEYS = frozenset({"year"})


def wiley_supports_all_filters(filters: Any) -> bool:
    """True when Wiley search_wiley_fulltext can apply every requested filter.

    A missing or empty filter is supported. Any clause Wiley cannot express,
    including a ``must`` key other than ``year``, means the search must be
    skipped so Wiley does not return documents that ignore that filter.
    """
    try:
        if not isinstance(filters, dict) or not filters:
            return True
        for top_key, value in filters.items():
            if top_key != "must" and value:
                return False
        conditions = filters.get("must") or []
        if not isinstance(conditions, list):
            return False
        for cond in conditions:
            if not isinstance(cond, dict):
                return False
            if cond.get("key") not in _WILEY_SUPPORTED_FILTER_KEYS:
                return False
        return True
    except Exception:
        return False


# Wiley Scholar Gateway v2: one full-text search tool on the config.yaml server.
WILEY_MCP_SERVER_NAME = "eve-mcp-demo"
WILEY_SEARCH_TOOL = "search_wiley_fulltext"


def _failed_wiley_envelope(content_items: List[Any]) -> Optional[Dict[str, Any]]:
    """The v2 envelope of a content item that says ``success: false``, if any."""
    for item in content_items or []:
        text = item.get("text") if isinstance(item, dict) else item
        if isinstance(text, str):
            try:
                text = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                continue
        if isinstance(text, dict) and text.get("success") is False:
            return text
    return None


def _parse_wiley_text(text: Any) -> Any:
    """The parsed JSON of a text item, the item itself when it is not a string,
    or None for a string that is not JSON."""
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def _is_wiley_envelope(parsed: Any) -> bool:
    """A Scholar Gateway v2 envelope: a ``results`` list, or ``success: true``
    (a zero-hit search may carry ``results`` as null or omit it)."""
    return isinstance(parsed, dict) and (
        isinstance(parsed.get("results"), list) or parsed.get("success") is True
    )


def _split_wiley_text_items(
    content_items: List[Any],
) -> tuple[List[Any], List[Optional[str]], bool]:
    """Split content items into those to read and the non-envelope texts.

    A valid Scholar Gateway v2 answer is a JSON envelope (``_is_wiley_envelope``).
    A text item that is not one (a plain string such as ``ACCESS_DENIED: ...``,
    which arrives with HTTP 200 and no error flag, or JSON without ``results``)
    is never a document. Returns the items to keep (envelopes that carry a
    results list and non-text items), the rejected texts, and whether any
    envelope was seen. A rejected JSON or dict item is reported as None: it may
    echo the user's query, so its text never reaches a log or an error row.
    """
    kept: List[Any] = []
    rejected: List[Optional[str]] = []
    has_envelope = False
    for item in content_items or []:
        if isinstance(item, dict):
            if "text" not in item:
                kept.append(item)
                continue
            text = item["text"]
        else:
            text = item
        parsed = _parse_wiley_text(text)
        if _is_wiley_envelope(parsed):
            has_envelope = True
            # A zero-hit envelope without a results list carries no document;
            # handing it to the extractor would turn the envelope into one.
            if isinstance(parsed.get("results"), list):
                kept.append(item)
            continue
        rejected.append(text if isinstance(text, str) and parsed is None else None)
    return kept, rejected, has_envelope


_WILEY_AUTH_ERROR_RE = re.compile(
    r"\b401\b|\bunauthori[sz]ed\b|ACCESS_DENIED", re.IGNORECASE
)


def _raise_if_turn_cancelled(cancel_event: Optional[asyncio.Event]) -> None:
    """Raise CancelledError when the turn was stopped or the task is cancelling."""
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError()
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError()


async def get_mcp_context(
    request: GenerationRequest,
    cancel_event: Optional[asyncio.Event] = None,
) -> tuple[list, Dict[str, Optional[float]]]:
    """Call MCP semantic search and return (results, latencies)."""
    error_logger = get_error_logger()
    mcp_client = MultiServerMCPClientService.get_shared()

    if not wiley_supports_all_filters(getattr(request, "filters", None)):
        return (
            [],
            {
                "mcp_retrieval_latency": None,
                "mcp_docs_reranking_latency": None,
            },
        )

    # Early cancellation check
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError()

    # Build tool arguments (Scholar Gateway v2 has no score threshold)
    args: Dict[str, Any] = {
        "query": request.query,
        "topN": min(MCP_MAX_TOP_N, request.k * 2),
        # The collection picker promises that retracted articles are excluded:
        # say so instead of relying on the server default.
        "includeRetractedContent": False,
    }
    start_year, end_year = extract_year_bounds_from_filters(request.filters)
    if start_year is None and end_year is None:
        if isinstance(request.year, list) and len(request.year) >= 2:
            start_year, end_year = request.year[0], request.year[1]
    if start_year is not None:
        args["start_year"] = start_year
    if end_year is not None:
        args["end_year"] = end_year

    # Call tool with latency measurement. The v2 API key is static, so an auth
    # failure is not retried: a reconnect would send the same key again.
    def _auth_error_text(raw_payload: Any) -> Optional[str]:
        """The plain text item that reports an auth failure, if any.

        Handles both top-level and nested {result: {content: [...]}} payloads and
        items shaped as {type: 'text', text: '...'} or plain strings. Only plain
        text that is not JSON is read, so a valid envelope (and the user's query
        it echoes) never counts; markers are word-bounded, so "1401 journals"
        is not a 401.
        """
        try:
            if not isinstance(raw_payload, dict):
                return None

            # Support responses wrapped under 'result'
            payload = (
                raw_payload["result"]
                if isinstance(raw_payload.get("result"), dict)
                else raw_payload
            )
            items = payload.get("content") or []

            def _extract_text(item: Any) -> str:
                if isinstance(item, str):
                    return item
                if isinstance(item, dict):
                    # Prefer explicit text for typed content items
                    if item.get("type") == "text" and isinstance(item.get("text"), str):
                        return item["text"]
                    # Fallbacks commonly seen in various MCP adapters
                    for key in ("text", "content", "document"):
                        val = item.get(key)
                        if isinstance(val, str):
                            return val
                return ""

            for it in items:
                text = _extract_text(it)
                if not text or _parse_wiley_text(text) is not None:
                    continue
                if _WILEY_AUTH_ERROR_RE.search(text):
                    return text
        except Exception:
            return None
        return None

    # Early cancellation check
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError()

    # One deadline for the whole Wiley call (initialize plus tool call), so a
    # hung gateway costs the turn its Wiley documents and nothing else.
    mcp_start = time.perf_counter()
    try:
        async with asyncio.timeout(WILEY_MCP_TIMEOUT_S):
            raw = await mcp_client.call_tool_on_server(
                WILEY_MCP_SERVER_NAME, WILEY_SEARCH_TOOL, args
            )
    except TimeoutError as e:
        _raise_if_turn_cancelled(cancel_event)
        mcp_retrieval_latency = time.perf_counter() - mcp_start
        logger.error(f"Wiley MCP call timed out after {WILEY_MCP_TIMEOUT_S:g} s")
        await error_logger.log_error(
            error=e,
            component=Component.RETRIEVAL,
            pipeline_stage=PipelineStage.RETRIEVAL,
            description=f"MCP retrieval timed out after {WILEY_MCP_TIMEOUT_S:g} s",
            error_type=type(e).__name__,
        )
        return [], {"mcp_retrieval_latency": mcp_retrieval_latency}
    # A Stop that lands while a failure (a 429, say) is being processed must
    # end the turn, not leave a spurious error row behind.
    _raise_if_turn_cancelled(cancel_event)
    mcp_retrieval_latency = time.perf_counter() - mcp_start
    auth_text = _auth_error_text(raw)
    if auth_text is not None:
        logger.error(f"Wiley MCP auth error: {auth_text[:200]}")
        error_obj = Exception(auth_text[:200])
        await error_logger.log_error(
            error=error_obj,
            component=Component.RETRIEVAL,
            pipeline_stage=PipelineStage.RETRIEVAL,
            description="MCP auth error",
            error_type=type(error_obj).__name__,
        )
        return [], {"mcp_retrieval_latency": mcp_retrieval_latency}

    # Normalize response payload
    content_items = []
    is_error = False
    if isinstance(raw, dict):
        is_error = bool(raw.get("is_error"))
        content_items = raw.get("content", []) or []
    if is_error:
        error_msg = (
            raw.get("error", "MCP retrieval failed")
            if isinstance(raw, dict)
            else str(raw)
        )
        error_obj = (
            Exception(error_msg) if not isinstance(error_msg, Exception) else error_msg
        )
        # A bad key (401) or an exhausted allowance (429) arrives as an HTTP
        # status at the transport; name it so the row is readable.
        http_status = raw.get("http_status") if isinstance(raw, dict) else None
        description = (
            f"MCP retrieval failed: HTTP {http_status}"
            if http_status
            else "MCP retrieval failed"
        )
        await error_logger.log_error(
            error=error_obj,
            component=Component.RETRIEVAL,
            pipeline_stage=PipelineStage.RETRIEVAL,
            description=description,
            error_type=type(error_obj).__name__,
        )
        return [], {}

    failed = _failed_wiley_envelope(content_items)
    if failed is not None:
        message = failed.get("error") or failed.get("message")
        allowance = failed.get("allowance")
        logger.error(
            f"Wiley search answered success false: {message or 'no message'}"
            f" (allowance {allowance})"
        )
        error_obj = Exception(str(message or "Wiley search answered success false"))
        await error_logger.log_error(
            error=error_obj,
            component=Component.RETRIEVAL,
            pipeline_stage=PipelineStage.RETRIEVAL,
            description="MCP retrieval failed: success false",
            error_type=type(error_obj).__name__,
        )
        return [], {"mcp_retrieval_latency": mcp_retrieval_latency}

    content_items, rejected, has_envelope = _split_wiley_text_items(content_items)
    if rejected and not has_envelope:
        # No envelope at all: the gateway failed. Only a plain string is quoted:
        # JSON may echo the user's query, which must not reach a log or a row.
        plain = rejected[0]
        detail = plain[:200] if plain is not None else "no results envelope"
        logger.error(f"Wiley search answered without a results envelope: {detail}")
        error_obj = Exception(detail)
        await error_logger.log_error(
            error=error_obj,
            component=Component.RETRIEVAL,
            pipeline_stage=PipelineStage.RETRIEVAL,
            description=f"MCP retrieval failed: {detail}",
            error_type=type(error_obj).__name__,
        )
        return [], {"mcp_retrieval_latency": mcp_retrieval_latency}
    if rejected:
        # An envelope is present: an extra notice is not a document either.
        logger.debug(f"Ignoring {len(rejected)} Wiley text item(s) without a results envelope")

    # Extract result items from various possible shapes. The raw items are kept
    # as-is here: they are normalised once, further down the classic pipeline.
    extracted: List[Any] = extract_documents_from_retrieval_payload(
        content_items, normalize=False, keep_text_fallback=True
    )

    for it in extracted:
        if isinstance(it, dict):
            it["collection_name"] = "Wiley AI Gateway"

    latencies: Dict[str, Optional[float]] = {
        "mcp_retrieval_latency": mcp_retrieval_latency,
    }

    logger.info(f"retrieved {len(extracted)} documents from MCP")

    return extracted, latencies


async def should_use_rag(
    llm_manager: LLMManager,
    query: str,
    conversation: str,
    llm_type: Optional[str] = None,
) -> tuple[ShouldUseRagDecision, str, bool]:
    """Decide whether to use RAG for the given query using the Runpod-backed ChatOpenAI.

    Returns True for scientific/technical queries; False for casual/generic ones.
    Defaults to True on uncertainty/errors.
    """
    error_logger = get_error_logger()
    try:
        if llm_type in (LLMType.Satcom_Small.value, LLMType.Satcom_Large.value):
            tmpl = get_template("is_rag_prompt", filename="satcom/prompts.yaml")
        else:
            tmpl = get_template("is_rag_prompt", filename="prompts.yaml")
        prompt = tmpl.format(conversation=conversation, query=query)
        base_llm = llm_manager.get_client_for_model(LLMType.Mistral.value)
        logger.info(
            f"deciding should_use_rag with selected model: {llm_manager.get_selected_llm_type()}"
        )

        structured_llm = base_llm.bind(
            temperature=0,
            response_format={"type": "json_object"},
        ).with_structured_output(ShouldUseRagDecision)
        result = await structured_llm.ainvoke(prompt, config=llm_purpose("rag_decision"))
        logger.info(f"should_use_rag result: {result}")
        # with_structured_output returns a Pydantic object matching the schema
        if isinstance(result, ShouldUseRagDecision):
            return result, prompt, False
        return None, prompt, False
    except Exception as e:
        logger.error(f"Failed to decide should_use_rag: {e}")
        await error_logger.log_error(
            error=e,
            component=Component.LLM,
            pipeline_stage=PipelineStage.RE_QUERYING,
            description="Failed to decide should_use_rag with main LLM",
            error_type=type(e).__name__,
        )
        try:
            fallback_llm = llm_manager.get_fallback_llm()
            structured_fallback_llm = fallback_llm.bind(
                temperature=0
            ).with_structured_output(ShouldUseRagDecision)
            result = await structured_fallback_llm.ainvoke(
                prompt, config=llm_purpose("rag_decision")
            )
            logger.info(f"should_use_rag result from fallback model: {result}")
            if isinstance(result, ShouldUseRagDecision):
                return result, prompt, True
            return None, prompt, True
        except Exception as e:
            logger.error(f"Failed to decide should_use_rag with fallback model: {e}")
            await error_logger.log_error(
                error=e,
                component=Component.LLM_FALLBACK,
                pipeline_stage=PipelineStage.RE_QUERYING,
                description="Failed to decide should_use_rag with fallback model",
                error_type=type(e).__name__,
            )
            return None, prompt, False


async def get_rag_context(
    vector_store: VectorStoreManager,
    request: GenerationRequest,
    cancel_event: Optional[asyncio.Event] = None,
) -> tuple[list, Dict[str, Optional[float]]]:
    """Get RAG context from vector store."""
    error_logger = get_error_logger()
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError()
    try:
        # Retrieve with latency measurements
        results, vs_latencies = await vector_store.retrieve_documents_with_latencies(
            collection_names=request.collection_ids,
            query=request.query,
            k=request.k * 2,
            score_threshold=request.score_threshold,
            embeddings_model=request.embeddings_model,
            filters=request.filters,
            private_collections_map=request.private_collections_map,
            user_id=request.user_id,
            unfiltered_private_ids=request.unfiltered_private_collections,
        )
    except Exception as e:
        logger.error(f"Failed to get RAG context from vector store: {e}")
        await error_logger.log_error(
            error=e,
            component=Component.RETRIEVAL,
            pipeline_stage=PipelineStage.RETRIEVAL,
            description="Failed to get RAG context from vector store",
            error_type=type(e).__name__,
        )
        return [], {}

    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError()

    if not results:
        logger.warning(f"No documents found for query: {request.query}")

    return results, vs_latencies


async def setup_rag_and_context(
    request: GenerationRequest,
    cancel_event: Optional[asyncio.Event] = None,
):
    """Setup RAG and get context for the request."""
    latencies: Dict[str, Optional[float]] = {}
    # Get RAG context
    context, results = "", []
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError()
        vector_store = VectorStoreManager(embeddings_model=request.embeddings_model)
        rag_lat: Dict[str, Optional[float]] = {}
        mcp_results: List[Any] = []
        mcp_lat: Dict[str, Optional[float]] = {}

        # Run RAG and optional MCP in a TaskGroup to inherit cancellation
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError()

        if "Wiley AI Gateway" in request.public_collections:
            async with asyncio.TaskGroup() as tg:
                rag_future = tg.create_task(
                    get_rag_context(vector_store, request, cancel_event=cancel_event)
                )
                mcp_future = tg.create_task(
                    get_mcp_context(request, cancel_event=cancel_event)
                )
                (results, rag_lat) = await rag_future
                (mcp_results, mcp_lat) = await mcp_future
        else:
            results, rag_lat = await get_rag_context(
                vector_store, request, cancel_event=cancel_event
            )
            mcp_results, mcp_lat = [], {}

        merged_results = list(results) + list(mcp_results)
        # Build candidate texts with mapping to original indices
        candidate_texts: List[str] = []
        for res in merged_results:
            text_val: Optional[str] = None
            try:
                payload = getattr(res, "payload", None)
                if isinstance(payload, dict):
                    text_val = payload.get("text") or payload.get("content")
                elif isinstance(res, dict):
                    text_val = res.get("text")
            except Exception:
                text_val = None

            if text_val:
                text_str = str(text_val).strip()
                if text_str and "API call failed" not in text_str:
                    candidate_texts.append(text_str)

        # Rerank through RERANK_PROVIDER_ORDER (DeepInfra, then JSC by default).
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError()
        latency = time.perf_counter()
        reranked = await rerank_candidates(candidate_texts, request.query)
        latencies["reranking_latency"] = time.perf_counter() - latency
        # Attach reranking_score to each result
        formated_results = [extract_document_data(e) for e in merged_results]
        for item in reranked:
            idx = item["index"]
            reranking_score = item["reranking_score"]
            formated_results[idx]["reranking_score"] = reranking_score

        # Trim to top-k
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError()
        top_k = int(getattr(request, "k", 5) or 5)
        # Deduplicate before applying top-k so duplicate hits are backfilled by
        # the next highest-ranked unique results.
        results = _select_top_k_unique_results(
            formated_results, reranked, top_k
        )
        context = build_context(results)

        latencies.update(rag_lat or {})
        latencies.update(mcp_lat or {})
    except* asyncio.CancelledError:
        # Propagate cooperative cancellation cleanly out of TaskGroup
        raise

    return context, results, latencies, formated_results


async def check_policy(
    request: GenerationRequest, llm_manager: LLMManager
) -> tuple[PolicyCheck, str]:
    """Check if the query violates EO policies."""
    policy_prompt = POLICY_PROMPT.format(question=request.query)
    try:
        base_llm = llm_manager.get_client_for_model(request.llm_type)
        logger.info(
            f"checking policy with selected model: {llm_manager.get_selected_llm_type()}"
        )

        structured_llm = base_llm.bind(temperature=0).with_structured_output(
            PolicyCheck
        )
        policy_result = await structured_llm.ainvoke(
            policy_prompt, config=llm_purpose("policy_check")
        )
        logger.info(f"policy_result: {policy_result}")
        return policy_result, policy_prompt
    except Exception as e:
        logger.warning(f"Failed to check policy with main model: {e}")
        base_llm = llm_manager.get_fallback_llm()
        structured_llm = base_llm.bind(temperature=0).with_structured_output(
            PolicyCheck
        )
        policy_result = await structured_llm.ainvoke(
            policy_prompt, config=llm_purpose("policy_check")
        )
        logger.info(f"policy_result from fallback model: {policy_result}")
        return policy_result, policy_prompt


async def generate_answer(
    request: GenerationRequest,
    conversation_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> tuple[str, list, bool, dict, Dict[str, Optional[float]], Dict[str, str]]:
    """Generate an answer using RAG and LLM."""
    error_logger = get_error_logger()
    llm_manager = get_shared_llm_manager()
    origin_query = request.query

    try:
        # Check if the query violates EO policies
        total_start = time.perf_counter()
        is_main_LLM_fail = False

        # Get conversation history and summary for multi-turn context
        conversation_history, conversation_summary = (
            await _get_conversation_history_from_db(conversation_id)
            if conversation_id
            else (None, None)
        )
        conversation_context = build_conversation_context(
            conversation_history, conversation_summary
        )

        # Check if we need to use RAG using LLMManager
        rag_decision_start = time.perf_counter()
        (
            rag_decision_result,
            rag_decision_prompt,
            is_main_LLM_fail,
        ) = await should_use_rag(
            llm_manager, request.query, conversation_context, request.llm_type
        )
        request.query = rag_decision_result.requery
        rag_decision_latency = time.perf_counter() - rag_decision_start
        context, results, latencies = "", [], {}
        retrieved_docs: List[Dict[str, Any]] = []
        if (
            len(request.collection_ids) > 0
            and request.k > 0
            and rag_decision_result.use_rag
        ):
            try:
                (
                    context,
                    results,
                    latencies,
                    retrieved_docs,
                ) = await setup_rag_and_context(request)
            except Exception as e:
                logger.warning("Failed to setup RAG and context")
                await error_logger.log_error(
                    error=e,
                    component=Component.RETRIEVAL,
                    pipeline_stage=PipelineStage.RETRIEVAL,
                    description="Failed to setup RAG and context, falling back to scraping dog",
                    error_type=type(e).__name__,
                )
                scraping_dog_start = time.perf_counter()
                scraping_dog_crawler = ScrapingDogCrawler(
                    all_urls=SCRAPING_DOG_ALL_URLS, api_key=SCRAPING_DOG_API_KEY
                )
                results = await scraping_dog_crawler.run(request.query, request.k)
                context = build_context(results)
                latencies = {
                    "scraping_dog_latency": time.perf_counter() - scraping_dog_start,
                }
                retrieved_docs = []

        # Endpoint chain for this turn. This path has no in-request failover:
        # the head answers, and the pre-existing fallback branch below is the
        # only second chance.
        chain = llm_manager.resolve_chain(request.llm_type)
        candidate = chain[0]
        circuit_open = llm_manager.open_circuits(request.llm_type, chain)

        # Build messages for LangGraph memory + generation
        messages_for_turn: List[Any] = []

        # Build user message using template conversation_prompt_with_context
        if rag_decision_result.use_rag:
            if request.llm_type in (
                LLMType.Satcom_Small.value,
                LLMType.Satcom_Large.value,
            ):
                tmpl = get_template(
                    "rag_prompt_for_langgraph", filename="satcom/prompts.yaml"
                )
            else:
                tmpl = get_template("rag_prompt_for_langgraph", filename="prompts.yaml")
        else:
            if request.llm_type in (
                LLMType.Satcom_Small.value,
                LLMType.Satcom_Large.value,
            ):
                tmpl = get_template(
                    "no_rag_prompt_for_langgraph", filename="satcom/prompts.yaml"
                )
            else:
                tmpl = get_template(
                    "no_rag_prompt_for_langgraph", filename="prompts.yaml"
                )
        user_content = tmpl.format(
            context=context or "",
            query=origin_query or "",
        )
        # Offer the curated image catalog to the model (no-op when disabled).
        user_content = append_image_context(user_content, origin_query or "")

        # Append the templated user message
        messages_for_turn.append(_make_message("user", user_content))

        # Use LangGraph with MongoDB checkpointer for short-term memory if available
        final_answer: Optional[str] = None
        base_gen_latency: Optional[float] = None
        fallback_gen_latency: Optional[float] = None
        use_langgraph = False
        if _langgraph_available and not is_main_LLM_fail:
            try:
                # Single invoke to append assistant response to memory (async)
                gen_start = time.perf_counter()
                # Pass temperature to the graph via state config
                if conversation_id:
                    graph, _mode = await _get_or_create_compiled_graph()
                    config = llm_purpose(
                        "classic_answer", {"configurable": {"thread_id": conversation_id}}
                    )
                else:
                    graph = await _get_or_create_stateless_graph()
                    config = llm_purpose("classic_answer")
                if graph is not None:
                    state = {
                        "messages": add_messages([], messages_for_turn),
                        "temperature": request.temperature,
                        "max_tokens": request.max_new_tokens,
                        "conversation_summary": conversation_summary,
                        "is_streaming": False,
                        "llm_type": candidate,
                    }
                    with agent_span(
                        "generation",
                        conversation_id=conversation_id,
                        user_id=user_id,
                        attributes={
                            "eve.pipeline": "classic",
                            "eve.stream": False,
                            "eve.llm.candidate": candidate,
                        },
                    ):
                        result = await graph.ainvoke(state, config)
                else:
                    result = None
                base_gen_latency = time.perf_counter() - gen_start
                messages_out = result.get("messages")
                final_answer = _extract_final_assistant_content(messages_out) or ""
                use_langgraph = True
            except Exception as e:
                # If LangGraph/Runpod path fails, fallback to direct generation with conversation history
                logger.warning(
                    f"LangGraph invocation failed, falling back to direct generation: {e}"
                )
                await error_logger.log_error(
                    error=e,
                    component=Component.LLM,
                    pipeline_stage=PipelineStage.GENERATION,
                    description="LangGraph invocation failed, falling back to direct generation",
                    error_type=type(e).__name__,
                )
                use_langgraph = False
        if not use_langgraph:
            logger.info("starting to fallback using fallback model")
            gen_start = time.perf_counter()

            (
                final_answer,
                generation_prompt,
            ) = await llm_manager.generate_answer_fallback(
                query=origin_query,
                context=context,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                conversation_context=conversation_context,
            )
            fallback_gen_latency = time.perf_counter() - gen_start
            user_content = generation_prompt

        total_latency = time.perf_counter() - total_start
        latencies = {
            "rag_decision_latency": rag_decision_latency,
            **(latencies or {}),
            "base_generation_latency": base_gen_latency,
            "fallback_latency": fallback_gen_latency,
            "total_latency": total_latency,
        }
        prompts = {
            "is_rag_prompt": rag_decision_prompt,
            "rag_decision_result": rag_decision_result,
            "generation_prompt": user_content,
            # Travels inside prompts because this function's return arity is
            # part of the router contract; callers that persist attribution
            # lift it out into metadata.endpoint.
            "endpoint": build_endpoint_metadata(
                requested=request.llm_type,
                chain=chain,
                answered=(
                    LLMType.Fallback.value
                    if fallback_gen_latency is not None
                    else candidate
                ),
                circuit_open=circuit_open,
            ),
        }
        return (
            rewrite_catalog_image_urls(final_answer),
            results,
            rag_decision_result.use_rag,
            latencies,
            prompts,
            retrieved_docs,
        )

    except Exception as e:
        await error_logger.log_error(
            error=e,
            component=Component.LLM,
            pipeline_stage=PipelineStage.GENERATION,
            description="Error during answer generation",
            error_type=type(e).__name__,
        )
        raise HTTPException(status_code=500, detail=str(e))


async def maybe_rollup_and_trim_history(conversation_id: str, summary_every: int = 2):
    """Every N turns, summarize entire history and reset short-term memory to only the summary.

    Note: We derive the turn count from the number of Message documents in this conversation.
    """
    try:
        total_turns = await Message.count_documents(
            {"conversation_id": conversation_id}
        )
        if total_turns == 0 or total_turns % summary_every != 0:
            return

        logger.info(
            "starting to summarize history for conversation id: %s", conversation_id
        )
        # Build transcript from the last `summary_every` turns (each Message is one turn)
        skip = max(0, total_turns - summary_every)
        messages = await Message.find_all(
            filter_dict={"conversation_id": conversation_id},
            sort=[("timestamp", 1)],
            skip=skip,
            limit=summary_every,
        )
        transcript_parts: List[str] = []
        for m in messages:
            if getattr(m, "input", None):
                transcript_parts.append(f"User: {m.input}")
            if getattr(m, "output", None):
                transcript_parts.append(f"Assistant: {m.output}")
        transcript = "\n".join(transcript_parts)

        convo = await Conversation.find_by_id(conversation_id)
        prior_summary: str = ""
        if convo and getattr(convo, "summary", None):
            prior_summary = convo.summary or ""

        summarizer_input = (
            f"Current summary (may be empty):\n{prior_summary}\n\nRecent turns:\n{transcript}"
            if prior_summary
            else f"Recent turns:\n{transcript}"
        )

        summarizer_llm = None
        custom_model_id = custom_model_id_from_messages(messages)
        if custom_model_id and convo is not None:
            try:
                summarizer_llm = await build_custom_model_llm_for_user(
                    custom_model_id, convo.user_id
                )
            except Exception:
                logger.warning(
                    "Unable to use custom summarizer for conversation summary, using fallback model"
                )
                summarizer_llm = get_shared_llm_manager().get_client_for_model(LLMType.Fallback.value)

        summary_text = await get_shared_llm_manager().summarize_context_in_all(
            transcript=summarizer_input,
            is_force=True,
            llm=summarizer_llm,
        )
        if not summary_text:
            return

        if convo is None:
            convo = await Conversation.find_by_id(conversation_id)
        if convo is not None:
            convo.summary = summary_text
            try:
                await convo.save()
            except Exception:
                pass

    except Exception:
        # Non-critical path; ignore errors
        return


async def generate_answer_stream_generator_helper(
    request: GenerationRequest,
    conversation_id: str,
    message_id: str,
    output_format: str = "plain",
    background_tasks: BackgroundTasks = None,
    cancel_event: Optional[asyncio.Event] = None,
    user_id: Optional[str] = None,
):
    """Stream the classic RAG answer inside one ``invoke_agent`` root span.

    The root covers the whole turn (policy, RAG decision, retrieval, every
    endpoint candidate, persistence); each candidate of the chain walk is a
    child ``eve.llm.candidate`` span. The trace id goes on the Message and in
    the ``final`` event.
    """
    with agent_span(
        "generation_stream",
        conversation_id=conversation_id,
        user_id=user_id,
        message_id=message_id,
        attributes={"eve.pipeline": "classic", "eve.stream": True},
        stop_event=cancel_event,
    ) as root_span:
        async with contextlib.aclosing(
            _classic_stream_events(
                request,
                conversation_id,
                message_id,
                output_format,
                background_tasks,
                cancel_event,
                user_id,
                root_span=root_span,
            )
        ) as events:
            async for event in events:
                yield event


async def _classic_stream_events(
    request: GenerationRequest,
    conversation_id: str,
    message_id: str,
    output_format: str = "plain",
    background_tasks: BackgroundTasks = None,
    cancel_event: Optional[asyncio.Event] = None,
    user_id: Optional[str] = None,
    *,
    root_span: Any = None,
):
    """Stream tokens as Server-Sent Events while accumulating and persisting the final result."""
    # None when telemetry is off: the Message and the final event carry null.
    trace_id = span_trace_id(root_span)
    error_logger = get_error_logger()
    llm_manager = get_shared_llm_manager()
    llm_manager.set_selected_llm_type(request.llm_type)
    origin_query = request.query
    final_emitted = False

    try:
        logger.info(
            "stream.helper.start conversation_id=%s message_id=%s",
            conversation_id,
            message_id,
        )

        def cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        async def cancel_aware(coro):
            if cancel_event is None:
                return await coro
            task = asyncio.create_task(coro)
            wait_task = asyncio.create_task(cancel_event.wait())
            done, pending = await asyncio.wait(
                {task, wait_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if task in done:
                with contextlib.suppress(Exception):
                    wait_task.cancel()
                return task.result()
            with contextlib.suppress(Exception):
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            raise asyncio.CancelledError()

        if cancelled():
            await persist_message_state(message_id, stopped=True)
            yield f"data: {json.dumps({'type': 'stopped'})}\n\n"
            return

        is_main_LLM_fail = False
        total_start = time.perf_counter()
        if conversation_id:
            try:
                conversation_history, conversation_summary = await cancel_aware(
                    _get_conversation_history_from_db(conversation_id)
                )
            except asyncio.CancelledError:
                if not cancelled():
                    raise  # not a Stop: the outer handler saves the failed turn
                await persist_message_state(message_id, stopped=True)
                yield f"data: {json.dumps({'type': 'stopped'})}\n\n"
                return
        else:
            conversation_history, conversation_summary = (None, None)
        conversation_context = build_conversation_context(
            conversation_history, conversation_summary
        )
        rag_decision_start = time.perf_counter()
        # is_main_LLM_fail is a misnomer kept for compatibility: should_use_rag
        # pins Mistral for the RAG decision whatever the request asked for, so
        # the flag means "Mistral failed", and it is not a signal about the
        # endpoint chain below.
        try:
            (
                rag_decision_result,
                rag_decision_prompt,
                is_main_LLM_fail,
            ) = await cancel_aware(
                should_use_rag(
                    llm_manager,
                    request.query,
                    conversation_context,
                    request.llm_type,
                )
            )
        except asyncio.CancelledError:
            if not cancelled():
                raise  # not a Stop: the outer handler saves the failed turn
            await persist_message_state(message_id, stopped=True)
            yield f"data: {json.dumps({'type': 'stopped'})}\n\n"
            return
        if rag_decision_result.requery:
            if rag_decision_result.use_rag:
                yield f"data: {json.dumps({'type': 'requery', 'content': 'Searched for: ' + rag_decision_result.requery})}\n\n"
            request.query = rag_decision_result.requery
        rag_decision_latency = time.perf_counter() - rag_decision_start
        context, results, latencies, retrieved_docs = "", [], {}, []
        if (
            len(request.collection_ids) > 0
            and request.k > 0
            and rag_decision_result.use_rag
        ):
            yield f"data: {json.dumps({'type': 'status', 'content': 'Retrieving relevant documents…'})}\n\n"
            try:
                context, results, latencies, retrieved_docs = await cancel_aware(
                    setup_rag_and_context(request, cancel_event=cancel_event)
                )
                if len(results) == 0:
                    raise Exception("No RAG results found for the query")
            except asyncio.CancelledError:
                if not cancelled():
                    raise  # not a Stop: the outer handler saves the failed turn
                await persist_message_state(
                    message_id,
                    trace_id=trace_id,
                    stopped=True,
                    documents=results,
                    retrieved_docs=retrieved_docs,
                    latencies=latencies,
                    prompts={
                        "is_rag_prompt": rag_decision_prompt,
                        "rag_decision_result": rag_decision_result,
                    },
                )
                yield f"data: {json.dumps({'type': 'stopped'})}\n\n"
                return
            except Exception as er:
                logger.warning(f"Failed to setup RAG and context: {str(er)}")
                await error_logger.log_error(
                    error=er,
                    component=Component.RETRIEVAL,
                    pipeline_stage=PipelineStage.RETRIEVAL,
                    description="Failed to setup RAG and context in streaming, falling back to scraping dog",
                    error_type=type(er).__name__,
                )
                scraping_dog_start = time.perf_counter()
                try:
                    scraping_dog_crawler = ScrapingDogCrawler(
                        all_urls=SCRAPING_DOG_ALL_URLS, api_key=SCRAPING_DOG_API_KEY
                    )
                    results = await cancel_aware(
                        scraping_dog_crawler.run(request.query, request.k)
                    )
                except Exception as es:
                    logger.warning(f"Failed to run scraping dog crawler: {str(es)}")
                    results = []
                    await error_logger.log_error(
                        error=es,
                        component=Component.RETRIEVAL,
                        pipeline_stage=PipelineStage.RETRIEVAL,
                        description="Failed to run scraping dog crawler",
                        error_type=type(es).__name__,
                    )
                context = build_context(results)
                latencies = {
                    "scraping_dog_latency": time.perf_counter() - scraping_dog_start,
                }
                retrieved_docs = []

        if cancelled():
            await persist_message_state(
                message_id,
                trace_id=trace_id,
                stopped=True,
                documents=results,
                retrieved_docs=retrieved_docs,
                latencies=latencies,
                prompts={
                    "is_rag_prompt": rag_decision_prompt,
                    "rag_decision_result": rag_decision_result,
                },
            )
            yield f"data: {json.dumps({'type': 'stopped'})}\n\n"
            return

        if rag_decision_result.use_rag:
            if request.llm_type in (
                LLMType.Satcom_Small.value,
                LLMType.Satcom_Large.value,
            ):
                tmpl = get_template(
                    "rag_prompt_for_langgraph", filename="satcom/prompts.yaml"
                )
            else:
                tmpl = get_template("rag_prompt_for_langgraph", filename="prompts.yaml")
        else:
            if request.llm_type in (
                LLMType.Satcom_Small.value,
                LLMType.Satcom_Large.value,
            ):
                tmpl = get_template(
                    "no_rag_prompt_for_langgraph", filename="satcom/prompts.yaml"
                )
            else:
                tmpl = get_template(
                    "no_rag_prompt_for_langgraph", filename="prompts.yaml"
                )
        user_content = tmpl.format(
            context=context or "",
            query=origin_query or "",
        )
        # Offer the curated image catalog to the model (no-op when disabled).
        user_content = append_image_context(user_content, origin_query or "")

        # Stream generation
        accumulated = []

        fallback_gen_latency: Optional[float] = None
        base_gen_latency: Optional[float] = None
        first_token_latency: Optional[float] = None

        used_stream = False
        tokens_yielded = 0

        # Endpoint chain for this turn. The trailing candidate is always the
        # fallback model, which the Mistral branch below already serves, so the
        # loop walks everything before it.
        chain = llm_manager.resolve_chain(request.llm_type)
        # Strip ONLY a trailing fallback, and only when something precedes it:
        # with the fallback model unconfigured the chain has no such tail, and
        # an explicit fallback pick must still stream through the graph (its
        # turns belong in the conversation thread like any other model's).
        walkable = (
            chain[:-1]
            if len(chain) > 1 and chain[-1] == LLMType.Fallback.value
            else chain
        )
        circuit_open = llm_manager.open_circuits(request.llm_type, chain)
        endpoint_attempts: List[Dict[str, str]] = []
        answered_by: Optional[str] = None
        stream_error: Optional[BaseException] = None

        def note_failed_candidate(candidate: str, exc: BaseException) -> None:
            endpoint_attempts.append(
                {"llm_type": candidate, "outcome": build_error_payload(exc)["code"]}
            )
            if is_endpoint_failure(exc):
                llm_manager.health.record_failure(candidate, exc)

        # Try optimized LangGraph streaming first
        if _langgraph_available and conversation_id and not is_main_LLM_fail:
            for candidate in walkable:
                try:
                    gen_start = time.perf_counter()
                    attempt_started_at = time.time()
                    graph, mode = await _get_or_create_compiled_graph()
                    if graph is not None:
                        logger.info(
                            f"Using optimized LangGraph streaming with mode: {mode}"
                        )
                        config = llm_purpose(
                            "classic_answer",
                            {"configurable": {"thread_id": conversation_id}},
                        )

                        state = {
                            "messages": add_messages(
                                [], [_make_message("user", user_content)]
                            ),
                            "temperature": request.temperature,
                            "max_tokens": request.max_new_tokens,
                            "conversation_summary": conversation_summary,
                            "is_streaming": True,
                            "llm_type": candidate,
                        }

                        logger.info(
                            "Using LangGraph astream for streaming on endpoint %s",
                            candidate,
                        )
                        llm_instruct_timeout = endpoint_timeout(candidate)
                        _candidate_exit = contextlib.ExitStack()
                        candidate_span = _candidate_exit.enter_context(
                            child_span(
                                "eve.llm.candidate",
                                {"eve.llm.candidate": candidate},
                            )
                        )
                        set_llm_attributes(
                            candidate_span,
                            build_endpoint_metadata(
                                requested=request.llm_type,
                                chain=chain,
                                answered=None,
                            ),
                            include_answered=False,
                        )
                        try:
                            # Create the async generator once so we can pull the first token with a timeout
                            astream = graph.astream(
                                state, config=config, stream_mode="messages"
                            )

                            # Enforce timeout only for the first token
                            async with asyncio.timeout(llm_instruct_timeout):
                                first_chunk, first_metadata = await astream.__anext__()
                                tokens_yielded += 1
                                if tokens_yielded == 1:
                                    first_token_latency = (
                                        time.perf_counter() - total_start
                                    )
                                    add_span_event(
                                        candidate_span,
                                        "gen_ai.first_token",
                                        {
                                            "eve.time_to_first_token_s": first_token_latency
                                        },
                                    )

                            first_text = getattr(first_chunk, "content", None)
                            if first_text:
                                if output_format == "json":
                                    yield f"data: {json.dumps({'type': 'token', 'content': first_text})}\n\n"
                                else:
                                    yield f"data: {first_text}\n\n"
                                accumulated.append(first_text)

                            # Continue streaming remaining tokens without a timeout
                            async for chunk, metadata in astream:
                                if cancelled():
                                    with contextlib.suppress(Exception):
                                        await astream.aclose()
                                    logger.info("LangGraph streaming cancelled")
                                    await persist_message_state(
                                        message_id,
                                        trace_id=trace_id,
                                        stopped=True,
                                        output="".join(accumulated),
                                        documents=results,
                                        use_rag=rag_decision_result.use_rag,
                                        latencies={
                                            "rag_decision_latency": rag_decision_latency,
                                            **(latencies or {}),
                                            "first_token_latency": first_token_latency,
                                            "total_latency": time.perf_counter()
                                            - total_start,
                                        },
                                        prompts={
                                            "is_rag_prompt": rag_decision_prompt,
                                            "rag_decision_result": rag_decision_result,
                                            "generation_prompt": user_content,
                                        },
                                        retrieved_docs=retrieved_docs,
                                    )
                                    yield f"data: {json.dumps({'type': 'stopped'})}\n\n"
                                    return
                                text = getattr(chunk, "content", None)
                                if not text:
                                    continue
                                if output_format == "json":
                                    yield f"data: {json.dumps({'type': 'token', 'content': text})}\n\n"
                                else:
                                    yield f"data: {text}\n\n"
                                accumulated.append(text)
                                tokens_yielded += 1

                            base_gen_latency = time.perf_counter() - gen_start
                            logger.info(
                                f"LangGraph streaming completed. Tokens yielded: {tokens_yielded}, Latency: {base_gen_latency}"
                            )
                            used_stream = True
                            answered_by = candidate
                            candidate_span.set_attribute("eve.llm.answered", candidate)
                            llm_manager.health.record_success(
                                candidate, started_at=attempt_started_at
                            )
                        except TimeoutError as e:
                            logger.warning(
                                "LangGraph streaming on endpoint %s timed out",
                                candidate,
                            )
                            candidate_span.record_exception(e)
                            candidate_span.set_attribute("eve.llm.outcome", "timeout")
                            await error_logger.log_error(
                                error=e,
                                component=Component.LLM,
                                pipeline_stage=PipelineStage.GENERATION,
                                description="LangGraph streaming timed out",
                                error_type=type(e).__name__,
                            )
                            used_stream = False
                            note_failed_candidate(candidate, e)
                            # accumulated, not tokens_yielded: the first delta
                            # is often role-only with empty content, and only
                            # text actually sent to the client forbids trying
                            # the next candidate.
                            if accumulated:
                                stream_error = e
                        except Exception as e:
                            candidate_span.record_exception(e)
                            candidate_span.set_attribute(
                                "eve.llm.outcome", build_error_payload(e)["code"]
                            )
                            raise
                        finally:
                            # Ensure background tasks are torn down to avoid “Task was destroyed but it is pending!”
                            _candidate_exit.close()
                            with contextlib.suppress(Exception):
                                await graph.aclose()
                    else:
                        logger.warning(
                            "LangGraph graph is None, falling back to fallback model streaming"
                        )
                        # No graph means no candidate can run, not that this one failed.
                        break
                except Exception as e:
                    logger.warning(
                        f"Optimized LangGraph streaming failed on endpoint {candidate}: {e}"
                    )
                    await error_logger.log_error(
                        error=e,
                        component=Component.LLM,
                        pipeline_stage=PipelineStage.GENERATION,
                        description="Optimized LangGraph streaming failed",
                        error_type=type(e).__name__,
                    )
                    note_failed_candidate(candidate, e)
                    if accumulated:
                        stream_error = e

                if used_stream:
                    break
                if stream_error is not None:
                    # Text is already on the wire: another candidate would
                    # append a second answer to the same message, so this turn
                    # ends here with the partial the client already has. The
                    # handler below persists it alongside metadata.error.
                    raise stream_error
        # Fallback to fallback model streaming if LangGraph didn't work or yielded no tokens
        fallback_token_yielded = 0
        fallback_first_token_latency: Optional[float] = None
        if not used_stream or tokens_yielded == 0:
            gen_start = time.perf_counter()
            logger.info("Using fallback model streaming")
            gen = llm_manager.generate_answer_fallback_stream(
                query=origin_query,
                context=context,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                conversation_context=conversation_context,
            )
            try:
                async for token, fallback_generation_prompt in gen:
                    if cancelled():
                        with contextlib.suppress(Exception):
                            logger.info("fallback streaming cancelled")
                            await gen.aclose()
                            await persist_message_state(
                                message_id,
                                trace_id=trace_id,
                                stopped=True,
                                output="".join(accumulated),
                                documents=results,
                                use_rag=rag_decision_result.use_rag,
                                latencies={
                                    "rag_decision_latency": rag_decision_latency,
                                    "fallback_first_token_latency": fallback_first_token_latency,
                                    "fallback_latency": fallback_gen_latency,
                                    "total_latency": time.perf_counter() - total_start,
                                },
                                prompts={
                                    "is_rag_prompt": rag_decision_prompt,
                                    "rag_decision_result": rag_decision_result,
                                    "generation_prompt": user_content,
                                },
                                retrieved_docs=retrieved_docs,
                            )
                            yield f"data: {json.dumps({'type': 'stopped'})}\n\n"
                            return
                    if output_format == "json":
                        yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
                    else:
                        yield f"data: {token}\n\n"
                    accumulated.append(str(token))
                    fallback_token_yielded += 1
                    if fallback_token_yielded == 1:
                        fallback_first_token_latency = time.perf_counter() - total_start
            finally:
                with contextlib.suppress(Exception):
                    await gen.aclose()

            fallback_gen_latency = time.perf_counter() - gen_start
            used_stream = True
            user_content = fallback_generation_prompt

        answer = "".join(accumulated)

        total_latency = time.perf_counter() - total_start
        latencies = {
            "rag_decision_latency": rag_decision_latency,
            **(latencies or {}),
            "first_token_latency": first_token_latency,
            "fallback_first_token_latency": fallback_first_token_latency,
            "base_generation_latency": base_gen_latency,
            "fallback_latency": fallback_gen_latency,
            "total_latency": total_latency,
        }
        prompts = {
            "is_rag_prompt": rag_decision_prompt,
            "rag_decision_result": rag_decision_result,
            "generation_prompt": user_content,
        }
        if fallback_gen_latency is not None:
            answered_by = LLMType.Fallback.value
        # Attribution follows the candidate that answered, never
        # get_selected_llm_type(): that one is process-global and is clobbered
        # mid-request by should_use_rag and check_policy, which both pin Mistral.
        generated_model_name = (
            _resolve_model_name_for_llm_type(answered_by) if answered_by else None
        )
        endpoint_metadata = build_endpoint_metadata(
            requested=request.llm_type,
            chain=chain,
            answered=answered_by,
            attempts=endpoint_attempts,
            circuit_open=circuit_open,
        )
        set_llm_attributes(root_span, endpoint_metadata)
        await persist_message_state(
            message_id,
            trace_id=trace_id,
            output=answer,
            documents=results,
            use_rag=rag_decision_result.use_rag,
            latencies=latencies,
            prompts=prompts,
            retrieved_docs=retrieved_docs,
            generated_model_name=generated_model_name,
            endpoint=endpoint_metadata,
            clear_error=bool(answer),
        )

        if background_tasks:
            background_tasks.add_task(maybe_rollup_and_trim_history, conversation_id)
        else:
            asyncio.create_task(
                maybe_rollup_and_trim_history(conversation_id),
                context=context_without_stop(),
            )

        # Final event
        final_emitted = True
        if output_format == "json":
            final_payload = {
                "type": "final",
                "answer": rewrite_catalog_image_urls(answer),
                "latencies": latencies,
                "generated_model_name": generated_model_name,
                "trace_id": trace_id,
            }
            yield f"data: {json.dumps(final_payload)}\n\n"
        else:
            yield "data: [DONE]\n\n"

    except (asyncio.CancelledError, GeneratorExit) as exc:
        # GeneratorExit: the Stop landed while the consumer was publishing a
        # chunk, and it closed this generator. Only a Stop sets the event; any
        # other close is not a stop and is left to the consumer. Past the final
        # event the answer is persisted: a Stop must not replace it.
        stop = cancel_event is not None and cancel_event.is_set()
        if final_emitted or (isinstance(exc, GeneratorExit) and not stop):
            raise
        logger.info("Cancelled during generation")
        await persist_message_state(
            message_id,
            trace_id=trace_id,
            output="".join(locals().get("accumulated") or []),
            documents=locals().get("results") or [],
            # A failure before the RAG decision leaves rag_decision_result
            # unbound; a raw attribute access here would crash the handler
            # before anything is persisted.
            use_rag=getattr(locals().get("rag_decision_result"), "use_rag", None),
            latencies=locals().get("latencies") or {},
            prompts=locals().get("prompts") or {},
            retrieved_docs=locals().get("retrieved_docs") or [],
            generated_model_name=locals().get("generated_model_name"),
            stopped=stop,
            error=None if stop else build_error_payload(exc),
        )
        if not stop:
            # Worker shutdown or the deadline: a failed turn with its partial
            # output, and the cancel goes on to the caller.
            raise
        return
    except Exception as e:
        logger.error(f"Error during generation: {e}")
        await error_logger.log_error(
            error=e,
            component=Component.LLM,
            pipeline_stage=PipelineStage.GENERATION,
            description="Error during streaming generation",
            error_type=type(e).__name__,
        )
        error_info = build_error_payload(e)
        # The mid-stream commit-to-partial raise lands here: the walk state is
        # in scope, and the partial is exactly the message the endpoint
        # attribution exists to explain.
        failed_chain = locals().get("chain")
        endpoint_info = (
            build_endpoint_metadata(
                requested=request.llm_type,
                chain=failed_chain,
                answered=locals().get("answered_by"),
                attempts=locals().get("endpoint_attempts"),
                circuit_open=locals().get("circuit_open"),
            )
            if failed_chain
            else None
        )
        answered = locals().get("answered_by")
        # Handled here (the client gets an error event), so the root span
        # would otherwise end looking healthy.
        mark_error(root_span, e)
        set_llm_attributes(root_span, endpoint_info)
        await persist_message_state(
            message_id,
            trace_id=trace_id,
            output=("".join(locals().get("accumulated") or [])),
            documents=locals().get("results") or [],
            # Same guard as the cancellation handler: the whole point of this
            # branch is to persist the failure, so it must not crash on state
            # that a pre-RAG failure never bound.
            use_rag=getattr(locals().get("rag_decision_result"), "use_rag", None),
            latencies=locals().get("latencies") or {},
            prompts=locals().get("prompts") or {},
            retrieved_docs=locals().get("retrieved_docs") or [],
            generated_model_name=(
                _resolve_model_name_for_llm_type(answered) if answered else None
            ),
            endpoint=endpoint_info,
            error=error_info,
        )

        yield error_event(error_info)


async def generate_answer_stream_generator(
    request: GenerationRequest,
    conversation_id: str,
    message_id: str,
    background_tasks: BackgroundTasks = None,
    cancel_event: Optional[asyncio.Event] = None,
    user_id: Optional[str] = None,
):
    """Generate streaming answer using RAG and LLM."""
    async with contextlib.aclosing(
        generate_answer_stream_generator_helper(
            request,
            conversation_id,
            message_id,
            "plain",
            background_tasks,
            cancel_event,
            user_id,
        )
    ) as chunks:
        async for chunk in chunks:
            yield chunk


async def generate_answer_json_stream_generator(
    request: GenerationRequest,
    conversation_id: str,
    message_id: str,
    background_tasks: BackgroundTasks = None,
    cancel_event: Optional[asyncio.Event] = None,
    user_id: Optional[str] = None,
):
    """Generate streaming answer using RAG and LLM with JSON format."""
    async with contextlib.aclosing(
        generate_answer_stream_generator_helper(
            request,
            conversation_id,
            message_id,
            "json",
            background_tasks,
            cancel_event,
            user_id,
        )
    ) as chunks:
        async for chunk in chunks:
            yield chunk


class GenerationDeadlineExceeded(TimeoutError):
    """A streamed generation outlived its overall deadline (code "turn_deadline")."""

    def __init__(self, message: str, limit_s: Optional[float] = None):
        super().__init__(message)
        self.limit_s = limit_s


def _deadline_exceeded(seconds: Optional[float]) -> GenerationDeadlineExceeded:
    return GenerationDeadlineExceeded(
        f"Generation did not finish within {seconds or 0:g} seconds", limit_s=seconds
    )


def raise_if_deadline_expired(deadline: asyncio.Timeout, seconds: Optional[float]) -> None:
    """Turn a deadline the generator absorbed into a failure.

    The stream generators catch CancelledError to persist a stopped turn and
    return normally, so the cancel ``asyncio.timeout`` uses to cut them never
    reaches its own exit as a TimeoutError. ``expired()`` still says it fired.
    """
    if deadline.expired():
        raise _deadline_exceeded(seconds)


def deadline_error(
    exc: BaseException, deadline: asyncio.Timeout, seconds: Optional[float]
) -> BaseException:
    """The error to report: a cut that landed outside the generator surfaces as a
    bare TimeoutError with no message, so name it like the absorbed case."""
    if deadline.expired() and not isinstance(exc, GenerationDeadlineExceeded):
        return _deadline_exceeded(seconds)
    return exc


def deadline_overrides(deadline: asyncio.Timeout) -> Dict[str, Any]:
    """Extra persist fields for a turn the deadline cut.

    The generator persisted it as stopped while absorbing the cancel; it was
    not stopped by the user, it failed, and the frontend must offer a retry.
    """
    return {"stopped": False} if deadline.expired() else {}


_TERMINAL_EVENT_TYPES = {"final", "error", "stopped"}


def is_terminal_event(chunk: str) -> bool:
    """True for the SSE event that ends a turn: the generator persisted the
    turn before yielding it, so a Stop landing on its publish changes nothing."""
    if chunk.strip() == "data: [DONE]":
        return True
    if not chunk.startswith('data: {"type": ') or chunk.startswith(
        'data: {"type": "token"'
    ):
        return False
    try:
        payload = json.loads(chunk[len("data: ") :])
    except ValueError:
        return False
    return payload.get("type") in _TERMINAL_EVENT_TYPES


def release_stop_handle(conversation_id: str, message_id: str) -> None:
    """Make the turn unreachable for the Stop route once its last event is out.

    The runner still charges the tokens and closes the bus after that event: a
    Stop landing there would cancel the charge (a free turn) and publish
    ``stopped`` after ``final``. Idempotent with the clean-up in finally.
    """
    with contextlib.suppress(Exception):
        cm = get_cancel_manager()
        cm.clear_mapping_for(conversation_id, message_id)
        cm.clear(message_id)


def _stop_reason(message_id: str) -> Optional[str]:
    """``metadata.stop_reason`` of a stopped turn: None for a Stop.

    ``client_disconnected`` when the AG-UI client closed the request before
    the run ended (a deploy rollover looks the same: the load balancer closes
    the connection), so a client can offer a retry instead of "stopped".
    """
    with contextlib.suppress(Exception):
        return get_cancel_manager().cancel_reason(message_id)
    return None


async def mark_message_stopped(message_id: str) -> None:
    """Set ``stopped`` with one update and no read.

    Unlike ``persist_message_state`` it touches no other field, so it cannot
    overwrite the partial output the generator saved a moment earlier.
    """
    update: Dict[str, Any] = {"stopped": True}
    reason = _stop_reason(message_id)
    if reason:
        update["metadata.stop_reason"] = reason
    try:
        await Message.get_collection().update_one(
            {"_id": ObjectId(message_id)}, {"$set": update}
        )
    except Exception as e:
        logger.error(f"Failed to mark message stopped: {e}")


async def persist_runner_cancel(
    message_id: str, cancel_event: Optional[asyncio.Event], exc: BaseException
) -> None:
    """Persist a cancel the bus runner caught outside the generator.

    Only a Stop sets the event. Any other cancel is the worker going away (an
    ECS rollover, say): the turn failed and the frontend must offer a retry.
    """
    if cancel_event is not None and cancel_event.is_set():
        await mark_message_stopped(message_id)
        return
    with contextlib.suppress(Exception):
        await persist_message_state(
            message_id, error=build_error_payload(exc), stopped=False
        )


# Strong references to the finishers below until they end (asyncio keeps weak ones).
_unstarted_stop_finishers: set = set()


def finish_turn_if_cancelled_unstarted(
    task: asyncio.Task,
    conversation_id: str,
    message_id: str,
    cancel_event: Optional[asyncio.Event],
) -> None:
    """Persist the stop of a generation task cancelled before its first step.

    A Stop that lands between ``create_task`` and the task's first step cancels
    a coroutine that never runs: no handler, no finally. The task then ends
    cancelled, which the bus runners never do otherwise (they absorb the
    cancel), so this callback finishes the turn in their place. A cancel
    without the event set is not a Stop and is left alone.
    """

    def _on_done(done: asyncio.Task) -> None:
        if not done.cancelled():
            return
        if cancel_event is None or not cancel_event.is_set():
            return

        async def _finish() -> None:
            await mark_message_stopped(message_id)
            with contextlib.suppress(Exception):
                await get_stream_bus().close(message_id)
            with contextlib.suppress(Exception):
                cm = get_cancel_manager()
                cm.clear_mapping_for(conversation_id, message_id)
                cm.clear(message_id)

        finisher = asyncio.get_running_loop().create_task(_finish())
        _unstarted_stop_finishers.add(finisher)
        finisher.add_done_callback(_unstarted_stop_finishers.discard)

    task.add_done_callback(_on_done)


async def run_generation_to_bus(
    request: GenerationRequest,
    conversation_id: str,
    message_id: str,
    background_tasks: BackgroundTasks = None,
    cancel_event: Optional[asyncio.Event] = None,
    user_id: Optional[str] = None,
    stream_ready: Optional[asyncio.Event] = None,
    deadline_seconds: Optional[float] = None,
):
    """
    Run generation in the background and publish chunks to a per-message bus.
    This decouples generation from HTTP connection lifetime.

    ``deadline_seconds`` bounds the whole generation (None: no bound). On expiry
    the turn ends like any other failure: error persisted, error event, bus
    closed, so the task ends and frees its load shedding slot.
    """
    bus = get_stream_bus()
    deadline = asyncio.timeout(deadline_seconds)
    terminal_sent = False
    try:
        # Inside the try: a Stop that lands while waiting must still reach the
        # handler below and the cleanup in finally.
        if stream_ready is not None:
            try:
                await asyncio.wait_for(stream_ready.wait(), timeout=10.0)
            except asyncio.TimeoutError:
                logger.warning(
                    "stream subscriber not ready within timeout message_id=%s",
                    message_id,
                )
        async with deadline:
            # aclosing: a cancel that lands on publish closes the generator in
            # this task instead of leaving it to the event loop's finaliser.
            async with contextlib.aclosing(
                generate_answer_json_stream_generator(
                    request=request,
                    conversation_id=conversation_id,
                    message_id=message_id,
                    background_tasks=background_tasks,
                    cancel_event=cancel_event,
                    user_id=user_id,
                )
            ) as chunks:
                async for chunk in chunks:
                    terminal_sent = is_terminal_event(chunk)
                    # Forward SSE-formatted chunks as-is
                    await bus.publish(message_id, chunk)
                    if terminal_sent:
                        release_stop_handle(conversation_id, message_id)
        raise_if_deadline_expired(deadline, deadline_seconds)
    except asyncio.CancelledError as exc:
        # Do not publish error. Cancelled outside the generator (before it
        # started, or on publish), nothing persisted the turn yet; the stop
        # write is idempotent when the generator did. On the publish of the
        # last event the turn is already persisted.
        if not terminal_sent:
            await persist_runner_cancel(message_id, cancel_event, exc)
    except Exception as e:
        # Outer safety net: it fires exactly when the inner handlers did not,
        # so it must persist the marker itself or the turn stays a blank shell.
        error_info = build_error_payload(deadline_error(e, deadline, deadline_seconds))
        with contextlib.suppress(Exception):
            await persist_message_state(
                message_id, error=error_info, **deadline_overrides(deadline)
            )
        await bus.publish(
            message_id,
            error_event(error_info),
        )
    finally:
        if user_id:
            try:
                user = await User.find_by_id(user_id)
                message = await Message.find_by_id(message_id)
                if user and message:
                    token_count = count_tokens_for_texts(message.input, message.output)
                    await consume_tokens_for_user(user, token_count)
            except Exception as consume_error:
                logger.warning(
                    "Failed to apply token usage for streamed generation: %s",
                    consume_error,
                )
        # Signal end-of-data for subscribers
        await bus.close(message_id)
        # Cleanup cancel manager state for this message
        try:
            cm = get_cancel_manager()
            cm.clear_mapping_for(conversation_id, message_id)
            cm.clear(message_id)
        except Exception:
            pass
