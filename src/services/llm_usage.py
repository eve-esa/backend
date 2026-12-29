"""One ``llm_usage`` document per model call, so real LLM cost can be measured.

Every chat client ``LLMManager`` builds carries one :class:`LlmUsageCallback`
for its endpoint, so every path that calls a model writes a row: agent steps,
subagents, summarization, the classic answer, the RAG decision, the
hallucination check, document overviews. The ``/v1`` gateway writes its rows
from ``openai_usage.track_usage``.

A row::

    timestamp     call start, UTC
    user_id       None for a call no user made
    api_key_id    the ``eve_`` key of the request; None for a signed-in user
    message_id    Message.metadata.endpoint there says which endpoint was asked for
    purpose       why the model was called; see :func:`resolve_purpose`
    endpoint      our llm_type, or "custom" for a user's own model
    status        ok | error | cancelled
    response      {"model", "usage"} as the provider sent them; None when it sent none
    cost_nano_usd what the call cost, in nano-USD, from ``model_prices``; 0 when unpriced

Writing a row also charges its cost to the user's model budget
(``token_rate_limiter.charge_spend``), except gateway rows: the gateway
charges through its reservation.

``response.usage`` is the provider's OpenAI ``usage`` object, unchanged, so a
provider-specific key (Mistral's ``service_tier``) is kept. vLLM and JSC
send only ``prompt_tokens``, ``completion_tokens`` and ``total_tokens``;
``prompt_tokens_details.cached_tokens`` is there only when the provider
reports it.

Name a call site's purpose with :func:`llm_purpose`. A call with no name is
stored as ``"unlabelled"``: that value is how a missed call site shows up.
"""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.runnables import RunnableConfig, ensure_config

from src.database.mongo import get_collection
from src.observability.metrics import record_llm_cost
from src.services.api_key_usage import add_tokens, note_model
from src.services.model_prices import call_cost_nano_usd
from src.utils.error_logger import (
    api_key_id_context,
    message_id_context,
    user_id_context,
)

logger = logging.getLogger(__name__)

LLM_USAGE_COLLECTION = "llm_usage"

# Config metadata key a call site sets through llm_purpose(). Metadata is
# inherited by child runs, so a label on a chain or a graph reaches the model
# calls inside it.
PURPOSE_METADATA_KEY = "llm_purpose"
UNLABELLED = "unlabelled"
GATEWAY = "gateway"

# LangGraph node names of a model step: ``model`` in the deep agent and
# create_agent graphs, ``agent`` / ``agent_fallback`` in the react graph.
_AGENT_NODES = frozenset({"model", "agent", "agent_fallback", "call_model"})

STATUS_OK = "ok"
STATUS_ERROR = "error"
STATUS_CANCELLED = "cancelled"

# A streamed call's provider ``usage``. LangChain keeps only its own
# usage_metadata, which renames the fields and drops unknown keys, and
# llm_output, which a stream does not fill. ReasoningChatOpenAI notes a
# chunk's usage here while converting it. LangChain then hands that chunk to
# ``on_llm_new_token`` in the same task, where the callback takes the value
# under the run's id. That holds for ``astream`` and for ``agenerate``, which
# streams in a gathered task of its own when a graph streams messages.
_provider_usage: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "llm_provider_usage", default=None
)


# Runs started inside one ``agenerate`` call, so the client can end the ones
# LangChain leaves open. See :func:`end_open_runs`.
_started_runs: ContextVar[Optional[List[Tuple["LlmUsageCallback", UUID]]]] = ContextVar(
    "llm_started_runs", default=None
)


def llm_purpose(purpose: str, config: Optional[RunnableConfig] = None) -> RunnableConfig:
    """Config that labels the model calls it reaches with *purpose*.

    Pass it as ``config=`` to ``ainvoke`` / ``astream`` of a model, a chain or a
    graph. It starts from the running config, so a call inside a graph node
    keeps its callbacks and the node's metadata.
    """
    merged = ensure_config(config)
    merged["metadata"] = {**(merged.get("metadata") or {}), PURPOSE_METADATA_KEY: purpose}
    return merged


def resolve_purpose(metadata: Optional[Mapping[str, Any]]) -> str:
    """Why a model was called, from its run metadata.

    In order: the label a call site set with :func:`llm_purpose`; the
    ``lc_source`` LangChain middleware sets on its own calls (``summarization``,
    ``tool_selection``); ``subagent`` for a deepagents ``task`` call;
    ``agent_step`` for a graph's model node; ``agent:<node>`` for another node;
    else ``unlabelled``.
    """
    md = metadata or {}
    explicit = md.get(PURPOSE_METADATA_KEY)
    if isinstance(explicit, str) and explicit:
        return explicit
    source = md.get("lc_source")
    if isinstance(source, str) and source:
        return source
    if md.get("lc_subagent_tool_call_id"):
        return "subagent"
    node = md.get("langgraph_node")
    if isinstance(node, str) and node:
        return "agent_step" if node in _AGENT_NODES else f"agent:{node}"
    return UNLABELLED


def _without_nones(value: Any) -> Any:
    """``value`` without the None fields an SDK model dump adds for keys the provider did not send."""
    if isinstance(value, Mapping):
        return {k: _without_nones(v) for k, v in value.items() if v is not None}
    return value


def note_provider_usage(model: Any, usage: Any) -> None:
    """Note a stream chunk's provider ``usage`` for the callback; called by the chat client."""
    if not usage:
        return
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump(warnings=False)
    if not isinstance(usage, Mapping):
        return
    _provider_usage.set(
        {"model": model if isinstance(model, str) else None, "usage": _without_nones(usage)}
    )


def track_started_runs() -> Tuple[List[Tuple["LlmUsageCallback", UUID]], Any]:
    """Start collecting the runs this context starts; returns the list and a reset token."""
    started: List[Tuple["LlmUsageCallback", UUID]] = []
    return started, _started_runs.set(started)


def stop_tracking_runs(token: Any) -> None:
    _started_runs.reset(token)


def end_open_runs(started: List[Tuple["LlmUsageCallback", UUID]], error: BaseException) -> None:
    """Write a row for each run in *started* that has not ended.

    ``BaseChatModel.agenerate`` calls ``on_llm_end`` / ``on_llm_error`` only
    after its ``asyncio.gather`` returns. When the task awaiting it is
    cancelled (Stop, a turn deadline, a client disconnect) neither runs: the
    row would never be written and the run would stay in ``_runs``. A run
    that already ended is skipped.
    """
    cancelled = isinstance(error, (asyncio.CancelledError, GeneratorExit))
    for callback, run_id in started:
        callback._finish(run_id, STATUS_CANCELLED if cancelled else STATUS_ERROR, None)


def _take_provider_usage() -> Optional[Dict[str, Any]]:
    value = _provider_usage.get()
    if value is not None:
        _provider_usage.set(None)
    return value


def _usage_from_result(response: Optional[LLMResult]) -> Optional[Dict[str, Any]]:
    """A non-streamed call's ``usage``: ``llm_output`` holds the provider's object."""
    output = getattr(response, "llm_output", None) or {}
    usage = output.get("token_usage")
    if not usage:
        return None
    return {"model": output.get("model_name"), "usage": _without_nones(usage)}


# ── writing ─────────────────────────────────────────────────────────────────

_pending: set = set()
_loop: Optional[asyncio.AbstractEventLoop] = None


async def _insert(row: Dict[str, Any], charge: bool = False) -> None:
    try:
        await get_collection(LLM_USAGE_COLLECTION).insert_one(row)
    except Exception as exc:
        logger.warning("llm_usage: failed to record purpose=%s: %s", row.get("purpose"), exc)
    if not charge:
        return
    try:
        # Late: the budget module imports plans and config; keep this module light.
        from src.services.token_rate_limiter import charge_spend

        await charge_spend(
            row.get("user_id"), int(row.get("cost_nano_usd") or 0), row.get("timestamp")
        )
    except Exception as exc:
        logger.warning("llm_usage: failed to charge purpose=%s: %s", row.get("purpose"), exc)
    # Apart from the charge: a failed charge must not lose the key's token count.
    try:
        usage = (row.get("response") or {}).get("usage") or {}
        await add_tokens(int(usage.get("total_tokens") or 0))
    except Exception as exc:
        logger.warning("llm_usage: failed to count key tokens purpose=%s: %s", row.get("purpose"), exc)


def write_row(row: Dict[str, Any], *, charge: bool = False) -> None:
    """Insert *row* in the background; the model call never waits for MongoDB.

    With *charge*, the row's cost is then added to the user's budget, and its
    tokens to the API key's call row. The ``eve.llm.cost`` metric counts every
    priced row, gateway rows too.

    A synchronous model call made in a worker thread has no event loop: the
    row goes to the loop the last row was written from.
    """
    global _loop
    record_llm_cost(
        row.get("endpoint"), row.get("purpose") or UNLABELLED, int(row.get("cost_nano_usd") or 0)
    )
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None:
        _loop = loop
        task = loop.create_task(_insert(row, charge))
        _pending.add(task)
        task.add_done_callback(_pending.discard)
        return
    if _loop is not None and _loop.is_running():
        asyncio.run_coroutine_threadsafe(_insert(row, charge), _loop)
        return
    logger.warning("llm_usage: no event loop, row dropped purpose=%s", row.get("purpose"))


async def drain() -> None:
    """Wait for the rows still being written, at shutdown."""
    if _pending:
        await asyncio.gather(*list(_pending), return_exceptions=True)


def usage_row(
    *,
    timestamp: datetime,
    purpose: str,
    endpoint: Optional[str],
    status: str,
    response: Optional[Dict[str, Any]],
    user_id: Optional[str] = None,
    api_key_id: Optional[str] = None,
    message_id: Optional[str] = None,
    cost_nano_usd: int = 0,
) -> Dict[str, Any]:
    return {
        "timestamp": timestamp,
        "user_id": user_id,
        "api_key_id": api_key_id,
        "message_id": message_id,
        "purpose": purpose,
        "endpoint": endpoint,
        "status": status,
        "response": response,
        "cost_nano_usd": int(cost_nano_usd),
    }


# ── the callback ────────────────────────────────────────────────────────────


class LlmUsageCallback(BaseCallbackHandler):
    """Writes one ``llm_usage`` row per model call of the client it is attached to.

    ``run_inline``: called in the caller's context, which holds the request's
    user, API key and message.
    """

    run_inline = True
    raise_error = False

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self._runs: Dict[UUID, Dict[str, Any]] = {}

    def _start(self, run_id: UUID, metadata: Optional[Mapping[str, Any]], kwargs: Mapping[str, Any]) -> None:
        # A value an earlier call left in this context is not this call's.
        _provider_usage.set(None)
        params = kwargs.get("invocation_params") or {}
        self._runs[run_id] = {
            "timestamp": datetime.now(timezone.utc),
            "purpose": resolve_purpose(metadata),
            "model": params.get("model") or params.get("model_name"),
            "user_id": user_id_context.get(),
            "api_key_id": api_key_id_context.get(),
            "message_id": message_id_context.get(),
        }
        started = _started_runs.get()
        if started is not None:
            started.append((self, run_id))

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        self._start(run_id, metadata, kwargs)

    def on_llm_start(self, serialized, prompts, *, run_id, metadata=None, **kwargs):
        self._start(run_id, metadata, kwargs)

    def on_llm_new_token(self, token: str, *, run_id: UUID, **kwargs: Any) -> None:
        noted = _take_provider_usage()
        run = self._runs.get(run_id)
        if noted is not None and run is not None:
            run["provider"] = noted

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, STATUS_OK, response)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        cancelled = isinstance(error, (asyncio.CancelledError, GeneratorExit))
        self._finish(run_id, STATUS_CANCELLED if cancelled else STATUS_ERROR, kwargs.get("response"))

    def _finish(self, run_id: UUID, status: str, response: Optional[LLMResult]) -> None:
        try:
            noted = _take_provider_usage()
            run = self._runs.pop(run_id, None)
            if run is None:
                return
            provider = run.get("provider") or noted or _usage_from_result(response)
            if provider is not None and not provider.get("model"):
                provider["model"] = run["model"]
            write_row(
                usage_row(
                    timestamp=run["timestamp"],
                    purpose=run["purpose"],
                    endpoint=self.endpoint,
                    status=status,
                    response=provider,
                    user_id=run["user_id"],
                    api_key_id=run["api_key_id"],
                    message_id=run["message_id"],
                    cost_nano_usd=call_cost_nano_usd(
                        self.endpoint, (provider or {}).get("usage")
                    ),
                ),
                charge=True,
            )
            # A call made with an API key also lists the model on that call's row.
            note_model((provider or {}).get("model") or run["model"])
        except Exception:
            logger.warning("llm_usage: could not build the row", exc_info=True)
