"""Request context on spans, the agent root span, kind events, trace ids.

Only the OpenTelemetry API is used here, never the SDK: with telemetry off the
tracer is the API no-op, spans are non recording, trace ids read as ``None``
and :func:`record_kind` only logs. Nothing in this module raises into the
caller.

- :class:`ContextAttributesSpanProcessor` copies the request contextvars kept
  by ``src.utils.error_logger`` (conversation, message, user) onto every span,
  under the names the trace UIs read: ``session.id`` is the
  conversation id, ``user.id`` the user id, never an email.
- :class:`StoppedTurnSpanProcessor` keeps a user Stop out of the error spans:
  the cancellation it raises is not a failure.
- :func:`agent_span` opens the ``invoke_agent`` root of one answer. LangChain
  and LangGraph spans (OpenLLMetry) and the MCP client spans nest under it.
- :func:`record_kind` turns the failure taxonomy (timeout, retry,
  fallback, ..., mcp_load, rag) into a span event plus a WARNING log line.
- :func:`log_turn_latencies` writes one ``turn.latencies`` log line per saved
  turn, the stage timings the message stores in ``metadata.latencies``.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from typing import Any, Dict, Iterator, Optional

from opentelemetry import context as otel_context
from opentelemetry import trace

logger = logging.getLogger(__name__)

TRACER_NAME = "eve.backend"
ROOT_SPAN_NAME = "invoke_agent"

CONVERSATION_ID = "gen_ai.conversation.id"
SESSION_ID = "session.id"
USER_ID = "user.id"
MESSAGE_ID = "eve.message_id"
CANCELLED = "eve.cancelled"
STOPPED = "eve.stopped"
AUTH_FAILURE = "eve.auth.failure"

# What a Stop raises inside the turn: the task cancel, or the close of a stream
# the turn was iterating. Matched on the last segment of ``exception.type``.
_CANCEL_TYPES = frozenset({"CancelledError", "GeneratorExit"})



class _TurnStop:
    """The Stop event of one answer, and whether the answer was saved as stopped."""

    __slots__ = ("event", "persisted")

    def __init__(self, event: Any) -> None:
        self.event = event
        self.persisted = False


# The answer whose spans are ending, bound by agent_span.
_turn_stop: contextvars.ContextVar[Optional[_TurnStop]] = contextvars.ContextVar(
    "eve_turn_stop", default=None
)

# Keys of ``extra`` copied onto a kind event, same set the Mongo log keeps.
_KIND_EXTRA_KEYS = ("signal", "tool", "server", "attempt", "component", "pipeline_stage")
_MAX_DESCRIPTION = 500

# ``metadata.latencies`` keys sent on the ``turn.latencies`` log line, as
# ``eve.latency.<name>_s``. The classic pipeline writes base_generation_latency
# where the agentic one writes generation_latency; a turn has only one of them.
_TURN_LATENCY_KEYS = {
    "total_latency": "total",
    "first_token_latency": "first_token",
    "generation_latency": "generation",
    "base_generation_latency": "generation",
    "rag_decision_latency": "rag_decision",
    "query_embedding_latency": "query_embedding",
    "qdrant_retrieval_latency": "qdrant_retrieval",
    "reranking_latency": "reranking",
}


def get_tracer():
    """Tracer from the provider installed by ``init_telemetry`` (or a test).

    Falls back to the global API tracer, a no-op until a provider is set.
    """
    try:
        from src.observability import _state

        provider = _state.get("tracer_provider")
        if provider is not None:
            return provider.get_tracer(TRACER_NAME)
    except Exception:  # pragma: no cover - defensive
        pass
    return trace.get_tracer(TRACER_NAME)


# ─── trace ids ────────────────────────────────────────────────────────────────


def format_trace_id(span_context: Any) -> Optional[str]:
    """32 lowercase hex chars, or ``None`` for an invalid or missing context."""
    try:
        if span_context is None or not span_context.is_valid:
            return None
        return trace.format_trace_id(span_context.trace_id)
    except Exception:
        return None


def span_trace_id(span: Any) -> Optional[str]:
    """Trace id of ``span`` (``None`` when telemetry is off)."""
    if span is None:
        return None
    try:
        return format_trace_id(span.get_span_context())
    except Exception:
        return None


def current_trace_id() -> Optional[str]:
    """Trace id of the current span, ``None`` outside a trace."""
    return span_trace_id(trace.get_current_span())


# ─── request context on every span ───────────────────────────────────────────


def _request_context() -> tuple:
    """``(conversation_id, message_id, user_id)`` from the error log contextvars.

    Imported lazily: ``error_logger`` imports this module for ``record_kind``.
    """
    from src.utils import error_logger

    return (
        error_logger.conversation_id_context.get(),
        error_logger.message_id_context.get(),
        error_logger.user_id_context.get(),
    )


def _is_user_id(value: Optional[str]) -> bool:
    # user.id carries the Mongo user id; anything shaped like an email stays out.
    return bool(value) and "@" not in str(value)


def context_attributes(
    conversation_id: Optional[str],
    message_id: Optional[str],
    user_id: Optional[str],
) -> Dict[str, str]:
    attributes: Dict[str, str] = {}
    if conversation_id:
        attributes[CONVERSATION_ID] = str(conversation_id)
        attributes[SESSION_ID] = str(conversation_id)
    if message_id:
        attributes[MESSAGE_ID] = str(message_id)
    if _is_user_id(user_id):
        attributes[USER_ID] = str(user_id)
    return attributes


class ContextAttributesSpanProcessor:
    """Stamp conversation, message and user ids on every span at start.

    Duck typed against the SDK ``SpanProcessor`` so this module never imports
    the SDK. A span that sets one of these attributes later (OpenLLMetry sets
    ``gen_ai.conversation.id`` from the LangGraph thread id) overwrites the
    value, which is the same id.
    """

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        try:
            attributes = context_attributes(*_request_context())
            if attributes:
                span.set_attributes(attributes)
        except Exception:  # pragma: no cover - a processor must never break a span
            pass

    def _on_ending(self, span: Any) -> None:
        return None

    def on_end(self, span: Any) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


# ─── agent root span ──────────────────────────────────────────────────────────


def _detach(token: Any) -> None:
    if token is None:
        return
    try:
        otel_context.detach(token)
    except Exception:  # pragma: no cover - detach already swallows and logs
        pass


@contextlib.contextmanager
def child_span(name: str, attributes: Optional[Dict[str, Any]] = None) -> Iterator[Any]:
    """Start ``name`` as the current span and end it on exit.

    Yields the span (a non recording one when telemetry is off, whose trace id
    reads as ``None``). An exception from the body is recorded and re raised;
    a cancellation or a closed generator ends the span with
    ``eve.cancelled=true`` and no error status. Setup failures are swallowed:
    the body always runs.
    """
    span = None
    token = None
    try:
        span = get_tracer().start_span(
            name,
            attributes={k: v for k, v in (attributes or {}).items() if v is not None},
        )
        token = otel_context.attach(trace.set_span_in_context(span))
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("span %s setup failed: %s", name, exc)
    try:
        yield span if span is not None else trace.INVALID_SPAN
    except Exception as exc:
        if span is not None:
            with contextlib.suppress(Exception):
                span.record_exception(exc)
                span.set_status(trace.Status(trace.StatusCode.ERROR, type(exc).__name__))
        raise
    except BaseException:
        if span is not None:
            with contextlib.suppress(Exception):
                span.set_attribute(CANCELLED, True)
        raise
    finally:
        _detach(token)
        if span is not None:
            with contextlib.suppress(Exception):
                span.end()


@contextlib.contextmanager
def agent_span(
    agent_name: str,
    *,
    conversation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    message_id: Optional[str] = None,
    attributes: Optional[Dict[str, Any]] = None,
    stop_event: Any = None,
) -> Iterator[Any]:
    """Open the ``invoke_agent`` root span of one answer and make it current.

    ``agent_name`` goes to ``gen_ai.agent.name``; the ids are set explicitly
    because the span may start before the router has set every contextvar.
    ``stop_event`` is the turn's Stop event: every span that ends inside this
    one reads it through :class:`StoppedTurnSpanProcessor`, and the root is
    marked stopped only after :func:`mark_turn_stopped`.
    """
    span_attributes: Dict[str, Any] = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": agent_name,
        **context_attributes(conversation_id, message_id, user_id),
        **(attributes or {}),
    }
    token = _turn_stop.set(_TurnStop(stop_event)) if stop_event is not None else None
    try:
        with child_span(ROOT_SPAN_NAME, span_attributes) as span:
            yield span
    finally:
        if token is not None:
            # A stream closed by the loop's finaliser ends in another context.
            with contextlib.suppress(ValueError):
                _turn_stop.reset(token)


# ─── a user Stop is not an error ─────────────────────────────────────────────


def stop_requested() -> bool:
    """True when the user pressed Stop on the answer whose span is ending."""
    try:
        turn = _turn_stop.get()
        return turn is not None and turn.event.is_set()
    except Exception:  # pragma: no cover - defensive
        return False


def mark_turn_stopped() -> None:
    """Record that the current answer is saved as stopped (root ``eve.stopped``).

    Called where the turn persists ``stopped=True``: a Stop that lands on the
    final event leaves the answer complete, and its root is not a stopped one.
    """
    turn = _turn_stop.get()
    if turn is not None:
        turn.persisted = True


@contextlib.contextmanager
def cancel_is_stop() -> Iterator[None]:
    """Inside an answer root that emits no final event: a cancel during a Stop
    is a stopped turn.

    For a helper that persists the stop after its root span has ended (the
    agentic stream): the mark must land before the root ends.
    """
    try:
        yield
    except Exception:
        raise
    except BaseException:
        if stop_requested():
            mark_turn_stopped()
        raise


def _turn_persisted_stopped() -> bool:
    turn = _turn_stop.get()
    return turn is not None and turn.persisted


def context_without_stop() -> contextvars.Context:
    """A copy of the current context without the answer's Stop binding.

    For a task that outlives the answer (the history rollup): its spans are
    not the turn's, whatever the Stop does.
    """
    ctx = contextvars.copy_context()
    ctx.run(_turn_stop.set, None)
    return ctx


def _is_cancel_type(value: Any) -> bool:
    return str(value or "").rsplit(".", 1)[-1] in _CANCEL_TYPES


def stopped_span(span: Any, root_stopped: bool = False) -> Any:
    """``span`` as a stopped one, or ``span`` itself when the Stop did not end it.

    The Stop ended it when its only exceptions are cancellations, or when it
    carries ``eve.cancelled``; the answer root only when ``root_stopped`` (the
    turn was saved as stopped). The copy drops
    the cancellation exception events and ``error.type``, clears an error
    status and sets ``eve.stopped``. A span with any other exception keeps its
    error: a model that failed before the Stop still failed.
    """
    from opentelemetry.sdk.trace import ReadableSpan

    exceptions = [e for e in span.events if e.name == "exception"]
    cancels = [
        e for e in exceptions if _is_cancel_type((e.attributes or {}).get("exception.type"))
    ]
    if len(cancels) != len(exceptions):
        return span
    attributes = dict(span.attributes or {})
    is_root = (
        span.name == ROOT_SPAN_NAME
        and getattr(span.instrumentation_scope, "name", None) == TRACER_NAME
    )
    if is_root:
        if not root_stopped:
            return span
    elif not (cancels or attributes.get(CANCELLED)):
        return span
    if _is_cancel_type(attributes.get("error.type")):
        del attributes["error.type"]
    attributes[STOPPED] = True
    status = span.status
    if status.status_code == trace.StatusCode.ERROR:
        status = trace.Status(trace.StatusCode.UNSET)
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attributes,
        events=[e for e in span.events if e not in cancels],
        links=span.links,
        kind=span.kind,
        status=status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


class StoppedTurnSpanProcessor:
    """Export processor wrapper that rewrites the spans a user Stop ended.

    OpenLLMetry marks every ``BaseException`` through the LangGraph stream and
    the LangChain callbacks as ERROR with an exception event, so the Stop's
    ``CancelledError`` and the ``GeneratorExit`` of the closed stream would
    read as failures. ``on_end`` runs in the task that ends the span, where
    :func:`agent_span` bound the Stop event; spans of a turn that was not
    stopped (a shutdown cancel, the deadline) pass through unchanged.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        self._inner.on_start(span, parent_context=parent_context)

    def _on_ending(self, span: Any) -> None:
        on_ending = getattr(self._inner, "_on_ending", None)
        if on_ending is not None:
            on_ending(span)

    def on_end(self, span: Any) -> None:
        try:
            if stop_requested():
                span = stopped_span(span, root_stopped=_turn_persisted_stopped())
        except Exception as exc:  # pragma: no cover - the span still goes out
            logger.debug("stopped span rewrite failed: %s", exc)
        self._inner.on_end(span)

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def set_llm_attributes(
    span: Any, endpoint: Optional[Dict[str, Any]], *, include_answered: bool = True
) -> None:
    """``eve.llm.*`` from a ``build_endpoint_metadata`` payload onto ``span``.

    ``include_answered=False`` when the span starts before the answer exists:
    the payload then only names the endpoint the run starts on.
    """
    if span is None or not endpoint:
        return
    try:
        values = {
            "eve.llm.requested": endpoint.get("requested"),
            "eve.llm.chain": [str(c) for c in (endpoint.get("chain") or [])] or None,
            "eve.llm.answered": endpoint.get("answered") if include_answered else None,
            "eve.fallback_used": (
                bool(endpoint.get("substituted")) if include_answered else None
            ),
        }
        span.set_attributes({k: v for k, v in values.items() if v is not None})
    except Exception:  # pragma: no cover - defensive
        pass


def mark_error(span: Any, exc: BaseException) -> None:
    """Record ``exc`` on ``span`` and set error status, for handled failures."""
    if span is None:
        return
    try:
        span.record_exception(exc)
        span.set_status(trace.Status(trace.StatusCode.ERROR, type(exc).__name__))
    except Exception:  # pragma: no cover - defensive
        pass


def add_span_event(span: Any, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
    if span is None:
        return
    try:
        span.add_event(
            name, {k: v for k, v in (attributes or {}).items() if v is not None}
        )
    except Exception:  # pragma: no cover - defensive
        pass


def note_auth_failure(reason: str) -> None:
    """Set ``eve.auth.failure`` on the request span. Never raises.

    Called where a credential is refused, while the server span is current, so
    a 401 or 403 can be counted by reason. Only a fixed reason, never the token.
    """
    try:
        span = trace.get_current_span()
        if span.is_recording():
            span.set_attribute(AUTH_FAILURE, reason)
    except Exception:  # pragma: no cover - defensive
        pass


def note_feedback(message: Any, *, thumbs: Any = None, hallucination: Any = None) -> None:
    """Put a vote on the request span of the feedback route. Never raises.

    ``eve.feedback.thumbs`` and ``eve.feedback.hallucination`` are ``positive``
    or ``negative``, each only when this request carries it, with
    ``eve.message_id`` and the endpoint that answered (``eve.llm.answered``).
    The written reason is the user's text and stays in Mongo and Langfuse.
    """
    try:
        span = trace.get_current_span()
        if not span.is_recording() or (thumbs is None and hallucination is None):
            return
        metadata = getattr(message, "metadata", None) or {}
        values = {
            "eve.feedback.thumbs": getattr(thumbs, "value", thumbs),
            "eve.feedback.hallucination": getattr(hallucination, "value", hallucination),
            MESSAGE_ID: str(message.id),
            "eve.llm.answered": (metadata.get("endpoint") or {}).get("answered"),
        }
        span.set_attributes({k: v for k, v in values.items() if v is not None})
    except Exception:  # pragma: no cover - defensive
        pass


# ─── kind events ──────────────────────────────────────────────────────────────


def kind_attributes(
    kind: str,
    *,
    node: Optional[str] = None,
    graph: Optional[str] = None,
    source: Optional[str] = None,
    description: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    attributes: Dict[str, Any] = {"eve.kind": kind}
    if node:
        attributes["eve.node"] = str(node)
    if graph:
        attributes["eve.graph"] = str(graph)
    if source:
        attributes["eve.source"] = str(source)
    status = (description or "").strip()[:_MAX_DESCRIPTION]
    if status:
        attributes["eve.description"] = status
    for key in _KIND_EXTRA_KEYS:
        value = (extra or {}).get(key)
        if value is None:
            continue
        attributes[f"eve.{key}"] = (
            value if isinstance(value, (bool, int, float, str)) else str(value)
        )
    return attributes


def record_kind(
    kind: Optional[str],
    node: Optional[str] = None,
    graph: Optional[str] = None,
    source: Optional[str] = None,
    description: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Record a failure ``kind`` as an event on the current span and a WARNING.

    The event is named after the kind (``timeout``, ``run_timeout``,
    ``retry``, ``error_handler``, ``fallback``, ``tool_error``, ``mcp_load``,
    ``rag``) and carries ``eve.kind``, ``eve.node``, ``eve.graph``,
    ``eve.source``, ``eve.description`` and the ``signal``, ``tool``,
    ``server``, ``attempt``, ``component``, ``pipeline_stage`` keys of
    ``extra``. The log line carries the same attributes, so a failure outside
    a trace (MCP discovery before the answer starts) can still be counted.
    Outside a trace only the log line is written. Never raises.
    """
    if not kind:
        return
    try:
        attributes = kind_attributes(
            kind,
            node=node,
            graph=graph,
            source=source,
            description=description,
            extra=extra,
        )
        span = trace.get_current_span()
        if span.is_recording():
            span.add_event(kind, attributes)
        logger.warning(
            "agent kind=%s node=%s graph=%s source=%s: %s",
            kind,
            node or "-",
            graph or "-",
            source or "-",
            attributes.get("eve.description", ""),
            extra={"eve_kind": kind, **attributes},
        )
    except Exception as exc:  # pragma: no cover - never break the caller
        logger.debug("record_kind failed: %s", exc)


def log_turn_latencies(
    message_id: Optional[str],
    latencies: Optional[Dict[str, Any]],
    documents: Optional[list] = None,
    stopped: Optional[bool] = None,
) -> None:
    """Write the stage timings of one saved turn as a ``turn.latencies`` INFO line.

    A log line and not root span attributes: the agentic stream saves the
    message after its ``invoke_agent`` span has ended. Called by
    ``persist_message_state`` for the streams and by the routes that save the
    message themselves. Written only for a save that carries
    ``total_latency``: a turn the user stopped, or one that failed before it
    was timed, has no line. Attributes: ``eve.latency.<name>_s`` per key of
    :data:`_TURN_LATENCY_KEYS` that holds a number, ``eve.message_id``,
    ``eve.rag.documents`` when ``documents`` is given, ``eve.stopped`` when
    set. Never raises.
    """
    try:
        if not latencies or not isinstance(latencies.get("total_latency"), (int, float)):
            return
        attributes: Dict[str, Any] = {}
        for key, name in _TURN_LATENCY_KEYS.items():
            value = latencies.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                attributes[f"eve.latency.{name}_s"] = round(float(value), 6)
        if message_id:
            attributes[MESSAGE_ID] = str(message_id)
        if documents is not None:
            attributes["eve.rag.documents"] = len(documents)
        if stopped is not None:
            attributes[STOPPED] = bool(stopped)
        logger.info(
            "turn.latencies total_s=%.3f",
            attributes["eve.latency.total_s"],
            extra=attributes,
        )
    except Exception as exc:  # pragma: no cover - never break the caller
        logger.debug("log_turn_latencies failed: %s", exc)
