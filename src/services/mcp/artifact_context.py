"""Per-request context for MCP artifact ingestion.

``ArtifactInterceptor`` (see ``artifact_ingestion.py``) is constructed once per
``MultiServerMCPClient`` — which may be reused across requests/users — so it
must never read per-request state (who's asking, which conversation/message)
from its own constructor or instance attributes. Instead, each entry point
that runs the agentic pipeline stashes the current request's identity in this
module's ``contextvars.ContextVar`` before invoking the graph, and the
interceptor reads it back at tool-call time. Native to asyncio: each task gets
its own copy, so concurrent requests never see each other's context.
"""

import contextlib
import contextvars
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ArtifactRequestContext:
    """Identity of the request currently running the agentic pipeline.

    ``collected_artifact_ids`` is mutated in place by the interceptor as it
    persists artifacts, so callers can read it back after the run completes
    (before the context is reset) to link them onto the Message.
    """

    user_id: str
    conversation_id: Optional[str] = None
    message_id: Optional[str] = None
    collected_artifact_ids: List[str] = field(default_factory=list)
    # Filename of each file a tool returned in this turn, to its artifact id.
    # The model sometimes links a tool image by its bare filename; the runner
    # rewrites that link to ``/artifacts/{id}``. Names are unique within the
    # turn: the interceptor gives a repeated name a ``-2`` suffix.
    collected_artifact_files: Dict[str, str] = field(default_factory=dict)
    # Stored content type of each artifact of this turn, by id. The runner
    # draws a link as an image only for the raster types the chat embeds.
    collected_artifact_types: Dict[str, str] = field(default_factory=dict)
    # Ids whose stub reached the model as a markdown line: files a tool
    # returned to show. A file folded into the tool's JSON ``path`` is data
    # for the next step and is not listed.
    shown_artifact_ids: List[str] = field(default_factory=list)
    # The live sandbox, set by the runner once the turn has one. The
    # interceptor uploads each new MCP file there. None when the turn has
    # no sandbox. Not set in ``set_artifact_context``: the sandbox is
    # acquired later.
    sandbox_backend: Any = None
    # Only conversation document files confirmed present in this turn's sandbox.
    document_paths: frozenset[str] = frozenset()
    # Storage cap for this turn, loaded once. ``storage_cap_loaded`` tells a
    # missing cap (unlimited) apart from "not loaded yet".
    storage_cap: Optional[int] = None
    storage_cap_loaded: bool = False
    # Set when a tool file was not stored because the user is over quota.
    # The runner sends one notice from these numbers.
    storage_quota_exceeded: bool = False
    storage_used_bytes: int = 0
    storage_max_bytes: int = 0


_artifact_context: contextvars.ContextVar[Optional[ArtifactRequestContext]] = (
    contextvars.ContextVar("artifact_context", default=None)
)


def set_artifact_context(
    user_id: str,
    conversation_id: Optional[str] = None,
    message_id: Optional[str] = None,
) -> Tuple[ArtifactRequestContext, contextvars.Token]:
    """Start an artifact context for the current task; returns (context, reset token).

    Callers MUST reset with the returned token (typically in a ``finally``
    block) once the agentic run completes, regardless of outcome.
    """
    ctx = ArtifactRequestContext(
        user_id=user_id, conversation_id=conversation_id, message_id=message_id
    )
    token = _artifact_context.set(ctx)
    return ctx, token


def get_artifact_context() -> Optional[ArtifactRequestContext]:
    """Return the current task's artifact context, or None if unset.

    None means "no context" — the interceptor treats this as passthrough
    (e.g. a tool call made outside the agentic pipeline, or in a test that
    doesn't set one up).
    """
    return _artifact_context.get()


def reset_artifact_context(token: contextvars.Token) -> None:
    """Reset the contextvar to its state before the matching ``set_artifact_context``.

    Tolerates a token from another Context, same as ``reset_retrieval_context``.
    """
    try:
        _artifact_context.reset(token)
    except ValueError:
        logger.debug("artifact_context reset skipped: token from another Context")


@contextlib.contextmanager
def artifact_context(
    user_id: str,
    conversation_id: Optional[str] = None,
    message_id: Optional[str] = None,
) -> Iterator[ArtifactRequestContext]:
    """Context manager form of set/reset, for callers that prefer ``with``."""
    ctx, token = set_artifact_context(
        user_id, conversation_id=conversation_id, message_id=message_id
    )
    try:
        yield ctx
    finally:
        reset_artifact_context(token)
