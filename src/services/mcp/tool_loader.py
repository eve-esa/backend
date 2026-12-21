"""MCP tool discovery for the agentic runner."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any, Dict, List, Optional

import httpx

from src.config import MCP_TOOLS_DISCOVERY_FAILURE_TTL
from src.observability.context import child_span
from src.services.agents.core.interceptors import (
    ErrorLoggingInterceptor,
    RepeatGuardInterceptor,
)
from src.services.agents.graphs_bundle import graphs_base_module
from src.services.mcp.artifact_ingestion import ArtifactInterceptor
from src.services.mcp.retrieval_ingestion import RetrievalContextInterceptor
from src.services.mcp.proxy_url import backend_mcp_proxy_url
from src.services.mcp.tool_cache import (
    discovery_retry_at,
    get_or_load_mcp_tools,
    record_discovery_failure,
    record_discovery_success,
    server_identity,
)
from src.services.mcp.user_token_scope import (
    announce_user_token_forwarded,
    forwards_user_token,
)
from src.services.mcp_auth import get_cognito_token_provider
from src.utils.error_logger import persist_policy_event

logger = logging.getLogger(__name__)

# Tool metadata key naming the MCP server row a tool was loaded from.
MCP_SERVER_METADATA_KEY = "eve_mcp_server"

LatencyInterceptor = graphs_base_module().LatencyInterceptor

_mcp_adapters_available = False
try:
    from langchain_mcp_adapters.client import MultiServerMCPClient

    _mcp_adapters_available = True
except Exception:
    MultiServerMCPClient = None  # type: ignore[misc, assignment]


class TracingInterceptor:
    """MCP client span around each tool call, with W3C trace context outbound.

    Outermost interceptor: the ``mcp.call_tool`` span wraps the latency, error
    logging and artifact interceptors and the call itself, and is a child of
    the LangChain tool span when OpenLLMetry is on. ``traceparent`` (and
    ``tracestate`` when set) of that span go into the request headers, which
    the adapter merges into the connection headers of the call. Tool
    arguments never become attributes. With telemetry off the span is non
    recording and nothing is injected.
    """

    async def __call__(self, request: Any, handler: Any) -> Any:
        server_name = getattr(request, "server_name", None) or "unknown"
        tool_name = getattr(request, "name", None) or "unknown"
        with child_span(
            "mcp.call_tool",
            {
                "eve.mcp.server": server_name,
                "gen_ai.tool.name": tool_name,
                "gen_ai.operation.name": "execute_tool",
            },
        ):
            carrier: Dict[str, str] = {}
            try:
                from opentelemetry.propagate import inject

                inject(carrier)
            except Exception:  # pragma: no cover - never block a tool call
                carrier = {}
            if carrier:
                headers = dict(getattr(request, "headers", None) or {})
                headers.update(carrier)
                request = request.override(headers=headers)
            return await handler(request)


class _MCPToolsWithClient(list):
    """A plain ``list`` of tools that also keeps its ``MultiServerMCPClient`` alive.

    ``ArtifactInterceptor.bind_client()`` only holds a *weakref* to the client
    (see ``artifact_ingestion.py``). On the uncached load path nothing else
    keeps the real object alive once ``_discover_mcp_tools_uncached`` returns —
    it would be garbage-collected and ``ArtifactInterceptor._resolve_resource_link``
    would silently give up (``self._client_ref()`` resolves to ``None``) the
    next time a ``ResourceLink`` needs to be read via ``client.session(...)``.
    The TTL cache does hold a strong ref for cached entries, but empty results
    and user-less requests are never cached, so the wrapper is what guarantees
    the client lives at least as long as the tools list the caller holds.

    Subclassing ``list`` (rather than returning a ``(tools, client)`` tuple)
    keeps this a drop-in replacement: callers and tests that compare the result
    with ``==`` against a plain list, or pass it straight into
    ``tools.extend(...)``, are unaffected — only the strong reference on
    ``._mcp_client`` is new.
    """

    def __init__(self, tools: List[Any], client: Any) -> None:
        super().__init__(tools)
        self._mcp_client = client


def _build_mcp_connections(
    mcp_server_configs: List[Any],
    *,
    mcp_proxy_bearer_token: Optional[str],
    cognito_auth_header: Optional[str],
) -> tuple[Dict[str, Any], bool, List[str]]:
    """Build MultiServerMCPClient connection configs from Mongo-backed servers."""
    connections: Dict[str, Any] = {}
    uses_proxy = False
    skipped_missing_url: List[str] = []

    for srv in mcp_server_configs:
        transport = (
            srv.config.transport.value if srv.config.transport else "streamable_http"
        )
        if transport not in ("streamable_http", "sse"):
            raise ValueError(
                f"MCP server {srv.name!r} uses unsupported transport {transport!r}. "
                "Only 'streamable_http' and 'sse' are supported."
            )

        if not srv.config.url:
            logger.warning("Skipping MCP server %r: missing URL in config", srv.name)
            skipped_missing_url.append(srv.name)
            continue

        headers: Dict[str, str] = dict(srv.config.headers or {})
        proxy_http_url = (
            backend_mcp_proxy_url(srv.name) if mcp_proxy_bearer_token else None
        )
        if proxy_http_url:
            uses_proxy = True
            headers["Authorization"] = f"Bearer {mcp_proxy_bearer_token}"
            url = proxy_http_url
        else:
            if cognito_auth_header and "Authorization" not in headers:
                headers["Authorization"] = cognito_auth_header
            # Forward the caller's EVE credential only to a server that calls
            # back into EVE as the user (retrieval: ``X-EVE-Token`` → the
            # server's ``_resolve_eve_token``, so private collections pass the
            # ownership check). The token can manage the user's API keys, so
            # every other server gets none (``user_token_scope``). The
            # connection is cached for ``MCP_TOOLS_CACHE_TTL`` (300 s), well
            # inside the EVE JWT lifetime.
            if mcp_proxy_bearer_token and forwards_user_token(
                name=srv.name,
                user_id=getattr(srv, "user_id", None),
                forward_user_token=getattr(srv, "forward_user_token", None),
            ):
                headers["X-EVE-Token"] = mcp_proxy_bearer_token
                announce_user_token_forwarded(srv.name)
            url = srv.config.url

        connection: Dict[str, Any] = {
            "transport": "streamable_http" if transport == "streamable_http" else "sse",
            "url": url,
            "headers": headers,
        }
        if transport == "streamable_http":
            # AgentCore issues a session id but is stateless: the DELETE that
            # ends the session on close answers 404 and logs a WARNING.
            connection["terminate_on_close"] = False
        connections[srv.name] = connection

    return connections, uses_proxy, skipped_missing_url


def _http_statuses(exc: BaseException) -> set[int]:
    """HTTP statuses in ``exc``, its exception group members, causes and contexts."""
    statuses: set[int] = set()
    pending: List[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, httpx.HTTPStatusError):
            statuses.add(current.response.status_code)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        pending.extend(
            linked
            for linked in (current.__cause__, current.__context__)
            if linked is not None
        )
    return statuses


def _is_shared_failure(exc: BaseException) -> bool:
    """True when discovery failed for every caller: no answer, or a 5xx.

    A 4xx comes back fast, so skipping the server saves nothing, and it can be
    about this caller alone (an expired bearer at the proxy ingress).
    """
    return all(status >= 500 for status in _http_statuses(exc))


async def _report_discovery_failure(
    server_name: str, identity: str, exc: Exception
) -> bool:
    """Log a failed discovery. False when an outage already logged covers it."""
    shared = _is_shared_failure(exc)
    if shared and not record_discovery_failure(identity):
        logger.debug(
            "MCP server %r still fails tool discovery: %s",
            server_name,
            type(exc).__name__,
        )
        return False
    logger.error(
        "Failed to load MCP tools from server %r%s: %s",
        server_name,
        f"; skipping it for {MCP_TOOLS_DISCOVERY_FAILURE_TTL:g} s" if shared else "",
        exc,
        exc_info=True,
    )
    await persist_policy_event(
        policy="mcp_load",
        description=f"Failed to load MCP tools from server {server_name!r}",
        source="mcp_load",
        error=exc,
        extra={"server": server_name},
    )
    return True


def _skip_failed_servers(mcp_server_configs: List[Any]) -> List[Any]:
    """The servers to try: those not inside a discovery failure window."""
    reachable: List[Any] = []
    for srv in mcp_server_configs:
        if discovery_retry_at(server_identity(srv)) is None:
            reachable.append(srv)
            continue
        logger.debug("Skipping MCP server %r: its tool discovery failed recently", srv.name)
    return reachable


async def _discover_mcp_tools_uncached(
    mcp_server_configs: List[Any],
    *,
    mcp_proxy_bearer_token: Optional[str] = None,
) -> tuple[Any, List[Any], bool]:
    """Discover MCP tools from live servers (cache miss path)."""
    mcp_server_configs = _skip_failed_servers(mcp_server_configs)
    if not mcp_server_configs:
        return MultiServerMCPClient({}), [], False
    identities = {srv.name: server_identity(srv) for srv in mcp_server_configs}

    cognito_auth_header: Optional[str] = None
    token_provider = get_cognito_token_provider()
    if token_provider:
        try:
            token = await token_provider.get_token()
            cognito_auth_header = f"Bearer {token}"
        except Exception as exc:
            logger.warning("Failed to obtain Cognito token for MCP auth: %s", exc)

    connections, uses_proxy, skipped_missing_url = _build_mcp_connections(
        mcp_server_configs,
        mcp_proxy_bearer_token=mcp_proxy_bearer_token,
        cognito_auth_header=cognito_auth_header,
    )
    for server_name in skipped_missing_url:
        await persist_policy_event(
            policy="mcp_load",
            description=f"Skipped MCP server {server_name!r}: missing URL",
            source="mcp_load",
            extra={"server": server_name},
        )
    if not connections:
        return MultiServerMCPClient({}), [], uses_proxy

    artifact_interceptor = ArtifactInterceptor()
    client = MultiServerMCPClient(
        connections,
        tool_name_prefix=True,
        # First entry is the outermost wrapper. RetrievalContextInterceptor
        # reads the retrieval_context contextvar at call time, since this
        # client may be cached and reused.
        tool_interceptors=[
            TracingInterceptor(),
            # Outside the repeat guard, so the guard hashes the raw server
            # result: the stub it writes names a new artifact on every call,
            # and identical calls that return a file would never repeat. A
            # refused call returns text only, which this passes through. It
            # turns file blocks into markdown stubs and rewrites file paths in
            # the tool text, never a retrieval payload, so it does not change
            # what RetrievalContextInterceptor reads.
            artifact_interceptor,
            # Before the call is timed, logged or sent: a refused repeat
            # never reaches the server.
            RepeatGuardInterceptor(),
            LatencyInterceptor(),
            ErrorLoggingInterceptor(),
            RetrievalContextInterceptor(),
        ],
    )
    # The interceptor reads the artifact_context contextvar at call time (never
    # at construction): this client instance may be cached and reused for many
    # tool calls across requests, and each call must land on the context of the
    # request that made it.
    artifact_interceptor.bind_client(client)

    async def _load_one(server_name: str) -> tuple[str, Optional[List[Any]], bool]:
        """``(name, tools or None, whether a failure was logged)``."""
        try:
            server_tools = await client.get_tools(server_name=server_name)
        except Exception as exc:
            logged = await _report_discovery_failure(
                server_name, identities[server_name], exc
            )
            return server_name, None, logged
        down_for = record_discovery_success(identities[server_name])
        if down_for is not None:
            logger.info(
                "MCP server %r answers tool discovery again after %.0f s",
                server_name,
                down_for,
            )
        # The stream frames name the server from this stamp, not from the
        # tool name prefix (`eve_retrieval_retrieve` has two underscores).
        for tool in server_tools:
            with contextlib.suppress(Exception):
                tool.metadata = {
                    **(getattr(tool, "metadata", None) or {}),
                    MCP_SERVER_METADATA_KEY: server_name,
                }
        logger.info(
            "Loaded %d MCP tool(s) from server %r: %s",
            len(server_tools),
            server_name,
            [t.name for t in server_tools],
        )
        return server_name, server_tools, False

    results = await asyncio.gather(
        *[_load_one(server_name) for server_name in connections]
    )

    tools: List[Any] = []
    failed_servers: List[str] = []
    failure_logged = False
    for server_name, server_tools, logged in results:
        failure_logged = failure_logged or logged
        if server_tools is not None:
            tools.extend(server_tools)
        else:
            failed_servers.append(server_name)

    if tools:
        logger.info(
            "Loaded %d MCP tool(s) total from %d/%d MCP server(s)",
            len(tools),
            len(connections) - len(failed_servers),
            len(connections),
        )
    elif failed_servers and failure_logged:
        logger.warning(
            "No MCP tools loaded; all %d configured server(s) failed: %s",
            len(failed_servers),
            failed_servers,
        )
    # Wrap (rather than return the bare list) so `client` — and therefore the
    # weakref `artifact_interceptor` holds on it — survives at least as long as
    # whatever the caller does with `tools` (see _MCPToolsWithClient docstring).
    return client, _MCPToolsWithClient(tools, client), uses_proxy


async def load_mcp_tools_for_servers(
    mcp_server_configs: List[Any],
    *,
    mcp_proxy_bearer_token: Optional[str] = None,
    mcp_user_id: Optional[str] = None,
) -> List[Any]:
    """Connect to MCP servers and load tools, using the in-process cache when possible."""
    if not _mcp_adapters_available or not mcp_server_configs:
        return []

    return await get_or_load_mcp_tools(
        user_id=mcp_user_id,
        configs=mcp_server_configs,
        mcp_proxy_bearer_token=mcp_proxy_bearer_token,
        loader=lambda: _discover_mcp_tools_uncached(
            mcp_server_configs,
            mcp_proxy_bearer_token=mcp_proxy_bearer_token,
        ),
    )
