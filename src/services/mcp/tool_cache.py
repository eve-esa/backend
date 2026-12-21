"""In-process TTL cache for agentic MCP tool discovery.

Caches ``(MultiServerMCPClient, tools)`` so repeat agentic requests skip
per-server ``get_tools()`` round-trips. Mirrors the locking/TTL pattern in
``mcp_proxy._server_url_cache``.

A server whose discovery fails is skipped for ``MCP_TOOLS_DISCOVERY_FAILURE_TTL``
by every turn in the process, whatever the user: a down server would otherwise
cost its full timeout on each turn. The loader decides which failures count
(``tool_loader._is_shared_failure``).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, List, Optional

from src.config import MCP_TOOLS_CACHE_TTL, MCP_TOOLS_DISCOVERY_FAILURE_TTL

_mcp_tools_cache: dict[str, McpToolsCacheEntry] = {}
_mcp_tools_locks: dict[str, asyncio.Lock] = {}
_registry_lock = asyncio.Lock()
# Keyed by ``server_identity``. An entry stays until the server answers again,
# so a server that is still down when its window ends does not log a new outage.
_discovery_failures: dict[str, DiscoveryFailure] = {}


@dataclass
class McpToolsCacheEntry:
    client: Any
    tools: list
    expiry: float
    uses_proxy: bool


@dataclass
class DiscoveryFailure:
    since: float  # monotonic time of the first failure of this outage
    retry_at: float  # monotonic time before which discovery skips the server


def server_identity(srv: Any) -> str:
    """The server as discovery reaches it: name, URL and transport.

    A changed URL is a new identity, so an edited row is tried at once.
    """
    transport = (
        srv.config.transport.value if srv.config.transport else "streamable_http"
    )
    return f"{srv.name}:{srv.config.url}:{transport}"


def build_mcp_tools_cache_key(user_id: str, configs: list) -> str:
    """Stable cache key from user id and resolved server configs."""
    parts = [server_identity(srv) for srv in sorted(configs, key=lambda s: s.name)]
    return f"{user_id}|" + "|".join(parts)


def discovery_retry_at(identity: str) -> Optional[float]:
    """When a failed server may be tried again, or None if it is not skipped."""
    failure = _discovery_failures.get(identity)
    if failure is None or time.monotonic() >= failure.retry_at:
        return None
    return failure.retry_at


def record_discovery_failure(identity: str) -> bool:
    """Skip the server for the failure window. True when an outage starts."""
    now = time.monotonic()
    retry_at = now + MCP_TOOLS_DISCOVERY_FAILURE_TTL
    failure = _discovery_failures.get(identity)
    if failure is None:
        _discovery_failures[identity] = DiscoveryFailure(since=now, retry_at=retry_at)
        return True
    failure.retry_at = retry_at
    return False


def record_discovery_success(identity: str) -> Optional[float]:
    """End the server's outage: the seconds it lasted, or None if there was none."""
    failure = _discovery_failures.pop(identity, None)
    if failure is None:
        return None
    return time.monotonic() - failure.since


def unavailable_servers(configs: list) -> list[str]:
    """Names of the servers in ``configs`` inside a discovery failure window."""
    return sorted(
        srv.name for srv in configs if discovery_retry_at(server_identity(srv)) is not None
    )


def _earliest_retry_at(configs: list) -> Optional[float]:
    retries = [discovery_retry_at(server_identity(srv)) for srv in configs]
    pending = [retry_at for retry_at in retries if retry_at is not None]
    return min(pending) if pending else None


def refresh_proxy_bearer_token(client: Any, bearer_token: str) -> None:
    """Update proxy ingress Authorization on cached connection configs."""
    auth_header = f"Bearer {bearer_token}"
    for conn in client.connections.values():
        headers = conn.get("headers")
        if headers is None:
            conn["headers"] = {"Authorization": auth_header}
        else:
            headers["Authorization"] = auth_header


def clear_mcp_tool_cache() -> None:
    """Reset the in-process cache (used by tests and hot reload)."""
    _mcp_tools_cache.clear()
    _mcp_tools_locks.clear()
    _discovery_failures.clear()


def _get_cached_entry(cache_key: str) -> Optional[McpToolsCacheEntry]:
    entry = _mcp_tools_cache.get(cache_key)
    if entry is None:
        return None
    if time.monotonic() >= entry.expiry:
        _mcp_tools_cache.pop(cache_key, None)
        return None
    return entry


def _return_cached_tools(
    entry: McpToolsCacheEntry,
    mcp_proxy_bearer_token: Optional[str],
) -> List[Any]:
    if entry.uses_proxy and mcp_proxy_bearer_token:
        refresh_proxy_bearer_token(entry.client, mcp_proxy_bearer_token)
    return entry.tools


async def _get_lock(cache_key: str) -> asyncio.Lock:
    if cache_key not in _mcp_tools_locks:
        async with _registry_lock:
            if cache_key not in _mcp_tools_locks:
                _mcp_tools_locks[cache_key] = asyncio.Lock()
    return _mcp_tools_locks[cache_key]


def _store_entry(
    cache_key: str,
    client: Any,
    tools: list,
    *,
    uses_proxy: bool,
    expires_by: Optional[float] = None,
) -> None:
    expiry = time.monotonic() + MCP_TOOLS_CACHE_TTL
    if expires_by is not None:
        expiry = min(expiry, expires_by)
    _mcp_tools_cache[cache_key] = McpToolsCacheEntry(
        client=client,
        tools=tools,
        expiry=expiry,
        uses_proxy=uses_proxy,
    )


async def get_or_load_mcp_tools(
    *,
    user_id: Optional[str],
    configs: list,
    mcp_proxy_bearer_token: Optional[str],
    loader: Callable[[], Awaitable[tuple[Any, list, bool]]],
) -> List[Any]:
    """Return cached tools or invoke ``loader`` to discover and cache them.

    ``loader`` must return ``(client, tools, uses_proxy)``. Empty tool lists
    are not cached so transient failures can be retried on the next request.
    A list that lacks a failed server expires when that server's failure window
    ends, so its tools come back then rather than after ``MCP_TOOLS_CACHE_TTL``.
    """
    if not user_id or not configs:
        _client, tools, _uses_proxy = await loader()
        return tools

    cache_key = build_mcp_tools_cache_key(user_id, configs)
    entry = _get_cached_entry(cache_key)
    if entry is not None:
        return _return_cached_tools(entry, mcp_proxy_bearer_token)

    lock = await _get_lock(cache_key)
    async with lock:
        entry = _get_cached_entry(cache_key)
        if entry is not None:
            return _return_cached_tools(entry, mcp_proxy_bearer_token)

        client, tools, uses_proxy = await loader()
        if tools:
            _store_entry(
                cache_key,
                client,
                tools,
                uses_proxy=uses_proxy,
                expires_by=_earliest_retry_at(configs),
            )
        return tools
