"""What went wrong in a failed MCP call, without "unhandled errors in a TaskGroup".

The MCP client runs each request in an anyio task group, so a failed request
reaches the caller as an ``ExceptionGroup`` whose own text says nothing. Both
ways a tool is called use these helpers: ``McpClientService.call_tool_on_server``
(the direct tool API) and the agent's tool path (``ErrorLoggingInterceptor``).
"""

from __future__ import annotations

from typing import List, Optional

import httpx


def exception_details(exc: BaseException) -> List[str]:
    """Flatten nested ExceptionGroup errors into readable detail lines."""
    details: List[str] = []
    if isinstance(exc, BaseExceptionGroup):
        for sub_exc in exc.exceptions:
            details.extend(exception_details(sub_exc))
    else:
        details.append(f"{type(exc).__name__}: {exc}")
    return details


def http_status(exc: BaseException) -> Optional[int]:
    """HTTP status of the first HTTPStatusError inside ``exc``, if any."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    if isinstance(exc, BaseExceptionGroup):
        for sub_exc in exc.exceptions:
            status = http_status(sub_exc)
            if status is not None:
                return status
    return None


def _leaves(exc: BaseException) -> List[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for sub in exc.exceptions for leaf in _leaves(sub)]
    return [exc]


def describe_call_failure(exc: BaseException) -> str:
    """Why a toolkit call failed, for the user and the model.

    Without the internal gateway URL or the stack; the error log keeps both.
    """
    status = http_status(exc)
    if status == 401:
        return (
            "EVE could not confirm your session for this toolkit (HTTP 401). "
            "Send the message again. If it keeps failing, sign out and in again."
        )
    if status == 403:
        return "Your account is not allowed to use this toolkit (HTTP 403)."
    if status == 404:
        return "This toolkit is not available (HTTP 404)."
    if status == 429:
        return "Too many toolkit calls in a short time (HTTP 429). Wait a moment and try again."
    if status is not None:
        return f"The toolkit could not be reached (HTTP {status}). Try again in a moment."
    leaves = _leaves(exc)
    if any(isinstance(leaf, (httpx.TimeoutException, TimeoutError)) for leaf in leaves):
        return "The toolkit did not answer in time. Try again, or ask for less data."
    if any(isinstance(leaf, (httpx.TransportError, ConnectionError)) for leaf in leaves):
        return "The connection to the toolkit was lost. Try again in a moment."
    return f"The toolkit call failed ({type(leaves[0]).__name__}). Try again in a moment."
