"""A turn's toolkit calls keep working when the login token expires midway.

The turn gets a signed pass (user, turn, scope, expiry). It works for one user,
only at the MCP gateway (``/mcp/*``) and ``POST /retrieve``, and until the
longest time a turn may run. Nothing is stored.
"""

import base64
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials

from src.middlewares import auth
from src.services.agents.core.interceptors import ErrorLoggingInterceptor, ToolkitCallError
from src.services.approval import ApprovalPending
from src.services.mcp import proxy_url, toolkit_pass
from src.services.mcp.call_errors import describe_call_failure
from src.utils.error_logger import message_id_context, user_id_context
from src.utils.redaction import redact_secrets

pytestmark = pytest.mark.no_db

_USER = "6ac1aaaaaaaaaaaaaaaaaaaa"
_LOGIN = "login.token.value"
_SECRET = "s" * 48


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setattr(toolkit_pass, "TOOLKIT_PASS_SECRET", _SECRET)
    monkeypatch.setattr(toolkit_pass, "AGENTIC_TURN_DEADLINE", 1800)
    monkeypatch.setattr(toolkit_pass, "mcp_gateway_configured", lambda: True)
    monkeypatch.setattr(toolkit_pass, "_warned_unset", False)
    monkeypatch.setattr(auth, "assert_user_approved", AsyncMock())
    # A login token is only good until it expires; a pass is never a login token.
    monkeypatch.setattr(
        auth, "verify_access_token", AsyncMock(side_effect=PermissionError("expired"))
    )


def _claims(token):
    body = token[len(toolkit_pass.PASS_PREFIX):].split(".")[0]
    return json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))


def _credentials(token):
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


# ── issuing ────────────────────────────────────────────────────────────────────


def test_a_login_token_is_replaced_by_a_signed_pass_for_the_turn():
    reset = message_id_context.set("6ac1bbbbbbbbbbbbbbbbbbbb")
    try:
        before = int(time.time())
        token = toolkit_pass.toolkit_token_for_turn(_LOGIN, _USER)
    finally:
        message_id_context.reset(reset)

    assert toolkit_pass.is_toolkit_pass(token)
    claims = _claims(token)
    assert claims["u"] == _USER
    assert claims["t"] == "6ac1bbbbbbbbbbbbbbbbbbbb"
    assert claims["s"] == "toolkit"
    # The turn's own deadline plus the margin, read from the setting.
    assert before + 1800 + 60 <= claims["exp"] <= int(time.time()) + 1860


def test_the_lifetime_follows_the_turn_deadline(monkeypatch):
    monkeypatch.setattr(toolkit_pass, "AGENTIC_TURN_DEADLINE", 600)
    claims = _claims(toolkit_pass.issue_toolkit_pass(_USER, "t", now=1000))
    assert claims["exp"] == 1000 + 600 + toolkit_pass.MARGIN_S


@pytest.mark.parametrize(
    ("token", "user_id"), [("eve_" + "a" * 64, _USER), (None, _USER), (_LOGIN, None)]
)
def test_an_api_key_or_a_missing_caller_is_left_alone(token, user_id):
    assert toolkit_pass.toolkit_token_for_turn(token, user_id) == token


@pytest.mark.parametrize(
    ("internal", "public", "configured"),
    [("", "", False), (" ", None, False), ("http://backend:8000", "", True), ("", "https://eve/api", True)],
)
def test_the_gateway_counts_as_configured_with_either_base_url(
    monkeypatch, internal, public, configured
):
    monkeypatch.setattr(proxy_url, "MCP_PROXY_INTERNAL_BASE_URL", internal)
    monkeypatch.setattr(proxy_url, "MCP_PROXY_BASE_URL", public)
    assert proxy_url.mcp_gateway_configured() is configured
    assert (proxy_url.backend_mcp_proxy_url("effis") is not None) is configured


def test_without_a_gateway_the_login_token_is_kept(monkeypatch):
    monkeypatch.setattr(toolkit_pass, "mcp_gateway_configured", lambda: False)
    assert toolkit_pass.toolkit_token_for_turn(_LOGIN, _USER) == _LOGIN


@pytest.mark.parametrize("secret", ["", "short"])
def test_without_a_secret_the_login_token_is_kept_and_it_warns_once(
    monkeypatch, caplog, secret
):
    monkeypatch.setattr(toolkit_pass, "TOOLKIT_PASS_SECRET", secret)
    assert toolkit_pass.toolkit_token_for_turn(_LOGIN, _USER) == _LOGIN
    assert toolkit_pass.toolkit_token_for_turn(_LOGIN, _USER) == _LOGIN
    assert caplog.text.count("toolkit_pass.disabled") == 1
    assert _LOGIN not in caplog.text


# ── where it is accepted ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_gateway_and_retrieve_take_it_after_the_login_token_expired():
    token = toolkit_pass.toolkit_token_for_turn(_LOGIN, _USER)
    principal = await auth.resolve_toolkit_principal(token)
    assert (principal.user_id, principal.caller_type()) == (_USER, "login")
    user = SimpleNamespace(id=_USER)
    with patch.object(auth.User, "find_by_id", AsyncMock(return_value=user)):
        assert await auth.get_toolkit_user(_credentials(token)) is user
    with pytest.raises(PermissionError):
        await auth.resolve_toolkit_principal(_LOGIN)


@pytest.mark.asyncio
async def test_a_pass_sets_the_user_for_model_calls_logs_and_traces():
    token = toolkit_pass.issue_toolkit_pass(_USER, "turn")
    user = SimpleNamespace(id=_USER)
    user_id_context.set(None)
    with patch.object(auth.User, "find_by_id", AsyncMock(return_value=user)):
        await auth.get_toolkit_user(_credentials(token))
    # llm_usage rows, error logs and traces read the user from this context.
    assert user_id_context.get() == _USER


@pytest.mark.asyncio
async def test_a_pass_finds_a_user_the_secondary_does_not_hold_yet():
    token = toolkit_pass.issue_toolkit_pass(_USER, "turn")
    user = SimpleNamespace(id=_USER)
    on_primary = AsyncMock(return_value=user)
    with (
        patch.object(auth.User, "find_by_id", AsyncMock(return_value=None)),
        patch.object(auth.User, "find_by_id_on_primary", on_primary),
    ):
        assert await auth.get_toolkit_user(_credentials(token)) is user
    on_primary.assert_awaited_once_with(_USER)


@pytest.mark.asyncio
async def test_a_pass_for_a_deleted_user_is_refused():
    token = toolkit_pass.issue_toolkit_pass(_USER, "turn")
    with (
        patch.object(auth.User, "find_by_id", AsyncMock(return_value=None)),
        patch.object(auth.User, "find_by_id_on_primary", AsyncMock(return_value=None)),
        pytest.raises(HTTPException) as refused,
    ):
        await auth.get_toolkit_user(_credentials(token))
    assert refused.value.status_code == 401


@pytest.mark.asyncio
async def test_every_other_route_refuses_it():
    token = toolkit_pass.toolkit_token_for_turn(_LOGIN, _USER)
    # Refused before the identity provider is asked.
    auth.verify_access_token.reset_mock()
    with pytest.raises(PermissionError, match="only for toolkit calls"):
        await auth.resolve_principal_from_bearer_token(token)
    auth.verify_access_token.assert_not_awaited()
    for dependency in (auth.get_current_user, auth.get_auth_context):
        with pytest.raises(HTTPException) as refused:
            await dependency(_credentials(token))
        assert refused.value.status_code == 401


def _calls(dependant):
    yield dependant.call
    for sub in dependant.dependencies:
        yield from _calls(sub)


def _api_routes(routes):
    """Every APIRoute, also inside included routers this FastAPI nests."""
    for route in routes:
        if isinstance(route, APIRoute):
            yield route
        elif hasattr(route, "original_router"):
            yield from _api_routes(route.original_router.routes)
        elif hasattr(route, "routes"):
            yield from _api_routes(route.routes)


def test_only_retrieve_and_the_gateway_take_it():
    from fastapi import FastAPI

    from server import register_routers
    from src.routers import mcp_proxy, openai_proxy

    # Every router the app serves; /mcp/* and /v1 are ASGI dispatchers in front.
    app = FastAPI()
    register_routers(app)

    taking = {
        (route.path, tuple(sorted(route.methods)))
        for route in _api_routes(app.routes)
        if auth.get_toolkit_user in set(_calls(route.dependant))
    }
    assert {path.rsplit("/", 1)[-1] for path, _ in taking} == {"retrieve"}
    assert all(methods == ("POST",) for _, methods in taking)
    routes = list(_api_routes(app.routes))
    # The walk reaches the routers: chat, API keys and conversations are there.
    paths = {route.path for route in routes}
    assert {"/users/me", "/conversations/{conversation_id}/messages"} <= paths
    for route in routes:
        if route.path.endswith("/retrieve"):
            assert auth.get_current_user not in set(_calls(route.dependant))
    # The gateway: its dispatcher resolves the caller with the toolkit resolver;
    # the /v1 proxy with the one that refuses a pass.
    assert mcp_proxy.resolve_toolkit_principal is auth.resolve_toolkit_principal
    assert openai_proxy.resolve_principal_from_bearer_token is auth.resolve_principal_from_bearer_token
    assert not hasattr(openai_proxy, "resolve_toolkit_principal")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["expired", "forged", "other_secret", "other_scope", "truncated", "garbage"]
)
async def test_a_bad_pass_is_refused(monkeypatch, change):
    token = toolkit_pass.issue_toolkit_pass(_USER, "turn")
    if change == "expired":
        token = toolkit_pass.issue_toolkit_pass(
            _USER, "turn", now=time.time() - toolkit_pass.lifetime_s() - 1
        )
    elif change == "forged":
        # Another user's id with the original signature.
        claims = dict(_claims(token), u="6ac1cccccccccccccccccccc")
        body = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
        token = f"{toolkit_pass.PASS_PREFIX}{body}.{token.rsplit('.', 1)[1]}"
    elif change == "other_secret":
        monkeypatch.setattr(toolkit_pass, "TOOLKIT_PASS_SECRET", "x" * 48)
        token = toolkit_pass.issue_toolkit_pass(_USER, "turn")
        monkeypatch.setattr(toolkit_pass, "TOOLKIT_PASS_SECRET", _SECRET)
    elif change == "other_scope":
        monkeypatch.setattr(toolkit_pass, "SCOPE", "admin")
        token = toolkit_pass.issue_toolkit_pass(_USER, "turn")
        monkeypatch.setattr(toolkit_pass, "SCOPE", "toolkit")
    elif change == "truncated":
        token = token[:-4]
    else:
        token = toolkit_pass.PASS_PREFIX + "not-a-pass"
    with pytest.raises(PermissionError):
        await auth.resolve_toolkit_principal(token)
    with pytest.raises(HTTPException) as refused:
        await auth.get_toolkit_user(_credentials(token))
    assert refused.value.status_code == 401


@pytest.mark.asyncio
async def test_a_pass_is_refused_once_the_secret_is_removed(monkeypatch):
    token = toolkit_pass.issue_toolkit_pass(_USER, "turn")
    monkeypatch.setattr(toolkit_pass, "TOOLKIT_PASS_SECRET", "")
    with pytest.raises(PermissionError):
        await auth.resolve_toolkit_principal(token)


@pytest.mark.asyncio
async def test_an_account_put_on_hold_midway_is_refused(monkeypatch):
    token = toolkit_pass.issue_toolkit_pass(_USER, "turn")
    monkeypatch.setattr(
        auth, "assert_user_approved", AsyncMock(side_effect=ApprovalPending("waiting"))
    )
    with pytest.raises(HTTPException) as refused:
        await auth.get_toolkit_user(_credentials(token))
    assert refused.value.status_code == 403


def test_a_pass_is_masked_in_logs():
    token = toolkit_pass.issue_toolkit_pass(_USER, "turn")
    masked = redact_secrets(f"sent {token} on")
    assert token.split(".")[0][len(toolkit_pass.PASS_PREFIX):] not in masked
    assert token.rsplit(".", 1)[1] not in masked


# ── what the user reads ────────────────────────────────────────────────────────


def _status_error(status):
    request = httpx.Request("POST", "http://127.0.0.1:8000/mcp/gdacs")
    return httpx.HTTPStatusError(
        f"{status} for url http://127.0.0.1:8000/mcp/gdacs",
        request=request,
        response=httpx.Response(status, request=request),
    )


@pytest.mark.parametrize(
    ("cause", "expected"),
    [
        (_status_error(401), "could not confirm your session"),
        (_status_error(403), "not allowed"),
        (_status_error(404), "not available"),
        (_status_error(429), "Too many toolkit calls"),
        (_status_error(503), "HTTP 503"),
        (httpx.ReadTimeout("slow"), "did not answer in time"),
        (httpx.ConnectError("refused"), "connection to the toolkit was lost"),
        (ValueError("secret detail"), "ValueError"),
    ],
)
def test_the_reason_is_readable(cause, expected):
    text = describe_call_failure(ExceptionGroup("outer", [ExceptionGroup("inner", [cause])]))
    assert expected in text
    for hidden in ("TaskGroup", "127.0.0.1", "secret detail"):
        assert hidden not in text


@pytest.mark.asyncio
async def test_the_agent_tool_path_gets_the_reason_and_the_log_keeps_the_original():
    group = ExceptionGroup("unhandled errors in a TaskGroup", [_status_error(401)])
    logger = MagicMock(log_error=AsyncMock())
    request = SimpleNamespace(name="search_gdacs_events", server_name="gdacs")
    with patch(
        "src.services.agents.core.interceptors.get_error_logger", return_value=logger
    ), pytest.raises(ToolkitCallError, match="HTTP 401") as raised:
        await ErrorLoggingInterceptor()(request, AsyncMock(side_effect=group))
    assert "TaskGroup" not in str(raised.value)
    assert raised.value.__cause__ is group
    assert logger.log_error.await_args.kwargs["error"] is group


@pytest.mark.asyncio
async def test_an_error_that_already_reads_well_is_not_changed():
    original = ValueError("year must be a number")
    request = SimpleNamespace(name="t", server_name="s")
    with patch(
        "src.services.agents.core.interceptors.get_error_logger",
        return_value=MagicMock(log_error=AsyncMock()),
    ), pytest.raises(ValueError) as raised:
        await ErrorLoggingInterceptor()(request, AsyncMock(side_effect=original))
    assert raised.value is original
