"""``eve.auth.failure``: a refused credential names its reason on the server span."""

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src import observability
from src.middlewares import auth
from src.routers.mcp_proxy import MCPProxyDispatcher
from src.routers.openai_proxy import OpenAIProxyDispatcher
from src.services.approval import ApprovalPending
from tests.test_oidc_validation import keycloak_token, provider  # noqa: F401

pytestmark = pytest.mark.no_db

ATTRIBUTE = "eve.auth.failure"
API_KEY = "eve_" + "a" * 64

@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    tracer_provider = observability.build_tracer_provider(exporter, batch=False)
    yield tracer_provider, exporter
    tracer_provider.shutdown()

def _get(spans, app, path, token=None):
    """One request through the real server span; its status and that span's attributes."""
    tracer_provider, exporter = spans
    client = TestClient(observability.wrap_asgi(app, tracer_provider=tracer_provider))
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = client.get(path, headers=headers)
    (server,) = [s for s in exporter.get_finished_spans() if s.kind.name == "SERVER"]
    return response.status_code, dict(server.attributes)

def _rest_app():
    app = FastAPI()

    @app.get("/me")
    async def me(user=Depends(auth.get_current_user)):
        return {"ok": True}

    return app

def _raising(exc):
    async def resolve(token):
        raise exc

    return resolve

@pytest.mark.parametrize(
    "token, reason",
    [
        (lambda: None, "missing_credentials"),
        (lambda: "eve_not-a-key", "api_key_invalid"),
        (lambda: "not-a-token", "token_invalid"),
        (lambda: keycloak_token(expires_in=-3600), "token_expired"),
        (lambda: keycloak_token(audience=["other"]), "token_invalid"),
    ],
)
def test_a_rest_route_names_the_reason(spans, provider, token, reason):  # noqa: F811
    status, attributes = _get(spans, _rest_app(), "/me", token())
    assert status == 401
    assert attributes[ATTRIBUTE] == reason

def test_a_pending_account_is_a_403_with_its_reason(spans, monkeypatch):
    monkeypatch.setattr(
        auth, "resolve_principal_from_bearer_token", _raising(ApprovalPending("waiting"))
    )
    status, attributes = _get(spans, _rest_app(), "/me", "some-token")
    assert status == 403
    assert attributes[ATTRIBUTE] == "pending_approval"

@pytest.mark.parametrize(
    "dispatcher, path",
    [(OpenAIProxyDispatcher, "/v1/models"), (MCPProxyDispatcher, "/mcp/effis")],
)
@pytest.mark.parametrize(
    "token, reason", [(None, "missing_credentials"), ("eve_not-a-key", "api_key_invalid")]
)
def test_the_dispatchers_name_the_reason(spans, dispatcher, path, token, reason):
    app = dispatcher(_rest_app())
    app._proxy_enabled = True
    status, attributes = _get(spans, app, path, token)
    assert status == 401
    assert attributes[ATTRIBUTE] == reason

def test_another_401_or_403_has_no_reason(spans):
    app = FastAPI()

    @app.get("/other")
    async def other():
        raise HTTPException(status_code=403, detail="Not your conversation")

    status, attributes = _get(spans, app, "/other", "some-token")
    assert status == 403
    assert ATTRIBUTE not in attributes

def test_a_valid_credential_of_a_deleted_user_is_not_an_invalid_key():
    assert auth.auth_failure_reason(auth.UserNotFound("gone"), API_KEY) == "user_not_found"

def test_the_openapi_security_scheme_keeps_its_name():
    assert list(_rest_app().openapi()["components"]["securitySchemes"]) == ["HTTPBearer"]
