import pytest
import httpx
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from openai import AsyncOpenAI

from tests.utils.utils import create_test_user_and_token
from tests.utils.cleaner import cleanup_models
from src.database.models.mcp_server import MCPServer, ToolConfig, ToolTransport
from src.database.models.skill import Skill
from src.database.models.message import Message
from src.core.llm_manager import LLMType
from server import app


# Mock the generate_answer for test speed reasons, remove the mock when actually want to test the answer generation from the LLM
async def mock_generate_answer(request, conversation_id=None, user_id=None):
    return "Test answer", [], False, {}, {}, []


async def mark_user_as_rate_limited(user):
    user.rate_limit_tokens_used = 1000
    user.rate_limit_period_start = datetime.now(timezone.utc) - timedelta(days=1)
    user.rate_limit_period_end = datetime.now(timezone.utc) + timedelta(days=1)
    await user.save()


def _auth_headers(token: str):
    return {"Authorization": f"Bearer {token}"}


def _patch_fake_llm(monkeypatch, *, invoke_text=None, stream_chunks=None):
    class _FakeLLM:
        async def ainvoke(self, _messages):
            return SimpleNamespace(content=invoke_text or "")

        async def astream(self, _messages):
            for chunk in stream_chunks or []:
                yield SimpleNamespace(content=chunk)

    class _FakeLLMManager:
        def get_client_for_model(self, _model):
            return _FakeLLM()

    monkeypatch.setattr(
        "src.services.llm_inference.get_shared_llm_manager", lambda: _FakeLLMManager()
    )


@pytest.mark.asyncio
async def test_message_flow(async_client, monkeypatch):
    """Full flow: create conversation → add message → update feedback."""

    monkeypatch.setattr("src.routers.message.generate_answer", mock_generate_answer)

    user, token = await create_test_user_and_token()
    try:
        create_conv_payload = {"name": "Msg Test Conversation"}
        conv_resp = await async_client.post(
            "/conversations",
            json=create_conv_payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert conv_resp.status_code == 200
        conv_id = conv_resp.json()["id"]

        create_msg_payload = {
            "query": "Hello",
            "score_threshold": 0.6,
            "temperature": 0.0645,
            "k": 10,
            "filters": {
                "should": None, 
                "min_should": None,
                "must": [],
                "must_not": None
            },
            "llm_type": LLMType.Main.value,
            "public_collections": [ ]
        }
        msg_resp = await async_client.post(
            f"/conversations/{conv_id}/messages",
            json=create_msg_payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert msg_resp.status_code == 200
        msg_body = msg_resp.json()
        assert isinstance(msg_body["answer"], str) and msg_body["answer"]
        assert msg_body["conversation_id"] == conv_id
        msg_id = msg_body["id"]

        detail_resp = await async_client.get(
            f"/conversations/{conv_id}", headers={"Authorization": f"Bearer {token}"}
        )
        assert detail_resp.status_code == 200
        assert len(detail_resp.json()["messages"]) == 1

        patch_payload = {"feedback": "positive", "was_copied": True}
        patch_resp = await async_client.patch(
            f"/conversations/{conv_id}/messages/{msg_id}",
            json=patch_payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json() == {"message": "Feedback updated successfully"}

        updated = await Message.find_by_id(msg_id)
        assert updated is not None
        assert updated.feedback == patch_payload["feedback"]
        assert updated.was_copied is True

        del_resp = await async_client.delete(
            f"/conversations/{conv_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert del_resp.status_code == 200

        # Message should be gone after conversation deletion
        assert await Message.find_by_id(msg_id) is None
    finally:
        await cleanup_models([user])


# ---------------- Negative cases -----------------


@pytest.mark.asyncio
async def test_create_message_nonexistent_conversation(async_client, monkeypatch):
    """Attempting to create a message for a non-existing conversation should return 404."""

    monkeypatch.setattr("src.routers.message.generate_answer", mock_generate_answer)

    user, token = await create_test_user_and_token()
    try:
        fake_conv_id = "000000000000000000000000"
        payload = {"query": "Hello"}
        resp = await async_client.post(
            f"/conversations/{fake_conv_id}/messages",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Conversation not found"
    finally:
        await cleanup_models([user])


@pytest.mark.asyncio
async def test_create_message_not_owner(async_client, monkeypatch):
    """A user cannot add messages to someone else's conversation (403)."""

    monkeypatch.setattr("src.routers.message.generate_answer", mock_generate_answer)

    owner, owner_token = await create_test_user_and_token()
    intruder, intr_token = await create_test_user_and_token()
    try:
        conv_resp = await async_client.post(
            "/conversations",
            json={"name": "Owner Conversation"},
            headers={"Authorization": f"Bearer {owner_token}"},
        )
        conv_id = conv_resp.json()["id"]

        payload = {"query": "Hi"}
        resp = await async_client.post(
            f"/conversations/{conv_id}/messages",
            json=payload,
            headers={"Authorization": f"Bearer {intr_token}"},
        )
        assert resp.status_code == 403
        assert (
            resp.json()["detail"]
            == "You are not allowed to add a message to this conversation"
        )

        # cleanup conversation
        await async_client.delete(
            f"/conversations/{conv_id}",
            headers={"Authorization": f"Bearer {owner_token}"},
        )
    finally:
        await cleanup_models([owner, intruder])


@pytest.mark.asyncio
async def test_update_feedback_wrong_conversation(async_client, monkeypatch):
    """Updating feedback with mismatched conversation/message should yield 404."""

    monkeypatch.setattr("src.routers.message.generate_answer", mock_generate_answer)

    user, token = await create_test_user_and_token()
    try:
        # First conversation with a message
        conv1_resp = await async_client.post(
            "/conversations",
            json={"name": "Conv1"},
            headers={"Authorization": f"Bearer {token}"},
        )
        conv1_id = conv1_resp.json()["id"]

        msg_resp = await async_client.post(
            f"/conversations/{conv1_id}/messages",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        msg_id = msg_resp.json()["id"]

        # Second conversation
        conv2_id = (
            await async_client.post(
                "/conversations",
                json={"name": "Conv2"},
                headers={"Authorization": f"Bearer {token}"},
            )
        ).json()["id"]

        patch = {"feedback": "positive"}
        resp = await async_client.patch(
            f"/conversations/{conv2_id}/messages/{msg_id}",
            json=patch,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Message not found in this conversation"

        # cleanup
        await async_client.delete(
            f"/conversations/{conv1_id}", headers={"Authorization": f"Bearer {token}"}
        )
        await async_client.delete(
            f"/conversations/{conv2_id}", headers={"Authorization": f"Bearer {token}"}
        )
    finally:
        await cleanup_models([user])


@pytest.mark.asyncio
async def test_update_feedback_not_owner(async_client, monkeypatch):
    """User cannot update feedback in conversation they don't own → 403."""

    monkeypatch.setattr("src.routers.message.generate_answer", mock_generate_answer)

    owner, owner_token = await create_test_user_and_token()
    intruder, intr_token = await create_test_user_and_token()
    try:
        conv_resp = await async_client.post(
            "/conversations",
            json={"name": "Owner Conv"},
            headers={"Authorization": f"Bearer {owner_token}"},
        )
        conv_id = conv_resp.json()["id"]

        msg_id = (
            await async_client.post(
                f"/conversations/{conv_id}/messages",
                json={"query": "hi"},
                headers={"Authorization": f"Bearer {owner_token}"},
            )
        ).json()["id"]

        patch_payload = {"feedback": "negative"}
        resp = await async_client.patch(
            f"/conversations/{conv_id}/messages/{msg_id}",
            json=patch_payload,
            headers={"Authorization": f"Bearer {intr_token}"},
        )
        assert resp.status_code == 403
        assert (
            resp.json()["detail"]
            == "You are not allowed to update feedback for this message"
        )

        # cleanup
        await async_client.delete(
            f"/conversations/{conv_id}",
            headers={"Authorization": f"Bearer {owner_token}"},
        )
    finally:
        await cleanup_models([owner, intruder])



async def _owner_conversation_with_message(async_client, owner_token):
    conv_id = (
        await async_client.post(
            "/conversations",
            json={"name": "Owner Conv"},
            headers=_auth_headers(owner_token),
        )
    ).json()["id"]
    msg_id = (
        await async_client.post(
            f"/conversations/{conv_id}/messages",
            json={"query": "hi"},
            headers=_auth_headers(owner_token),
        )
    ).json()["id"]
    return conv_id, msg_id


SOURCE_LOG = {
    "source_id": "doc-1",
    "source_url": "https://example.com/doc-1",
    "source_title": "Doc 1",
    "source_collection_name": "public",
}


@pytest.mark.asyncio
async def test_source_logs_not_owner_is_not_found(async_client, monkeypatch):
    """Another user's conversation answers 404 like a missing one and stays unchanged."""

    monkeypatch.setattr("src.routers.message.generate_answer", mock_generate_answer)

    owner, owner_token = await create_test_user_and_token()
    intruder, intr_token = await create_test_user_and_token()
    try:
        conv_id, msg_id = await _owner_conversation_with_message(
            async_client, owner_token
        )
        before = (await Message.find_by_id(msg_id)).metadata

        resp = await async_client.post(
            f"/conversations/{conv_id}/messages/{msg_id}/source_logs",
            json=SOURCE_LOG,
            headers=_auth_headers(intr_token),
        )
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Conversation not found"

        after = (await Message.find_by_id(msg_id)).metadata
        assert after == before
        assert not (after or {}).get("source_logs")

        await async_client.delete(
            f"/conversations/{conv_id}", headers=_auth_headers(owner_token)
        )
    finally:
        await cleanup_models([owner, intruder])


@pytest.mark.asyncio
async def test_source_logs_owner_appends(async_client, monkeypatch):
    """The owner appends one entry per call, attributed to them."""

    monkeypatch.setattr("src.routers.message.generate_answer", mock_generate_answer)

    owner, owner_token = await create_test_user_and_token()
    try:
        conv_id, msg_id = await _owner_conversation_with_message(
            async_client, owner_token
        )
        for _ in range(2):
            resp = await async_client.post(
                f"/conversations/{conv_id}/messages/{msg_id}/source_logs",
                json=SOURCE_LOG,
                headers=_auth_headers(owner_token),
            )
            assert resp.status_code == 200

        logs = (await Message.find_by_id(msg_id)).metadata["source_logs"]
        assert len(logs) == 2
        assert logs[0]["source_id"] == "doc-1"
        assert logs[0]["user_id"] == owner.id

        await async_client.delete(
            f"/conversations/{conv_id}", headers=_auth_headers(owner_token)
        )
    finally:
        await cleanup_models([owner])


@pytest.mark.asyncio
async def test_source_logs_server_error_does_not_leak(async_client, monkeypatch):
    """An internal failure answers a generic 500 without the exception text."""

    monkeypatch.setattr("src.routers.message.generate_answer", mock_generate_answer)

    owner, owner_token = await create_test_user_and_token()
    try:
        conv_id, msg_id = await _owner_conversation_with_message(
            async_client, owner_token
        )

        async def _boom(self, *args, **kwargs):
            raise RuntimeError("internal detail mongodb://secret-host")

        with patch.object(Message, "save", _boom):
            resp = await async_client.post(
                f"/conversations/{conv_id}/messages/{msg_id}/source_logs",
                json=SOURCE_LOG,
                headers=_auth_headers(owner_token),
            )
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Server error"

        await async_client.delete(
            f"/conversations/{conv_id}", headers=_auth_headers(owner_token)
        )
    finally:
        await cleanup_models([owner])


@pytest.mark.asyncio
async def test_generate_llm_requires_auth(async_client):
    resp = await async_client.post(
        "/generate-llm",
        json={"query": "hello"},
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_generate_llm_rate_limited(async_client):
    user, token = await create_test_user_and_token()
    try:
        await mark_user_as_rate_limited(user)

        resp = await async_client.post(
            "/generate-llm",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 429
        assert "Token budget exceeded" in resp.json()["detail"]
    finally:
        await cleanup_models([user])


@pytest.mark.asyncio
async def test_generate_llm_consumes_tokens(async_client, monkeypatch):
    class _FakeLLM:
        async def ainvoke(self, _messages):
            return SimpleNamespace(content="mocked answer")

    class _FakeLLMManager:
        def get_client_for_model(self, _model):
            return _FakeLLM()

    monkeypatch.setattr(
        "src.services.llm_inference.get_shared_llm_manager", lambda: _FakeLLMManager()
    )

    user, token = await create_test_user_and_token()
    try:
        resp = await async_client.post(
            "/generate-llm",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200

        refreshed = await type(user).find_by_id(user.id)
        assert refreshed is not None
        assert refreshed.rate_limit_tokens_used > 0
    finally:
        await cleanup_models([user])


@pytest.mark.asyncio
async def test_generate_rate_limited(async_client):
    user, token = await create_test_user_and_token()
    try:
        await mark_user_as_rate_limited(user)

        resp = await async_client.post(
            "/generate",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 429
        assert "Token budget exceeded" in resp.json()["detail"]
    finally:
        await cleanup_models([user])


@pytest.mark.asyncio
async def test_retrieve_rate_limited(async_client):
    user, token = await create_test_user_and_token()
    try:
        await mark_user_as_rate_limited(user)

        resp = await async_client.post(
            "/retrieve",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 429
        assert "Token budget exceeded" in resp.json()["detail"]
    finally:
        await cleanup_models([user])


@pytest.mark.asyncio
async def test_retrieve_consumes_tokens(async_client, monkeypatch):
    class _RagDecision:
        requery = "rewritten query"

    async def _mock_should_use_rag(*_args, **_kwargs):
        return _RagDecision(), None, None

    async def _mock_setup_rag_and_context(_request):
        return "", [], {"retrieve": 0.01}, [{"chunk": "example"}]

    monkeypatch.setattr("src.routers.message.should_use_rag", _mock_should_use_rag)
    monkeypatch.setattr(
        "src.routers.message.setup_rag_and_context", _mock_setup_rag_and_context
    )

    user, token = await create_test_user_and_token()
    try:
        resp = await async_client.post(
            "/retrieve",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200

        refreshed = await type(user).find_by_id(user.id)
        assert refreshed is not None
        assert refreshed.rate_limit_tokens_used > 0
    finally:
        await cleanup_models([user])


@pytest.mark.asyncio
async def test_stream_messages_rate_limited(async_client):
    user, token = await create_test_user_and_token()
    try:
        conv_resp = await async_client.post(
            "/conversations",
            json={"name": "Stream Rate Limit Conversation"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert conv_resp.status_code == 200
        conv_id = conv_resp.json()["id"]

        await mark_user_as_rate_limited(user)

        resp = await async_client.post(
            f"/conversations/{conv_id}/stream_messages",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 429
        assert "Token budget exceeded" in resp.json()["detail"]
    finally:
        await cleanup_models([user])


@pytest.mark.asyncio
async def test_stream_hallucination_rate_limited(async_client, monkeypatch):
    monkeypatch.setattr("src.routers.message.generate_answer", mock_generate_answer)

    user, token = await create_test_user_and_token()
    try:
        conv_resp = await async_client.post(
            "/conversations",
            json={"name": "Hallucination Stream Rate Limit Conversation"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert conv_resp.status_code == 200
        conv_id = conv_resp.json()["id"]

        msg_resp = await async_client.post(
            f"/conversations/{conv_id}/messages",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert msg_resp.status_code == 200
        msg_id = msg_resp.json()["id"]

        await mark_user_as_rate_limited(user)

        resp = await async_client.post(
            f"/conversations/{conv_id}/messages/{msg_id}/stream-hallucination",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 429
        assert "Token budget exceeded" in resp.json()["detail"]
    finally:
        await cleanup_models([user])


# ─── Token budget: pre-existing gap, create_message / retry never had a 429 test ──


@pytest.mark.asyncio
async def test_create_message_rate_limited(async_client):
    user, token = await create_test_user_and_token()
    try:
        conv_resp = await async_client.post(
            "/conversations",
            json={"name": "Create Message Rate Limit Conversation"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert conv_resp.status_code == 200
        conv_id = conv_resp.json()["id"]

        await mark_user_as_rate_limited(user)

        resp = await async_client.post(
            f"/conversations/{conv_id}/messages",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 429
        assert "Token budget exceeded" in resp.json()["detail"]
    finally:
        await cleanup_models([user])


@pytest.mark.asyncio
async def test_retry_rate_limited(async_client, monkeypatch):
    monkeypatch.setattr("src.routers.message.generate_answer", mock_generate_answer)

    user, token = await create_test_user_and_token()
    try:
        conv_resp = await async_client.post(
            "/conversations",
            json={"name": "Retry Rate Limit Conversation"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert conv_resp.status_code == 200
        conv_id = conv_resp.json()["id"]

        # Create the retriable message before the user is rate limited: the
        # budget check must fire on the retry call, not block the setup.
        msg_resp = await async_client.post(
            f"/conversations/{conv_id}/messages",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert msg_resp.status_code == 200
        msg_id = msg_resp.json()["id"]

        await mark_user_as_rate_limited(user)

        resp = await async_client.post(
            f"/conversations/{conv_id}/messages/{msg_id}/retry",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 429
        assert "Token budget exceeded" in resp.json()["detail"]
    finally:
        await cleanup_models([user])


# ─── Token budget on the agentic routes (message.py:1868, :2018) ──────────────


@pytest.mark.asyncio
@patch("src.routers.message.generate_answer_agentic", new_callable=AsyncMock)
async def test_create_agentic_message_rate_limited(
    mock_generate_answer_agentic, async_client
):
    user, token = await create_test_user_and_token()
    try:
        conv_resp = await async_client.post(
            "/conversations",
            json={"name": "Agentic Rate Limit Conversation"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert conv_resp.status_code == 200
        conv_id = conv_resp.json()["id"]

        await mark_user_as_rate_limited(user)

        resp = await async_client.post(
            f"/conversations/{conv_id}/generate-agentic",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 429
        assert "Token budget exceeded" in resp.json()["detail"]
        # The point of this test: the 429 must pre-empt generation entirely.
        # If the budget check ever moves after the agent run, this fails loud
        # instead of the suite quietly burning an LLM call.
        mock_generate_answer_agentic.assert_not_called()
    finally:
        await cleanup_models([user])


@pytest.mark.asyncio
async def test_stream_generate_agentic_rate_limited(async_client):
    user, token = await create_test_user_and_token()
    try:
        conv_resp = await async_client.post(
            "/conversations",
            json={"name": "Agentic Stream Rate Limit Conversation"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert conv_resp.status_code == 200
        conv_id = conv_resp.json()["id"]

        await mark_user_as_rate_limited(user)

        # Plain (non-SSE) assertion, mirroring test_stream_messages_rate_limited:
        # enforce_token_budget_or_raise runs before StreamingResponse is even
        # constructed (message.py:2133), so this lands as a clean HTTP 429, not
        # a truncated stream.
        resp = await async_client.post(
            f"/conversations/{conv_id}/stream-generate-agentic",
            json={"query": "hello"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 429
        assert "Token budget exceeded" in resp.json()["detail"]
    finally:
        await cleanup_models([user])


# ─── MCP server ownership on the agentic path (message.py:_prepare_agentic_request) ──


@pytest.mark.asyncio
async def test_create_agentic_message_only_resolves_owned_or_global_mcp_servers(
    async_client, monkeypatch
):
    """A user must not be able to attach another user's MCP server by name.

    Regression guard for the ownership clause added to the `MCPServer.find_all`
    filter in `_prepare_agentic_request`: without it, any authenticated caller
    could pass another user's enabled server name in `public_mcp_servers` and
    have it resolved and attached to their own agentic run. A server with
    `user_id=None` (globally managed) must still resolve for everyone.
    """
    captured = {}

    async def _capture_generate_answer_agentic(
        request, user_id=None, conversation_id=None, message_id=None
    ):
        captured["mcp_server_configs"] = list(request.mcp_server_configs)
        return "Agentic answer", [], False, {}, {}, [], []

    monkeypatch.setattr(
        "src.routers.message.generate_answer_agentic",
        _capture_generate_answer_agentic,
    )

    owner, _ = await create_test_user_and_token()
    caller, caller_token = await create_test_user_and_token()

    owner_only_server = MCPServer(
        user_id=owner.id,
        name="owner-only-server",
        enabled=True,
        config=ToolConfig(
            url="https://example.com/owner-mcp",
            transport=ToolTransport.STREAMABLE_HTTP,
        ),
    )
    global_server = MCPServer(
        user_id=None,
        name="global-server",
        enabled=True,
        config=ToolConfig(
            url="https://example.com/global-mcp",
            transport=ToolTransport.STREAMABLE_HTTP,
        ),
    )
    await owner_only_server.save()
    await global_server.save()
    try:
        conv_resp = await async_client.post(
            "/conversations",
            json={"name": "MCP Ownership Conversation"},
            headers={"Authorization": f"Bearer {caller_token}"},
        )
        assert conv_resp.status_code == 200
        conv_id = conv_resp.json()["id"]

        resp = await async_client.post(
            f"/conversations/{conv_id}/generate-agentic",
            json={
                "query": "hello",
                "public_mcp_servers": ["owner-only-server", "global-server"],
            },
            headers={"Authorization": f"Bearer {caller_token}"},
        )
        assert resp.status_code == 200

        resolved_names = {s.name for s in captured["mcp_server_configs"]}
        assert "owner-only-server" not in resolved_names
        assert "global-server" in resolved_names
    finally:
        await cleanup_models([owner_only_server, global_server, owner, caller])


@pytest.mark.asyncio
async def test_create_agentic_message_auto_select_attaches_every_usable_server_and_skill(
    async_client, monkeypatch
):
    """`auto_select` attaches every enabled server and skill the caller may use.

    It ignores `public_mcp_servers` and `skills`, keeps the ownership clause,
    skips disabled rows, and leaves out a server whose required user
    credentials the caller has not saved. Optional credentials do not block.
    """
    monkeypatch.setattr("src.config.FEATURE_TOOLKIT_CREDENTIALS", True)
    captured = {}

    async def _capture_generate_answer_agentic(
        request, user_id=None, conversation_id=None, message_id=None
    ):
        captured["mcp_server_configs"] = list(request.mcp_server_configs)
        captured["skill_configs"] = list(request.skill_configs)
        return "Agentic answer", [], False, {}, {}, [], []

    monkeypatch.setattr(
        "src.routers.message.generate_answer_agentic",
        _capture_generate_answer_agentic,
    )

    owner, _ = await create_test_user_and_token()
    caller, caller_token = await create_test_user_and_token()

    def server(name, user_id=None, enabled=True, user_credentials=None, deleted_at=None):
        return MCPServer(
            user_id=user_id,
            name=name,
            enabled=enabled,
            deleted_at=deleted_at,
            config=ToolConfig(
                url=f"https://example.com/{name}",
                transport=ToolTransport.STREAMABLE_HTTP,
            ),
            user_credentials=user_credentials,
        )

    def creds(required):
        return {
            "fields": [{"name": "api_key", "label": "API key", "header": "X-Api-Key"}],
            "required": required,
        }

    servers = [
        server("auto-global"),
        server("auto-mine", user_id=caller.id),
        server("auto-other-user", user_id=owner.id),
        server("auto-disabled", enabled=False),
        server("auto-soft-deleted", deleted_at=datetime.now(timezone.utc)),
        server("auto-needs-key", user_credentials=creds(required=True)),
        server("auto-optional-key", user_credentials=creds(required=False)),
    ]
    skills = [
        Skill(user_id=None, name="auto-skill-global", description="d", enabled=True),
        Skill(user_id=owner.id, name="auto-skill-other", description="d", enabled=True),
        Skill(user_id=None, name="auto-skill-disabled", description="d", enabled=False),
    ]
    for s in [*servers, *skills]:
        await s.save()
    try:
        conv_resp = await async_client.post(
            "/conversations",
            json={"name": "MCP Auto Conversation"},
            headers={"Authorization": f"Bearer {caller_token}"},
        )
        assert conv_resp.status_code == 200
        conv_id = conv_resp.json()["id"]

        resp = await async_client.post(
            f"/conversations/{conv_id}/generate-agentic",
            json={
                "query": "hello",
                "auto_select": True,
                "public_mcp_servers": ["auto-other-user"],
                "skills": ["auto-skill-other"],
            },
            headers={"Authorization": f"Bearer {caller_token}"},
        )
        assert resp.status_code == 200

        resolved = {s.name for s in captured["mcp_server_configs"]}
        assert {"auto-global", "auto-mine", "auto-optional-key"} <= resolved
        assert "auto-other-user" not in resolved
        assert "auto-disabled" not in resolved
        assert "auto-soft-deleted" not in resolved
        assert "auto-needs-key" not in resolved

        skill_names = {s.name for s in captured["skill_configs"]}
        assert "auto-skill-global" in skill_names
        assert "auto-skill-other" not in skill_names
        assert "auto-skill-disabled" not in skill_names

        # A named request leaves the soft-deleted row out too.
        resp = await async_client.post(
            f"/conversations/{conv_id}/generate-agentic",
            json={
                "query": "hello again",
                "public_mcp_servers": ["auto-global", "auto-soft-deleted"],
            },
            headers={"Authorization": f"Bearer {caller_token}"},
        )
        assert resp.status_code == 200
        assert {s.name for s in captured["mcp_server_configs"]} == {"auto-global"}
    finally:
        await cleanup_models([*servers, *skills, owner, caller])
