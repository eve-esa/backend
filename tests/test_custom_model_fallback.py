"""A user's custom model (BYOK): the request it sends, and what a fallback reports.

Claude 4.7 and later reject any ``temperature`` below 1 on Anthropic's
OpenAI-compatible API, and OpenAI's GPT-5 models accept only the default, so
those two providers get none; every other provider keeps 0.3. When the custom
model fails and the platform fallback answers, the answer is attributed to the
fallback model and a short, redacted reason is kept for the user. A platform
model's failure keeps no reason: its provider text is not for users.
"""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from src.config import FALLBACK_MODEL_NAME
from src.core.llm_manager import CUSTOM_MODEL_TEMPERATURE
from src.schemas.generation_request import GenerationRequest
from src.services.agents.core import runner
from src.services.agents.core.runner import (
    _FallbackUse,
    _provider_error_reason,
    _record_in_graph_fallback,
    _recording_on_policy,
    generate_answer_agentic_stream_helper,
)
from src.services.generate_answer import get_shared_llm_manager, resolve_generated_model_name
from tests.test_agentic_fallback import _patched_runner

_KEY = "Zq8xV3mN0pL6tR2wY9bC4dF7gH1jK5sA"


class _ProviderError(Exception):
    """Shape of ``openai.APIStatusError``: ``status_code``, a ``body`` and an
    exception text that repeats the whole body, as the SDK's does."""

    def __init__(self, status_code, body):
        super().__init__(f"Error code: {status_code} - {body!r}")
        self.status_code = status_code
        self.body = body


class _NodeTimeoutError(Exception):
    pass


_NodeTimeoutError.__name__ = "NodeTimeoutError"


# ─── temperature ──────────────────────────────────────────────────────────────


@pytest.mark.no_db
@pytest.mark.parametrize(
    "base_url",
    ["https://api.anthropic.com/v1/", "https://api.openai.com/v1", "https://API.Anthropic.com/v1"],
)
def test_providers_that_refuse_a_temperature_get_none(base_url):
    llm = get_shared_llm_manager().build_custom_client(
        base_url=base_url, model_name="claude-opus-4-8", api_key="test-key"
    )
    assert llm.temperature is None
    assert "temperature" not in llm._default_params


@pytest.mark.no_db
def test_other_providers_keep_the_custom_model_temperature():
    llm = get_shared_llm_manager().build_custom_client(
        base_url="https://api.mistral.ai/v1",
        model_name="mistral-small-latest",
        api_key="test-key",
    )
    assert llm.temperature == CUSTOM_MODEL_TEMPERATURE == 0.3
    assert llm._default_params["temperature"] == 0.3


@pytest.mark.no_db
def test_the_platform_fallback_still_sends_its_temperature():
    llm = get_shared_llm_manager()._get_fallback_llm()
    assert llm.temperature is not None


# ─── the reason text ──────────────────────────────────────────────────────────


@pytest.mark.no_db
def test_the_reason_is_the_provider_message_with_its_status():
    error = _ProviderError(
        400,
        {"code": "invalid_request_error", "message": "`temperature` is deprecated for this model."},
    )
    assert _provider_error_reason(error) == "400: `temperature` is deprecated for this model."


@pytest.mark.no_db
@pytest.mark.parametrize(
    "body",
    [
        {"error": {"message": "Model not found"}},
        {"error": "Model not found"},
        {"detail": "Model not found"},
        "Model not found",
    ],
    ids=["nested", "error-string", "detail", "plain-string"],
)
def test_the_reason_reads_each_body_shape(body):
    assert _provider_error_reason(_ProviderError(404, body)) == "404: Model not found"


@pytest.mark.no_db
@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (502, "<html><body><h1>502 Bad Gateway</h1></body></html>", "502: the provider had an internal error"),
        (
            422,
            {"detail": [{"loc": ["body", "messages"], "input": "my private question"}]},
            "422: the provider refused the request",
        ),
        (429, None, "429: the provider's rate limit or quota was reached"),
        (401, {}, "401: the API key was refused"),
        (404, {"error": {"message": "x" * 500}}, "404: the model was not found"),
    ],
    ids=["html", "validation-echo", "no-body", "empty-body", "too-long"],
)
def test_an_unusable_body_gives_a_fixed_phrase_never_the_raw_text(status, body, expected):
    reason = _provider_error_reason(_ProviderError(status, body))
    assert reason == expected
    assert "Error code" not in reason
    assert "private question" not in reason


@pytest.mark.no_db
def test_a_timeout_and_a_bare_exception_give_fixed_phrases():
    assert _provider_error_reason(_NodeTimeoutError("node")) == "the model did not respond in time"
    assert _provider_error_reason(TimeoutError()) == "the model did not respond in time"
    assert _provider_error_reason(RuntimeError("boom at 0x7f")) == "the model call failed"


@pytest.mark.no_db
def test_the_exact_key_is_masked_whatever_its_shape():
    error = _ProviderError(401, {"error": {"message": f"Invalid key {_KEY[:20]}.{_KEY[20:]} or {_KEY}"}})
    reason = _provider_error_reason(error, secrets=[f"{_KEY[:20]}.{_KEY[20:]}", _KEY])
    assert _KEY not in reason and _KEY[:20] not in reason
    assert reason.startswith("401: Invalid key ***")


@pytest.mark.no_db
@pytest.mark.parametrize(
    ("echo", "sensitive"),
    [
        ("sk-proj-abc123def456ghi789", "abc123def456"),
        ("sk-ant-api03-abc123def456ghi789", "abc123def456"),
        ("gsk_abc123def456ghi789jkl", "abc123def456"),
        ("xai-abc123def456ghi789jkl", "abc123def456"),
        ("hf_abc123def456ghi789jkl", "abc123def456"),
        ("AIzaSyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6", "SyA1b2C3d4E5"),
        ("****abcd", "abcd"),
        ("Zq8xV3mN0pL6tR2wY9bC4dF7gH1jK5sA", "Zq8xV3mN0pL6"),
        ("Bearer abc123def456", "abc123def456"),
        ("https://user:hunter2@api.example.com/v1", "hunter2"),
        ("https://api.example.com/v1?key=abc123def456", "abc123def456"),
        ("api_key=abc123def456", "abc123def456"),
        ("someone@example.com", "someone@example.com"),
    ],
)
def test_a_key_the_provider_echoes_is_masked(echo, sensitive):
    error = _ProviderError(401, {"error": {"message": f"Incorrect API key provided: {echo}"}})
    reason = _provider_error_reason(error)
    assert reason.startswith("401: Incorrect API key provided: ")
    assert sensitive not in reason, reason


@pytest.mark.no_db
def test_the_reason_is_capped():
    error = _ProviderError(400, {"message": "word " * 39 + "end"})
    assert len(_provider_error_reason(error)) <= 300


# ─── attribution and recording ────────────────────────────────────────────────


@pytest.mark.no_db
def test_a_custom_model_fallback_is_attributed_to_the_fallback_model():
    endpoint = _record_in_graph_fallback(None)
    assert endpoint["answered"] == "fallback"
    assert endpoint["substituted"] is False
    assert resolve_generated_model_name(endpoint) == FALLBACK_MODEL_NAME


@pytest.mark.no_db
async def test_the_policy_recorder_keeps_the_first_fallback_reason(monkeypatch):
    persisted = []

    async def persist_policy_event(**kwargs):
        persisted.append(kwargs["policy"])

    monkeypatch.setattr(runner, "persist_policy_event", persist_policy_event)
    fallback = _FallbackUse()
    prompts = {}
    on_policy = _recording_on_policy("react", fallback, prompts=prompts)

    await on_policy(node="agent", policy="error_handler", error=RuntimeError("ignored"))
    assert fallback.reason is None
    await on_policy(node="agent", policy="fallback", error=_ProviderError(400, {"message": "first"}))
    await on_policy(node="agent", policy="fallback", error=_ProviderError(500, {"message": "second"}))

    assert fallback.reason == "400: first"
    assert prompts["fallback_reason"] == "400: first"
    assert persisted == ["error_handler", "fallback", "fallback"]


@pytest.mark.no_db
async def test_the_policy_row_survives_a_failing_reason(monkeypatch):
    persist = AsyncMock()
    monkeypatch.setattr(runner, "persist_policy_event", persist)
    monkeypatch.setattr(runner, "_provider_error_reason", MagicMock(side_effect=ValueError))
    fallback = _FallbackUse()

    await _recording_on_policy("react", fallback)(
        node="agent", policy="fallback", error=RuntimeError("x")
    )

    persist.assert_awaited_once()
    assert fallback.reason is None


# ─── the streamed turn ────────────────────────────────────────────────────────


class _FailingPrimaryGraph:
    """The custom model fails (the graph reports it through on_policy), then
    the fallback answers."""

    def __init__(self, error):
        self.error = error
        self.on_policy = None

    def build(self, *args, **kwargs):
        self.on_policy = kwargs.get("on_policy")
        return self

    async def astream(self, *args, **kwargs):
        if self.on_policy is not None:
            await self.on_policy(node="agent", policy="fallback", error=self.error)
        yield "updates", {"agent_fallback": {"messages": [AIMessage(content="")]}}
        yield (
            "messages",
            (AIMessage(content="fallback answer"), {"langgraph_node": "agent_fallback"}),
        )


def _llm_client():
    client = MagicMock()
    client.openai_api_key = SecretStr(_KEY)
    return client


async def _stream(metadata, error):
    graph = _FailingPrimaryGraph(error)
    persist = AsyncMock()
    with _patched_runner(
        _build_react_graph=MagicMock(side_effect=graph.build),
        _resolve_agentic_llm_client=AsyncMock(return_value=(_llm_client(), dict(metadata))),
        _context_compile_args=AsyncMock(return_value={}),
        persist_message_state=persist,
    ):
        events = [
            json.loads(e.removeprefix("data: ").strip())
            async for e in generate_answer_agentic_stream_helper(
                GenerationRequest(query="hi", agent="react"),
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            )
        ]
    return events, persist.await_args_list[-1].kwargs


_CUSTOM = {
    "custom_model_id": "cm1",
    "custom_model_display_name": "My Claude",
    "custom_model_name": "claude-opus-4-8",
}


async def test_a_custom_model_failure_streams_and_stores_the_same_reason():
    error = _ProviderError(401, {"error": {"message": f"Invalid key {_KEY}"}})

    events, stored = await _stream(_CUSTOM, error)

    switch = next(e for e in events if e["type"] == "model_fallback")
    assert switch["from"] == "My Claude"
    assert switch["detail"] == "401: Invalid key ***"
    assert stored["prompts"]["fallback_reason"] == switch["detail"]
    assert stored["prompts"]["used_fallback_llm"] is True
    assert stored["generated_model_name"] == FALLBACK_MODEL_NAME
    assert _KEY not in json.dumps(events) and _KEY not in json.dumps(stored["prompts"])


async def test_a_platform_model_failure_keeps_no_reason():
    error = _ProviderError(429, {"error": {"message": "Blablador says: slow down"}})

    events, stored = await _stream({"agentic_llm_resolved": "eve_jsc"}, error)

    switch = next(e for e in events if e["type"] == "model_fallback")
    assert "detail" not in switch
    assert "fallback_reason" not in stored["prompts"]
