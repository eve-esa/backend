"""A user's custom model (BYOK): the request it sends, and what a fallback reports.

Claude 4.7 and later reject any ``temperature`` below 1 on Anthropic's
OpenAI-compatible API, so a custom model sends none. When the custom model
fails and the platform fallback answers, the answer is attributed to the
fallback model and the provider's reason is kept for the user.
"""

import pytest

from src.config import FALLBACK_MODEL_NAME
from src.services.agents.core import runner
from src.services.agents.core.runner import (
    _FallbackUse,
    _provider_error_reason,
    _record_in_graph_fallback,
    _recording_on_policy,
)
from src.services.generate_answer import get_shared_llm_manager, resolve_generated_model_name


class _ProviderError(Exception):
    """Shape of ``openai.BadRequestError``: ``status_code`` and a JSON ``body``."""

    def __init__(self, status_code, body, text="provider error"):
        super().__init__(text)
        self.status_code = status_code
        self.body = body


class _NodeTimeoutError(Exception):
    pass


_NodeTimeoutError.__name__ = "NodeTimeoutError"


@pytest.mark.no_db
def test_a_custom_model_client_sends_no_temperature():
    llm = get_shared_llm_manager().build_custom_client(
        base_url="https://api.anthropic.com/v1/",
        model_name="claude-opus-4-8",
        api_key="test-key",
    )
    assert llm.temperature is None
    assert "temperature" not in llm._default_params


@pytest.mark.no_db
def test_the_reason_is_the_provider_message_with_its_status():
    error = _ProviderError(
        400,
        {"code": "invalid_request_error", "message": "`temperature` is deprecated for this model."},
    )
    assert _provider_error_reason(error) == "400: `temperature` is deprecated for this model."


@pytest.mark.no_db
def test_the_reason_reads_a_nested_error_body_and_masks_a_key():
    error = _ProviderError(
        401,
        {"error": {"message": "Incorrect API key provided: sk-proj-abc123def456ghi."}},
    )
    reason = _provider_error_reason(error)
    assert reason.startswith("401: Incorrect API key provided: sk-***")
    assert "abc123" not in reason


@pytest.mark.no_db
def test_the_reason_falls_back_to_the_exception_text_and_is_capped():
    assert _provider_error_reason(RuntimeError("boom")) == "boom"
    assert _provider_error_reason(_NodeTimeoutError("node")) == "the model did not respond in time"
    long = _provider_error_reason(RuntimeError("x" * 1000))
    assert len(long) == 300 and long.endswith("…")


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
    on_policy = _recording_on_policy("react", fallback)

    await on_policy(node="agent", policy="error_handler", error=RuntimeError("ignored"))
    assert fallback.reason is None
    await on_policy(node="agent", policy="fallback", error=_ProviderError(400, {"message": "first"}))
    await on_policy(node="agent", policy="fallback", error=_ProviderError(500, {"message": "second"}))

    assert fallback.reason == "400: first"
    assert persisted == ["error_handler", "fallback", "fallback"]
