"""Failure metadata and retry pipeline detection.

A generation failure must leave a machine-readable marker on the message
(metadata.error with a code the frontend keys its copy on), and a retry of a
failed agentic turn must stay on the agentic pipeline even though no trace was
ever persisted.
"""

import json

import pytest

from src.schemas.generation_request import GenerationRequest
from src.services.agentic_utils import is_agentic_generation_request
from src.services.agents.core.runner import _AgenticBudgetTimeout
from src.services.generate_answer import _deadline_exceeded, build_error_payload, error_event


class _NodeTimeoutError(Exception):
    pass


_NodeTimeoutError.__name__ = "NodeTimeoutError"


@pytest.mark.no_db
def test_timeout_errors_map_to_the_timeout_code():
    assert build_error_payload(TimeoutError("first token"))["code"] == "timeout"
    assert build_error_payload(_NodeTimeoutError("node"))["code"] == "timeout"


@pytest.mark.no_db
def test_a_plain_timeout_carries_no_limit():
    assert "limit_s" not in build_error_payload(TimeoutError("first token"))


@pytest.mark.no_db
def test_the_turn_deadline_has_its_own_code_and_limit():
    payload = build_error_payload(_deadline_exceeded(1800))
    assert payload["code"] == "turn_deadline"
    assert payload["type"] == "GenerationDeadlineExceeded"
    assert payload["limit_s"] == 1800
    assert json.loads(error_event(payload).removeprefix("data: "))["limit_s"] == 1800


@pytest.mark.no_db
def test_the_llm_budget_timeout_is_a_timeout_with_its_limit():
    payload = build_error_payload(_AgenticBudgetTimeout("no token", limit_s=120))
    assert payload["code"] == "timeout"
    assert payload["limit_s"] == 120
    event = json.loads(error_event(payload).removeprefix("data: "))
    assert event == {"type": "error", "code": "timeout", "message": "no token", "limit_s": 120}


@pytest.mark.no_db
def test_other_errors_map_to_upstream_error():
    payload = build_error_payload(ValueError("No generations found in stream."))
    assert payload["code"] == "upstream_error"
    assert payload["type"] == "ValueError"
    assert "No generations" in payload["message"]


@pytest.mark.no_db
def test_error_message_is_truncated():
    payload = build_error_payload(RuntimeError("x" * 2000))
    assert len(payload["message"]) == 500


class _FakeMessage:
    def __init__(self, metadata=None, trace=None):
        self.metadata = metadata
        self.trace = trace


@pytest.mark.no_db
def test_pipeline_marker_keeps_failed_agentic_retries_agentic():
    request = GenerationRequest(query="q")
    failed_agentic = _FakeMessage(metadata={"pipeline": "agentic"}, trace=None)
    assert is_agentic_generation_request(request, failed_agentic) is True


@pytest.mark.no_db
def test_plain_classic_message_stays_classic():
    request = GenerationRequest(query="q")
    classic = _FakeMessage(metadata={}, trace=None)
    assert is_agentic_generation_request(request, classic) is False


@pytest.mark.no_db
def test_trace_still_marks_agentic_for_legacy_messages():
    request = GenerationRequest(query="q")
    legacy = _FakeMessage(metadata={}, trace=[{"node": "agent"}])
    assert is_agentic_generation_request(request, legacy) is True
