"""The streamed alternative answer of the hallucination check, and its fallback."""

import asyncio
import json
from typing import Any, Dict, List
from unittest.mock import AsyncMock

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk

from src.database.models.conversation import Conversation
from src.database.models.message import Message
from src.schemas.generation_request import GenerationRequest
from src.services import hallucination_detector
from src.services.hallucination_detector import stream_answer
from tests.utils.cleaner import cleanup_models
from tests.utils.utils import create_test_user_and_token


class _Model:
    """Streams scripted chunks; an exception in the script is raised at that point."""

    def __init__(self, script: List[Any], delay: float = 0.0):
        self.script = script
        self.delay = delay
        self.prompts: List[str] = []
        self.purposes: List[Any] = []

    async def astream(self, prompt, config=None):
        self.prompts.append(prompt)
        self.purposes.append(((config or {}).get("metadata") or {}).get("llm_purpose"))
        for item in self.script:
            if self.delay:
                await asyncio.sleep(self.delay)
            if isinstance(item, BaseException):
                raise item
            yield AIMessageChunk(content=item)


class _Manager:
    def __init__(self, primary, fallback):
        self.primary = primary
        self.fallback = fallback

    def get_client_for_model(self, _llm_type):
        if isinstance(self.primary, BaseException):
            raise self.primary
        return self.primary

    def get_fallback_llm(self):
        return self.fallback


async def _collect(manager, **kwargs) -> List[str]:
    return [text async for text in stream_answer(manager, "the prompt", "main", **kwargs)]


async def test_the_selected_model_answers_when_it_streams():
    fallback = _Model(["unused"])
    manager = _Manager(_Model(["", "Rome ", "is in Italy."]), fallback)

    assert await _collect(manager) == ["Rome ", "is in Italy."]
    assert fallback.prompts == []


@pytest.mark.parametrize(
    "primary",
    [
        _Model([RuntimeError("upstream 500")]),
        _Model([""]),  # ended with no text
        RuntimeError("Main model base URL is not configured"),
    ],
    ids=["fails", "empty", "unconfigured"],
)
async def test_the_fallback_answers_the_same_prompt_when_the_model_yields_no_text(primary):
    fallback = _Model(["Rome is in Italy."])

    assert await _collect(_Manager(primary, fallback)) == ["Rome is in Italy."]
    assert fallback.prompts == ["the prompt"]


async def test_both_models_are_logged_as_the_hallucination_answer():
    primary = _Model([RuntimeError("upstream 500")])
    fallback = _Model(["Rome is in Italy."])

    await _collect(_Manager(primary, fallback))

    assert primary.purposes == ["hallucination_answer"]
    assert fallback.purposes == ["hallucination_answer"]


async def test_the_fallback_answers_when_the_first_text_is_late():
    fallback = _Model(["fast answer"])
    manager = _Manager(_Model(["slow answer"], delay=0.2), fallback)

    assert await _collect(manager, first_token_timeout=0.05) == ["fast answer"]


async def test_the_first_text_budget_is_the_endpoints_own(monkeypatch):
    budgets = []
    monkeypatch.setattr(
        hallucination_detector, "endpoint_timeout", lambda llm_type: budgets.append(llm_type) or 0.05
    )
    manager = _Manager(_Model(["late"], delay=0.2), _Model(["fast answer"]))

    assert await _collect(manager) == ["fast answer"]
    assert budgets == ["main"]


async def test_a_failure_after_text_is_raised_not_joined_to_a_second_answer():
    fallback = _Model(["second answer"])
    manager = _Manager(_Model(["Rome ", RuntimeError("dropped")]), fallback)

    received: List[str] = []
    with pytest.raises(RuntimeError, match="dropped"):
        async for text in stream_answer(manager, "the prompt", "main"):
            received.append(text)

    assert received == ["Rome "]
    assert fallback.prompts == []


# ── the route ───────────────────────────────────────────────────────────────


class _Detector:
    """Flags the answer as a hallucination; the selected model is down."""

    def __init__(self):
        self.llm_manager = _Manager(
            RuntimeError("down"),
            GenericFakeChatModel(messages=iter([AIMessage(content="grounded answer")])),
        )

    async def detect(self, **kwargs):
        return 1, "reason"

    async def rewrite_query(self, **kwargs):
        return kwargs.get("query"), "rewritten question"


async def test_the_route_answers_from_the_fallback_when_retrieval_and_the_model_fail(
    async_client, monkeypatch
):
    monkeypatch.setattr("src.routers.message.HallucinationDetector", _Detector)
    monkeypatch.setattr(
        "src.routers.message.setup_rag_and_context",
        AsyncMock(side_effect=RuntimeError("qdrant down")),
    )
    user, token = await create_test_user_and_token()
    conversation = message = None
    try:
        conversation = Conversation(user_id=user.id, name="hallucination-fallback")
        await conversation.save()
        message = await Message.create(
            conversation_id=conversation.id,
            input="Is Rome in Italy?",
            output="Rome is in France.",
            documents=[],
            use_rag=False,
            metadata={},
            request_input=GenerationRequest(query="Is Rome in Italy?", llm_type="main"),
        )
        response = await async_client.post(
            f"/conversations/{conversation.id}/messages/{message.id}/stream-hallucination",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        events: List[Dict[str, Any]] = [
            json.loads(line[len("data: "):])
            for line in response.text.split("\n\n")
            if line.startswith("data: ")
        ]
    finally:
        await cleanup_models([doc for doc in (user, conversation, message) if doc is not None])

    assert not [e for e in events if e.get("type") == "error"]
    final = events[-1]
    assert final["type"] == "final"
    assert final["answer"] == "grounded answer"
    assert final["top_k_retrieved_docs"] == []
