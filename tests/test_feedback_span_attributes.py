"""A thumbs vote is an attribute of the feedback route's request span."""

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src import observability
from src.database.models.conversation import Conversation
from src.database.models.message import Message
from tests.utils.cleaner import cleanup_models
from tests.utils.utils import create_test_user_and_token

@pytest.fixture
def tracer():
    exporter = InMemorySpanExporter()
    provider = observability.build_tracer_provider(exporter, batch=False)
    yield provider.get_tracer("test"), exporter
    provider.shutdown()

@pytest.mark.parametrize(
    "payload, expected",
    [
        ({"feedback": "negative", "feedback_reason": "wrong paper"}, {"eve.feedback.thumbs": "negative"}),
        ({"hallucination_feedback": "positive"}, {"eve.feedback.hallucination": "positive"}),
        ({"was_copied": True}, {}),
    ],
)
async def test_the_vote_is_on_the_request_span(async_client, tracer, payload, expected):
    tracer, exporter = tracer
    user, token = await create_test_user_and_token()
    conversation = await Conversation.create(user_id=user.id, name="feedback")
    message = await Message.create(
        conversation_id=conversation.id,
        input="q",
        output="a",
        metadata={"endpoint": {"answered": "fallback"}},
    )
    try:
        with tracer.start_as_current_span("PATCH message"):
            response = await async_client.patch(
                f"/conversations/{conversation.id}/messages/{message.id}",
                json=payload,
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 200
        (span,) = [s for s in exporter.get_finished_spans() if s.name == "PATCH message"]
        noted = {k: v for k, v in span.attributes.items() if k.startswith("eve.feedback")}
        assert noted == expected
        if expected:
            assert span.attributes["eve.message_id"] == str(message.id)
            assert span.attributes["eve.llm.answered"] == "fallback"
        assert "wrong paper" not in str(dict(span.attributes))
    finally:
        await cleanup_models([message, conversation, user])
