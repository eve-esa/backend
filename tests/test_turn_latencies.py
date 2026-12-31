"""The ``turn.latencies`` log line: stage timings of one saved turn."""

import logging
from unittest.mock import AsyncMock

import pytest

from src import observability
from src.observability.context import log_turn_latencies, record_kind
from src.observability.redaction import RedactionFilter

LOGGER = "src.observability.context"


def _lines(caplog):
    return [r for r in caplog.records if r.getMessage().startswith("turn.latencies ")]


@pytest.mark.no_db
def test_agentic_turn(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    log_turn_latencies(
        "m1",
        {
            "first_token_latency": 1.5,
            "generation_latency": 4.25,
            "total_latency": 5.0,
            "query_embedding_latency": 0.2,
            "qdrant_retrieval_latency": 0.3,
            "reranking_latency": 0.4,
            "node_agent_s": 3.0,
        },
        documents=[{}, {}, {}],
    )
    (line,) = _lines(caplog)
    assert line.getMessage() == "turn.latencies total_s=5.000"
    assert getattr(line, "eve.latency.total_s") == 5.0
    assert getattr(line, "eve.latency.first_token_s") == 1.5
    assert getattr(line, "eve.latency.generation_s") == 4.25
    assert getattr(line, "eve.latency.query_embedding_s") == 0.2
    assert getattr(line, "eve.latency.qdrant_retrieval_s") == 0.3
    assert getattr(line, "eve.latency.reranking_s") == 0.4
    assert getattr(line, "eve.message_id") == "m1"
    assert getattr(line, "eve.rag.documents") == 3
    assert not hasattr(line, "eve.stopped")
    assert not any(key.startswith("eve.latency.node") for key in vars(line))


@pytest.mark.no_db
def test_classic_generation_maps_to_generation(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    log_turn_latencies(
        "m2",
        {
            "rag_decision_latency": 0.8,
            "base_generation_latency": 2.0,
            "fallback_latency": None,
            "total_latency": 3.1,
        },
        stopped=True,
    )
    (line,) = _lines(caplog)
    assert getattr(line, "eve.latency.generation_s") == 2.0
    assert getattr(line, "eve.latency.rag_decision_s") == 0.8
    assert getattr(line, "eve.stopped") is True
    assert not hasattr(line, "eve.rag.documents")


@pytest.mark.no_db
@pytest.mark.parametrize("latencies", [None, {}, {"first_token_latency": 1.0}])
def test_no_line_without_a_total(caplog, latencies):
    caplog.set_level(logging.INFO, logger=LOGGER)
    log_turn_latencies("m3", latencies)
    assert not _lines(caplog)


@pytest.mark.no_db
def test_attributes_reach_the_exported_log_records():
    """The dashboards read these keys from LogAttributes: the production handler keeps them."""
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor

    exporter = InMemoryLogRecordExporter()
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
    handler = observability._otlp_log_handler_class()(logger_provider=provider)
    handler.addFilter(RedactionFilter())
    source = logging.getLogger(LOGGER)
    level = source.level
    source.setLevel(logging.INFO)
    source.addHandler(handler)
    try:
        log_turn_latencies("m4", {"total_latency": 2.5, "reranking_latency": 0.5}, documents=[{}])
        record_kind("rag", description="rerank failed", extra={"component": "RERANKER"})
    finally:
        source.removeHandler(handler)
        source.setLevel(level)
        provider.shutdown()

    records = [getattr(item, "log_record", item) for item in exporter.get_finished_logs()]
    turn = next(r for r in records if str(r.body).startswith("turn.latencies"))
    assert dict(turn.attributes)["eve.latency.total_s"] == 2.5
    assert dict(turn.attributes)["eve.latency.reranking_s"] == 0.5
    assert dict(turn.attributes)["eve.rag.documents"] == 1
    kind = next(r for r in records if str(r.body).startswith("agent kind=rag"))
    assert dict(kind.attributes)["eve.kind"] == "rag"
    assert dict(kind.attributes)["eve.component"] == "RERANKER"
    assert dict(kind.attributes)["eve_kind"] == "rag"

# ─── the routes that save the message themselves ─────────────────────────────

_TOTAL = {"total_latency": 2.5}
_AGENTIC = AsyncMock(return_value=("An answer.", [{}], True, dict(_TOTAL), {}, [], []))
_CLASSIC = AsyncMock(return_value=("An answer.", [], False, dict(_TOTAL), {}, []))

@pytest.mark.parametrize("agentic", [True, False], ids=["agentic", "classic"])
async def test_each_non_stream_route_writes_one_line(async_client, monkeypatch, caplog, agentic):
    from src.database.models.conversation import Conversation
    from src.database.models.message import Message
    from tests.utils.cleaner import cleanup_models
    from tests.utils.utils import create_test_user_and_token

    monkeypatch.setattr("src.routers.message.generate_answer_agentic", _AGENTIC)
    monkeypatch.setattr("src.routers.message.generate_answer", _CLASSIC)
    caplog.set_level(logging.INFO, logger=LOGGER)
    user, token = await create_test_user_and_token()
    headers = {"Authorization": f"Bearer {token}"}
    conversation = Conversation(user_id=user.id, name="latencies")
    await conversation.save()
    url = f"/conversations/{conversation.id}"
    try:
        route = "generate-agentic" if agentic else "messages"
        created = await async_client.post(f"{url}/{route}", json={"query": "hi"}, headers=headers)
        assert created.status_code == 200, created.text
        message_id = created.json()["id"]
        (line,) = _lines(caplog)
        assert getattr(line, "eve.message_id") == message_id
        assert getattr(line, "eve.latency.total_s") == 2.5
        assert getattr(line, "eve.rag.documents") == (1 if agentic else 0)

        caplog.clear()
        retried = await async_client.post(f"{url}/messages/{message_id}/retry", headers=headers)
        assert retried.status_code == 200, retried.text
        (line,) = _lines(caplog)
        assert getattr(line, "eve.message_id") == message_id
    finally:
        saved = await Message.find_all(filter_dict={"conversation_id": conversation.id})
        await cleanup_models([*saved, conversation, user])
