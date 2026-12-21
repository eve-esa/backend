"""llm_usage: one row per model call, with the provider's usage unchanged."""

import json
from typing import Any, Dict, List

import httpx
import pytest
from langchain_core.runnables import RunnableLambda

from src.core.llm_manager import LLMManager, ReasoningChatOpenAI, _usage_tracking
from src.routers.openai_proxy import _parse_sse_chunks
from src.services import llm_usage, openai_usage
from src.services.llm_usage import LlmUsageCallback, llm_purpose, resolve_purpose
from src.utils.error_logger import (
    set_api_key_context,
    set_message_context,
    set_user_context,
)

VLLM_USAGE = {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9}
MISTRAL_USAGE = {
    "prompt_tokens": 18,
    "completion_tokens": 2,
    "total_tokens": 20,
    "prompt_tokens_details": {"cached_tokens": 4},
    "completion_tokens_details": {"reasoning_tokens": 0},
    "service_tier": "standard",
}


@pytest.fixture
def rows(monkeypatch) -> List[Dict[str, Any]]:
    written: List[Dict[str, Any]] = []
    monkeypatch.setattr(llm_usage, "write_row", written.append)
    return written


def _sse(*payloads: Dict[str, Any]) -> bytes:
    lines = [f"data: {json.dumps(p)}\n\n" for p in payloads] + ["data: [DONE]\n\n"]
    return "".join(lines).encode()


def _chunk(content: str, *, usage=None, finish=None, choices=True) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "eve-esa/EVE-Instruct",
        "choices": [
            {"index": 0, "delta": {"content": content}, "finish_reason": finish}
        ]
        if choices
        else [],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def _vllm_stream() -> bytes:
    # vLLM and JSC: the usage comes in a last chunk with no choices.
    return _sse(
        _chunk("O"),
        _chunk("K", finish="stop"),
        _chunk("", usage=VLLM_USAGE, choices=False),
    )


def _mistral_stream() -> bytes:
    # Mistral: the usage rides the last content chunk.
    return _sse(_chunk("O"), _chunk("K", finish="stop", usage=MISTRAL_USAGE))


def _completion(usage: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 1,
        "model": "mistral-medium-latest",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}
        ],
        "usage": usage,
    }


def _client(handler, endpoint: str = "main", **extra) -> ReasoningChatOpenAI:
    transport = httpx.MockTransport(handler)
    return ReasoningChatOpenAI(
        api_key="test",
        base_url="http://upstream.test/v1",
        model="eve-esa/EVE-Instruct",
        max_retries=0,
        http_async_client=httpx.AsyncClient(transport=transport),
        http_client=httpx.Client(transport=transport),
        **_usage_tracking(endpoint),
        **extra,
    )


def _streaming_handler(body: bytes, seen: List[Dict[str, Any]] = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    return handler


def _json_handler(payload: Dict[str, Any]):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    return handler


# ── purpose ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "metadata, purpose",
    [
        (None, "unlabelled"),
        ({}, "unlabelled"),
        ({"llm_purpose": "rag_decision", "langgraph_node": "model"}, "rag_decision"),
        ({"lc_source": "summarization", "langgraph_node": "model"}, "summarization"),
        ({"lc_subagent_tool_call_id": "t1", "langgraph_node": "model"}, "subagent"),
        ({"langgraph_node": "model"}, "agent_step"),
        ({"langgraph_node": "agent_fallback"}, "agent_step"),
        ({"langgraph_node": "tools"}, "agent:tools"),
    ],
)
def test_the_purpose_comes_from_the_run_metadata(metadata, purpose):
    assert resolve_purpose(metadata) == purpose


def test_a_label_keeps_the_config_it_is_given():
    config = llm_purpose("classic_answer", {"configurable": {"thread_id": "t"}, "metadata": {"a": 1}})

    assert config["configurable"]["thread_id"] == "t"
    assert config["metadata"] == {"a": 1, "llm_purpose": "classic_answer"}


# ── the callback ───────────────────────────────────────────────────────────


async def test_a_vllm_stream_records_the_usage_chunk_unchanged(rows):
    seen: List[Dict[str, Any]] = []
    llm = _client(_streaming_handler(_vllm_stream(), seen))

    async for _ in llm.astream("hi", config=llm_purpose("hallucination_answer")):
        pass

    assert seen[0]["stream_options"] == {"include_usage": True}
    assert len(rows) == 1
    row = rows[0]
    assert row["purpose"] == "hallucination_answer"
    assert row["endpoint"] == "main"
    assert row["status"] == "ok"
    assert row["response"] == {"model": "eve-esa/EVE-Instruct", "usage": VLLM_USAGE}


async def test_a_mistral_stream_keeps_the_provider_specific_keys(rows):
    llm = _client(_streaming_handler(_mistral_stream()), endpoint="fallback")

    async for _ in llm.astream("hi"):
        pass

    assert rows[0]["response"]["usage"] == MISTRAL_USAGE
    assert rows[0]["endpoint"] == "fallback"
    assert rows[0]["purpose"] == "unlabelled"


async def test_a_non_streamed_call_records_the_usage_without_sdk_none_fields(rows):
    llm = _client(_json_handler(_completion(MISTRAL_USAGE)), endpoint="fallback")

    await llm.ainvoke("hi", config=llm_purpose("rag_decision"))

    assert rows[0]["response"] == {"model": "mistral-medium-latest", "usage": MISTRAL_USAGE}
    assert rows[0]["purpose"] == "rag_decision"


async def test_a_streamed_generate_in_its_own_task_is_still_recorded(rows):
    # A graph streaming messages makes ainvoke stream through agenerate, which
    # runs the model in a gathered task: the usage must still reach the row.
    llm = _client(_streaming_handler(_vllm_stream()), streaming=True)

    await llm.ainvoke("hi")

    assert rows[0]["response"]["usage"] == VLLM_USAGE


async def test_a_label_on_a_chain_reaches_the_model_inside_it(rows):
    llm = _client(_json_handler(_completion(VLLM_USAGE)))
    chain = RunnableLambda(lambda x: x) | llm

    await chain.ainvoke("hi", config=llm_purpose("policy_check"))

    assert [r["purpose"] for r in rows] == ["policy_check"]


async def test_the_row_carries_the_request_user_key_and_message(rows):
    set_user_context("u1")
    set_api_key_context("k1")
    set_message_context("m1")
    try:
        llm = _client(_json_handler(_completion(VLLM_USAGE)))
        await llm.ainvoke("hi")
    finally:
        set_user_context(None)
        set_api_key_context(None)
        set_message_context(None)

    assert (rows[0]["user_id"], rows[0]["api_key_id"], rows[0]["message_id"]) == ("u1", "k1", "m1")


async def test_a_failed_call_is_recorded_as_an_error(rows):
    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    llm = _client(handler)
    with pytest.raises(Exception):
        await llm.ainvoke("hi")

    assert rows[0]["status"] == "error"
    assert rows[0]["response"] is None


def test_a_sync_call_is_recorded(rows):
    llm = _client(_json_handler(_completion(VLLM_USAGE)))

    llm.invoke("hi", config=llm_purpose("classic_answer"))

    assert rows[0]["response"]["usage"] == VLLM_USAGE
    assert rows[0]["purpose"] == "classic_answer"


def test_every_client_the_manager_builds_records_usage():
    client = LLMManager().build_custom_client(
        base_url="http://custom.test/v1", model_name="m", api_key="k"
    )

    assert client.stream_usage is True
    assert [type(cb) for cb in client.callbacks] == [LlmUsageCallback]
    assert client.callbacks[0].endpoint == "custom"


# ── the gateway ────────────────────────────────────────────────────────────


def test_a_gateway_stream_keeps_the_raw_usage():
    chunks = [_vllm_stream()]

    (input_tokens, output_tokens, total_tokens), body = _parse_sse_chunks(chunks)

    assert (input_tokens, output_tokens, total_tokens) == (6, 3, 9)
    assert body["usage"] == VLLM_USAGE


async def test_a_gateway_call_writes_an_llm_usage_row(rows, monkeypatch):
    class _Collection:
        async def insert_one(self, doc):
            return type("R", (), {"inserted_id": "x"})()

    monkeypatch.setattr(openai_usage, "get_collection", lambda _name: _Collection())

    await openai_usage.track_usage(
        user_id="u1",
        caller_type="api_key",
        api_key_id="k1",
        path="/v1/chat/completions",
        method="POST",
        model="jsc/alias-eve",
        endpoint="eve_jsc",
        response_body=_completion(VLLM_USAGE),
        outcome="success",
        latency_ms=12.0,
    )

    assert len(rows) == 1
    row = rows[0]
    assert (row["purpose"], row["endpoint"], row["status"]) == ("gateway", "eve_jsc", "ok")
    assert (row["user_id"], row["api_key_id"], row["message_id"]) == ("u1", "k1", None)
    assert row["response"] == {"model": "mistral-medium-latest", "usage": VLLM_USAGE}
