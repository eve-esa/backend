"""llm_usage: one row per model call, with the provider's usage unchanged."""

import asyncio
import json
from typing import Any, Dict, List

import httpx
import pytest
from unittest.mock import AsyncMock, MagicMock
from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableLambda

from src.core import llm_manager as llm_manager_module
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
    monkeypatch.setattr(llm_usage, "write_row", lambda row, charge=False: written.append(row))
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


_PLATFORM_BUILDERS = {
    "main": "_get_main_llm",
    "fallback": "_get_fallback_llm",
    "satcom_small": "_get_satcom_small_llm",
    "satcom_large": "_get_satcom_large_llm",
    "eve_jsc": "_get_eve_jsc_llm",
    "jsc_large": "_get_jsc_large_llm",
}


def _configured_manager(monkeypatch) -> LLMManager:
    for name in ("MAIN_MODEL_API_KEY", "FALLBACK_MODEL_API_KEY", "SATCOM_RUNPOD_API_KEY", "EVE_JSC_API_KEY"):
        monkeypatch.setattr(llm_manager_module, name, "k")
    manager = LLMManager()
    for attr in ("main", "fallback", "satcom_small", "satcom_large", "eve_jsc"):
        setattr(manager, f"_{attr}_base_url", "http://upstream.test/v1")
        setattr(manager, f"_{attr}_model_name", "m")
    manager._jsc_large_model_name = "m"
    return manager


@pytest.mark.parametrize("endpoint, builder", sorted(_PLATFORM_BUILDERS.items()))
def test_every_platform_client_records_usage(monkeypatch, endpoint, builder):
    client = getattr(_configured_manager(monkeypatch), builder)()

    assert client.stream_usage is True
    assert [type(cb) for cb in client.callbacks] == [LlmUsageCallback]
    assert client.callbacks[0].endpoint == endpoint


def test_a_users_own_model_records_usage_without_stream_options():
    client = LLMManager().build_custom_client(
        base_url="http://custom.test/v1", model_name="m", api_key="k"
    )

    # A server that rejects stream_options would fail every streamed turn.
    assert client.stream_usage is False
    assert [type(cb) for cb in client.callbacks] == [LlmUsageCallback]
    assert client.callbacks[0].endpoint == "custom"


async def test_a_cancelled_call_writes_a_cancelled_row_and_frees_its_run(rows):
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(10)
        return httpx.Response(200, json=_completion(MISTRAL_USAGE))

    llm = _client(slow)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(llm.ainvoke("hi", config=llm_purpose("rag_decision")), 0.1)

    assert [(r["purpose"], r["status"], r["response"]) for r in rows] == [
        ("rag_decision", "cancelled", None)
    ]
    assert llm.callbacks[0]._runs == {}


def test_a_structured_output_stream_keeps_the_nested_usage():
    # beta.chat.completions.stream wraps the provider chunk under "chunk".
    llm = _client(_json_handler({}))
    event = {"type": "chunk", "chunk": {**_chunk("", usage=VLLM_USAGE, choices=False)}}

    llm._convert_chunk_to_generation_chunk(event, AIMessageChunk, {})

    assert llm_usage._take_provider_usage() == {"model": "eve-esa/EVE-Instruct", "usage": VLLM_USAGE}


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


# ── cost and charge ─────────────────────────────────────────────────────────


@pytest.fixture
def written(monkeypatch) -> List[Any]:
    """``(row, charge)`` for each row written."""
    calls: List[Any] = []
    monkeypatch.setattr(
        llm_usage, "write_row", lambda row, charge=False: calls.append((row, charge))
    )
    return calls


async def test_a_model_call_row_carries_its_cost_and_is_charged(written, monkeypatch):
    from tests.utils.plans import SMALL_PRICES, use_prices

    use_prices(monkeypatch, main=SMALL_PRICES)
    llm = _client(_streaming_handler(_vllm_stream()))

    async for _ in llm.astream("hi"):
        pass

    [(row, charge)] = written
    assert row["cost_nano_usd"] == 6 * 75 + 3 * 200
    assert charge is True


async def test_a_users_own_model_call_costs_nothing(written, monkeypatch):
    from tests.utils.plans import SMALL_PRICES, use_prices

    use_prices(monkeypatch, main=SMALL_PRICES, custom=SMALL_PRICES)
    llm = _client(_streaming_handler(_vllm_stream()), endpoint="custom")

    async for _ in llm.astream("hi"):
        pass

    [(row, _charge)] = written
    assert row["cost_nano_usd"] == 0


async def test_a_gateway_row_stores_the_settled_cost_without_charging_it(written, monkeypatch):
    class _Collection:
        async def insert_one(self, doc):
            return type("R", (), {"inserted_id": "x"})()

    monkeypatch.setattr(openai_usage, "get_collection", lambda _name: _Collection())

    await openai_usage.track_usage(
        user_id="u1",
        caller_type="api_key",
        path="/v1/chat/completions",
        method="POST",
        model="eve/eve-esa/EVE-Instruct",
        endpoint="eve",
        response_body=_completion(VLLM_USAGE),
        outcome="success",
        latency_ms=1.0,
        billed_nano_usd=1234,
    )

    [(row, charge)] = written
    assert row["cost_nano_usd"] == 1234
    assert charge is False


async def test_writing_a_charged_row_adds_its_cost_to_the_user():
    from tests.utils.cleaner import cleanup_models
    from tests.utils.plans import seed_spend, stored_spend
    from tests.utils.utils import create_test_user_and_token

    user, _ = await create_test_user_and_token()
    try:
        await seed_spend(user, spent_nano_usd=5, total_nano_usd=50)
        row = llm_usage.usage_row(
            timestamp=llm_usage.datetime.now(llm_usage.timezone.utc),
            purpose="agent_step",
            endpoint="main",
            status="ok",
            response={"model": "m", "usage": VLLM_USAGE},
            user_id=user.id,
            cost_nano_usd=100,
        )
        await llm_usage._insert(dict(row), charge=True)
        assert await stored_spend(user) == (105, 150)

        await llm_usage._insert(dict(row))  # not charged: a gateway row
        assert await stored_spend(user) == (105, 150)
    finally:
        await llm_usage.get_collection(llm_usage.LLM_USAGE_COLLECTION).delete_many(
            {"user_id": user.id}
        )
        await cleanup_models([user])


@pytest.mark.asyncio
async def test_a_failed_charge_still_counts_the_key_tokens(monkeypatch):
    """The API key's token count does not depend on the budget charge succeeding."""
    counted = []

    async def _boom(*_args, **_kwargs):
        raise RuntimeError("usage_periods down")

    async def _count(tokens):
        counted.append(tokens)

    monkeypatch.setattr("src.services.token_rate_limiter.charge_spend", _boom)
    monkeypatch.setattr(llm_usage, "add_tokens", _count)
    monkeypatch.setattr(llm_usage, "get_collection", lambda _name: MagicMock(insert_one=AsyncMock()))
    row = llm_usage.usage_row(
        timestamp=llm_usage.datetime.now(llm_usage.timezone.utc),
        purpose="agent_step",
        endpoint="main",
        status="ok",
        response={"model": "m", "usage": VLLM_USAGE},
        user_id="65a000000000000000000001",
        cost_nano_usd=100,
    )

    await llm_usage._insert(row, charge=True)

    assert counted == [VLLM_USAGE["total_tokens"]]
