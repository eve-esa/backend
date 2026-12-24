"""The time the client held a turn for its documents counts in the turn time.

The frontend uploads and parses the documents sent with a message before it
calls the agent, and its live clock runs from the send. The request carries
that wait as ``document_wait_seconds``, and ``metadata.latencies`` counts it,
so a reload shows the same total as the live clock.
"""

import asyncio
import math
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.schemas.generation_request import (
    MAX_DOCUMENT_WAIT_SECONDS,
    GenerationRequest,
)
from src.services.agents.core.runner import (
    _build_agentic_latencies,
    generate_answer_agentic_stream_helper,
)
from tests.test_agentic_cut_turn_latencies import (
    _SETUP_S,
    _answer,
    _drain,
    _Graph,
    _last_persist,
    _setup,
    _tool_call,
    _tool_result,
)
from tests.test_agentic_fallback import _ManualClock, _patched_runner

_RUNNER = "src.services.agents.core.runner"
_WAIT_S = 150.0


def _latencies(**kwargs):
    base = dict(
        total_latency=40.0,
        generation_latency=30.0,
        node_latencies={"agent": 20.0},
        setup_latencies={"setup_mcp_tool_loading_s": 4.0},
        first_token_latency=12.0,
        include_first_token=True,
    )
    return _build_agentic_latencies(**{**base, **kwargs})


# ─── 1. The latencies ─────────────────────────────────────────────────────────


def test_the_wait_is_added_to_the_total_and_the_first_token():
    latencies = _latencies(document_wait_s=_WAIT_S)
    assert latencies["total_latency"] == 40.0 + _WAIT_S
    assert latencies["first_token_latency"] == 12.0 + _WAIT_S
    assert latencies["generation_latency"] == 30.0


def test_the_wait_is_its_own_setup_slice_and_the_slices_still_add_up():
    latencies = _latencies(document_wait_s=_WAIT_S)
    assert latencies["setup_documents_s"] == _WAIT_S
    # The rest is what it was without the wait: 40 - 30 - 4.
    assert latencies["other_latency_s"] == pytest.approx(6.0)
    slices = (
        latencies["setup_documents_s"]
        + latencies["setup_mcp_tool_loading_s"]
        + latencies["generation_latency"]
        + latencies["other_latency_s"]
    )
    assert slices == pytest.approx(latencies["total_latency"])


def test_no_wait_changes_nothing():
    assert _latencies(document_wait_s=0.0) == _latencies()
    assert "setup_documents_s" not in _latencies()


def test_the_callers_setup_dict_is_not_changed():
    setup = {"setup_mcp_tool_loading_s": 4.0}
    _latencies(setup_latencies=setup, document_wait_s=_WAIT_S)
    assert setup == {"setup_mcp_tool_loading_s": 4.0}


# ─── 2. The request ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("sent", "kept"),
    [
        (None, 0.0),
        (-3, 0.0),
        ("not a number", 0.0),
        (math.nan, 0.0),
        (12.5, 12.5),
        (MAX_DOCUMENT_WAIT_SECONDS + 1, MAX_DOCUMENT_WAIT_SECONDS),
        (math.inf, MAX_DOCUMENT_WAIT_SECONDS),
    ],
)
def test_the_request_clamps_the_wait_and_never_rejects_it(sent, kept):
    body = {"query": "q"} if sent is None else {"query": "q", "document_wait_seconds": sent}
    assert GenerationRequest(**body).document_wait_seconds == kept


# ─── 3. A streamed turn ───────────────────────────────────────────────────────


def _helper(cancel_event=None):
    return generate_answer_agentic_stream_helper(
        GenerationRequest(
            query="explain this doc",
            llm_type="main",
            agent="react",
            document_wait_seconds=_WAIT_S,
        ),
        conversation_id="c1",
        message_id="m1",
        user_id="test-user",
        cancel_event=cancel_event,
    )


def _patches(graph, clock, persist):
    return (
        patch(f"{_RUNNER}.time.perf_counter", clock),
        _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            _build_tools=_setup(clock),
            persist_message_state=persist,
        ),
    )


async def test_a_finished_turn_stores_the_wait_in_its_time():
    clock = _ManualClock()
    graph = _Graph(clock, [(10, _tool_call()), (20, _tool_result()), (5, _answer())])
    persist = AsyncMock()
    timer, runner = _patches(graph, clock, persist)
    with timer, runner:
        await _drain(_helper())

    latencies = _last_persist(persist)["latencies"]
    assert latencies["total_latency"] == _WAIT_S + _SETUP_S + 35
    assert latencies["setup_documents_s"] == _WAIT_S
    assert latencies["first_token_latency"] > _WAIT_S


async def test_a_cut_turn_stores_the_wait_in_its_time():
    clock = _ManualClock()
    graph = _Graph(clock, [(10, _tool_call()), (20, _tool_result())], hang=True)
    persist = AsyncMock()
    cancel_event = asyncio.Event()
    timer, runner = _patches(graph, clock, persist)
    with timer, runner:
        task = asyncio.create_task(_drain(_helper(cancel_event)))
        await asyncio.wait_for(graph.parked.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

    latencies = _last_persist(persist)["latencies"]
    assert latencies["total_latency"] == _WAIT_S + _SETUP_S + 30
    assert latencies["setup_documents_s"] == _WAIT_S
