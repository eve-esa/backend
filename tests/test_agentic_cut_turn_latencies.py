"""Latencies of a streamed agentic turn that does not reach the normal end.

A turn cut by the deadline, the first-answer budget or an error stores
``metadata.latencies`` with the wall time since the turn started, so a reload
shows how long the user waited, not the span of the trace. A user Stop stores
none.

Setup takes ``_SETUP_S`` on the manual clock, so a total measured from the
start of generation instead of the start of the turn fails.
"""

import asyncio
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import NodeTimeoutError

from src.config import AGENTIC_TIMEOUT
from src.database.models.message import Message
from src.schemas.generation_request import GenerationRequest
from src.services.agents.core.runner import (
    _AgenticBudgetTimeout,
    generate_answer_agentic_stream_helper,
)
from src.services.stream_bus import StreamBus
from tests.test_agentic_fallback import _ManualClock, _patched_runner
from tests.test_stop_before_first_token import (  # noqa: F401 (turn is a fixture)
    _answer_pipeline,
    _patch_bus,
    _start,
    turn,
)

_RUNNER = "src.services.agents.core.runner"
_QUERY = "where is my private field site"
_SETUP_S = 3


def _setup(clock, raise_exc=None):
    """``_build_tools`` that takes ``_SETUP_S`` on ``clock``, then returns or raises."""

    async def build(*args, **kwargs):
        clock.advance(_SETUP_S)
        if raise_exc is not None:
            raise raise_exc
        return []

    return AsyncMock(side_effect=build)


def _tool_call():
    return (
        "messages",
        (
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "dummy_search",
                        "args": {"query": "sea ice"},
                        "id": "call-1",
                    }
                ],
            ),
            {"langgraph_node": "agent"},
        ),
    )


def _tool_result():
    return (
        "messages",
        (
            ToolMessage(content="docs", name="dummy_search", tool_call_id="call-1"),
            {"langgraph_node": "tools"},
        ),
    )


def _answer():
    return ("messages", (AIMessage(content="done"), {"langgraph_node": "agent"}))


class _Graph:
    """Moves ``clock`` before each step, then raises ``raise_exc`` or parks on ``gate``.

    ``parked`` is set once every step is out, so a test can cut the turn there.
    """

    def __init__(self, clock, steps, raise_exc=None, hang=False):
        self.clock = clock
        self.steps = steps
        self.raise_exc = raise_exc
        self.hang = hang
        self.parked = asyncio.Event()
        self.gate = asyncio.Event()

    async def astream(self, *args, **kwargs):
        for advance, event in self.steps:
            self.clock.advance(advance)
            yield event
        if self.raise_exc is not None:
            raise self.raise_exc
        if self.hang:
            self.parked.set()
            await self.gate.wait()
            yield _tool_result()
            await asyncio.Event().wait()


async def _drain(gen):
    return [json.loads(e.removeprefix("data: ").strip()) async for e in gen]


def _helper(cancel_event=None):
    return generate_answer_agentic_stream_helper(
        GenerationRequest(query=_QUERY, llm_type="main", agent="react"),
        conversation_id="c1",
        message_id="m1",
        user_id="test-user",
        cancel_event=cancel_event,
    )


def _last_persist(persist: AsyncMock) -> dict:
    assert persist.await_args_list, "the turn was never persisted"
    return persist.await_args_list[-1].kwargs


async def _run(graph, clock, persist, **overrides):
    overrides.setdefault("_build_tools", _setup(clock))
    with (
        patch(f"{_RUNNER}.time.perf_counter", clock),
        _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            persist_message_state=persist,
            **overrides,
        ),
    ):
        return await _drain(_helper())


async def _cut(graph, clock, persist, *, stop: bool, after_park=None):
    """Run the turn in a task, park it, then cut it like the route or the deadline."""
    cancel_event = asyncio.Event()
    with (
        patch(f"{_RUNNER}.time.perf_counter", clock),
        _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            _build_tools=_setup(clock),
            persist_message_state=persist,
        ),
    ):
        task = asyncio.create_task(_drain(_helper(cancel_event)))
        await asyncio.wait_for(graph.parked.wait(), timeout=5)
        if after_park is not None:
            after_park()
        if stop:
            cancel_event.set()
        task.cancel()
        if stop:
            # A Stop ends the turn: the helper absorbs the cancel.
            await asyncio.wait_for(task, timeout=5)
        else:
            # Shutdown or deadline: the cancel goes on to the caller.
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)


# ─── 1. Deadline ──────────────────────────────────────────────────────────────


async def test_the_deadline_stores_the_wall_time_of_the_turn(turn, monkeypatch):
    user, conversation, message = turn
    p1, p2 = _patch_bus(StreamBus())
    with p1, p2, _answer_pipeline("agentic", monkeypatch, hang=True):
        _cm, task = _start("agentic", user, conversation, message, None, deadline=0.3)
        await asyncio.wait_for(task, timeout=5)

    row = await Message.find_by_id_on_primary(message.id)
    assert row.stopped is False
    assert row.metadata["error"]["code"] == "turn_deadline"
    assert row.metadata["error"]["limit_s"] == 0.3
    latencies = row.metadata["latencies"]
    assert 0.25 <= latencies["total_latency"] < 1.0
    assert latencies["generation_latency"] <= latencies["total_latency"]


async def test_a_cancel_during_a_model_call_stores_the_time_since_the_start():
    clock = _ManualClock()
    graph = _Graph(clock, [(10, _tool_call()), (20, _tool_result())], hang=True)
    persist = AsyncMock()

    # The model call in flight runs another 300 s before the deadline lands.
    await _cut(graph, clock, persist, stop=False, after_park=lambda: clock.advance(300))

    kwargs = _last_persist(persist)
    assert kwargs["latencies"]["total_latency"] == _SETUP_S + 330
    assert kwargs["latencies"]["generation_latency"] == 330
    assert kwargs["error"]["type"] == "CancelledError"
    assert kwargs["stopped"] is False
    assert kwargs["trace"]


# ─── 2. First-answer budget ───────────────────────────────────────────────────


async def test_the_budget_timeout_stores_latencies_and_the_trace():
    clock = _ManualClock()
    past = AGENTIC_TIMEOUT + 1
    graph = _Graph(clock, [(5, _tool_call()), (1, _tool_result()), (past, _answer())])
    persist = AsyncMock()

    events = await _run(graph, clock, persist)

    assert events[-1]["type"] == "error"
    kwargs = _last_persist(persist)
    assert kwargs["error"]["code"] == "timeout"
    assert kwargs["error"]["type"] == "_AgenticBudgetTimeout"
    assert kwargs["error"]["limit_s"] == AGENTIC_TIMEOUT
    assert kwargs["latencies"]["total_latency"] == _SETUP_S + 6 + past
    assert kwargs["latencies"]["generation_latency"] == 6 + past
    assert kwargs["trace"]


async def test_the_budget_timeout_frame_names_its_limit():
    clock = _ManualClock()
    graph = _Graph(clock, [(AGENTIC_TIMEOUT + 1, _answer())])

    events = await _run(graph, clock, AsyncMock())

    assert events[-1] == {
        "type": "error",
        "code": "timeout",
        "message": "No final-answer token received within AGENTIC_TIMEOUT",
        "limit_s": AGENTIC_TIMEOUT,
    }


def _node_timeout():
    return NodeTimeoutError(
        "agent", AGENTIC_TIMEOUT + 0.5, kind="run", run_timeout=AGENTIC_TIMEOUT
    )


@pytest.mark.parametrize(
    "exc",
    [
        _AgenticBudgetTimeout("no token", limit_s=AGENTIC_TIMEOUT),
        _node_timeout(),
    ],
    ids=["budget", "node"],
)
async def test_a_timeout_after_text_names_its_limit_on_the_final_frame(exc):
    """The text the user saw stays, and ``final.error`` carries the limit the
    stored row has, so the live notice and the reloaded one read the same."""
    clock = _ManualClock()
    graph = _Graph(clock, [(1, _answer())], raise_exc=exc)
    persist = AsyncMock()

    events = await _run(graph, clock, persist)

    final = events[-1]
    assert final["type"] == "final"
    assert final["answer"] == "done"
    assert final["error"] == {"code": "timeout", "limit_s": AGENTIC_TIMEOUT}
    assert _last_persist(persist)["error"]["limit_s"] == AGENTIC_TIMEOUT


async def test_a_stuck_node_before_any_text_names_its_limit():
    clock = _ManualClock()
    graph = _Graph(clock, [(4, _tool_call())], raise_exc=_node_timeout())
    persist = AsyncMock()

    events = await _run(graph, clock, persist)

    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "timeout"
    assert events[-1]["limit_s"] == AGENTIC_TIMEOUT
    assert _last_persist(persist)["error"]["limit_s"] == AGENTIC_TIMEOUT


async def test_an_error_after_text_has_no_limit_on_the_final_frame():
    clock = _ManualClock()
    graph = _Graph(clock, [(1, _answer())], raise_exc=RuntimeError("boom"))

    events = await _run(graph, clock, AsyncMock())

    assert events[-1]["type"] == "final"
    assert events[-1]["error"] == {"code": "upstream_error"}


# ─── 3. Error mid-turn ────────────────────────────────────────────────────────


async def test_an_error_mid_turn_stores_latencies_and_the_trace():
    clock = _ManualClock()
    graph = _Graph(
        clock,
        [(4, _tool_call()), (3, _tool_result())],
        raise_exc=RuntimeError("upstream exploded"),
    )
    persist = AsyncMock()

    events = await _run(graph, clock, persist)

    assert events[-1]["type"] == "error"
    kwargs = _last_persist(persist)
    assert kwargs["error"]["type"] == "RuntimeError"
    assert kwargs["error"]["message"] == "upstream exploded"
    assert kwargs["latencies"]["total_latency"] == _SETUP_S + 7
    assert kwargs["latencies"]["generation_latency"] == 7
    assert kwargs["trace"]


async def test_an_error_during_setup_stores_the_setup_time():
    clock = _ManualClock()
    graph = _Graph(clock, [])
    persist = AsyncMock()

    events = await _run(
        graph,
        clock,
        persist,
        _build_tools=_setup(clock, raise_exc=RuntimeError("tools down")),
    )

    assert events[-1]["type"] == "error"
    kwargs = _last_persist(persist)
    assert kwargs["error"]["type"] == "RuntimeError"
    assert kwargs["latencies"]["total_latency"] == _SETUP_S
    assert kwargs["latencies"]["generation_latency"] == 0.0


# ─── 4. A user Stop stores no latencies ───────────────────────────────────────


async def test_a_stop_during_a_tool_keeps_the_stop_and_stores_no_latencies():
    clock = _ManualClock()
    graph = _Graph(
        clock, [(8, _tool_call()), (2, _tool_result()), (0, _tool_call())], hang=True
    )
    persist = AsyncMock()

    await _cut(graph, clock, persist, stop=True, after_park=lambda: clock.advance(12))

    kwargs = _last_persist(persist)
    assert kwargs["stopped"] is True
    assert kwargs["error"] is None
    assert kwargs["trace"]
    assert kwargs.get("latencies") is None


async def test_a_stop_seen_between_chunks_stores_no_latencies():
    """The cancel channel set the event: the loop stops at the next chunk."""
    clock = _ManualClock()
    graph = _Graph(
        clock, [(8, _tool_call()), (2, _tool_result()), (0, _tool_call())], hang=True
    )
    persist = AsyncMock()
    cancel_event = asyncio.Event()

    with (
        patch(f"{_RUNNER}.time.perf_counter", clock),
        _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            _build_tools=_setup(clock),
            persist_message_state=persist,
        ),
    ):
        task = asyncio.create_task(_drain(_helper(cancel_event)))
        await asyncio.wait_for(graph.parked.wait(), timeout=5)
        clock.advance(5)
        cancel_event.set()
        graph.gate.set()
        events = await asyncio.wait_for(task, timeout=5)

    assert events[-1]["type"] == "stopped"
    kwargs = _last_persist(persist)
    assert kwargs["stopped"] is True
    assert kwargs["trace"]
    assert kwargs.get("latencies") is None


async def test_a_stop_does_not_build_latencies():
    clock = _ManualClock()
    graph = _Graph(
        clock, [(8, _tool_call()), (2, _tool_result()), (0, _tool_call())], hang=True
    )
    persist = AsyncMock()
    builder = MagicMock(side_effect=ValueError("boom"))

    with patch(f"{_RUNNER}._build_agentic_latencies", builder):
        await _cut(graph, clock, persist, stop=True)

    builder.assert_not_called()
    kwargs = _last_persist(persist)
    assert kwargs["stopped"] is True
    assert kwargs.get("latencies") is None
    assert kwargs["trace"]


# ─── 5. Latencies never mask the original outcome ─────────────────────────────


async def test_a_latency_failure_does_not_replace_the_error(caplog):
    clock = _ManualClock()
    graph = _Graph(
        clock,
        [(4, _tool_call()), (1, _tool_result())],
        raise_exc=RuntimeError("upstream exploded"),
    )
    persist = AsyncMock()

    with (
        caplog.at_level(logging.WARNING, logger=_RUNNER),
        patch(f"{_RUNNER}._build_agentic_latencies", side_effect=ValueError(_QUERY)),
    ):
        events = await _run(graph, clock, persist)

    assert events[-1]["type"] == "error"
    assert events[-1]["message"] == "upstream exploded"
    kwargs = _last_persist(persist)
    assert kwargs["error"]["type"] == "RuntimeError"
    assert kwargs["latencies"] is None
    assert kwargs["trace"]
    # No user text in the log line, not even through the exception.
    assert "Could not build the latencies" in caplog.text
    assert _QUERY not in caplog.text


async def test_a_latency_failure_does_not_lose_the_deadline_cut():
    clock = _ManualClock()
    graph = _Graph(clock, [(10, _tool_call()), (20, _tool_result())], hang=True)
    persist = AsyncMock()

    with patch(f"{_RUNNER}._build_agentic_latencies", side_effect=ValueError("boom")):
        await _cut(graph, clock, persist, stop=False)

    kwargs = _last_persist(persist)
    assert kwargs["stopped"] is False
    assert kwargs["error"]["type"] == "CancelledError"
    assert kwargs["latencies"] is None
    assert kwargs["trace"]
