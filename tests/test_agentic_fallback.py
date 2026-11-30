"""Unit tests for the agentic LangGraph error-handling layer.

Covers:
- _resolve_agentic_llm_type: request llm_type precedence over AGENTIC_LLM_TYPE
- _build_react_graph: delegates llm_type resolution + in-graph fallback_llm wiring
- _resolve_agentic_llm_client: endpoint chain resolution and honest attribution
- generate_answer_agentic: records in-graph fallback via agent_fallback node
- generate_answer_agentic_stream_helper: no UnboundLocalError on early setup failure
- generate_answer_agentic_stream_helper: pre-answer status event
- node budget semantics: endpoint budget is the idle cap, not the wall clock
- error paths: attribution survives a failed turn, and never contradict a final
"""

import asyncio
import contextlib
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from src.config import AGENTIC_TIMEOUT, MODEL_TIMEOUT
from src.core.llm_manager import LLMManager
from src.services.agents.core.runner import (
    STREAM_TOOL_ARG_MAX_CHARS,
    _build_react_graph,
    _resolve_agentic_llm_client,
    _resolve_agentic_llm_type,
    _serialise_trace_entry,
    generate_answer_agentic,
    generate_answer_agentic_stream_helper,
)
from src.services.agents.core.sandbox import (
    SandboxError,
    _bind_skills_shell,
    open_sandbox,
)
from src.schemas.generation_request import GenerationRequest

_RUNNER = "src.services.agents.core.runner"

pytestmark = pytest.mark.no_db


def _chain_manager(configured=("eve_jsc", "main", "fallback")) -> LLMManager:
    """A manager with a real chain resolver and no real endpoint behind it."""
    manager = LLMManager()
    manager._is_configured = lambda name: name in configured
    for getter in ("_get_eve_jsc_llm", "_get_main_llm", "_get_fallback_llm"):
        setattr(manager, getter, MagicMock(return_value=MagicMock(name=getter)))
    return manager


class _FakeStreamGraph:
    """Graph that streams fallback output then raises the primary-node error.

    ``events`` is a list of ``(mode, payload)`` pairs yielded in order, for
    tests that need the real interleaving of message chunks and node updates;
    it is streamed after ``updates`` and ``messages``.
    """

    def __init__(self, updates=None, messages=None, raise_exc=None, events=None):
        self._updates = updates or []
        self._messages = messages or []
        self._events = events or []
        self._raise = raise_exc

    async def astream(self, *args, **kwargs):
        for update in self._updates:
            yield "updates", update
        for message in self._messages:
            yield "messages", message
        for event in self._events:
            yield event
        if self._raise is not None:
            raise self._raise


class _FakeUpdatesGraph:
    """Minimal stand-in for a compiled graph driving ``astream(stream_mode=...)``."""

    def __init__(self, updates=None, raise_exc=None):
        self._updates = updates or []
        self._raise = raise_exc

    async def astream(self, *args, **kwargs):
        for update in self._updates:
            yield update
        if self._raise is not None:
            raise self._raise


def _fake_agent():
    agent = MagicMock()
    agent.instruction_text.return_value = ""
    agent.prompts = {}
    return agent


def _fake_clock(step: float = 1.0):
    """A ``time.perf_counter`` stand-in advancing by ``step`` seconds a call.

    First call returns ``0.0``, second ``step``, third ``2 * step``, and so
    on, so timing tests can predict exact ``started_at_s``/``latency_s``
    values from the call order alone.
    """
    state = {"value": -step}

    def _tick() -> float:
        state["value"] += step
        return state["value"]

    return _tick


@contextlib.contextmanager
def _patched_runner(**overrides):
    """Patch the runner's external boundaries with sensible async defaults."""
    defaults = {
        "_langgraph_available": True,
        "_build_tools": AsyncMock(return_value=[]),
        "_get_agentic_checkpointer": AsyncMock(return_value=None),
        "_fetch_conversation_context": AsyncMock(return_value=([], None)),
        "_resolve_agent_graph_type": MagicMock(return_value="react"),
        "get_agent_graph": MagicMock(return_value=_fake_agent()),
        "persist_policy_event": AsyncMock(),
        "persist_message_state": AsyncMock(),
        "maybe_rollup_and_trim_history": AsyncMock(),
    }
    defaults.update(overrides)

    with contextlib.ExitStack() as stack:
        applied = {}
        for name, value in defaults.items():
            applied[name] = stack.enter_context(patch(f"{_RUNNER}.{name}", value))
        yield applied


# ─── trace serialisation ──────────────────────────────────────────────────────


class TestSerialiseTraceEntry:
    def test_includes_response_and_usage_metadata(self):
        msg = AIMessage(
            content="answer",
            id="msg-1",
            response_metadata={
                "model_name": "gpt-4",
                "finish_reason": "stop",
                "token_usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            },
            tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "call-1"}],
        )

        entry = _serialise_trace_entry(msg, node="agent", latency_s=1.2)

        assert entry["response_metadata"]["model_name"] == "gpt-4"
        assert entry["usage_metadata"]["total_tokens"] == 15
        assert entry["id"] == "msg-1"
        assert entry["tool_calls"] == [
            {"name": "search", "args": {"q": "x"}, "id": "call-1"}
        ]

    def test_includes_tool_message_correlation_fields(self):
        msg = ToolMessage(
            content="geocode result",
            name="geocode",
            tool_call_id="call-1",
            id="tool-1",
            status="success",
        )

        entry = _serialise_trace_entry(msg, node="tools")

        assert entry["tool_call_id"] == "call-1"
        assert entry["status"] == "success"
        assert entry["id"] == "tool-1"

    def test_includes_started_at_s_when_given(self):
        msg = AIMessage(content="answer")

        entry = _serialise_trace_entry(
            msg, node="agent", latency_s=1.2, started_at_s=0.5
        )

        assert entry["started_at_s"] == 0.5
        assert entry["latency_s"] == 1.2

    def test_tool_message_text_content_block_with_extra_key_is_unwrapped_exactly(
        self,
    ):
        """MCP tool output arrives as content blocks, e.g.
        ``[{"type": "text", "text": "...", "id": "lc_..."}]``. The block's own
        ``text`` string (here itself a JSON document) must come through
        exactly as written, not as the Python repr of the whole list, and the
        extra ``id`` key must not stop it from being recognised as text.
        """
        payload = '{"retrieved_docs": [{"id": "doc-1"}]}'
        msg = ToolMessage(
            content=[{"type": "text", "text": payload, "id": "lc_1"}],
            name="retrieve",
            tool_call_id="call-1",
        )

        entry = _serialise_trace_entry(msg, node="tools")

        assert entry["content"] == payload

    def test_tool_message_mixed_text_and_image_blocks_join_with_placeholder(self):
        msg = ToolMessage(
            content=[
                {"type": "text", "text": "here is the chart"},
                {"type": "image", "source": {"data": "base64..."}},
            ],
            name="render_chart",
            tool_call_id="call-2",
        )

        entry = _serialise_trace_entry(msg, node="tools")

        assert entry["content"] == "here is the chart\n[image]"

    def test_tool_message_plain_string_content_is_unchanged(self):
        msg = ToolMessage(
            content="already a string", name="geocode", tool_call_id="call-3"
        )

        entry = _serialise_trace_entry(msg, node="tools")

        assert entry["content"] == "already a string"

    def test_tool_message_repr_from_the_agent_graph_is_decoded(self):
        """The agent graph builds its ToolMessage with ``str(result)``, so the
        content blocks arrive as the Python repr of the list, already a
        string. The block's text must still come through exactly.
        """
        payload = '{"place_name": "ESRIN", "total_results": 1}'
        msg = ToolMessage(
            content=str([{"type": "text", "text": payload, "id": "lc_1"}]),
            name="geocode_place",
            tool_call_id="call-4",
        )

        entry = _serialise_trace_entry(msg, node="tools")

        assert entry["content"] == payload

    @pytest.mark.parametrize(
        "content",
        [
            '[1, 2, {"a": 1}]',
            '[{"type": "Feature", "properties": {}}]',
            "[not a literal",
        ],
    )
    def test_tool_message_list_like_string_that_is_not_blocks_is_unchanged(
        self, content
    ):
        msg = ToolMessage(content=content, name="geocode", tool_call_id="call-5")

        entry = _serialise_trace_entry(msg, node="tools")

        assert entry["content"] == content

    def test_ai_message_content_blocks_get_the_same_normalisation(self):
        """Some providers stream the assistant message itself as content
        blocks (a text block plus a tool_use block); it must be normalised
        the same way as tool output.
        """
        msg = AIMessage(
            content=[
                {"type": "text", "text": "let me check that"},
                {"type": "tool_use", "id": "call-1", "name": "search", "input": {}},
            ],
        )

        entry = _serialise_trace_entry(msg, node="agent")

        assert entry["content"] == "let me check that\n[tool_use block]"


# ─── _build_react_graph ───────────────────────────────────────────────────────


class TestBuildReactGraph:
    def _make_agent(self):
        agent = MagicMock()
        agent.compile.return_value = MagicMock(name="compiled_graph")
        return agent

    def test_compiles_with_resolved_llm(self):
        agent = self._make_agent()
        fake_llm = MagicMock(name="llm_client")
        fake_llm_manager = MagicMock()
        fake_llm_manager.get_client_for_model.return_value = fake_llm

        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", None), patch(
            "src.services.agents.core.runner.get_shared_llm_manager",
            return_value=fake_llm_manager,
        ):
            graph = _build_react_graph(
                "main",
                tools=[],
                checkpointer=None,
                agent=agent,
                history=[],
                summary=None,
            )

        fake_llm_manager.get_client_for_model.assert_any_call("main")
        fake_llm_manager.get_client_for_model.assert_any_call("fallback")
        agent.compile.assert_called_once()
        compile_kwargs = agent.compile.call_args.kwargs
        assert compile_kwargs["llm"] is fake_llm
        assert callable(compile_kwargs.get("on_policy"))
        assert graph is agent.compile.return_value

    def test_llm_type_override_takes_precedence(self):
        agent = self._make_agent()
        fake_llm_manager = MagicMock()
        fake_llm_manager.get_client_for_model.return_value = MagicMock()

        with patch(
            "src.services.agents.core.runner.get_shared_llm_manager",
            return_value=fake_llm_manager,
        ):
            _build_react_graph(
                "main",
                tools=[],
                checkpointer=None,
                agent=agent,
                llm_type_override="fallback",
            )

        fake_llm_manager.get_client_for_model.assert_called_with("fallback")
        assert fake_llm_manager.get_client_for_model.call_count == 2

    def test_fallback_llm_forwarded_to_compile(self):
        agent = self._make_agent()
        fallback_llm = MagicMock(name="fallback_llm")
        fake_llm_manager = MagicMock()
        fake_llm_manager.get_client_for_model.return_value = MagicMock()

        with patch(
            "src.services.agents.core.runner.get_shared_llm_manager",
            return_value=fake_llm_manager,
        ):
            _build_react_graph(
                "main",
                tools=[],
                checkpointer=None,
                agent=agent,
                fallback_llm=fallback_llm,
            )

        fake_llm_manager.get_client_for_model.assert_called_once_with("main")
        compile_kwargs = agent.compile.call_args.kwargs
        assert compile_kwargs["fallback_llm"] is fallback_llm

    def test_default_in_graph_fallback_llm_wired(self):
        agent = self._make_agent()
        primary_llm = MagicMock(name="primary_llm")
        fallback_llm = MagicMock(name="fallback_llm")
        fake_mgr = MagicMock()

        def get_client(llm_type):
            if llm_type == "fallback":
                return fallback_llm
            return primary_llm

        fake_mgr.get_client_for_model.side_effect = get_client

        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", None), patch(
            "src.services.agents.core.runner.get_shared_llm_manager",
            return_value=fake_mgr,
        ):
            _build_react_graph("main", [], None, agent=agent)

        compile_kwargs = agent.compile.call_args.kwargs
        assert compile_kwargs["llm"] is primary_llm
        assert compile_kwargs["fallback_llm"] is fallback_llm

    def test_llm_run_timeout_forwarded_to_compile(self):
        agent = self._make_agent()
        fake_mgr = MagicMock()
        fake_mgr.get_client_for_model.return_value = MagicMock()

        with patch(f"{_RUNNER}.get_shared_llm_manager", return_value=fake_mgr):
            _build_react_graph("main", [], None, agent=agent, llm_run_timeout=120)

        assert agent.compile.call_args.kwargs["llm_run_timeout"] == 120

    def test_llm_idle_timeout_forwarded_to_compile(self):
        agent = self._make_agent()
        fake_mgr = MagicMock()
        fake_mgr.get_client_for_model.return_value = MagicMock()

        with patch(f"{_RUNNER}.get_shared_llm_manager", return_value=fake_mgr):
            _build_react_graph("main", [], None, agent=agent, llm_idle_timeout=15)

        assert agent.compile.call_args.kwargs["llm_idle_timeout"] == 15

    def test_default_budgets_keep_the_wall_clock_above_the_stall_cap(self):
        """A first-token budget as the wall clock would cap answer *length*."""
        agent = self._make_agent()
        fake_mgr = MagicMock()
        fake_mgr.get_client_for_model.return_value = MagicMock()

        with patch(f"{_RUNNER}.get_shared_llm_manager", return_value=fake_mgr):
            _build_react_graph("main", [], None, agent=agent)

        kwargs = agent.compile.call_args.kwargs
        assert kwargs["llm_run_timeout"] == AGENTIC_TIMEOUT
        assert kwargs["llm_idle_timeout"] == MODEL_TIMEOUT

    def test_custom_llm_still_wires_platform_fallback(self):
        agent = self._make_agent()
        custom_llm = MagicMock(name="custom_llm")
        fallback_llm = MagicMock(name="fallback_llm")
        fake_mgr = MagicMock()
        fake_mgr.get_client_for_model.return_value = fallback_llm

        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", None), patch(
            "src.services.agents.core.runner.get_shared_llm_manager",
            return_value=fake_mgr,
        ):
            _build_react_graph(
                "main",
                tools=[],
                checkpointer=None,
                agent=agent,
                llm=custom_llm,
            )

        fake_mgr.get_client_for_model.assert_called_once_with("fallback")
        compile_kwargs = agent.compile.call_args.kwargs
        assert compile_kwargs["llm"] is custom_llm
        assert compile_kwargs["fallback_llm"] is fallback_llm


# ─── _resolve_agentic_llm_type ────────────────────────────────────────────────


class TestResolveAgenticLlmType:
    def test_explicit_override_wins(self):
        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", "fallback"):
            assert (
                _resolve_agentic_llm_type("main", override="satcom_large")
                == "satcom_large"
            )

    def test_request_overrides_env(self):
        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", "fallback"):
            assert _resolve_agentic_llm_type("main") == "main"

    def test_env_used_when_request_unset(self):
        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", "fallback"):
            assert _resolve_agentic_llm_type(None) == "fallback"

    def test_request_used_when_env_unset(self):
        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", None):
            assert _resolve_agentic_llm_type("main") == "main"

    def test_none_when_neither_set(self):
        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", None):
            assert _resolve_agentic_llm_type(None) is None


class TestBuildReactGraphHonoursRequestLlmType:
    def test_request_llm_type_passed_to_llm_manager(self):
        agent = MagicMock()
        agent.compile.return_value = MagicMock(name="graph")
        fake_mgr = MagicMock()
        fake_mgr.get_client_for_model.return_value = MagicMock()

        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", "fallback"), patch(
            f"{_RUNNER}.get_shared_llm_manager", return_value=fake_mgr
        ):
            _build_react_graph("main", [], None, agent=agent)

        fake_mgr.get_client_for_model.assert_any_call("main")
        fake_mgr.get_client_for_model.assert_any_call("fallback")


# ─── _resolve_agentic_llm_client ──────────────────────────────────────────────


class TestResolveAgenticLlmClient:
    async def test_unnamed_request_takes_the_head_of_the_chain(self):
        manager = _chain_manager()
        request = GenerationRequest(query="hi", agent="react")

        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", None), patch(
            f"{_RUNNER}.get_shared_llm_manager", return_value=manager
        ), patch("src.core.llm_manager.EVE_ENDPOINT_ORDER", "eve_jsc,main,fallback"):
            _llm, metadata = await _resolve_agentic_llm_client(
                request, user_id="test-user"
            )

        assert metadata["agentic_llm_resolved"] == "eve_jsc"
        assert metadata["endpoint"]["chain"] == ["eve_jsc", "main", "fallback"]
        assert metadata["endpoint"]["substituted"] is False

    async def test_open_circuit_moves_the_pick_to_the_next_candidate(self):
        """The resolved name must be the endpoint that will really be called."""
        manager = _chain_manager()
        manager.health.record_failure("eve_jsc", TimeoutError("cold start"))
        request = GenerationRequest(query="hi", agent="react")

        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", None), patch(
            f"{_RUNNER}.get_shared_llm_manager", return_value=manager
        ), patch("src.core.llm_manager.EVE_ENDPOINT_ORDER", "eve_jsc,main,fallback"):
            llm, metadata = await _resolve_agentic_llm_client(
                request, user_id="test-user"
            )

        assert metadata["agentic_llm_resolved"] == "main"
        assert metadata["endpoint"]["answered"] == "main"
        assert metadata["endpoint"]["circuit_open"] == ["eve_jsc"]
        assert llm is manager._get_main_llm.return_value

    async def test_an_unconfigured_explicit_pick_reports_the_substitution(self):
        manager = _chain_manager(configured=("main", "fallback"))
        request = GenerationRequest(query="hi", llm_type="eve_jsc", agent="react")

        with patch(f"{_RUNNER}.AGENTIC_LLM_TYPE", None), patch(
            f"{_RUNNER}.get_shared_llm_manager", return_value=manager
        ):
            _llm, metadata = await _resolve_agentic_llm_client(
                request, user_id="test-user"
            )

        assert metadata["agentic_llm_resolved"] == "fallback"
        assert metadata["endpoint"]["substituted"] is True


# ─── generate_answer_agentic (non-streaming) ──────────────────────────────────


class TestGenerateAnswerAgenticInGraphFallback:
    async def test_in_graph_fallback_recorded_in_metadata(self):
        """A mid-run ``agent_fallback`` update must surface in persisted prompts."""
        updates = [
            {"agent_fallback": {"messages": [AIMessage(content="")]}},
            {"agent": {"messages": [AIMessage(content="final answer")]}},
        ]
        graph = _FakeUpdatesGraph(updates)
        request = GenerationRequest(query="hi", llm_type="main", agent="react")

        with _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
        ):
            (
                final_answer,
                _tool_results,
                _use_rag,
                _latencies,
                prompts,
                _trace,
                _artifact_ids,
            ) = await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert final_answer == "final answer"
        assert prompts["used_fallback_llm"] is True

    async def test_in_graph_fallback_survives_graph_raise(self):
        """Non-streaming must return fallback output when the graph raises afterward."""
        updates = [
            {"agent_fallback": {"messages": [AIMessage(content="")]}},
            {"agent_fallback": {"messages": [AIMessage(content="fallback answer")]}},
        ]
        graph = _FakeUpdatesGraph(updates, raise_exc=TimeoutError("agent timeout"))
        request = GenerationRequest(query="hi", llm_type="main", agent="react")

        with _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
        ) as patched:
            (
                final_answer,
                _tool_results,
                _use_rag,
                _latencies,
                prompts,
                trace,
                _artifact_ids,
            ) = await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert final_answer == "fallback answer"
        assert prompts["used_fallback_llm"] is True
        assert trace
        patched["persist_policy_event"].assert_awaited()
        assert patched["persist_policy_event"].await_args.kwargs["policy"] == "run_timeout"
        assert patched["persist_policy_event"].await_args.kwargs["description"] == (
            "Primary agent node failed after agent_fallback produced an answer"
        )


class TestNonStreamingTraceTiming:
    """``_run_graph`` (the non-streaming path) used to store elapsed-since-run-
    start as each trace entry's ``latency_s``. With a fake clock advancing by
    one second per call, an agent step that requests a tool, the tool's
    result, and the final answer must each get their own start and one-second
    duration, not the cumulative elapsed time.
    """

    async def test_agent_tool_final_chain_gets_exact_timings(self):
        updates = [
            {
                "agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "search", "args": {}, "id": "call-1"}
                            ],
                        )
                    ]
                }
            },
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content="result", name="search", tool_call_id="call-1"
                        )
                    ]
                }
            },
            {"agent": {"messages": [AIMessage(content="final answer")]}},
        ]
        graph = _FakeUpdatesGraph(updates)
        request = GenerationRequest(query="hi", llm_type="main", agent="react")

        with patch(f"{_RUNNER}.time.perf_counter", side_effect=_fake_clock()):
            with _patched_runner(_build_react_graph=MagicMock(return_value=graph)):
                (
                    _final_answer,
                    _documents,
                    _use_rag,
                    _latencies,
                    _prompts,
                    trace,
                    _artifact_ids,
                ) = await generate_answer_agentic(
                    request, user_id="test-user", conversation_id="c1"
                )

        assert [
            {"started_at_s": e["started_at_s"], "latency_s": e["latency_s"]}
            for e in trace
        ] == [
            {"started_at_s": 0.0, "latency_s": 1.0},
            {"started_at_s": 1.0, "latency_s": 1.0},
            {"started_at_s": 2.0, "latency_s": 1.0},
        ]


# ─── generate_answer_agentic_stream_helper (streaming) ────────────────────────


class TestStreamingEarlyFailure:
    async def test_setup_failure_yields_error_event(self):
        """Setup failures must degrade to an error SSE event, not crash the stream."""
        request = GenerationRequest(query="hi", llm_type="main", agent="react")

        with _patched_runner(
            _build_tools=AsyncMock(side_effect=ConnectionError("net")),
        ), patch(f"{_RUNNER}.logger"):
            events = []
            async for event in generate_answer_agentic_stream_helper(
                request,
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            ):
                events.append(event)

        assert events, "expected at least one SSE event"
        assert any('"type": "error"' in e for e in events)

    async def test_agent_fallback_success_persists_metadata_and_trace(self):
        """Fallback answers must persist metadata/trace even if the graph later raises."""
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        graph = _FakeStreamGraph(
            updates=[
                {"agent_fallback": {"messages": [AIMessage(content="")]}},
            ],
            messages=[
                (
                    AIMessage(content="fallback answer"),
                    {"langgraph_node": "agent_fallback"},
                ),
            ],
            raise_exc=TimeoutError("Node 'agent' exceeded its idle timeout"),
        )
        persist = AsyncMock()

        with _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            persist_message_state=persist,
        ) as patched:
            events = []
            async for event in generate_answer_agentic_stream_helper(
                request,
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            ):
                events.append(event)

        assert any('"type": "final"' in e for e in events)
        assert not any('"type": "error"' in e for e in events)
        persist.assert_awaited_once()
        kwargs = persist.await_args.kwargs
        assert kwargs["output"] == "fallback answer"
        assert kwargs["latencies"]["generation_latency"] is not None
        assert kwargs["prompts"]["used_fallback_llm"] is True
        assert kwargs["trace"]
        assert kwargs["trace"][-1]["node"] == "agent_fallback"
        patched["persist_policy_event"].assert_awaited()
        assert patched["persist_policy_event"].await_args.kwargs["policy"] == "run_timeout"

    async def test_in_graph_fallback_reattributes_without_opening_the_circuit(self):
        """The graph swallows the primary's error, so it cannot be classified:
        re-attribute the answer, but never park the endpoint on evidence that
        could be a prompt-level 400 reproducing on every send."""
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        graph = _FakeStreamGraph(
            updates=[{"agent_fallback": {"messages": [AIMessage(content="")]}}],
            messages=[
                (
                    AIMessage(content="fallback answer"),
                    {"langgraph_node": "agent_fallback"},
                ),
            ],
        )
        persist = AsyncMock()
        manager = _chain_manager()

        with _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            persist_message_state=persist,
            get_shared_llm_manager=MagicMock(return_value=manager),
        ):
            async for _event in generate_answer_agentic_stream_helper(
                request,
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            ):
                pass

        endpoint = persist.await_args.kwargs["endpoint"]
        assert endpoint["requested"] == "main"
        assert endpoint["answered"] == "fallback"
        assert endpoint["substituted"] is True
        assert manager.health.is_open("main") is False

    async def test_a_streaming_failure_opens_the_resolved_endpoint(self):
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        graph = _FakeStreamGraph(raise_exc=TimeoutError("no first token"))
        manager = _chain_manager()

        with _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            get_shared_llm_manager=MagicMock(return_value=manager),
        ), patch(f"{_RUNNER}.logger"):
            events = [
                event
                async for event in generate_answer_agentic_stream_helper(
                    request,
                    conversation_id="c1",
                    message_id="m1",
                    user_id="test-user",
                )
            ]

        assert any('"type": "error"' in event for event in events)
        assert manager.health.is_open("main") is True


def _event_payload(event: str) -> dict:
    return json.loads(event.removeprefix("data: ").strip())


class TestStreamingStatusEvent:
    async def test_status_is_the_first_event(self):
        """Tool building blocks for seconds: the UI needs a notice before it."""
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        graph = _FakeStreamGraph(
            messages=[(AIMessage(content="answer"), {"langgraph_node": "agent"})],
        )

        with _patched_runner(_build_react_graph=MagicMock(return_value=graph)):
            events = [
                event
                async for event in generate_answer_agentic_stream_helper(
                    request,
                    conversation_id="c1",
                    message_id="m1",
                    user_id="test-user",
                )
            ]

        assert events, "expected at least one SSE event"
        assert _event_payload(events[0]) == {"type": "status", "content": "Thinking…"}

    async def test_cancelled_turn_emits_only_stopped(self):
        """A turn cancelled before setup must not announce work it never starts."""
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        cancel_event = asyncio.Event()
        cancel_event.set()

        with _patched_runner() as patched:
            events = [
                event
                async for event in generate_answer_agentic_stream_helper(
                    request,
                    conversation_id="c1",
                    message_id="m1",
                    user_id="test-user",
                    cancel_event=cancel_event,
                )
            ]

        assert [_event_payload(event)["type"] for event in events] == ["stopped"]
        patched["_build_tools"].assert_not_awaited()


async def _stream_events(graph) -> list:
    request = GenerationRequest(query="hi", llm_type="main", agent="react")
    with _patched_runner(_build_react_graph=MagicMock(return_value=graph)):
        return [
            _event_payload(event)
            async for event in generate_answer_agentic_stream_helper(
                request,
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            )
        ]


# The keys the legacy client reads. B-S2 adds fields next to them; these keep
# their exact values.
_LEGACY_TOOL_CALL_KEYS = ("type", "content", "tool", "label", "query", "id", "args")
_LEGACY_TOOL_RESULT_KEYS = ("type", "content", "tool", "status", "id")


def _legacy(events: list, kind: str) -> list:
    keys = _LEGACY_TOOL_CALL_KEYS if kind == "tool_call" else _LEGACY_TOOL_RESULT_KEYS
    frames = [e for e in events if e["type"] == kind]
    for frame in frames:
        assert frame["tool_call_id"], "every enriched tool frame carries tool_call_id"
    return [{k: frame[k] for k in keys} for frame in frames]


class TestStructuredToolEvents:
    """The tool events carry machine-readable fields for clients that render
    tool activity themselves. ``content`` keeps the ready-made display string,
    so a client that only knows about it is unaffected.
    """

    async def test_ai_message_tool_call_carries_structured_fields(self):
        graph = _FakeStreamGraph(
            messages=[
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
                (AIMessage(content="done"), {"langgraph_node": "agent"}),
            ],
        )

        events = await _stream_events(graph)

        assert _legacy(events, "tool_call") == [
            {
                "type": "tool_call",
                "content": "Calling dummy search: sea ice",
                "tool": "dummy_search",
                "label": "Calling dummy search",
                "query": "sea ice",
                "id": "call-1",
                "args": {"query": "sea ice"},
            }
        ]

    async def test_long_tool_call_arguments_are_cut_in_the_event(self):
        content = "x" * (STREAM_TOOL_ARG_MAX_CHARS + 50)
        graph = _FakeStreamGraph(
            messages=[
                (
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "write_file",
                                "args": {
                                    "file_path": "plot.py",
                                    "content": content,
                                    "lines": [content, 3],
                                },
                                "id": "call-1",
                            }
                        ],
                    ),
                    {"langgraph_node": "agent"},
                ),
                (AIMessage(content="done"), {"langgraph_node": "agent"}),
            ],
        )

        events = await _stream_events(graph)

        cut = "x" * STREAM_TOOL_ARG_MAX_CHARS + "…"
        [call] = [e for e in events if e["type"] == "tool_call"]
        assert call["args"] == {
            "file_path": "plot.py",
            "content": cut,
            "lines": [cut, 3],
        }

    async def test_tool_result_carries_tool_name_and_status(self):
        graph = _FakeStreamGraph(
            messages=[
                (
                    ToolMessage(
                        content="x" * 300, name="dummy_search", tool_call_id="call-1"
                    ),
                    {"langgraph_node": "tools"},
                ),
                (AIMessage(content="done"), {"langgraph_node": "agent"}),
            ],
        )

        events = await _stream_events(graph)

        assert _legacy(events, "tool_result") == [
            {
                "type": "tool_result",
                "content": "x" * 200,
                "tool": "dummy_search",
                "status": "ok",
                "id": "call-1",
            }
        ]

    async def test_text_marker_tool_calls_carry_structured_fields(self):
        """The `[TOOL_CALLS]` path flushes through _flush_turn_buffer_to_events,
        and a call with no query argument reports ``query`` as null rather than
        as an empty string.
        """
        graph = _FakeStreamGraph(
            messages=[
                (
                    AIMessage(
                        content=(
                            '[TOOL_CALLS]dummy_search{"query": "sea ice"}'
                            "[TOOL_CALLS]dummy_get_sample_report{}"
                        )
                    ),
                    {"langgraph_node": "agent"},
                ),
            ],
        )

        events = await _stream_events(graph)

        assert _legacy(events, "tool_call") == [
            {
                "type": "tool_call",
                "content": "Calling dummy search: sea ice",
                "tool": "dummy_search",
                "label": "Calling dummy search",
                "query": "sea ice",
                "id": "call_0_dummy_search",
                "args": {"query": "sea ice"},
            },
            {
                "type": "tool_call",
                "content": "Calling dummy get sample report…",
                "tool": "dummy_get_sample_report",
                "label": "Calling dummy get sample report",
                "query": None,
                "id": "call_1_dummy_get_sample_report",
                "args": {},
            },
        ]

    async def test_content_stays_the_display_string_for_older_clients(self):
        graph = _FakeStreamGraph(
            messages=[
                (
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "dummy_search", "args": {}, "id": "call-1"}
                        ],
                    ),
                    {"langgraph_node": "agent"},
                ),
                (
                    ToolMessage(
                        content="result", name="dummy_search", tool_call_id="call-1"
                    ),
                    {"langgraph_node": "tools"},
                ),
                (AIMessage(content="done"), {"langgraph_node": "agent"}),
            ],
        )

        events = await _stream_events(graph)

        contents = {e["type"]: e["content"] for e in events if "tool" in e["type"]}
        assert contents == {
            "tool_call": "Calling dummy search…",
            "tool_result": "result",
        }


class TestToolCallQuery:
    """A provider that streams tool arguments sends the tool name first and the
    arguments later, so the first chunk has empty args. The chip must show the
    query, and one call must open one chip: the frontend appends a chip per
    ``tool_call`` event.
    """

    @staticmethod
    def _streamed_call_turn(name, args, call_id="call-1"):
        chunk = AIMessageChunk(
            content="",
            tool_call_chunks=[{"name": name, "args": "", "id": call_id, "index": 0}],
        )
        full = AIMessage(
            content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
        )
        return [
            ("messages", (chunk, {"langgraph_node": "agent"})),
            ("updates", {"agent": {"messages": [full]}}),
        ]

    @staticmethod
    def _tool_answer(name, call_id="call-1"):
        msg = ToolMessage(content="result", name=name, tool_call_id=call_id)
        return [
            ("messages", (msg, {"langgraph_node": "tools"})),
            ("updates", {"tools": {"messages": [msg]}}),
        ]

    async def test_streamed_call_announces_the_query_from_the_update(self):
        graph = _FakeStreamGraph(
            events=[
                *self._streamed_call_turn(
                    "eve_retrieval_retrieve", {"query": "Doppler effect"}
                ),
                *self._tool_answer("eve_retrieval_retrieve"),
                ("messages", (AIMessage(content="done"), {"langgraph_node": "agent"})),
            ]
        )

        events = await _stream_events(graph)

        calls = [e for e in events if e["type"] == "tool_call"]
        assert len(calls) == 1
        assert calls[0]["tool"] == "eve_retrieval_retrieve"
        assert calls[0]["query"] == "Doppler effect"
        assert calls[0]["content"].endswith(": Doppler effect")
        types = [e["type"] for e in events]
        assert types.index("tool_call") < types.index("tool_result")

    async def test_complete_message_and_update_announce_once(self):
        call = {"name": "dummy_search", "args": {"query": "sea ice"}, "id": "call-1"}
        graph = _FakeStreamGraph(
            events=[
                (
                    "messages",
                    (AIMessage(content="", tool_calls=[call]), {"langgraph_node": "agent"}),
                ),
                (
                    "updates",
                    {"agent": {"messages": [AIMessage(content="", tool_calls=[call])]}},
                ),
                *self._tool_answer("dummy_search"),
            ]
        )

        events = await _stream_events(graph)

        assert [e["query"] for e in events if e["type"] == "tool_call"] == ["sea ice"]

    async def test_text_call_parsed_by_the_graph_announces_once(self):
        """The `[TOOL_CALLS]` text is buffered until the node changes, so its
        flush comes after the update in which the graph already parsed it."""
        parsed = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "dummy_search",
                    "args": {"query": "sea ice"},
                    "id": "call_0_dummy_search",
                }
            ],
        )
        text = AIMessageChunk(content='[TOOL_CALLS]dummy_search{"query": "sea ice"}')
        graph = _FakeStreamGraph(
            events=[
                ("messages", (text, {"langgraph_node": "agent"})),
                ("updates", {"agent": {"messages": [parsed]}}),
                *self._tool_answer("dummy_search", "call_0_dummy_search"),
            ]
        )

        events = await _stream_events(graph)

        assert [e["query"] for e in events if e["type"] == "tool_call"] == ["sea ice"]

    async def test_same_call_id_in_the_next_step_opens_a_new_chip(self):
        """Parsed text calls are numbered per step, so `call_0_<tool>` comes
        back in the next agent step and must not be taken for a repeat."""
        graph = _FakeStreamGraph(
            events=[
                *self._streamed_call_turn("dummy_search", {"query": "a"}, "call_0"),
                *self._tool_answer("dummy_search", "call_0"),
                *self._streamed_call_turn("dummy_search", {"query": "b"}, "call_0"),
                *self._tool_answer("dummy_search", "call_0"),
            ]
        )

        events = await _stream_events(graph)

        assert [e["query"] for e in events if e["type"] == "tool_call"] == ["a", "b"]


class TestTraceTiming:
    """The streamed graph used to reset its clock on the first chunk of a new
    node, so an agent step and a tool step both got ``latency_s`` values near
    zero. With a fake clock advancing by one second per call, each step's
    ``started_at_s``/``latency_s`` must reflect the timing contract instead:
    an agent step starts when the previous event ended, a tool step starts
    when the agent step that requested it ended, and the final answer starts
    when the previous event ended and ends at stream completion. Announcing a
    tool call and seeing a tool result each read the clock once more, to
    restart the first-answer budget.

    The events follow LangGraph's order for ``stream_mode=["messages",
    "updates"]``: a node's message chunks, then that node's update.
    """

    @staticmethod
    def _tool_call_turn(tool_calls, streamed_args=None):
        """The first streamed chunk of a tool-calling turn, then the update.

        The chunk carries ``streamed_args`` (the provider has not sent the
        arguments yet), the update carries the complete message.
        """
        chunk_calls = [
            {**call, "args": call["args"] if streamed_args is None else streamed_args}
            for call in tool_calls
        ]
        full = AIMessage(
            content="",
            tool_calls=tool_calls,
            response_metadata={"model_name": "test-model"},
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
            },
        )
        chunk = AIMessage(content="", tool_calls=chunk_calls)
        return [
            ("messages", (chunk, {"langgraph_node": "agent"})),
            ("updates", {"agent": {"messages": [full]}}),
        ]

    @staticmethod
    def _tool_turn(*tool_messages):
        return [
            ("messages", (msg, {"langgraph_node": "tools"})) for msg in tool_messages
        ] + [("updates", {"tools": {"messages": list(tool_messages)}})]

    @staticmethod
    def _answer_turn(text):
        return [
            ("messages", (AIMessage(content=text), {"langgraph_node": "agent"})),
            ("updates", {"agent": {"messages": [AIMessage(content=text)]}}),
        ]

    @staticmethod
    async def _trace_of(graph):
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        with patch(f"{_RUNNER}.time.perf_counter", side_effect=_fake_clock()):
            with _patched_runner(
                _build_react_graph=MagicMock(return_value=graph)
            ) as patched:
                async for _event in generate_answer_agentic_stream_helper(
                    request,
                    conversation_id="c1",
                    message_id="m1",
                    user_id="test-user",
                ):
                    pass
        return patched["persist_message_state"].await_args.kwargs["trace"]

    async def test_agent_tool_final_chain_gets_exact_timings(self):
        graph = _FakeStreamGraph(
            events=[
                *self._tool_call_turn(
                    [{"name": "search", "args": {"q": "x"}, "id": "call-1"}]
                ),
                *self._tool_turn(
                    ToolMessage(
                        content="result", name="search", tool_call_id="call-1"
                    )
                ),
                *self._answer_turn("final answer"),
            ]
        )

        trace = await self._trace_of(graph)

        assert [e["role"] for e in trace] == ["assistant", "tool", "assistant"]
        assert [
            {"started_at_s": e["started_at_s"], "latency_s": e["latency_s"]}
            for e in trace
        ] == [
            {"started_at_s": 0.0, "latency_s": 3.0},
            {"started_at_s": 3.0, "latency_s": 4.0},
            {"started_at_s": 7.0, "latency_s": 7.0},
        ]

    async def test_parallel_tool_calls_share_the_same_start(self):
        graph = _FakeStreamGraph(
            events=[
                *self._tool_call_turn(
                    [
                        {"name": "search", "args": {"q": "a"}, "id": "call-1"},
                        {"name": "search2", "args": {"q": "b"}, "id": "call-2"},
                    ]
                ),
                *self._tool_turn(
                    ToolMessage(
                        content="result-1", name="search", tool_call_id="call-1"
                    ),
                    ToolMessage(
                        content="result-2", name="search2", tool_call_id="call-2"
                    ),
                ),
            ]
        )

        trace = await self._trace_of(graph)

        agent_end = trace[0]["started_at_s"] + trace[0]["latency_s"]
        tool_entries = [e for e in trace if e["role"] == "tool"]
        assert [e["started_at_s"] for e in tool_entries] == [agent_end, agent_end]
        assert [e["latency_s"] for e in tool_entries] == [4.0, 6.0]

    async def test_agent_step_is_traced_from_the_update_with_its_arguments(self):
        """Providers stream tool-call arguments over several chunks, so the
        first chunk with a tool call has ``args == {}``. The trace entry must
        come from the node update: complete arguments, model and usage, and
        one entry per agent step.
        """
        call = {
            "name": "geocode_place",
            "args": {"place_name": "ESRIN", "buffer_km": 2},
            "id": "call-1",
        }
        output = str([{"type": "text", "text": '{"total_results": 1}', "id": "lc_1"}])
        graph = _FakeStreamGraph(
            events=[
                *self._tool_call_turn([call], streamed_args={}),
                *self._tool_turn(
                    ToolMessage(
                        content=output, name="geocode_place", tool_call_id="call-1"
                    )
                ),
                *self._answer_turn("here it is"),
            ]
        )

        trace = await self._trace_of(graph)

        agent_steps = [e for e in trace if e.get("tool_calls")]
        assert len(agent_steps) == 1
        assert [
            {k: v for k, v in c.items() if k != "step"}
            for c in agent_steps[0]["tool_calls"]
        ] == [call]
        assert agent_steps[0]["tool_calls"][0]["step"]["tool_call_id"] == "call-1"
        assert agent_steps[0]["response_metadata"]["model_name"] == "test-model"
        assert agent_steps[0]["usage_metadata"]["total_tokens"] == 12
        tool_step = next(e for e in trace if e["role"] == "tool")
        assert tool_step["content"] == '{"total_results": 1}'


class TestNodeBudgetSemantics:
    """The endpoint budget is a first-token/stall cap, so it belongs on the
    node's idle timeout (whose clock resets on every streamed chunk). Used as
    the run timeout it is a hard wall clock that caps how long an answer may
    be, which is what killed long turns mid-stream.
    """

    def _builder(self):
        return MagicMock(
            return_value=_FakeStreamGraph(
                messages=[(AIMessage(content="answer"), {"langgraph_node": "agent"})]
            )
        )

    # A sentinel, not the configured value: MAIN_MODEL_TIMEOUT happens to equal
    # AGENTIC_TIMEOUT in some environments, which would make the assertions pass
    # whichever budget the runner put where.
    _ENDPOINT_BUDGET = 7

    async def test_stream_path_splits_the_two_budgets(self):
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        builder = self._builder()
        budget = MagicMock(return_value=self._ENDPOINT_BUDGET)

        with _patched_runner(
            _build_react_graph=builder,
            endpoint_timeout=budget,
            get_shared_llm_manager=MagicMock(return_value=_chain_manager()),
        ):
            async for _event in generate_answer_agentic_stream_helper(
                request,
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            ):
                pass

        budget.assert_called_once_with("main")
        kwargs = builder.call_args.kwargs
        assert kwargs["llm_idle_timeout"] == self._ENDPOINT_BUDGET
        assert kwargs["llm_run_timeout"] == AGENTIC_TIMEOUT

    async def test_sync_path_splits_the_two_budgets(self):
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        builder = MagicMock(
            return_value=_FakeUpdatesGraph(
                [{"agent": {"messages": [AIMessage(content="answer")]}}]
            )
        )
        budget = MagicMock(return_value=self._ENDPOINT_BUDGET)

        with _patched_runner(
            _build_react_graph=builder,
            endpoint_timeout=budget,
            get_shared_llm_manager=MagicMock(return_value=_chain_manager()),
        ):
            await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        budget.assert_called_once_with("main")
        kwargs = builder.call_args.kwargs
        assert kwargs["llm_idle_timeout"] == self._ENDPOINT_BUDGET
        assert kwargs["llm_run_timeout"] == AGENTIC_TIMEOUT

    def test_the_endpoint_budget_is_not_the_wall_clock(self):
        """Guard the category error itself: the two budgets are never the same
        quantity, so the endpoint's first-token cap must never land on run.
        """
        agent = MagicMock()
        agent.compile.return_value = MagicMock(name="graph")
        fake_mgr = MagicMock()
        fake_mgr.get_client_for_model.return_value = MagicMock()

        with patch(f"{_RUNNER}.get_shared_llm_manager", return_value=fake_mgr):
            _build_react_graph(
                "main", [], None, agent=agent, llm_idle_timeout=self._ENDPOINT_BUDGET
            )

        kwargs = agent.compile.call_args.kwargs
        assert kwargs["llm_idle_timeout"] == self._ENDPOINT_BUDGET
        assert kwargs["llm_run_timeout"] == AGENTIC_TIMEOUT


class TestErrorPathAttribution:
    async def test_failed_turn_still_persists_endpoint_and_attribution(self):
        """A turn that dies must still say which endpoint answered it: the
        incident doc had endpoint null and agentic_llm_resolved null, so the
        silent substitution behind it was invisible in the database.
        """
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        graph = _FakeStreamGraph(raise_exc=RuntimeError("boom"))
        persist = AsyncMock()

        with _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            persist_message_state=persist,
            get_shared_llm_manager=MagicMock(return_value=_chain_manager()),
            resolve_generated_model_name=MagicMock(return_value="model-x"),
        ), patch(f"{_RUNNER}.logger"):
            events = [
                _event_payload(event)
                async for event in generate_answer_agentic_stream_helper(
                    request,
                    conversation_id="c1",
                    message_id="m1",
                    user_id="test-user",
                )
            ]

        assert events[-1]["type"] == "error"
        kwargs = persist.await_args.kwargs
        assert kwargs["error"]["code"]
        assert kwargs["endpoint"]["answered"] == "main"
        assert kwargs["prompts"]["agentic_llm_resolved"] == "main"
        assert kwargs["generated_model_name"] == "model-x"

    async def test_a_streamed_answer_ends_with_final_not_error(self):
        """The incident client got 28999 characters of answer and then a
        timeout error on top of it. Whatever failed afterwards belongs in
        metadata.error, not in a second, contradictory terminal event.
        """
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        graph = _FakeStreamGraph(
            messages=[
                (AIMessage(content="a long answer"), {"langgraph_node": "agent"}),
            ],
            raise_exc=TimeoutError("Node 'agent_fallback' exceeded its run timeout"),
        )
        persist = AsyncMock()

        with _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            persist_message_state=persist,
            get_shared_llm_manager=MagicMock(return_value=_chain_manager()),
        ), patch(f"{_RUNNER}.logger"):
            events = [
                _event_payload(event)
                async for event in generate_answer_agentic_stream_helper(
                    request,
                    conversation_id="c1",
                    message_id="m1",
                    user_id="test-user",
                )
            ]

        types = [e["type"] for e in events]
        assert "error" not in types
        assert types[-1] == "final"
        assert events[-1]["answer"] == "a long answer"
        # The failure is not swallowed: it is still on the persisted document.
        kwargs = persist.await_args.kwargs
        assert kwargs["error"]["code"]
        assert kwargs["output"] == "a long answer"
        assert kwargs["endpoint"]["answered"] == "main"

    async def test_a_turn_with_nothing_streamed_still_ends_with_error(self):
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        graph = _FakeStreamGraph(raise_exc=TimeoutError("no first token"))

        with _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            get_shared_llm_manager=MagicMock(return_value=_chain_manager()),
        ), patch(f"{_RUNNER}.logger"):
            events = [
                _event_payload(event)
                async for event in generate_answer_agentic_stream_helper(
                    request,
                    conversation_id="c1",
                    message_id="m1",
                    user_id="test-user",
                )
            ]

        assert events[-1]["type"] == "error"


# ─── retrieval documents reaching the UI ──────────────────────────────────────


class _FakeRetrievalTool:
    """Stand-in for the MCP retrieval tool as exposed to the graph."""

    def __init__(self, name="eve_retrieval_retrieve", arg_names=("query", "public_collections")):
        self.name = name
        self.args = {arg: {} for arg in arg_names}


def _retrieval_payload(*doc_ids: str) -> str:
    return json.dumps(
        {
            "retrieved_docs": [
                {
                    "id": doc_id,
                    "score": 0.5,
                    "collection_name": "ESA Earth Observation",
                    "payload": {"title": doc_id},
                    "text": f"text of {doc_id}",
                    "metadata": {},
                }
                for doc_id in doc_ids
            ],
            "latencies": {"retrieval_latency": 0.1},
            "original_query": "q",
            "requery": None,
        }
    )


def _tool_call_message(tool_name: str, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": tool_name, "args": {"query": "q"}, "id": call_id}],
    )


class TestAgenticRetrievalDocuments:
    async def test_retrieval_tool_output_returned_as_documents(self):
        """The retrieval ToolMessage must come back Document-shaped, not raw."""
        updates = [
            {
                "agent": {
                    "messages": [
                        _tool_call_message("eve_retrieval_retrieve", "call-1")
                    ]
                }
            },
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=_retrieval_payload("doc-1", "doc-2"),
                            name="eve_retrieval_retrieve",
                            tool_call_id="call-1",
                        )
                    ]
                }
            },
            {"agent": {"messages": [AIMessage(content="grounded answer")]}},
        ]
        request = GenerationRequest(query="hi", llm_type="main", agent="react")

        with _patched_runner(
            _build_tools=AsyncMock(return_value=[_FakeRetrievalTool()]),
            _build_react_graph=MagicMock(return_value=_FakeUpdatesGraph(updates)),
        ):
            (
                answer,
                documents,
                use_rag,
                _latencies,
                _prompts,
                trace,
                _artifact_ids,
            ) = await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert answer == "grounded answer"
        assert use_rag is True
        assert [d["id"] for d in documents] == ["doc-1", "doc-2"]
        assert documents[0]["collection_name"] == "ESA Earth Observation"
        assert documents[0]["text"] == "text of doc-1"
        assert "tool" not in documents[0]
        # The raw ToolMessage is still on the trace.
        assert any(entry.get("role") == "tool" for entry in trace)

    async def test_non_retrieval_tool_is_not_a_source(self):
        """A geocode call must not flip use_rag or invent documents."""
        updates = [
            {"agent": {"messages": [_tool_call_message("geocode_place", "call-1")]}},
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=json.dumps({"lat": 1.0, "lon": 2.0}),
                            name="geocode_place",
                            tool_call_id="call-1",
                        )
                    ]
                }
            },
            {"agent": {"messages": [AIMessage(content="it is over there")]}},
        ]
        request = GenerationRequest(query="hi", llm_type="main", agent="react")

        with _patched_runner(
            _build_tools=AsyncMock(
                return_value=[
                    _FakeRetrievalTool(),
                    _FakeRetrievalTool(name="geocode_place", arg_names=("place",)),
                ]
            ),
            _build_react_graph=MagicMock(return_value=_FakeUpdatesGraph(updates)),
        ):
            (
                _answer,
                documents,
                use_rag,
                _latencies,
                _prompts,
                _trace,
                _artifact_ids,
            ) = await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert documents == []
        assert use_rag is False

    async def test_retrieval_error_payload_yields_no_documents(self):
        """An erroring retrieval tool must not be reported as a source."""
        updates = [
            {
                "agent": {
                    "messages": [
                        _tool_call_message("eve_retrieval_retrieve", "call-1")
                    ]
                }
            },
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=json.dumps(
                                {"error": "qdrant down", "detail": "timeout"}
                            ),
                            name="eve_retrieval_retrieve",
                            tool_call_id="call-1",
                        )
                    ]
                }
            },
            {"agent": {"messages": [AIMessage(content="sorry")]}},
        ]
        request = GenerationRequest(query="hi", llm_type="main", agent="react")

        with _patched_runner(
            _build_tools=AsyncMock(return_value=[_FakeRetrievalTool()]),
            _build_react_graph=MagicMock(return_value=_FakeUpdatesGraph(updates)),
        ):
            (
                _answer,
                documents,
                use_rag,
                _latencies,
                _prompts,
                _trace,
                _artifact_ids,
            ) = await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert documents == []
        assert use_rag is False

    async def test_empty_retrieval_still_counts_as_rag(self):
        """A retrieval that found nothing is still a retrieval: use_rag stays True."""
        updates = [
            {
                "agent": {
                    "messages": [
                        _tool_call_message("eve_retrieval_retrieve", "call-1")
                    ]
                }
            },
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=_retrieval_payload(),
                            name="eve_retrieval_retrieve",
                            tool_call_id="call-1",
                        )
                    ]
                }
            },
            {"agent": {"messages": [AIMessage(content="nothing found")]}},
        ]
        request = GenerationRequest(query="hi", llm_type="main", agent="react")

        with _patched_runner(
            _build_tools=AsyncMock(return_value=[_FakeRetrievalTool()]),
            _build_react_graph=MagicMock(return_value=_FakeUpdatesGraph(updates)),
        ):
            (
                _answer,
                documents,
                use_rag,
                _latencies,
                _prompts,
                _trace,
                _artifact_ids,
            ) = await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert documents == []
        assert use_rag is True

    async def test_tool_message_without_name_falls_back_to_call_id(self):
        """A provider that drops ToolMessage.name must not lose the documents."""
        updates = [
            {
                "agent": {
                    "messages": [
                        _tool_call_message("eve_retrieval_retrieve", "call-1")
                    ]
                }
            },
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=_retrieval_payload("doc-1"),
                            tool_call_id="call-1",
                        )
                    ]
                }
            },
            {"agent": {"messages": [AIMessage(content="grounded answer")]}},
        ]
        request = GenerationRequest(query="hi", llm_type="main", agent="react")

        with _patched_runner(
            _build_tools=AsyncMock(return_value=[_FakeRetrievalTool()]),
            _build_react_graph=MagicMock(return_value=_FakeUpdatesGraph(updates)),
        ):
            (
                _answer,
                documents,
                use_rag,
                _latencies,
                _prompts,
                _trace,
                _artifact_ids,
            ) = await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert [d["id"] for d in documents] == ["doc-1"]
        assert use_rag is True

    async def test_streaming_persists_documents(self):
        """The streamed pipeline is the production default: it must persist sources."""
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        graph = _FakeStreamGraph(
            messages=[
                (
                    _tool_call_message("eve_retrieval_retrieve", "call-1"),
                    {"langgraph_node": "agent"},
                ),
                (
                    ToolMessage(
                        content=_retrieval_payload("doc-1", "doc-2"),
                        name="eve_retrieval_retrieve",
                        tool_call_id="call-1",
                    ),
                    {"langgraph_node": "tools"},
                ),
                (AIMessage(content="grounded answer"), {"langgraph_node": "agent"}),
            ],
        )
        persist = AsyncMock()

        with _patched_runner(
            _build_tools=AsyncMock(return_value=[_FakeRetrievalTool()]),
            _build_react_graph=MagicMock(return_value=graph),
            persist_message_state=persist,
        ):
            events = [
                _event_payload(event)
                async for event in generate_answer_agentic_stream_helper(
                    request,
                    conversation_id="c1",
                    message_id="m1",
                    user_id="test-user",
                )
            ]

        assert events[-1]["type"] == "final"
        persist.assert_awaited_once()
        kwargs = persist.await_args.kwargs
        assert kwargs["use_rag"] is True
        assert [d["id"] for d in kwargs["documents"]] == ["doc-1", "doc-2"]
        assert kwargs["documents"][0]["text"] == "text of doc-1"

    async def test_streaming_non_retrieval_tool_persists_no_documents(self):
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        graph = _FakeStreamGraph(
            messages=[
                (
                    _tool_call_message("geocode_place", "call-1"),
                    {"langgraph_node": "agent"},
                ),
                (
                    ToolMessage(
                        content=json.dumps({"lat": 1.0}),
                        name="geocode_place",
                        tool_call_id="call-1",
                    ),
                    {"langgraph_node": "tools"},
                ),
                (AIMessage(content="over there"), {"langgraph_node": "agent"}),
            ],
        )
        persist = AsyncMock()

        with _patched_runner(
            _build_tools=AsyncMock(return_value=[_FakeRetrievalTool()]),
            _build_react_graph=MagicMock(return_value=graph),
            persist_message_state=persist,
        ):
            async for _event in generate_answer_agentic_stream_helper(
                request,
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            ):
                pass

        kwargs = persist.await_args.kwargs
        assert kwargs["documents"] == []
        assert kwargs["use_rag"] is False


# ─── setup latencies ──────────────────────────────────────────────────────────

_SETUP_LATENCY_KEYS = (
    "setup_mcp_tool_loading_s",
    "setup_checkpointer_s",
    "setup_loading_history_s",
    "setup_llm_resolve_s",
    "setup_graph_compile_s",
)


def _assert_setup_latency_sums(latencies: dict) -> None:
    """Named setup steps, generation, and the remainder are the whole total.

    ``node_<name>_s`` and ``generation_unattributed_s`` are the whole
    ``generation_latency``, so they are not added on top of it.
    """
    setup_sum = sum(latencies[key] for key in _SETUP_LATENCY_KEYS)
    node_sum = sum(
        value
        for key, value in latencies.items()
        if key.startswith("node_") and key.endswith("_s")
    )
    assert latencies["generation_latency"] == (
        node_sum + latencies["generation_unattributed_s"]
    )
    assert latencies["total_latency"] == (
        setup_sum + latencies["generation_latency"] + latencies["other_latency_s"]
    )


class TestAgenticSetupLatencies:
    """Setup keys are exact under ``_fake_clock``: each step is one tick.

    The clock advances one second per ``perf_counter`` call, so a step bounded
    by two calls is exactly 1.0s and the sums are exact, not approximate.
    """

    async def test_non_streaming_records_setup_steps(self):
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        graph = _FakeUpdatesGraph(
            updates=[{"agent": {"messages": [AIMessage(content="final answer")]}}]
        )

        with patch(f"{_RUNNER}.time.perf_counter", side_effect=_fake_clock()):
            with _patched_runner(_build_react_graph=MagicMock(return_value=graph)):
                (
                    _answer,
                    _documents,
                    _use_rag,
                    latencies,
                    _prompts,
                    _trace,
                    _artifact_ids,
                ) = await generate_answer_agentic(
                    request, user_id="test-user", conversation_id="c1"
                )

        assert {key: latencies[key] for key in _SETUP_LATENCY_KEYS} == {
            key: 1.0 for key in _SETUP_LATENCY_KEYS
        }
        assert latencies["node_agent_s"] == 1.0
        assert latencies["generation_latency"] == 2.0
        assert latencies["generation_unattributed_s"] == 1.0
        assert latencies["other_latency_s"] == 8.0
        assert latencies["total_latency"] == 15.0
        assert "first_token_latency" not in latencies
        _assert_setup_latency_sums(latencies)

    async def test_streaming_records_setup_steps(self):
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        graph = _FakeStreamGraph(
            messages=[(AIMessage(content="answer"), {"langgraph_node": "agent"})]
        )
        persist = AsyncMock()

        with patch(f"{_RUNNER}.time.perf_counter", side_effect=_fake_clock()):
            with _patched_runner(
                _build_react_graph=MagicMock(return_value=graph),
                persist_message_state=persist,
            ):
                events = [
                    _event_payload(event)
                    async for event in generate_answer_agentic_stream_helper(
                        request,
                        conversation_id="c1",
                        message_id="m1",
                        user_id="test-user",
                    )
                ]

        assert events[-1]["type"] == "final"
        latencies = persist.await_args.kwargs["latencies"]
        assert {key: latencies[key] for key in _SETUP_LATENCY_KEYS} == {
            key: 1.0 for key in _SETUP_LATENCY_KEYS
        }
        assert latencies["node_agent_s"] == 3.0
        assert latencies["generation_latency"] == 5.0
        assert latencies["generation_unattributed_s"] == 2.0
        assert latencies["first_token_latency"] == 14.0
        assert latencies["other_latency_s"] == 7.0
        assert latencies["total_latency"] == 17.0
        _assert_setup_latency_sums(latencies)
        assert events[-1]["latencies"]["generation_unattributed_s"] == (
            latencies["generation_unattributed_s"]
        )


def _deep_fallback_update() -> dict:
    """One deep ``model`` update whose answer came from the fallback model."""
    return {
        "model": {
            "messages": [
                AIMessage(
                    content="x",
                    response_metadata={
                        "eve_fallback_used": True,
                        "eve_fallback_latency_s": 1.5,
                    },
                )
            ]
        }
    }


def _assert_no_dotted_latency_keys(latencies: dict) -> None:
    dotted = [key for key in latencies if "." in key]
    assert dotted == []


class TestDeepAgentGraph:
    def test_get_agent_graph_returns_deep_agent(self):
        pytest.importorskip("deepagents")
        # Agents refs before the deep graph (v0.5.5, main without the branch)
        # have no module. The suite must stay green until that graph ships.
        deep_graph = pytest.importorskip("agents.graphs.deep.graph")
        from src.services.agents.core.registry import get_agent_graph

        assert isinstance(get_agent_graph("deep"), deep_graph.DeepAgent)


class TestDeepFallbackAttribution:
    async def test_non_streaming_marks_fallback_without_a_fallback_node(self):
        graph = _FakeUpdatesGraph([_deep_fallback_update()])
        request = GenerationRequest(query="hi", llm_type="main", agent="deep")

        with _patched_runner(_build_react_graph=MagicMock(return_value=graph)):
            (
                final_answer,
                _documents,
                _use_rag,
                latencies,
                prompts,
                trace,
                _artifact_ids,
            ) = await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert final_answer == "x"
        assert prompts["used_fallback_llm"] is True
        assert prompts["agentic_llm_resolved"] == "fallback"
        assert prompts["endpoint"]["answered"] == "fallback"
        assert latencies["fallback_latency_s"] == 1.5
        assert "node_agent_fallback_s" not in latencies
        assert trace[0]["node"] == "model"

    async def test_streaming_marks_fallback_on_persisted_state(self):
        request = GenerationRequest(query="hi", llm_type="main", agent="deep")
        graph = _FakeStreamGraph(updates=[_deep_fallback_update()])
        persist = AsyncMock()

        with _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            persist_message_state=persist,
        ):
            async for _event in generate_answer_agentic_stream_helper(
                request,
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            ):
                pass

        kwargs = persist.await_args.kwargs
        assert kwargs["prompts"]["used_fallback_llm"] is True
        assert kwargs["prompts"]["agentic_llm_resolved"] == "fallback"
        assert kwargs["endpoint"]["answered"] == "fallback"
        assert kwargs["latencies"]["fallback_latency_s"] == 1.5
        assert "node_agent_fallback_s" not in kwargs["latencies"]

    async def test_react_fallback_node_without_marker_skips_fallback_latency_s(self):
        """An ``agent_fallback`` update with no marker stores only the node key.

        Agents builds before the fallback stamp send this shape. The node
        clock stays ``node_agent_fallback_s``.
        """
        updates = [
            {"agent_fallback": {"messages": [AIMessage(content="fallback answer")]}},
        ]
        graph = _FakeUpdatesGraph(updates)
        request = GenerationRequest(query="hi", llm_type="main", agent="react")

        with _patched_runner(_build_react_graph=MagicMock(return_value=graph)):
            (
                _answer,
                _documents,
                _use_rag,
                latencies,
                prompts,
                _trace,
                _artifact_ids,
            ) = await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert prompts["used_fallback_llm"] is True
        assert "node_agent_fallback_s" in latencies
        assert "fallback_latency_s" not in latencies

    async def test_react_fallback_marker_records_both_latency_keys(self):
        """A stamped ``agent_fallback`` message adds ``fallback_latency_s``."""
        updates = [
            {
                "agent_fallback": {
                    "messages": [
                        AIMessage(
                            content="fallback answer",
                            response_metadata={
                                "eve_fallback_used": True,
                                "eve_fallback_latency_s": 1.5,
                            },
                        )
                    ]
                }
            },
        ]
        graph = _FakeUpdatesGraph(updates)
        request = GenerationRequest(query="hi", llm_type="main", agent="react")

        with _patched_runner(_build_react_graph=MagicMock(return_value=graph)):
            (
                _answer,
                _documents,
                _use_rag,
                latencies,
                prompts,
                _trace,
                _artifact_ids,
            ) = await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert prompts["used_fallback_llm"] is True
        assert latencies["fallback_latency_s"] == 1.5
        assert "node_agent_fallback_s" in latencies


class TestDeepLatencyKeys:
    async def test_non_streaming_renames_model_and_drops_hook_nodes(self):
        updates = [
            {
                "PatchToolCallsMiddleware.before_agent": {
                    "messages": [AIMessage(content="hook")]
                }
            },
            {"model": {"messages": [AIMessage(content="answer")]}},
            {
                "tools": {
                    "messages": [
                        ToolMessage(content="ok", name="search", tool_call_id="c1")
                    ]
                }
            },
        ]
        graph = _FakeUpdatesGraph(updates)
        request = GenerationRequest(query="hi", llm_type="main", agent="deep")

        with _patched_runner(_build_react_graph=MagicMock(return_value=graph)):
            (
                _answer,
                _documents,
                _use_rag,
                latencies,
                _prompts,
                trace,
                _artifact_ids,
            ) = await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert "node_agent_s" in latencies
        assert "node_tools_s" in latencies
        _assert_no_dotted_latency_keys(latencies)
        assert [entry["node"] for entry in trace] == [
            "PatchToolCallsMiddleware.before_agent",
            "model",
            "tools",
        ]

    async def test_streaming_renames_model_and_drops_hook_nodes(self):
        request = GenerationRequest(query="hi", llm_type="main", agent="deep")
        graph = _FakeStreamGraph(
            messages=[
                (
                    AIMessage(content="a"),
                    {"langgraph_node": "PatchToolCallsMiddleware.before_agent"},
                ),
                (AIMessage(content="b"), {"langgraph_node": "tools"}),
                (AIMessage(content="c"), {"langgraph_node": "model"}),
            ]
        )
        persist = AsyncMock()

        with _patched_runner(
            _build_react_graph=MagicMock(return_value=graph),
            persist_message_state=persist,
        ):
            async for _event in generate_answer_agentic_stream_helper(
                request,
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            ):
                pass

        latencies = persist.await_args.kwargs["latencies"]
        assert "node_agent_s" in latencies
        assert "node_tools_s" in latencies
        _assert_no_dotted_latency_keys(latencies)
        assert persist.await_args.kwargs["trace"][-1]["node"] == "model"


# ─── sandbox ──────────────────────────────────────────────────────────────────

_MISSING = object()


class _RecordingSandbox:
    """Stand-in for a provider session. Records uploads, local closes, and kills."""

    def __init__(self, upload_error=None):
        self.uploads: list = []
        self.closed = 0
        self.destroyed = 0
        self.renewals: list = []
        self.upload_error = upload_error

    def upload_files(self, files):
        self.uploads.append(list(files))
        return [SimpleNamespace(path=path, error=self.upload_error) for path, _ in files]

    def close(self):
        self.closed += 1

    def destroy(self):
        self.destroyed += 1
        self.closed += 1

    def renew(self, timeout):
        self.renewals.append(timeout)


class _DeclaringAgent:
    """``compile`` declares ``backend``, unlike a MagicMock."""

    def __init__(self, graph):
        self._graph = graph
        self.compile_kwargs = None
        self.prompts = {}
        self.name = "deep"

    def instruction_text(self, **_kwargs):
        return ""

    def compile(self, backend=_MISSING, skills=_MISSING, **kwargs):
        self.compile_kwargs = dict(kwargs)
        if backend is not _MISSING:
            self.compile_kwargs["backend"] = backend
        if skills is not _MISSING:
            self.compile_kwargs["skills"] = skills
        return self._graph


def _skills_tree(tmp_path, monkeypatch):
    skill = tmp_path / "eo" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_bytes(b"hello skill")
    monkeypatch.setenv("EVE_AGENT_SKILLS_DIR", str(tmp_path))
    return skill


def _install_agentcore(monkeypatch, sandbox=None):
    sandbox = sandbox or _RecordingSandbox()
    created: list = []
    module = types.ModuleType("langchain_agentcore_codeinterpreter")

    class AgentCoreSandbox:
        @staticmethod
        def create(**kwargs):
            created.append(kwargs)
            return sandbox

    module.AgentCoreSandbox = AgentCoreSandbox
    monkeypatch.setitem(sys.modules, "langchain_agentcore_codeinterpreter", module)
    return sandbox, created


def _install_opensandbox(monkeypatch, sandbox=None):
    sandbox = sandbox or _RecordingSandbox()
    created: list = []
    module = types.ModuleType("opensandbox")
    config = types.ModuleType("opensandbox.config")
    adapter = types.ModuleType("langchain_opensandbox")

    class ConnectionConfigSync:
        def __init__(self, domain=None, protocol="http", api_key=None):
            self.domain = domain
            self.protocol = protocol
            self.api_key = api_key

    class SandboxSync:
        @staticmethod
        def create(image, connection_config=None, **kwargs):
            created.append(
                {"image": image, "connection_config": connection_config, **kwargs}
            )
            return sandbox

    class OpenSandboxBackend:
        def __init__(self, sandbox):
            self.sandbox = sandbox

        def upload_files(self, files):
            return self.sandbox.upload_files(files)

    module.SandboxSync = SandboxSync
    config.ConnectionConfigSync = ConnectionConfigSync
    adapter.OpenSandboxBackend = OpenSandboxBackend
    monkeypatch.setitem(sys.modules, "opensandbox", module)
    monkeypatch.setitem(sys.modules, "opensandbox.config", config)
    monkeypatch.setitem(sys.modules, "langchain_opensandbox", adapter)
    return sandbox, created


async def _finish_workspace_sync() -> None:
    """Wait for the post-turn workspace save. It detaches the sandbox."""
    pending = [
        task
        for task in asyncio.all_tasks()
        if task.get_name().startswith("workspace-sync")
    ]
    if pending:
        await asyncio.gather(*pending)


def _inline_threads(*module_paths: str):
    """Run ``asyncio.to_thread`` inline and record the callable names."""
    names: list = []

    async def _run(fn, /, *args, **kwargs):
        names.append(getattr(fn, "__name__", repr(fn)))
        return fn(*args, **kwargs)

    paths = module_paths or ("src.services.agents.core.sandbox",)

    class _Spy:
        def __enter__(self):
            self._stack = contextlib.ExitStack()
            for path in paths:
                self._stack.enter_context(
                    patch(f"{path}.asyncio.to_thread", side_effect=_run)
                )
            return self

        def __exit__(self, *exc):
            return self._stack.__exit__(*exc)

    return names, _Spy()


class TestSandbox:
    async def test_unset_provider_starts_nothing(self, monkeypatch):
        monkeypatch.delenv("SANDBOX_PROVIDER", raising=False)
        names, spy = _inline_threads()
        with spy:
            assert await open_sandbox() is None
        assert names == []

    async def test_none_provider_starts_nothing(self, monkeypatch):
        monkeypatch.setenv("SANDBOX_PROVIDER", "none")
        assert await open_sandbox() is None

    async def test_unknown_provider_raises(self, monkeypatch):
        monkeypatch.setenv("SANDBOX_PROVIDER", "modal")
        with pytest.raises(SandboxError, match="unknown SANDBOX_PROVIDER"):
            await open_sandbox()

    async def test_agentcore_create_args_and_skills_upload(self, tmp_path, monkeypatch):
        _skills_tree(tmp_path, monkeypatch)
        monkeypatch.setenv("SANDBOX_PROVIDER", "agentcore")
        monkeypatch.setenv("SANDBOX_AGENTCORE_REGION", "eu-west-1")
        monkeypatch.delenv("SANDBOX_AGENTCORE_IDENTIFIER", raising=False)
        sandbox, created = _install_agentcore(monkeypatch)
        names, spy = _inline_threads()

        from src.services.agents.core.sandbox import close_sandbox

        with spy:
            session = await open_sandbox()
            await close_sandbox(session)

        # The session only sets the retry policy (one attempt, so a timed out
        # executeCommand is not sent again). Credentials stay on the default chain.
        boto3_session = created[0].pop("boto3_session")
        assert created == [
            {
                "region": "eu-west-1",
                "identifier": "aws.codeinterpreter.v1",
                "session_timeout_seconds": 3600,
            }
        ]
        assert boto3_session._session.get_default_client_config().retries == {
            "total_max_attempts": 1
        }
        assert sandbox.uploads == [[("/skills/eo/SKILL.md", b"hello skill")]]
        assert sandbox.closed == 1
        assert names == ["_open_sync", "close"]

    def test_skills_shell_rewrites_the_absolute_path(self):
        calls: list[str] = []

        class _Inner:
            def execute(self, command, *, timeout=None):
                calls.append(command)
                if command == "pwd":
                    return SimpleNamespace(output="/opt/sandbox\n", exit_code=0)
                return SimpleNamespace(output="ran", exit_code=0, timeout=timeout)

        backend = _bind_skills_shell(_Inner())
        command = "python3 /skills/roll-dice/scripts/roll.py"
        assert backend.execute(command).output == "ran"
        assert calls == ["pwd", "python3 /opt/sandbox/skills/roll-dice/scripts/roll.py"]
        backend.execute("python3 /opt/sandbox/skills/roll-dice/scripts/roll.py")
        assert calls[-1] == "python3 /opt/sandbox/skills/roll-dice/scripts/roll.py"

    def test_artifacts_shell_rewrites_the_absolute_path(self):
        calls: list[str] = []

        class _Inner:
            def execute(self, command, *, timeout=None):
                calls.append(command)
                if command == "pwd":
                    return SimpleNamespace(output="/opt/sandbox\n", exit_code=0)
                return SimpleNamespace(output="ran", exit_code=0)

        backend = _bind_skills_shell(_Inner())
        command = "cat /artifacts/abc/report.txt"
        assert backend.execute(command).output == "ran"
        assert calls == ["pwd", "cat /opt/sandbox/artifacts/abc/report.txt"]

    def test_skills_shell_leaves_a_root_cwd_unchanged(self):
        calls: list[str] = []

        class _Inner:
            def execute(self, command, *, timeout=None):
                calls.append(command)
                return SimpleNamespace(output="/\n", exit_code=0)

        backend = _bind_skills_shell(_Inner())
        command = "python3 /skills/roll-dice/scripts/roll.py"
        backend.execute(command)
        assert calls == ["pwd", command]

    async def test_agentcore_identifier_is_passed_through(self, tmp_path, monkeypatch):
        _skills_tree(tmp_path, monkeypatch)
        monkeypatch.setenv("SANDBOX_PROVIDER", "agentcore")
        monkeypatch.setenv("SANDBOX_AGENTCORE_REGION", "eu-west-1")
        arn = "arn:aws:bedrock-agentcore::aws:code-interpreter/aws.codeinterpreter.v1"
        monkeypatch.setenv("SANDBOX_AGENTCORE_IDENTIFIER", arn)
        _sandbox, created = _install_agentcore(monkeypatch)

        session = await open_sandbox()
        from src.services.agents.core.sandbox import close_sandbox

        await close_sandbox(session)

        assert created[0]["identifier"] == arn

    async def test_agentcore_requires_region_before_any_call(self, monkeypatch):
        monkeypatch.setenv("SANDBOX_PROVIDER", "agentcore")
        monkeypatch.delenv("SANDBOX_AGENTCORE_REGION", raising=False)
        with pytest.raises(SandboxError, match="SANDBOX_AGENTCORE_REGION"):
            await open_sandbox()

    async def test_upload_error_closes_and_raises(self, tmp_path, monkeypatch):
        _skills_tree(tmp_path, monkeypatch)
        monkeypatch.setenv("SANDBOX_PROVIDER", "agentcore")
        monkeypatch.setenv("SANDBOX_AGENTCORE_REGION", "eu-west-1")
        sandbox, _created = _install_agentcore(
            monkeypatch, _RecordingSandbox(upload_error="disk full")
        )

        with pytest.raises(SandboxError, match="disk full"):
            await open_sandbox()

        assert sandbox.closed == 1

    async def test_missing_deep_graph_skips_upload(self, monkeypatch):
        monkeypatch.setenv("SANDBOX_PROVIDER", "agentcore")
        monkeypatch.setenv("SANDBOX_AGENTCORE_REGION", "eu-west-1")
        sandbox, _created = _install_agentcore(monkeypatch)
        monkeypatch.setattr(
            "src.services.agents.core.sandbox._skills_directory", lambda: None
        )

        session = await open_sandbox()
        from src.services.agents.core.sandbox import close_sandbox

        await close_sandbox(session)

        assert sandbox.uploads == []

    async def test_opensandbox_create_args(self, tmp_path, monkeypatch):
        _skills_tree(tmp_path, monkeypatch)
        monkeypatch.setenv("SANDBOX_PROVIDER", "opensandbox")
        monkeypatch.setenv("SANDBOX_OPENSANDBOX_DOMAIN", "sandbox.internal:8080")
        monkeypatch.setenv("SANDBOX_OPENSANDBOX_PROTOCOL", "https")
        monkeypatch.setenv("SANDBOX_OPENSANDBOX_API_KEY", "secret")
        monkeypatch.setenv("SANDBOX_OPENSANDBOX_IMAGE", "python:3.11")
        monkeypatch.setenv("OPEN_SANDBOX_DOMAIN", "ignored.example")
        remote, created = _install_opensandbox(monkeypatch)

        session = await open_sandbox()
        from src.services.agents.core.sandbox import close_sandbox

        await close_sandbox(session)

        assert len(created) == 1
        config = created[0]["connection_config"]
        assert created[0]["image"] == "python:3.11"
        assert config.domain == "sandbox.internal:8080"
        assert config.protocol == "https"
        assert config.api_key == "secret"
        from datetime import timedelta

        from src.services.agents.core.sandbox import sandbox_busy_ttl_s

        assert created[0]["timeout"] == timedelta(seconds=sandbox_busy_ttl_s())
        assert remote.uploads == [[("/skills/eo/SKILL.md", b"hello skill")]]
        assert remote.destroyed == 1

    async def test_opensandbox_sdk_domain_does_not_satisfy_the_check(self, monkeypatch):
        monkeypatch.setenv("SANDBOX_PROVIDER", "opensandbox")
        monkeypatch.delenv("SANDBOX_OPENSANDBOX_DOMAIN", raising=False)
        monkeypatch.setenv("OPEN_SANDBOX_DOMAIN", "localhost:8080")
        with pytest.raises(SandboxError, match="SANDBOX_OPENSANDBOX_DOMAIN"):
            await open_sandbox()

    async def test_opensandbox_rejects_a_bad_protocol(self, monkeypatch):
        monkeypatch.setenv("SANDBOX_PROVIDER", "opensandbox")
        monkeypatch.setenv("SANDBOX_OPENSANDBOX_DOMAIN", "localhost:8080")
        monkeypatch.setenv("SANDBOX_OPENSANDBOX_PROTOCOL", "ftp")
        with pytest.raises(SandboxError, match="http or https"):
            await open_sandbox()

    def test_compile_without_backend_drops_the_sandbox(self):
        agent = MagicMock()
        agent.compile.return_value = MagicMock(name="compiled")
        _build_react_graph(
            "main",
            tools=[],
            checkpointer=None,
            agent=agent,
            llm=MagicMock(),
            fallback_llm=MagicMock(),
            sandbox_backend=object(),
        )
        assert "backend" not in agent.compile.call_args.kwargs
        assert "permissions" not in agent.compile.call_args.kwargs


class TestSandboxInGeneration:
    async def test_unset_provider_mounts_skills_without_a_sandbox(self, tmp_path, monkeypatch):
        _skills_tree(tmp_path, monkeypatch)
        monkeypatch.delenv("SANDBOX_PROVIDER", raising=False)
        graph = _FakeUpdatesGraph(
            [{"agent": {"messages": [AIMessage(content="ok")]}}]
        )
        agent = _DeclaringAgent(graph)
        request = GenerationRequest(query="hi", llm_type="main", agent="deep")

        with _patched_runner(get_agent_graph=MagicMock(return_value=agent)):
            _answer, _docs, _rag, latencies, _prompts, _trace, _ids = (
                await generate_answer_agentic(
                    request, user_id="test-user", conversation_id="c1"
                )
            )

        # No sandbox, so the merged skills folder is mounted read-only. The
        # sandbox clock stays absent: nothing was started.
        assert "/skills/" in agent.compile_kwargs["backend"].routes
        assert agent.compile_kwargs["permissions"]
        assert agent.compile_kwargs["skills"] == ["/skills/"]
        assert "setup_sandbox_s" not in latencies

    async def test_agentcore_is_the_composite_default(self, tmp_path, monkeypatch):
        from deepagents.backends.state import StateBackend

        _skills_tree(tmp_path, monkeypatch)
        monkeypatch.setenv("SANDBOX_PROVIDER", "agentcore")
        monkeypatch.setenv("SANDBOX_AGENTCORE_REGION", "eu-west-1")
        sandbox, _created = _install_agentcore(monkeypatch)
        graph = _FakeUpdatesGraph(
            [{"agent": {"messages": [AIMessage(content="ok")]}}]
        )
        agent = _DeclaringAgent(graph)
        request = GenerationRequest(query="hi", llm_type="main", agent="deep")
        names, spy = _inline_threads("src.services.agents.core.sandbox_pool")

        with spy, _patched_runner(get_agent_graph=MagicMock(return_value=agent)):
            _answer, _docs, _rag, latencies, _prompts, _trace, _ids = (
                await generate_answer_agentic(
                    request, user_id="test-user", conversation_id="c1"
                )
            )

        from src.services.agents.core.tool_results import S3ToolResultBackend

        backend = agent.compile_kwargs["backend"]
        assert backend.default is sandbox
        assert set(backend.routes) == {
            "/large_tool_results/",
            "/conversation_history/",
        }
        assert isinstance(backend.routes["/large_tool_results/"], S3ToolResultBackend)
        assert backend.routes["/large_tool_results/"].sandbox_backend is sandbox
        assert isinstance(backend.routes["/conversation_history/"], StateBackend)
        from deepagents.middleware.filesystem import _all_paths_scoped_to_routes

        permissions = agent.compile_kwargs["permissions"]
        assert _all_paths_scoped_to_routes(permissions, backend)
        assert any(
            rule.mode == "deny"
            and "write" in rule.operations
            and "/large_tool_results/**" in rule.paths
            for rule in permissions
        )
        assert agent.compile_kwargs["skills"] == ["/skills/"]
        # The conversation keeps the sandbox. Release drops local clients only,
        # and AgentCore's local close is a no-op so the session is not stopped.
        assert sandbox.closed == 0
        # The spy sees every to_thread call: the skills reload check scans
        # the local tree off the event loop between the open and the release.
        # Release leaves the client up while the workspace save is running.
        # That save detaches, and it is not a pool thread call.
        assert names == ["_open_sync", "skills_root_key"]
        await _finish_workspace_sync()
        assert latencies["setup_sandbox_s"] >= 0

    async def test_no_conversation_destroys_the_sandbox(self, tmp_path, monkeypatch):
        _skills_tree(tmp_path, monkeypatch)
        monkeypatch.setenv("SANDBOX_PROVIDER", "agentcore")
        monkeypatch.setenv("SANDBOX_AGENTCORE_REGION", "eu-west-1")
        sandbox, _created = _install_agentcore(monkeypatch)
        graph = _FakeUpdatesGraph(
            [{"agent": {"messages": [AIMessage(content="ok")]}}]
        )
        agent = _DeclaringAgent(graph)
        request = GenerationRequest(query="hi", llm_type="main", agent="deep")

        with _patched_runner(get_agent_graph=MagicMock(return_value=agent)):
            await generate_answer_agentic(request, user_id="test-user")

        assert sandbox.closed == 1

    async def test_graph_error_keeps_the_sandbox(self, tmp_path, monkeypatch):
        _skills_tree(tmp_path, monkeypatch)
        monkeypatch.setenv("SANDBOX_PROVIDER", "agentcore")
        monkeypatch.setenv("SANDBOX_AGENTCORE_REGION", "eu-west-1")
        sandbox, _created = _install_agentcore(monkeypatch)
        graph = _FakeUpdatesGraph(raise_exc=RuntimeError("boom"))
        agent = _DeclaringAgent(graph)
        request = GenerationRequest(query="hi", llm_type="main", agent="deep")

        with _patched_runner(get_agent_graph=MagicMock(return_value=agent)):
            with pytest.raises(RuntimeError, match="boom"):
                await generate_answer_agentic(
                    request, user_id="test-user", conversation_id="c1"
                )

        assert sandbox.closed == 0
        await _finish_workspace_sync()

    async def test_upload_error_skips_compile(self, tmp_path, monkeypatch):
        _skills_tree(tmp_path, monkeypatch)
        monkeypatch.setenv("SANDBOX_PROVIDER", "agentcore")
        monkeypatch.setenv("SANDBOX_AGENTCORE_REGION", "eu-west-1")
        sandbox, _created = _install_agentcore(
            monkeypatch, _RecordingSandbox(upload_error="disk full")
        )
        agent = _DeclaringAgent(_FakeUpdatesGraph())
        request = GenerationRequest(query="hi", llm_type="main", agent="deep")

        with _patched_runner(get_agent_graph=MagicMock(return_value=agent)):
            with pytest.raises(SandboxError, match="disk full"):
                await generate_answer_agentic(
                    request, user_id="test-user", conversation_id="c1"
                )

        assert agent.compile_kwargs is None
        assert sandbox.closed == 1

    async def test_react_ignores_the_provider(self, monkeypatch):
        monkeypatch.setenv("SANDBOX_PROVIDER", "agentcore")
        monkeypatch.setenv("SANDBOX_AGENTCORE_REGION", "eu-west-1")
        graph = _FakeUpdatesGraph(
            [{"agent": {"messages": [AIMessage(content="ok")]}}]
        )
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        builder = MagicMock(return_value=graph)

        with _patched_runner(_build_react_graph=builder):
            await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        assert builder.call_args.kwargs["sandbox_backend"] is None

    async def test_stopped_stream_keeps_the_sandbox(self, tmp_path, monkeypatch):
        _skills_tree(tmp_path, monkeypatch)
        monkeypatch.setenv("SANDBOX_PROVIDER", "agentcore")
        monkeypatch.setenv("SANDBOX_AGENTCORE_REGION", "eu-west-1")
        sandbox, _created = _install_agentcore(monkeypatch)
        cancel_event = asyncio.Event()

        class _StopGraph:
            async def astream(self, *_args, **_kwargs):
                cancel_event.set()
                yield "updates", {}

        agent = _DeclaringAgent(_StopGraph())
        request = GenerationRequest(query="hi", llm_type="main", agent="deep")

        with _patched_runner(get_agent_graph=MagicMock(return_value=agent)):
            events = [
                event
                async for event in generate_answer_agentic_stream_helper(
                    request,
                    conversation_id="c1",
                    message_id="m1",
                    user_id="test-user",
                    cancel_event=cancel_event,
                )
            ]

        assert _event_payload(events[-1])["type"] == "stopped"
        assert sandbox.closed == 0
        await _finish_workspace_sync()

    async def test_opensandbox_backend_is_the_composite_default(
        self, tmp_path, monkeypatch
    ):
        _skills_tree(tmp_path, monkeypatch)
        monkeypatch.setenv("SANDBOX_PROVIDER", "opensandbox")
        monkeypatch.setenv("SANDBOX_OPENSANDBOX_DOMAIN", "sandbox.internal")
        monkeypatch.delenv("SANDBOX_OPENSANDBOX_PROTOCOL", raising=False)
        monkeypatch.delenv("SANDBOX_OPENSANDBOX_API_KEY", raising=False)
        monkeypatch.delenv("SANDBOX_OPENSANDBOX_IMAGE", raising=False)
        remote, created = _install_opensandbox(monkeypatch)
        graph = _FakeUpdatesGraph(
            [{"agent": {"messages": [AIMessage(content="ok")]}}]
        )
        agent = _DeclaringAgent(graph)
        request = GenerationRequest(query="hi", llm_type="main", agent="deep")

        with _patched_runner(get_agent_graph=MagicMock(return_value=agent)):
            await generate_answer_agentic(
                request, user_id="test-user", conversation_id="c1"
            )

        backend = agent.compile_kwargs["backend"]
        assert agent.compile_kwargs["skills"] == ["/skills/"]
        assert backend.default.sandbox is remote
        assert created[0]["image"] == "python:3.12"
        assert created[0]["connection_config"].protocol == "http"
        assert created[0]["connection_config"].api_key is None
        assert remote.destroyed == 0
        await _finish_workspace_sync()
        assert remote.closed == 1


class _ManualClock:
    """A ``perf_counter`` the test moves. It does not advance on its own."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _ClockedStreamGraph:
    """Yields ``(mode, payload)`` after moving ``clock`` by the given seconds."""

    def __init__(self, clock: _ManualClock, steps):
        self._clock = clock
        self._steps = steps

    async def astream(self, *args, **kwargs):
        for advance, event in self._steps:
            if advance:
                self._clock.advance(advance)
            yield event


def _stream_step(advance: float, mode: str, payload):
    return (advance, (mode, payload))


async def _stream_on_clock(steps) -> list:
    clock = _ManualClock()
    graph = _ClockedStreamGraph(clock, steps)
    request = GenerationRequest(query="hi", llm_type="main", agent="react")
    with patch(f"{_RUNNER}.time.perf_counter", clock), _patched_runner(
        _build_react_graph=MagicMock(return_value=graph),
    ):
        return [
            _event_payload(event)
            async for event in generate_answer_agentic_stream_helper(
                request,
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            )
        ]


def _answer_events(events) -> list:
    return [event for event in events if event["type"] in ("token", "error", "final")]


class TestFirstAnswerBudgetRestarts:
    """The 120s first-answer clock restarts on a tool call and a tool result.

    The clock is moved by the graph, not by ``_fake_clock``: that one advances
    on every ``perf_counter`` call, so a new read in the helper would change
    the elapsed time.
    """

    _PAST = AGENTIC_TIMEOUT + 1

    def _tool_result(self):
        return (
            ToolMessage(content="docs", name="dummy_search", tool_call_id="call-1"),
            {"langgraph_node": "tools"},
        )

    def _tool_call(self):
        return (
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
        )

    def _answer(self):
        return (AIMessage(content="done"), {"langgraph_node": "agent"})

    async def test_a_slow_tool_result_then_a_quick_answer(self):
        events = await _stream_on_clock(
            [
                _stream_step(self._PAST, "messages", self._tool_result()),
                _stream_step(1, "messages", self._answer()),
            ]
        )

        assert _answer_events(events)[0] == {"type": "token", "content": "done"}
        assert not any(event["type"] == "error" for event in events)

    async def test_a_slow_model_step_before_a_tool_call_still_answers(self):
        events = await _stream_on_clock(
            [
                _stream_step(self._PAST, "messages", self._tool_call()),
                _stream_step(1, "messages", self._tool_result()),
                _stream_step(1, "messages", self._answer()),
            ]
        )

        assert any(
            event["type"] == "token" and event["content"] == "done" for event in events
        )
        assert not any(event["type"] == "error" for event in events)

    async def test_text_tool_call_and_answer_in_one_turn_restart_the_budget(self):
        events = await _stream_on_clock(
            [
                _stream_step(
                    self._PAST,
                    "messages",
                    (
                        AIMessage(
                            content=(
                                '[TOOL_CALLS]dummy_search{"query": "sea ice"}done'
                            )
                        ),
                        {"langgraph_node": "agent"},
                    ),
                ),
            ]
        )

        assert any(
            event["type"] == "token" and event["content"] == "done" for event in events
        )
        assert not any(event["type"] == "error" for event in events)

    async def test_a_stall_after_the_tool_result_still_times_out(self):
        events = await _stream_on_clock(
            [
                _stream_step(0, "messages", self._tool_result()),
                _stream_step(self._PAST, "messages", self._answer()),
            ]
        )

        assert [event["type"] for event in events if event["type"] == "token"] == []
        assert any(event["type"] == "error" for event in events)

    async def test_a_stall_with_no_tool_still_times_out(self):
        events = await _stream_on_clock(
            [_stream_step(self._PAST, "messages", self._answer())]
        )

        assert [event["type"] for event in events if event["type"] == "token"] == []
        assert any(event["type"] == "error" for event in events)

    async def test_a_tool_result_in_an_update_restarts_the_budget(self):
        events = await _stream_on_clock(
            [
                _stream_step(
                    self._PAST,
                    "updates",
                    {"tools": {"messages": [self._tool_result()[0]]}},
                ),
                _stream_step(1, "messages", self._answer()),
            ]
        )

        assert any(
            event["type"] == "token" and event["content"] == "done" for event in events
        )
        assert not any(event["type"] == "error" for event in events)

    async def test_reasoning_resets_the_budget(self):
        """A think longer than AGENTIC_TIMEOUT is progress, not a timeout."""
        events = await _stream_on_clock(
            [
                _stream_step(
                    self._PAST,
                    "messages",
                    (
                        AIMessage(
                            content="",
                            additional_kwargs={"reasoning_content": "working"},
                        ),
                        {"langgraph_node": "agent"},
                    ),
                ),
                _stream_step(1, "messages", self._answer()),
            ]
        )

        assert any(
            event["type"] == "reasoning" and event["content"] == "working"
            for event in events
        )
        assert any(
            event["type"] == "token" and event["content"] == "done" for event in events
        )
        assert not any(event["type"] == "error" for event in events)

    async def test_a_stall_after_reasoning_still_times_out(self):
        events = await _stream_on_clock(
            [
                _stream_step(
                    0,
                    "messages",
                    (
                        AIMessage(
                            content="",
                            additional_kwargs={"reasoning_content": "working"},
                        ),
                        {"langgraph_node": "agent"},
                    ),
                ),
                _stream_step(self._PAST, "messages", self._answer()),
            ]
        )

        assert [event["type"] for event in events if event["type"] == "token"] == []
        assert any(event["type"] == "error" for event in events)

    async def test_think_tags_stream_as_reasoning_and_not_as_the_answer(self):
        events = await _stream_on_clock(
            [
                _stream_step(
                    0,
                    "messages",
                    (
                        AIMessage(content="<think>hmm</think>done"),
                        {"langgraph_node": "agent"},
                    ),
                ),
            ]
        )

        assert any(
            event["type"] == "reasoning" and event["content"] == "hmm"
            for event in events
        )
        assert any(
            event["type"] == "token" and event["content"] == "done" for event in events
        )
        assert not any(
            event["type"] == "token" and "<think>" in str(event.get("content", ""))
            for event in events
        )


class TestReasoningTrace:
    """Reasoning is stored on the trace and kept out of the answer."""

    async def test_answer_trace_keeps_reasoning_out_of_the_output(self):
        graph = _FakeStreamGraph(
            messages=[
                (
                    AIMessage(content="<think>hmm</think>done"),
                    {"langgraph_node": "agent"},
                )
            ]
        )
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        with _patched_runner(_build_react_graph=MagicMock(return_value=graph)) as patched:
            async for _event in generate_answer_agentic_stream_helper(
                request,
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            ):
                pass
        saved = patched["persist_message_state"].await_args.kwargs
        assert saved["output"] == "done"
        assert "<think>" not in saved["output"]
        final = saved["trace"][-1]
        assert final["role"] == "assistant"
        assert final["content"] == "done"
        assert final["reasoning_content"] == "hmm"

    async def test_tool_step_trace_carries_the_reasoning(self):
        call = {
            "name": "dummy_search",
            "args": {"query": "sea ice"},
            "id": "call-1",
        }
        graph = _FakeStreamGraph(
            events=[
                (
                    "messages",
                    (
                        AIMessage(
                            content="",
                            tool_calls=[call],
                            additional_kwargs={"reasoning_content": "look it up"},
                        ),
                        {"langgraph_node": "agent"},
                    ),
                ),
                (
                    "updates",
                    {
                        "agent": {
                            "messages": [
                                AIMessage(
                                    content="",
                                    tool_calls=[call],
                                    additional_kwargs={"reasoning_content": "look it up"},
                                )
                            ]
                        }
                    },
                ),
                (
                    "messages",
                    (AIMessage(content="done"), {"langgraph_node": "agent"}),
                ),
            ]
        )
        request = GenerationRequest(query="hi", llm_type="main", agent="react")
        with _patched_runner(_build_react_graph=MagicMock(return_value=graph)) as patched:
            async for _event in generate_answer_agentic_stream_helper(
                request,
                conversation_id="c1",
                message_id="m1",
                user_id="test-user",
            ):
                pass
        trace = patched["persist_message_state"].await_args.kwargs["trace"]
        agent = next(entry for entry in trace if entry.get("tool_calls"))
        assert agent["reasoning_content"] == "look it up"
        assert trace[-1]["content"] == "done"
        assert "reasoning_content" not in trace[-1]

