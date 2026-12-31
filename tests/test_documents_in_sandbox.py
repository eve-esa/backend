"""Where the model reads a conversation's documents: CONVERSATION_DOCUMENTS_MODE and the graph."""

from types import SimpleNamespace

import pytest

from src.services.agents.core.runner import _resolve_agent_graph_type
from src.services.conversation_documents import documents_in_sandbox


@pytest.fixture
def env(monkeypatch):
    def set_env(mode="auto", graph="deep", provider="agentcore"):
        monkeypatch.setattr("src.config.CONVERSATION_DOCUMENTS_MODE", mode)
        monkeypatch.setattr("src.config.AGENT_GRAPH_TYPE", graph)
        if provider is None:
            monkeypatch.delenv("SANDBOX_PROVIDER", raising=False)
        else:
            monkeypatch.setenv("SANDBOX_PROVIDER", provider)

    return set_env


@pytest.mark.no_db
@pytest.mark.parametrize(
    "mode, graph, provider, expected",
    [
        ("auto", "deep", "agentcore", True),  # dev and staging
        ("auto", "deep", "opensandbox", True),  # local
        ("auto", "react", None, False),  # prod
        ("auto", "react", "agentcore", False),  # react never creates a sandbox
        ("auto", "deep", None, False),
        ("auto", "deep", "none", False),
        ("sandbox", "react", None, True),
        ("qdrant", "deep", "agentcore", False),
    ],
)
def test_the_mode_follows_the_sandbox_settings(env, mode, graph, provider, expected):
    env(mode, graph, provider)
    assert documents_in_sandbox() is expected


def _request(agent=None, collection="c1"):
    request = SimpleNamespace(agent=agent, attached_collection_id=collection)
    return request


@pytest.mark.no_db
def test_a_conversation_with_documents_runs_on_the_deep_graph(env):
    env("auto", "deep", "agentcore")
    assert _resolve_agent_graph_type(_request(agent="react")) == "deep"
    assert _resolve_agent_graph_type(_request(agent=None)) == "deep"


@pytest.mark.no_db
def test_the_selected_graph_stays_without_documents_or_sandbox(env):
    env("auto", "deep", "agentcore")
    assert _resolve_agent_graph_type(_request(agent="react", collection=None)) == "react"
    env("qdrant", "deep", "agentcore")
    assert _resolve_agent_graph_type(_request(agent="react")) == "react"
    # Forced to the sandbox with no provider: no graph can read them, nothing to switch to.
    env("sandbox", "react", None)
    assert _resolve_agent_graph_type(_request(agent=None)) == "react"
