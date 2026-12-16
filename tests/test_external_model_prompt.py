"""A user's own external model is not told that it is EVE."""

import copy
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.agents.core import runner

pytestmark = pytest.mark.no_db


class _Agent:
    """An agent graph of an eve-esa-agents release with ``without_identity``."""

    def __init__(self):
        self.prompts = {"system": "You are EVE. Use your tools."}

    def without_identity(self):
        clone = copy.copy(self)
        clone.prompts = {**self.prompts, "system": "Use your tools."}
        return clone


async def _system(monkeypatch, agent, graph_type, **kwargs):
    monkeypatch.setattr(runner, "get_agent_graph", lambda _type: agent)
    monkeypatch.setattr(
        runner, "_fetch_conversation_context", AsyncMock(return_value=([], None))
    )
    monkeypatch.setattr(
        runner, "_read_checkpoint", AsyncMock(return_value=(False, None))
    )
    monkeypatch.setattr(runner, "_seed_turns", AsyncMock(return_value=[]))
    prepared = await runner._prepare_agent_context(
        graph_type, "conv-1", MagicMock(), "msg-1", **kwargs
    )
    return prepared[4].prompts["system"]


@pytest.mark.parametrize("graph_type", ["deep", "react"])
async def test_an_external_model_gets_the_prompt_without_the_identity(
    monkeypatch, graph_type
):
    agent = _Agent()

    system = await _system(monkeypatch, agent, graph_type, external_model=True)

    assert "You are EVE" not in system
    assert "Use your tools." in system
    # The shared graph instance still serves EVE's own models.
    assert agent.prompts["system"].startswith("You are EVE")


@pytest.mark.parametrize("graph_type", ["deep", "react"])
async def test_eves_own_models_keep_the_identity(monkeypatch, graph_type):
    assert "You are EVE" in await _system(monkeypatch, _Agent(), graph_type)


async def test_an_older_agents_release_keeps_the_full_prompt(monkeypatch):
    agent = type("Old", (), {"prompts": {"system": "You are EVE."}})()

    system = await _system(monkeypatch, agent, "react", external_model=True)

    assert system == "You are EVE."
