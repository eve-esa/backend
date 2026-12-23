"""Turns on the user's own model and the EVE model budget.

The user pays their provider, so the budget neither blocks nor counts those
turns: their model's calls are priced at 0 (``model_prices.FREE_ENDPOINTS``).
EVE's fallback model costs EVE money: its calls are charged, and it may not
answer for a custom model once the budget is spent.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.database.models.conversation import Conversation
from src.database.models.message import Message
from src.database.models.user_custom_model import UserCustomModel
from src.routers.message import _prepare_agentic_request
from src.schemas.generation_request import GenerationRequest
from src.services.agents.core.runner import (
    _build_react_graph,
    run_agentic_generation_to_bus,
)
from src.services.stream_bus import StreamBus
from src.services.model_prices import call_cost_nano_usd
from tests.utils.plans import SMALL_PRICES, plan, seed_spend, stored_spend, use_plans, use_prices
from tests.utils.cleaner import cleanup_models
from tests.utils.utils import create_test_user_and_token

_RUNNER = "src.services.agents.core.runner"
_UNKNOWN_MODEL = "65a000000000000000000000"


@pytest.fixture
async def owner(monkeypatch):
    """A user with a conversation, a custom model and a spent budget."""
    use_plans(monkeypatch, plan("free", spend_usd=1e-7, is_default=True))
    user, token = await create_test_user_and_token()
    await seed_spend(user, spent_nano_usd=1000)
    conversation = Conversation(user_id=user.id, name="own model")
    await conversation.save()
    model = await UserCustomModel.create(
        user_id=user.id,
        display_name="Mine",
        provider_id="openai",
        catalog_model_id="my-model",
        model_name="my-model",
        secret_arn="local:test",
    )
    yield SimpleNamespace(
        user=user, token=token, conversation=conversation, model=model
    )
    for row in await Message.find_all(filter_dict={"conversation_id": conversation.id}):
        await row.delete()
    await cleanup_models([model, conversation, user])


async def _post(client, owner, route, **body):
    return await client.post(
        f"/conversations/{owner.conversation.id}/{route}",
        headers={"Authorization": f"Bearer {owner.token}"},
        json={"query": "hi", **body},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["generate-agentic", "stream-generate-agentic"])
async def test_a_spent_budget_blocks_eve_models_only(async_client, owner, route):
    refused = await _post(async_client, owner, route)
    assert refused.status_code == 429, refused.text

    # An unknown model id answers 404, which is past the budget check.
    passed = await _post(async_client, owner, route, custom_model_id=_UNKNOWN_MODEL)
    assert passed.status_code == 404, passed.text


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["messages", "stream_messages"])
async def test_a_route_that_ignores_the_custom_model_stays_limited(
    async_client, owner, route
):
    response = await _post(async_client, owner, route, custom_model_id=owner.model.id)
    assert response.status_code == 429, response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("used, allowed", [(0, True), (1000, False)])
async def test_the_eve_fallback_is_off_once_the_budget_is_spent(owner, used, allowed):
    await seed_spend(owner.user, spent_nano_usd=used)
    request = await _prepare_agentic_request(
        GenerationRequest(query="hi", custom_model_id=owner.model.id), owner.user
    )
    assert request.platform_fallback_allowed is allowed


@pytest.mark.parametrize("allowed", [True, False])
def test_the_graph_compiles_without_a_fallback_when_it_is_not_allowed(allowed):
    agent = MagicMock()
    platform = object()
    manager = MagicMock()
    manager.get_client_for_model.return_value = platform
    with patch(f"{_RUNNER}.get_shared_llm_manager", return_value=manager):
        _build_react_graph(
            None, [], None, agent=agent, llm=object(), allow_fallback=allowed
        )
    compiled = agent.compile.call_args.kwargs["fallback_llm"]
    assert compiled is (platform if allowed else None)


@pytest.mark.no_db
def test_only_eve_model_calls_cost_money(monkeypatch):
    """Per call, not per turn: the user's model is free, the EVE fallback is not."""
    use_prices(monkeypatch, fallback=SMALL_PRICES)
    usage = {"prompt_tokens": 100, "completion_tokens": 10}
    assert call_cost_nano_usd("custom", usage) == 0
    assert call_cost_nano_usd("fallback", usage) > 0


@pytest.mark.asyncio
async def test_the_runner_charges_nothing_at_the_end_of_a_turn(owner):
    """The turn's calls were charged as they ran; the runner adds nothing."""
    message = await Message.create(
        conversation_id=owner.conversation.id,
        input="a question",
        output="an answer",
        metadata={"prompts": {"used_fallback_llm": True}},
    )

    async def _stream(**_kwargs):
        yield 'data: {"type": "final"}\n\n'

    await seed_spend(owner.user, spent_nano_usd=0)
    with patch(
        f"{_RUNNER}.generate_answer_agentic_json_stream", _stream
    ), patch(f"{_RUNNER}.get_stream_bus", return_value=StreamBus()):
        await run_agentic_generation_to_bus(
            request=GenerationRequest(query="a question", custom_model_id=owner.model.id),
            conversation_id=owner.conversation.id,
            message_id=message.id,
            user_id=owner.user.id,
        )
    assert (await stored_spend(owner.user))[0] == 0
