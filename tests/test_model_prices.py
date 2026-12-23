"""Model prices from OpenRouter, and what one call costs."""

import logging
from decimal import Decimal

import httpx
import pytest

from src.database.models.catalog_platform_model import CatalogPlatformModelDoc
from src.services import model_prices
from src.services.model_prices import (
    Prices,
    call_cost_nano_usd,
    estimate_cost_nano_usd,
    parse_openrouter_models,
)
from tests.utils.plans import SMALL_PRICES, use_prices

# The shape of https://openrouter.ai/api/v1/models, trimmed.
OPENROUTER_BODY = {
    "data": [
        {
            "id": "mistralai/mistral-small-3.2-24b-instruct",
            "pricing": {"prompt": "0.000000075", "completion": "0.0000002"},
        },
        {
            "id": "mistralai/mistral-small-2603",
            "pricing": {
                "prompt": "0.00000015",
                "completion": "0.0000006",
                "input_cache_read": "0.000000015",
            },
        },
        {"id": "broken/no-pricing"},
        {"id": "broken/bad-price", "pricing": {"prompt": "n/a", "completion": "1"}},
    ]
}


@pytest.mark.no_db
def test_the_openrouter_list_is_parsed_to_decimal_prices():
    prices = parse_openrouter_models(OPENROUTER_BODY)
    assert set(prices) == {
        "mistralai/mistral-small-3.2-24b-instruct",
        "mistralai/mistral-small-2603",
    }
    small = prices["mistralai/mistral-small-2603"]
    assert small == Prices(
        input=Decimal("0.00000015"),
        output=Decimal("0.0000006"),
        cached_input=Decimal("0.000000015"),
    )
    assert prices["mistralai/mistral-small-3.2-24b-instruct"].cached_input is None


@pytest.mark.no_db
def test_a_call_costs_its_tokens_at_the_rows_prices(monkeypatch):
    use_prices(monkeypatch, main=SMALL_PRICES)
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
    # 1000 * 75 + 100 * 200 nano-USD
    assert call_cost_nano_usd("main", usage) == 95_000


@pytest.mark.no_db
def test_cached_prompt_tokens_are_priced_at_the_cache_price(monkeypatch):
    use_prices(monkeypatch, main=SMALL_PRICES)
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 0,
        "prompt_tokens_details": {"cached_tokens": 800},
    }
    # 200 uncached * 75 + 800 cached * 7.5
    assert call_cost_nano_usd("main", usage) == 21_000


@pytest.mark.no_db
def test_without_a_cache_price_cached_tokens_cost_the_input_price(monkeypatch):
    use_prices(monkeypatch, main=Prices(input=Decimal("0.000000075"), output=Decimal("0")))
    usage = {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 800}}
    assert call_cost_nano_usd("main", usage) == 75_000


@pytest.mark.no_db
def test_more_cached_than_prompt_tokens_is_clamped(monkeypatch):
    use_prices(monkeypatch, main=SMALL_PRICES)
    usage = {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 50}}
    assert call_cost_nano_usd("main", usage) == 75  # 10 cached * 7.5


@pytest.mark.no_db
def test_gateway_providers_are_priced_as_main(monkeypatch):
    use_prices(monkeypatch, main=SMALL_PRICES)
    usage = {"prompt_tokens": 10}
    assert call_cost_nano_usd("eve", usage) == call_cost_nano_usd("runpod", usage) == 750


@pytest.mark.no_db
@pytest.mark.parametrize("endpoint, usage", [("custom", {"prompt_tokens": 10}), ("main", None), (None, {"prompt_tokens": 1})])
def test_own_models_and_missing_usage_cost_nothing(monkeypatch, endpoint, usage):
    use_prices(monkeypatch, main=SMALL_PRICES, custom=SMALL_PRICES)
    assert call_cost_nano_usd(endpoint, usage) == 0


@pytest.mark.no_db
def test_an_unpriced_endpoint_costs_0_and_logs_one_error(monkeypatch, caplog):
    use_prices(monkeypatch)
    model_prices._missing_logged.clear()
    with caplog.at_level(logging.ERROR, logger="src.services.model_prices"):
        assert call_cost_nano_usd("fallback", {"prompt_tokens": 10}) == 0
        assert call_cost_nano_usd("fallback", {"prompt_tokens": 10}) == 0
    assert [r.getMessage() for r in caplog.records].count(
        "model_price.missing endpoint=fallback: calls cost 0 until it has a price"
    ) == 1


@pytest.mark.no_db
def test_the_estimate_is_tokens_at_the_input_price(monkeypatch):
    use_prices(monkeypatch, main=SMALL_PRICES)
    assert estimate_cost_nano_usd("eve", 100) == 7_500
    assert estimate_cost_nano_usd("custom", 100) == 0
    assert estimate_cost_nano_usd("unknown", 100) == 0


# ── refresh into the catalog rows ───────────────────────────────────────────


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.fixture
async def catalog_rows(monkeypatch):
    monkeypatch.setattr(model_prices, "_prices", {})
    collection = CatalogPlatformModelDoc.get_collection()
    await collection.delete_many({"catalog_id": {"$regex": "^price-test-"}})
    await collection.insert_many(
        [
            {
                "catalog_id": "price-test-main",
                "llm_type": "main",
                "display_name": "EVE",
                "openrouter_id": "mistralai/mistral-small-3.2-24b-instruct",
            },
            {
                "catalog_id": "price-test-fallback",
                "llm_type": "fallback",
                "display_name": "Small",
                "openrouter_id": "mistralai/mistral-small-2603",
            },
            {
                "catalog_id": "price-test-gone",
                "llm_type": "jsc_large",
                "display_name": "Gone",
                "openrouter_id": "mistralai/not-listed",
                "price_input": "0.000001",
                "price_output": "0.000002",
            },
        ]
    )
    yield collection
    await collection.delete_many({"catalog_id": {"$regex": "^price-test-"}})


@pytest.mark.asyncio
async def test_refresh_writes_the_prices_onto_the_rows(catalog_rows):
    updated = await model_prices.refresh_prices(
        _client(lambda request: httpx.Response(200, json=OPENROUTER_BODY))
    )
    assert updated >= 2

    row = await catalog_rows.find_one({"catalog_id": "price-test-fallback"})
    assert (row["price_input"], row["price_output"], row["price_cached_input"]) == (
        "0.00000015",
        "0.0000006",
        "0.000000015",
    )
    assert row["prices_fetched_at"] is not None
    # Reloaded into memory, as Decimals that compare exactly.
    assert model_prices.prices_for("fallback").cached_input == Decimal("0.000000015")
    assert model_prices.prices_for("main").input == Decimal("0.000000075")


@pytest.mark.asyncio
async def test_a_model_openrouter_no_longer_lists_keeps_its_last_price(catalog_rows):
    await model_prices.refresh_prices(
        _client(lambda request: httpx.Response(200, json=OPENROUTER_BODY))
    )
    assert model_prices.prices_for("jsc_large").input == Decimal("0.000001")


@pytest.mark.asyncio
async def test_a_failed_fetch_keeps_the_stored_prices(catalog_rows):
    await model_prices.refresh_prices(
        _client(lambda request: httpx.Response(200, json=OPENROUTER_BODY))
    )
    updated = await model_prices.refresh_prices(
        _client(lambda request: httpx.Response(503, text="down"))
    )
    assert updated == 0
    assert model_prices.prices_for("fallback").input == Decimal("0.00000015")


# ── The fallback follows FALLBACK_MODEL_NAME ──────────────────────────────────


@pytest.mark.no_db
@pytest.mark.parametrize(
    "model_name, expected",
    [
        ("mistral-small-latest", "mistralai/mistral-small-2603"),
        ("mistral-medium-latest", "mistralai/mistral-medium-3-5"),
        ("some-unmapped-model", None),
    ],
)
def test_the_fallback_is_priced_as_the_model_it_calls(monkeypatch, model_name, expected):
    from src.services import provider_catalog

    monkeypatch.setattr(provider_catalog, "FALLBACK_MODEL_NAME", model_name)
    ids = provider_catalog._openrouter_ids(provider_catalog._read_yaml_seed())
    assert ids.get("fallback") == expected
    assert ids["main"] == "mistralai/mistral-small-3.2-24b-instruct"


@pytest.mark.asyncio
async def test_startup_moves_the_fallback_row_to_the_configured_model(monkeypatch):
    from src.database.models.catalog_platform_model import CatalogPlatformModelDoc
    from src.services import provider_catalog

    collection = CatalogPlatformModelDoc.get_collection()
    await collection.delete_many({"llm_type": {"$in": ["fallback", "main"]}})
    await collection.insert_many(
        [
            {"catalog_id": "t-fallback", "llm_type": "fallback", "openrouter_id": "mistralai/mistral-small-2603"},
            {"catalog_id": "t-main", "llm_type": "main", "openrouter_id": "my/own-choice"},
        ]
    )
    try:
        monkeypatch.setattr(provider_catalog, "FALLBACK_MODEL_NAME", "mistral-medium-latest")
        await provider_catalog._backfill_openrouter_ids()

        fallback = await collection.find_one({"catalog_id": "t-fallback"})
        main = await collection.find_one({"catalog_id": "t-main"})
        assert fallback["openrouter_id"] == "mistralai/mistral-medium-3-5"
        assert main["openrouter_id"] == "my/own-choice"  # never overwritten
    finally:
        await collection.delete_many({"catalog_id": {"$in": ["t-fallback", "t-main"]}})


@pytest.mark.no_db
def test_eve_instruct_served_by_jsc_is_priced_as_main(monkeypatch):
    """``eve_jsc`` has no catalog row; in staging and prod it is the EVE-Instruct default."""
    from tests.utils.plans import SMALL_PRICES

    monkeypatch.setattr(model_prices, "_prices", {"main": SMALL_PRICES})
    usage = {"prompt_tokens": 100, "completion_tokens": 10}
    assert model_prices.call_cost_nano_usd("eve_jsc", usage) == model_prices.call_cost_nano_usd("main", usage) > 0
