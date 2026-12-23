"""What a model call costs, from OpenRouter's public price list.

Each ``catalog_platform_models`` row names the OpenRouter model it is priced
as (``openrouter_id``). EVE-Instruct is priced as the Mistral Small it is
built on. Every ``REFRESH_S`` this worker fetches
``GET https://openrouter.ai/api/v1/models`` (public, no key) and writes the
three per-token prices onto the row, then reloads them into memory. A failed
fetch, or a model OpenRouter no longer lists, keeps the price already on the
row. A row that never had a price costs 0 and logs ``model_price.missing``.

Money is counted in integer nano-USD (1e-9 USD) so ``$inc`` stays exact: one
input token of Mistral Small 3.2 is 75 nano-USD.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Dict, Mapping, Optional

import httpx

from src.database.models.catalog_platform_model import CatalogPlatformModelDoc

logger = logging.getLogger(__name__)

OPENROUTER_MODELS_URL = os.getenv(
    "OPENROUTER_MODELS_URL", "https://openrouter.ai/api/v1/models"
).strip()
REFRESH_S = max(int(os.getenv("MODEL_PRICES_REFRESH_SECONDS", "21600") or 21600), 60)
FETCH_TIMEOUT_S = 20.0

NANO_USD_PER_USD = Decimal(10**9)

# Endpoints with no catalog row of their own, priced as the row of the model
# they serve. ``eve_jsc`` is EVE-Instruct served by JSC: never a stored row, and
# where JSC is the transparent default (staging, prod) every EVE-Instruct pick
# is an ``eve_jsc`` call. ``eve`` and ``runpod`` are gateway (``/v1``) providers.
_ENDPOINT_ALIASES = {"eve_jsc": "main", "eve": "main", "runpod": "main"}
# A user's own model is paid with their key.
FREE_ENDPOINTS = frozenset({"custom"})


@dataclass(frozen=True)
class Prices:
    """USD per token."""

    input: Decimal
    output: Decimal
    cached_input: Optional[Decimal] = None


def _decimal(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number >= 0 else None


def prices_from_strings(
    input_price: Any, output_price: Any, cached_input_price: Any = None
) -> Optional[Prices]:
    input_d, output_d = _decimal(input_price), _decimal(output_price)
    if input_d is None or output_d is None:
        return None
    return Prices(input=input_d, output=output_d, cached_input=_decimal(cached_input_price))


def parse_openrouter_models(payload: Any) -> Dict[str, Prices]:
    """``{openrouter_id: Prices}`` from the ``/api/v1/models`` body."""
    data = payload.get("data") if isinstance(payload, dict) else None
    prices: Dict[str, Prices] = {}
    for model in data or []:
        if not isinstance(model, dict) or not model.get("id"):
            continue
        pricing = model.get("pricing")
        if not isinstance(pricing, dict):
            continue
        parsed = prices_from_strings(
            pricing.get("prompt"), pricing.get("completion"), pricing.get("input_cache_read")
        )
        if parsed is not None:
            prices[str(model["id"])] = parsed
    return prices


# ── in memory ───────────────────────────────────────────────────────────────

_prices: Dict[str, Prices] = {}
_missing_logged: set = set()


def set_prices(prices: Mapping[str, Prices]) -> None:
    """Replace the cached prices, keyed by ``llm_type``. Tests call this too."""
    global _prices
    _prices = dict(prices)
    _missing_logged.clear()


def prices_for(endpoint: Optional[str]) -> Optional[Prices]:
    if not endpoint:
        return None
    return _prices.get(_ENDPOINT_ALIASES.get(endpoint, endpoint))


def _missing(endpoint: str) -> None:
    if endpoint in _missing_logged:
        return
    _missing_logged.add(endpoint)
    logger.error("model_price.missing endpoint=%s: calls cost 0 until it has a price", endpoint)


def _usage_counts(usage: Mapping[str, Any]) -> tuple[int, int, int]:
    """``(prompt, cached prompt, completion)`` tokens from an OpenAI-style usage."""
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0) if isinstance(details, Mapping) else 0
    prompt = max(prompt, 0)
    return prompt, min(max(cached, 0), prompt), max(completion, 0)


def _to_nano(usd: Decimal) -> int:
    return int((usd * NANO_USD_PER_USD).to_integral_value(rounding=ROUND_HALF_UP))


def call_cost_nano_usd(endpoint: Optional[str], usage: Optional[Mapping[str, Any]]) -> int:
    """The cost of one call from its provider ``usage``.

    Cached prompt tokens are priced at the cache-read price when OpenRouter
    lists one, else at the input price. No usage, or a user's own model,
    costs 0.
    """
    if not usage or not endpoint or endpoint in FREE_ENDPOINTS:
        return 0
    prices = prices_for(endpoint)
    if prices is None:
        _missing(endpoint)
        return 0
    prompt, cached, completion = _usage_counts(usage)
    cached_price = prices.cached_input if prices.cached_input is not None else prices.input
    usd = (prompt - cached) * prices.input + cached * cached_price + completion * prices.output
    return _to_nano(usd)


def estimate_cost_nano_usd(endpoint: Optional[str], tokens: int) -> int:
    """A rough pre-flight cost: *tokens* at the input price. 0 when unpriced."""
    if not endpoint or endpoint in FREE_ENDPOINTS or tokens <= 0:
        return 0
    prices = prices_for(endpoint)
    if prices is None:
        return 0
    return _to_nano(int(tokens) * prices.input)


# ── MongoDB and OpenRouter ──────────────────────────────────────────────────


async def load_prices() -> None:
    """Read the prices stored on the catalog rows into memory."""
    docs = await CatalogPlatformModelDoc.get_collection().find(
        {"price_input": {"$ne": None}}
    ).to_list(length=None)
    prices: Dict[str, Prices] = {}
    for doc in docs:
        parsed = prices_from_strings(
            doc.get("price_input"), doc.get("price_output"), doc.get("price_cached_input")
        )
        if parsed is not None and doc.get("llm_type"):
            prices[doc["llm_type"]] = parsed
    set_prices(prices)


async def fetch_openrouter_prices(
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Prices]:
    owned = client is None
    client = client or httpx.AsyncClient(timeout=FETCH_TIMEOUT_S)
    try:
        response = await client.get(OPENROUTER_MODELS_URL)
        response.raise_for_status()
        return parse_openrouter_models(response.json())
    finally:
        if owned:
            await client.aclose()


async def refresh_prices(client: Optional[httpx.AsyncClient] = None) -> int:
    """Fetch OpenRouter, write the rows' prices, reload. Returns rows updated."""
    try:
        fetched = await fetch_openrouter_prices(client)
    except Exception as exc:
        logger.warning("model_price.refresh_failed type=%s", type(exc).__name__)
        await load_prices()
        return 0
    collection = CatalogPlatformModelDoc.get_collection()
    now = datetime.now(timezone.utc)
    updated = 0
    async for doc in collection.find({"openrouter_id": {"$nin": [None, ""]}}):
        prices = fetched.get(doc["openrouter_id"])
        if prices is None:
            logger.error(
                "model_price.missing llm_type=%s openrouter_id=%s: OpenRouter does not list it",
                doc.get("llm_type"),
                doc["openrouter_id"],
            )
            continue
        await collection.update_one(
            {"_id": doc["_id"]},
            {
                "$set": {
                    "price_input": format(prices.input, "f"),
                    "price_output": format(prices.output, "f"),
                    "price_cached_input": (
                        format(prices.cached_input, "f")
                        if prices.cached_input is not None
                        else None
                    ),
                    "prices_fetched_at": now,
                }
            },
        )
        updated += 1
    await load_prices()
    return updated


# ── refresh loop ────────────────────────────────────────────────────────────

_task: Optional[asyncio.Task] = None


async def _loop() -> None:
    while True:
        try:
            await refresh_prices()
        except Exception as exc:  # the loop must outlive any one tick
            logger.warning("model_price.refresh_failed type=%s", type(exc).__name__)
        await asyncio.sleep(REFRESH_S)


async def start() -> None:
    """Load the stored prices now, then refresh from OpenRouter in the background."""
    global _task
    try:
        await load_prices()
    except Exception as exc:
        logger.warning("model_price.load_failed type=%s", type(exc).__name__)
    if _task is not None and not _task.done():
        return
    _task = asyncio.create_task(_loop(), name="model-prices")


async def stop() -> None:
    global _task
    task, _task = _task, None
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
