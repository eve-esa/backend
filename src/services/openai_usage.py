"""OpenAI proxy usage tracking for back-office stats over *direct* proxy usage.

Design notes (collection layout)
--------------------------------
Two collections are written per event:

* ``openai_usage`` — one lean, heavily-indexed document per request: caller
  identity, model, token counts, status and latency. This is what the back
  office aggregates.
* ``openai_usage_payloads`` — the bulky request/response bodies, stored 1:1 by
  the same ``_id`` and fetched only when drilling into a single call.

Keeping the frequently-queried stats fields separate from the bulky bodies is
the MongoDB *Subset Pattern* / *Attribute split*: it keeps the hot collection's
documents (and indexes) small so token/usage aggregations scan far less data
than if every chat-completion body were inline.
  - Subset Pattern: https://www.mongodb.com/docs/manual/data-modeling/design-patterns/group-data/subset-pattern/
  - Data modeling intro: https://www.mongodb.com/docs/manual/data-modeling/

OpenAI and MCP deliberately use *separate* collections (not one polymorphic
collection) because the back office runs distinct stat sets per proxy and the
documents share almost no type-specific fields.
  - Polymorphic vs separate collections: https://www.mongodb.com/docs/manual/data-modeling/design-patterns/polymorphic-data/handle-different-document-types/
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from src.database.mongo import get_collection
from src.services import llm_usage

logger = logging.getLogger(__name__)


async def track_usage(
    *,
    user_id: str,
    caller_type: str,
    path: str,
    method: str,
    api_key_id: Optional[str] = None,
    model: Optional[str] = None,
    streaming: bool = False,
    request_body: Optional[dict] = None,
    response_body=None,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
    status_code: Optional[int] = None,
    outcome: Optional[str] = None,
    latency_ms: Optional[float] = None,
    billed_tokens: Optional[int] = None,
    endpoint: Optional[str] = None,
    billed_nano_usd: int = 0,
) -> None:
    """Persist one OpenAI proxy usage event without affecting request flow.

    The lean event goes to ``openai_usage``; ``request_body``/``response_body``
    are offloaded to ``openai_usage_payloads`` under the same ``_id``.

    ``billed_tokens`` is the tokens the call is charged for, which can differ
    from ``total_tokens``: it falls back to an estimate when the upstream
    response carried no usage block, and it is 0 on an upstream error, where
    nothing is charged even though the call is still tracked here.
    ``billed_nano_usd`` is what those tokens cost: the amount
    ``settle_reserved_tokens`` charged to the caller's model budget. It is
    stored on the ``llm_usage`` row, which does not charge it again.

    Also writes the call's ``llm_usage`` row (``purpose`` ``gateway``), so that
    collection holds every model call. ``endpoint`` is the chat endpoint a
    ``jsc/`` model shares (``eve_jsc``, ``jsc_large``), else the provider prefix.
    """
    _record_llm_usage(
        user_id=user_id,
        api_key_id=api_key_id,
        model=model,
        endpoint=endpoint,
        response_body=response_body,
        outcome=outcome,
        latency_ms=latency_ms,
        cost_nano_usd=billed_nano_usd,
    )
    try:
        collection = get_collection("openai_usage")
        result = await collection.insert_one(
            {
                "user_id": user_id,
                "caller_type": caller_type,
                "api_key_id": api_key_id,
                "path": path,
                "method": method,
                "model": model,
                "streaming": streaming,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "billed_tokens": billed_tokens,
                "billed_nano_usd": billed_nano_usd,
                "status_code": status_code,
                "outcome": outcome,
                "latency_ms": latency_ms,
                "timestamp": datetime.now(timezone.utc),
            }
        )

        if request_body is not None or response_body is not None:
            payloads = get_collection("openai_usage_payloads")
            await payloads.insert_one(
                {
                    "_id": result.inserted_id,
                    "request_body": request_body,
                    "response_body": response_body,
                }
            )
    except Exception as exc:
        logger.warning("Failed to track OpenAI proxy usage: %s", exc)


def _record_llm_usage(
    *,
    user_id: str,
    api_key_id: Optional[str],
    model: Optional[str],
    endpoint: Optional[str],
    response_body,
    outcome: Optional[str],
    latency_ms: Optional[float],
    cost_nano_usd: int = 0,
) -> None:
    """The gateway call's ``llm_usage`` row, with the upstream ``usage`` unchanged."""
    try:
        body = response_body if isinstance(response_body, dict) else {}
        usage = body.get("usage")
        response = (
            {"model": body.get("model") or model, "usage": usage}
            if isinstance(usage, dict)
            else None
        )
        started = datetime.now(timezone.utc) - timedelta(milliseconds=latency_ms or 0)
        llm_usage.write_row(
            llm_usage.usage_row(
                timestamp=started,
                purpose=llm_usage.GATEWAY,
                endpoint=endpoint,
                status=llm_usage.STATUS_OK if outcome == "success" else llm_usage.STATUS_ERROR,
                response=response,
                user_id=user_id,
                api_key_id=api_key_id,
                cost_nano_usd=cost_nano_usd,
            )
        )
    except Exception as exc:
        logger.warning("Failed to record gateway llm_usage: %s", exc)
