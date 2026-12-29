"""Active health check of the models served by Blablador (flag FEATURE_MODEL_HEALTH).

Every MODEL_HEALTH_INTERVAL_S (default 15 minutes) one worker of the whole
deployment probes each configured Blablador model and stores the result:

- ``model_health_checks``: one row per model and probe, the history the back
  office charts. Rows expire after MODEL_HEALTH_RETENTION_DAYS.
- ``model_status``: the latest result per model, ``_id`` the llm_type.

One worker, not one per worker: the probe is claimed through a lease document
in ``model_health_lease``, so N tasks with 2 workers each still send one probe
per interval. Every worker re-reads ``model_status`` each minute into memory,
which is what the synchronous chain resolution and ``/models`` read.

A probe is two requests with the normal Blablador key (EVE_JSC_API_KEY):
``GET /v1/models`` once, then a 1-token chat completion for each model the list
contains. A model missing from the list is DOWN without being called. Each
ping asks the breaker first (``EndpointHealth.admit``), like a user request: a
model in a rate limit window is not probed (calling it would lengthen the
block), and right after a window the ping goes out only if it wins the one
fleet-wide probe lease, then closes the window when the model answers. A 429
is recorded in the breaker and gives no result, and so does Blablador's
``200 text/plain`` throttling answer. A DOWN stays until the next probe succeeds; a status older
than two intervals plus five minutes is ignored, so a monitor that stopped
never keeps a model out.

The same tick also probes the Blablador retrieval models, the embedder
(``POST /embeddings``) and the reranker (``POST /rerank``), with their own
keys. Report only: their result is a ``model_health.probe`` log line for the
dashboards, never a ``model_status`` row, so chain resolution and ``/models``
never act on it. Blablador rate-limits per key and lengthens a block for every
request it receives during it, so they go out only when this tick's chat probes
all got a verdict, one at a time, and stop at the first throttled answer. That
answer opens a window of its own in the breaker, shared by every worker.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from src import config
from src.core.llm_health import EndpointRateLimited
from src.utils import jsc_reranker

logger = logging.getLogger(__name__)

CHECKS_COLLECTION = "model_health_checks"
STATUS_COLLECTION = "model_status"
LEASE_COLLECTION = "model_health_lease"
_LEASE_ID = "probe"
# How often each worker re-reads the status and tries the lease.
REFRESH_S = 60.0
# The lease ends this much before the next interval, so the next claim is not
# lost to clock jitter between workers.
_LEASE_SLACK_S = 30.0

_PING_MESSAGES = [
    {"role": "system", "content": "Answer with one word."},
    {"role": "user", "content": "ping"},
]


@dataclass(frozen=True)
class ModelStatus:
    llm_type: str
    model_name: str
    ok: bool
    checked_at: datetime
    error: str = ""


# llm_type -> latest status this worker has read or written.
_status: Dict[str, ModelStatus] = {}
_task: Optional[asyncio.Task] = None
_worker_id = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"


def enabled() -> bool:
    return bool(
        config.FEATURE_MODEL_HEALTH
        and config.EVE_JSC_BASE_URL
        and config.EVE_JSC_API_KEY
        and monitored_models()
    )


def monitored_models() -> Dict[str, str]:
    """llm_type -> Blablador model name, for every configured Blablador model."""
    models: Dict[str, str] = {}
    if config.EVE_JSC_MODEL_NAME:
        models["eve_jsc"] = config.EVE_JSC_MODEL_NAME
    if config.JSC_LARGE_MODEL_NAME:
        models["jsc_large"] = config.JSC_LARGE_MODEL_NAME
    return models


def reported_models() -> Dict[str, Tuple[str, str, str]]:
    """llm_type -> (endpoint, model name, key) of each configured retrieval model."""
    models: Dict[str, Tuple[str, str, str]] = {}
    if config.JSC_EMBEDDING_MODEL_NAME and config.JSC_EMBEDDING_API_KEY:
        models["jsc_embedding"] = (
            "embeddings",
            config.JSC_EMBEDDING_MODEL_NAME,
            config.JSC_EMBEDDING_API_KEY,
        )
    if config.JSC_RERANKER_MODEL_NAME and config.JSC_RERANKER_API_KEY:
        models["jsc_reranker"] = (
            "rerank",
            config.JSC_RERANKER_MODEL_NAME,
            config.JSC_RERANKER_API_KEY,
        )
    return models


def stale_after() -> timedelta:
    return timedelta(seconds=2 * config.MODEL_HEALTH_INTERVAL_S + 300)


def is_down(llm_type: Optional[str], now: Optional[datetime] = None) -> bool:
    """True when the latest probe of *llm_type* failed and is still current.

    Synchronous and in memory: called from chain resolution on every request.
    Unknown types, the flag off, and stale results all answer False. So does a
    status about another model name: the configured alias changed since that
    probe, and the new model must not inherit its verdict.
    """
    if not llm_type or not config.FEATURE_MODEL_HEALTH:
        return False
    status = _status.get(llm_type)
    if status is None or status.ok:
        return False
    if status.model_name != monitored_models().get(llm_type):
        return False
    now = now or datetime.now(timezone.utc)
    return now - status.checked_at <= stale_after()


def status_snapshot() -> Dict[str, ModelStatus]:
    return dict(_status)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _root() -> str:
    root = config.EVE_JSC_BASE_URL.strip().rstrip("/")
    if root.endswith("/chat/completions"):
        root = root[: -len("/chat/completions")]
    return root.rstrip("/")


def _sanitize(exc: BaseException) -> str:
    text = str(exc).replace("\n", " ") or type(exc).__name__
    secrets = (config.EVE_JSC_API_KEY, config.JSC_EMBEDDING_API_KEY, config.JSC_RERANKER_API_KEY)
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text[:300]


async def _listed(client: httpx.AsyncClient, headers: Dict[str, str]) -> Optional[Set[str]]:
    """Model ids Blablador lists now, or None when the list could not be read."""
    try:
        response = await client.get(f"{_root()}/models", headers=headers)
        response.raise_for_status()
        data = response.json().get("data")
        if not isinstance(data, list):
            return None
        return {str(item.get("id")) for item in data if isinstance(item, dict)}
    except Exception as exc:
        logger.warning("Model health: /models failed: %s", _sanitize(exc))
        return None


def _row(llm_type: str, model_name: str, started: datetime, **fields: Any) -> Dict[str, Any]:
    return {
        "llm_type": llm_type,
        "model_name": model_name,
        "timestamp": started,
        "ok": False,
        "latency_ms": 0,
        "status_code": None,
        "error": "",
        **fields,
    }


async def _probe_one(
    client: httpx.AsyncClient,
    headers: Dict[str, str],
    llm_type: str,
    model_name: str,
    listed: Optional[Set[str]],
    health: Any,
) -> Optional[Dict[str, Any]]:
    started = datetime.now(timezone.utc)
    # Ask the breaker like any user request: inside a rate limit window it
    # refuses, and right after one only the single fleet-wide probe may send.
    # Sending beside that probe would be a second request into a block that
    # Blablador lengthens for every request it receives.
    permit = None
    if health is not None:
        try:
            permit = health.admit(llm_type)
        except EndpointRateLimited:
            return None
    if listed is not None and model_name not in listed:
        if permit is not None:
            # Nothing is sent: free the probe lease for the next request now.
            health.release_probe(llm_type, permit)
        return _row(
            llm_type, model_name, started, error=f"'{model_name}' is not listed in /v1/models"
        )
    t0 = time.monotonic()
    try:
        response = await client.post(
            f"{_root()}/chat/completions",
            headers=headers,
            json={
                "model": model_name,
                "messages": _PING_MESSAGES,
                "temperature": 0,
                "max_tokens": 1,
            },
        )
    except Exception as exc:
        latency = int(round((time.monotonic() - t0) * 1000))
        return _row(llm_type, model_name, started, latency_ms=latency, error=_sanitize(exc))
    latency = int(round((time.monotonic() - t0) * 1000))
    if response.status_code == 429:
        # The key is shared with user traffic: tell the breaker, so neither
        # users nor the next probe send anything into the block.
        if health is not None:
            health.record_rate_limit(llm_type, response.headers.get("retry-after"))
        logger.warning("Model health: %s rate limited, no result", llm_type)
        return None
    content_type = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
    if response.is_success and content_type == "text/plain":
        # Blablador's throttling answer is a 200 text/plain body: the model is
        # reachable but the key is held back, which says nothing about health.
        logger.warning("Model health: %s throttled (200 text/plain), no result", llm_type)
        return None
    ok = False
    error = f"HTTP {response.status_code}"
    if response.is_success:
        try:
            body = response.json()
            # The same test as the proxy's probe: a JSON object without "error".
            ok = isinstance(body, dict) and "error" not in body
            error = "" if ok else "unexpected response shape"
        except ValueError:
            error = "response is not JSON"
    if ok and permit is not None and permit.probe:
        # This ping was the one probe after a window, and the model answered.
        health.close_rate_limit_window(llm_type, permit.started_at)
    return _row(
        llm_type,
        model_name,
        started,
        ok=ok,
        latency_ms=latency,
        status_code=response.status_code,
        error=error,
    )


async def probe_models(health: Any = None) -> List[Dict[str, Any]]:
    """Probe every monitored model once. A row per model that got a verdict."""
    models = monitored_models()
    if not (config.EVE_JSC_BASE_URL and config.EVE_JSC_API_KEY and models):
        return []
    headers = {
        "Authorization": f"Bearer {config.EVE_JSC_API_KEY}",
        "Content-Type": "application/json",
    }
    timeout = httpx.Timeout(config.MODEL_HEALTH_TIMEOUT_S)
    async with httpx.AsyncClient(timeout=timeout) as client:
        listed = await _listed(client, headers)
        rows = await asyncio.gather(
            *[
                _probe_one(client, headers, llm_type, name, listed, health)
                for llm_type, name in models.items()
            ]
        )
    return [row for row in rows if row is not None]


def _key_is_clear(rows: List[Dict[str, Any]]) -> bool:
    """True when this tick's chat probes show that Blablador is not throttling us.

    Every environment shares the key but not the breaker store, so a window
    opened elsewhere is invisible here. The chat probes are the test: each one
    got a verdict (a refused or throttled one gives no row) and at least one
    verdict is an HTTP response.
    """
    return len(rows) == len(monitored_models()) and any(
        row["status_code"] is not None for row in rows
    )

def _chat_rate_limited(health: Any) -> bool:
    return jsc_reranker.backoff_remaining() > 0 or any(
        health.is_rate_limited(llm_type) for llm_type in monitored_models()
    )

def _retrieval_answer_ok(endpoint: str, body: Any) -> bool:
    """The fields the embedding and rerank clients read, for the one input sent."""
    field = "data" if endpoint == "embeddings" else "results"
    items = body.get(field) if isinstance(body, dict) else None
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        return False
    if endpoint == "embeddings":
        vector = items[0].get("embedding")
        return isinstance(vector, list) and bool(vector)
    return "index" in items[0] and isinstance(items[0].get("relevance_score"), (int, float))

async def _probe_reported(
    client: httpx.AsyncClient,
    llm_type: str,
    endpoint: str,
    model_name: str,
    key: str,
    health: Any,
) -> Optional[Dict[str, Any]]:
    """One retrieval probe, or None when Blablador throttles it or its window is open."""
    started = datetime.now(timezone.utc)
    try:
        permit = health.admit(llm_type)
    except EndpointRateLimited:
        return None
    if endpoint == "embeddings":
        payload: Dict[str, Any] = {"model": model_name, "input": "ping"}
    else:
        payload = {"model": model_name, "query": "ping", "documents": ["pong"]}
    t0 = time.monotonic()
    try:
        response = await client.post(
            f"{_root()}/{endpoint}",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
        )
    except Exception as exc:
        latency = int(round((time.monotonic() - t0) * 1000))
        return _row(llm_type, model_name, started, latency_ms=latency, error=_sanitize(exc))
    latency = int(round((time.monotonic() - t0) * 1000))
    content_type = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
    if response.status_code == 429 or (response.is_success and content_type == "text/plain"):
        # Shared, so the worker that wins the next tick keeps out too.
        retry_after = response.headers.get("retry-after")
        health.record_rate_limit(llm_type, retry_after)
        if endpoint == "rerank":
            jsc_reranker.note_rate_limited(retry_after)
        logger.warning(
            "Model health: %s throttled (HTTP %d), no result", llm_type, response.status_code
        )
        return None
    ok = False
    error = f"HTTP {response.status_code}"
    if response.is_success:
        try:
            ok = _retrieval_answer_ok(endpoint, response.json())
            error = "" if ok else "unexpected response shape"
        except ValueError:
            error = "response is not JSON"
    if ok and permit.probe:
        health.close_rate_limit_window(llm_type, permit.started_at)
    return _row(
        llm_type,
        model_name,
        started,
        ok=ok,
        latency_ms=latency,
        status_code=response.status_code,
        error=error,
    )

async def probe_reported(health: Any, chat_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Probe the retrieval models, only while nothing says the key is throttled.

    *chat_rows* are this tick's :func:`probe_models` rows. One model at a time:
    the first throttled one ends the round. Without a breaker (*health* None)
    a throttle could not be remembered, so nothing is sent.
    """
    models = reported_models()
    if health is None or not (config.EVE_JSC_BASE_URL and models and _key_is_clear(chat_rows)):
        return []
    rows: List[Dict[str, Any]] = []
    timeout = httpx.Timeout(config.MODEL_HEALTH_TIMEOUT_S)
    async with httpx.AsyncClient(timeout=timeout) as client:
        for llm_type, (endpoint, name, key) in models.items():
            if _chat_rate_limited(health):
                break
            row = await _probe_reported(client, llm_type, endpoint, name, key, health)
            if row is None:
                break
            rows.append(row)
    return rows

async def claim_probe(db: Any, now: Optional[datetime] = None) -> bool:
    """Take the deployment-wide probe lease. True for exactly one worker per interval."""
    now = now or datetime.now(timezone.utc)
    until = now + timedelta(seconds=max(config.MODEL_HEALTH_INTERVAL_S - _LEASE_SLACK_S, 30))
    try:
        doc = await db[LEASE_COLLECTION].find_one_and_update(
            {"_id": _LEASE_ID, "until": {"$lte": now}},
            {"$set": {"until": until, "holder": _worker_id}},
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )
    except DuplicateKeyError:
        # The lease exists and is still held: the upsert collided with it.
        return False
    return bool(doc and doc.get("holder") == _worker_id)


async def store(db: Any, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    await db[CHECKS_COLLECTION].insert_many([dict(row) for row in rows])
    for row in rows:
        update: Dict[str, Any] = {
            "model_name": row["model_name"],
            "ok": row["ok"],
            "checked_at": row["timestamp"],
            "latency_ms": row["latency_ms"],
            "status_code": row["status_code"],
            "error": row["error"],
        }
        if row["ok"]:
            update["last_ok_at"] = row["timestamp"]
        await db[STATUS_COLLECTION].update_one(
            {"_id": row["llm_type"]}, {"$set": update}, upsert=True
        )
        _remember(row["llm_type"], row["model_name"], row["ok"], row["timestamp"], row["error"])
        _log_probe(row)


def _log_probe(row: Dict[str, Any]) -> None:
    """One ``model_health.probe`` INFO line per probe with a result, for the dashboards.

    Attributes: ``eve.model`` (the llm_type), ``eve.model_name``,
    ``eve.model_health.ok``, ``eve.model_health.latency_ms``, and
    ``http.response.status_code`` and ``eve.model_health.error`` when set.
    """
    attributes: Dict[str, Any] = {
        "eve.model": row["llm_type"],
        "eve.model_name": row["model_name"],
        "eve.model_health.ok": bool(row["ok"]),
        "eve.model_health.latency_ms": int(row["latency_ms"]),
    }
    if row.get("status_code") is not None:
        attributes["http.response.status_code"] = int(row["status_code"])
    if row.get("error"):
        attributes["eve.model_health.error"] = str(row["error"])
    logger.info(
        "model_health.probe model=%s ok=%s latency_ms=%d status=%s",
        row["llm_type"],
        bool(row["ok"]),
        int(row["latency_ms"]),
        row.get("status_code"),
        extra=attributes,
    )


def _remember(
    llm_type: str,
    model_name: str,
    ok: bool,
    checked_at: Any,
    error: str,
    into: Optional[Dict[str, ModelStatus]] = None,
) -> None:
    if not isinstance(checked_at, datetime):
        return
    (_status if into is None else into)[llm_type] = ModelStatus(
        llm_type=llm_type,
        model_name=model_name,
        ok=ok,
        checked_at=_as_utc(checked_at),
        error=error,
    )


async def refresh(db: Any) -> None:
    """Replace this worker's memory with ``model_status``.

    Replace, not merge: a status deleted from the collection must stop
    keeping its model out here too. Swapped in one step after the whole read,
    so a read that fails half way leaves the previous statuses in place.
    """
    fresh: Dict[str, ModelStatus] = {}
    async for doc in db[STATUS_COLLECTION].find({}):
        _remember(
            str(doc.get("_id")),
            str(doc.get("model_name") or ""),
            bool(doc.get("ok")),
            doc.get("checked_at"),
            str(doc.get("error") or ""),
            into=fresh,
        )
    _status.clear()
    _status.update(fresh)


async def tick(db: Any, health: Any = None) -> None:
    await refresh(db)
    if await claim_probe(db):
        rows = await probe_models(health)
        await store(db, rows)
        reported = await probe_reported(health, rows)
        for row in reported:
            _log_probe(row)
        for row in rows + reported:
            if not row["ok"]:
                logger.warning(
                    "Model health: %s (%s) is DOWN: %s",
                    row["llm_type"],
                    row["model_name"],
                    row["error"],
                )


async def _loop() -> None:
    from src.database.mongo import get_database
    from src.services.generate_answer import get_shared_llm_manager

    while True:
        try:
            db = await get_database()
            try:
                health = get_shared_llm_manager()._health
            except Exception:
                health = None
            await tick(db, health)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # the loop must outlive any one tick
            logger.warning("Model health tick failed: %s", _sanitize(exc))
        await asyncio.sleep(REFRESH_S)


def start() -> None:
    """Start this worker's loop when the flag is on. A second call does nothing."""
    global _task
    if not enabled():
        return
    if _task is not None and not _task.done():
        return
    _task = asyncio.create_task(_loop(), name="model-health")


async def stop() -> None:
    global _task
    task, _task = _task, None
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
