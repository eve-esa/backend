"""
Vector Store Management for Retrieval-Augmented Generation

This module provides a complete interface for creating, managing, and querying
vector collections using Qdrant as the backend. It handles embedding generation,
document storage, and similarity search operations.
"""

import asyncio
import contextlib
import logging
import re
import threading
import time
from types import SimpleNamespace
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Tuple,
)
from uuid import uuid4

import anyio
import httpx
from langchain_core.documents import Document
from openai import AsyncOpenAI, RateLimitError
from qdrant_client import AsyncQdrantClient, QdrantClient, models
from qdrant_client.conversions import common_types as types
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    IsEmptyCondition,
    MatchAny,
    MatchValue,
    PayloadField,
    VectorParams,
)

from src.config import (
    DEEPINFRA_EMBEDDING_API_KEY,
    DEEPINFRA_EMBEDDING_URL,
    EMBEDDING_PROVIDER_ORDER,
    EVE_JSC_BASE_URL,
    IS_PROD,
    JSC_EMBEDDING_API_KEY,
    JSC_EMBEDDING_MODEL_NAME,
    PRIVATE_COLLECTION_NAME,
    QDRANT_API_KEY,
    QDRANT_URL,
    Config,
)
from src import config as app_config  # ATTACHED-DOCS-RETRIEVAL: the flag below
from src.constants import (
    ALL_PRIVATE_COLLECTION_NAMES,
    DEEPINFRA_DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    EVE_PUBLIC_COLLECTION_NAME_PROD,
    JSC_DEFAULT_EMBEDDING_MODEL,
    PUBLIC_ENV_PROD,
    PUBLIC_ENV_STAGING,
    WILEY_PUBLIC_COLLECTIONS,
)
from src.core.llm_health import parse_retry_after, retry_after_header
from src.utils.error_logger import Component, PipelineStage, get_error_logger
from src.utils.helpers import all_known_public_collection_labels, iter_public_catalog

# Setup logging
logger = logging.getLogger(__name__)

# Initialize configuration
config = Config()

_OBJECT_ID_RE = re.compile(r"^[a-fA-F0-9]{24}$")


def looks_like_mongo_id(value: str) -> bool:
    """Return True if ``value`` looks like a Mongo ObjectId hex string."""
    return bool(value) and bool(_OBJECT_ID_RE.fullmatch(value))


def is_private_qdrant_collection(name: str) -> bool:
    """True when ``name`` is any env's physical private Qdrant collection."""
    return bool(name) and name in ALL_PRIVATE_COLLECTION_NAMES


def _title_private_payload(payload: Dict[str, Any]) -> None:
    """Give an uploaded chunk its file name as ``title``, in place.

    Uploads store the name in ``metadata.source_name`` and never set a title,
    and Sources shows "Title not available" for a chunk without one. Done on
    read, so chunks uploaded before this change get it too.
    """
    title = payload.get("title")
    if title and title != "None":
        return
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        return
    name = metadata.get("source_name") or metadata.get("filename")
    if isinstance(name, str) and name.strip():
        payload["title"] = name.strip()


def eve_public_collection_names() -> set[str]:
    """Catalog names that receive EVE client ``filters``."""
    return {EVE_PUBLIC_COLLECTION_NAME_PROD}


def is_eve_public_collection(name: str) -> bool:
    """True when ``name`` is the EVE open-access collection."""
    return bool(name) and name in eve_public_collection_names()


def wiley_public_collection_names() -> set[str]:
    """Catalog names and aliases for Wiley public collections."""
    names: set[str] = set()
    for item in WILEY_PUBLIC_COLLECTIONS:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        alias = item.get("alias")
        if name:
            names.add(name)
        if alias:
            names.add(alias)
    return names


def is_wiley_public_collection(name: str) -> bool:
    """True when ``name`` is a Wiley catalog collection (never env-filtered)."""
    return bool(name) and name in wiley_public_collection_names()


def build_public_env_condition(is_prod: bool) -> FieldCondition:
    """Payload condition for public-collection ``env`` filtering."""
    if is_prod:
        return FieldCondition(
            key="env",
            match=MatchValue(value=PUBLIC_ENV_PROD),
        )
    return FieldCondition(
        key="env",
        match=MatchAny(any=[PUBLIC_ENV_PROD, PUBLIC_ENV_STAGING]),
    )


def build_public_env_filter(is_prod: bool) -> Filter:
    """Require an allowed ``env`` value, or an untagged point (missing ``env``).

    Untagged points stay searchable until backfill. ``env=staging`` points do
    not match prod. Nested as ``must`` so client ``should`` clauses stay intact.

    See https://qdrant.tech/documentation/concepts/filtering/#is-empty
    """
    return Filter(
        should=[
            build_public_env_condition(is_prod),
            IsEmptyCondition(is_empty=PayloadField(key="env")),
        ]
    )


def build_private_tenant_filter(
    user_id: str, collection_ids: List[str]
) -> Filter:
    """Mandatory tenant filter for the shared private Qdrant collection."""
    must: List[FieldCondition] = [
        FieldCondition(key="user_id", match=MatchValue(value=user_id)),
    ]
    if len(collection_ids) == 1:
        must.append(
            FieldCondition(
                key="collection_id",
                match=MatchValue(value=collection_ids[0]),
            )
        )
    elif collection_ids:
        must.append(
            FieldCondition(
                key="collection_id",
                match=MatchAny(any=list(collection_ids)),
            )
        )
    return Filter(must=must)


def client_filter_index_keys(query_filter: Optional[Filter]) -> frozenset:
    """Payload field names a client filter needs an index for.

    Qdrant Cloud strict mode rejects a filter on a field that has no payload
    index. ``payload_schema`` lists the indexed fields.
    See https://qdrant.tech/documentation/concepts/collections/
    """
    if query_filter is None:
        return frozenset()
    keys = set()
    for group_name in ("must", "should", "must_not"):
        for condition in getattr(query_filter, group_name, None) or []:
            key = getattr(condition, "key", None)
            if isinstance(key, str) and key:
                keys.add(key)
    return frozenset(keys)


def merge_must_filters(
    base: Optional[Filter], extra_must: List[Any]
) -> Optional[Filter]:
    """Attach extra ``must`` conditions onto an existing Qdrant filter."""
    if not extra_must and base is None:
        return None
    must: List[Any] = list(extra_must)
    should = None
    must_not = None
    min_should = None
    if base is not None:
        if getattr(base, "must", None):
            must.extend(list(base.must))
        should = getattr(base, "should", None)
        must_not = getattr(base, "must_not", None)
        min_should = getattr(base, "min_should", None)
    return Filter(
        must=must or None,
        should=should,
        must_not=must_not,
        min_should=min_should,
    )


def _jsc_embedding_model_name(model: str) -> str:
    if model in {DEFAULT_EMBEDDING_MODEL, DEEPINFRA_DEFAULT_EMBEDDING_MODEL}:
        return JSC_EMBEDDING_MODEL_NAME
    return model


def _deepinfra_embedding_model_name(model: str) -> str:
    if model in {DEFAULT_EMBEDDING_MODEL, JSC_DEFAULT_EMBEDDING_MODEL}:
        return DEEPINFRA_DEFAULT_EMBEDDING_MODEL
    return model


# Every collection, public and private, is indexed with 2560-d Qwen3-Embedding-4B vectors.
EMBEDDING_SIZE = 2560


def _embedding_providers(model: str) -> List[Tuple[str, str, str, str]]:
    """(name, api key, base url, model) for each configured provider, in order.

    Unknown names in EMBEDDING_PROVIDER_ORDER are skipped. A provider without a
    key stays in the list so its failure is reported, not silently dropped.
    """
    known = {
        "deepinfra": (
            DEEPINFRA_EMBEDDING_API_KEY,
            DEEPINFRA_EMBEDDING_URL,
            _deepinfra_embedding_model_name(model),
        ),
        "jsc": (
            JSC_EMBEDDING_API_KEY,
            EVE_JSC_BASE_URL,
            _jsc_embedding_model_name(model),
        ),
    }
    return [
        (name, *known[name]) for name in EMBEDDING_PROVIDER_ORDER if name in known
    ]


# A query embedding answers in well under a second; a provider that has not answered
# in 10 s is down, and the next provider in the loop is the retry. httpx bounds
# connect and each read; the deadline bounds the whole call, rate limit retry included.
EMBEDDING_TIMEOUT = httpx.Timeout(10.0, connect=3.0)
EMBEDDING_DEADLINE_S = 10.0
# Upload batches embed up to 32 chunks in one request: give them more time to answer.
EMBEDDING_BATCH_TIMEOUT = httpx.Timeout(60.0, connect=3.0)
EMBEDDING_BATCH_DEADLINE_S = 60.0
# In-flight requests per provider and process.
EMBEDDING_MAX_CONCURRENCY = 32
# One retry on 429 before failing over, never waiting longer than this.
EMBEDDING_RATE_LIMIT_WAIT_MAX_S = 2.0


class _EmbeddingClient(NamedTuple):
    client: AsyncOpenAI
    semaphore: asyncio.Semaphore
    loop: asyncio.AbstractEventLoop


# (base url, api key) -> client, one per provider and process.
_embedding_clients: Dict[Tuple[str, str], _EmbeddingClient] = {}


async def _embedding_client(api_key: str, base_url: str) -> _EmbeddingClient:
    """The shared async client for one provider, created on first use.

    httpx pools connections on the loop that opened them, so an entry left by a
    loop that is gone is closed and replaced. No SDK retries: the provider loop in
    _embed is the failover.
    """
    loop = asyncio.get_running_loop()
    key = (base_url, api_key)
    stale = _embedding_clients.get(key)
    if stale is not None and stale.loop is loop:
        return stale
    # Stored before any await, so concurrent first calls share one client.
    entry = _EmbeddingClient(
        client=AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=EMBEDDING_TIMEOUT,
            max_retries=0,
        ),
        semaphore=asyncio.Semaphore(EMBEDDING_MAX_CONCURRENCY),
        loop=loop,
    )
    _embedding_clients[key] = entry
    if stale is not None and stale.loop.is_closed():
        try:
            await stale.client.close()
        except Exception as e:  # its connections died with their loop
            logger.debug(f"Closing a stale embedding client failed: {e}")
    return entry


def _rate_limit_wait_s(error: RateLimitError) -> float:
    """Seconds to wait before the one retry: Retry-After, capped, 1 s without it."""
    wait = parse_retry_after(retry_after_header(error), time.time())
    return min(1.0 if wait is None else wait, EMBEDDING_RATE_LIMIT_WAIT_MAX_S)


async def _create_embeddings(
    name: str,
    api_key: str,
    base_url: str,
    texts: List[str],
    model: str,
    timeout: httpx.Timeout,
    deadline_s: float,
) -> Any:
    """One provider call: bounded concurrency, one 429 retry, one overall deadline."""
    entry = await _embedding_client(api_key, base_url)
    try:
        async with asyncio.timeout(deadline_s):
            async with entry.semaphore:
                try:
                    return await entry.client.embeddings.create(
                        input=texts, model=model, timeout=timeout
                    )
                except RateLimitError as e:
                    wait_s = _rate_limit_wait_s(e)
                    logger.warning(
                        f"{name} embedding rate limited, retrying once in {wait_s:g} s"
                    )
                    await asyncio.sleep(wait_s)
                    return await entry.client.embeddings.create(
                        input=texts, model=model, timeout=timeout
                    )
    except TimeoutError as e:
        raise RuntimeError(f"{name} did not answer within {deadline_s:g} s") from e


# Reads (search, aliases, payload schema) go through one AsyncQdrantClient per
# process and loop, so a slow Qdrant holds no worker thread and never blocks the
# event loop. Writes keep the sync client and run in a worker thread.
QDRANT_READ_TIMEOUT_S = 10
# Reads in flight per process; a read waits for a slot at most the read timeout.
QDRANT_READ_CONCURRENCY = 32
QDRANT_READ_LIMITS = httpx.Limits(max_connections=64, max_keepalive_connections=32)
# Budget for one retrieval across every collection it searches.
QDRANT_RETRIEVAL_BUDGET_S = 15
# Aliases, payload schemas and the private collection's existence change only on
# a collection write, which invalidates the cache; the TTL bounds staleness for
# writes made elsewhere.
QDRANT_READ_CACHE_TTL_S = 60.0


class _QdrantReadClient(NamedTuple):
    client: AsyncQdrantClient
    loop: asyncio.AbstractEventLoop
    semaphore: asyncio.Semaphore


# (url, api key) -> client, one per Qdrant endpoint and process.
_qdrant_read_clients: Dict[Tuple[str, str], _QdrantReadClient] = {}


async def _qdrant_read_client(url: str, api_key: str) -> _QdrantReadClient:
    """The shared async read client for one Qdrant endpoint, created on first use.

    httpx pools connections on the loop that opened them, so an entry left by a
    loop that is gone is closed and replaced.
    """
    loop = asyncio.get_running_loop()
    key = (url, api_key)
    stale = _qdrant_read_clients.get(key)
    if stale is not None and stale.loop is loop:
        return stale
    # Stored before any await, so concurrent first calls share one client.
    entry = _QdrantReadClient(
        client=AsyncQdrantClient(
            url=url or None,
            api_key=api_key or None,
            timeout=QDRANT_READ_TIMEOUT_S,
            limits=QDRANT_READ_LIMITS,
        ),
        loop=loop,
        semaphore=asyncio.Semaphore(QDRANT_READ_CONCURRENCY),
    )
    _qdrant_read_clients[key] = entry
    if stale is not None and stale.loop.is_closed():
        try:
            await stale.client.close()
        except Exception as e:  # its connections died with their loop
            logger.debug(f"Closing a stale Qdrant read client failed: {e}")
    return entry


@contextlib.asynccontextmanager
async def _qdrant_read_slot(semaphore: asyncio.Semaphore) -> AsyncIterator[None]:
    """Hold one read slot; waiting for it is bounded by the read timeout."""
    try:
        async with asyncio.timeout(QDRANT_READ_TIMEOUT_S):
            await semaphore.acquire()
    except TimeoutError as e:
        raise TimeoutError("timed out waiting for a Qdrant read slot") from e
    try:
        yield
    finally:
        semaphore.release()


async def aclose_qdrant_read_clients() -> None:
    """Close the read clients opened on the running loop (app shutdown)."""
    loop = asyncio.get_running_loop()
    for key, entry in list(_qdrant_read_clients.items()):
        if entry.loop is not loop:
            continue
        _qdrant_read_clients.pop(key, None)
        await entry.client.close()


class _CachedRead(NamedTuple):
    value: Any
    expires_at: float


# (url, what) -> value. Failures are never cached.
_qdrant_read_cache: Dict[Tuple[str, str], _CachedRead] = {}
class _InFlightRead(NamedTuple):
    task: "asyncio.Task[Any]"
    generation: int


# One fetch in flight per key, so an expiry under load costs one Qdrant call.
_qdrant_read_inflight: Dict[Tuple[str, str], _InFlightRead] = {}
_qdrant_read_cache_lock = threading.Lock()
_qdrant_read_cache_generation = 0


# Qdrant URLs whose private collection had its payload indexes ensured.
_private_indexes_ensured: set[str] = set()
# Qdrant URLs whose private collection has the metadata.document_id index.
_private_document_index_ensured: set[str] = set()
# Qdrant URL to the monotonic time of the last failed document_id index create.
_private_document_index_failed_at: Dict[str, float] = {}
_private_document_index_lock = threading.Lock()
PRIVATE_DOCUMENT_INDEX_TIMEOUT_S = 10
PRIVATE_DOCUMENT_INDEX_RETRY_S = 60.0

# Strict mode refuses a filter on an unindexed field: per-document deletes need this one.
PRIVATE_DOCUMENT_ID_FIELD = "metadata.document_id"


def invalidate_qdrant_read_cache() -> None:
    """Drop cached aliases, payload schemas and existence after a collection write."""
    global _qdrant_read_cache_generation
    with _qdrant_read_cache_lock:
        _qdrant_read_cache_generation += 1
        _qdrant_read_cache.clear()
        _private_indexes_ensured.clear()
        _private_document_index_ensured.clear()
        _private_document_index_failed_at.clear()


def _consume_task_exception(task: "asyncio.Task[Any]") -> None:
    # Every waiter may have been cancelled: mark the error as retrieved.
    if not task.cancelled():
        task.exception()


async def _cached_qdrant_read(
    key: Tuple[str, str], fetch: Callable[[], Awaitable[Any]]
) -> Any:
    """Serve ``key`` from the in-process cache, or fetch it once for all waiters."""
    hit = _qdrant_read_cache.get(key)
    if hit is not None and hit.expires_at > time.monotonic():
        return hit.value
    loop = asyncio.get_running_loop()
    generation = _qdrant_read_cache_generation
    inflight = _qdrant_read_inflight.get(key)
    if (
        inflight is not None
        and not inflight.task.done()
        and inflight.task.get_loop() is loop
        # A fetch started before a write may return the old answer.
        and inflight.generation == generation
    ):
        task = inflight.task
    else:

        async def _fetch_and_store() -> Any:
            try:
                value = await fetch()
                with _qdrant_read_cache_lock:
                    # A write during the fetch may have changed the answer.
                    if generation == _qdrant_read_cache_generation:
                        _qdrant_read_cache[key] = _CachedRead(
                            value, time.monotonic() + QDRANT_READ_CACHE_TTL_S
                        )
                return value
            finally:
                current = _qdrant_read_inflight.get(key)
                if current is not None and current.task is asyncio.current_task():
                    _qdrant_read_inflight.pop(key, None)

        task = loop.create_task(_fetch_and_store())
        task.add_done_callback(_consume_task_exception)
        _qdrant_read_inflight[key] = _InFlightRead(task, generation)
    # shield: a cancelled waiter must not cancel the fetch the others wait on.
    return await asyncio.shield(task)


def _alias_map_from_response(aliases_response: Any) -> Dict[str, str]:
    alias_map: Dict[str, str] = {}
    alias_items = getattr(aliases_response, "aliases", aliases_response)
    for item in alias_items or []:
        alias_name = getattr(item, "alias_name", None)
        collection_name = getattr(item, "collection_name", None)
        if collection_name and alias_name:
            alias_map.setdefault(collection_name, alias_name)
    return alias_map


def _is_already_exists_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "already exists" in msg or "already exist" in msg


def _is_missing_collection_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status == 404:
        return True
    if isinstance(exc, UnexpectedResponse) and getattr(exc, "status_code", None) == 404:
        return True
    text = str(exc).lower()
    return "not found" in text and "collection" in text


def _is_timeout_error(exc: BaseException) -> bool:
    """True for a timeout, also when wrapped.

    qdrant-client raises ``ResponseHandlingException`` with the httpx timeout as
    ``source`` and an empty or "timed out" message.
    """
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (TimeoutError, httpx.TimeoutException)):
            return True
        if "timeout" in type(current).__name__.lower():
            return True
        text = str(current).lower()
        if "timeout" in text or "timed out" in text:
            return True
        source = getattr(current, "source", None)
        current = (
            source
            if isinstance(source, BaseException)
            else current.__cause__ or current.__context__
        )
    return False


def split_public_and_private_collections(
    collection_names: List[str],
    private_collections_map: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], List[str]]:
    """Split request collection IDs into public Qdrant names vs private Mongo IDs."""
    public_labels = all_known_public_collection_labels()
    private_ids = set((private_collections_map or {}).keys())
    public_names: List[str] = []
    private_mongo_ids: List[str] = []
    seen_public: set[str] = set()
    seen_private: set[str] = set()

    for name in collection_names or []:
        if not name or is_private_qdrant_collection(name):
            continue
        if name in private_ids or (
            name not in public_labels and looks_like_mongo_id(name)
        ):
            if name not in seen_private:
                seen_private.add(name)
                private_mongo_ids.append(name)
            continue
        if name not in seen_public:
            seen_public.add(name)
            public_names.append(name)

    return public_names, private_mongo_ids


class VectorStoreManager:
    """
    Manages vector storage operations for RAG (Retrieval Augmented Generation).

    This class provides methods to create and manage document collections,
    store documents with their embeddings, and retrieve relevant documents
    based on semantic similarity to queries.

    Note: When initializing this class, use the same embedding model that
    was used to embed the collection you want to work with.
    """

    def __init__(
        self,
        embeddings_model: str = DEFAULT_EMBEDDING_MODEL,
        qdrant_url: str = QDRANT_URL,
        qdrant_api_key: str = QDRANT_API_KEY,
        qdrant_timeout_s: float = 120.0,
    ) -> None:
        """
        Initialize the VectorStoreManager with the specified embeddings model.

        Args:
            embeddings_model: The name of the embeddings model to use.
                Defaults to NASA's specialized model.
            qdrant_timeout_s: HTTP timeout of every call on ``self.client``. A
                caller with a deadline of its own passes a shorter one.
        """
        self.client = QdrantClient(
            qdrant_url,
            api_key=qdrant_api_key,
            timeout=qdrant_timeout_s,
        )
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key
        # A test fake, or None for the shared per-process read client.
        self.aclient: Optional[AsyncQdrantClient] = None
        self.embeddings_model = embeddings_model
        self.embeddings_size = EMBEDDING_SIZE
        self._env_payload_cache: Dict[str, frozenset] = {}
        logger.debug(f"Initialized VectorStoreManager with model: {embeddings_model}")

    def ensure_private_collection(self) -> None:
        """Create the shared private collection and tenant indexes if missing.

        Never recreates the collection — that would wipe all tenants' data.
        """
        try:
            if not self.client.collection_exists(PRIVATE_COLLECTION_NAME):
                created = self.client.create_collection(
                    collection_name=PRIVATE_COLLECTION_NAME,
                    vectors_config=VectorParams(
                        size=self.embeddings_size,
                        distance=Distance.COSINE,
                    ),
                    hnsw_config=models.HnswConfigDiff(payload_m=16, m=0),
                )
                if created is False:
                    raise RuntimeError(
                        f"Failed to create collection: {PRIVATE_COLLECTION_NAME}"
                    )
                invalidate_qdrant_read_cache()
                logger.info(
                    "Collection '%s' created successfully", PRIVATE_COLLECTION_NAME
                )
        except Exception as e:
            if not self.client.collection_exists(PRIVATE_COLLECTION_NAME):
                logger.error(
                    "Failed to create collection '%s': %s",
                    PRIVATE_COLLECTION_NAME,
                    e,
                )
                raise RuntimeError(
                    f"Failed to create collection: {PRIVATE_COLLECTION_NAME}"
                ) from e
            logger.info(
                "Collection '%s' already exists", PRIVATE_COLLECTION_NAME
            )
            try:
                self.client.update_collection(
                    collection_name=PRIVATE_COLLECTION_NAME,
                    hnsw_config=models.HnswConfigDiff(payload_m=16, m=0),
                )
            except Exception as update_err:
                logger.warning(
                    "Could not update HNSW on '%s': %s",
                    PRIVATE_COLLECTION_NAME,
                    update_err,
                )

        self._ensure_private_payload_indexes()

    def _ensure_private_payload_indexes(self) -> None:
        """Idempotently create tenant and collection_id payload indexes."""
        index_specs = (
            (
                "user_id",
                models.KeywordIndexParams(
                    type=models.KeywordIndexType.KEYWORD,
                    is_tenant=True,
                ),
            ),
            (
                "collection_id",
                models.PayloadSchemaType.KEYWORD,
            ),
        )
        for field_name, field_schema in index_specs:
            try:
                self.client.create_payload_index(
                    collection_name=PRIVATE_COLLECTION_NAME,
                    field_name=field_name,
                    field_schema=field_schema,
                )
            except Exception as e:
                if _is_already_exists_error(e):
                    logger.debug(
                        "Payload index '%s' on '%s' already exists",
                        field_name,
                        PRIVATE_COLLECTION_NAME,
                    )
                    continue
                logger.error(
                    "Failed to create payload index '%s' on '%s': %s",
                    field_name,
                    PRIVATE_COLLECTION_NAME,
                    e,
                )
                raise RuntimeError(
                    f"Failed to create payload index '{field_name}' on "
                    f"'{PRIVATE_COLLECTION_NAME}'"
                ) from e
        self._ensure_private_document_id_index()

    def _ensure_private_document_id_index(self) -> bool:
        """Idempotently index metadata.document_id; never raises.

        Without it Qdrant strict mode refuses the per-document delete
        (upload rollback, single document delete) and the points stay.
        Runs once per process per Qdrant URL; after a failure it is skipped
        for PRIVATE_DOCUMENT_INDEX_RETRY_S seconds. HNSW stays off: the
        collection has m=0 and the field only filters deletes.
        """
        url = getattr(self, "qdrant_url", QDRANT_URL)
        with _private_document_index_lock:
            if url in _private_document_index_ensured:
                return True
            failed_at = _private_document_index_failed_at.get(url)
            if (
                failed_at is not None
                and time.monotonic() - failed_at < PRIVATE_DOCUMENT_INDEX_RETRY_S
            ):
                return False
            try:
                self.client.create_payload_index(
                    collection_name=PRIVATE_COLLECTION_NAME,
                    field_name=PRIVATE_DOCUMENT_ID_FIELD,
                    field_schema=models.KeywordIndexParams(
                        type=models.KeywordIndexType.KEYWORD,
                        enable_hnsw=False,
                    ),
                    timeout=PRIVATE_DOCUMENT_INDEX_TIMEOUT_S,
                )
            except Exception as e:
                _private_document_index_failed_at[url] = time.monotonic()
                logger.warning(
                    "qdrant.payload_index_failed collection=%s field=%s type=%s",
                    PRIVATE_COLLECTION_NAME,
                    PRIVATE_DOCUMENT_ID_FIELD,
                    type(e).__name__,
                )
                return False
            _private_document_index_failed_at.pop(url, None)
            _private_document_index_ensured.add(url)
            return True

    def create_collection(self, collection_name: str) -> bool:
        """
        Create a new collection in the vector store.

        Private user collections no longer get their own Qdrant collection.
        Use ``ensure_private_collection`` instead.

        Args:
            collection_name: Name of the collection to create

        Returns:
            bool: True if collection creation was successful

        Raises:
            RuntimeError: If the collection creation fails
        """
        if is_private_qdrant_collection(collection_name):
            self.ensure_private_collection()
            return True

        vectors_config = VectorParams(
            size=self.embeddings_size,
            distance=Distance.COSINE,
        )

        try:
            if self.client.collection_exists(collection_name):
                logger.info("Collection '%s' already exists", collection_name)
                return True

            success = self.client.create_collection(
                collection_name=collection_name, vectors_config=vectors_config
            )

            if success is False:
                raise RuntimeError(f"Failed to create collection: {collection_name}")

            invalidate_qdrant_read_cache()
            logger.info(f"Collection '{collection_name}' created successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to create collection '{collection_name}': {e}")
            raise RuntimeError(f"Failed to create collection: {str(e)}") from e

    async def _read_handle(self) -> Tuple[AsyncQdrantClient, asyncio.Semaphore]:
        """The async read client and its slots: a test fake, else the shared one."""
        fake = getattr(self, "aclient", None)
        if fake is not None:
            slots = getattr(self, "_fake_read_slots", None)
            if slots is None:
                slots = asyncio.Semaphore(QDRANT_READ_CONCURRENCY)
                self._fake_read_slots = slots
            return fake, slots
        entry = await _qdrant_read_client(
            getattr(self, "qdrant_url", QDRANT_URL),
            getattr(self, "qdrant_api_key", QDRANT_API_KEY),
        )
        return entry.client, entry.semaphore

    async def _alias_map(self) -> Dict[str, str]:
        """Collection name to alias, cached per process; raises when Qdrant fails."""

        async def _fetch() -> Dict[str, str]:
            client, slots = await self._read_handle()
            async with _qdrant_read_slot(slots):
                response = await client.get_aliases()
            return _alias_map_from_response(response)

        url = getattr(self, "qdrant_url", QDRANT_URL)
        return dict(await _cached_qdrant_read((url, "aliases"), _fetch))

    async def _ensure_private_collection_ready(self) -> None:
        """Make sure the shared private collection exists before searching it.

        The existence check reads through the async client and is cached per
        process. Creating the collection and its indexes stays on the sync
        client in a worker thread.
        """
        url = getattr(self, "qdrant_url", QDRANT_URL)

        async def _fetch() -> bool:
            client, slots = await self._read_handle()
            async with _qdrant_read_slot(slots):
                exists = await client.collection_exists(PRIVATE_COLLECTION_NAME)
            if not exists:
                await asyncio.to_thread(self.ensure_private_collection)
            elif url not in _private_indexes_ensured:
                await asyncio.to_thread(self._ensure_private_payload_indexes)
            _private_indexes_ensured.add(url)
            return True

        await _cached_qdrant_read((url, f"exists:{PRIVATE_COLLECTION_NAME}"), _fetch)

    def list_collections(self) -> types.CollectionsResponse:
        """
        Get all collections from the vector store.

        Returns:
            types.CollectionsResponse: Qdrant collections response
        """
        return self.client.get_collections()

    async def list_public_collections(
        self, page: int = 1, limit: Optional[int] = None
    ) -> Tuple[List[Dict[str, str]], int]:
        """
        Get public collections. The catalog is the same in every environment.
        Shared private Qdrant collections are never listed.
        """
        alias_map: Dict[str, str] = {}
        try:
            alias_map = await self._alias_map()
        except Exception as e:
            logger.warning("Failed to load Qdrant aliases for public collections: %s", e)

        public_collections = []
        for item in iter_public_catalog(is_prod=IS_PROD):
            name = item.get("name")
            if not name or is_private_qdrant_collection(name):
                continue
            public_collections.append(
                {
                    "name": name,
                    "alias": item.get("alias") or alias_map.get(name) or None,
                    "description": item.get("description")
                    or "Public Collection from ESA",
                }
            )

        total = len(public_collections)
        if limit is None:
            return public_collections, total
        start = (page - 1) * limit
        end = start + limit
        return public_collections[start:end], total

    def list_collections_names(self) -> List[str]:
        """
        Get the names of all collections in the vector store.

        Returns:
            List[str]: List of collection names

        Raises:
            RuntimeError: If listing collections fails
        """
        try:
            collections_list = []
            collections = self.client.get_collections()

            # Fix the collection name extraction
            if hasattr(collections, "collections"):
                for collection in collections.collections:
                    collections_list.append(collection.name)
            else:
                # Handle different response format
                for collection in collections:
                    if isinstance(collection, tuple) and len(collection) > 1:
                        for c in list(collection[1]):
                            collections_list.append(c.name)
                    else:
                        collections_list.append(collection.name)

            return collections_list

        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            raise RuntimeError(f"Failed to list collections: {str(e)}") from e

    def delete_collection(self, collection_name: str) -> bool:
        """
        Delete a collection from the vector store.

        Args:
            collection_name: Name of the collection to delete

        Returns:
            bool: True if deletion was successful

        Raises:
            ValueError: If the collection doesn't exist
            RuntimeError: If deletion fails for other reasons
        """
        if is_private_qdrant_collection(collection_name):
            raise RuntimeError(
                "Refusing to delete the shared private collection "
                f"'{collection_name}'"
            )

        if collection_name not in self.list_collections_names():
            logger.warning(
                f"Attempted to delete non-existent collection '{collection_name}'"
            )
            raise ValueError(f"Collection '{collection_name}' does not exist")

        try:
            self.client.delete_collection(collection_name=collection_name)
            invalidate_qdrant_read_cache()
            logger.info(f"Collection '{collection_name}' deleted successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to delete collection '{collection_name}': {e}")
            raise RuntimeError(f"Failed to delete collection: {str(e)}") from e

    def count_points_for_collection(self, user_id: str, collection_id: str) -> int:
        """Count points in the shared private collection for one logical collection."""
        try:
            result = self.client.count(
                collection_name=PRIVATE_COLLECTION_NAME,
                count_filter=build_private_tenant_filter(user_id, [collection_id]),
                exact=True,
            )
            return int(getattr(result, "count", 0) or 0)
        except Exception as e:
            logger.warning(
                "Failed to count Qdrant points for collection %s: %s",
                collection_id,
                e,
            )
            return 0

    def delete_points_for_collection(self, user_id: str, collection_id: str) -> int:
        """Delete all private points for a user collection. Does not drop the Qdrant collection."""
        result = self.delete_private_docs(
            user_id=user_id,
            collection_id=collection_id,
            metadata=None,
        )
        return int(getattr(result, "deleted", 0) or 0)

    def delete_private_docs(
        self,
        user_id: str,
        collection_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Delete private points matching tenant keys plus optional metadata.

        Blocking: async callers run it in a worker thread.
        """
        if metadata and PRIVATE_DOCUMENT_ID_FIELD in metadata:
            self._ensure_private_document_id_index()
        extra = self._qdrant_filter_from_dict(metadata)
        extra_must = list(getattr(extra, "must", None) or []) if extra else []
        filter_obj = merge_must_filters(
            build_private_tenant_filter(user_id, [collection_id]),
            extra_must,
        )
        try:
            count_result = self.client.count(
                collection_name=PRIVATE_COLLECTION_NAME,
                count_filter=filter_obj,
                exact=True,
            )
            count_before = count_result.count

            self.client.delete(
                collection_name=PRIVATE_COLLECTION_NAME,
                points_selector=filter_obj,
            )

            count_result_after = self.client.count(
                collection_name=PRIVATE_COLLECTION_NAME,
                count_filter=filter_obj,
                exact=True,
            )
            deleted_count = count_before - count_result_after.count
            logger.info(
                "Deleted %s documents from '%s' (user_id=%s collection_id=%s)",
                deleted_count,
                PRIVATE_COLLECTION_NAME,
                user_id,
                collection_id,
            )

            class DeleteResult:
                def __init__(self, deleted_count):
                    self.deleted = deleted_count

            return DeleteResult(deleted_count)
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            raise RuntimeError(f"Failed to delete documents: {str(e)}") from e

    async def add_document_list(
        self,
        document_list: List[Document],
        *,
        user_id: str,
        collection_id: str,
    ) -> List[str]:
        """
        Add a list of documents to the shared private collection.

        Args:
            document_list: List of documents to add
            user_id: Owner user ID written on every point
            collection_id: Logical Mongo collection ID written on every point

        Returns:
            List[str]: List of UUIDs for the added documents
        """
        if not document_list:
            logger.warning("Empty document list provided, nothing to add")
            return []
        if not user_id or not collection_id:
            raise ValueError("user_id and collection_id are required to upsert private points")

        await anyio.to_thread.run_sync(self.ensure_private_collection)
        uuids = [str(uuid4()) for _ in range(len(document_list))]

        try:
            await self._add_documents_in_batches(
                document_list,
                uuids,
                user_id=user_id,
                collection_id=collection_id,
                batch_size=32,
            )
            logger.info(
                "Added %s documents to '%s' (collection_id=%s)",
                len(document_list),
                PRIVATE_COLLECTION_NAME,
                collection_id,
            )
            return uuids

        except Exception as e:
            logger.error(
                "Error adding documents to '%s': %s", PRIVATE_COLLECTION_NAME, e
            )
            raise RuntimeError(
                f"Failed to add documents to '{PRIVATE_COLLECTION_NAME}': {str(e)}"
            ) from e

    async def _add_documents_in_batches(
        self,
        documents: List[Document],
        uuids: List[str],
        *,
        user_id: str,
        collection_id: str,
        batch_size: int = 32,
    ) -> None:
        """
        Add documents to Qdrant in batches to prevent timeout issues.
        """
        total_documents = len(documents)
        logger.info(f"Adding {total_documents} documents in batches of {batch_size}")

        for i in range(0, total_documents, batch_size):
            batch_end = min(i + batch_size, total_documents)
            batch_documents = documents[i:batch_end]
            batch_uuids = uuids[i:batch_end]

            batch_num = (i // batch_size) + 1
            total_batches = (total_documents + batch_size - 1) // batch_size

            logger.info(
                f"Processing batch {batch_num}/{total_batches} ({len(batch_documents)} documents)"
            )

            try:
                await self._add_documents_directly(
                    batch_documents,
                    batch_uuids,
                    user_id=user_id,
                    collection_id=collection_id,
                )
                logger.info(f"Successfully added batch {batch_num}/{total_batches}")

                if batch_num < total_batches:
                    await asyncio.sleep(0.5)

            except Exception as e:
                logger.error(
                    f"Failed to add batch {batch_num}/{total_batches}: {str(e)}"
                )
                raise RuntimeError(f"Failed to add batch {batch_num}: {str(e)}") from e

    async def _add_documents_directly(
        self,
        documents: List[Document],
        uuids: List[str],
        *,
        user_id: str,
        collection_id: str,
    ) -> None:
        """Upsert chunk points into the shared private collection."""
        from qdrant_client.models import PointStruct

        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        embeddings, _ = await self.generate_batch_embeddings(
            texts, self.embeddings_model
        )
        points = []
        for text, metadata, embedding, uuid in zip(
            texts, metadatas, embeddings, uuids
        ):
            payload_metadata = dict(metadata or {})
            point = PointStruct(
                id=uuid,
                vector=embedding,
                payload={
                    "text": text,
                    "metadata": payload_metadata,
                    "user_id": user_id,
                    "collection_id": collection_id,
                },
            )
            points.append(point)

        # anyio, not asyncio.to_thread: a cancelled caller (an upload deadline)
        # waits for an upsert already sent instead of returning while it is still
        # running, so the rollback that follows deletes every point it wrote.
        await anyio.to_thread.run_sync(
            lambda: self.client.upsert(
                collection_name=PRIVATE_COLLECTION_NAME,
                points=points,
                wait=True,
            )
        )

    def _qdrant_filter_from_dict(
        self, filter_dict: Optional[Dict[str, Any]]
    ) -> Optional[Filter]:
        """
        Convert a simple dictionary (key -> value) to a Qdrant filter object,
        applying conditions against payload.metadata.* keys by default.

        This is kept for backwards compatibility where callers pass a flat dict.
        """
        if not filter_dict:
            return None

        return Filter(
            must=[
                condition
                for key, value in filter_dict.items()
                for condition in self._build_condition(key, value)
            ]
        )

    @staticmethod
    def _to_generic_result(result: Any, collection_name: str) -> Optional[Any]:
        """
        Convert a Qdrant result (e.g., ScoredPoint) into a simple object with
        stable attributes consumed downstream, including collection_name.

        Returns None if conversion fails.
        """
        try:
            rid = getattr(result, "id", None)
            score = getattr(result, "score", None) or getattr(result, "distance", None)
            payload = (
                getattr(result, "payload", None)
                or getattr(result, "document", None)
                or {}
            )
            if payload.get("title") == "None":
                payload["title"] = None
            text = getattr(result, "text", None)
            metadata = getattr(result, "metadata", None)

            if text is None and isinstance(payload, dict):
                text = payload.get("text") or payload.get("content")
            if metadata is None and isinstance(payload, dict):
                metadata = payload.get("metadata")

            version = getattr(result, "version", None)

            return SimpleNamespace(
                id=rid,
                version=version,
                score=score,
                payload=payload if isinstance(payload, dict) else {},
                text=text or "",
                metadata=metadata if isinstance(metadata, dict) else {},
                collection_name=collection_name,
            )
        except Exception:
            return None

    async def _collection_payload_fields(
        self, collection_name: str
    ) -> Optional[frozenset]:
        """Indexed payload field names, or None when the schema cannot be read.

        ``CollectionInfo.payload_schema`` reports indexed fields.
        See https://qdrant.tech/documentation/concepts/collections/
        Answers are cached per process.
        """
        cache = getattr(self, "_env_payload_cache", None)
        if cache is None:
            cache = {}
            self._env_payload_cache = cache
        cached = cache.get(collection_name)
        if isinstance(cached, frozenset):
            return cached

        async def _fetch() -> frozenset:
            client, slots = await self._read_handle()
            async with _qdrant_read_slot(slots):
                info = await client.get_collection(collection_name)
            schema = getattr(info, "payload_schema", None) or {}
            return frozenset(schema)

        url = getattr(self, "qdrant_url", QDRANT_URL)
        try:
            fields = await _cached_qdrant_read(
                (url, f"payload_fields:{collection_name}"), _fetch
            )
        except Exception as e:
            if _is_timeout_error(e):
                raise
            logger.warning(
                "Could not inspect payload schema for '%s'; "
                "skipping the collection for this turn: %s",
                collection_name,
                e,
            )
            return None
        if not isinstance(fields, frozenset):
            fields = frozenset(fields)
        cache[collection_name] = fields
        return fields

    async def _collection_has_env_payload(
        self, collection_name: str
    ) -> Optional[bool]:
        """True when Qdrant lists an ``env`` payload field on the collection.

        Collections without an ``env`` index are left unfiltered. None when the
        schema cannot be read: the caller skips the collection rather than
        search it without the env filter.
        """
        fields = await self._collection_payload_fields(collection_name)
        return None if fields is None else "env" in fields

    async def _missing_client_filter_index(
        self, collection_name: str, query_filter: Optional[Filter]
    ) -> bool:
        """True when the collection must be skipped instead of queried.

        A requested filter whose field is not indexed would be rejected by
        Qdrant Cloud strict mode. An unreadable schema is treated the same way.
        """
        keys = client_filter_index_keys(query_filter)
        if not keys:
            return False
        fields = await self._collection_payload_fields(collection_name)
        if fields is None or not keys.issubset(fields):
            logger.info(
                "Skipping collection %s; no payload index for %s",
                collection_name,
                sorted(keys - (fields or frozenset())),
            )
            return True
        return False

    async def _search_across_collections(
        self,
        collection_names: List[str],
        query_vector: List[float],
        score_threshold: float,
        query_filter: Optional[Filter],
        limit_per_collection: int,
        private_collections_map: Optional[Dict[str, str]] = None,
        user_id: Optional[str] = None,
        unfiltered_private_ids: Optional[Iterable[str]] = None,
    ) -> List[Any]:
        """
        Search public named collections and the shared private collection.

        The full client filter is sent to a collection only when its payload
        schema indexes every filtered field. A collection that lacks one of
        those indexes is not queried, so Qdrant Cloud strict mode does not
        reject the search. When the index exists, a ``must`` condition matches
        only points that store a value of the right type
        (https://qdrant.tech/documentation/concepts/filtering/#must). Public
        ``env`` filtering is skipped for Wiley and for collections that do not
        advertise an ``env`` payload field; a collection whose payload schema
        cannot be read is skipped for the turn. Private collections in
        ``unfiltered_private_ids`` (a conversation's attached documents, which
        carry no year or citations) get the tenant filter only. Collections are searched
        concurrently under one budget, ``QDRANT_RETRIEVAL_BUDGET_S``, and a
        collection that times out is skipped.
        """
        logger.debug("private_collections_map: %s", private_collections_map)
        deadline = asyncio.get_running_loop().time() + QDRANT_RETRIEVAL_BUDGET_S
        alias_map: Dict[str, str] = {}
        try:
            async with asyncio.timeout_at(deadline):
                alias_map = await self._alias_map()
        except Exception as e:
            logger.warning("Failed to load Qdrant aliases during search: %s", e)
        client, slots = await self._read_handle()

        public_names, private_ids = split_public_and_private_collections(
            collection_names, private_collections_map
        )

        # ATTACHED-DOCS-RETRIEVAL (2026-11-27): ``threshold`` lets the attached documents
        # skip score_threshold below. Revert: drop the parameter, use score_threshold.
        async def _query(
            collection_name: str,
            collection_filter: Any,
            threshold: Optional[float] = score_threshold,
        ) -> List[Any]:
            async with _qdrant_read_slot(slots):
                qp_response = await client.query_points(
                    collection_name=collection_name,
                    query=query_vector,
                    limit=limit_per_collection,
                    score_threshold=threshold,
                    query_filter=collection_filter,
                    search_params=models.SearchParams(
                        quantization=models.QuantizationSearchParams(
                            ignore=False,
                            rescore=True,
                            oversampling=2.0,
                        )
                    ),
                    timeout=QDRANT_READ_TIMEOUT_S,
                )
            return getattr(qp_response, "points", []) or []

        async def _search_public(collection_name: str) -> List[Any]:
            extra_must: List[Any] = []
            try:
                async with asyncio.timeout_at(deadline):
                    if await self._missing_client_filter_index(
                        collection_name, query_filter
                    ):
                        return []
                    if not is_wiley_public_collection(collection_name):
                        has_env = await self._collection_has_env_payload(
                            collection_name
                        )
                        if has_env is None:
                            return []
                        if has_env:
                            extra_must.append(build_public_env_filter(IS_PROD))
                    points = await _query(
                        collection_name, merge_must_filters(query_filter, extra_must)
                    )
            except Exception as e:
                if _is_timeout_error(e):
                    logger.warning("qdrant.timeout collection=%s", collection_name)
                    return []
                if _is_missing_collection_error(e):
                    raise RuntimeError(
                        f"Failed to search collection '{collection_name}': {e}"
                    ) from e
                logger.warning(f"Failed to search collection '{collection_name}': {e}")
                return []
            display_name = alias_map.get(collection_name, collection_name)
            converted = (self._to_generic_result(p, display_name) for p in points)
            return [conv for conv in converted if conv is not None]

        unfiltered = set(unfiltered_private_ids or ())

        async def _search_private(collection_id: str) -> List[Any]:
            client_filter = None if collection_id in unfiltered else query_filter
            tenant = build_private_tenant_filter(user_id, [collection_id])
            private_filter = merge_must_filters(client_filter, list(tenant.must or []))
            try:
                async with asyncio.timeout_at(deadline):
                    if await self._missing_client_filter_index(
                        PRIVATE_COLLECTION_NAME, client_filter
                    ):
                        return []
                    # ATTACHED-DOCS-RETRIEVAL (2026-11-27): the user attached these documents
                    # to this conversation, so their best chunks reach the model whatever the
                    # UI threshold. On a scanned 1973 NASA paper the chunks holding the
                    # answers scored 0.48-0.59 and were all dropped at 0.6
                    # (conversation 6b090b07c755a9689cd90846). Revert: pass private_filter only.
                    # Only with FEATURE_BACKGROUND_INGEST on: off, retrieval is unchanged.
                    bypass = app_config.FEATURE_BACKGROUND_INGEST and collection_id in unfiltered
                    threshold = None if bypass else score_threshold
                    points = await _query(PRIVATE_COLLECTION_NAME, private_filter, threshold)
            except Exception as e:
                if _is_timeout_error(e):
                    logger.warning(
                        "qdrant.timeout collection=%s collection_id=%s",
                        PRIVATE_COLLECTION_NAME,
                        collection_id,
                    )
                    return []
                logger.warning(
                    "Failed to search private collection '%s' "
                    "(collection_id=%s): %s",
                    PRIVATE_COLLECTION_NAME,
                    collection_id,
                    e,
                )
                return []
            name_map = private_collections_map or {}
            results: List[Any] = []
            for scored in points:
                payload = getattr(scored, "payload", None) or {}
                logical_id = (
                    payload.get("collection_id") if isinstance(payload, dict) else None
                )
                display_name = name_map.get(
                    logical_id, logical_id or PRIVATE_COLLECTION_NAME
                )
                if isinstance(payload, dict):
                    _title_private_payload(payload)
                conv = self._to_generic_result(scored, display_name)
                if conv is not None:
                    results.append(conv)
            return results

        async def _search_all_private() -> List[Any]:
            if not private_ids:
                return []
            if not user_id:
                logger.warning(
                    "Skipping private collection search: user_id is required for tenant filter"
                )
                return []
            try:
                async with asyncio.timeout_at(deadline):
                    await self._ensure_private_collection_ready()
            except Exception as e:
                logger.error(
                    "Skipping private collection search; could not ensure '%s': %s",
                    PRIVATE_COLLECTION_NAME,
                    e,
                )
                return []
            batches = await asyncio.gather(
                *(_search_private(collection_id) for collection_id in private_ids)
            )
            return [item for batch in batches for item in batch]

        outcomes = await asyncio.gather(
            *(_search_public(name) for name in public_names),
            _search_all_private(),
            return_exceptions=True,
        )
        aggregated_results: List[Any] = []
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
            aggregated_results.extend(outcome)

        logger.info(
            "Retrieved %s total documents from %s public collections and %s private collections",
            len(aggregated_results),
            len(public_names),
            len(private_ids),
        )
        return aggregated_results

    @staticmethod
    def _sort_by_score_desc(results: List[Any]) -> List[Any]:
        """
        Sort a list of scored results in descending order of score.

        Args:
            results: List of results with a 'score' attribute

        Returns:
            Sorted list by score (highest first)
        """
        try:
            return sorted(results, key=lambda x: x.score, reverse=True)
        except Exception:
            # If objects don't have score attribute, return as-is
            return results

    def _build_condition(self, key: str, value: Any) -> List[FieldCondition]:
        """
        Build Qdrant field conditions from keys and values.

        Handles nested structures recursively.

        Args:
            key: The metadata field key
            value: The value to match

        Returns:
            List[FieldCondition]: List of generated field conditions
        """
        conditions = []

        if isinstance(value, dict):
            for _key, _value in value.items():
                conditions.extend(self._build_condition(f"{key}.{_key}", _value))

        elif isinstance(value, list):
            for _value in value:
                if isinstance(_value, dict):
                    conditions.extend(self._build_condition(f"{key}[]", _value))
                else:
                    conditions.extend(self._build_condition(f"{key}", _value))

        else:
            conditions.append(
                FieldCondition(
                    key=f"{key}",
                    match=MatchValue(value=value),
                )
            )

        return conditions

    def delete_docs_by_metadata_filter(
        self, collection_name: str, metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Delete documents that match a metadata filter.

        Args:
            collection_name: Name of the collection
            metadata: Metadata filter to select documents for deletion

        Returns:
            Dict[str, Any]: Result of the deletion operation with deleted count

            Raises:
            RuntimeError: If deletion fails
        """
        if is_private_qdrant_collection(collection_name):
            raise RuntimeError(
                "Refusing unscoped metadata delete on "
                f"'{collection_name}'; use delete_private_docs"
            )
        try:
            # Get the count of documents before deletion using the count method
            filter_obj = self._qdrant_filter_from_dict(metadata)
            count_result = self.client.count(
                collection_name=collection_name,
                count_filter=filter_obj,
                exact=True,  # For an exact count
            )
            count_before = count_result.count

            # Perform the deletion
            result = self.client.delete(
                collection_name=collection_name,
                points_selector=filter_obj,
            )

            # Get the count of documents after deletion
            count_result_after = self.client.count(
                collection_name=collection_name,
                count_filter=filter_obj,
                exact=True,  # For an exact count
            )
            count_after = count_result_after.count

            # Calculate the actual number of deleted documents
            deleted_count = count_before - count_after

            logger.info(f"Deleted {deleted_count} documents from '{collection_name}'")

            # Create a result object with the deleted count
            class DeleteResult:
                def __init__(self, deleted_count):
                    self.deleted = deleted_count

            return DeleteResult(deleted_count)

        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            raise RuntimeError(f"Failed to delete documents: {str(e)}") from e

    async def _embed(
        self,
        texts: List[str],
        embeddings_model: str,
        batch: bool = False,
    ) -> Tuple[List[List[float]], Optional[str]]:
        """Embed with the first provider that answers.

        Returns the vectors and, when an earlier provider failed, that first
        error as a string (None when the first provider answered).
        """
        providers = _embedding_providers(embeddings_model)
        if not providers:
            raise RuntimeError(
                f"No embedding provider configured in {EMBEDDING_PROVIDER_ORDER!r}"
            )

        error_logger = get_error_logger()
        first_error: Optional[Exception] = None
        last_error: Optional[Exception] = None
        for index, (name, api_key, base_url, model) in enumerate(providers):
            try:
                if not api_key:
                    raise RuntimeError(f"{name} embedding API key is not set")
                response = await _create_embeddings(
                    name,
                    api_key,
                    base_url,
                    texts,
                    model,
                    EMBEDDING_BATCH_TIMEOUT if batch else EMBEDDING_TIMEOUT,
                    EMBEDDING_BATCH_DEADLINE_S if batch else EMBEDDING_DEADLINE_S,
                )
                vectors = [item.embedding for item in response.data]
                sizes = {len(vector) for vector in vectors}
                if sizes - {EMBEDDING_SIZE}:
                    # A provider serving another model answers 200 with vectors the
                    # collections cannot hold; Qdrant would reject them later with a
                    # far less clear error.
                    raise RuntimeError(
                        f"{name} returned {sorted(sizes)}-d vectors, "
                        f"collections expect {EMBEDDING_SIZE}"
                    )
                return vectors, None if first_error is None else str(first_error)
            except Exception as e:
                first_error = first_error or e
                # ERROR only when no provider is left to answer.
                log = logger.warning if index < len(providers) - 1 else logger.error
                log(f"Failed to generate embeddings via {name}: {e}")
                await error_logger.log_error_sync(
                    error=e,
                    component=(
                        Component.RETRIEVAL if index == 0 else Component.RETRIEVAL_FALLBACK
                    ),
                    pipeline_stage=PipelineStage.RETRIEVAL,
                    description=f"Failed to generate embeddings via {name}",
                    error_type=type(e).__name__,
                )
                last_error = e

        names = " and ".join(name for name, *_ in providers)
        raise RuntimeError(
            f"Embedding generation failed via {names}: {last_error}"
        ) from last_error

    async def generate_query_vector(
        self, query: str, embeddings_model: str
    ) -> Tuple[List[float], Optional[str]]:
        """
        Generate an embedding vector for a query.

        Args:
            query: The query text
            embeddings_model: Model to use for embedding generation

        Returns:
            The vector, and the first provider error when a later provider answered

        Raises:
            RuntimeError: If every provider fails
        """
        vectors, fallback_error = await self._embed([query], embeddings_model)
        return vectors[0], fallback_error

    async def generate_batch_embeddings(
        self, texts: List[str], embeddings_model: str
    ) -> Tuple[List[List[float]], Optional[str]]:
        """
        Generate embedding vectors for multiple texts in batch.

        Args:
            texts: List of texts to embed
            embeddings_model: Model to use for embedding generation

        Returns:
            The vectors, and the first provider error when a later provider answered

        Raises:
            RuntimeError: If every provider fails
        """
        if not texts:
            return [], None
        return await self._embed(texts, embeddings_model, batch=True)

    async def retrieve_documents_from_query(
        self,
        collection_names: List[str],
        query: str,
        k: int = 5,
        score_threshold: float = 0.7,
        embeddings_model: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        private_collections_map: Optional[Dict[str, str]] = None,
        user_id: Optional[str] = None,
        unfiltered_private_ids: Optional[Iterable[str]] = None,
    ) -> List[Any]:
        """
        Retrieve relevant documents for a given query from multiple collections.

        Args:
            collection_names: List of names of the collections to search
            query: The query text
            year: List with two values [start_year, end_year] to filter by publication year.
            keywords: List of keywords to filter by title.
            k: Number of documents to retrieve
            score_threshold: Minimum similarity score (0-1)
            embeddings_model: Optional custom embedding model to use
                              (defaults to the model used at initialization)

        Returns:
            List[Any]: List of relevant documents with similarity scores

        Raises:
            RuntimeError: If retrieval fails
        """
        model = embeddings_model or self.embeddings_model

        try:
            # Generate embedding vector for the query
            query_vector, _ = await self.generate_query_vector(query, model)
            query_filter = Filter(**filters) if filters else None

            # Retrieve k per collection (caller may further rerank/filter)
            all_results = await self._search_across_collections(
                collection_names,
                query_vector,
                score_threshold,
                query_filter,
                k,
                private_collections_map,
                user_id,
                unfiltered_private_ids,
            )

            logger.info(
                f"Retrieved {len(all_results)} documents from {len(collection_names)} collections "
                f"(filtered from {len(all_results)} total matches)"
            )
            return all_results

        except Exception as e:
            logger.error(f"Failed to retrieve documents: {e}")
            raise RuntimeError(f"Failed to retrieve documents: {str(e)}") from e

    # RAG decision moved to LLMManager.should_use_rag

    async def retrieve_documents_with_latencies(
        self,
        collection_names: List[str],
        query: str,
        k: int = 5,
        score_threshold: float = 0.7,
        embeddings_model: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        private_collections_map: Optional[Dict[str, str]] = None,
        user_id: Optional[str] = None,
        unfiltered_private_ids: Optional[Iterable[str]] = None,
    ) -> tuple[List[Any], Dict[str, Optional[float]]]:
        """
        Retrieve relevant documents and measure query embedding and Qdrant retrieval latencies.

        Returns a tuple of (results, latencies)
        where latencies contains keys: "query_embedding_latency", "qdrant_retrieval_latency".
        """
        import time

        model = embeddings_model or self.embeddings_model

        embedding_latency: Optional[float] = None
        retrieval_latency: Optional[float] = None

        try:
            # Generate embedding vector for the query
            t0 = time.perf_counter()
            query_vector, _ = await self.generate_query_vector(query, model)
            embedding_latency = time.perf_counter() - t0

            query_filter = Filter(**filters) if filters else None

            # Search across collections
            t1 = time.perf_counter()
            all_results = await self._search_across_collections(
                collection_names,
                query_vector,
                score_threshold,
                query_filter,
                k,
                private_collections_map,
                user_id,
                unfiltered_private_ids,
            )
            retrieval_latency = time.perf_counter() - t1

            logger.info(
                f"Retrieved {len(all_results)} documents from {len(collection_names)} collections "
                f"(filtered from {len(all_results)} total matches)"
            )

            latencies: Dict[str, Optional[float]] = {
                "query_embedding_latency": embedding_latency,
                "qdrant_retrieval_latency": retrieval_latency,
            }
            return all_results, latencies

        except Exception as e:
            logger.error(f"Failed to retrieve documents: {e}")
            raise RuntimeError(f"Failed to retrieve documents: {str(e)}") from e

    # RAG decision moved to LLMManager.should_use_rag


if __name__ == "__main__":
    # Configure logging when run as a script
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
