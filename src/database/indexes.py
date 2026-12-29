import asyncio
import logging

from motor.motor_asyncio import AsyncIOMotorCollection
from pymongo.errors import OperationFailure

from src.config import MODEL_HEALTH_RETENTION_DAYS
from src.database.mongo import get_collection

logger = logging.getLogger(__name__)

# DocumentDB allows one index build per collection at a time and rejects the rest with
# this code, unlike MongoDB which queues them. Gunicorn boots every worker at once, so
# on a fresh database the workers race and all but one lose. Losing is not an error: the
# winner is building the very index we want, so wait for it instead of failing startup.
# Staging first boot, 2026-07-30: "Existing index build in progress on the same
# collection" killed a worker, and gunicorn turns one failed worker into a dead task.
_CONCURRENT_INDEX_BUILD = 40333
_MAX_ATTEMPTS = 10
_BACKOFF_SECONDS = 0.5


async def _create_index(collection: AsyncIOMotorCollection, keys, **kwargs) -> None:
    """create_index tolerating another worker building the same index concurrently."""
    for attempt in range(_MAX_ATTEMPTS):
        try:
            await collection.create_index(keys, **kwargs)
            return
        except OperationFailure as exc:
            if exc.code != _CONCURRENT_INDEX_BUILD or attempt == _MAX_ATTEMPTS - 1:
                raise
            logger.info(
                "Index %s is being built by another worker, retrying (%d/%d)",
                kwargs.get("name", keys),
                attempt + 1,
                _MAX_ATTEMPTS,
            )
            await asyncio.sleep(_BACKOFF_SECONDS * (2**attempt))


_INDEX_NOT_FOUND = 27
# create_index with a name that exists under other options (a changed TTL).
_INDEX_OPTIONS_CONFLICT = 85
MODEL_HEALTH_TTL_INDEX = "model_health_checks_ttl"
_DUPLICATE_KEY_CODES = (11000, 11001)
CUSTOM_MODEL_UNIQUE_INDEX = "user_custom_models_user_provider_model"
LEGACY_CUSTOM_MODEL_DISPLAY_NAME_INDEX = "user_custom_models_user_display_name"


async def ensure_custom_model_unique_index(collection: AsyncIOMotorCollection) -> None:
    """One active row per user, provider and model, instead of per display name.

    The new index is built first and the old one dropped only after it exists,
    so a failed build leaves the database as the previous release had it. Names
    stay unique per user (``unique_display_name``), so keeping the old index is
    safe and a rollback can rebuild it. A build that fails for any database
    reason (rows written under the old rule holding the same model twice, a
    DocumentDB code) logs one WARNING and startup goes on: the create and
    update routes refuse duplicates with their own read check, and the next
    startup retries.
    """
    try:
        await _create_index(
            collection,
            [("user_id", 1), ("provider_id", 1), ("model_name", 1)],
            name=CUSTOM_MODEL_UNIQUE_INDEX,
            unique=True,
            partialFilterExpression={"deleted_at": None},
        )
    except OperationFailure as exc:
        reason = "duplicate_rows" if exc.code in _DUPLICATE_KEY_CODES else "build_failed"
        # No key values in the line: they carry user ids.
        logger.warning(
            "custom_models.unique_index_skipped index=%s reason=%s code=%s "
            "action=the old index stays, the next startup retries",
            CUSTOM_MODEL_UNIQUE_INDEX,
            reason,
            exc.code,
        )
        return
    try:
        await collection.drop_index(LEGACY_CUSTOM_MODEL_DISPLAY_NAME_INDEX)
        logger.info("Dropped index %s", LEGACY_CUSTOM_MODEL_DISPLAY_NAME_INDEX)
    except OperationFailure as exc:
        # Absent: a fresh database, or another worker dropped it first.
        if exc.code != _INDEX_NOT_FOUND and "not found" not in str(exc).lower():
            logger.warning(
                "custom_models.legacy_index_drop_failed index=%s code=%s",
                LEGACY_CUSTOM_MODEL_DISPLAY_NAME_INDEX,
                exc.code,
            )


async def ensure_ttl_index(
    collection: AsyncIOMotorCollection, field: str, name: str, expire_after_s: int
) -> None:
    """A TTL index on *field* that follows *expire_after_s* when it changes.

    create_index refuses a new expiry for an index that exists (code 85), and
    that refusal must not stop startup: every worker would fail its boot. The
    expiry is changed in place with collMod; if the server refuses that, the
    index is dropped and built again. If that fails too, one WARNING and the
    old expiry stays until the next startup.
    """
    try:
        await _create_index(
            collection, [(field, 1)], name=name, expireAfterSeconds=expire_after_s
        )
        return
    except OperationFailure as exc:
        # The text too: DocumentDB does not always answer with MongoDB's codes.
        if (
            exc.code != _INDEX_OPTIONS_CONFLICT
            and "different options" not in str(exc).lower()
        ):
            logger.warning(
                "ttl_index.build_failed index=%s code=%s action=startup goes on",
                name,
                exc.code,
            )
            return
    try:
        await collection.database.command(
            "collMod",
            collection.name,
            index={"name": name, "expireAfterSeconds": expire_after_s},
        )
        logger.info("TTL index %s now expires after %ss", name, expire_after_s)
        return
    except OperationFailure as exc:
        logger.info(
            "TTL index %s: collMod refused (code=%s), rebuilding it", name, exc.code
        )
    try:
        try:
            await collection.drop_index(name)
        except OperationFailure as exc:
            # Another worker dropped it first.
            if exc.code != _INDEX_NOT_FOUND and "not found" not in str(exc).lower():
                raise
        await _create_index(
            collection, [(field, 1)], name=name, expireAfterSeconds=expire_after_s
        )
        logger.info("TTL index %s rebuilt, expires after %ss", name, expire_after_s)
    except OperationFailure as exc:
        logger.warning(
            "ttl_index.update_failed index=%s code=%s "
            "action=the old expiry stays, the next startup retries",
            name,
            exc.code,
        )


async def ensure_indexes() -> None:
    """Create MongoDB indexes required by MCP proxy, usage tracking, API keys, artifacts, and messages."""
    await _create_index(
        get_collection("document_ingest_jobs"), [("status", 1), ("available_at", 1)]
    )
    await _create_index(get_collection("document_drafts"), [("seen_at", 1)])
    await _create_index(get_collection("document_drafts"), [("user_id", 1)])
    mcp_servers = get_collection("mcp_servers")
    skills = get_collection("skills")
    mcp_usage = get_collection("mcp_usage")
    openai_usage = get_collection("openai_usage")
    llm_usage = get_collection("llm_usage")
    api_keys = get_collection("api_keys")
    artifacts = get_collection("artifacts")
    bug_reports = get_collection("bug_reports")
    user_custom_models = get_collection("user_custom_models")
    catalog_platform_models = get_collection("catalog_platform_models")
    catalog_providers = get_collection("catalog_providers")
    model_context_windows = get_collection("model_context_windows")
    users = get_collection("users")
    external_identities = get_collection("external_identities")
    messages = get_collection("messages")

    await _create_index(
        mcp_servers,
        [("user_id", 1), ("name", 1)],
        name="mcp_servers_user_name",
        unique=True,
    )
    # Soft-deleted rows stay in the collection, so a re-created skill of the
    # same name must not collide with them. user_id None is the global owner.
    await _create_index(
        skills,
        [("user_id", 1), ("name", 1)],
        name="skills_user_name",
        unique=True,
        partialFilterExpression={"deleted_at": None},
    )

    # MCP proxy usage stats. Indexes mirror the back-office query dimensions:
    # per user, per server/tool, and per caller_type (login/api_key/internal),
    # always sliced by time. The bulky ``mcp_usage_payloads`` collection is keyed
    # by ``_id`` (auto-indexed) and needs no extra index.
    await _create_index(
        mcp_usage,
        [("user_id", 1), ("timestamp", -1)],
        name="mcp_usage_by_user_time",
    )
    await _create_index(
        mcp_usage,
        [("server_name", 1), ("tool_name", 1), ("timestamp", -1)],
        name="mcp_usage_by_server_tool_time",
    )
    await _create_index(
        mcp_usage,
        [("caller_type", 1), ("timestamp", -1)],
        name="mcp_usage_by_caller_time",
    )
    await _create_index(
        mcp_usage,
        [("api_key_id", 1), ("timestamp", -1)],
        name="mcp_usage_by_api_key_time",
    )

    # OpenAI proxy usage stats (previously unindexed). Same dimensions plus model.
    await _create_index(
        openai_usage,
        [("user_id", 1), ("timestamp", -1)],
        name="openai_usage_by_user_time",
    )
    await _create_index(
        openai_usage,
        [("model", 1), ("timestamp", -1)],
        name="openai_usage_by_model_time",
    )
    await _create_index(
        openai_usage,
        [("caller_type", 1), ("timestamp", -1)],
        name="openai_usage_by_caller_time",
    )
    await _create_index(
        openai_usage,
        [("api_key_id", 1), ("timestamp", -1)],
        name="openai_usage_by_api_key_time",
    )

    # Usage of a user's keys in one period (GET /users/api-keys/usage).
    await _create_index(
        get_collection("api_key_usage"),
        [("user_id", 1), ("timestamp", -1)],
        name="api_key_usage_by_user_time",
    )

    # One row per model call (src/services/llm_usage.py): cost per user, per
    # purpose, per model and per API key over time; rows of one message.
    await _create_index(
        llm_usage,
        [("user_id", 1), ("timestamp", -1)],
        name="llm_usage_by_user_time",
    )
    await _create_index(
        llm_usage,
        [("purpose", 1), ("timestamp", -1)],
        name="llm_usage_by_purpose_time",
    )
    await _create_index(
        llm_usage,
        [("response.model", 1), ("timestamp", -1)],
        name="llm_usage_by_model_time",
    )
    await _create_index(
        llm_usage,
        [("api_key_id", 1), ("timestamp", -1)],
        name="llm_usage_by_api_key_time",
    )
    await _create_index(
        llm_usage,
        [("message_id", 1)],
        name="llm_usage_by_message",
    )

    await _create_index(
        api_keys,
        [("key_hash", 1)],
        name="api_keys_key_hash",
        unique=True,
    )
    await _create_index(
        api_keys,
        [("user_id", 1)],
        name="api_keys_user_id",
    )
    # List sorted by recency, and the revoke cascade's own-keys load.
    await _create_index(
        api_keys,
        [("user_id", 1), ("timestamp", -1)],
        name="api_keys_user_time",
    )
    # The revoke cascade's BFS walks created_by_key_id; the throttle and list
    # parent-resolution queries are filtered by user_id already covered above.
    await _create_index(
        api_keys,
        [("user_id", 1), ("created_by_key_id", 1)],
        name="api_keys_user_parent",
    )

    # Artifacts: per-user listing sorted by recency, and the conversation_id filter
    # used by GET /artifacts.
    await _create_index(
        artifacts,
        [("user_id", 1), ("timestamp", -1)],
        name="artifacts_by_user_time",
    )
    await _create_index(
        artifacts,
        [("user_id", 1), ("conversation_id", 1)],
        name="artifacts_by_user_conversation",
    )

    # Bug reports: the per-user rolling hour count behind the rate limit.
    await _create_index(
        bug_reports,
        [("user_id", 1), ("timestamp", -1)],
        name="bug_reports_by_user_time",
    )

    await ensure_custom_model_unique_index(user_custom_models)
    await _create_index(
        user_custom_models,
        [("user_id", 1), ("created_at", -1)],
        name="user_custom_models_user_created_at",
    )

    await _create_index(
        catalog_platform_models,
        [("catalog_id", 1)],
        name="catalog_platform_models_catalog_id",
        unique=True,
    )
    # One row per plan: concurrent workers seeding an empty collection collide here.
    await _create_index(
        get_collection("plans"), [("plan_id", 1)], name="plans_plan_id", unique=True
    )
    # One spend document per user and period: two workers opening the same new
    # period collide here, and the loser retries onto the winner's document.
    await _create_index(
        get_collection("usage_periods"),
        [("user_id", 1), ("period_start", 1)],
        name="usage_periods_user_period",
        unique=True,
    )
    await _create_index(
        catalog_platform_models,
        [("enabled", 1), ("sort_order", 1)],
        name="catalog_platform_models_enabled_sort",
    )

    await _create_index(
        catalog_providers,
        [("catalog_id", 1)],
        name="catalog_providers_catalog_id",
        unique=True,
    )
    await _create_index(
        catalog_providers,
        [("enabled", 1), ("sort_order", 1)],
        name="catalog_providers_enabled_sort",
    )
    await _create_index(
        model_context_windows,
        [("base_url", 1), ("model_name", 1)],
        name="model_context_windows_endpoint_model",
        unique=True,
    )

    # Identity provider accounts. The unique compound index is not an
    # optimisation: it is what decides the winner when two requests for the same
    # brand-new user arrive at two workers at once, so neither ends up creating a
    # second EVE account for the same person.
    await _create_index(
        external_identities,
        [("issuer", 1), ("subject", 1)],
        name="external_identities_issuer_subject",
        unique=True,
    )
    await _create_index(
        external_identities,
        [("user_id", 1)],
        name="external_identities_user_id",
    )

    # Deliberately NOT unique. Legacy rows may already hold duplicate addresses,
    # and a unique build against a collection that has them fails outright, on
    # production, at startup. src/commands/report_duplicate_emails.py reports
    # what is there; the index tightens once that report comes back clean.
    await _create_index(
        users,
        [("email", 1)],
        name="users_email",
    )

    # Read on every provisioning to count the seats already taken, so it wants
    # an index even though the collection is small today.
    await _create_index(
        users,
        [("approval_status", 1)],
        name="users_approval_status",
    )

    # History search loads one conversation ordered by time. Without this,
    # that read scans the whole messages collection. Not a text index:
    # DocumentDB allows one text index per collection and cannot combine it
    # with conversation_id.
    await _create_index(
        messages,
        [("conversation_id", 1), ("timestamp", 1)],
        name="messages_conversation_timestamp",
    )
    # Artifact erasure (src/services/artifact_cleanup.py) finds the messages
    # that show a file, as a tool output or as an attached upload, and pulls
    # the reference. Multikey; without them every lookup scans messages.
    await _create_index(
        messages,
        [("artifact_ids", 1)],
        name="messages_artifact_ids",
    )
    await _create_index(
        messages,
        [("attachments.image_id", 1)],
        name="messages_attachments_image_id",
    )

    # Model health history (src/services/model_health.py): the back office
    # reads one model over a time range; rows expire after the retention.
    model_health_checks = get_collection("model_health_checks")
    await _create_index(
        model_health_checks,
        [("llm_type", 1), ("timestamp", 1)],
        name="model_health_checks_type_timestamp",
    )
    await ensure_ttl_index(
        model_health_checks,
        "timestamp",
        MODEL_HEALTH_TTL_INDEX,
        MODEL_HEALTH_RETENTION_DAYS * 24 * 3600,
    )

    logger.info(
        "MongoDB indexes ensured for MCP proxy features, API keys, artifacts, "
        "custom models, external identities, and messages"
    )
