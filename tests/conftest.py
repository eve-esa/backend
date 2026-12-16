# tests/conftest.py
import os
import sys
import warnings

# Silence import-time noise from third-party deps before they're loaded
# (pytest's ini filterwarnings only applies post-collection, so these wouldn't
# otherwise be suppressed for imports triggered by ``from server import app``).
warnings.filterwarnings(
    "ignore",
    message=r".*datetime\.datetime\.utcnow\(\).*",
    category=DeprecationWarning,
)

# langchain_core installs its own warning filters at import time that take
# precedence over generic ``Warning`` filters, so we import the exact
# category and silence it explicitly. Done before any langgraph import so the
# ``allowed_objects`` PendingDeprecationWarning never surfaces.
try:
    from langchain_core._api.deprecation import LangChainPendingDeprecationWarning
    warnings.simplefilter("ignore", LangChainPendingDeprecationWarning)
except Exception:  # pragma: no cover - defensive: langchain may move the class
    pass

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient


# Telemetry export settings of the host process (a dev container recreated with
# an OTLP endpoint, a developer .env) must not reach the suite: with an
# endpoint set, server.app becomes the OpenTelemetryMiddleware wrapper and
# spans and log records go to a live collector. Tests that need telemetry turn
# it on themselves with in-memory exporters. Stripped before and after
# src.config, because its load_dotenv(override=True) can put them back.
_TELEMETRY_ENV_PREFIXES = ("OTEL_", "EVE_OTEL_", "TRACELOOP_")


def _strip_telemetry_env() -> None:
    for key in list(os.environ):
        if key.startswith(_TELEMETRY_ENV_PREFIXES):
            del os.environ[key]


_strip_telemetry_env()
from src import config as _config  # noqa: E402  (runs load_dotenv)

_strip_telemetry_env()
# Thumbs must not become scores in a live Langfuse; the score tests switch
# this on with monkeypatch.
_config.FEATURE_LANGFUSE_SCORES = False

from server import app  # noqa: E402

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.database.mongo import async_mongo_manager
from src.database.indexes import ensure_indexes
from src.database.models.external_identity import ExternalIdentity
from src.services.identity import clear_identity_cache
from src.services.oidc import clear_oidc_caches
from src.services.provider_catalog import (
    clear_provider_catalog_cache_for_tests,
    ensure_provider_catalog_seeded,
)
from tests.utils.utils import TEST_SUBJECT_PREFIX


def _resolve_test_mongo_uri() -> str:
    """Pick the best Mongo URI to use for tests.

    Resolution order:
    1. ``TEST_MONGO_URI`` — explicit override for tests.
    2. ``MONGO_URI`` — generic override (legacy).
    3. Per-host env (``MONGO_HOST`` / ``MONGO_USERNAME`` / ``MONGO_PASSWORD`` /
       ``MONGO_PORT``) targeting a dedicated ``eve_backend_test`` database — this
       keeps tests isolated from the prod ``MONGO_DATABASE`` collection.
    4. ``mongodb://localhost:27017/eve_backend_test`` as a last-resort default.
    """

    for env_key in ("TEST_MONGO_URI", "MONGO_URI"):
        value = os.getenv(env_key)
        if value:
            return value

    host = os.getenv("MONGO_HOST", "").strip()
    if host:
        user = os.getenv("MONGO_USERNAME", "").strip()
        password = os.getenv("MONGO_PASSWORD", "").strip()
        port = os.getenv("MONGO_PORT", "27017").strip() or "27017"
        auth = f"{user}:{password}@" if user else ""
        auth_source_qs = "?authSource=admin" if user else ""
        return f"mongodb://{auth}{host}:{port}/eve_backend_test{auth_source_qs}"

    return "mongodb://localhost:27017/eve_backend_test"


@pytest_asyncio.fixture(autouse=True)
async def _db_connection(request):
    """Connect to MongoDB before each test and close afterwards.

    The connection string is resolved via :func:`_resolve_test_mongo_uri`, which
    prefers explicit overrides and otherwise reuses the same host/credentials
    as the running app but always targets the dedicated ``eve_backend_test``
    database so test runs don't pollute production data.

    Tests marked ``no_db`` skip this fixture (pure unit tests with no Mongo I/O).
    """
    if request.node.get_closest_marker("no_db"):
        yield
        return

    connection_string = _resolve_test_mongo_uri()
    await async_mongo_manager.connect(connection_string)
    await ensure_indexes()
    await ensure_provider_catalog_seeded()
    clear_provider_catalog_cache_for_tests()

    try:
        yield
    finally:
        await async_mongo_manager.close()
        async_mongo_manager.database = None


@pytest_asyncio.fixture(autouse=True)
async def _reset_identity_state(request, _db_connection):
    """Start every test with cold identity caches, and leave no rows behind.

    Both caches are in-process and keyed on values tests reuse: a resolution
    cached by one test would otherwise answer for a user another test has since
    deleted, and a JWKS installed with a deliberately wrong key would leak into
    the next test as an unexplained 401.

    Declaring ``_db_connection`` makes the ordering explicit: this fixture is set
    up after the connection and torn down before it closes, so the delete below
    still has a database to talk to.
    """
    clear_identity_cache()
    clear_oidc_caches()
    try:
        yield
    finally:
        clear_identity_cache()
        clear_oidc_caches()
        if not request.node.get_closest_marker("no_db"):
            await ExternalIdentity.delete_many(
                {"subject": {"$regex": f"^{TEST_SUBJECT_PREFIX}"}}
            )


@pytest_asyncio.fixture
async def async_client():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


@pytest.fixture(autouse=True)
def artifact_cleanup_storage(monkeypatch):
    """Keep the conversation delete cascade off real S3.

    Every DELETE /conversations/{id} now lists the tool-result prefix. A test
    that wants to see the objects patches the same name with its own fake.
    """
    from tests.utils.fake_storage import FakeStorage

    monkeypatch.setattr(
        "src.services.artifact_cleanup.storage_service", FakeStorage()
    )


@pytest.fixture(autouse=True)
def _forget_user_keys():
    """A key one test saved must not be masked in the next one's logs."""
    from src.utils.redaction import clear_known_secrets_for_tests

    clear_known_secrets_for_tests()
    yield
    clear_known_secrets_for_tests()


@pytest.fixture(autouse=True)
def artifact_uploads_on(monkeypatch):
    """Open POST /artifacts for the suite: it defaults to off in src/config.py.

    The flag tests switch it off again with the same monkeypatch.
    """
    monkeypatch.setattr("src.config.FEATURE_ARTIFACT_UPLOADS", True)


@pytest.fixture(autouse=True)
def sandbox_store():
    """Give every test its own in-process sandbox map.

    CI sets ``REDIS_URL``. A test that starts a sandbox must not write the
    shared map, and must not see a sandbox a previous test left there.
    """
    from src.services.agents.core.sandbox_pool import (
        MemorySandboxStore,
        override_sandbox_store,
        reset_sandbox_store,
    )

    store = MemorySandboxStore()
    token = override_sandbox_store(store)
    try:
        yield store
    finally:
        reset_sandbox_store(token)


@pytest.fixture(autouse=True)
def _per_process_endpoint_breaker(monkeypatch):
    """Keep every LLMManager on its own breaker, test by test.

    CI and the compose stack set REDIS_URL, so a circuit one test opens would
    reach the next through the live Redis. Set per test, not once at import:
    tests/test_config.py reloads src.config, which re-reads the switch from the
    environment. The shared path is tested with a stub in test_llm_health.py.
    """
    import src.config

    monkeypatch.setattr(src.config, "ENDPOINT_BREAKER_SHARED", False)


@pytest.fixture(scope="session")
def genai_otel():
    """One provider and one OpenLLMetry instrumentation for the whole run.

    Production instruments once per worker. OpenLLMetry 0.62 does not survive
    uninstrument then instrument in one process: callbacks keep going to the
    first handler and its (by then shut down) provider. So every module that
    needs real LangChain and LangGraph spans shares this one and clears the
    exporter per test. Nothing global is registered: a test hands the provider
    to the context helpers through ``observability._state``.
    """
    from types import SimpleNamespace

    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from src import observability

    content_switch = os.environ.get("TRACELOOP_TRACE_CONTENT")
    exporter = InMemorySpanExporter()
    provider = observability.build_tracer_provider(exporter, batch=False)
    assert observability.instrument_genai(provider) is True
    # instrument_genai writes the content switch; the tests set their own.
    if content_switch is None:
        os.environ.pop("TRACELOOP_TRACE_CONTENT", None)
    else:
        os.environ["TRACELOOP_TRACE_CONTENT"] = content_switch
    try:
        yield SimpleNamespace(exporter=exporter, provider=provider)
    finally:
        observability.uninstrument_genai()
        provider.shutdown()
