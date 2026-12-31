from datetime import datetime, timedelta, timezone

import httpx
import pytest
from pymongo.errors import DuplicateKeyError, OperationFailure

from src.core.llm_health import EndpointHealth
from src.core.llm_manager import LLMManager
from src.services import model_health
from src.utils import jsc_reranker
from tests.test_llm_health import _Clock, _FakeRedis

pytestmark = pytest.mark.no_db

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _config(monkeypatch):
    monkeypatch.setattr("src.config.FEATURE_MODEL_HEALTH", True)
    monkeypatch.setattr("src.config.EVE_JSC_BASE_URL", "https://jsc.example/v1")
    monkeypatch.setattr("src.config.EVE_JSC_API_KEY", "user-key")
    monkeypatch.setattr("src.config.EVE_JSC_MODEL_NAME", "alias-eve")
    monkeypatch.setattr("src.config.JSC_LARGE_MODEL_NAME", "alias-mistral-large")
    monkeypatch.setattr("src.config.MODEL_HEALTH_INTERVAL_S", 900)
    monkeypatch.setattr("src.config.JSC_EMBEDDING_API_KEY", "")
    monkeypatch.setattr("src.config.JSC_RERANKER_API_KEY", "")
    model_health._status.clear()
    jsc_reranker.reset_backoff()
    yield
    model_health._status.clear()
    jsc_reranker.reset_backoff()


def _retrieval_models(monkeypatch):
    monkeypatch.setattr("src.config.JSC_EMBEDDING_API_KEY", "embed-key")
    monkeypatch.setattr("src.config.JSC_EMBEDDING_MODEL_NAME", "alias-qwen3-4b-embeddings")
    monkeypatch.setattr("src.config.JSC_RERANKER_API_KEY", "rerank-key")
    monkeypatch.setattr("src.config.JSC_RERANKER_MODEL_NAME", "alias-qwen3-4b-reranking")


def _mock_http(monkeypatch, handler):
    original = httpx.AsyncClient

    def fake_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return original(*args, **kwargs)

    monkeypatch.setattr("src.services.model_health.httpx.AsyncClient", fake_client)


def _down(llm_type="eve_jsc", at=NOW):
    model_health._remember(llm_type, "alias-eve", False, at, "HTTP 503")


async def test_probe_uses_the_normal_key_and_skips_unlisted_models(monkeypatch):
    pinged = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer user-key"
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "alias-eve"}]})
        pinged.append(request.content.decode())
        return httpx.Response(200, json={"choices": [{}]})

    _mock_http(monkeypatch, handler)
    rows = {row["llm_type"]: row for row in await model_health.probe_models()}

    assert rows["eve_jsc"]["ok"]
    assert not rows["jsc_large"]["ok"]
    assert "not listed" in rows["jsc_large"]["error"]
    assert len(pinged) == 1 and '"max_tokens":1' in pinged[0].replace(" ", "")


async def test_a_429_gives_no_verdict_and_opens_the_breaker_window(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(500)
        return httpx.Response(429, headers={"Retry-After": "120"})

    _mock_http(monkeypatch, handler)
    health = EndpointHealth(120)
    assert await model_health.probe_models(health) == []
    assert health.is_rate_limited("eve_jsc")


async def test_a_model_in_a_rate_limit_window_is_not_probed(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "alias-eve"}]})
        return httpx.Response(200, json={})

    _mock_http(monkeypatch, handler)
    monkeypatch.setattr("src.config.JSC_LARGE_MODEL_NAME", "")
    health = EndpointHealth(120)
    health.record_rate_limit("eve_jsc", "60")
    assert await model_health.probe_models(health) == []
    assert calls == ["/v1/models"]


async def test_a_5xx_is_down(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "alias-eve"}]})
        return httpx.Response(503, text="busy")

    _mock_http(monkeypatch, handler)
    monkeypatch.setattr("src.config.JSC_LARGE_MODEL_NAME", "")
    (row,) = await model_health.probe_models()
    assert not row["ok"] and row["status_code"] == 503


def test_down_lasts_until_the_status_is_stale(monkeypatch):
    _down(at=NOW)
    assert model_health.is_down("eve_jsc", now=NOW + timedelta(minutes=14))
    assert model_health.is_down("eve_jsc", now=NOW + timedelta(minutes=35))
    assert not model_health.is_down("eve_jsc", now=NOW + timedelta(minutes=36))
    assert not model_health.is_down("jsc_large", now=NOW)


def test_flag_off_never_reports_down(monkeypatch):
    _down(at=datetime.now(timezone.utc))
    monkeypatch.setattr("src.config.FEATURE_MODEL_HEALTH", False)
    assert not model_health.is_down("eve_jsc")


def _chain_manager(monkeypatch, configured):
    monkeypatch.setattr("src.core.llm_manager.EVE_ENDPOINT_ORDER", "eve_jsc,main,fallback")
    manager = LLMManager.__new__(LLMManager)
    manager._health = EndpointHealth(120)
    monkeypatch.setattr(manager, "_is_configured", lambda name: name in configured)
    return manager


def test_a_down_model_leaves_the_chain(monkeypatch):
    manager = _chain_manager(monkeypatch, {"eve_jsc", "main", "fallback"})
    _down(at=datetime.now(timezone.utc))
    assert manager.resolve_chain(None) == ["main", "fallback"]
    assert manager.resolve_chain("eve_jsc") == ["fallback"]


def test_a_down_model_stays_when_nothing_else_answers(monkeypatch):
    manager = _chain_manager(monkeypatch, {"eve_jsc"})
    _down(at=datetime.now(timezone.utc))
    assert manager.resolve_chain(None) == ["eve_jsc"]


class _Lease:
    def __init__(self):
        self.doc = None

    async def find_one_and_update(self, flt, update, upsert, return_document):
        now = flt["until"]["$lte"]
        if self.doc is not None and self.doc["until"] > now:
            raise DuplicateKeyError("held")
        self.doc = {"_id": flt["_id"], **update["$set"]}
        return self.doc


async def test_one_probe_per_interval_across_workers(monkeypatch):
    lease = _Lease()
    db = {model_health.LEASE_COLLECTION: lease}
    assert await model_health.claim_probe(db, now=NOW)
    monkeypatch.setattr(model_health, "_worker_id", "other-worker")
    assert not await model_health.claim_probe(db, now=NOW + timedelta(minutes=1))
    assert not await model_health.claim_probe(db, now=NOW + timedelta(minutes=14))
    assert await model_health.claim_probe(db, now=NOW + timedelta(minutes=15))


def test_a_status_about_another_model_name_is_ignored(monkeypatch):
    _down(at=datetime.now(timezone.utc))
    monkeypatch.setattr("src.config.EVE_JSC_MODEL_NAME", "alias-eve-v2")
    assert not model_health.is_down("eve_jsc")


def test_a_down_explicit_request_is_reported_for_the_fallback_frame(monkeypatch):
    manager = _chain_manager(monkeypatch, {"eve_jsc", "main", "fallback"})
    _down(at=datetime.now(timezone.utc))
    assert manager.open_circuits("eve_jsc", ["fallback"]) == ["eve_jsc"]
    assert manager.open_circuits(None, ["main", "fallback"]) == ["eve_jsc"]


def test_a_down_model_that_still_answers_is_not_reported(monkeypatch):
    manager = _chain_manager(monkeypatch, {"eve_jsc"})
    _down(at=datetime.now(timezone.utc))
    chain = manager.resolve_chain("eve_jsc")
    assert chain == ["eve_jsc"]
    assert manager.open_circuits("eve_jsc", chain) == []


async def test_a_down_explicit_request_sends_the_model_fallback_frame(monkeypatch):
    import json

    from src.schemas.generation_request import GenerationRequest
    from src.services.agents.core import runner as runner_module

    manager = _chain_manager(monkeypatch, {"eve_jsc", "main", "fallback"})
    monkeypatch.setattr(manager, "_get_fallback_llm", lambda: "fallback-client")
    monkeypatch.setattr(
        manager, "_get_eve_jsc_llm", lambda: pytest.fail("DOWN model client built")
    )
    monkeypatch.setattr(runner_module, "get_shared_llm_manager", lambda: manager)
    _down(at=datetime.now(timezone.utc))

    llm, meta = await runner_module._resolve_agentic_llm_client(
        GenerationRequest(query="q", llm_type="eve_jsc"), user_id="u1"
    )

    assert llm == "fallback-client"
    frame = runner_module._endpoint_switch_frame(meta["endpoint"])
    assert frame is not None
    assert json.loads(frame.removeprefix("data: ")) == {
        "type": "model_fallback",
        "from": "eve_jsc",
        "to": "fallback",
        "reason": "circuit_open",
    }


class _Collection:
    def __init__(self):
        self.docs = {}
        self.rows = []

    async def insert_many(self, rows):
        self.rows.extend(rows)

    async def update_one(self, flt, update, upsert=False):
        doc = self.docs.setdefault(flt["_id"], {"_id": flt["_id"]})
        doc.update(update["$set"])

    def find(self, flt):
        docs = list(self.docs.values())

        async def iterate():
            for doc in docs:
                yield dict(doc)

        return iterate()


class _Db(dict):
    def __init__(self):
        super().__init__(
            {
                model_health.LEASE_COLLECTION: _Lease(),
                model_health.CHECKS_COLLECTION: _Collection(),
                model_health.STATUS_COLLECTION: _Collection(),
            }
        )


async def test_a_probe_reaches_a_second_worker_through_the_database(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "alias-eve"}, {"id": "alias-mistral-large"}]}
            )
        if b"alias-eve" in request.content and b"large" not in request.content:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"choices": [{}]})

    _mock_http(monkeypatch, handler)
    db = _Db()

    monkeypatch.setattr(model_health, "_worker_id", "worker-a")
    await model_health.tick(db)
    assert model_health.is_down("eve_jsc") and not model_health.is_down("jsc_large")
    status = db[model_health.STATUS_COLLECTION].docs
    assert "last_ok_at" in status["jsc_large"] and "last_ok_at" not in status["eve_jsc"]
    assert len(db[model_health.CHECKS_COLLECTION].rows) == 2

    # Another worker: nothing in memory, the lease held, so it only reads.
    model_health._status.clear()
    monkeypatch.setattr(model_health, "_worker_id", "worker-b")
    probes = len(calls)
    await model_health.tick(db)
    assert len(calls) == probes
    assert model_health.is_down("eve_jsc") and not model_health.is_down("jsc_large")
    assert model_health.status_snapshot()["eve_jsc"].error == "HTTP 503"

    # A status deleted from the database stops keeping the model out.
    del db[model_health.STATUS_COLLECTION].docs["eve_jsc"]
    await model_health.tick(db)
    assert not model_health.is_down("eve_jsc")


async def test_every_stored_probe_writes_one_log_line(caplog):
    caplog.set_level("INFO", logger="src.services.model_health")
    rows = [
        model_health._row("eve_jsc", "alias-eve", NOW, latency_ms=120, status_code=503, error="HTTP 503"),
        model_health._row("jsc_large", "alias-mistral-large", NOW, ok=True, latency_ms=80, status_code=200),
    ]
    await model_health.store(_Db(), rows)

    lines = {
        getattr(r, "eve.model"): r
        for r in caplog.records
        if r.getMessage().startswith("model_health.probe ")
    }
    assert set(lines) == {"eve_jsc", "jsc_large"}
    down, up = lines["eve_jsc"], lines["jsc_large"]
    assert getattr(down, "eve.model_name") == "alias-eve"
    assert getattr(down, "eve.model_health.ok") is False
    assert getattr(down, "eve.model_health.latency_ms") == 120
    assert getattr(down, "http.response.status_code") == 503
    assert getattr(down, "eve.model_health.error") == "HTTP 503"
    assert getattr(up, "eve.model_health.ok") is True
    assert not hasattr(up, "eve.model_health.error")


async def test_retrieval_models_are_logged_but_never_stored(monkeypatch, caplog):
    caplog.set_level("INFO", logger="src.services.model_health")
    _retrieval_models(monkeypatch)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen[request.url.path] = request
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "alias-eve"}, {"id": "alias-mistral-large"}]}
            )
        if request.url.path == "/v1/embeddings":
            return httpx.Response(200, json={"data": [{"embedding": [0.1]}]})
        if request.url.path == "/v1/rerank":
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"choices": [{}]})

    _mock_http(monkeypatch, handler)
    db = _Db()
    await model_health.tick(db, EndpointHealth(120))

    assert set(db[model_health.STATUS_COLLECTION].docs) == {"eve_jsc", "jsc_large"}
    assert len(db[model_health.CHECKS_COLLECTION].rows) == 2
    assert set(model_health.status_snapshot()) == {"eve_jsc", "jsc_large"}
    assert seen["/v1/embeddings"].headers["authorization"] == "Bearer embed-key"
    assert seen["/v1/rerank"].headers["authorization"] == "Bearer rerank-key"
    assert b'"documents"' in seen["/v1/rerank"].content

    lines = {
        getattr(r, "eve.model"): r
        for r in caplog.records
        if r.getMessage().startswith("model_health.probe ")
    }
    assert set(lines) == {"eve_jsc", "jsc_large", "jsc_embedding", "jsc_reranker"}
    assert getattr(lines["jsc_embedding"], "eve.model_health.ok") is True
    assert getattr(lines["jsc_reranker"], "eve.model_health.ok") is False
    assert getattr(lines["jsc_reranker"], "http.response.status_code") == 503


def _chat_rows(*status_codes):
    return [
        model_health._row(llm_type, "alias", NOW, ok=code == 200, status_code=code)
        for llm_type, code in zip(("eve_jsc", "jsc_large"), status_codes)
    ]

def _answers(monkeypatch, **by_endpoint):
    """Answer /embeddings and /rerank with the given responses; returns the calls made."""
    calls = []
    good = {
        "embeddings": httpx.Response(200, json={"data": [{"embedding": [0.1]}]}),
        "rerank": httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.5}]}),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        endpoint = request.url.path.rsplit("/", 1)[1]
        calls.append(endpoint)
        return {**good, **by_endpoint}[endpoint]

    _mock_http(monkeypatch, handler)
    return calls

async def test_retrieval_probes_wait_for_a_rate_limit_window(monkeypatch):
    _retrieval_models(monkeypatch)
    calls = _answers(monkeypatch)
    health = EndpointHealth(120)
    health.record_rate_limit("jsc_large", "60")
    assert await model_health.probe_reported(health, _chat_rows(200, 200)) == []

    jsc_reranker.note_rate_limited("20")
    assert await model_health.probe_reported(EndpointHealth(120), _chat_rows(200, 200)) == []
    assert calls == []

@pytest.mark.parametrize(
    "rows",
    [
        [],
        _chat_rows(200),  # the other chat probe was refused or throttled
        _chat_rows(None, None),  # no HTTP answer: nothing known about the key
    ],
)
async def test_retrieval_probes_need_the_chat_probes_to_clear_the_key(monkeypatch, rows):
    _retrieval_models(monkeypatch)
    calls = _answers(monkeypatch)
    assert await model_health.probe_reported(EndpointHealth(120), rows) == []
    assert calls == []

async def test_a_down_chat_model_does_not_stop_the_retrieval_probes(monkeypatch):
    _retrieval_models(monkeypatch)
    calls = _answers(monkeypatch)
    rows = await model_health.probe_reported(EndpointHealth(120), _chat_rows(503, None))
    assert [row["ok"] for row in rows] == [True, True]
    assert calls == ["embeddings", "rerank"]

async def test_retrieval_probes_need_a_breaker_to_remember_a_throttle(monkeypatch):
    _retrieval_models(monkeypatch)
    calls = _answers(monkeypatch)
    assert await model_health.probe_reported(None, _chat_rows(200, 200)) == []
    assert calls == []

@pytest.mark.parametrize(
    "throttle",
    [
        httpx.Response(429, headers={"Retry-After": "20"}),
        httpx.Response(200, text="slow down", headers={"content-type": "text/plain"}),
    ],
)
async def test_a_throttled_embedder_ends_the_round_for_every_worker(monkeypatch, throttle):
    _retrieval_models(monkeypatch)
    calls = _answers(monkeypatch, embeddings=throttle)
    clock = _Clock()
    store = _FakeRedis(clock)
    first = EndpointHealth(120, clock=clock, wall_clock=clock, redis_client=store)
    assert await model_health.probe_reported(first, _chat_rows(200, 200)) == []
    assert calls == ["embeddings"]

    other_worker = EndpointHealth(120, clock=clock, wall_clock=clock, redis_client=store)
    assert await model_health.probe_reported(other_worker, _chat_rows(200, 200)) == []
    assert calls == ["embeddings"]
    # Report only: the chat models stay available.
    assert not other_worker.is_open("eve_jsc")

async def test_an_answer_after_the_window_closes_it(monkeypatch):
    _retrieval_models(monkeypatch)
    _answers(monkeypatch)
    now = [1000.0]
    health = EndpointHealth(120, clock=lambda: now[0], wall_clock=lambda: now[0])
    health.record_rate_limit("jsc_embedding", "60")
    now[0] += 61
    rows = await model_health.probe_reported(health, _chat_rows(200, 200))
    assert [row["llm_type"] for row in rows] == ["jsc_embedding", "jsc_reranker"]
    assert "jsc_embedding" not in health.snapshot()

async def test_a_429_from_the_reranker_opens_its_backoff(monkeypatch):
    _retrieval_models(monkeypatch)
    monkeypatch.setattr("src.config.JSC_EMBEDDING_API_KEY", "")
    _answers(monkeypatch, rerank=httpx.Response(429, headers={"Retry-After": "20"}))
    health = EndpointHealth(120)
    assert await model_health.probe_reported(health, _chat_rows(200, 200)) == []
    assert jsc_reranker.backoff_remaining() > 0
    assert health.is_rate_limited("jsc_reranker")

@pytest.mark.parametrize(
    "answers",
    [
        {"embeddings": httpx.Response(200, json={"results": []})},
        {"embeddings": httpx.Response(200, json={"data": []})},
        {"rerank": httpx.Response(200, json={"results": [{"index": 0}]})},
    ],
)
async def test_a_retrieval_answer_the_client_cannot_read_is_down(monkeypatch, answers):
    _retrieval_models(monkeypatch)
    _answers(monkeypatch, **answers)
    rows = await model_health.probe_reported(EndpointHealth(120), _chat_rows(200, 200))
    (down,) = [row for row in rows if not row["ok"]]
    assert down["llm_type"] == ("jsc_embedding" if "embeddings" in answers else "jsc_reranker")
    assert down["error"] == "unexpected response shape"

async def test_a_probe_without_a_status_code_omits_it(caplog):
    caplog.set_level("INFO", logger="src.services.model_health")
    row = model_health._row("eve_jsc", "alias-eve", NOW, latency_ms=5000, error="ConnectTimeout")
    await model_health.store(_Db(), [row])
    (line,) = [r for r in caplog.records if r.getMessage().startswith("model_health.probe ")]
    assert not hasattr(line, "http.response.status_code")


class _IndexedCollection:
    name = "model_health_checks"

    def __init__(self, create_errors=(), coll_mod_error=None):
        self.create_errors = list(create_errors)
        self.coll_mod_error = coll_mod_error
        self.calls = []
        collection = self

        class _Database:
            async def command(self, *args, **kwargs):
                collection.calls.append(("collMod", args, kwargs))
                if collection.coll_mod_error is not None:
                    raise collection.coll_mod_error

        self.database = _Database()

    async def create_index(self, keys, **kwargs):
        self.calls.append(("create_index", kwargs["expireAfterSeconds"]))
        if self.create_errors:
            raise self.create_errors.pop(0)

    async def drop_index(self, name):
        self.calls.append(("drop_index", name))


def _conflict():
    return OperationFailure("Index already exists with different options", code=85)


async def test_a_changed_ttl_is_updated_in_place():
    from src.database.indexes import ensure_ttl_index

    collection = _IndexedCollection(create_errors=[_conflict()])
    await ensure_ttl_index(collection, "timestamp", "model_health_checks_ttl", 86400)
    assert collection.calls[-1] == (
        "collMod",
        ("collMod", "model_health_checks"),
        {"index": {"name": "model_health_checks_ttl", "expireAfterSeconds": 86400}},
    )


async def test_a_changed_ttl_is_rebuilt_when_coll_mod_is_refused():
    from src.database.indexes import ensure_ttl_index

    collection = _IndexedCollection(
        create_errors=[_conflict()],
        coll_mod_error=OperationFailure("not supported", code=303),
    )
    await ensure_ttl_index(collection, "timestamp", "model_health_checks_ttl", 86400)
    assert [call[0] for call in collection.calls] == [
        "create_index",
        "collMod",
        "drop_index",
        "create_index",
    ]


async def test_a_ttl_that_cannot_change_never_stops_startup():
    from src.database.indexes import ensure_ttl_index

    collection = _IndexedCollection(
        create_errors=[_conflict(), OperationFailure("still conflicting", code=85)],
        coll_mod_error=OperationFailure("not supported", code=303),
    )
    await ensure_ttl_index(collection, "timestamp", "model_health_checks_ttl", 86400)
    assert [call[0] for call in collection.calls][-1] == "create_index"


async def test_platform_models_mark_only_jsc_only_entries(monkeypatch):
    from src.services import provider_catalog
    from src.services.provider_catalog import CatalogPlatformModel, LoadedCatalog

    catalog = LoadedCatalog(
        platform=(
            CatalogPlatformModel(id="eve", llm_type="main", display_name="EVE-Instruct"),
            CatalogPlatformModel(
                id="large", llm_type="jsc_large", display_name="Mistral Large"
            ),
        ),
        providers=(),
    )

    async def load():
        return catalog

    monkeypatch.setattr(provider_catalog, "_load_catalog", load)
    monkeypatch.setattr(provider_catalog, "_transparent_jsc_default", lambda: True)
    monkeypatch.setattr(provider_catalog, "_should_inject_jsc", lambda _: False)
    monkeypatch.setattr(provider_catalog, "_configured_platform_rows", lambda rows: rows)
    configured = {"eve_jsc", "jsc_large", "main", "fallback"}
    manager = _chain_manager(monkeypatch, configured)
    monkeypatch.setattr(
        "src.services.generate_answer.get_shared_llm_manager", lambda: manager
    )
    now = datetime.now(timezone.utc)
    _down("eve_jsc", at=now)
    model_health._remember("jsc_large", "alias-mistral-large", False, now, "HTTP 503")

    models = {m.id: m for m in await provider_catalog.list_platform_models()}
    # The default answers through the rest of its chain, so it stays.
    assert models["eve"].available and models["eve"].llm_type == "eve_jsc"
    assert not models["large"].available

    # Without a fallback the chain keeps a DOWN model, and it still answers.
    configured.discard("fallback")
    models = {m.id: m for m in await provider_catalog.list_platform_models()}
    assert models["large"].available


async def test_listing_models_survives_a_broken_manager(monkeypatch):
    from src.services import provider_catalog

    def broken():
        raise RuntimeError("no manager")

    monkeypatch.setattr("src.services.generate_answer.get_shared_llm_manager", broken)
    model_health._remember(
        "jsc_large", "alias-mistral-large", False, datetime.now(timezone.utc), "x"
    )
    assert provider_catalog._skipped_as_down("jsc_large") is False


class _Wall:
    """A wall clock the test moves by hand."""

    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _health_after_a_window(wall: _Wall) -> EndpointHealth:
    """A breaker whose 60 s rate limit window on eve_jsc has just ended."""
    health = EndpointHealth(120, wall_clock=wall)
    health.record_rate_limit("eve_jsc", "60")
    wall.now += 61
    return health


def _only_eve(monkeypatch):
    monkeypatch.setattr("src.config.JSC_LARGE_MODEL_NAME", "")


async def test_after_a_window_the_ping_is_the_one_probe_and_closes_it(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "alias-eve"}]})
        return httpx.Response(200, json={"choices": [{}]})

    _mock_http(monkeypatch, handler)
    _only_eve(monkeypatch)
    wall = _Wall()
    health = _health_after_a_window(wall)

    (row,) = await model_health.probe_models(health)

    assert row["ok"]
    # The window is closed: the next request is an ordinary one, not a probe.
    assert not health.admit("eve_jsc").probe


async def test_no_ping_while_another_request_holds_the_probe_lease(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "alias-eve"}]})
        return httpx.Response(200, json={"choices": [{}]})

    _mock_http(monkeypatch, handler)
    _only_eve(monkeypatch)
    wall = _Wall()
    health = _health_after_a_window(wall)
    # A user request took the one probe after the window.
    assert health.admit("eve_jsc").probe

    assert await model_health.probe_models(health) == []
    assert calls == ["/v1/models"]


async def test_an_unlisted_model_gives_the_probe_lease_back(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": []})

    _mock_http(monkeypatch, handler)
    _only_eve(monkeypatch)
    wall = _Wall()
    health = _health_after_a_window(wall)

    (row,) = await model_health.probe_models(health)

    assert not row["ok"] and "not listed" in row["error"]
    # Nothing was sent, so the lease is free: the next request may probe now.
    assert health.admit("eve_jsc").probe


async def test_a_throttling_answer_gives_no_verdict_and_keeps_the_window(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "alias-eve"}]})
        return httpx.Response(
            200, text="Too many requests", headers={"content-type": "text/plain"}
        )

    _mock_http(monkeypatch, handler)
    _only_eve(monkeypatch)
    wall = _Wall()
    health = _health_after_a_window(wall)

    assert await model_health.probe_models(health) == []
    # Not closed: the lease this ping took is still held.
    with pytest.raises(model_health.EndpointRateLimited):
        health.admit("eve_jsc")


async def test_a_json_error_body_is_down(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "alias-eve"}]})
        return httpx.Response(200, json={"error": {"message": "model not loaded"}})

    _mock_http(monkeypatch, handler)
    _only_eve(monkeypatch)
    (row,) = await model_health.probe_models(EndpointHealth(120))
    assert not row["ok"] and row["status_code"] == 200
