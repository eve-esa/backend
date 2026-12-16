from datetime import datetime, timedelta, timezone

import httpx
import pytest
from pymongo.errors import DuplicateKeyError

from src.core.llm_health import EndpointHealth
from src.core.llm_manager import LLMManager
from src.services import model_health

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
    model_health._status.clear()
    yield
    model_health._status.clear()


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
    now = datetime.now(timezone.utc)
    _down("eve_jsc", at=now)
    _down("jsc_large", at=now)

    models = {m.id: m for m in await provider_catalog.list_platform_models()}
    # The default answers through the rest of its chain, so it stays.
    assert models["eve"].available and models["eve"].llm_type == "eve_jsc"
    assert not models["large"].available
