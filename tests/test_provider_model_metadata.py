"""models.dev snapshot: refresh, reader, catalog sync, /models and the Claude window."""

import json
import logging
from types import SimpleNamespace

import pytest
import yaml

from src.commands import refresh_model_metadata as refresh_cmd
from src.commands.sync_provider_catalog import sync_provider_catalog
from src.core import model_limits
from src.database.models.catalog_provider import (
    CatalogProviderDoc,
    CatalogProviderModelEntry,
)
from src.database.models.model_context_window import ModelContextWindow
from src.services import provider_catalog
from src.services.provider_catalog import (
    clear_provider_catalog_cache_for_tests,
    ensure_provider_catalog_seeded,
    get_model_metadata,
)
from tests.test_model_limits import _MemoryCollection
from tests.utils.cleaner import cleanup_models
from tests.utils.utils import create_test_user_and_token

ANTHROPIC_URL = "https://api.anthropic.com/v1"

SNAPSHOT = {
    "source": "https://models.dev/api.json",
    "fetched_at": "2026-12-01T00:00:00Z",
    "providers": {
        "claude": {
            "claude-sonnet-5": {
                "display_name": "Claude Sonnet 5",
                "context_window": 1000000,
                "max_output_tokens": 128000,
                "input_cost_per_mtok": 2,
                "output_cost_per_mtok": 10,
                "reasoning": True,
                "tool_call": True,
                "vision": True,
            },
        },
        "openai": {
            "gpt-5.4": {
                "display_name": "GPT-5.4",
                "context_window": 1050000,
                "max_output_tokens": 128000,
                "input_cost_per_mtok": 2.5,
                "output_cost_per_mtok": 15,
                "reasoning": True,
                "tool_call": True,
                "vision": True,
            },
        },
    },
}


def _model(name, **extra):
    base = {
        "id": name,
        "name": name.upper(),
        "modalities": {"input": ["text"], "output": ["text"]},
        "limit": {"context": 200000, "output": 8000},
        "cost": {"input": 1, "output": 2},
        "reasoning": False,
        "tool_call": True,
    }
    base.update(extra)
    return base


MODELS_DEV = {
    "anthropic": {
        "id": "anthropic",
        "models": {
            "claude-z": _model(
                "claude-z", modalities={"input": ["text", "image"], "output": ["text"]}
            ),
            "claude-a": _model("claude-a", reasoning=True),
        },
    },
    "openai": {
        "id": "openai",
        "models": {
            "gpt-x": _model("gpt-x"),
            "text-embedding-3-small": _model("text-embedding-3-small", type="embedding"),
            "gpt-image-2": _model(
                "gpt-image-2",
                type="image",
                modalities={"input": ["text"], "output": ["image"]},
                limit={"context": 0},
            ),
        },
    },
    "mistral": {
        "id": "mistral",
        "models": {
            "mistral-small-latest": _model("mistral-small-latest"),
            "voxtral-mini-tts-latest": _model(
                "voxtral-mini-tts-latest",
                type="speech",
                modalities={"input": ["text"], "output": ["audio"]},
            ),
            "voxtral-mini-latest": _model(
                "voxtral-mini-latest",
                modalities={"input": ["audio"], "output": ["text"]},
            ),
        },
    },
    "deepseek": {"id": "deepseek", "models": {"deepseek-chat": _model("deepseek-chat")}},
}


@pytest.fixture
def snapshot_file(tmp_path, monkeypatch):
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(SNAPSHOT), encoding="utf-8")
    monkeypatch.setattr("src.config.PROVIDER_MODEL_METADATA_PATH", str(path))
    provider_catalog.clear_model_metadata_cache_for_tests()
    yield path
    provider_catalog.clear_model_metadata_cache_for_tests()


# Reader


@pytest.mark.no_db
def test_reader_returns_a_model_and_a_dated_id_falls_back(snapshot_file):
    entry = get_model_metadata("claude", "claude-sonnet-5")
    assert entry["context_window"] == 1000000
    assert entry["vision"] is True
    assert get_model_metadata("openai", "gpt-5.4-2026-03-05")["context_window"] == 1050000
    assert get_model_metadata("claude", "claude-unknown") is None
    assert get_model_metadata("nobody", "claude-sonnet-5") is None


@pytest.mark.no_db
def test_reader_returns_a_copy(snapshot_file):
    get_model_metadata("claude", "claude-sonnet-5")["context_window"] = 1
    assert get_model_metadata("claude", "claude-sonnet-5")["context_window"] == 1000000


@pytest.mark.no_db
@pytest.mark.parametrize("content", [None, "{not json", '{"providers": []}', "[]"])
def test_a_missing_or_broken_file_warns_once(tmp_path, monkeypatch, caplog, content):
    path = tmp_path / "metadata.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setattr("src.config.PROVIDER_MODEL_METADATA_PATH", str(path))
    provider_catalog.clear_model_metadata_cache_for_tests()
    try:
        with caplog.at_level(logging.WARNING, logger="src.services.provider_catalog"):
            assert get_model_metadata("claude", "claude-sonnet-5") is None
            assert get_model_metadata("openai", "gpt-5.4") is None
        warnings = [r for r in caplog.records if "metadata unreadable" in r.getMessage()]
        assert len(warnings) == 1
    finally:
        provider_catalog.clear_model_metadata_cache_for_tests()


# Refresh command


@pytest.mark.no_db
def test_refresh_keeps_chat_models_of_our_providers(tmp_path, monkeypatch):
    def no_network(*_args, **_kwargs):
        raise AssertionError("the test must not fetch models.dev")

    monkeypatch.setattr(refresh_cmd.httpx, "get", no_network)
    output = tmp_path / "out.json"
    refresh_cmd.refresh(output, raw=MODELS_DEV)

    text = output.read_text(encoding="utf-8")
    data = json.loads(text)
    assert set(data["providers"]) == {"claude", "openai", "mistral"}
    assert set(data["providers"]["claude"]) == {"claude-a", "claude-z"}
    assert set(data["providers"]["openai"]) == {"gpt-x"}
    assert set(data["providers"]["mistral"]) == {"mistral-small-latest"}
    assert data["source"] == refresh_cmd.SOURCE_URL
    assert data["fetched_at"].endswith("Z")
    assert data["providers"]["claude"]["claude-z"] == {
        "display_name": "CLAUDE-Z",
        "context_window": 200000,
        "max_output_tokens": 8000,
        "input_cost_per_mtok": 1,
        "output_cost_per_mtok": 2,
        "reasoning": False,
        "tool_call": True,
        "vision": True,
    }
    # Sorted keys: a monthly rerun diffs line by line.
    assert text == json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


@pytest.mark.no_db
def test_refresh_main_reports_a_failed_fetch(tmp_path, monkeypatch, capsys):
    import httpx

    def down(*_args, **_kwargs):
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(refresh_cmd.httpx, "get", down)
    output = tmp_path / "out.json"
    assert refresh_cmd.main(["--output", str(output)]) == 1
    assert not output.exists()
    assert "models.dev fetch failed" in capsys.readouterr().out


@pytest.mark.no_db
def test_committed_snapshot_covers_every_catalog_model():
    """Every YAML model has metadata, and its window matches the snapshot."""
    provider_catalog.clear_model_metadata_cache_for_tests()
    try:
        with open("provider_models.yaml", encoding="utf-8") as file:
            providers = yaml.safe_load(file)["providers"]
        for provider in providers:
            for model in provider["models"]:
                entry = get_model_metadata(provider["id"], model["model_name"])
                assert entry is not None, model["model_name"]
                assert model.get("context_window") == entry["context_window"]
    finally:
        provider_catalog.clear_model_metadata_cache_for_tests()


# Catalog sync


@pytest.fixture
async def stale_catalog(tmp_path):
    """A catalog as old envs have it: Claude label, no windows, extra rows."""
    await CatalogProviderDoc.delete_many({})
    await CatalogProviderDoc(
        catalog_id="claude",
        display_name="Claude",
        base_url=ANTHROPIC_URL,
        sort_order=1,
        models=[
            CatalogProviderModelEntry(
                catalog_model_id="claude-sonnet-5",
                display_name="Claude Sonnet 5",
                model_name="claude-sonnet-5",
                enabled=False,
            ),
            CatalogProviderModelEntry(
                catalog_model_id="claude-legacy",
                display_name="Claude Legacy",
                model_name="claude-legacy",
            ),
        ],
    ).save()
    await CatalogProviderDoc(
        catalog_id="back-office-only",
        display_name="Back office",
        base_url="https://bo.example/v1",
        sort_order=9,
    ).save()
    seed = tmp_path / "providers.yaml"
    seed.write_text(
        yaml.safe_dump(
            {
                "providers": [
                    {
                        "id": "mistral",
                        "display_name": "Mistral",
                        "base_url": "https://api.mistral.ai/v1",
                        "models": [
                            {
                                "id": "mistral-small-latest",
                                "display_name": "Mistral Small",
                                "model_name": "mistral-small-latest",
                                "context_window": 262144,
                            }
                        ],
                    },
                    {
                        "id": "claude",
                        "display_name": "Anthropic",
                        "base_url": ANTHROPIC_URL,
                        "models": [
                            {
                                "id": "claude-sonnet-5",
                                "display_name": "Claude Sonnet 5",
                                "model_name": "claude-sonnet-5",
                                "context_window": 1000000,
                            },
                            {
                                "id": "claude-opus-4-8",
                                "display_name": "Claude Opus 4.8",
                                "model_name": "claude-opus-4-8",
                                "context_window": 1000000,
                            },
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    yield str(seed)
    # Back to the seed every other test expects.
    await CatalogProviderDoc.delete_many({})
    await ensure_provider_catalog_seeded()
    clear_provider_catalog_cache_for_tests()


async def _rows():
    rows = await CatalogProviderDoc.get_primary_collection().find({}).to_list(None)
    return {row["catalog_id"]: row for row in rows}


@pytest.mark.asyncio
async def test_sync_dry_run_prints_the_diff_and_writes_nothing(stale_catalog, capsys):
    before = await _rows()
    changed = await sync_provider_catalog(apply=False, path=stale_catalog)
    out = capsys.readouterr().out

    assert changed == 2
    assert await _rows() == before
    assert "create provider mistral" in out
    assert "display_name 'Claude' -> 'Anthropic'" in out
    assert "model claude-sonnet-5: context_window None -> 1000000" in out
    assert "add model claude-opus-4-8" in out
    assert "keep model claude-legacy: only in the database" in out
    assert "Dry run" in out


@pytest.mark.asyncio
async def test_sync_apply_upserts_keeps_enabled_and_deletes_nothing(
    stale_catalog, capsys
):
    assert await sync_provider_catalog(apply=True, path=stale_catalog) == 2
    rows = await _rows()

    assert set(rows) == {"claude", "mistral", "back-office-only"}
    claude = rows["claude"]
    assert claude["display_name"] == "Anthropic"
    assert claude["sort_order"] == 1
    models = {m["catalog_model_id"]: m for m in claude["models"]}
    assert set(models) == {"claude-sonnet-5", "claude-opus-4-8", "claude-legacy"}
    assert models["claude-sonnet-5"]["enabled"] is False
    assert models["claude-sonnet-5"]["context_window"] == 1000000
    assert models["claude-opus-4-8"]["enabled"] is True
    assert rows["mistral"]["models"][0]["context_window"] == 262144
    assert rows["mistral"]["enabled"] is True
    assert rows["back-office-only"]["display_name"] == "Back office"

    capsys.readouterr()
    assert await sync_provider_catalog(apply=True, path=stale_catalog) == 0
    assert await _rows() == rows


# Claude window without a provider call


@pytest.mark.no_db
@pytest.mark.asyncio
async def test_claude_window_comes_from_the_snapshot_without_a_call(
    snapshot_file, monkeypatch, caplog
):
    model_limits.clear_window_cache_for_tests()
    store = _MemoryCollection()
    monkeypatch.setattr(
        ModelContextWindow, "get_collection", classmethod(lambda cls: store)
    )
    row = SimpleNamespace(
        catalog_id="claude",
        models=[
            CatalogProviderModelEntry(
                catalog_model_id="claude-sonnet-5",
                display_name="Claude Sonnet 5",
                model_name="claude-sonnet-5",
            )
        ],
    )
    asked = []

    async def find_all(cls, filter_dict=None, **_kwargs):
        asked.append(filter_dict)
        return [row] if filter_dict == {"base_url": ANTHROPIC_URL} else []

    async def fetch(*_args):
        raise AssertionError("api.anthropic.com must not be called")

    monkeypatch.setattr(CatalogProviderDoc, "find_all", classmethod(find_all))
    monkeypatch.setattr(model_limits, "_fetch_window", fetch)
    try:
        with caplog.at_level(logging.WARNING):
            found = await model_limits.window_for(ANTHROPIC_URL, "claude-sonnet-5", "k")
        assert found == 1000000
        assert asked == [{"base_url": ANTHROPIC_URL}]
        assert store.rows[0]["source"] == "catalog"
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    finally:
        model_limits.clear_window_cache_for_tests()


@pytest.mark.no_db
@pytest.mark.asyncio
async def test_a_catalog_row_window_wins_over_the_snapshot(snapshot_file, monkeypatch):
    row = SimpleNamespace(
        catalog_id="claude",
        models=[
            CatalogProviderModelEntry(
                catalog_model_id="claude-sonnet-5",
                display_name="Claude Sonnet 5",
                model_name="claude-sonnet-5",
                context_window=200000,
            )
        ],
    )

    async def find_all(cls, filter_dict=None, **_kwargs):
        return [row]

    monkeypatch.setattr(CatalogProviderDoc, "find_all", classmethod(find_all))
    assert await model_limits._catalog_window(ANTHROPIC_URL, "claude-sonnet-5") == 200000


@pytest.mark.no_db
@pytest.mark.asyncio
async def test_another_base_url_gets_no_snapshot_window(snapshot_file, monkeypatch):
    async def find_all(cls, filter_dict=None, **_kwargs):
        return []

    monkeypatch.setattr(CatalogProviderDoc, "find_all", classmethod(find_all))
    assert await model_limits._catalog_window("https://other.test/v1", "claude-sonnet-5") is None


# GET /models


@pytest.mark.asyncio
async def test_models_lists_anthropic_with_metadata(async_client, snapshot_file):
    user, token = await create_test_user_and_token()
    try:
        response = await async_client.get(
            "/models", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        providers = {p["id"]: p for p in response.json()["providers"]}
        assert providers["claude"]["display_name"] == "Anthropic"
        sonnet = next(
            m for m in providers["claude"]["models"] if m["id"] == "claude-sonnet-5"
        )
        assert sonnet["display_name"] == "Claude Sonnet 5"
        assert sonnet["context_window"] == 1000000
        assert sonnet["max_output_tokens"] == 128000
        assert sonnet["input_cost_per_mtok"] == 2
        assert sonnet["output_cost_per_mtok"] == 10
        assert sonnet["reasoning"] is True
        assert sonnet["tool_call"] is True
        assert sonnet["vision"] is True
        # Dated id, undated in the snapshot.
        gpt = next(
            m for m in providers["openai"]["models"] if m["id"] == "gpt-5.4-2026-03-05"
        )
        assert gpt["context_window"] == 1050000
        # Not in the snapshot: the fields are there and empty.
        opus = next(
            m for m in providers["claude"]["models"] if m["id"] == "claude-opus-4-8"
        )
        assert opus["context_window"] is None
        assert opus["vision"] is None
    finally:
        await cleanup_models([user])
