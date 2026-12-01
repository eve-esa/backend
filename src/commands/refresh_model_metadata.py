"""Write the models.dev facts of our custom model providers to a JSON snapshot.

The snapshot gives every chat model of Anthropic, OpenAI and Mistral its name,
context window, output limit, price per million tokens and capabilities, so
``GET /models`` and the context window lookup need no provider call.

Run it by hand about once a month and review the diff in a pull request:

    python -m src.commands.refresh_model_metadata [--output PATH]

The file is written with sorted keys, so a rerun shows only what changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

SOURCE_URL = "https://models.dev/api.json"
FETCH_TIMEOUT_S = 20.0
DEFAULT_OUTPUT = "provider_model_metadata.json"

# models.dev provider id to our catalog provider id.
PROVIDER_IDS = {
    "anthropic": "claude",
    "openai": "openai",
    "mistral": "mistral",
}

# models.dev `type` values that are not chat models. Chat models carry no type
# or "chat".
NON_CHAT_TYPES = {
    "embedding",
    "image",
    "realtime",
    "reranking",
    "speech",
    "transcription",
    "video",
    "moderation",
}


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _positive_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _flag(value: Any) -> Optional[bool]:
    return value if isinstance(value, bool) else None


def is_chat_model(model: dict) -> bool:
    """Text in, text out, a context window, no non-chat type, and an id a chat
    turn can call (``NON_CHAT_ID_PARTS`` in custom_model_allowlist)."""
    # Late: the allowlist module pulls in the catalog and its settings.
    from src.services.custom_model_allowlist import is_chat_model_id

    if model.get("type") in NON_CHAT_TYPES:
        return False
    if not is_chat_model_id(str(model.get("id") or "")):
        return False
    modalities = model.get("modalities") or {}
    inputs = modalities.get("input") or []
    outputs = modalities.get("output") or []
    if "text" not in inputs or "text" not in outputs:
        return False
    return _positive_int((model.get("limit") or {}).get("context")) is not None


def model_entry(model: dict) -> dict:
    limit = model.get("limit") or {}
    cost = model.get("cost") or {}
    inputs = (model.get("modalities") or {}).get("input") or []
    return {
        "display_name": model.get("name") or model.get("id"),
        "context_window": _positive_int(limit.get("context")),
        "max_output_tokens": _positive_int(limit.get("output")),
        "input_cost_per_mtok": _number(cost.get("input")),
        "output_cost_per_mtok": _number(cost.get("output")),
        "reasoning": _flag(model.get("reasoning")),
        "tool_call": _flag(model.get("tool_call")),
        "vision": "image" in inputs,
    }


def build_snapshot(raw: dict, fetched_at: datetime) -> dict:
    providers: dict[str, dict] = {}
    for source_id, our_id in PROVIDER_IDS.items():
        models = (raw.get(source_id) or {}).get("models") or {}
        providers[our_id] = {
            name: model_entry(model)
            for name, model in models.items()
            if isinstance(model, dict) and is_chat_model(model)
        }
    return {
        "source": SOURCE_URL,
        "fetched_at": fetched_at.astimezone(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "providers": providers,
    }


def fetch_models_dev(url: str = SOURCE_URL) -> dict:
    response = httpx.get(url, timeout=FETCH_TIMEOUT_S, follow_redirects=True)
    response.raise_for_status()
    return response.json()


def write_snapshot(snapshot: dict, output: Path) -> None:
    text = json.dumps(snapshot, indent=2, sort_keys=True, ensure_ascii=False)
    output.write_text(text + "\n", encoding="utf-8")


def refresh(output: Path, raw: Optional[dict] = None) -> dict:
    """Fetch (unless ``raw`` is given), build and write the snapshot."""
    data = raw if raw is not None else fetch_models_dev()
    snapshot = build_snapshot(data, datetime.now(timezone.utc))
    write_snapshot(snapshot, output)
    return snapshot


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Snapshot path.")
    args = parser.parse_args(argv)
    try:
        snapshot = refresh(Path(args.output))
    except (httpx.HTTPError, ValueError) as exc:
        print(f"models.dev fetch failed: {type(exc).__name__}: {exc}")
        return 1
    for provider_id, models in sorted(snapshot["providers"].items()):
        print(f"{provider_id}: {len(models)} chat models")
    print(f"Wrote {args.output}. Review the diff before committing it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
