"""Which provider models a user may add as a custom model, and their names.

One rule for the live list (``POST /users/custom-models/available``), create,
update and a turn: a model is allowed when the enabled catalog or the
models.dev snapshot lists its exact id for the provider, it is a chat model,
and no disabled catalog entry names it. So a listed model can always be saved,
and a model the back office disables stops working everywhere.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

from src.services.provider_catalog import (
    CatalogModel,
    CatalogProvider,
    get_model_metadata,
    snapshot_model_names,
)

# Ids a chat turn cannot call. A turn goes through Chat Completions
# (ChatOpenAI), so OpenAI models served only by the Responses API are out
# (`gpt-5-pro`, `o3-pro`, `gpt-5.3-codex`, deep research, computer use), and so
# are transcription, speech, embedding and moderation models any provider may
# list. Matched on the dash-separated parts of the id, so `pro` never matches
# inside a longer word.
NON_CHAT_ID_PARTS = frozenset(
    {"pro", "codex", "transcribe", "tts", "embed", "embedding", "moderation", "ocr"}
)
NON_CHAT_ID_SUBSTRINGS = ("deep-research", "computer-use", "realtime")

# A dated id (gpt-5.5-2026-04-23, claude-haiku-4-5-20251001).
_DATE_PART = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8})$")


def is_chat_model_id(model_name: str) -> bool:
    lowered = model_name.lower()
    if any(part in NON_CHAT_ID_PARTS for part in re.split(r"[-_.:/]", lowered)):
        return False
    return not any(marker in lowered for marker in NON_CHAT_ID_SUBSTRINGS)


def _names(model: CatalogModel) -> tuple[str, str]:
    return (model.id, model.model_name)


def enabled_catalog_model(
    provider: CatalogProvider, reference: Optional[str], *, by_name: bool = False
) -> Optional[CatalogModel]:
    """The enabled catalog entry with this id (or, ``by_name``, this model name)."""
    if not reference:
        return None
    for model in provider.models:
        if model.id == reference or (by_name and model.model_name == reference):
            return model
    return None


def is_disabled(provider: CatalogProvider, reference: Optional[str]) -> bool:
    """A disabled catalog entry names this id or model name, and no enabled one does."""
    if not reference:
        return False
    if any(reference in _names(model) for model in provider.models):
        return False
    return any(reference in _names(model) for model in provider.disabled_models)


def allowed_model_names(provider: CatalogProvider) -> set[str]:
    """Every model id a user may add on this provider."""
    candidates: Iterable[str] = [m.model_name for m in provider.models] + list(
        snapshot_model_names(provider.id)
    )
    return {
        name
        for name in candidates
        if is_chat_model_id(name) and not is_disabled(provider, name)
    }


def is_allowed(provider: CatalogProvider, model_name: Optional[str]) -> bool:
    return bool(model_name) and model_name in allowed_model_names(provider)


def date_part(model_name: str) -> Optional[str]:
    match = _DATE_PART.search(model_name)
    if not match:
        return None
    value = match.group(1)
    return value if "-" in value else f"{value[:4]}-{value[4:6]}-{value[6:]}"


def is_readable_name(name: Optional[str], known_ids: Iterable[str] = ()) -> bool:
    """A provider name worth showing: not an id, with a space or a capital."""
    if not isinstance(name, str) or not name.strip():
        return False
    name = name.strip()
    if name in set(known_ids):
        return False
    return " " in name or any(char.isupper() for char in name)


class NameBook:
    """Display names of one provider's allowed models, unique within the provider."""

    def __init__(self, provider: CatalogProvider):
        self.provider = provider
        self.allowed = allowed_model_names(provider)
        self._base = {name: self._base_name(name) for name in self.allowed}

    def _base_name(self, model_name: str, live_name: Optional[str] = None) -> str:
        snapshot = get_model_metadata(self.provider.id, model_name) or {}
        if snapshot.get("display_name"):
            return str(snapshot["display_name"])
        if is_readable_name(live_name, [model_name, *self.allowed]):
            return str(live_name).strip()
        catalog = enabled_catalog_model(self.provider, model_name, by_name=True)
        if catalog is not None and catalog.display_name:
            return catalog.display_name
        return model_name

    def name_for(self, model_name: str, live_name: Optional[str] = None) -> str:
        """Snapshot name, else a readable provider name, else catalog name, else the id.

        Two models with one name: a dated id gets its date, the one undated id
        keeps the plain name, any other gets its id in parentheses.
        """
        base = self._base_name(model_name, live_name)
        group = {name for name, other in self._base.items() if other == base} | {model_name}
        if len(group) == 1:
            return base
        date = date_part(model_name)
        if date:
            return f"{base} ({date})"
        undated = [name for name in group if date_part(name) is None]
        if undated == [model_name]:
            return base
        return f"{base} ({model_name})"


def derive_display_name(
    provider: CatalogProvider, model_name: str, live_name: Optional[str] = None
) -> str:
    """The name a custom model shows. Used by the live list, create and update."""
    return NameBook(provider).name_for(model_name, live_name)
