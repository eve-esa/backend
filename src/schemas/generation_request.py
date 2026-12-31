from typing import Any, Dict, List, Optional

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from src.constants import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_K,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_QUERY,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_TEMPERATURE,
)

# The client stops waiting for a parse after 65 minutes (frontend MAX_WAIT_MS).
MAX_DOCUMENT_WAIT_SECONDS = 65 * 60


class GenerationRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    query: str = DEFAULT_QUERY
    year: Optional[List[int]] = None
    filters: Optional[Dict[str, Any]] = None
    llm_type: Optional[str] = Field(
        default=None,
        description=(
            "LLM type to use. Options: 'main', 'fallback', 'satcom_small', 'satcom_large', 'eve_jsc', 'jsc_large'. "
            "Legacy options 'runpod' and 'mistral' are also supported. "
            "Defaults to None, which means environment-based behavior."
        ),
    )
    embeddings_model: str = DEFAULT_EMBEDDING_MODEL
    k: int = Field(DEFAULT_K, ge=0, le=10)
    temperature: float = Field(DEFAULT_TEMPERATURE, ge=0.0, le=1.0)
    score_threshold: float = Field(DEFAULT_SCORE_THRESHOLD, ge=0.0, le=1.0)
    max_new_tokens: int = Field(DEFAULT_MAX_NEW_TOKENS, ge=100, le=100_000)
    public_collections: List[str] = Field(
        default_factory=list,
        description="List of public collection names to include in the search",
    )
    private_collections: List[str] = Field(
        default_factory=list,
        description="List of private collection IDs to include in the search",
    )
    public_mcp_servers: List[str] = Field(
        default_factory=list,
        description="List of MCP server names to attach as tools for the agentic pipeline",
    )
    auto_select: bool = Field(
        default=False,
        description=(
            "Let the agent pick: attach every enabled MCP server and skill the "
            "user may use. public_mcp_servers and skills are ignored when this "
            "is true; a server whose required user credentials are not saved "
            "yet is left out"
        ),
    )
    skills: List[str] = Field(
        default_factory=list,
        description="List of skill names to load for the agentic pipeline",
    )
    agent: Optional[str] = Field(
        default=None,
        description=(
            "Optional agent graph selector for the agentic pipeline "
            "(e.g. 'react', 'simple', or dotted module path). "
            "When omitted, backend uses AGENT_GRAPH_TYPE from environment."
        ),
    )
    artifact_ids: Optional[List[str]] = Field(
        default=None,
        max_length=20,
        validation_alias=AliasChoices("artifact_ids", "image_ids"),
        description=(
            "IDs of previously uploaded artifacts to attach to the message. "
            "The legacy field name 'image_ids' is still accepted."
        ),
    )
    document_ids: Optional[List[str]] = Field(
        default=None,
        max_length=10,
        description=(
            "Documents of this conversation sent with the message (POST "
            "/conversations/{id}/documents, ready). Stored on the message as "
            "attachments, so its file chips and document steps survive a reload."
        ),
    )
    custom_model_id: Optional[str] = Field(
        default=None,
        description=(
            "User-owned custom model ID. When set, overrides llm_type for agentic generation."
        ),
    )
    document_wait_seconds: float = Field(
        default=0.0,
        description=(
            "Seconds the client held the turn before this request, uploading "
            "and parsing the documents sent with it. Added to the stored turn "
            "time (metadata.latencies), so a reload shows the time the user "
            "waited. Negative values count as 0, longer ones as "
            "MAX_DOCUMENT_WAIT_SECONDS."
        ),
    )

    @field_validator("document_wait_seconds", mode="before")
    @classmethod
    def clamp_document_wait(cls, value: Any) -> float:
        # Display only: a bad value must never cost the turn a 422.
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            return 0.0
        if seconds != seconds:  # NaN
            return 0.0
        return min(max(seconds, 0.0), MAX_DOCUMENT_WAIT_SECONDS)

    @model_validator(mode="after")
    def validate_year_ranges(self) -> "GenerationRequest":
        if self.year is not None:
            if len(self.year) != 2:
                raise ValueError("year must contain exactly [start_year, end_year]")
            if self.year[0] > self.year[1]:
                raise ValueError("year range start must be less than or equal to end")

        conditions = (
            self.filters.get("must", []) if isinstance(self.filters, dict) else []
        )
        if isinstance(conditions, list):
            for condition in conditions:
                if not isinstance(condition, dict) or condition.get("key") != "year":
                    continue
                range_value = condition.get("range")
                if not isinstance(range_value, dict):
                    continue
                start = range_value.get("gte")
                end = range_value.get("lte")
                if start is not None and not isinstance(start, int):
                    raise ValueError("year range start must be an integer")
                if end is not None and not isinstance(end, int):
                    raise ValueError("year range end must be an integer")
                if start is not None and end is not None and start > end:
                    raise ValueError(
                        "year range start must be less than or equal to end"
                    )

        has_year_filter = isinstance(conditions, list) and any(
            isinstance(condition, dict) and condition.get("key") == "year"
            for condition in conditions
        )
        if self.year is not None and not has_year_filter:
            normalized_filters = dict(self.filters or {})
            normalized_must = list(conditions) if isinstance(conditions, list) else []
            normalized_must.append(
                {
                    "key": "year",
                    "range": {"gte": self.year[0], "lte": self.year[1]},
                }
            )
            normalized_filters["must"] = normalized_must
            self.filters = normalized_filters
        return self

    _collection_ids: List[str] = PrivateAttr(default_factory=list)
    _private_collections_map: Dict[str, str] = PrivateAttr(default_factory=dict)
    _unfiltered_private_collections: List[str] = PrivateAttr(default_factory=list)
    _attached_collection_id: Optional[str] = PrivateAttr(default=None)
    _mcp_server_configs: List[Any] = PrivateAttr(default_factory=list)
    _skill_configs: List[Any] = PrivateAttr(default_factory=list)
    _mcp_proxy_bearer_token: Optional[str] = PrivateAttr(default=None)
    _resolved_custom_model: Any = PrivateAttr(default=None)
    _platform_fallback_allowed: bool = PrivateAttr(default=True)
    _mcp_user_id: Optional[str] = PrivateAttr(default=None)
    _user_id: Optional[str] = PrivateAttr(default=None)

    @property
    def collection_ids(self) -> List[str]:
        return self._collection_ids

    @collection_ids.setter
    def collection_ids(self, value: List[str]) -> None:
        self._collection_ids = list(value) if value else []

    @property
    def private_collections_map(self) -> Dict[str, str]:
        return self._private_collections_map

    @private_collections_map.setter
    def private_collections_map(self, value: Dict[str, str]) -> None:
        self._private_collections_map = value

    @property
    def unfiltered_private_collections(self) -> List[str]:
        """Private collections searched without the year and citation filters.

        A conversation's attached documents: uploads carry neither field, so
        those filters would drop the whole collection.
        """
        return self._unfiltered_private_collections

    @unfiltered_private_collections.setter
    def unfiltered_private_collections(self, value: List[str]) -> None:
        self._unfiltered_private_collections = list(value) if value else []

    @property
    def attached_collection_id(self) -> Optional[str]:
        """The collection of documents attached to this request's conversation.

        Set by ``apply_private_collections_to_request``, so the agent can name
        those documents without looking the collection up a second time.
        """
        return self._attached_collection_id

    @attached_collection_id.setter
    def attached_collection_id(self, value: Optional[str]) -> None:
        self._attached_collection_id = value

    @property
    def mcp_server_configs(self) -> List[Any]:
        return self._mcp_server_configs

    @mcp_server_configs.setter
    def mcp_server_configs(self, value: List[Any]) -> None:
        self._mcp_server_configs = list(value) if value else []

    @property
    def skill_configs(self) -> List[Any]:
        """Skill rows resolved from ``skills`` during request preparation."""
        return self._skill_configs

    @skill_configs.setter
    def skill_configs(self, value: List[Any]) -> None:
        self._skill_configs = list(value) if value else []

    @property
    def mcp_proxy_bearer_token(self) -> Optional[str]:
        """Inbound access JWT for ``/mcp/{name}`` when using the MCP proxy from the backend."""
        return self._mcp_proxy_bearer_token

    @mcp_proxy_bearer_token.setter
    def mcp_proxy_bearer_token(self, value: Optional[str]) -> None:
        self._mcp_proxy_bearer_token = value

    @property
    def resolved_custom_model(self) -> Any:
        """User-owned custom model loaded during agentic request preparation."""
        return self._resolved_custom_model

    @resolved_custom_model.setter
    def resolved_custom_model(self, value: Any) -> None:
        self._resolved_custom_model = value

    @property
    def platform_fallback_allowed(self) -> bool:
        """False when the EVE fallback model must not answer for a custom model."""
        return self._platform_fallback_allowed

    @platform_fallback_allowed.setter
    def platform_fallback_allowed(self, value: bool) -> None:
        self._platform_fallback_allowed = value

    @property
    def mcp_user_id(self) -> Optional[str]:
        """Authenticated user id for MCP tool discovery cache keys."""
        return self._mcp_user_id

    @mcp_user_id.setter
    def mcp_user_id(self, value: Optional[str]) -> None:
        self._mcp_user_id = value

    @property
    def user_id(self) -> Optional[str]:
        """Authenticated owner used for private-collection tenant filters."""
        return self._user_id

    @user_id.setter
    def user_id(self, value: Optional[str]) -> None:
        self._user_id = value
