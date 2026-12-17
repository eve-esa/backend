from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class PlatformModel(BaseModel):
    id: str
    llm_type: str
    display_name: str
    description: Optional[str] = None
    # False while the latest model health probe found the only endpoint of this
    # entry DOWN (flag FEATURE_MODEL_HEALTH). Clients treat a missing field as True.
    available: bool = True


class ProviderCatalogModelPublic(BaseModel):
    id: str
    display_name: str
    model_name: str
    # models.dev facts from the snapshot, None when it does not list the model.
    context_window: Optional[int] = None
    max_output_tokens: Optional[int] = None
    input_cost_per_mtok: Optional[float] = None
    output_cost_per_mtok: Optional[float] = None
    reasoning: Optional[bool] = None
    tool_call: Optional[bool] = None
    vision: Optional[bool] = None


class ProviderCatalogPublic(BaseModel):
    id: str
    display_name: str
    models: List[ProviderCatalogModelPublic]


class CustomModelPublic(BaseModel):
    id: str
    display_name: str
    provider_id: str
    catalog_model_id: str
    provider_display_name: str
    model_display_name: str
    model_name: str
    has_api_key: bool = True
    created_at: datetime
    updated_at: datetime


class ModelListResponse(BaseModel):
    platform: List[PlatformModel]
    providers: List[ProviderCatalogPublic]
    custom: List[CustomModelPublic]


def _strip_non_empty(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise ValueError("Field cannot be empty")
    return stripped


class _ModelReference(BaseModel):
    """A model picked from the catalog (``catalog_model_id``) or by its provider
    API id (``model_name``)."""

    catalog_model_id: Optional[str] = Field(default=None, min_length=1, max_length=120)
    model_name: Optional[str] = Field(default=None, min_length=1, max_length=200)


class CreateCustomModelRequest(_ModelReference):
    provider_id: str = Field(..., min_length=1, max_length=80)
    api_key: str = Field(..., min_length=1, max_length=500)
    # Accepted for older clients and ignored: the backend names the model.
    display_name: Optional[str] = Field(default=None, max_length=120)

    @field_validator("provider_id", "catalog_model_id", "model_name", "api_key")
    @classmethod
    def strip_non_empty(cls, value: Optional[str]) -> Optional[str]:
        return _strip_non_empty(value)

    @model_validator(mode="after")
    def exactly_one_model_reference(self) -> "CreateCustomModelRequest":
        if (self.catalog_model_id is None) == (self.model_name is None):
            raise ValueError("Send exactly one of catalog_model_id or model_name")
        return self


class UpdateCustomModelRequest(_ModelReference):
    api_key: Optional[str] = Field(default=None, min_length=1, max_length=500)
    # Accepted for older clients and ignored: the backend names the model.
    display_name: Optional[str] = Field(default=None, max_length=120)

    @field_validator("catalog_model_id", "model_name", "api_key")
    @classmethod
    def strip_optional_non_empty(cls, value: Optional[str]) -> Optional[str]:
        return _strip_non_empty(value)

    @model_validator(mode="after")
    def at_most_one_model_reference(self) -> "UpdateCustomModelRequest":
        if self.catalog_model_id is not None and self.model_name is not None:
            raise ValueError("Send at most one of catalog_model_id or model_name")
        return self


class AvailableModelsRequest(BaseModel):
    provider_id: str = Field(..., min_length=1, max_length=80)
    api_key: str = Field(..., min_length=1, max_length=500)

    @field_validator("provider_id", "api_key")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        return _strip_non_empty(value)


class AvailableModel(BaseModel):
    model_name: str
    display_name: str
    context_window: Optional[int] = None
    max_output_tokens: Optional[int] = None
    input_cost_per_mtok: Optional[float] = None
    output_cost_per_mtok: Optional[float] = None
    reasoning: Optional[bool] = None
    tool_call: Optional[bool] = None
    vision: Optional[bool] = None


class AvailableModelsResponse(BaseModel):
    models: List[AvailableModel]
