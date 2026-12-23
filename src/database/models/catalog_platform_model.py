from datetime import datetime
from typing import ClassVar, Optional

from pydantic import Field

from src.database.mongo_model import MongoModel


class CatalogPlatformModelDoc(MongoModel):
    """Platform-hosted LLM exposed in the model picker."""

    catalog_id: str = Field(..., description="Stable platform model identifier")
    llm_type: str = Field(..., description="LLM manager type (main, fallback, ...)")
    display_name: str = Field(..., description="User-facing label")
    description: Optional[str] = Field(default=None, description="Optional description")
    enabled: bool = Field(default=True, description="Whether the model is selectable")
    sort_order: int = Field(default=0, description="Display order (ascending)")
    # Pricing (src/services/model_prices.py). Prices are USD per token, kept as
    # strings so a Decimal reads them back exactly. Written by the refresh only.
    openrouter_id: Optional[str] = Field(
        default=None, description="OpenRouter model this row is priced as"
    )
    price_input: Optional[str] = Field(default=None, description="USD per input token")
    price_cached_input: Optional[str] = Field(
        default=None, description="USD per cached input token, when OpenRouter lists one"
    )
    price_output: Optional[str] = Field(default=None, description="USD per output token")
    prices_fetched_at: Optional[datetime] = Field(
        default=None, description="When the prices were last read from OpenRouter"
    )

    collection_name: ClassVar[str] = "catalog_platform_models"
