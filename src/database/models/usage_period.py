from datetime import datetime
from typing import ClassVar

from pydantic import Field

from src.database.mongo_model import MongoModel


class UsagePeriodDoc(MongoModel):
    """Model spend of one user in one budget period.

    One document per ``(user_id, period_start)``, unique. A new period is a new
    document, so nothing is ever reset and past periods stay as history. The
    cap is not stored: it is read from the user's plan row on every check.

    ``spend_nano_usd`` changes only with ``$inc`` (``token_rate_limiter``),
    never with ``save()``, which would write a stale copy over a concurrent
    charge. Lifetime spend is the sum over a user's documents.
    """

    user_id: str = Field(..., description="The user's id, as on llm_usage rows")
    period_start: datetime = Field(..., description="Start of the period, UTC, whole seconds")
    period_end: datetime = Field(..., description="End of the period (exclusive), UTC")
    spend_nano_usd: int = Field(default=0, description="Model spend in the period, in nano-USD")

    collection_name: ClassVar[str] = "usage_periods"
