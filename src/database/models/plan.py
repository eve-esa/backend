from typing import ClassVar, Optional

from pydantic import BaseModel, ConfigDict, Field

from src.database.mongo_model import MongoModel


class PlanLimits(BaseModel):
    """What a plan allows per period. ``None`` or a value <= 0 is no cap.

    Extra keys are kept, so a new limit can be added to the rows before the
    code that enforces it ships.
    """

    model_config = ConfigDict(extra="allow")

    model_spend_usd: Optional[float] = Field(
        default=None, description="Model spend allowed per period, in USD. Never shown to users."
    )
    storage_gb: Optional[float] = Field(
        default=None, description="Object storage allowed, in GiB (1024^3). Not per period."
    )


class PlanDoc(MongoModel):
    """One plan. Users point at it by ``plan_id`` (``User.rate_limit_group``)."""

    plan_id: str = Field(..., description="Stable id stored on users, e.g. free, pro")
    display_name: str = Field(..., description="User-facing label")
    period_months: int = Field(default=1, ge=1, description="Length of one budget period")
    limits: PlanLimits = Field(default_factory=PlanLimits)
    is_default: bool = Field(
        default=False,
        description="Plan of new users, and of a user whose plan id has no row. One row only.",
    )

    collection_name: ClassVar[str] = "plans"
