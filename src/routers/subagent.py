"""The subagents the agent can hand work to, for the toolkits browser.

Read only. Subagents are part of the agent graph, not stored per user: the deep
graph (AGENT_GRAPH_TYPE=deep) always has the general-purpose subagent, and other
graphs have none. The user cannot switch one on or off; the agent decides when
to delegate.
"""

from typing import List

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from src.config import AGENT_GRAPH_TYPE
from src.database.models.user import User
from src.middlewares.auth import get_current_user

router = APIRouter()


class SubagentPublic(BaseModel):
    name: str
    description: str


class SubagentsResponse(BaseModel):
    data: List[SubagentPublic]


def available_subagents(graph_type: str = AGENT_GRAPH_TYPE) -> List[SubagentPublic]:
    """The subagents of the configured graph, in the order the agent sees them."""
    if graph_type != "deep":
        return []
    from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT

    return [
        SubagentPublic(
            name=GENERAL_PURPOSE_SUBAGENT["name"],
            description=GENERAL_PURPOSE_SUBAGENT["description"],
        )
    ]


@router.get("/subagents", response_model=SubagentsResponse)
async def list_subagents(_requesting_user: User = Depends(get_current_user)):
    """List the subagents the agent can delegate to in this environment."""
    return SubagentsResponse(data=available_subagents())
