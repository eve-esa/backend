# src/endpoints/__init__.py
from .collection import router as collection_router
from .health_check import router as health_check_router
from .document import router as document_router
from .document_draft import router as document_draft_router
from .artifact import router as artifact_router
from .bug_report import router as bug_report_router
from .citation import router as citation_router
from .message import router as message_router
from .conversation import router as conversation_router
from .user import router as user_router
from .mcp_server import router as mcp_server_router
from .skill import router as skill_router
from .subagent import router as subagent_router
from .custom_model import router as custom_model_router
from .error_log import router as error_log_router
from .internal_notifications import router as internal_notifications_router
from .internal_bug_reports import router as internal_bug_reports_router
from .migration import router as migration_router
from .agui import router as agui_router
from .sandbox import router as sandbox_router
from .openai_proxy import OpenAIProxyDispatcher

__all__ = [
    "collection_router",
    "health_check_router",
    "document_router",
    "document_draft_router",
    "artifact_router",
    "bug_report_router",
    "citation_router",
    "message_router",
    "conversation_router",
    "user_router",
    "mcp_server_router",
    "skill_router",
    "subagent_router",
    "custom_model_router",
    "error_log_router",
    "internal_notifications_router",
    "internal_bug_reports_router",
    "migration_router",
    "agui_router",
    "sandbox_router",
    "OpenAIProxyDispatcher",
]
