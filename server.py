import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.config import APP_VERSION, CORS_ALLOWED_ORIGINS, configure_logging
from src import observability
from src.database.indexes import ensure_indexes
from src.database.mongo import async_mongo_manager
from src.services.api_key_usage import CallFinishMiddleware
from src.services.document_ingest import start_workers as start_ingest_workers
from src.services.document_ingest import stop_workers as stop_ingest_workers
from src.services.provider_catalog import (
    ensure_provider_catalog_seeded,
    load_model_metadata,
)
from src.routers import (
    OpenAIProxyDispatcher,
    agui_router,
    artifact_router,
    bug_report_router,
    citation_router,
    collection_router,
    conversation_router,
    custom_model_router,
    document_draft_router,
    document_router,
    error_log_router,
    health_check_router,
    internal_bug_reports_router,
    internal_notifications_router,
    mcp_server_router,
    skill_router,
    subagent_router,
    migration_router,
    message_router,
    sandbox_router,
    user_router,
)
from src.routers.mcp_proxy import MCPProxyDispatcher, shutdown_mcp_proxy_lifespans
from src.services import llm_usage
from src.services.rerank import aclose_rerank_clients
from src.services import model_health
from src.services import model_prices, plans
from src.services.account_notifications import mail_template_store
from src.core.vector_store_manager import aclose_qdrant_read_clients
from src.services.request_rate_limiter import (
    aclose_request_rate_limiter,
    log_startup_config as log_rate_limit_config,
    start_request_rate_limiter_warm_up,
    stop_request_rate_limiter_warm_up,
)
from src.services.agents.core.sandbox_pool import (
    start_sandbox_reaper,
    stop_sandbox_reaper,
)
from src.utils.error_logger import get_error_logger

# src.config ran load_dotenv on import. Telemetry goes first so the log
# formatter can carry trace ids; a no-op without OTEL_EXPORTER_OTLP_ENDPOINT.
observability.init_telemetry()

# Root level from LOG_LEVEL, default INFO; set LOG_LEVEL=DEBUG for verbose logs.
configure_logging()


def register_routers(app: FastAPI):
    # Health
    app.include_router(health_check_router, tags=["Health"])

    # User. Sign-in, registration, verification and password reset live at the
    # identity provider now; this application issues no credentials of its own.
    app.include_router(user_router, tags=["User"])

    # Conversations
    app.include_router(conversation_router, tags=["Conversations"])
    app.include_router(message_router, tags=["Messages"])
    app.include_router(agui_router, tags=["Messages"])
    app.include_router(sandbox_router, tags=["Conversations"])

    # Collections
    app.include_router(collection_router, tags=["Collections"])

    # Documents
    app.include_router(document_router, tags=["Documents"])
    app.include_router(document_draft_router, tags=["Documents"])

    # Artifacts
    app.include_router(artifact_router, tags=["Artifacts"])

    # Bug reports from the chat
    app.include_router(bug_report_router, tags=["Bug Reports"])

    # Citation metadata of a DOI, for Copy BibTeX
    app.include_router(citation_router, tags=["Citations"])

    # MCP Servers
    app.include_router(mcp_server_router, tags=["MCP Servers"])
    app.include_router(skill_router, tags=["Skills"])
    app.include_router(subagent_router, tags=["Subagents"])

    # Custom models
    app.include_router(custom_model_router, tags=["Custom Models"])

    # Error Logs
    app.include_router(error_log_router, tags=["Error Logs"])

    # Internal, in-VPC only: the back office asks here to mail an approved user.
    # The edge blocks /api/internal/*, and the router checks a shared secret.
    app.include_router(internal_notifications_router, tags=["Internal"])
    # Internal, in-VPC only: the observability Asana sink reads any bug report.
    # Same edge block and shared secret.
    app.include_router(internal_bug_reports_router, tags=["Internal"])

    # TEMPORARY: serves the Cognito Migrate-user Lambda during the cutover.
    # Removed with src/routers/migration.py in the cleanup PR.
    app.include_router(migration_router, tags=["Migration"])


# The fields FastAPI's 422 keeps. ``input`` is the rejected value (a whole body
# for a model validator, an API key or a password included) and ``ctx`` can
# carry it too, and a 422 body reaches browser telemetry and /log-error.
VALIDATION_ERROR_FIELDS = ("loc", "msg", "type")


async def validation_error_without_input(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """FastAPI's 422 shape, without the request values."""
    errors = [
        {field: error[field] for field in VALIDATION_ERROR_FIELDS if field in error}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


def create_app(debug=False, **kwargs):
    """Create and configure the FastAPI app instance."""

    logging.info("Creating FastAPI app...")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await async_mongo_manager.connect()
        await ensure_indexes()
        await ensure_provider_catalog_seeded()
        await plans.ensure_plans_seeded()
        load_model_metadata()
        logging.info("Database connection established")
        observability.start_runtime_metrics()
        log_rate_limit_config()
        app.state.ingest_workers = start_ingest_workers()
        # In the background: readiness never waits for the limiter store.
        app.state.rate_limit_warm_up = None
        try:
            app.state.rate_limit_warm_up = start_request_rate_limiter_warm_up()
        except Exception as exc:
            # The class only: a redis error message can carry the host.
            logging.error(
                "Request rate limiter warm-up failed type=%s", type(exc).__name__
            )
        try:
            start_sandbox_reaper()
        except Exception:
            logging.exception("Sandbox reaper failed to start")
        try:
            model_health.start()
        except Exception:
            logging.exception("Model health check failed to start")
        try:
            plans.start()
            await model_prices.start()
        except Exception:
            logging.exception("Plan or price refresh failed to start")
        try:
            # Waits for the first pack at most 5 s; mail uses the bundled copy until then.
            await mail_template_store.start()
        except Exception:
            logging.exception("Mail template refresh failed to start")
        try:
            yield
        finally:
            await stop_ingest_workers(app.state.ingest_workers)
            try:
                await mail_template_store.stop()
            except Exception:
                logging.exception("Mail template refresh shutdown failed")
            try:
                await stop_sandbox_reaper()
            except Exception:
                logging.exception("Sandbox reaper shutdown failed")
            try:
                await model_health.stop()
            except Exception:
                logging.exception("Model health check shutdown failed")
            try:
                await plans.stop()
                await model_prices.stop()
            except Exception:
                logging.exception("Plan or price refresh shutdown failed")
            try:
                await stop_request_rate_limiter_warm_up(app.state.rate_limit_warm_up)
            except Exception as exc:
                logging.error(
                    "Request rate limiter warm-up stop failed type=%s", type(exc).__name__
                )
            try:
                await aclose_request_rate_limiter()
            except Exception:
                logging.exception("Request rate limiter shutdown failed")
            try:
                await shutdown_mcp_proxy_lifespans()
            except Exception:
                logging.exception("MCP proxy sub-app shutdown failed")
            try:
                await aclose_rerank_clients()
            except Exception:
                logging.exception("Rerank client shutdown failed")
            try:
                await aclose_qdrant_read_clients()
            except Exception:
                logging.exception("Qdrant read client shutdown failed")
            try:
                await get_error_logger().flush()
            except Exception:
                logging.exception("Error log flush failed")
            try:
                await llm_usage.drain()
            except Exception:
                logging.exception("LLM usage flush failed")
            await async_mongo_manager.close()
            logging.info("Database connection closed")
            observability.shutdown()

    # Surfaces the running version in /docs and in the OpenAPI document. setdefault so an
    # explicit version= from a caller still wins.
    kwargs.setdefault("version", APP_VERSION)
    # FastAPI's native telemetry stays off: src.observability owns the providers. On, it
    # adds its own OTLP span and log processors to them at lifespan startup (every span
    # and log record went out twice, one copy past the Stop rewrite), opens a second
    # server span per request in a trace of its own, and emits log records that skip
    # the redaction filter.
    kwargs["telemetry"] = {
        "auto_configure": False,
        "tracing": False,
        "metrics": False,
        "logs": False,
    }

    app = FastAPI(debug=debug, lifespan=lifespan, **kwargs)
    app.add_exception_handler(RequestValidationError, validation_error_without_input)

    # Stamps the result and duration of a call made with an API key on its usage row.
    app.add_middleware(CallFinishMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        # Custom response headers are not exposed to browser JS by default:
        # the API key list's cap and the create throttle's retry hint need to
        # be, so the frontend can read them without a wildcard here too.
        expose_headers=["X-API-Key-Limit", "Retry-After"],
    )

    @app.get(path="/")
    def main_page():
        return "Welcome to Eve"

    # Public demo images referenced by the curated image catalog
    # (src/templates/image_catalog.yaml). Served by the backend so the
    # catalog can use environment-independent relative URLs: the frontend
    # resolves them against its API base, which is this app on every
    # environment. Licenses in the folder's ATTRIBUTION.md.
    app.mount(
        "/demo-images",
        StaticFiles(
            directory=os.path.join(
                os.path.dirname(__file__), "src", "templates", "demo_images"
            )
        ),
        name="demo-images",
    )

    register_routers(app)
    fastapi_app = app
    app = OpenAIProxyDispatcher(app)
    app = MCPProxyDispatcher(app)
    # Outermost, so /v1 and /mcp get a server span too. Unchanged when off.
    return observability.wrap_asgi(app, fastapi_app=fastapi_app)


app = create_app()
