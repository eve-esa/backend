# src/config.py
import json
import logging
import math
import os
import sys
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv

from src.constants import MODEL_CONTEXT_SIZE, private_collection_name_for

# Default True so a local `.env` still wins over leftover shell exports.
# Docker Compose sets LOAD_DOTENV_OVERRIDE=false so fixture URLs (and AUTH_*)
# injected as container env are not clobbered by the bind-mounted `.env`.
_load_dotenv_override = os.getenv("LOAD_DOTENV_OVERRIDE", "true").strip().lower() not in (
    "0",
    "false",
    "no",
)
load_dotenv(override=_load_dotenv_override)


def getenv_or(name: str, default: str = "") -> str:
    """Read an env var, treating a blank value as absent.

    The infrastructure seeds intentionally-unused Secrets Manager secrets with a
    single space (infra/docs/RUNBOOK.md), because ECS cannot resolve a secret
    that has no version. ``os.getenv(name, default)`` returns that space, so the
    default never applies and the caller ends up with "" after stripping.
    """
    return (os.getenv(name) or "").strip() or default


# ENV VARIABLES
QDRANT_URL = os.getenv("QDRANT_URL").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY").strip()
DEEPINFRA_API_TOKEN = os.getenv("DEEPINFRA_API_TOKEN", "").strip()
SATCOM_RUNPOD_API_KEY = os.getenv("SATCOM_RUNPOD_API_KEY", "").strip()

# Main and Fallback LLM URLs (OpenAI-compatible format)
MAIN_MODEL_URL = os.getenv("MAIN_MODEL_URL", "").strip()
FALLBACK_MODEL_URL = os.getenv("FALLBACK_MODEL_URL", "").strip()

MAIN_MODEL_API_KEY = os.getenv("MAIN_MODEL_API_KEY", "").strip()
FALLBACK_MODEL_API_KEY = os.getenv("FALLBACK_MODEL_API_KEY", "").strip()

MAIN_MODEL_NAME = os.getenv("MAIN_MODEL_NAME", "eve-esa/eve_v0.1").strip()
FALLBACK_MODEL_NAME = os.getenv("FALLBACK_MODEL_NAME", "mistral-small-latest").strip()

MODEL_TIMEOUT = int(os.getenv("MODEL_TIMEOUT", 13))
# Seconds to the first answer token. Default 120. Starts at generation and
# restarts on each tool call and tool result. Also the cap on one LLM call.
# The turn itself is cut at AGENTIC_TURN_DEADLINE (default 480).
AGENTIC_TIMEOUT = int(os.getenv("AGENTIC_TIMEOUT", 120))
# deepagents writes a tool result to /large_tool_results/ past this many
# tokens. Passed to compile only when the graph declares the parameter.
TOOL_RESULT_MAX_TOKENS = int(os.getenv("TOOL_RESULT_MAX_TOKENS", "20000"))
# Deep-graph summarization. The chat models have no profile window, so the
# fractions are applied to AGENT_CONTEXT_WINDOW_TOKENS. Passed to compile
# only when the graph declares the parameter.
AGENT_CONTEXT_WINDOW_TOKENS = int(
    os.getenv("AGENT_CONTEXT_WINDOW_TOKENS", str(MODEL_CONTEXT_SIZE))
)
SUMMARY_TRIGGER_FRACTION = float(os.getenv("SUMMARY_TRIGGER_FRACTION", "0.85"))
SUMMARY_KEEP_FRACTION = float(os.getenv("SUMMARY_KEEP_FRACTION", "0.10"))
SUMMARY_MAX_TOKENS = int(os.getenv("SUMMARY_MAX_TOKENS", "2000"))
TRUNCATE_ARGS_MAX_CHARS = int(os.getenv("TRUNCATE_ARGS_MAX_CHARS", "2000"))

# Model facts from models.dev (context window, prices, capabilities), refreshed
# by hand with src/commands/refresh_model_metadata.py.
PROVIDER_MODEL_METADATA_PATH = getenv_or(
    "PROVIDER_MODEL_METADATA_PATH", "provider_model_metadata.json"
)

# Standing rules. Prepended to the deep system prompt, which compaction does
# not rewrite. Empty means there is nothing to pin.
PINNED_CONTEXT = os.getenv("PINNED_CONTEXT", "")

SATCOM_SMALL_MODEL_NAME = os.getenv(
    "SATCOM_SMALL_MODEL_NAME", "esa-sceva/satcom-chat-8b"
).strip()
SATCOM_LARGE_MODEL_NAME = os.getenv(
    "SATCOM_LARGE_MODEL_NAME", "esa-sceva/satcom-chat-70b"
).strip()
SATCOM_SMALL_BASE_URL = os.getenv("SATCOM_SMALL_BASE_URL", "").strip()
SATCOM_LARGE_BASE_URL = os.getenv("SATCOM_LARGE_BASE_URL", "").strip()

EVE_JSC_BASE_URL = os.getenv("EVE_JSC_BASE_URL", "").strip()
EVE_JSC_MODEL_NAME = os.getenv("EVE_JSC_MODEL_NAME", "alias-eve").strip()
# No fallback to MAIN_MODEL_API_KEY: that is a RunPod key, and JSC is a different
# provider (Jülich), so inheriting it only turns a missing-config error into a
# confusing 401 from the upstream. Blank means unusable, and says so.
EVE_JSC_API_KEY = getenv_or("EVE_JSC_API_KEY")
# A second model on the same JSC endpoint and key, its own llm_type so EVE-Instruct
# keeps EVE_JSC_MODEL_NAME, here and on /v1. Blank means the type is not offered:
# no default, because llm_type is not checked against the catalog, so a set alias
# is callable by any client whether or not the picker lists it.
JSC_LARGE_MODEL_NAME = getenv_or("JSC_LARGE_MODEL_NAME")
# Platform model names (comma separated) that accept an image, also inside a tool
# result. Every other platform model is marked text-only, so the deep agent's
# read_file gives it a notice naming the image instead of the image itself
# (EVE-Instruct answers 400 to an image). Custom models are not affected.
IMAGE_INPUT_MODEL_NAMES = getenv_or("IMAGE_INPUT_MODEL_NAMES")

JSC_EMBEDDING_API_KEY = getenv_or("JSC_EMBEDDING_API_KEY") or EVE_JSC_API_KEY
JSC_EMBEDDING_MODEL_NAME = getenv_or(
    "JSC_EMBEDDING_MODEL_NAME", "alias-qwen3-4b-embeddings"
)
DEEPINFRA_EMBEDDING_URL = getenv_or(
    "DEEPINFRA_EMBEDDING_URL",
    getenv_or("EMBEDDING_URL", "https://api.deepinfra.com/v1/openai"),
)
DEEPINFRA_EMBEDDING_API_KEY = (
    getenv_or("DEEPINFRA_EMBEDDING_API_KEY")
    or getenv_or("EMBEDDING_API_KEY")
    or DEEPINFRA_API_TOKEN
)
# Embedding providers, tried in order. DeepInfra first: Blablador no longer serves
# a 2560-d Qwen3-Embedding-4B, which is what every collection is indexed with, so
# the JSC call only added a failed request to every query.
EMBEDDING_PROVIDER_ORDER = [
    name.strip()
    for name in os.getenv("EMBEDDING_PROVIDER_ORDER", "deepinfra,jsc").split(",")
    if name.strip()
]
JSC_RERANKER_API_KEY = getenv_or("JSC_RERANKER_API_KEY") or EVE_JSC_API_KEY
JSC_RERANKER_MODEL_NAME = getenv_or(
    "JSC_RERANKER_MODEL_NAME", "alias-qwen3-4b-reranking"
)
# Rerankers tried in order on the classic answer path, comma-separated. Known
# names: "jsc" (EVE_JSC_BASE_URL plus JSC_RERANKER_API_KEY or EVE_JSC_API_KEY)
# and "deepinfra" (DEEPINFRA_API_TOKEN). Unknown names are skipped with a
# warning, unconfigured providers are skipped. When no provider answers, the
# candidates keep their retrieval order so the answer keeps its sources.
# DeepInfra goes first: JSC /v1/rerank refuses the 25 to 45 long candidates a
# turn sends (HTTP 500), so it stays as the fallback.
DEFAULT_RERANK_PROVIDER_ORDER = "deepinfra,jsc"
RERANK_PROVIDER_ORDER = getenv_or("RERANK_PROVIDER_ORDER", DEFAULT_RERANK_PROVIDER_ORDER)
# Each candidate is sent to the reranker cut to this many characters (0 sends
# the full text). Rerank latency grows with the tokens sent: DeepInfra took
# p50 4.6 s on 43 to 60 full candidates, past the per-attempt cap, and JSC
# answers 500 on long requests. Only the text sent changes, never the list.
RERANK_MAX_CHARS_PER_CANDIDATE = int(getenv_or("RERANK_MAX_CHARS_PER_CANDIDATE", "1500"))

# Ordered EVE endpoint chain, comma-separated llm_type names. Unconfigured
# entries are dropped at resolution time and "fallback" is always appended
# last, so a chain can never end without a last resort.
EVE_ENDPOINT_ORDER = os.getenv("EVE_ENDPOINT_ORDER", "eve_jsc,main,fallback").strip()
EVE_ENDPOINT_COOLDOWN_S = float(os.getenv("EVE_ENDPOINT_COOLDOWN_S", "120"))
# With REDIS_URL set, open endpoint circuits are shared by every worker through
# Valkey (src/core/llm_health.py). False keeps each process on its own breaker.
ENDPOINT_BREAKER_SHARED = os.getenv("ENDPOINT_BREAKER_SHARED", "true").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
# Per-endpoint first-token budgets. RunPod is serverless with 1-3 min cold
# starts; JSC is a warm vLLM. One MODEL_TIMEOUT cannot serve both.
EVE_JSC_TIMEOUT = int(os.getenv("EVE_JSC_TIMEOUT", MODEL_TIMEOUT))
# Mistral Large 4 took about 11 s to its first output and 26 s to answer (measured
# 2026-11-02 with one tool), and the sync path waits for the whole answer.
JSC_LARGE_TIMEOUT = int(getenv_or("JSC_LARGE_TIMEOUT", "60"))
MAIN_MODEL_TIMEOUT = int(os.getenv("MAIN_MODEL_TIMEOUT", "120"))

# Feature flags. A flag names the feature, never the environment it runs in.
# Self-registration is no longer one of them: whether strangers may create an
# account is now a realm / app-client setting at the identity provider, which is
# the only place that can actually open or close registration.
#
# On: GET /models lists the JSC-hosted EVE model first, and the frontend takes the
# first entry as its default. A blank EVE_JSC_BASE_URL wins over the flag: an
# endpoint that is not configured must not be offered, whatever the flag says.
FEATURE_JSC_MODEL = getenv_or("FEATURE_JSC_MODEL").lower() == "true"
# Active health check of the Blablador models (src/services/model_health.py):
# one probe per interval for the whole deployment, with the EVE_JSC_API_KEY.
# A model the last probe found DOWN leaves the endpoint chain and shows as
# unavailable in /models until a probe succeeds. Default off: only "true".
FEATURE_MODEL_HEALTH = getenv_or("FEATURE_MODEL_HEALTH").lower() == "true"
MODEL_HEALTH_INTERVAL_S = max(60, int(getenv_or("MODEL_HEALTH_INTERVAL_S", "900")))
MODEL_HEALTH_TIMEOUT_S = float(getenv_or("MODEL_HEALTH_TIMEOUT_S", "20"))
# At least a day: 0 would make the TTL monitor delete every row at once.
MODEL_HEALTH_RETENTION_DAYS = max(1, int(getenv_or("MODEL_HEALTH_RETENTION_DAYS", "90")))

# Off: POST /mcp-servers and PATCH /mcp-servers/{id} answer 404, as if the routes
# did not exist. Reading and deleting stay open, so a user can still see and drop
# what is already registered. Default on, because local compose and dev register
# servers; the environments that only ever serve the managed EVE retrieve server
# set it to "false". Treat only "false"/"0" (case-insensitively) as off.
FEATURE_MCP_SERVER_REGISTRATION = getenv_or(
    "FEATURE_MCP_SERVER_REGISTRATION", "true"
).lower() not in (
    "false",
    "0",
)

# Off: POST /bug-reports takes any number of reports, BUG_REPORT_MAX_PER_HOUR is
# not read. Default on; local compose and dev set it to "false" to work without
# limits. Treat only "false"/"0" (case-insensitively) as off.
FEATURE_BUG_REPORT_RATE_LIMIT = getenv_or(
    "FEATURE_BUG_REPORT_RATE_LIMIT", "true"
).lower() not in (
    "false",
    "0",
)

MONGO_HOST = os.getenv("MONGO_HOST", "localhost").strip()
MONGO_PORT = int(os.getenv("MONGO_PORT", 27017))
MONGO_USERNAME = os.getenv("MONGO_USERNAME", "").strip()
MONGO_PASSWORD = os.getenv("MONGO_PASSWORD", "").strip()
MONGO_DATABASE = os.getenv("MONGO_DATABASE", "").strip()
MONGO_PARAMS = os.getenv("MONGO_PARAMS", "?authSource=admin").strip()

# ─── Identity provider (OIDC) ─────────────────────────────────────────────────
# The application knows an issuer, an audience and a JWT. Which product answers
# at that issuer (Keycloak locally, Cognito in the cloud) is not its business.
#
#   AUTH_ISSUER   exact value of the ``iss`` claim, and the value the discovery
#                 document must declare as its own ``issuer`` before its
#                 ``jwks_uri`` is trusted.
#   AUTH_CLIENT_ID  the public client the browser signs in with. Used as the
#                 expected audience: present in ``aud`` (Keycloak, via the realm
#                 audience mapper) or equal to the ``client_id`` claim (Cognito
#                 access tokens carry no ``aud`` at all).
#
# Both are required, the way JWT_SECRET_KEY used to be: an application that
# cannot name its issuer and its audience cannot verify a token, and failing at
# import is louder than accepting everything at runtime.
AUTH_ISSUER = os.getenv("AUTH_ISSUER").strip()
AUTH_CLIENT_ID = os.getenv("AUTH_CLIENT_ID").strip()
# Override only when the API audience differs from the browser client id.
AUTH_AUDIENCE = getenv_or("AUTH_AUDIENCE") or AUTH_CLIENT_ID
# Set when the container must reach the provider on an address the issuer does
# not use: local compose fetches from http://keycloak:8080 while the issuer
# stays http://localhost:8080 so browser and backend agree on one ``iss``.
AUTH_DISCOVERY_URL = getenv_or("AUTH_DISCOVERY_URL")
AUTH_JWKS_CACHE_TTL_SECONDS = int(getenv_or("AUTH_JWKS_CACHE_TTL_SECONDS", "3600"))
# Local compose only. Every deployed environment talks https to its provider.
AUTH_ALLOW_INSECURE_HTTP = getenv_or("AUTH_ALLOW_INSECURE_HTTP").lower() == "true"
# Attach a first OIDC identity to the pre-existing EVE account with the same
# verified email. Off means every first sign-in provisions a new account.
AUTH_LINK_BY_VERIFIED_EMAIL = getenv_or(
    "AUTH_LINK_BY_VERIFIED_EMAIL", "true"
).lower() == "true"
# TEMPORARY, deleted with src/routers/migration.py once the production migration
# window closes. Unset means the endpoint answers 503 rather than existing
# quietly: it reads legacy password hashes, so absent configuration is closed.
MIGRATION_SHARED_SECRET = getenv_or("MIGRATION_SHARED_SECRET")
# How many self-registered accounts may use the application without anyone
# approving them. Blank, 0 or negative means unlimited, the same convention
# max_tokens uses in token_rate_limiter. Not a FEATURE_ flag (see the flag
# naming note above): self-registration itself is an identity provider setting,
# this only caps how many of those accounts get a seat automatically.
_signup_auto_approve_limit_raw = getenv_or("SIGNUP_AUTO_APPROVE_LIMIT", "0")
try:
    SIGNUP_AUTO_APPROVE_LIMIT = int(_signup_auto_approve_limit_raw)
except ValueError:
    logging.getLogger(__name__).warning(
        "Ignoring invalid integer value for SIGNUP_AUTO_APPROVE_LIMIT: %r",
        _signup_auto_approve_limit_raw,
    )
    SIGNUP_AUTO_APPROVE_LIMIT = 0
# ──────────────────────────────────────────────────────────────────────────────

SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USERNAME = os.getenv("SMTP_USERNAME", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "").strip()
# From header for mail that leaves through SMTP. Blank means the SMTP path uses
# EMAIL_FROM_ADDRESS like every other transport, which is what local Mailpit
# expects; a relay that only accepts its own mailbox as sender sets it.
SMTP_FROM_ADDRESS = getenv_or("SMTP_FROM_ADDRESS")
# Blank means unset, and src/services/mailer.py refuses to send rather than
# guessing. The old default was noreply@eve-ai.com, a domain nobody here owns:
# it made an unconfigured host look configured, and every message sent from it
# would have been rejected by the receiving side anyway.
EMAIL_FROM_ADDRESS = getenv_or("EMAIL_FROM_ADDRESS")
EMAIL_FROM_NAME = getenv_or("EMAIL_FROM_NAME", "EVE")
# Which transport actually delivers a message. "off" is the default so a host
# that was never configured for mail stays silent instead of failing requests;
# "smtp" uses the block above (local Mailpit on mailcatcher:1025, or a relay);
# "ses" uses Amazon SES v2 with the task role's credentials.
MAIL_TRANSPORT = getenv_or("MAIL_TRANSPORT", "off").lower()
# Optional SES configuration set, which is how bounce and complaint events get
# published. Blank means send without one.
SES_CONFIGURATION_SET = getenv_or("SES_CONFIGURATION_SET")
# Canary routing while MAIL_TRANSPORT is "ses": a recipient whose local part
# contains this tag (case-insensitive, for example "+eve-mail-canary") goes
# through SMTP instead, everybody else stays on SES. Blank matches nobody.
MAIL_CANARY_TAG = getenv_or("MAIL_CANARY_TAG")
# Second chance for mail that leaves through SMTP: "ses" resends a message the
# SMTP path failed on through SES with EMAIL_FROM_ADDRESS. Blank means no
# fallback; any other value logs one ERROR and SMTP sends without a fallback.
MAIL_FALLBACK_TRANSPORT = getenv_or("MAIL_FALLBACK_TRANSPORT").lower()
# Shared secret for /internal/notifications/*, presented by the back office
# after it approves an account. Blank means unset, and those endpoints answer
# 503: an unconfigured door must be closed, not open.
INTERNAL_API_SECRET = getenv_or("INTERNAL_API_SECRET")

FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173").strip()
# Mail templates published as a pack (docs/mail-templates.md). Blank means no
# S3 call at all and every mail renders from src/templates/mail/. The refresh
# runs in the background every MAIL_TEMPLATES_REFRESH_S seconds.
MAIL_TEMPLATES_BUCKET = getenv_or("MAIL_TEMPLATES_BUCKET")
MAIL_TEMPLATES_REFRESH_S = int(getenv_or("MAIL_TEMPLATES_REFRESH_S", "300"))

CORS_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:5173").split(",")
]

# Wiley Scholar Gateway v2 API key, sent as is in the X-API-Key header.
WILEY_AUTH_TOKEN = os.getenv("WILEY_AUTH_TOKEN", "").strip()
# Seconds the whole Wiley MCP call has (initialize plus tool call); past it the
# Wiley half of the retrieval is skipped for the turn.
WILEY_MCP_TIMEOUT_S = float(getenv_or("WILEY_MCP_TIMEOUT_S", "30"))

# Which build is running. The two halves are set at different moments and neither is ever
# required: unset means "unknown", never a crash.
#   APP_GIT_SHA is baked into the image at build time (Dockerfile ARG GIT_SHA), because the
#     image is built once on push to main and promoted by digest without a rebuild.
#   APP_VERSION is injected on the container at deploy time (deploy-ecs.yml), because no
#     version tag exists yet when the image is built.
APP_VERSION = os.getenv("APP_VERSION", "").strip() or "unknown"
APP_GIT_SHA = os.getenv("APP_GIT_SHA", "").strip() or "unknown"
# Which eve-esa-agents ref this image installed. A dev image carries a commit SHA
# of agents main. A release image carries the tag from agents.ref. Baked at build
# time, same moment as APP_GIT_SHA, because staging and prod promote that image
# by digest and never rebuild it.
APP_AGENTS_REF = os.getenv("APP_AGENTS_REF", "").strip() or "unknown"

# Which environment this is. Terraform has always known the answer (var.environment, one of
# dev/staging/prod, with no default), but it used to reach the container collapsed into a
# boolean IS_PROD, so dev and staging were indistinguishable from inside and /health could
# only ever answer "non-prod". The tri-state now travels intact and IS_PROD is derived from
# it, which is the direction that loses no information.
#
# Unknown values read as non-production on purpose: a typo must not silently grant a
# container production behaviour. Terraform validates the value at plan time as well.
_KNOWN_ENVIRONMENTS = ("dev", "staging", "prod")
APP_ENVIRONMENT = getenv_or("APP_ENVIRONMENT").lower()
if APP_ENVIRONMENT and APP_ENVIRONMENT not in _KNOWN_ENVIRONMENTS:
    logging.getLogger(__name__).warning(
        "APP_ENVIRONMENT=%r is not one of %s; treating this as non-production",
        APP_ENVIRONMENT,
        ", ".join(_KNOWN_ENVIRONMENTS),
    )
if not APP_ENVIRONMENT:
    # Transitional: infra still sends IS_PROD until the tfvars change is applied, and the two
    # deploy independently. Delete this branch, and IS_PROD from backend_environment_managed,
    # one release after APP_ENVIRONMENT is live in all three environments.
    _legacy_is_prod = getenv_or("IS_PROD").lower() == "true"
    APP_ENVIRONMENT = "prod" if _legacy_is_prod else "non-prod"

IS_PROD = APP_ENVIRONMENT == "prod"

# Physical Qdrant collection for private user vectors. Derived from
# APP_ENVIRONMENT so every env can share one cluster. Override with
# PRIVATE_COLLECTION_NAME for tests or a controlled cutover.
PRIVATE_COLLECTION_NAME = (
    getenv_or("PRIVATE_COLLECTION_NAME")
    or private_collection_name_for(APP_ENVIRONMENT)
)

SCRAPING_DOG_API_KEY = os.getenv("SCRAPING_DOG_API_KEY", "").strip()

# Optional Redis URL for cross-process cancel/pubsub
REDIS_URL = os.getenv("REDIS_URL", "").strip()

# Langfuse scores (src/services/langfuse_scores.py). Thumbs on a message become
# a score on its trace. Traces reach Langfuse through the OTel collector, not
# from here; these are only for POST /api/public/scores.
# On: thumbs are posted as scores, when the three LANGFUSE_* values below are
# set too. Default off, like FEATURE_JSC_MODEL: only "true" turns it on.
FEATURE_LANGFUSE_SCORES = getenv_or("FEATURE_LANGFUSE_SCORES").lower() == "true"

# On: POST /conversations/{id}/documents attaches files to one conversation, and
# chat in that conversation searches them without the user selecting a
# collection. Off: the route answers 404 and chat ignores attached documents.
# Default off, like FEATURE_JSC_MODEL: only "true" turns it on.
FEATURE_CONVERSATION_DOCUMENTS = (
    getenv_or("FEATURE_CONVERSATION_DOCUMENTS").lower() == "true"
)
# Where the model reads a conversation's documents (see
# conversation_documents.documents_in_sandbox). "sandbox": the parser's
# document.md (or a TXT/MD original as it is) is copied into the sandbox and
# nothing is chunked or embedded. "qdrant": the documents are chunked into the
# conversation's Qdrant collection and the retrieve tool searches them.
# "auto" (default): sandbox where the deep graph runs with a sandbox
# (AGENT_GRAPH_TYPE=deep and SANDBOX_PROVIDER set), qdrant elsewhere.
CONVERSATION_DOCUMENTS_MODE = (getenv_or("CONVERSATION_DOCUMENTS_MODE") or "auto").strip().lower()
# On: POST /conversations/{id}/agui streams an agentic turn as AG-UI 1.0 events
# (src/routers/agui.py). Off: the route answers 404 and the legacy
# stream-generate-agentic route is the only agentic stream. Default off, like
# FEATURE_JSC_MODEL: only "true" turns it on.
FEATURE_AGUI_STREAM = getenv_or("FEATURE_AGUI_STREAM").lower() == "true"
# On: agentic turns hand the model each retrieved passage and STAC item with a
# run-local handle (S1, S2, ...), rewrite the handles the answer cites into [n]
# markers and persist message.metadata.citations and sources_retrieved
# (src/services/sources). Off: the model context, the stream and the stored
# message are unchanged. Default off, like FEATURE_JSC_MODEL.
FEATURE_INLINE_CITATIONS = getenv_or("FEATURE_INLINE_CITATIONS").lower() == "true"

# On: an upload answers 202 with a job id; eve-esa/document-parser parses it (OCR on JSC
# Blablador) through SQS and workers embed the result (src/services/document_ingest.py).
# Off: the request parses in process and answers when it is done. The frontend must show the
# job's progress before this goes on.
FEATURE_BACKGROUND_INGEST = getenv_or("FEATURE_BACKGROUND_INGEST").lower() == "true"
INGEST_POLL_SECONDS = float(getenv_or("INGEST_POLL_SECONDS", "2"))
# SQS on AWS (empty endpoint, task role), ElasticMQ in compose.
SQS_ENDPOINT_URL = getenv_or("SQS_ENDPOINT_URL").strip() or None
SQS_ACCESS_KEY_ID = getenv_or("SQS_ACCESS_KEY_ID").strip() or None
SQS_SECRET_ACCESS_KEY = getenv_or("SQS_SECRET_ACCESS_KEY").strip() or None
SQS_REGION = getenv_or("SQS_REGION", getenv_or("AWS_REGION", "eu-west-1"))
# Queue names (compose) or URLs (AWS, from stacks/app/parser.tf).
PARSE_JOBS_QUEUE = getenv_or("PARSE_JOBS_QUEUE", "parse-jobs")
PARSE_RESULTS_QUEUE = getenv_or("PARSE_RESULTS_QUEUE", "parse-results")
# A job with no final result after this long fails as document_parser_unavailable. It waits
# through queued documents ahead of it, Blablador rate limits and the parser's own retries.
PARSE_TIMEOUT_SECONDS = float(getenv_or("PARSE_TIMEOUT_SECONDS", "3600"))
PARSE_RESULT_CONSUMERS = int(getenv_or("PARSE_RESULT_CONSUMERS", "1"))
# One embedding step (a parsed document's chunks into Qdrant).
INGEST_JOB_TIMEOUT_SECONDS = float(getenv_or("INGEST_JOB_TIMEOUT_SECONDS", "240"))
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "").strip().rstrip("/")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "").strip()

# ─── Agentic pipeline configuration ───────────────────────────────────────────
# MODEL_TIMEOUT (defined above) is the per-step answer generation timeout used
# by the streaming agentic graph. The vars below are specific to the agentic
# pipeline and its MCP tool integrations.

# Override the LLM type for the agentic graph.  Set to "fallback" to force
# Mistral (reliable tool use) regardless of the request's llm_type.
AGENTIC_LLM_TYPE = os.getenv("AGENTIC_LLM_TYPE", "").strip() or None


# Which agent graph to use.  Short names (e.g. "react") resolve to graphs in
# agents.graphs (the eve-esa-agents package).  Dotted paths (e.g.
# "my_package.MyAgent") are imported dynamically for external graphs.
def _normalize_agent_graph_type(raw: str) -> str:
    s = raw.strip().lstrip("\ufeff").strip()
    if (s.startswith('"') and s.endswith('"')) or (
        s.startswith("'") and s.endswith("'")
    ):
        s = s[1:-1].strip()
    return s


AGENT_GRAPH_TYPE = _normalize_agent_graph_type(
    os.getenv("AGENT_GRAPH_TYPE", "react") or "react"
)

# AWS Cognito credentials for AgentCore MCP server authentication.
AGENTCORE_TOKEN_URL = os.getenv("AGENTCORE_TOKEN_URL", "").strip()
AGENTCORE_CLIENT_ID = os.getenv("AGENTCORE_CLIENT_ID", "").strip()
AGENTCORE_CLIENT_SECRET = os.getenv("AGENTCORE_CLIENT_SECRET", "").strip()
MCP_PROXY_BASE_URL = os.getenv("MCP_PROXY_BASE_URL", "").strip()
MCP_PROXY_INTERNAL_BASE_URL = os.getenv("MCP_PROXY_INTERNAL_BASE_URL", "").strip()
MCP_TOOLS_CACHE_TTL = float(os.getenv("MCP_TOOLS_CACHE_TTL", "300"))
# Seconds an MCP server whose tool discovery timed out, could not connect, or
# answered 5xx is skipped by every turn in this process before it is tried again.
MCP_TOOLS_DISCOVERY_FAILURE_TTL = float(
    os.getenv("MCP_TOOLS_DISCOVERY_FAILURE_TTL", "30")
)
# Wall-clock seconds one MCP server's tool discovery may take, from connecting to
# the last tools/list page; past it the server counts as down. The client's own
# timeouts bound each request phase only, and the MCP proxy's SSE pings reset
# the read timeout, so without this a hung server holds the turn indefinitely.
# The MCP lifecycle spec asks for a maximum timeout on every request. Above the
# proxy's upstream init limit, so a cold start (up to ~20 s on AgentCore) loads.
MCP_TOOLS_DISCOVERY_TIMEOUT = float(os.getenv("MCP_TOOLS_DISCOVERY_TIMEOUT", "30"))
# The backend MCP proxy's limits on its calls to the upstream server. Without
# them a hung upstream keeps the proxied request open while FastMCP pings the
# caller. INIT bounds opening the upstream session (each proxied request opens
# one); the other bounds each request, tool calls included. Prod over 30 days:
# proxied tools/list (cold starts included) at most 20.3 s; tool calls p95
# 14.6 s, and over 120 s only search_gdacs_events (up to 760 s) and 3 drought_history.
MCP_PROXY_UPSTREAM_INIT_TIMEOUT = float(
    os.getenv("MCP_PROXY_UPSTREAM_INIT_TIMEOUT", "25")
)
MCP_PROXY_UPSTREAM_TIMEOUT = float(os.getenv("MCP_PROXY_UPSTREAM_TIMEOUT", "120"))
# OpenAI-compatible proxy — upstream base URL (e.g. "https://example.com") and optional API key
OPENAI_PROXY_UPSTREAM_URL = os.getenv("OPENAI_PROXY_UPSTREAM_URL", "").strip()
OPENAI_PROXY_API_KEY = os.getenv("OPENAI_PROXY_API_KEY", "").strip()

# User custom model API keys (BYOM). Stored as an AES-256-GCM envelope-encrypted
# blob on the Mongo row (src/services/custom_model_cipher.py); AWS_REGION and
# AWS_ENDPOINT_URL are also used for the KMS client. CUSTOM_MODEL_SECRET_PREFIX
# is legacy: it only matters for rows that still carry a Secrets Manager
# secret_arn and haven't been swept by migrate_custom_model_secrets yet.
AWS_REGION = os.getenv("AWS_REGION", "eu-central-1").strip()
AWS_ENDPOINT_URL = os.getenv("AWS_ENDPOINT_URL", "").strip() or None
CUSTOM_MODEL_SECRET_PREFIX = os.getenv("CUSTOM_MODEL_SECRET_PREFIX", "eve/dev").strip()
CUSTOM_MODEL_MAX_PER_USER = int(os.getenv("CUSTOM_MODEL_MAX_PER_USER", "10"))
# DEK-wrapping backend for the envelope cipher. KMS wins when both are set.
#   CUSTOM_MODEL_KMS_KEY_ID: a KMS CMK id/ARN/alias (cloud) -- DEKs are wrapped
#     with kms:Encrypt/Decrypt under this key.
#   BYOK_LOCAL_KEK: a static 256-bit key, base64 or hex (local compose/CI, no
#     AWS needed) -- DEKs are wrapped with AES-256-GCM under this key.
CUSTOM_MODEL_KMS_KEY_ID = os.getenv("CUSTOM_MODEL_KMS_KEY_ID", "").strip() or None
BYOK_LOCAL_KEK = os.getenv("BYOK_LOCAL_KEK", "").strip() or None
# ──────────────────────────────────────────────────────────────────────────────

# Self-service API keys (src/services/api_keys.py). Tolerant int parse, same
# convention as SIGNUP_AUTO_APPROVE_LIMIT: an unparsable value is logged and
# ignored rather than crashing startup.
def _tolerant_int_env(name: str, default: int) -> int:
    raw = getenv_or(name, str(default))
    try:
        return int(raw)
    except ValueError:
        logging.getLogger(__name__).warning(
            "Ignoring invalid integer value for %s: %r", name, raw
        )
        return default


# <=0 disables creation entirely (every request answers 409).
API_KEY_MAX_ACTIVE_PER_USER = _tolerant_int_env("API_KEY_MAX_ACTIVE_PER_USER", 10)
# Expiry applied when a create request omits both expires_in_days and
# expires_at. <=0 means "never" (matches the pre-B1 default).
API_KEY_DEFAULT_EXPIRES_IN_DAYS = _tolerant_int_env("API_KEY_DEFAULT_EXPIRES_IN_DAYS", 90)
# <=0 disables the per-user create throttle.
API_KEY_CREATE_MAX_PER_HOUR = _tolerant_int_env("API_KEY_CREATE_MAX_PER_HOUR", 30)

# Days a LangGraph checkpoint is kept in checkpointing_db before the TTL index
# expires it. <=0 disables retention: no TTL index (an existing one is dropped)
# and the purge command does nothing. See src/services/checkpoint_retention.py.
CHECKPOINT_RETENTION_DAYS = _tolerant_int_env("CHECKPOINT_RETENTION_DAYS", 30)
# Not env-configurable: the outer bound on expires_in_days/expires_at, whatever
# the default above is.
API_KEY_MAX_LIFETIME_DAYS = 3650

# Bug reports (src/services/bug_reports.py). Reports per user per rolling hour,
# read only while FEATURE_BUG_REPORT_RATE_LIMIT is on; <=0 means unlimited, as
# for API keys.
BUG_REPORT_MAX_PER_HOUR = _tolerant_int_env("BUG_REPORT_MAX_PER_HOUR", 5)
# Cap on the JSON size of the conversation snapshot stored with a report.
BUG_REPORT_CONVERSATION_MAX_BYTES = _tolerant_int_env(
    "BUG_REPORT_CONVERSATION_MAX_BYTES", 2 * 1024 * 1024
)

# Load shedding (src/services/load_shedding.py). Answer generations one worker
# runs at once; past the cap a new generation answers 429 "overloaded" with
# Retry-After instead of slowing every stream already running. Per worker, so
# the task cap is this times WORKERS. <=0 disables the cap.
# Ingest jobs per web process (src/services/document_ingest.py). 0 runs none here.
INGEST_WORKER_CONCURRENCY = _tolerant_int_env("INGEST_WORKER_CONCURRENCY", 2)
MAX_INFLIGHT_GENERATIONS_PER_WORKER = _tolerant_int_env(
    "MAX_INFLIGHT_GENERATIONS_PER_WORKER", 40
)
# Overall deadline of one classic (non agentic) streamed generation, in seconds.
# A backstop, not a model timeout: it frees the load shedding slot when
# retrieval, embedding or a model hangs, and ends the stream with a timeout
# error. <=0 disables it.
CLASSIC_GENERATION_TIMEOUT = _tolerant_int_env("CLASSIC_GENERATION_TIMEOUT", 300)
# Longest one agentic turn may run, in seconds. Default 4 * AGENTIC_TIMEOUT
# = 480. At 480s the router cancels the stream and the agentic slot warns.
# Added to the sandbox idle window while a turn is in flight (600 + 480).
AGENTIC_TURN_DEADLINE = _tolerant_int_env(
    "AGENTIC_TURN_DEADLINE", 4 * AGENTIC_TIMEOUT
)

# Per-principal request rate limit (src/services/request_rate_limiter.py). One
# token bucket per user and route class in Valkey (REDIS_URL, database 1). Off:
# no Redis client is built and the dependency does nothing.
FEATURE_REQUEST_RATE_LIMIT = getenv_or("FEATURE_REQUEST_RATE_LIMIT").lower() == "true"


def parse_request_rate_limit_mode(raw: str) -> str:
    """shadow evaluates, logs and counts but never refuses; enforce answers 429.

    Anything else is read as shadow, the mode that cannot refuse a request.
    """
    return "enforce" if raw.strip().lower() == "enforce" else "shadow"


REQUEST_RATE_LIMIT_MODE = parse_request_rate_limit_mode(
    getenv_or("REQUEST_RATE_LIMIT_MODE", "shadow")
)
# Rate is tokens per minute, burst the bucket size. REQUEST_RATE_LIMITS
# overrides these per class; rate 0 makes a class unlimited.
DEFAULT_REQUEST_RATE_LIMITS: Dict[str, Dict[str, int]] = {
    "chat": {"rate": 60, "burst": 20},
    "retrieve": {"rate": 120, "burst": 40},
    "proxy": {"rate": 60, "burst": 60},
    "mcp": {"rate": 120, "burst": 40},
    "upload": {"rate": 10, "burst": 10},
    "errlog": {"rate": 30, "burst": 30},
    # Enforced whatever REQUEST_RATE_LIMIT_MODE says (see the limiter).
    "credentials": {"rate": 10, "burst": 5},
}


def parse_request_rate_limits(raw: str) -> Dict[str, Dict[str, int]]:
    """Parse REQUEST_RATE_LIMITS as overrides merged over the defaults per class.

    Tolerant like ``_tolerant_int_env``: a typo in tfvars must not crash every
    worker at import. Invalid JSON, or a value that is not an object, keeps
    the defaults. A known class with an invalid entry keeps its default; an
    unknown class name is ignored, both with a WARNING. Each entry needs an
    integer ``rate`` >= 0 and, when the rate is above 0, an integer
    ``burst`` >= 1; rate 0 makes the class unlimited.
    """
    limits = {k: dict(v) for k, v in DEFAULT_REQUEST_RATE_LIMITS.items()}
    if not raw:
        return limits
    log = logging.getLogger(__name__)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("Ignoring invalid JSON in REQUEST_RATE_LIMITS, keeping defaults")
        return limits
    if not isinstance(parsed, dict):
        log.warning("REQUEST_RATE_LIMITS is not a JSON object, keeping defaults")
        return limits
    for cls, spec in parsed.items():
        if cls not in DEFAULT_REQUEST_RATE_LIMITS:
            log.warning("Ignoring unknown class %r in REQUEST_RATE_LIMITS", cls)
            continue
        rate = spec.get("rate") if isinstance(spec, dict) else None
        burst = spec.get("burst") if isinstance(spec, dict) else None
        valid = (
            isinstance(rate, int)
            and not isinstance(rate, bool)
            and rate >= 0
            and (
                rate == 0
                or (isinstance(burst, int) and not isinstance(burst, bool) and burst >= 1)
            )
        )
        if not valid:
            log.warning(
                "Ignoring invalid REQUEST_RATE_LIMITS entry for class %r, keeping its default",
                cls,
            )
            continue
        limits[cls] = {"rate": rate, "burst": burst if rate else 0}
    return limits


REQUEST_RATE_LIMITS = parse_request_rate_limits(getenv_or("REQUEST_RATE_LIMITS"))
# On a store error the request is allowed (fail open). True answers 503
# limiter_unavailable instead, in enforce mode only.
REQUEST_RATE_LIMIT_FAIL_CLOSED = (
    getenv_or("REQUEST_RATE_LIMIT_FAIL_CLOSED").lower() == "true"
)
# After a store error the worker skips Valkey for this many seconds.
# At least 1: a zero window would make every request of an outage pay the
# store deadline and log its own WARNING.
REQUEST_RATE_LIMIT_SKIP_S = max(1, _tolerant_int_env("REQUEST_RATE_LIMIT_SKIP_S", 30))


def _tolerant_positive_float_env(name: str, default: float) -> float:
    """Like ``_tolerant_int_env`` for a positive, finite number of seconds."""
    raw = getenv_or(name, str(default))
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not math.isfinite(value) or value <= 0:
        logging.getLogger(__name__).warning(
            "Ignoring invalid positive number for %s: %r", name, raw
        )
        return default
    return value


# Seconds a new store connection may take to open: TCP and TLS handshake;
# AUTH and SELECT keep the 0.25 s read timeout. At most 5: every check may
# wait this long on a reconnect.
REQUEST_RATE_LIMIT_CONNECT_S_MAX = 5.0
REQUEST_RATE_LIMIT_CONNECT_S = min(
    REQUEST_RATE_LIMIT_CONNECT_S_MAX,
    _tolerant_positive_float_env("REQUEST_RATE_LIMIT_CONNECT_S", 1.0),
)
# ──────────────────────────────────────────────────────────────────────────────

def redis_client_kwargs() -> Dict[str, Any]:
    """
    Connection kwargs for Redis clients that use blocking pub/sub reads.

    socket_timeout must be None so listen/get_message can wait for the next
    chunk during long RAG/setup phases (default timeouts break SSE streaming).

    health_check_interval is the counterpart of that None: both pub/sub consumers
    (cancel_manager, stream_bus) block on get_message(timeout=None), so a peer
    that dies without sending a FIN would hang the read until TCP keepalive
    noticed. A ping every 30 s of idle surfaces the dead connection and lets
    redis-py reconnect instead of leaving the SSE stream and Stop wedged.
    """
    return {
        "socket_timeout": None,
        "socket_connect_timeout": float(os.getenv("REDIS_CONNECT_TIMEOUT", "10")),
        "health_check_interval": 30,
    }


# S3 / Artifact storage
# S3_ENDPOINT_URL empty -> real AWS S3; set to http://minio:9000 for local MinIO.
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "eve-x-artifacts-local").strip()
S3_REGION = os.getenv("S3_REGION", "eu-central-1").strip()
S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "").strip()
# Dedicated credentials (do not collide with the AWS_* vars used by the CLI).
S3_ACCESS_KEY_ID = os.getenv("S3_ACCESS_KEY_ID", "").strip()
S3_SECRET_ACCESS_KEY = os.getenv("S3_SECRET_ACCESS_KEY", "").strip()
S3_PRESIGN_TTL_SECONDS = int(os.getenv("S3_PRESIGN_TTL_SECONDS", 300))
# S3 client bounds (seconds, total attempts including the first). The calls run
# in the threadpool, so these, not an asyncio deadline, decide how long a hung
# S3 holds a thread.
S3_CONNECT_TIMEOUT_S = float(getenv_or("S3_CONNECT_TIMEOUT_S", "5"))
S3_READ_TIMEOUT_S = float(getenv_or("S3_READ_TIMEOUT_S", "15"))
S3_MAX_ATTEMPTS = int(getenv_or("S3_MAX_ATTEMPTS", "2"))

# Generic artifact knobs, consumed by MCP tool-output ingestion.
ARTIFACT_MAX_BYTES = int(os.getenv("ARTIFACT_MAX_BYTES", 25 * 1024 * 1024))
ARTIFACT_MAX_PER_TOOL_CALL = int(os.getenv("ARTIFACT_MAX_PER_TOOL_CALL", 100))
ARTIFACT_RESOURCE_READ_TIMEOUT_S = int(
    os.getenv("ARTIFACT_RESOURCE_READ_TIMEOUT_S", 30)
)

# User-upload path knobs (POST /artifacts with any allowed file type: images,
# pdf, csv, txt, json, geojson).
# NOTE: the byte cap is named ARTIFACT_UPLOAD_MAX_BYTES rather than
# ARTIFACT_MAX_BYTES because that name is already taken above by the
# unrelated MCP tool-output ingestion cap (different default, different
# purpose); reusing it here would silently couple two independent limits.
ARTIFACT_UPLOAD_ALLOWED_TYPES = [
    t.strip().lower()
    for t in os.getenv(
        "ARTIFACT_UPLOAD_ALLOWED_TYPES", "png,jpeg,webp,gif,pdf,csv,txt,json,geojson"
    ).split(",")
    if t.strip()
]
ARTIFACT_UPLOAD_MAX_BYTES = int(os.getenv("ARTIFACT_UPLOAD_MAX_BYTES", 10 * 1024 * 1024))
ARTIFACT_UPLOADS_PER_DAY = int(os.getenv("ARTIFACT_UPLOADS_PER_DAY", 100))

# User uploads (POST /artifacts). Off by default: an environment whose frontend
# offers attachments sets it to "true" (local compose, dev). Off answers 404;
# reading, listing and the agent's own artifacts are not affected.
FEATURE_ARTIFACT_UPLOADS = getenv_or("FEATURE_ARTIFACT_UPLOADS").lower() == "true"

# Per-user object storage. Counting is always on. This flag only turns on
# refusals and the storage_quota_exceeded notice. The cap for each plan is
# FREE_STORAGE_GB, PRO_STORAGE_GB, PRO_PLUS_STORAGE_GB and ULTRA_STORAGE_GB,
# read where the quota is checked so a test can set them without a reload.
FEATURE_STORAGE_QUOTA = getenv_or("FEATURE_STORAGE_QUOTA").lower() == "true"

# Conversation files and sandbox API (GET /conversations/{id}/files,
# /conversations/{id}/sandbox and /sandbox/files). Read-only today. It shows
# sandbox internals, so it is off by default and on only where an environment
# opts in (dev). Off answers 404 and the routes are left out of the schema.
FEATURE_SANDBOX_API = getenv_or("FEATURE_SANDBOX_API").lower() == "true"

# Per-user credentials for toolkits whose global row declares `user_credentials`.
# Off leaves the routes out of the schema, answers 404 (except a delete of a row
# the user already stored) and sends no user header upstream.
FEATURE_TOOLKIT_CREDENTIALS = (
    getenv_or("FEATURE_TOOLKIT_CREDENTIALS").lower() == "true"
)

# Curated image catalog (demo). When enabled, a small static catalog of images
# is offered to the answer-generation prompt so the model can embed them as
# markdown. Disabled -> the composed generation prompts are byte-identical to
# the catalog-free behaviour. Treat only "false"/"0" (case-insensitively) as off.
FEATURE_IMAGE_CATALOG = getenv_or(
    "FEATURE_IMAGE_CATALOG", getenv_or("IMAGE_CATALOG_ENABLED", "true")
).lower() not in (
    "false",
    "0",
)
_DEFAULT_IMAGE_CATALOG_PATH = os.path.join(
    os.path.dirname(__file__), "templates", "image_catalog.yaml"
)
IMAGE_CATALOG_PATH = (
    os.getenv("IMAGE_CATALOG_PATH", "").strip() or _DEFAULT_IMAGE_CATALOG_PATH
)

# Client libraries that log every request (httpx prints each LLM, Qdrant and MCP
# URL at INFO) or every command body (pymongo prints the key_hash filter of each
# API key lookup and whole user documents at DEBUG). Held at WARNING whatever
# LOG_LEVEL says.
NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "pymongo",
    "botocore",
    "boto3",
    "openai",
    "mcp",
)


def resolve_log_level(value: Optional[str] = None) -> int:
    """Map a LOG_LEVEL string (name or number) to a logging level, INFO if unset or unknown."""
    raw = (os.getenv("LOG_LEVEL", "") if value is None else value).strip().upper()
    if not raw:
        return logging.INFO
    if raw.isdigit():
        return int(raw)
    level = logging.getLevelName(raw)
    return level if isinstance(level, int) else logging.INFO


LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
# With telemetry on, LoggingInstrumentor puts the ids on every record, so a
# console line can be matched to its trace in the observability UI.
LOG_FORMAT_WITH_TRACE = (
    "%(asctime)s - %(name)s - %(levelname)s"
    " [trace_id=%(otelTraceID)s span_id=%(otelSpanID)s] - %(message)s"
)
# Loggers whose handlers are set up by the server process, not by us.
SERVER_LOGGERS = (
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
    "gunicorn.error",
    "gunicorn.access",
)


def _attach_redaction(handler: logging.Handler) -> None:
    from src.observability.redaction import RedactionFilter

    if not any(isinstance(f, RedactionFilter) for f in handler.filters):
        handler.addFilter(RedactionFilter())


def configure_logging(level: Optional[int] = None):
    """Configure logging for the entire application.

    ``level`` wins when given; otherwise the ``LOG_LEVEL`` environment variable
    decides, default INFO. ``LOG_LEVEL=DEBUG`` brings back the old verbose
    output for application loggers; :data:`NOISY_LOGGERS` stay at WARNING.

    Every handler on the root logger and on the server loggers gets a
    redaction filter. With telemetry on (``init_telemetry`` ran first), the
    console format carries the trace and span ids.
    """
    from src.observability import is_enabled as telemetry_enabled

    if level is None:
        level = resolve_log_level()

    root_logger = logging.getLogger()
    # The OTLP handler installed by init_telemetry does not count: the console
    # handler is still needed next to it.
    own_handlers = [h for h in root_logger.handlers if not getattr(h, "_eve_otel", False)]
    if not own_handlers:
        formatter = logging.Formatter(
            LOG_FORMAT_WITH_TRACE if telemetry_enabled() else LOG_FORMAT
        )
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
    root_logger.setLevel(level)

    # Outside the handler guard so it holds however logging was set up.
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    handlers = list(root_logger.handlers)
    for name in SERVER_LOGGERS:
        handlers.extend(logging.getLogger(name).handlers)
    for handler in handlers:
        # pytest's capture handlers are left alone so caplog sees raw records.
        if type(handler).__module__.startswith("_pytest"):
            continue
        _attach_redaction(handler)


class Config:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as file:
            loaded = yaml.safe_load(file) or {}
            self.config = loaded if isinstance(loaded, dict) else {}
        self._apply_token_rate_limit_env_overrides()

    @staticmethod
    def _parse_bool_env(env_name: str) -> Optional[bool]:
        raw = os.getenv(env_name)
        if raw is None:
            return None
        value = raw.strip().lower()
        if value in {"1", "true", "yes", "on"}:
            return True
        if value in {"0", "false", "no", "off"}:
            return False
        logging.warning("Ignoring invalid boolean value for %s.", env_name)
        return None

    @staticmethod
    def _parse_int_env(env_name: str) -> Optional[int]:
        raw = os.getenv(env_name)
        if raw is None or not raw.strip():
            return None
        try:
            return int(raw.strip())
        except ValueError:
            logging.warning("Ignoring invalid integer value for %s.", env_name)
            return None

    @staticmethod
    def _parse_json_object_env(env_name: str) -> Optional[Dict[str, Any]]:
        raw = os.getenv(env_name)
        if raw is None or not raw.strip():
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            logging.warning("Ignoring invalid JSON value for %s.", env_name)
            return None
        if not isinstance(parsed, dict):
            logging.warning("Ignoring non-object JSON value for %s.", env_name)
            return None
        return parsed

    @staticmethod
    def _merge_flat_group_env(
        groups: Dict[str, Any], env_prefix: str, group_key: str, default_label: str
    ) -> None:
        max_tokens = Config._parse_int_env(f"{env_prefix}_TOKENS")
        period_months = Config._parse_int_env(f"{env_prefix}_PERIOD_MONTHS")
        if max_tokens is None and period_months is None:
            return

        existing = groups.get(group_key)
        group = dict(existing) if isinstance(existing, dict) else {}
        group.setdefault("label", default_label)
        if max_tokens is not None:
            group["max_tokens"] = max_tokens
        if period_months is not None:
            group["period_months"] = period_months
        groups[group_key] = group

    def _apply_token_rate_limit_env_overrides(self) -> None:
        token_cfg = self.config.get("token_rate_limit")
        token_cfg = dict(token_cfg) if isinstance(token_cfg, dict) else {}

        # Transitional: the old name is still what the deployed tfvars send, and infra and
        # code deploy independently. Drop the fallback one release after the rename lands.
        enabled = self._parse_bool_env("FEATURE_TOKEN_RATE_LIMIT")
        if enabled is None:
            enabled = self._parse_bool_env("TOKEN_RATE_LIMIT_ENABLED")
        if enabled is not None:
            token_cfg["enabled"] = enabled

        default_group = os.getenv("TOKEN_RATE_LIMIT_DEFAULT_GROUP")
        if default_group is not None and default_group.strip():
            token_cfg["default_group"] = default_group.strip()

        aliases = token_cfg.get("aliases")
        aliases = dict(aliases) if isinstance(aliases, dict) else {}
        aliases_override = self._parse_json_object_env("TOKEN_RATE_LIMIT_ALIASES")
        if aliases_override is not None:
            aliases = {str(key): str(value) for key, value in aliases_override.items()}
        if aliases:
            token_cfg["aliases"] = aliases

        groups = token_cfg.get("groups")
        groups = dict(groups) if isinstance(groups, dict) else {}
        groups_override = self._parse_json_object_env("TOKEN_RATE_LIMIT_GROUPS")
        if groups_override is not None:
            groups = groups_override

        self._merge_flat_group_env(groups, "FREE", "free", "Free")
        self._merge_flat_group_env(groups, "PRO", "pro", "Pro")
        self._merge_flat_group_env(groups, "PRO_PLUS", "pro_plus", "Pro+")
        self._merge_flat_group_env(groups, "ULTRA", "ultra", "Ultra")

        if groups:
            token_cfg["groups"] = groups
        else:
            token_cfg.pop("groups", None)

        if token_cfg:
            self.config["token_rate_limit"] = token_cfg

    def get(self, *keys, default=None):
        """Generalized method to get a value from a nested dictionary."""
        value = self.config
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default

    # MCP
    def get_mcp_servers(self) -> Dict[str, Dict[str, Any]]:
        """Get dictionary of configured MCP servers for MultiServerMCPClient."""
        servers = self.get("mcp", "servers", default={})
        if not servers:
            # Fallback to legacy single server configuration
            legacy_url = self.get("mcp", "server_url")
            legacy_headers = self.get("mcp", "headers", default={})
            if legacy_url:
                return {
                    "legacy-server": {
                        "url": legacy_url,
                        "transport": "streamable_http",
                        "headers": legacy_headers,
                        "enabled": True,
                    }
                }
        return servers


# Expose a module-level config instance for convenient imports
# Allow overriding the config file location via EVE_CONFIG_PATH
CONFIG_PATH = os.getenv("EVE_CONFIG_PATH", "config.yaml")
config = Config(CONFIG_PATH)
