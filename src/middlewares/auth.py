import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.database.models.api_key import ApiKey
from src.database.models.user import User
from src.observability.context import note_auth_failure
from src.services.api_key_usage import set_calling_key
from src.services.approval import (
    PENDING_APPROVAL_DETAIL,
    ApprovalPending,
    assert_approved_doc,
    assert_user_approved,
)
from src.services.identity import resolve_user_id
from src.services.mcp.toolkit_pass import is_toolkit_pass, verify_toolkit_pass
from src.services.oidc import IdentityProviderUnavailable, verify_access_token
from src.utils.error_logger import set_api_key_context, set_user_context

logger = logging.getLogger(__name__)

# Values of ``eve.auth.failure`` on the server span.
AUTH_FAILURE_MISSING = "missing_credentials"
AUTH_FAILURE_API_KEY = "api_key_invalid"
AUTH_FAILURE_TOOLKIT_PASS = "toolkit_pass_invalid"
AUTH_FAILURE_EXPIRED = "token_expired"
AUTH_FAILURE_TOKEN = "token_invalid"
AUTH_FAILURE_NO_USER = "user_not_found"
AUTH_FAILURE_PENDING = "pending_approval"

class UserNotFound(PermissionError):
    """The credential is valid but its user no longer exists."""

def auth_failure_reason(exc: BaseException, token: Optional[str]) -> str:
    """Why *token* was refused, from the exception and the kind of credential.

    The exception's text is not read: the client sees it, so it may change.
    """
    if isinstance(exc, ApprovalPending):
        return AUTH_FAILURE_PENDING
    if isinstance(exc, UserNotFound):
        return AUTH_FAILURE_NO_USER
    if not token:
        return AUTH_FAILURE_MISSING
    if token.startswith("eve_"):
        return AUTH_FAILURE_API_KEY
    if is_toolkit_pass(token):
        return AUTH_FAILURE_TOOLKIT_PASS
    if isinstance(exc.__cause__, jwt.ExpiredSignatureError):
        return AUTH_FAILURE_EXPIRED
    return AUTH_FAILURE_TOKEN

class _BearerSecurity(HTTPBearer):
    """``HTTPBearer`` that notes a request sent without a bearer credential."""

    async def __call__(self, request: Request) -> Optional[HTTPAuthorizationCredentials]:
        try:
            return await super().__call__(request)
        except HTTPException:
            note_auth_failure(AUTH_FAILURE_MISSING)
            raise

# The scheme name is the OpenAPI key; the class name would change it.
security = _BearerSecurity(scheme_name="HTTPBearer")

_API_KEY_RE = re.compile(r"^eve_[0-9a-f]{64}$")

# How the caller proved who they are. Two ways, and there is no third: an
# ``eve_`` API key issued by this application, or an access token from the
# identity provider. The application signs nothing itself any more.
AUTH_TYPE_API_KEY = "api_key"
AUTH_TYPE_OIDC = "oidc"

# caller_type values used by proxy usage tracking / back-office stats. This is a
# persisted analytics dimension, so it names what the caller IS (a human session
# or a machine key) rather than which protocol they arrived on: renaming "login"
# to "oidc" would zero an existing back-office series to say the same thing.
CALLER_TYPE_LOGIN = "login"          # human session, provider access token
CALLER_TYPE_API_KEY = "api_key"      # programmatic ``eve_`` API key


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity resolved from a bearer token.

    Carries enough to attribute proxy usage in the back office: the stable
    ``user_id``, how they authenticated (``auth_type``), and — for API keys —
    which key (``api_key_id``) so usage can be broken down per key.
    """

    user_id: str
    auth_type: str  # AUTH_TYPE_OIDC | AUTH_TYPE_API_KEY
    api_key_id: Optional[str] = None

    def caller_type(self) -> str:
        """Map this principal to a back-office ``caller_type`` dimension."""
        return (
            CALLER_TYPE_API_KEY
            if self.auth_type == AUTH_TYPE_API_KEY
            else CALLER_TYPE_LOGIN
        )


async def _verify_api_key(token: str) -> tuple[str, str]:
    """Validate an ``eve_`` API key, stamp ``last_used_at``, return ``(user_id, key_id)``.

    Raises ``PermissionError`` on any failure so callers can decide whether to
    surface it as an ``HTTPException`` or propagate it as a plain exception.
    """
    if not _API_KEY_RE.fullmatch(token):
        raise PermissionError("Invalid API key format")
    key_hash = hashlib.sha256(token.encode()).hexdigest()
    now = datetime.now(timezone.utc)
    doc = await ApiKey.get_collection().find_one_and_update(
        {
            "key_hash": key_hash,
            "revoked_at": None,
            "$or": [
                {"expires_at": None},
                {"expires_at": {"$gt": now}},
            ],
        },
        {"$set": {"last_used_at": now}},
        projection={"user_id": 1},
    )
    if doc is None:
        raise PermissionError("Invalid or revoked API key")
    return str(doc["user_id"]), str(doc["_id"])


async def _get_user_from_api_key(token: str) -> tuple[User, str]:
    try:
        user_id, key_id = await _verify_api_key(token)
    except PermissionError as exc:
        note_auth_failure(auth_failure_reason(exc, token))
        raise HTTPException(status_code=401, detail=str(exc))
    user = await User.find_by_id(user_id)
    if not user:
        note_auth_failure(AUTH_FAILURE_NO_USER)
        raise HTTPException(status_code=401, detail="User not found")
    # Raised, not mapped here: get_auth_context turns it into the one 403 body
    # every entry point answers with, so the shape is written down once.
    assert_approved_doc(user)
    return user, key_id


async def resolve_principal_from_bearer_token(token: str) -> Principal:
    """Resolve a raw bearer token to a :class:`Principal`.

    One path per credential kind and nothing else: an ``eve_`` prefix is an API
    key, anything else is an identity-provider access token.

    Used by ASGI proxy middleware that cannot use FastAPI ``Depends``.
    Raises ``PermissionError`` on any auth failure.
    """
    if token.startswith("eve_"):
        user_id, api_key_id = await _verify_api_key(token)
        await assert_user_approved(user_id)
        return Principal(
            user_id=user_id, auth_type=AUTH_TYPE_API_KEY, api_key_id=api_key_id
        )

    if is_toolkit_pass(token):
        # Only resolve_toolkit_principal takes it: /mcp/* and POST /retrieve.
        raise PermissionError("A toolkit pass is accepted only for toolkit calls")
    claims = await verify_access_token(token)
    user_id = await resolve_user_id(claims, token)
    await assert_user_approved(user_id)
    return Principal(user_id=user_id, auth_type=AUTH_TYPE_OIDC)


async def resolve_toolkit_principal(token: str) -> Principal:
    """:func:`resolve_principal_from_bearer_token` that also takes a toolkit pass.

    Only for the two places a turn's toolkit calls arrive at: the MCP gateway
    (``/mcp/*``) and ``POST /retrieve``. Everywhere else a pass is refused,
    because ``verify_access_token`` does not take it.
    """
    if not is_toolkit_pass(token):
        return await resolve_principal_from_bearer_token(token)
    user_id = verify_toolkit_pass(token).user_id
    await assert_user_approved(user_id)
    return Principal(user_id=user_id, auth_type=AUTH_TYPE_OIDC)


def note_refused_request(exc: BaseException, scope: dict) -> None:
    """:func:`note_auth_failure` for the ASGI dispatchers, which hold only the scope."""
    headers = dict(scope.get("headers") or [])
    token = extract_bearer_token(headers.get(b"authorization", b"").decode("latin-1"))
    note_auth_failure(auth_failure_reason(exc, token))

def extract_bearer_token(authorization_header: Optional[str]) -> Optional[str]:
    """Parse a raw ``Authorization`` header value into the credential token.

    Accepts provider access tokens and ``eve_`` API keys. Returns ``None`` when
    the header is missing or not ``Bearer <token>``.
    """
    if not authorization_header:
        return None
    scheme, _, token = authorization_header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    return token


async def get_bearer_token(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> str:
    """FastAPI dependency: required bearer credential (access token or API key)."""
    return credentials.credentials


@dataclass(frozen=True)
class AuthContext:
    """Who is calling, resolved once per request.

    ``principal.api_key_id`` is ``None`` for an identity-provider session and
    set for an ``eve_`` key: the API-key routes need it to attribute
    provenance (who created a new key) and to mark ``is_current`` on a list.
    """

    user: User
    principal: Principal


async def get_auth_context(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> AuthContext:
    token = credentials.credentials
    set_calling_key(None)
    try:
        if token.startswith("eve_"):
            user, key_id = await _get_user_from_api_key(token)
            set_calling_key(key_id)
            # Model calls in this request record which key paid for them.
            set_api_key_context(key_id)
            set_user_context(user.id)
            return AuthContext(user, Principal(user.id, AUTH_TYPE_API_KEY, key_id))

        # The resolver raises PermissionError, which FastAPI has no handler for: left
        # unhandled every rejected token would answer 500 instead of 401.
        principal = await resolve_principal_from_bearer_token(token)
        set_api_key_context(principal.api_key_id)
    except ApprovalPending as exc:
        note_auth_failure(auth_failure_reason(exc, token))
        # Before the PermissionError branch on purpose: 401 would loop the
        # browser through a sign-in that cannot fix anything.
        raise HTTPException(
            status_code=403,
            detail=PENDING_APPROVAL_DETAIL,
        )
    except PermissionError as exc:
        note_auth_failure(auth_failure_reason(exc, token))
        raise HTTPException(status_code=401, detail=str(exc))
    except IdentityProviderUnavailable as exc:
        # The provider is down, the credential is not wrong. A 401 here would
        # send every signed-in user through a sign-in that cannot complete.
        logger.warning("Identity provider unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="Identity provider unavailable")

    user = await User.find_by_id(principal.user_id)
    if not user:
        # A first sign-in inserts the user in this same request, and a
        # secondary may not hold the row yet: ask the primary before a 401.
        user = await User.find_by_id_on_primary(principal.user_id)
    if not user:
        note_auth_failure(AUTH_FAILURE_NO_USER)
        raise HTTPException(status_code=401, detail="User not found")
    # Model calls and error logs in this request carry the user.
    set_user_context(user.id)
    return AuthContext(user, principal)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> User:
    """Thin wrapper over :func:`get_auth_context` for routes that need only the user.

    A route depends on one of the two, never both: calling both would stamp
    ``last_used_at`` on the calling key twice.
    """
    return (await get_auth_context(credentials)).user


async def get_toolkit_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> User:
    """:func:`get_current_user` that also takes a turn's toolkit pass."""
    token = credentials.credentials
    if not is_toolkit_pass(token):
        return await get_current_user(credentials)
    try:
        principal = await resolve_toolkit_principal(token)
    except ApprovalPending as exc:
        note_auth_failure(auth_failure_reason(exc, token))
        raise HTTPException(status_code=403, detail=PENDING_APPROVAL_DETAIL)
    except PermissionError as exc:
        note_auth_failure(auth_failure_reason(exc, token))
        raise HTTPException(status_code=401, detail=str(exc))
    user = await User.find_by_id(principal.user_id)
    if not user:
        # A secondary may not hold the row yet, as in get_auth_context.
        user = await User.find_by_id_on_primary(principal.user_id)
    if not user:
        note_auth_failure(AUTH_FAILURE_NO_USER)
        raise HTTPException(status_code=401, detail="User not found")
    # Model calls (the /retrieve requery), error logs and traces carry the user.
    set_user_context(user.id)
    return user
