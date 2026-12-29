"""A signed pass that keeps a turn's toolkit calls authorised until the turn ends.

A turn calls its toolkits through this backend's own MCP gateway. It used to
send the login token the browser posted the message with. That token is not
renewed during a turn, so one that expired midway made the gateway refuse every
later call, including the ``tools/list`` the MCP client sends after a tool has
answered, which threw the finished result away.

The pass carries the user id, the turn id (the message id), its scope and its
expiry, signed with ``TOOLKIT_PASS_SECRET`` (HMAC-SHA256). Any worker checks it
without a lookup. It lives for ``AGENTIC_TURN_DEADLINE`` plus a margin.

Only the MCP gateway (``/mcp/*``) and ``POST /retrieve`` accept it: the gateway
forwards it to ``eve_retrieval`` as ``X-EVE-Token``, and that server calls
``/retrieve`` back with it. Every other route answers 401, so unlike the login
token it cannot create API keys or read conversations.

It is not revoked: a user who signs out during a turn keeps toolkit access until
the pass expires. Two turns of one user share a cached MCP client and its
header, so the newer pass replaces the older one on that client.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import secrets
import time
from dataclasses import dataclass
from typing import Optional

from src.config import AGENTIC_TURN_DEADLINE, TOOLKIT_PASS_SECRET
from src.services.mcp.proxy_url import mcp_gateway_configured
from src.utils.error_logger import message_id_context

logger = logging.getLogger(__name__)

PASS_PREFIX = "evepass_"
SCOPE = "toolkit"
# Covers the time between issuing the pass and the start of the turn's own
# deadline, and clock skew between workers.
MARGIN_S = 60
# A shorter secret is treated as unset: an HMAC key should be at least as long
# as its output.
MIN_SECRET_LENGTH = 32
_MAX_TOKEN_LENGTH = 1024

_warned_unset = False


@dataclass(frozen=True)
class ToolkitPassClaims:
    user_id: str
    turn_id: str
    expires_at: int


def is_toolkit_pass(token: str) -> bool:
    return token.startswith(PASS_PREFIX)


def _secret() -> Optional[bytes]:
    if len(TOOLKIT_PASS_SECRET) < MIN_SECRET_LENGTH:
        return None
    return TOOLKIT_PASS_SECRET.encode()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(secret: bytes, body: str) -> str:
    return _b64(hmac.new(secret, f"{PASS_PREFIX}{body}".encode(), hashlib.sha256).digest())


def lifetime_s() -> int:
    """How long a pass lives: the longest a turn may run, plus a margin."""
    return max(AGENTIC_TURN_DEADLINE, 0) + MARGIN_S


def issue_toolkit_pass(user_id: str, turn_id: str, *, now: Optional[float] = None) -> Optional[str]:
    """A new pass, or None when ``TOOLKIT_PASS_SECRET`` is not set."""
    secret = _secret()
    if secret is None:
        return None
    issued = int(time.time() if now is None else now)
    claims = {"u": str(user_id), "t": str(turn_id), "s": SCOPE, "exp": issued + lifetime_s()}
    body = _b64(json.dumps(claims, separators=(",", ":"), sort_keys=True).encode())
    return f"{PASS_PREFIX}{body}.{_sign(secret, body)}"


def verify_toolkit_pass(token: str, *, now: Optional[float] = None) -> ToolkitPassClaims:
    """The claims of a valid pass. Raises ``PermissionError`` otherwise."""
    secret = _secret()
    if secret is None:
        raise PermissionError("Toolkit passes are not enabled")
    if not is_toolkit_pass(token) or len(token) > _MAX_TOKEN_LENGTH:
        raise PermissionError("Invalid toolkit pass")
    body, _, signature = token[len(PASS_PREFIX):].partition(".")
    if not body or not signature or not hmac.compare_digest(signature, _sign(secret, body)):
        raise PermissionError("Invalid toolkit pass")
    try:
        claims = json.loads(_unb64(body))
    except (binascii.Error, ValueError):
        raise PermissionError("Invalid toolkit pass") from None
    if not isinstance(claims, dict) or claims.get("s") != SCOPE:
        raise PermissionError("Invalid toolkit pass")
    user_id, turn_id, expires_at = claims.get("u"), claims.get("t"), claims.get("exp")
    if not isinstance(user_id, str) or not user_id or not isinstance(expires_at, int):
        raise PermissionError("Invalid toolkit pass")
    if expires_at <= (time.time() if now is None else now):
        raise PermissionError("Expired toolkit pass")
    return ToolkitPassClaims(user_id=user_id, turn_id=str(turn_id or ""), expires_at=expires_at)


def toolkit_token_for_turn(
    bearer_token: Optional[str], user_id: Optional[str]
) -> Optional[str]:
    """The credential this turn sends to the MCP gateway.

    A new pass for a login session. An ``eve_`` key is returned as it is: it
    does not expire midway, and usage is counted per key. So is any token when
    no gateway is configured, or when ``TOOLKIT_PASS_SECRET`` is unset: the
    login token then works until it expires, as before.
    """
    global _warned_unset
    if not bearer_token or not user_id or bearer_token.startswith("eve_"):
        return bearer_token
    if is_toolkit_pass(bearer_token):
        return bearer_token
    if not mcp_gateway_configured():
        return bearer_token
    turn_id = message_id_context.get() or secrets.token_hex(12)
    token = issue_toolkit_pass(user_id, turn_id)
    if token is None:
        if not _warned_unset:
            _warned_unset = True
            # No value in the message: CodeQL reads anything named *SECRET* as one.
            logger.warning(
                "toolkit_pass.disabled reason=TOOLKIT_PASS_SECRET unset or too short "
                "action=using the login token"
            )
        return bearer_token
    return token
