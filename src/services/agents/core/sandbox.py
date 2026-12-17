"""Sandbox providers for one agent turn.

Every setting this service owns starts with ``SANDBOX_``. ``SANDBOX_PROVIDER``
picks the row. Values are read when a turn starts, not at import time, so a
``.env`` loaded later still applies. Credentials a provider SDK already reads
stay on that SDK's own names.

``none`` and an unset provider start nothing. ``open_sandbox`` / ``close_sandbox``
are the turn with no conversation: the handle is destroyed when the turn ends,
including when the turn fails. A conversation reuses one sandbox; that lifetime
lives in ``sandbox_pool``.

AgentCore's ``sessionTimeoutSeconds`` is a hard cap. Activity does not extend
it, and nothing in the API renews it, so a reused session is replaced before
the cap can cut a turn off. The cap is 28,800 seconds.
https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_StartCodeInterpreterSession.html

OpenSandbox ``renew`` sets the expiry to now plus the duration given, so the
idle timer and the in-turn window are the same call.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import re
import shlex
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from src.config import AGENTIC_TURN_DEADLINE

logger = logging.getLogger(__name__)

_PROVIDER_ENV = "SANDBOX_PROVIDER"
_AGENTCORE_TTL_MAX = 28800
_REUSE_MARGIN_S = 60
_DEFAULT_AGENTCORE_ID = "aws.codeinterpreter.v1"
# bedrock_agentcore builds its data plane client with Config(read_timeout=300).
# A command must end, and its reply arrive, before that. The margin covers the
# 5 seconds GNU ``timeout`` waits before SIGKILL plus the reply itself.
_AGENTCORE_READ_TIMEOUT_S = 300
_COMMAND_TIMEOUT_MARGIN_S = 30
_COMMAND_TIMEOUT_MAX_S = _AGENTCORE_READ_TIMEOUT_S - _COMMAND_TIMEOUT_MARGIN_S
_COMMAND_TIMEOUT_DEFAULT_S = 240
# AgentCoreSandbox.execute turns any exception into this prefix plus its text.
# A read timeout reads "Read timeout on endpoint URL" (botocore, before the
# reply) or "...: Read timed out." (urllib3, while the reply stream is read).
# tests/test_sandbox_command_timeout.py raises both through the real classes.
_COMMAND_ERROR_PREFIX = "Error executing command: "
_READ_TIMEOUT_TEXTS = ("Read timeout on endpoint URL", "Read timed out.")
# Exit codes of a command GNU ``timeout`` stopped: SIGTERM, then SIGKILL.
_COMMAND_TIMEOUT_EXIT_CODES = (124, 137)
_INVOKE_EVENT = "bedrock-agentcore.InvokeCodeInterpreter"
_COMMAND_CALL_KEY = "eve_sandbox_command_call"
_DEFAULT_OPENSANDBOX_IMAGE = "python:3.12"
_SKILLS_PREFIX = "/skills/"
_CONVERSATION_HISTORY = "/conversation_history/"
_LARGE_TOOL_RESULTS = "/large_tool_results/"
# writeFiles stores these under the session cwd. The shell rewrite points a
# command at that directory. Longest prefix first, and none has a trailing
# slash, so ``/skills`` itself is covered. A raw replace of ``/skills`` would
# rewrite the suffix of ``/large_tool_results/skills_1``. ``/artifacts`` is
# an MCP file stored for this conversation.
_SHELL_PREFIXES = ("/large_tool_results", "/artifacts", "/skills")


# OpenSandbox logs every failed endpoint lookup at WARNING before it raises,
# including the 404 for a sandbox that expired or was removed. Reattach and
# kill expect that answer and log it themselves at INFO with ids only.
_OPENSANDBOX_SDK_LOGGER = "opensandbox.sync.adapters.sandboxes_adapter"
_OPENSANDBOX_GONE_LINE = re.compile(
    r"\bsandbox \S+ not found\b|\bHTTP 4(04|10)\b", re.IGNORECASE
)
_expect_gone: ContextVar[bool] = ContextVar("sandbox_expect_gone", default=False)


class _GoneLookupFilter(logging.Filter):
    """Drop the SDK's WARNING for a gone sandbox, only inside our attach.

    Outside ``_attach_opensandbox`` every line passes. Inside it, a timeout, a
    5xx or an auth error keeps its WARNING. The readiness 404 the SDK retries
    while a pod has no IP yet is not a gone sandbox and also keeps it.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if not _expect_gone.get():
            return True
        message = record.getMessage()
        if not message.startswith("Failed to retrieve sandbox endpoint"):
            return True
        if "POD_IP_NOT_AVAILABLE" in message:
            return True
        return _OPENSANDBOX_GONE_LINE.search(message) is None


# The SDK transport logs each retry at WARNING, also while execd starts and
# the readiness ping meets a closed connection. Inside our create and connect
# calls (which run that ping) a retry is expected, and retries that run out
# raise and are logged once at WARNING by ``_start_opensandbox`` or
# ``_attach_opensandbox``. Everywhere else (command runs, file uploads inside
# a tool call) a retry keeps its WARNING, so an outage mid-turn still shows.
_OPENSANDBOX_RETRY_LOGGERS = (
    "opensandbox.transport._sync_retry",
    "opensandbox.transport._async_retry",
)
_quiet_retries: ContextVar[bool] = ContextVar("sandbox_quiet_retries", default=False)


class _RetryAsInfoFilter(logging.Filter):
    """Log the SDK's ``retrying ...`` lines at INFO inside create and connect."""

    def filter(self, record: logging.LogRecord) -> bool:
        if (
            _quiet_retries.get()
            and record.levelno == logging.WARNING
            and str(record.msg).startswith("retrying ")
        ):
            record.levelno = logging.INFO
            record.levelname = logging.getLevelName(logging.INFO)
        return True


# A user Stop cancels the tool call while the SDK thread still streams the
# command; the closed HTTP stream then fails the read (``Errno 9``) and the
# SDK logs ERROR "Failed to run command". ``asyncio.to_thread`` copies the
# context, so the thread holds the turn's Stop binding and sees an event set
# after it started. A Stop is not an error; without one the ERROR stays.
_OPENSANDBOX_COMMAND_LOGGERS = (
    "opensandbox.sync.adapters.command_adapter",
    "opensandbox.adapters.command_adapter",
)
_COMMAND_FAILED = "Failed to run command"


class _StoppedCommandFilter(logging.Filter):
    """Log a command failure caused by a user Stop at INFO, with the reason."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno < logging.WARNING or record.msg != _COMMAND_FAILED:
            return True
        from src.observability.context import stop_requested

        if not stop_requested():
            return True
        exc = record.exc_info[1] if record.exc_info else None
        record.msg = "%s: turn stopped by the user reason=stop error=%s"
        record.args = (_COMMAND_FAILED, type(exc).__name__ if exc else "none")
        record.exc_info = None
        record.exc_text = None
        record.levelno = logging.INFO
        record.levelname = logging.getLevelName(logging.INFO)
        return True


# The AgentCore integration logs ERROR "AgentCore session expired while ..."
# and returns exit code 1 when the session is gone. After a turn the save of
# the workspace can meet a session that a conversation delete just stopped,
# so there the line drops to INFO and the save logs the outcome itself: INFO
# when the sandbox was stopped on purpose, WARNING workspace.save_failed
# reason=session_expired when its record still names it. During a turn, and
# in the reaper snapshot, the ERROR stays.
_AGENTCORE_SDK_LOGGER = "langchain_agentcore_codeinterpreter.sandbox"
_AGENTCORE_EXPIRED = "AgentCore session expired while"
_after_turn: ContextVar[bool] = ContextVar("sandbox_after_turn", default=False)


class _ClosedAfterTurnFilter(logging.Filter):
    """Log an expired session at INFO, with the reason, inside the post-turn save."""

    def filter(self, record: logging.LogRecord) -> bool:
        if (
            not _after_turn.get()
            or record.levelno < logging.WARNING
            or not str(record.msg).startswith(_AGENTCORE_EXPIRED)
        ):
            return True
        record.msg = f"{record.msg} reason=session_closed_after_turn"
        record.levelno = logging.INFO
        record.levelname = logging.getLevelName(logging.INFO)
        return True


@contextlib.contextmanager
def after_turn() -> Iterator[None]:
    """Mark sandbox calls made here as post-turn work.

    ``asyncio.to_thread`` copies the context, so a command run in a thread
    inside this block is marked too.
    """
    token = _after_turn.set(True)
    try:
        yield
    finally:
        _after_turn.reset(token)


# Marks our filters on the SDK loggers. A module reload (local development)
# builds new ContextVars, so an older instance is replaced, not kept.
_FILTER_MARK = "_eve_sandbox_filter"


def _add_filter_once(name: str, filter_: logging.Filter) -> None:
    target = logging.getLogger(name)
    kind = type(filter_).__name__
    for old in list(target.filters):
        if getattr(old, _FILTER_MARK, None) == kind:
            target.removeFilter(old)
    setattr(filter_, _FILTER_MARK, kind)
    target.addFilter(filter_)


_add_filter_once(_OPENSANDBOX_SDK_LOGGER, _GoneLookupFilter())
for _name in _OPENSANDBOX_RETRY_LOGGERS:
    _add_filter_once(_name, _RetryAsInfoFilter())
for _name in _OPENSANDBOX_COMMAND_LOGGERS:
    _add_filter_once(_name, _StoppedCommandFilter())
_add_filter_once(_AGENTCORE_SDK_LOGGER, _ClosedAfterTurnFilter())


class SandboxError(RuntimeError):
    """A sandbox could not be started or prepared."""


class SandboxGone(SandboxError):
    """The provider reports that this sandbox no longer exists."""


class SandboxSession:
    """One provider session and the backend the graph compiles with.

    ``destroy`` stops the remote sandbox. ``detach`` drops local clients and
    leaves the remote sandbox running, which is what a conversation release
    does. ``close`` is ``destroy``: a turn with no conversation still ends the
    sandbox it started.
    """

    def __init__(
        self,
        backend: Any,
        *,
        provider: str,
        sandbox_id: str,
        destroy: Callable[[], None],
        detach: Callable[[], None],
        renew: Optional[Callable[[float], None]] = None,
        metadata: Optional[dict[str, str]] = None,
        skills_digest: str = "",
    ) -> None:
        self.backend = backend
        self.provider = provider
        self.sandbox_id = sandbox_id
        self.metadata = dict(metadata or {})
        self.skills_digest = skills_digest
        self._destroy = destroy
        self._detach = detach
        self._renew = renew
        self._closed = False
        self._workspace_task: Optional[asyncio.Task] = None

    @property
    def can_renew(self) -> bool:
        """True when the provider can move its own expiry."""
        return self._renew is not None

    def renew(self, seconds: float) -> None:
        """Set the provider expiry to now plus *seconds*. No-op when it cannot."""
        if self._renew is not None:
            self._renew(seconds)

    def detach(self) -> None:
        """Drop local clients. The remote sandbox keeps running."""
        if self._closed:
            return
        self._closed = True
        self._detach()

    def destroy(self) -> None:
        """Stop the remote sandbox. A second call does nothing."""
        if self._closed:
            return
        self._closed = True
        self._destroy()

    def close(self) -> None:
        """Destroy the remote sandbox. A second call does nothing."""
        self.destroy()

    def workspace_sync_active(self) -> bool:
        """True while the post-turn workspace save has not finished."""
        task = self._workspace_task
        return task is not None and not task.done()

    def start_workspace_sync(self, user_id: str, conversation_id: str) -> None:
        """Save the working directory after this turn. A second call does nothing.

        The task detaches the session when the save finishes. Release skips
        detach while the task is running, so a background job can still be read.
        """
        if not user_id or not conversation_id or self.workspace_sync_active():
            return
        from src.services.agents.core.workspace import sync_workspace

        self._workspace_task = asyncio.create_task(
            sync_workspace(self, user_id, conversation_id),
            name=f"workspace-sync-{conversation_id}",
        )


def _noop() -> None:
    return None


def _setting(name: str, default: int, *, upper: Optional[int] = None) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        value = default
    if value < 1:
        value = default
    if upper is not None:
        value = min(value, upper)
    return value


def sandbox_provider() -> str:
    """``SANDBOX_PROVIDER`` as a lower-case name. Empty when unset."""
    return os.environ.get(_PROVIDER_ENV, "").strip().lower()


def sandbox_idle_ttl_s() -> int:
    """How long a conversation sandbox stays up after its last turn."""
    return _setting("SANDBOX_IDLE_TTL_S", 600)


def sandbox_max_lifetime_s() -> int:
    """AgentCore's hard session cap. Activity does not extend it."""
    return _setting("SANDBOX_MAX_LIFETIME_S", 3600, upper=_AGENTCORE_TTL_MAX)


def sandbox_reaper_interval_s() -> int:
    """How often a worker looks for sandboxes past their idle deadline."""
    return _setting("SANDBOX_REAPER_INTERVAL_S", 30)


def sandbox_busy_ttl_s() -> int:
    """How long the sandbox stays up when a turn starts.

    Idle window plus AGENTIC_TURN_DEADLINE. Default 600 + 480 = 1080. A turn
    that starts at 10:00 is covered until 10:18. If it ends at 10:02, release
    sets the deadline to 10:12.
    """
    return sandbox_idle_ttl_s() + AGENTIC_TURN_DEADLINE


def sandbox_reuse_limit_s() -> int:
    """AgentCore time that must remain before a session is reused.

    AGENTIC_TURN_DEADLINE plus 60s. Default 540. A session created at 10:00
    ends at 11:00. A turn at 10:50 (600s left) reuses it. A turn at 10:52
    (480s left) replaces it.
    """
    return AGENTIC_TURN_DEADLINE + _REUSE_MARGIN_S


def sandbox_command_timeout_s() -> int:
    """Longest an AgentCore shell command may run, in seconds.

    Applied when the model gives no timeout, and the ceiling for one it gives.
    Clamped below the data plane read timeout, so the command is stopped and
    its output returned before the client gives up on the reply.
    """
    return _setting(
        "SANDBOX_COMMAND_TIMEOUT_S",
        _COMMAND_TIMEOUT_DEFAULT_S,
        upper=_COMMAND_TIMEOUT_MAX_S,
    )


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SandboxError(f"{name} is required")
    return value


def _agentcore_session_ended(exc: BaseException) -> bool:
    """True when AgentCore reports the session is already gone."""
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return False
    error = response.get("Error", {})
    if not isinstance(error, dict):
        return False
    code = error.get("Code", "")
    message = error.get("Message", "")
    return (
        code == "ResourceNotFoundException"
        or (code == "ValidationException" and "is not active" in message)
        or (code == "ConflictException" and "already terminated" in message)
    )


def _tag_command_call(params: dict, context: dict, **_kwargs: Any) -> None:
    """Mark an ``InvokeCodeInterpreter`` request that runs a shell command."""
    context[_COMMAND_CALL_KEY] = params.get("name") == "executeCommand"


def _no_resend_of_a_timed_out_command(
    caught_exception: Optional[BaseException] = None,
    request_dict: Optional[dict] = None,
    **_kwargs: Any,
) -> None:
    """Stop botocore from sending a timed out shell command again.

    Raising the caught error ends the retry loop with it, as when no retry
    is left. Every other call and error keeps the client's retries.
    """
    from botocore.exceptions import ReadTimeoutError

    context = (request_dict or {}).get("context") or {}
    if context.get(_COMMAND_CALL_KEY) and isinstance(
        caught_exception, ReadTimeoutError
    ):
        raise caught_exception


def _agentcore_boto3_session() -> Any:
    """A boto3 session whose AgentCore clients never resend a timed out command.

    ``executeCommand`` is not idempotent, and botocore retries a read timeout
    by sending the command again: three attempts of 300 seconds kept one
    tool call waiting 900 seconds. Only that case loses its retries.
    Start, Get, Stop, ``writeFiles``, ``readFiles`` and a throttled command
    still retry, since ``InvokeCodeInterpreter`` is throttled per account.
    The handlers sit on this session, so every client built from it has
    them, and each sandbox gets its own session.
    """
    import boto3
    import botocore.session

    botocore_session = botocore.session.get_session()
    events = botocore_session.get_component("event_emitter")
    events.register_first(f"before-parameter-build.{_INVOKE_EVENT}", _tag_command_call)
    events.register_first(
        f"needs-retry.{_INVOKE_EVENT}", _no_resend_of_a_timed_out_command
    )
    return boto3.Session(botocore_session=botocore_session)


def _agentcore_client(region: str, identifier: str, sandbox_id: str) -> Any:
    from bedrock_agentcore.tools.code_interpreter_client import CodeInterpreter
    from langchain_agentcore_codeinterpreter.sandbox import INTEGRATION_SOURCE

    interpreter = CodeInterpreter(
        region=region,
        session=_agentcore_boto3_session(),
        integration_source=INTEGRATION_SOURCE,
    )
    interpreter.identifier = identifier
    interpreter.session_id = sandbox_id
    return interpreter


def _stop_agentcore_interpreter(interpreter: Any) -> None:
    try:
        interpreter.stop()
    except Exception as exc:
        if not _agentcore_session_ended(exc):
            raise


def _agentcore_handle(
    sandbox: Any,
    *,
    sandbox_id: str,
    region: str,
    identifier: str,
    lifetime: int,
    created_at: Optional[str],
    destroy: Callable[[], None],
) -> SandboxSession:
    return SandboxSession(
        prepare_workspace_layout(
            _bind_skills_shell(_cap_command_timeout(sandbox))
        ),
        provider="agentcore",
        sandbox_id=sandbox_id,
        destroy=destroy,
        detach=_noop,
        metadata={
            "region": region,
            "identifier": identifier,
            "created_at": created_at or str(int(time.time())),
            "max_lifetime_s": str(lifetime),
        },
    )


def _start_agentcore() -> SandboxSession:
    region = _require("SANDBOX_AGENTCORE_REGION")
    identifier = (
        os.environ.get("SANDBOX_AGENTCORE_IDENTIFIER", "").strip()
        or _DEFAULT_AGENTCORE_ID
    )
    lifetime = sandbox_max_lifetime_s()
    from langchain_agentcore_codeinterpreter import AgentCoreSandbox

    sandbox = AgentCoreSandbox.create(
        region=region,
        boto3_session=_agentcore_boto3_session(),
        identifier=identifier,
        session_timeout_seconds=lifetime,
    )
    # writeFiles stores "/skills/..." under the session cwd, and the process
    # cannot create a real "/skills". Skill text still calls that absolute
    # path, so the shell rewrites it to the directory the upload used.
    # close() stops the session only when this sandbox started it.
    return _agentcore_handle(
        sandbox,
        sandbox_id=str(getattr(sandbox, "id", "") or ""),
        region=region,
        identifier=identifier,
        lifetime=lifetime,
        created_at=None,
        destroy=sandbox.close,
    )


def _attach_agentcore(record: dict[str, str]) -> SandboxSession:
    region = record["region"]
    identifier = record["identifier"]
    sandbox_id = record["sandbox_id"]
    lifetime = int(record.get("max_lifetime_s") or sandbox_max_lifetime_s())
    interpreter = _agentcore_client(region, identifier, sandbox_id)
    try:
        info = interpreter.get_session()
    except Exception as exc:
        if _agentcore_session_ended(exc):
            raise SandboxGone(f"agentcore session {sandbox_id} has ended") from exc
        raise
    status = str(info.get("status", "")).upper()
    if status == "TERMINATED":
        raise SandboxGone(f"agentcore session {sandbox_id} is terminated")
    if status != "READY":
        raise SandboxError(f"agentcore session status {status or 'unknown'}")
    from langchain_agentcore_codeinterpreter import AgentCoreSandbox

    # This wrapper did not start the session, so its close() would leave the
    # session running. destroy() stops it through the client instead.
    def destroy() -> None:
        _stop_agentcore_interpreter(interpreter)

    session = _agentcore_handle(
        AgentCoreSandbox(interpreter=interpreter),
        sandbox_id=sandbox_id,
        region=region,
        identifier=identifier,
        lifetime=lifetime,
        created_at=record.get("created_at"),
        destroy=destroy,
    )
    session.skills_digest = record.get("skills_digest", "")
    return session


def _kill_agentcore(record: dict[str, str]) -> None:
    interpreter = _agentcore_client(
        record["region"], record["identifier"], record["sandbox_id"]
    )
    _stop_agentcore_interpreter(interpreter)


def _opensandbox_connection() -> tuple[str, Any]:
    domain = _require("SANDBOX_OPENSANDBOX_DOMAIN")
    protocol = os.environ.get("SANDBOX_OPENSANDBOX_PROTOCOL", "").strip() or "http"
    if protocol not in ("http", "https"):
        raise SandboxError("SANDBOX_OPENSANDBOX_PROTOCOL must be http or https")
    api_key = os.environ.get("SANDBOX_OPENSANDBOX_API_KEY", "").strip() or None
    image = (
        os.environ.get("SANDBOX_OPENSANDBOX_IMAGE", "").strip()
        or _DEFAULT_OPENSANDBOX_IMAGE
    )
    from opensandbox.config import ConnectionConfigSync

    config = ConnectionConfigSync(
        domain=domain,
        protocol=protocol,
        api_key=api_key,
    )
    return image, config


def _opensandbox_session(remote: Any, *, skills_digest: str = "") -> SandboxSession:
    from datetime import timedelta

    from langchain_opensandbox import OpenSandboxBackend

    def renew(seconds: float) -> None:
        remote.renew(timedelta(seconds=seconds))

    # close() frees the local HTTP client. destroy() also kills the remote.
    return SandboxSession(
        prepare_workspace_layout(OpenSandboxBackend(sandbox=remote)),
        provider="opensandbox",
        sandbox_id=str(getattr(remote, "id", "") or ""),
        destroy=remote.destroy,
        detach=remote.close,
        renew=renew,
        skills_digest=skills_digest,
    )


def _start_opensandbox() -> SandboxSession:
    from datetime import timedelta

    # Config is checked before the SDK import. A missing domain or a bad
    # protocol must raise SandboxError even when the package is not installed.
    image, config = _opensandbox_connection()
    from opensandbox import SandboxSync
    quiet = _quiet_retries.set(True)
    try:
        remote = SandboxSync.create(
            image,
            connection_config=config,
            timeout=timedelta(seconds=sandbox_busy_ttl_s()),
        )
    except Exception as exc:
        logger.warning(
            "sandbox.create_failed provider=opensandbox error=%s",
            type(exc).__name__,
        )
        raise
    finally:
        _quiet_retries.reset(quiet)
    return _opensandbox_session(remote)


def _attach_opensandbox(record: dict[str, str]) -> SandboxSession:
    _image, config = _opensandbox_connection()
    from opensandbox import SandboxSync
    sandbox_id = record["sandbox_id"]
    # Set and reset in this thread: the SDK logs from the same call stack.
    token = _expect_gone.set(True)
    quiet = _quiet_retries.set(True)
    try:
        remote = SandboxSync.connect(sandbox_id, connection_config=config)
    except SandboxGone:
        raise
    except Exception as exc:
        if getattr(exc, "status_code", None) in (404, 410):
            raise SandboxGone(f"opensandbox {sandbox_id} is gone") from exc
        logger.warning(
            "sandbox.connect_failed provider=opensandbox sandbox_id=%s error=%s",
            sandbox_id,
            type(exc).__name__,
        )
        raise
    finally:
        _quiet_retries.reset(quiet)
        _expect_gone.reset(token)
    return _opensandbox_session(remote, skills_digest=record.get("skills_digest", ""))


def _kill_opensandbox(record: dict[str, str]) -> None:
    try:
        session = _attach_opensandbox(record)
    except SandboxGone:
        logger.info(
            "sandbox.already_gone provider=opensandbox sandbox_id=%s",
            record.get("sandbox_id"),
        )
        return
    session.destroy()


def _runtime_settings() -> Any:
    from src.services.agents.core.sandbox_runtime import RuntimeSettings

    try:
        return RuntimeSettings.from_env(_require)
    except ValueError as exc:
        raise SandboxError(str(exc)) from exc


def _runtime_handle(
    sandbox: Any,
    *,
    region: str,
    qualifier: str,
    vm_token: str,
    lifetime: int,
    created_at: Optional[str],
) -> SandboxSession:
    from src.services.agents.core.sandbox_runtime import PROVIDER

    # The image creates /workspace, /skills, /artifacts and /large_tool_results
    # owned by the jail's user and runs commands from "/", so they are real
    # paths, as on OpenSandbox. No shell rewrite.
    return SandboxSession(
        prepare_workspace_layout(_cap_command_timeout(sandbox)),
        provider=PROVIDER,
        sandbox_id=sandbox.id,
        destroy=sandbox.stop,
        detach=_noop,
        metadata={
            "runtime_arn": sandbox.runtime_arn,
            "region": region,
            "qualifier": qualifier,
            "vm_token": vm_token,
            "created_at": created_at or str(int(time.time())),
            "max_lifetime_s": str(lifetime),
        },
    )


def _start_runtime() -> SandboxSession:
    """Start a runtime session: the first command provisions its microVM."""
    settings = _runtime_settings()
    from src.services.agents.core.sandbox_runtime import (
        AgentCoreRuntimeSandbox,
        new_session_id,
        runtime_client,
    )

    sandbox = AgentCoreRuntimeSandbox(
        client=runtime_client(settings.region),
        runtime_arn=settings.runtime_arn,
        session_id=new_session_id(),
        qualifier=settings.qualifier,
    )
    try:
        vm_token = sandbox.mark()
    except Exception as exc:
        logger.warning(
            "sandbox.create_failed provider=agentcore-runtime error=%s",
            type(exc).__name__,
        )
        with contextlib.suppress(Exception):
            sandbox.stop()
        raise SandboxError("agentcore runtime session did not start") from exc
    return _runtime_handle(
        sandbox,
        region=settings.region,
        qualifier=settings.qualifier,
        vm_token=vm_token,
        lifetime=settings.lifetime,
        created_at=None,
    )


def _runtime_from_record(record: dict[str, str]) -> Any:
    from src.services.agents.core.sandbox_runtime import (
        AgentCoreRuntimeSandbox,
        runtime_client,
    )

    return AgentCoreRuntimeSandbox(
        client=runtime_client(record["region"]),
        runtime_arn=record["runtime_arn"],
        session_id=record["sandbox_id"],
        qualifier=record.get("qualifier") or "DEFAULT",
    )


def _attach_runtime(record: dict[str, str]) -> SandboxSession:
    """Reconnect, and treat a replaced microVM as gone.

    A stopped session does not fail the next call: the service boots a new
    microVM for the same id, with none of the files. That microVM has no
    token file, so its token is empty, and a token that differs from the one
    start wrote is how that shows (the kernel ``boot_id`` repeats across
    microVMs).
    The new microVM is stopped, and the pool starts over and restores the
    workspace from S3.
    """
    from src.services.agents.core.sandbox_runtime import session_ended

    sandbox = _runtime_from_record(record)
    sandbox_id = record["sandbox_id"]
    # A record from another runtime (SANDBOX_RUNTIME_ARN changed, or an older
    # image without eve-sandboxd) cannot be driven by this one: start over.
    if record.get("runtime_arn") != _runtime_settings().runtime_arn:
        with contextlib.suppress(Exception):
            sandbox.stop()
        raise SandboxGone(f"agentcore runtime session {sandbox_id} is on another runtime")
    try:
        vm_token = sandbox.token()
    except Exception as exc:
        if session_ended(exc):
            raise SandboxGone(f"agentcore runtime session {sandbox_id} is gone") from exc
        raise
    if not vm_token or vm_token != record.get("vm_token"):
        with contextlib.suppress(Exception):
            sandbox.stop()
        raise SandboxGone(f"agentcore runtime session {sandbox_id} was replaced")
    lifetime = int(record.get("max_lifetime_s") or _runtime_settings().lifetime)
    session = _runtime_handle(
        sandbox,
        region=record["region"],
        qualifier=record.get("qualifier") or "DEFAULT",
        vm_token=vm_token,
        lifetime=lifetime,
        created_at=record.get("created_at"),
    )
    session.skills_digest = record.get("skills_digest", "")
    return session


def _kill_runtime(record: dict[str, str]) -> None:
    _runtime_from_record(record).stop()


# New providers are new rows. Each starter reads only its own SANDBOX_* keys.
_PROVIDERS: dict[str, Callable[[], SandboxSession]] = {
    "agentcore": _start_agentcore,
    "agentcore-runtime": _start_runtime,
    "opensandbox": _start_opensandbox,
}
_ATTACH: dict[str, Callable[[dict[str, str]], SandboxSession]] = {
    "agentcore": _attach_agentcore,
    "agentcore-runtime": _attach_runtime,
    "opensandbox": _attach_opensandbox,
}
_KILL: dict[str, Callable[[dict[str, str]], None]] = {
    "agentcore": _kill_agentcore,
    "agentcore-runtime": _kill_runtime,
    "opensandbox": _kill_opensandbox,
}


def _runtime_system_prompt(prompt: str) -> str:
    from src.services.agents.core.sandbox_runtime import system_prompt

    return system_prompt(prompt)


# A provider whose sandbox differs from what the graph's prompt describes
# rewrites those lines. A provider not listed keeps the prompt as it is.
_SYSTEM_PROMPT: dict[str, Callable[[str], str]] = {
    "agentcore-runtime": _runtime_system_prompt,
}


def provider_system_prompt(prompt: str) -> str:
    """*prompt* fitted to the sandbox of the configured provider."""
    rewrite = _SYSTEM_PROMPT.get(sandbox_provider())
    if rewrite is None or not prompt:
        return prompt
    return rewrite(prompt)


def attach_session(record: dict[str, str]) -> SandboxSession:
    """Reconnect to the sandbox *record* names. Raise when it is not usable."""
    provider = record.get("provider", "")
    attach = _ATTACH.get(provider)
    if attach is None:
        raise SandboxError(f"cannot attach sandbox provider {provider!r}")
    return attach(record)


def kill_record(record: dict[str, str]) -> None:
    """Stop the sandbox *record* names. Already gone is success."""
    provider = record.get("provider", "")
    kill = _KILL.get(provider)
    if kill is None:
        logger.warning("sandbox.kill_unknown_provider provider=%s", provider)
        return
    kill(record)


def _skills_directory() -> Optional[Path]:
    """Skills folder for this process.

    ``None`` when neither ``EVE_AGENT_SKILLS_DIR`` nor the deep graph's
    ``skills_dir`` is available, so the upload is skipped and the turn still
    runs.
    """
    from src.services.agents.core.skills import packaged_skills_dir

    return packaged_skills_dir()


def _skill_files(root: Path) -> list[tuple[str, bytes]]:
    if not root.is_dir():
        return []
    files: list[tuple[str, bytes]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        files.append((f"{_SKILLS_PREFIX}{relative}", path.read_bytes()))
    return files


def _resolved_skill_files(skills_root: Optional[Path]) -> list[tuple[str, bytes]]:
    root = _skills_directory() if skills_root is None else skills_root
    if root is None:
        return []
    return _skill_files(root)


def _skills_digest(files: list[tuple[str, bytes]]) -> str:
    """sha256 over the ``(sandbox path, bytes)`` list, in upload order."""
    digest = hashlib.sha256()
    for path, content in files:
        digest.update(path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\0")
    return digest.hexdigest()


def _upload_error(response: Any) -> Optional[str]:
    if isinstance(response, dict):
        return response.get("error")
    return getattr(response, "error", None)


def _upload_files(backend: Any, files: list[tuple[str, bytes]]) -> None:
    """Copy *files* to ``/skills/`` inside the sandbox. One ``upload_files`` call."""
    if not files:
        return
    responses = list(backend.upload_files(files))
    if len(responses) != len(files):
        raise SandboxError(
            f"skills upload returned {len(responses)} results for {len(files)} files"
        )
    failed = [
        f"{path}: {_upload_error(response)}"
        for (path, _content), response in zip(files, responses)
        if _upload_error(response)
    ]
    if failed:
        raise SandboxError("skills upload failed: " + "; ".join(failed))


def _upload_skills(backend: Any, skills_root: Optional[Path] = None) -> str:
    """Copy the skills tree to ``/skills/`` and return its digest.

    *skills_root* is the merged tree for this turn. ``None`` keeps the packaged
    folder from the deep graph. Any error closes nothing by itself; the caller
    closes the session so a turn never starts with half the skills.
    """
    files = _resolved_skill_files(skills_root)
    digest = _skills_digest(files)
    _upload_files(backend, files)
    return digest


_CLEAR_SKILLS = "rm -rf /skills/* /skills/.[!.]* /skills/..?*"


def _clear_skills(backend: Any) -> None:
    """Remove ``/skills`` so a changed tree does not leave files behind.

    The AgentCore shell rewrite points ``/skills`` at the directory the upload
    used. A backend without ``execute`` cannot drop stale files, so the caller
    replaces the sandbox instead of guessing. Only the contents go: on the
    AgentCore Runtime the agent's user owns ``/skills`` but not ``/``, so it
    cannot remove the directory itself. A pattern that matches nothing stays
    literal and ``rm -f`` ignores it, so a missing ``/skills`` is fine.
    """
    execute = getattr(backend, "execute", None)
    if execute is None:
        raise SandboxError("sandbox cannot clear /skills/")
    result = execute(_CLEAR_SKILLS)
    exit_code = getattr(result, "exit_code", None)
    if exit_code not in (0, None):
        raise SandboxError(f"failed to clear /skills/: exit {exit_code}")


def sync_skills(session: SandboxSession, skills_root: Optional[Path] = None) -> str:
    """Make *session* hold *skills_root*. Return the digest now in the sandbox.

    The same digest skips the upload. A different one clears ``/skills`` first,
    so a skill that left the tree does not stay in the sandbox.
    """
    files = _resolved_skill_files(skills_root)
    digest = _skills_digest(files)
    if digest == session.skills_digest:
        return digest
    _clear_skills(session.backend)
    _upload_files(session.backend, files)
    session.skills_digest = digest
    return digest


def _rewrite_skills_command(command: str, cwd: str) -> str:
    """Point shell paths at the directory ``writeFiles`` used.

    A cwd of ``/`` already stores the upload at the absolute path. A command
    that already names ``cwd`` plus one prefix is left alone for that prefix,
    so a second call does not nest it. Only a whole path token is replaced,
    longest prefix first.
    """
    if not cwd or cwd == "/":
        return command
    for prefix in _SHELL_PREFIXES:
        root = f"{cwd}{prefix}"
        if root in command:
            continue
        command = _replace_path_token(command, prefix, root)
    return command


def _replace_path_token(command: str, prefix: str, root: str) -> str:
    """Replace ``prefix`` only where it begins a path token.

    The character before the match is not a path character, and the token
    continues with ``/`` or ends. ``/skills`` inside
    ``/large_tool_results/skills_1`` is left alone.
    """
    pattern = re.compile(
        rf"(?<![\w./\-]){re.escape(prefix)}(?=/|(?![\w./\-]))"
    )
    return pattern.sub(lambda _match: root, command)


_DO_NOT_REPEAT = (
    "Do not run the same command again. Split the work into shorter steps, "
    "or run it in the background with its output written to a file and "
    "read that file later."
)


def _timeout_advice(limit: int, cap: int) -> str:
    if limit >= cap:
        return (
            f"The command was stopped at the sandbox limit of {cap} seconds. "
            f"{_DO_NOT_REPEAT}"
        )
    return (
        f"The command was stopped at its timeout of {limit} seconds "
        f"(the sandbox limit is {cap} seconds). {_DO_NOT_REPEAT} "
        f"If it only needs more time, give a longer timeout, up to {cap} seconds."
    )


def _read_timeout_message(cap: int) -> str:
    return (
        f"Error: the sandbox did not answer within {_AGENTCORE_READ_TIMEOUT_S} "
        "seconds and the command was abandoned. It may still be running.\n"
        f"Commands are stopped at the sandbox limit of {cap} seconds. {_DO_NOT_REPEAT}"
    )


def _is_read_timeout(output: str) -> bool:
    if not output.startswith(_COMMAND_ERROR_PREFIX):
        return False
    detail = output[len(_COMMAND_ERROR_PREFIX) :]
    return any(text in detail for text in _READ_TIMEOUT_TEXTS)


class _HideCommandFilter(logging.Filter):
    """Drop the command from the library's own error lines.

    ``AgentCoreSandbox.execute`` logs ``command[:80]`` when a call fails. A
    command can carry user text, so the argument is replaced, the line kept.
    """

    _MESSAGES = (
        "Error executing command: %s",
        "AgentCore session expired while executing command: %s",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        if record.msg in self._MESSAGES:
            record.args = ("<command hidden>",)
        return True


def _hide_library_command_logs() -> None:
    library_logger = logging.getLogger("langchain_agentcore_codeinterpreter.sandbox")
    if not any(isinstance(f, _HideCommandFilter) for f in library_logger.filters):
        library_logger.addFilter(_HideCommandFilter())


def _cap_command_timeout(backend: Any) -> Any:
    """Give every AgentCore ``execute`` a timeout no longer than the cap.

    No timeout, zero or a negative one becomes ``SANDBOX_COMMAND_TIMEOUT_S``.
    A longer one is cut to it and the model is told. ``AgentCoreSandbox``
    stops the command inside the sandbox and adds "Command timed out after
    N seconds." on exit 124. Exit 137 (SIGKILL after the grace period) gets
    the same sentence here. Either way the model then reads one line telling
    it not to repeat the command. A data plane read timeout comes back as a
    single clear error with the same advice. Nothing here logs the command.
    """
    original = getattr(backend, "execute", None)
    if original is None:
        return backend
    _hide_library_command_logs()

    def execute(
        command: str, *args: Any, timeout: Optional[float] = None, **kwargs: Any
    ):
        cap = sandbox_command_timeout_s()
        requested = timeout if timeout and timeout > 0 else None
        limit = cap if requested is None else min(max(1, int(requested)), cap)
        started = time.monotonic()
        result = original(command, *args, timeout=limit, **kwargs)
        elapsed = time.monotonic() - started
        output = getattr(result, "output", None)
        if not isinstance(output, str):
            return result
        exit_code = getattr(result, "exit_code", None)
        sandbox_id = getattr(backend, "id", "") or ""
        note = f"Command timed out after {limit} seconds."
        if exit_code == 1 and _is_read_timeout(output):
            logger.warning(
                "sandbox.command_read_timeout sandbox_id=%s limit_s=%s",
                sandbox_id,
                limit,
            )
            output = _read_timeout_message(cap)
        elif exit_code in _COMMAND_TIMEOUT_EXIT_CODES and (
            output.endswith(note) or elapsed >= limit
        ):
            logger.info(
                "sandbox.command_timeout sandbox_id=%s limit_s=%s exit_code=%s",
                sandbox_id,
                limit,
                exit_code,
            )
            if not output.endswith(note):
                output = f"{output}\n{note}" if output else note
            output = f"{output}\n{_timeout_advice(limit, cap)}"
        if requested is not None and requested > cap:
            cut = (
                f"Note: the requested timeout of {int(requested)} seconds was cut "
                f"to the sandbox limit of {cap} seconds."
            )
            output = f"{output}\n{cut}" if output else cut
        result.output = output
        return result

    backend.execute = execute
    return backend


def _bind_skills_shell(backend: Any) -> Any:
    """Rewrite ``/skills``, ``/artifacts``, and ``/large_tool_results`` in ``execute``.

    The object stays an ``AgentCoreSandbox``. ``CompositeBackend`` checks that
    type before it forwards a shell command, so a wrapper class would make
    ``execute`` raise.
    """
    original = getattr(backend, "execute", None)
    if original is None:
        return backend
    backend._eve_raw_execute = original
    cwd_box: dict[str, Optional[str]] = {"cwd": None}

    def execute(command: str, *args: Any, **kwargs: Any):
        cwd = cwd_box["cwd"]
        if cwd is None:
            probe = original("pwd")
            text = (getattr(probe, "output", "") or "").strip()
            cwd = text.splitlines()[-1].rstrip("/") if text else ""
            cwd_box["cwd"] = cwd
        return original(_rewrite_skills_command(command, cwd or ""), *args, **kwargs)

    backend.execute = execute
    return backend


# Sibling directories under the session root. The shell starts in workspace.
# The others stay beside it, not inside it.
_SIBLING_ROOTS = (
    "/skills",
    "/large_tool_results",
    "/artifacts",
    "/workspace",
    "/conversation_history",
)


# Session roots this process laid out, so a real absolute path written by the
# model can be read back as a workspace path (run_hint). One value per provider
# image in practice (AgentCore reports the same cwd for every session).
_session_roots: set[str] = set()


def known_session_roots() -> set[str]:
    """Session roots seen by ``prepare_workspace_layout`` in this process."""
    return set(_session_roots)


def place_in_workspace(path: str, session_cwd: str = "") -> str:
    """Point a model path at ``workspace/`` unless it names a sibling directory.

    A path the provider already resolved under the session root is unchanged.
    ``..`` is unchanged so a caller can refuse it instead of escaping.
    """
    raw = str(path or "").strip()
    if not raw:
        return raw
    root = session_cwd.rstrip("/")
    if root and (raw == root or raw.startswith(root + "/")):
        return raw
    if ".." in raw.split("/"):
        return raw
    virtual = raw if raw.startswith("/") else f"/{raw.lstrip('./')}"
    for prefix in _SIBLING_ROOTS:
        if virtual == prefix or virtual.startswith(prefix + "/"):
            return virtual
    return "/workspace/" + raw.lstrip("./")


# The file tools name the workspace ``/workspace``. Where the session root is
# not ``/`` (AgentCore: uid without write access to ``/``), that path cannot
# exist, so a command or a file that names it can only fail. There, and only
# for that exact absolute token, it is pointed at the real workspace.
#
# The token ends at ``/`` or at a character that cannot continue the name. It
# starts a path only after the start of the text, whitespace (not after a
# ``+`` concatenation), a shell or list separator (``= ( [ { , : ; | & < >``),
# or an opening quote (with an optional ``r f b u`` string prefix) that itself
# stands at such a start. So ``~/workspace``, ``${HOME}/workspace``,
# ``"$HOME"/workspace``, `` `pwd`/workspace ``, ``$ROOT"/workspace"``,
# ``root + '/workspace'``, ``./workspace`` and ``\/workspace\/`` (sed, regex)
# keep their text. The real path ends in ``.../workspace`` after a path
# character, so a second pass changes nothing.
#
# One rule for text the model writes: a model shell command (the ``execute``
# tool, heredoc bodies included) and every text file written or edited through
# the file tools are translated, whatever their suffix, because code, config
# and data the sandbox reads at run time fail on ``/workspace`` alike. Binary
# suffixes are never touched. Text a script generates at run time inherits the
# real path; the answer publisher maps it back (``session_path_for_markdown``).
# Commands the file tools build themselves (grep, glob, ls, read, edit) are not
# translated: their pattern is the model's search text. Files restored from S3
# for an older conversation keep the text they were stored with.
_VIRTUAL_WORKSPACE = "/workspace"
_WORKSPACE_TOKEN = re.compile(r"/workspace(?=/|(?![\w.\-]))")
_TOKEN_SEPARATORS = frozenset("=([{,:;|&<>")
_QUOTES = frozenset("'\"`")
_STRING_PREFIX = frozenset("rRfFbBuU")
_BINARY_SUFFIXES = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tif",
        ".tiff", ".pdf", ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".tar",
        ".parquet", ".feather", ".npy", ".npz", ".pkl", ".pickle", ".h5",
        ".hdf5", ".nc", ".mat", ".so", ".whl", ".pyc", ".mp3", ".mp4",
        ".wav", ".xlsx", ".xls", ".docx", ".pptx",
    }
)
# Set while a file tool runs its own command through ``execute``.
_tool_command: ContextVar[bool] = ContextVar("sandbox_tool_command", default=False)


def _at_token_start(text: str, index: int) -> bool:
    """True when position *index* can begin a path token."""
    if index == 0:
        return True
    before = text[index - 1]
    if before in _TOKEN_SEPARATORS:
        return True
    if before.isspace():
        rest = text[: index - 1].rstrip()
        return not rest.endswith("+")
    return False


def _starts_a_path(text: str, index: int) -> bool:
    if _at_token_start(text, index):
        return True
    if text[index - 1] not in _QUOTES:
        return False
    quote = index - 1
    if _at_token_start(text, quote):
        return True
    # f'/workspace/...', rb"/workspace/..."
    start = quote
    while start > 0 and quote - start < 2 and text[start - 1] in _STRING_PREFIX:
        start -= 1
        if _at_token_start(text, start):
            return True
    return False


def _translate(text: str, workspace_dir: Optional[str]) -> tuple[str, int]:
    target = (workspace_dir or "").rstrip("/")
    if not target or target == _VIRTUAL_WORKSPACE or _VIRTUAL_WORKSPACE not in text:
        return text, 0
    parts: list[str] = []
    last = count = 0
    for match in _WORKSPACE_TOKEN.finditer(text):
        if not _starts_a_path(text, match.start()):
            continue
        parts.append(text[last : match.start()])
        parts.append(target)
        last = match.end()
        count += 1
    if not count:
        return text, 0
    parts.append(text[last:])
    return "".join(parts), count


def translate_workspace_paths(text: str, workspace_dir: Optional[str]) -> str:
    """Point the absolute token ``/workspace`` at *workspace_dir*.

    Unchanged when *workspace_dir* is unknown or is ``/workspace`` itself
    (OpenSandbox, where the path is real).
    """
    return _translate(text, workspace_dir)[0]


def _translate_logged(text: str, workspace_dir: Optional[str], tool: str) -> str:
    translated, count = _translate(text, workspace_dir)
    if count:
        logger.info("sandbox.path_translated count=%d tool=%s", count, tool)
    return translated


def _is_text(path: Any) -> bool:
    return os.path.splitext(str(path or ""))[1].lower() not in _BINARY_SUFFIXES


def _is_not_found(result: Any) -> bool:
    return "string not found" in str(getattr(result, "error", "") or "").lower()


def _mark_tool_commands(backend: Any) -> None:
    """Keep the commands a file tool builds out of the translation."""
    for name in ("grep", "glob", "ls", "read", "write", "edit", "delete"):
        method = getattr(backend, name, None)
        if method is None:
            continue

        def marked(*args: Any, _method: Any = method, **kwargs: Any):
            token = _tool_command.set(True)
            try:
                return _method(*args, **kwargs)
            finally:
                _tool_command.reset(token)

        setattr(backend, name, marked)


def _wrap_text_paths(backend: Any, workspace_dir: str) -> None:
    """Translate ``/workspace`` in text that ``write`` and ``edit`` store.

    ``edit`` searches for ``old_string`` as the model wrote it first, so a
    line it quoted from a file stored with ``/workspace`` (an older
    conversation) is the line that changes. Only when that search reports
    the string is not found, the translated search is tried, which matches
    a file stored with the real path. ``new_string`` is always translated.
    """
    write = getattr(backend, "write", None)
    if write is not None:

        def write_text(file_path: str, content: str, *args: Any, **kwargs: Any):
            if _is_text(file_path) and isinstance(content, str):
                content = _translate_logged(content, workspace_dir, "write")
            return write(file_path, content, *args, **kwargs)

        backend.write = write_text
    edit = getattr(backend, "edit", None)
    if edit is not None:

        def edit_text(
            file_path: str, old_string: str, new_string: str, *args: Any, **kwargs: Any
        ):
            if not (
                _is_text(file_path)
                and isinstance(old_string, str)
                and isinstance(new_string, str)
            ):
                return edit(file_path, old_string, new_string, *args, **kwargs)
            new = _translate_logged(new_string, workspace_dir, "edit")
            result = edit(file_path, old_string, new, *args, **kwargs)
            old = translate_workspace_paths(old_string, workspace_dir)
            if old != old_string and _is_not_found(result):
                return edit(file_path, old, new, *args, **kwargs)
            return result

        backend.edit = edit_text


def _wrap_leading_path(
    method: Any, session_cwd: str, index: int, keyword: str
) -> Any:
    def wrapped(*args: Any, **kwargs: Any):
        if isinstance(kwargs.get(keyword), str):
            kwargs[keyword] = place_in_workspace(kwargs[keyword], session_cwd)
        elif len(args) > index and isinstance(args[index], str):
            args = list(args)
            args[index] = place_in_workspace(args[index], session_cwd)
            args = tuple(args)
        return method(*args, **kwargs)

    return wrapped


def _explain_large_pdfs(backend: Any) -> None:
    """Add how to extract the text when a PDF is refused for its size.

    Both forms are wrapped: the agent reads with ``aread``, which does not go
    through ``read``.
    """

    def explained(file_path: Any, result: Any) -> Any:
        error = getattr(result, "error", None)
        if (
            isinstance(error, str)
            and "exceeds maximum preview size" in error
            and str(file_path).lower().endswith(".pdf")
        ):
            from src.services.agents.core.image_notice import large_pdf_error

            result.error = large_pdf_error(file_path, error)
        return result

    read = getattr(backend, "read", None)
    if read is not None:

        def read_file(file_path: str, *args: Any, **kwargs: Any):
            return explained(file_path, read(file_path, *args, **kwargs))

        backend.read = read_file
    aread = getattr(backend, "aread", None)
    if aread is not None:

        async def aread_file(file_path: str, *args: Any, **kwargs: Any):
            return explained(file_path, await aread(file_path, *args, **kwargs))

        backend.aread = aread_file


def workspace_shell_command(command: str, workspace_dir: Optional[str]) -> str:
    """Run a model command in its own shell from the workspace directory.

    ``workspace_dir`` is the real directory where the file tools store a
    relative path; without it the shell enters ``workspace`` relative to
    where it starts. The command is one quoted argument to ``sh -c`` and is
    passed unchanged, so its quotes, ``$``, comments and heredocs reach that
    shell as written. A file written as ``x`` or ``workspace/x`` runs as
    ``x`` from there; the agent instruction says so. The caller has already
    pointed the ``/workspace`` token at the real directory
    (``translate_workspace_paths``), the only change to the text.
    """
    target = shlex.quote(workspace_dir) if workspace_dir else "workspace"
    return f"mkdir -p {target} && cd {target} && exec sh -c {shlex.quote(command)}"


def _raw_cwd(backend: Any, raw_execute: Any) -> str:
    """Session cwd read through the raw shell, cached on the provider.

    Raises ``SandboxError`` when the shell cannot tell. The provider's lazy
    probe runs ``self.execute("pwd")``, which after the layout is the
    workspace shell and would cache ``<cwd>/workspace``, so every file would
    land in ``workspace/workspace``. A loud error is better than that.
    """
    cached = getattr(backend, "_cwd", None)
    if cached:
        return cached
    try:
        result = raw_execute("pwd")
    except Exception as exc:
        raise SandboxError("sandbox working directory unknown") from exc
    text = (getattr(result, "output", "") or "").strip()
    if getattr(result, "exit_code", 0) not in (0, None) or not text:
        raise SandboxError("sandbox working directory unknown")
    cwd = text.splitlines()[-1].rstrip("/")
    if hasattr(backend, "_cwd"):
        backend._cwd = cwd
    return cwd or "/"


def prepare_workspace_layout(backend: Any) -> Any:
    """Create ``workspace`` and start shell commands inside it.

    ``skills``, ``large_tool_results``, and ``artifacts`` stay siblings
    of that directory. File paths that do not name one of them are stored
    under ``workspace``. A second call does nothing.

    The session root is the provider cwd when it reports one (AgentCore) and
    ``/`` otherwise (OpenSandbox stores ``/workspace/x`` as an absolute path).
    Internal commands (workspace listing, process baseline) keep running from
    that root through ``_eve_raw_execute``. Where the root is not ``/``, the
    absolute token ``/workspace`` in a model command and in text it writes
    names the real workspace (``translate_workspace_paths``).
    """
    if backend is None or getattr(backend, "_eve_workspace_ready", False):
        return backend
    session_cwd = ""
    root: Optional[str] = "/"
    execute = getattr(backend, "execute", None)
    raw = getattr(backend, "_eve_raw_execute", None) or execute
    get_cwd = getattr(backend, "_get_cwd", None)
    if get_cwd is not None:
        try:
            session_cwd = str(get_cwd() or "").rstrip("/")
        except Exception:
            logger.warning("workspace.cwd_probe_failed", exc_info=True)
            try:
                probed = _raw_cwd(backend, raw) if raw is not None else ""
            except SandboxError:
                probed = ""
            if probed:
                session_cwd = probed.rstrip("/")
            elif raw is not None:
                # Every later probe reads pwd through the raw shell, so a
                # write either finds the real root or fails with an error.
                logger.error("workspace.cwd_unknown")
                backend._get_cwd = lambda: _raw_cwd(backend, raw)
                root = None
        if root is not None:
            root = session_cwd or "/"
    workspace_dir = f"{root.rstrip('/')}/workspace" if root else None
    if session_cwd:
        _session_roots.add(session_cwd)
    if execute is not None:
        if getattr(backend, "_eve_raw_execute", None) is None:
            if root:
                root_q = shlex.quote(root)

                def execute_from_root(command: str, *args: Any, **kwargs: Any):
                    return execute(f"cd {root_q} && {command}", *args, **kwargs)

                backend._eve_raw_execute = execute_from_root
            else:
                backend._eve_raw_execute = execute
        target = shlex.quote(workspace_dir) if workspace_dir else "workspace"
        try:
            execute(f"mkdir -p {target}")
        except Exception:
            logger.warning("workspace.mkdir_failed", exc_info=True)

        def execute_in_workspace(command: str, *args: Any, **kwargs: Any):
            if not _tool_command.get():
                command = _translate_logged(command, workspace_dir, "execute")
            return execute(
                workspace_shell_command(command, workspace_dir),
                *args,
                **kwargs,
            )

        backend.execute = execute_in_workspace
    for name, index, keyword in (
        ("write", 0, "file_path"),
        ("read", 0, "file_path"),
        ("edit", 0, "file_path"),
        ("ls", 0, "path"),
        ("grep", 1, "path"),
        ("glob", 1, "path"),
    ):
        method = getattr(backend, name, None)
        if method is not None:
            setattr(
                backend,
                name,
                _wrap_leading_path(method, session_cwd, index, keyword),
            )
    _explain_large_pdfs(backend)
    if workspace_dir and workspace_dir != _VIRTUAL_WORKSPACE:
        _wrap_text_paths(backend, workspace_dir)
        _mark_tool_commands(backend)
    upload = getattr(backend, "upload_files", None)
    if upload is not None:

        def upload_files(files: list, *args: Any, **kwargs: Any):
            mapped = []
            for item in files:
                path, data = item[0], item[1]
                mapped.append(
                    (place_in_workspace(path, session_cwd), data, *item[2:])
                )
            return upload(mapped, *args, **kwargs)

        backend.upload_files = upload_files
    download = getattr(backend, "download_files", None)
    if download is not None:
        backend._eve_download_files = download

        def download_files(paths: list, *args: Any, **kwargs: Any):
            return download(
                [place_in_workspace(path, session_cwd) for path in paths],
                *args,
                **kwargs,
            )

        backend.download_files = download_files
    backend._eve_workspace_ready = True
    return backend


def _open_sync(skills_root: Optional[Path] = None) -> SandboxSession:
    provider = sandbox_provider()
    start = _PROVIDERS.get(provider)
    if start is None:
        known = ", ".join(sorted(_PROVIDERS))
        raise SandboxError(f"unknown SANDBOX_PROVIDER {provider!r}; expected {known}")
    session = start()
    try:
        session.skills_digest = _upload_skills(session.backend, skills_root)
        from src.services.agents.core.workspace import capture_process_baseline

        session.metadata["process_baseline"] = capture_process_baseline(
            session.backend
        )
    except Exception:
        try:
            session.destroy()
        except Exception:
            logger.exception("Failed to close the sandbox after a skills upload error")
        raise
    return session


async def open_sandbox(skills_root: Optional[Path] = None) -> Optional[SandboxSession]:
    """Start a sandbox for a turn that has no conversation, and upload skills.

    ``None`` when ``SANDBOX_PROVIDER`` is unset or ``none``. *skills_root*
    ``None`` uploads the packaged skills folder. The provider calls block, so
    they run on a worker thread. The caller destroys this sandbox when the
    turn ends. A conversation uses ``sandbox_pool`` instead.
    """
    provider = sandbox_provider()
    if provider in ("", "none"):
        return None
    return await asyncio.to_thread(_open_sync, skills_root)


async def close_sandbox(session: Optional[SandboxSession]) -> None:
    """Destroy *session*. ``None`` and a second close are no-ops.

    A close failure is logged and swallowed so it cannot replace the turn's
    own result.
    """
    if session is None:
        return
    try:
        await asyncio.to_thread(session.close)
    except Exception:
        logger.exception("Failed to close the sandbox")


def backend_for_compile(sandbox_backend: Any, tool_results: Any = None) -> Any:
    """Composite whose default is the sandbox.

    ``/skills/`` is not routed: the turn uploaded that tree into the sandbox,
    and the file tools and the shell both read it there. ``/conversation_history/``
    stays in graph state. ``/large_tool_results/`` uses ``tool_results`` when
    the turn has a conversation. With no conversation that prefix stays on the
    sandbox. A second ``StateBackend`` would share the files channel, and the
    composite would strip the prefix, so ``/large_tool_results/{id}`` and
    ``/{id}`` would be the same key.

    This composite stores no permissions. The runner passes
    ``large_tool_result_permissions`` when the route exists. Those paths sit
    under the route, which is what an execute backend accepts. ``/skills/``
    is not a route here, so a skills rule is not added. Offload calls
    ``awrite`` and does not consult the deny, so a new id still writes.
    """
    from deepagents.backends import CompositeBackend, StateBackend

    routes: dict[str, Any] = {_CONVERSATION_HISTORY: StateBackend()}
    if tool_results is not None:
        routes[_LARGE_TOOL_RESULTS] = tool_results
    return CompositeBackend(default=sandbox_backend, routes=routes)


def large_tool_result_permissions() -> list:
    """Deny model writes on ``/large_tool_results/**``. Reads stay allowed.

    The pattern starts with the route prefix, so a composite whose default
    can execute accepts it.
    """
    from deepagents.middleware.filesystem import FilesystemPermission

    return [
        FilesystemPermission(
            operations=["write"],
            paths=["/large_tool_results/**"],
            mode="deny",
        )
    ]
