"""AgentCore Runtime as a sandbox: one runtime session per conversation.

The runtime runs our own image (``infra/sandbox-runtime``). Its PID 1 is
``eve-sandboxd``, and the backend talks only to it, with ``InvokeAgentRuntime``
(AgentCore forwards the body to the container's ``POST /invocations``):

- ``exec`` runs a command as user ``sandbox`` in the session jail, a user and
  network namespace whose only way out is an egress proxy that refuses
  non-public addresses. The agent's code cannot reach the metadata service, so
  it cannot read the runtime role's keys. ``sudo apt-get install`` goes through
  a root helper that accepts package names only.
- ``write_batch`` and ``read_batch`` move many files in one call as raw bytes,
  the way the Code Interpreter's ``writeFiles``/``readFiles`` do.
- ``fetch`` and ``push`` move files between the sandbox and presigned S3 URLs
  inside AWS. The URL stays in ``eve-sandboxd``: the agent never sees it.
- ``mark`` writes a random token the backend chose into a file only root can
  write; ``token`` reads it back.

There is no "create session" call. The first call with a new
``runtimeSessionId`` provisions the microVM. A session whose microVM was
stopped (idle timeout, max lifetime, unhealthy) comes back on the next call as
a fresh microVM with an empty filesystem, so the token file is missing there:
attach compares the token with the one stored at start and raises
``SandboxGone`` when they differ. Nothing held in memory can do this: AgentCore
restores microVMs from snapshots, so the kernel ``boot_id`` and any random
value ``eve-sandboxd`` drew at start repeat across microVMs (measured).

Settings:

- ``SANDBOX_RUNTIME_ARN`` (required): the agent runtime ARN.
- ``SANDBOX_RUNTIME_REGION``: defaults to the region in the ARN.
- ``SANDBOX_RUNTIME_QUALIFIER``: the endpoint, default ``DEFAULT``.
- ``SANDBOX_RUNTIME_MAX_LIFETIME_S``: the runtime's ``maxLifetime``, default
  and cap 28,800. Set it to what the runtime was created with.

``SANDBOX_COMMAND_TIMEOUT_S`` caps every command, as for the Code Interpreter.
Design and measurements: ``infra/sandbox-runtime/jail/PLAN.md``.
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
import uuid
from typing import Any, Callable, Optional

from deepagents.backends.protocol import (
    FILE_NOT_FOUND,
    INVALID_PATH,
    IS_DIRECTORY,
    PERMISSION_DENIED,
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox

logger = logging.getLogger(__name__)

PROVIDER = "agentcore-runtime"

_DEFAULT_QUALIFIER = "DEFAULT"
_LIFETIME_MAX_S = 28800
# The command must end, and its reply arrive, before the client gives up.
# Same budget as the Code Interpreter: SANDBOX_COMMAND_TIMEOUT_S is capped at 270.
_READ_TIMEOUT_S = 300
# botocore (urllib3) applies the connect timeout while it sends the request
# body too, so a short one cuts large uploads. Measured: a 20 s value cut
# every upload at exactly 20 s.
_CONNECT_TIMEOUT_S = 120
# eve-sandboxd accepts 1 to 3600 seconds.
_API_TIMEOUT_MAX_S = 3600
# Errors raised before the call reached eve-sandboxd. Sending it again is safe.
_RETRYABLE_CODES = frozenset(
    {"RetryableConflictException", "ThrottlingException", "ServiceUnavailableException"}
)
_RETRY_ATTEMPTS = 5
_RETRY_BASE_DELAY_S = 0.5
# GNU ``timeout`` exit code. ``_cap_command_timeout`` looks for it.
_TIMEOUT_EXIT_CODE = 124
_COMMAND_ERROR_PREFIX = "Error executing command: "
# One write_batch call carries at most this many bytes of file content; a
# larger file goes alone. InvokeAgentRuntime accepts up to 100,000,000 bytes.
_WRITE_BATCH_BYTES = 16 * 1024 * 1024
_READ_BATCH_PATHS = 200
_JSON = "application/json"
_BYTES = "application/octet-stream"
# eve_fileio.py error names. The first four are deepagents' own codes.
_FILE_ERRORS = {
    "file_not_found": FILE_NOT_FOUND,
    "is_directory": IS_DIRECTORY,
    "permission_denied": PERMISSION_DENIED,
    "invalid_path": INVALID_PATH,
}


class RuntimeCommandError(RuntimeError):
    """The service or eve-sandboxd refused a call before it produced a result."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def _error_code(exc: BaseException) -> str:
    if isinstance(exc, RuntimeCommandError):
        return exc.code
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error", {})
        if isinstance(error, dict):
            return str(error.get("Code", ""))
    return ""


def session_ended(exc: BaseException) -> bool:
    """True when the service reports that the runtime or the session does not exist."""
    return _error_code(exc) == "ResourceNotFoundException"


def region_from_arn(arn: str) -> str:
    """``arn:aws:bedrock-agentcore:<region>:<account>:runtime/<id>`` to its region."""
    parts = arn.split(":")
    return parts[3] if len(parts) > 5 and parts[3] else ""


def runtime_client(region: str) -> Any:
    """A data plane client that never resends a call by itself.

    A command is not idempotent, so botocore's own retries are off. Errors the
    service raises before the call reaches the sandbox are retried in ``_invoke``.
    """
    import boto3
    from botocore.config import Config

    return boto3.client(
        "bedrock-agentcore",
        region_name=region,
        config=Config(
            read_timeout=_READ_TIMEOUT_S,
            connect_timeout=_CONNECT_TIMEOUT_S,
            retries={"total_max_attempts": 1, "mode": "standard"},
        ),
    )


def _frame(path: str, size: int) -> bytes:
    return json.dumps({"path": path, "size": size}).encode("utf-8") + b"\n"


def _read_frames(body: bytes) -> list[tuple[dict[str, Any], bytes]]:
    """Split a ``read_batch`` reply: a JSON line, then ``size`` raw bytes, repeated."""
    stream = io.BytesIO(body)
    frames: list[tuple[dict[str, Any], bytes]] = []
    while True:
        line = stream.readline()
        if not line:
            return frames
        head = json.loads(line)
        size = int(head.get("size") or 0)
        data = stream.read(size)
        if len(data) != size:
            raise RuntimeCommandError("ShortReply", f"{head.get('path')}: {len(data)} of {size} bytes")
        frames.append((head, data))


def _file_error(name: Any) -> Optional[str]:
    if not name:
        return None
    return _FILE_ERRORS.get(str(name), str(name))


class AgentCoreRuntimeSandbox(BaseSandbox):
    """deepagents sandbox backed by one AgentCore Runtime session.

    File tools come from ``BaseSandbox`` and run through ``execute``. Uploads
    and downloads go to ``eve-sandboxd`` in batches of raw bytes.
    """

    def __init__(
        self,
        *,
        client: Any,
        runtime_arn: str,
        session_id: str,
        qualifier: str = _DEFAULT_QUALIFIER,
        sleep: Optional[Callable[[float], None]] = None,
    ) -> None:
        self._client = client
        self._runtime_arn = runtime_arn
        self._session_id = session_id
        self._qualifier = qualifier
        self._sleep = sleep or time.sleep

    @property
    def id(self) -> str:
        return self._session_id

    @property
    def runtime_arn(self) -> str:
        return self._runtime_arn

    # -- calls --------------------------------------------------------------

    def _invoke(self, payload: bytes, content_type: str) -> bytes:
        """Send one body to eve-sandboxd. Retry only errors raised before it got there."""
        for attempt in range(_RETRY_ATTEMPTS):
            try:
                response = self._client.invoke_agent_runtime(
                    agentRuntimeArn=self._runtime_arn,
                    runtimeSessionId=self._session_id,
                    qualifier=self._qualifier,
                    contentType=content_type,
                    accept=f"{_JSON}, {_BYTES}",
                    payload=payload,
                )
                return response["response"].read()
            except Exception as exc:
                code = _error_code(exc)
                if code not in _RETRYABLE_CODES or attempt == _RETRY_ATTEMPTS - 1:
                    raise
                logger.info(
                    "sandbox.runtime_retry sandbox_id=%s code=%s attempt=%s",
                    self._session_id,
                    code,
                    attempt + 1,
                )
                self._sleep(_RETRY_BASE_DELAY_S * (2**attempt))
        raise AssertionError("unreachable")

    def _op(self, **request: Any) -> dict[str, Any]:
        body = self._invoke(json.dumps(request).encode("utf-8"), _JSON)
        try:
            reply = json.loads(body)
        except ValueError as exc:
            raise RuntimeCommandError("BadReply", "eve-sandboxd reply is not JSON") from exc
        if not isinstance(reply, dict):
            raise RuntimeCommandError("BadReply", "eve-sandboxd reply is not an object")
        if "error" in reply and len(reply) == 1:
            raise RuntimeCommandError("SandboxRefused", str(reply["error"])[:300])
        return reply

    # -- commands -----------------------------------------------------------

    def run(self, command: str, timeout: int) -> tuple[str, Optional[int], str]:
        """Run *command* in the jail. Returns output, exit code and status.

        Raises when the service or eve-sandboxd refuses the call.
        """
        limit = max(1, min(int(timeout), _API_TIMEOUT_MAX_S))
        reply = self._op(op="exec", command=command, timeout=limit)
        status = "TIMED_OUT" if reply.get("timed_out") else "COMPLETED"
        exit_code = reply.get("exit_code")
        return str(reply.get("output") or ""), exit_code, status

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Run one command. Errors come back as a result, never raised.

        The ``Error executing command:`` prefix and the timeout sentence match
        the Code Interpreter backend, so ``_cap_command_timeout`` adds the
        same advice for both providers.
        """
        limit = int(timeout) if timeout and timeout > 0 else _API_TIMEOUT_MAX_S
        try:
            output, exit_code, status = self.run(command, limit)
        except Exception as exc:
            logger.warning(
                "sandbox.runtime_command_failed sandbox_id=%s error=%s",
                self._session_id,
                type(exc).__name__,
            )
            return ExecuteResponse(output=f"{_COMMAND_ERROR_PREFIX}{exc}", exit_code=1)
        if status == "TIMED_OUT":
            note = f"Command timed out after {limit} seconds."
            output = f"{output.rstrip()}\n{note}" if output.strip() else note
            exit_code = _TIMEOUT_EXIT_CODE
        return ExecuteResponse(output=output, exit_code=exit_code)

    # -- files --------------------------------------------------------------

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Write files with ``write_batch``. A failed file does not stop the rest.

        Files share a call up to ``_WRITE_BATCH_BYTES`` of content; a larger
        file goes alone. Every file is written as user ``sandbox``, and a path
        whose last part is a symlink is refused.
        """
        errors: list[Optional[str]] = [None] * len(files)
        batch: list[int] = []
        batch_bytes = 0

        def flush() -> None:
            nonlocal batch, batch_bytes
            if not batch:
                return
            body = io.BytesIO()
            body.write(b'{"op":"write_batch"}\n')
            for index in batch:
                path, content = files[index]
                body.write(_frame(path, len(content)))
                body.write(content)
            try:
                reply = json.loads(self._invoke(body.getvalue(), _BYTES))
                results = reply.get("results") if isinstance(reply, dict) else None
                if not isinstance(results, list) or len(results) != len(batch):
                    raise RuntimeCommandError("BadReply", "write_batch returned the wrong results")
                for index, result in zip(batch, results):
                    errors[index] = _file_error(result.get("error"))
            except Exception as exc:
                logger.warning(
                    "sandbox.runtime_upload_failed sandbox_id=%s files=%s error=%s",
                    self._session_id,
                    len(batch),
                    type(exc).__name__,
                )
                for index in batch:
                    errors[index] = f"upload failed: {type(exc).__name__}"
            batch, batch_bytes = [], 0

        for index, (path, content) in enumerate(files):
            if not path.startswith("/") or "\x00" in path:
                errors[index] = INVALID_PATH
                continue
            if batch and batch_bytes + len(content) > _WRITE_BATCH_BYTES:
                flush()
            batch.append(index)
            batch_bytes += len(content)
        flush()
        return [
            FileUploadResponse(path=path, error=errors[index])
            for index, (path, _content) in enumerate(files)
        ]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Read files with ``read_batch``, as user ``sandbox``. Regular files only."""
        found: dict[str, FileDownloadResponse] = {}
        valid = [p for p in paths if p.startswith("/") and "\x00" not in p]
        for start in range(0, len(valid), _READ_BATCH_PATHS):
            group = valid[start : start + _READ_BATCH_PATHS]
            try:
                body = self._invoke(
                    json.dumps({"op": "read_batch", "paths": group}).encode("utf-8"), _JSON
                )
                frames = _read_frames(body)
            except Exception as exc:
                logger.warning(
                    "sandbox.runtime_download_failed sandbox_id=%s files=%s error=%s",
                    self._session_id,
                    len(group),
                    type(exc).__name__,
                )
                for path in group:
                    found[path] = FileDownloadResponse(
                        path=path, error=f"download failed: {type(exc).__name__}"
                    )
                continue
            for head, data in frames:
                path = str(head.get("path"))
                error = _file_error(head.get("error"))
                # A later frame for the same path reports that it changed mid-read.
                found[path] = (
                    FileDownloadResponse(path=path, error=error)
                    if error
                    else FileDownloadResponse(path=path, content=data)
                )
        responses = []
        for path in paths:
            if path in found:
                responses.append(found[path])
            elif path in valid:
                responses.append(FileDownloadResponse(path=path, error="download failed: no reply"))
            else:
                responses.append(FileDownloadResponse(path=path, error=INVALID_PATH))
        return responses

    def fetch_urls(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Download presigned S3 GET URLs into the sandbox, inside AWS.

        Each item is ``{"url", "path", "max_bytes"?}``. eve-sandboxd keeps the
        URL in its own memory and writes the file as ``sandbox``. Only
        ``https://*.amazonaws.com`` URLs are accepted, so this does not work
        against a local MinIO.
        """
        return list(self._op(op="fetch", items=items).get("results") or [])

    def push_urls(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Upload sandbox files to presigned S3 PUT URLs, inside AWS.

        Each item is ``{"path", "url", "size"}``. Sign the URL with
        ``ContentLength`` = ``size``: S3 then refuses any other size, which
        keeps a storage quota reservation exact. Results carry size and sha256.
        """
        return list(self._op(op="push", items=items).get("results") or [])

    # -- lifecycle ----------------------------------------------------------

    def mark(self) -> str:
        """Write a new token into this microVM and return it.

        The first call on a new session id; it also boots the microVM.
        """
        token = uuid.uuid4().hex
        written = str(self._op(op="mark", token=token).get("token") or "")
        if written != token:
            raise RuntimeCommandError("TokenNotWritten", "eve-sandboxd did not store the token")
        return token

    def token(self) -> str:
        """The token this microVM holds. Empty for a microVM start never marked."""
        return str(self._op(op="token").get("token") or "")

    def stop(self) -> None:
        """Stop the session's microVM. A session that is already gone counts as stopped."""
        try:
            self._client.stop_runtime_session(
                agentRuntimeArn=self._runtime_arn,
                runtimeSessionId=self._session_id,
                qualifier=self._qualifier,
            )
        except Exception as exc:
            if not session_ended(exc):
                raise


def new_session_id() -> str:
    """A runtime session id. The service requires at least 33 characters."""
    return f"eve-{uuid.uuid4()}"


class RuntimeSettings:
    """``SANDBOX_RUNTIME_*`` read when a turn starts."""

    def __init__(self, runtime_arn: str, region: str, qualifier: str, lifetime: int):
        self.runtime_arn = runtime_arn
        self.region = region
        self.qualifier = qualifier
        self.lifetime = lifetime

    @classmethod
    def from_env(cls, require: Callable[[str], str]) -> "RuntimeSettings":
        arn = require("SANDBOX_RUNTIME_ARN")
        region = os.environ.get("SANDBOX_RUNTIME_REGION", "").strip() or region_from_arn(arn)
        if not region:
            raise ValueError("SANDBOX_RUNTIME_REGION is required when the ARN has no region")
        qualifier = (
            os.environ.get("SANDBOX_RUNTIME_QUALIFIER", "").strip() or _DEFAULT_QUALIFIER
        )
        raw = os.environ.get("SANDBOX_RUNTIME_MAX_LIFETIME_S", "").strip()
        try:
            lifetime = int(raw) if raw else _LIFETIME_MAX_S
        except ValueError:
            lifetime = _LIFETIME_MAX_S
        if lifetime < 1:
            lifetime = _LIFETIME_MAX_S
        return cls(arn, region, qualifier, min(lifetime, _LIFETIME_MAX_S))


# The deep graph's prompt (eve-esa-agents, ``graphs/deep/prompts.yaml``)
# describes the Code Interpreter: no root, and apt, dnf and sudo forbidden.
# These are the first words of each of those lines. This sandbox replaces them
# with ENVIRONMENT_NOTE, because a model told that apt fails never calls it.
_CODE_INTERPRETER_LINES = (
    "The sandbox runs Amazon Linux 2023",
    "Many Python libraries are preinstalled",
    "For geospatial data, pip install",
)

ENVIRONMENT_NOTE = (
    "The sandbox runs Ubuntu 26.04 on arm64 (aarch64). Your commands run as the "
    "normal user `sandbox`; there is no root.\n"
    "Install a missing system package or command-line tool with "
    "`sudo apt-get install -y <package>`. Package lists are refreshed for you, so "
    "do not run `apt-get update`. Give plain package names only: options such as "
    "`-o`, PPAs and .deb files are not available. An install prints many lines, "
    "so send them to a log and print only the result: `sudo apt-get install -y "
    "<package> > /tmp/apt.log 2>&1; echo exit=$?`. Do not read the log page by "
    "page. When the exit code is not 0, read the last lines: `tail -20 /tmp/apt.log`. "
    "Do the same for any other long install, such as pip.\n"
    "Already installed: the GDAL command-line tools (gdalinfo, gdalwarp, ogr2ogr), "
    "PROJ, git, jq, curl, wget and zip. Not installed, but available with "
    "apt-get: ffmpeg, imagemagick, and build-essential for packages that must "
    "be compiled.\n"
    "python3 and pip use a virtual environment that already has numpy, pandas, "
    "scipy, matplotlib, seaborn, scikit-learn, xarray, netCDF4, h5py, rasterio, "
    "geopandas, shapely and pyproj. Try the import before you install anything. "
    "Install a missing Python library with pip install.\n"
    "When apt-get says a package has no installation candidate and pip does not "
    "have it either, it cannot be installed here: say so instead of trying other "
    "package managers.\n"
    "Internet access is HTTP and HTTPS only, through a proxy that is already set "
    "in the environment (HTTPS_PROXY). curl, wget, pip, git over https, requests, "
    "httpx and GDAL /vsicurl/ work. DNS lookups in your own code, ssh, git@ URLs "
    "and other raw sockets do not. Private and internal addresses are blocked."
)


def system_prompt(prompt: str) -> str:
    """*prompt* with the Code Interpreter's sandbox lines replaced by ENVIRONMENT_NOTE.

    The note takes the place of the first line it replaces. When none of those
    lines is there, the note is appended, so the model still learns how to
    install packages.
    """
    kept: list[str] = []
    placed = False
    for line in prompt.splitlines():
        if line.strip().startswith(_CODE_INTERPRETER_LINES):
            if not placed:
                indent = line[: len(line) - len(line.lstrip())]
                kept.extend(indent + part for part in ENVIRONMENT_NOTE.splitlines())
                placed = True
            continue
        kept.append(line)
    if not placed:
        logger.warning("sandbox.prompt_lines_not_found provider=%s", PROVIDER)
        kept.extend(["", "## Sandbox system", *ENVIRONMENT_NOTE.splitlines()])
    return "\n".join(kept)
