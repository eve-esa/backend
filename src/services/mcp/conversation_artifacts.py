"""The one copy of an MCP artifact, and the sandbox file that mirrors it.

The bytes live at
``users/{user_id}/conversations/{conversation_id}/artifacts/{file_path}``.
``file_path`` is ``{artifact_id}/{filename}``. ``Artifact.key`` is that object
key. The model hears only the sandbox path ``/artifacts/{file_path}``, which
is that key with the conversation prefix removed.

A new sandbox copies the prefix in before the turn. A file persisted while a
sandbox is already up is uploaded immediately. An upload failure is logged.
The object remains the copy a later sandbox restores.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from fastapi.concurrency import run_in_threadpool

from src.services.agents.core.tool_results import (
    RESTORE_MAX_BYTES,
    RESTORE_MAX_OBJECTS,
)
from src.services.storage import ObjectNotFoundError, storage_service

logger = logging.getLogger(__name__)

# No trailing slash. The shell rewrite matches this token, same as ``/skills``.
SANDBOX_PREFIX = "/artifacts"


def file_path_for(artifact_id: str, filename: str) -> str:
    """``{artifact_id}/{basename}`` under the conversation ``artifacts`` folder."""
    raw = (filename or "").replace("\\", "/").strip()
    name = os.path.basename(raw) or "file"
    if name in {".", ".."}:
        name = "file"
    return f"{artifact_id}/{name}"


def object_key(user_id: str, conversation_id: str, file_path: str) -> str:
    return (
        f"users/{user_id}/conversations/{conversation_id}/artifacts/{file_path}"
    )


def sandbox_path(file_path: str) -> str:
    """Path the model reads. The conversation prefix is not part of it."""
    return f"{SANDBOX_PREFIX}/{file_path}"


def conversation_prefix(user_id: str, conversation_id: str) -> str:
    return f"users/{user_id}/conversations/{conversation_id}/artifacts/"


async def upload_artifact(
    sandbox_backend: Any, path: str, data: bytes
) -> bool:
    """Copy one file into the live sandbox. True when it landed.

    A missing uploader is a no-op and answers False.
    """
    if sandbox_backend is None:
        return False
    payload = [(path, data)]
    upload = getattr(sandbox_backend, "aupload_files", None)
    try:
        if upload is not None:
            return _log_upload_errors(await upload(payload))
        sync_upload = getattr(sandbox_backend, "upload_files", None)
        if sync_upload is None:
            return False
        return _log_upload_errors(await run_in_threadpool(sync_upload, payload))
    except Exception:
        logger.warning("artifacts.upload_failed path=%s", path, exc_info=True)
        return False


async def restore_artifacts(
    sandbox_backend: Any, user_id: str, conversation_id: str
) -> None:
    """Copy this conversation's ``artifacts`` objects into a new sandbox.

    A failure is logged and swallowed. The turn still runs.
    """
    try:
        await _restore(sandbox_backend, user_id, conversation_id)
    except Exception:
        logger.warning(
            "artifacts.restore_failed conversation_id=%s",
            conversation_id,
            exc_info=True,
        )


async def _restore(
    sandbox_backend: Any, user_id: str, conversation_id: str
) -> None:
    if sandbox_backend is None or not user_id or not conversation_id:
        return
    upload = getattr(sandbox_backend, "upload_files", None)
    if upload is None:
        logger.warning("artifacts.restore_skipped reason=no_upload")
        return
    prefix = conversation_prefix(user_id, conversation_id)
    records, truncated = await run_in_threadpool(
        storage_service.list_key_records, prefix, RESTORE_MAX_OBJECTS
    )
    if truncated:
        logger.info(
            "artifacts.restore_truncated conversation_id=%s", conversation_id
        )
    files: list[tuple[str, bytes]] = []
    total = 0
    for record in records:
        size = int(record.get("size") or 0)
        if size > RESTORE_MAX_BYTES or total + size > RESTORE_MAX_BYTES:
            logger.info(
                "artifacts.restore_skipped_size key=%s size=%s",
                record.get("key"),
                size,
            )
            continue
        key = record.get("key") or ""
        relative = key[len(prefix) :] if key.startswith(prefix) else ""
        if _rejected(relative):
            continue
        try:
            response = await storage_service.get_object(key)
            body = await run_in_threadpool(_read_body, response)
        except ObjectNotFoundError:
            continue
        except Exception:
            logger.warning(
                "artifacts.restore_read_failed key=%s", key, exc_info=True
            )
            continue
        total += len(body)
        files.append((sandbox_path(relative), body))
    if not files:
        return
    _log_upload_errors(await run_in_threadpool(upload, files))


def attached_file_paths(
    user_id: str, conversation_id: str, keys: list[str]
) -> list[tuple[str, str]]:
    """``(sandbox path, object key)`` for each key in the conversation's folder.

    A key elsewhere (an upload whose move failed) has no sandbox copy, so it
    is left out.
    """
    prefix = conversation_prefix(user_id, conversation_id)
    paths = []
    for key in keys:
        relative = key[len(prefix) :] if key.startswith(prefix) else ""
        if not _rejected(relative):
            paths.append((sandbox_path(relative), key))
    return paths


async def copy_into_sandbox(
    sandbox_backend: Any, files: list[tuple[str, str]]
) -> None:
    """Copy ``(sandbox path, object key)`` files into a sandbox that is already up.

    A new sandbox gets them from ``restore_artifacts``. A file that cannot be
    read is logged and skipped. The turn still runs.
    """
    for path, key in files:
        try:
            response = await storage_service.get_object(key)
            body = await run_in_threadpool(_read_body, response)
        except Exception:
            logger.warning("artifacts.attach_read_failed key=%s", key, exc_info=True)
            continue
        await upload_artifact(sandbox_backend, path, body)


async def sandbox_paths_present(sandbox_backend: Any, root: str = SANDBOX_PREFIX) -> set[str]:
    """Paths of the files two levels under *root* (``{id}/{name}``) in a live sandbox.

    Each path is in the form the model reads, ``{root}/{id}/{name}``: AgentCore
    resolves *root* under the session cwd and answers absolute paths there,
    OpenSandbox answers *root* as given. One glob. A failure answers the empty
    set: the caller then copies again.
    """
    glob = getattr(sandbox_backend, "aglob", None)
    try:
        if glob is not None:
            result = await glob("*/*", path=root)
        else:
            result = await run_in_threadpool(sandbox_backend.glob, "*/*", root)
    except Exception:
        logger.warning("artifacts.sandbox_glob_failed", exc_info=True)
        return set()
    matches = getattr(result, "matches", None) or []
    present = set()
    for match in matches:
        if not isinstance(match, dict) or match.get("is_dir"):
            continue
        parts = [part for part in str(match.get("path") or "").split("/") if part]
        if len(parts) >= 2:
            present.add(f"{root}/{parts[-2]}/{parts[-1]}")
    return present


async def copy_within_budget(
    sandbox_backend: Any, files: list[tuple[str, str]], max_bytes: int, copied: list[str]
) -> None:
    """Copy ``(sandbox path, object key)`` files in order while their sizes fit *max_bytes*.

    The size is read before the download, so a file past the budget is never fetched. Each
    copied path is appended to *copied* as it lands, so a caller that stops this on a timeout
    knows what is in the sandbox. A file that cannot be read or uploaded is logged and skipped,
    and is not appended.
    """
    left = max_bytes
    for path, key in files:
        try:
            size = await storage_service.object_size(key)
        except Exception:
            logger.warning("artifacts.attach_size_failed key=%s", key, exc_info=True)
            continue
        if size <= 0 or size > left:
            logger.info("artifacts.attach_skipped_size key=%s size=%s left=%s", key, size, left)
            continue
        try:
            response = await storage_service.get_object(key)
            body = await run_in_threadpool(_read_body, response)
        except Exception:
            logger.warning("artifacts.attach_read_failed key=%s", key, exc_info=True)
            continue
        left -= len(body)
        if await upload_artifact(sandbox_backend, path, body):
            copied.append(path)


def _rejected(relative: str) -> bool:
    if not relative or relative.startswith("/"):
        return True
    return any(part in {"", ".", ".."} for part in relative.split("/"))


def _read_body(response: dict) -> bytes:
    body = response["Body"]
    try:
        return body.read()
    finally:
        close = getattr(body, "close", None)
        if close is not None:
            close()


def _upload_error(response: Any) -> Optional[str]:
    if isinstance(response, dict):
        return response.get("error")
    return getattr(response, "error", None)


def _log_upload_errors(responses: Any) -> bool:
    """Log each upload error. True when no response carries one."""
    clean = True
    for response in responses or []:
        error = _upload_error(response)
        if error:
            clean = False
            logger.warning("artifacts.upload_failed error=%s", error)
    return clean
