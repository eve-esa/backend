"""Files attached to a message reach the agent by sandbox path."""

from types import SimpleNamespace

import pytest
from bson import ObjectId

from src.database.models.artifact import Artifact
from src.services.agents.core.runner import _attached_files, _build_initial_messages
from src.services.mcp.artifact_context import artifact_context
from src.services.mcp.conversation_artifacts import attached_file_paths
from tests.test_conversation_artifacts import _AgentCoreSandbox, _Sandbox, _Store


@pytest.mark.no_db
def test_human_message_lists_the_attached_paths():
    request = SimpleNamespace(query="What is in this image?")

    messages = _build_initial_messages(
        request,
        [],
        attached_files=["/artifacts/a1/scoring.png", "/artifacts/a2/notes.csv"],
    )

    assert messages[-1].content == (
        "What is in this image?\n\n"
        "## Attached files\n"
        "The user attached the following files. They are in the sandbox. Before you "
        "answer about a file's contents, open it yourself with read_file:\n"
        "/artifacts/a1/scoring.png\n"
        "/artifacts/a2/notes.csv"
    )


@pytest.mark.no_db
def test_human_message_without_attachments_is_the_query():
    request = SimpleNamespace(query="Hello")

    assert _build_initial_messages(request, [])[-1].content == "Hello"


@pytest.mark.no_db
async def test_confirmed_document_exports_are_grouped_separately_from_ordinary_files(monkeypatch):
    from unittest.mock import AsyncMock

    from src.services.agents.core import runner

    doc = "6b21162d2fbd3d499c8f473a"
    prefix = "test/uploads/"
    store = _Store({prefix + "document.md": b"Resume", prefix + "pages.jsonl": b"{}"})
    monkeypatch.setattr("src.services.mcp.conversation_artifacts.storage_service", store)
    monkeypatch.setattr(
        runner, "attached_document_files", AsyncMock(return_value=[(doc + "/resume.md", prefix + "document.md")])
    )
    image = "/artifacts/image/plot.png"
    monkeypatch.setattr(runner, "_attached_artifact_files", AsyncMock(return_value=[image]))
    request = SimpleNamespace(query="What's this?", attached_collection_id="c")
    with artifact_context("user", "c") as ctx:
        lease = SimpleNamespace(backend=_AgentCoreSandbox(), fresh=True)
        paths = await _attached_files(request, "user", "c", lease)
        message = _build_initial_messages(request, [], attached_files=paths)[-1].content
        assert ctx.document_paths == {f"/artifacts/{doc}/resume.md", f"/artifacts/{doc}/pages.jsonl"}
        assert message.startswith("What's this?\n\n## Attached files")
        assert image in message
        assert "use read_file on the Text path first" in message
        assert f"Document 1:\n  Text: /artifacts/{doc}/resume.md\n  Page records: /artifacts/{doc}/pages.jsonl" in message
        assert "geometry.jsonl.gz" not in message


@pytest.mark.no_db
def test_a_key_outside_the_conversation_folder_has_no_path():
    inside = "users/u1/conversations/c1/artifacts/a1/pic.png"
    pending = "users/u1/artifacts/0f3c.png"

    assert attached_file_paths("u1", "c1", [inside, pending]) == [
        ("/artifacts/a1/pic.png", inside)
    ]


async def _seed(user_id: str, conversation_id: str, filename: str) -> str:
    oid = ObjectId()
    key = f"users/{user_id}/conversations/{conversation_id}/artifacts/{oid}/{filename}"
    await Artifact.get_collection().insert_one(
        {
            "_id": oid,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "key": key,
            "filename": filename,
            "content_type": "image/png",
            "size_bytes": 3,
            "source": {"type": "upload"},
        }
    )
    return str(oid)


@pytest.mark.asyncio
async def test_reused_sandbox_gets_the_attached_files(monkeypatch):
    user_id, conversation_id = str(ObjectId()), str(ObjectId())
    mine = await _seed(user_id, conversation_id, "pic.png")
    other = await _seed(str(ObjectId()), conversation_id, "theirs.png")
    try:
        key = f"users/{user_id}/conversations/{conversation_id}/artifacts/{mine}/pic.png"
        monkeypatch.setattr(
            "src.services.mcp.conversation_artifacts.storage_service",
            _Store({key: b"png"}),
        )
        sandbox = _Sandbox()
        lease = SimpleNamespace(backend=sandbox, fresh=False)
        request = SimpleNamespace(artifact_ids=[mine, other])

        paths = await _attached_files(request, user_id, conversation_id, lease)

        assert paths == [f"/artifacts/{mine}/pic.png"]
        assert sandbox.files == [(f"/artifacts/{mine}/pic.png", b"png")]
    finally:
        await Artifact.get_collection().delete_many(
            {"_id": {"$in": [ObjectId(mine), ObjectId(other)]}}
        )


@pytest.mark.asyncio
async def test_fresh_sandbox_is_not_copied_into_again(monkeypatch):
    user_id, conversation_id = str(ObjectId()), str(ObjectId())
    mine = await _seed(user_id, conversation_id, "pic.png")
    try:
        monkeypatch.setattr(
            "src.services.mcp.conversation_artifacts.storage_service", _Store({})
        )
        sandbox = _Sandbox()
        lease = SimpleNamespace(backend=sandbox, fresh=True)
        request = SimpleNamespace(artifact_ids=[mine])

        paths = await _attached_files(request, user_id, conversation_id, lease)

        assert paths == [f"/artifacts/{mine}/pic.png"]
        assert sandbox.files == []
        assert await _attached_files(request, user_id, conversation_id, None) == []
    finally:
        await Artifact.get_collection().delete_many({"_id": ObjectId(mine)})


# --- a conversation's attached documents ---------------------------------------


async def _seed_document(collection_id: str, **fields) -> str:
    from src.database.models.document import Document

    oid = ObjectId()
    prefix = f"users/u1/conversations/{collection_id}/uploads/{oid}/"
    await Document.get_collection().insert_one(
        {
            "_id": oid,
            "user_id": "u1",
            "collection_id": collection_id,
            "chunk_count": 3,
            "status": "ready",
            "storage_key": prefix + fields.pop("original", "original.pdf"),
            **fields,
        }
    )
    return str(oid)


@pytest.mark.asyncio
async def test_the_conversation_documents_are_copied_in_every_turn(monkeypatch):
    """Since main gives attached files to the agent in its sandbox, the agent
    opens "this pdf" with its file tools: the parsed Markdown has to be there."""
    from src.database.models.document import Document

    collection_id = str(ObjectId())
    parsed = await _seed_document(
        collection_id, name="nasa-scan.pdf", file_type="pdf", parser="unstructured"
    )
    note = await _seed_document(
        collection_id, name="notes.md", file_type="md", original="original.md"
    )
    unparsed = await _seed_document(collection_id, name="old.pdf", file_type="pdf")
    pending = await _seed_document(
        collection_id, name="later.pdf", file_type="pdf", parser="unstructured", chunk_count=0
    )
    prefix = f"users/u1/conversations/{collection_id}/uploads/"
    try:
        monkeypatch.setattr(
            "src.services.mcp.conversation_artifacts.storage_service",
            _Store(
                {
                    f"{prefix}{parsed}/document.md": b"# NASA scan",
                    f"{prefix}{parsed}/pages.jsonl": b'{"page":1}',
                    f"{prefix}{parsed}/geometry.jsonl.gz": b"compressed",
                    f"{prefix}{note}/original.md": b"my notes",
                }
            ),
        )
        for fresh in (True, False):  # a new sandbox has not restored them either
            sandbox = _Sandbox()
            request = SimpleNamespace(artifact_ids=[], attached_collection_id=collection_id)
            lease = SimpleNamespace(backend=sandbox, fresh=fresh)

            paths = await _attached_files(request, "u1", collection_id, lease)

            assert paths == [
                f"/artifacts/{parsed}/nasa-scan.md",
                f"/artifacts/{note}/notes.md",
                f"/artifacts/{parsed}/pages.jsonl",
                f"/artifacts/{parsed}/geometry.jsonl.gz",
            ]
            assert sandbox.files == [
                (f"/artifacts/{parsed}/nasa-scan.md", b"# NASA scan"),
                (f"/artifacts/{note}/notes.md", b"my notes"),
                (f"/artifacts/{parsed}/pages.jsonl", b'{"page":1}'),
                (f"/artifacts/{parsed}/geometry.jsonl.gz", b"compressed"),
            ]
        assert unparsed and pending  # an unparsed PDF and an unfinished upload: retrieval only
    finally:
        await Document.get_collection().delete_many({"collection_id": collection_id})


@pytest.mark.asyncio
async def test_a_failing_document_lookup_keeps_the_attached_files(monkeypatch):
    user_id, conversation_id = str(ObjectId()), str(ObjectId())
    mine = await _seed(user_id, conversation_id, "pic.png")
    try:
        key = f"users/{user_id}/conversations/{conversation_id}/artifacts/{mine}/pic.png"
        monkeypatch.setattr(
            "src.services.mcp.conversation_artifacts.storage_service", _Store({key: b"png"})
        )

        async def broken(_collection_id):
            raise RuntimeError("mongo down")

        monkeypatch.setattr("src.services.agents.core.runner.attached_document_files", broken)
        request = SimpleNamespace(artifact_ids=[mine], attached_collection_id=conversation_id)
        lease = SimpleNamespace(backend=_Sandbox(), fresh=False)

        assert await _attached_files(request, user_id, conversation_id, lease) == [
            f"/artifacts/{mine}/pic.png"
        ]
    finally:
        await Artifact.get_collection().delete_many({"_id": ObjectId(mine)})



# backend#414 review: every turn copied every attached document, with no cap and no timeout.


async def _two_parsed_documents(collection_id: str) -> tuple[str, str]:
    a = await _seed_document(collection_id, name="a.pdf", file_type="pdf", parser="unstructured")
    b = await _seed_document(collection_id, name="b.pdf", file_type="pdf", parser="unstructured")
    return a, b


@pytest.mark.asyncio
@pytest.mark.parametrize("sandbox_type", [_Sandbox, _AgentCoreSandbox])
async def test_a_reused_sandbox_gets_only_the_missing_documents(monkeypatch, sandbox_type):
    from src.database.models.document import Document

    collection_id = str(ObjectId())
    a, b = await _two_parsed_documents(collection_id)
    prefix = f"users/u1/conversations/{collection_id}/uploads/"
    store = _Store({f"{prefix}{a}/document.md": b"# A", f"{prefix}{b}/document.md": b"# B"})
    try:
        monkeypatch.setattr("src.services.mcp.conversation_artifacts.storage_service", store)
        sandbox = sandbox_type(present=(f"/artifacts/{a}/a.md",))  # an earlier turn copied it
        request = SimpleNamespace(artifact_ids=[], attached_collection_id=collection_id)

        paths = await _attached_files(request, "u1", collection_id, SimpleNamespace(backend=sandbox, fresh=False))

        assert paths == [f"/artifacts/{a}/a.md", f"/artifacts/{b}/b.md"]
        assert sandbox.files == [(f"/artifacts/{b}/b.md", b"# B")]  # only the missing one
        assert store.fetched == [f"{prefix}{b}/document.md"]
    finally:
        await Document.get_collection().delete_many({"collection_id": collection_id})


@pytest.mark.asyncio
async def test_documents_past_the_byte_budget_are_neither_copied_nor_named(monkeypatch):
    from src.database.models.document import Document

    collection_id = str(ObjectId())
    a, b = await _two_parsed_documents(collection_id)
    prefix = f"users/u1/conversations/{collection_id}/uploads/"
    store = _Store({f"{prefix}{a}/document.md": b"x" * 600, f"{prefix}{b}/document.md": b"y" * 600})
    try:
        monkeypatch.setattr("src.services.mcp.conversation_artifacts.storage_service", store)
        monkeypatch.setattr("src.services.agents.core.tool_results.RESTORE_MAX_BYTES", 1000)
        sandbox = _Sandbox()
        request = SimpleNamespace(artifact_ids=[], attached_collection_id=collection_id)

        paths = await _attached_files(request, "u1", collection_id, SimpleNamespace(backend=sandbox, fresh=True))

        assert paths == [f"/artifacts/{a}/a.md"]
        assert [p for p, _ in sandbox.files] == [f"/artifacts/{a}/a.md"]
        assert store.fetched == [f"{prefix}{a}/document.md"]  # the second was never downloaded
    finally:
        await Document.get_collection().delete_many({"collection_id": collection_id})


@pytest.mark.asyncio
async def test_a_document_whose_upload_failed_is_not_named(monkeypatch):
    from src.database.models.document import Document

    collection_id = str(ObjectId())
    a, b = await _two_parsed_documents(collection_id)
    prefix = f"users/u1/conversations/{collection_id}/uploads/"
    store = _Store({f"{prefix}{a}/document.md": b"# A", f"{prefix}{b}/document.md": b"# B"})
    try:
        monkeypatch.setattr("src.services.mcp.conversation_artifacts.storage_service", store)
        sandbox = _AgentCoreSandbox(refuse=(f"/artifacts/{b}/b.md",))  # e.g. the session expired
        request = SimpleNamespace(artifact_ids=[], attached_collection_id=collection_id)

        paths = await _attached_files(request, "u1", collection_id, SimpleNamespace(backend=sandbox, fresh=True))

        assert paths == [f"/artifacts/{a}/a.md"]
    finally:
        await Document.get_collection().delete_many({"collection_id": collection_id})


@pytest.mark.asyncio
async def test_a_slow_copy_stops_and_names_only_what_landed(monkeypatch):
    import asyncio

    from src.database.models.document import Document

    collection_id = str(ObjectId())
    a, b = await _two_parsed_documents(collection_id)
    prefix = f"users/u1/conversations/{collection_id}/uploads/"
    store = _Store({f"{prefix}{a}/document.md": b"# A", f"{prefix}{b}/document.md": b"# B"})
    real_get = store.get_object

    async def slow_second(key):
        if key.endswith(f"{b}/document.md"):
            await asyncio.sleep(5)
        return await real_get(key)

    store.get_object = slow_second
    try:
        monkeypatch.setattr("src.services.mcp.conversation_artifacts.storage_service", store)
        monkeypatch.setattr("src.services.agents.core.runner._ATTACHED_DOCUMENTS_COPY_S", 0.3)
        sandbox = _Sandbox()
        request = SimpleNamespace(artifact_ids=[], attached_collection_id=collection_id)

        paths = await _attached_files(request, "u1", collection_id, SimpleNamespace(backend=sandbox, fresh=True))

        assert paths == [f"/artifacts/{a}/a.md"]
    finally:
        await Document.get_collection().delete_many({"collection_id": collection_id})


@pytest.mark.asyncio
async def test_stop_during_the_copy_cancels_at_once_and_copies_nothing_more(monkeypatch):
    """Stop cancels the turn's task. The copy must not swallow that (its own timeout is
    anyio's, its error handling catches Exception only) and must not start another file."""
    import asyncio
    import time

    from fastapi.concurrency import run_in_threadpool

    from src.database.models.document import Document

    collection_id = str(ObjectId())
    a, b = await _two_parsed_documents(collection_id)
    prefix = f"users/u1/conversations/{collection_id}/uploads/"
    store = _Store({f"{prefix}{a}/document.md": b"# A", f"{prefix}{b}/document.md": b"# B"})
    real_get = store.get_object

    async def slow_like_s3(key):
        await run_in_threadpool(time.sleep, 1.0)  # boto3 reads in a worker thread
        return await real_get(key)

    store.get_object = slow_like_s3
    try:
        monkeypatch.setattr("src.services.mcp.conversation_artifacts.storage_service", store)
        sandbox = _Sandbox()
        request = SimpleNamespace(artifact_ids=[], attached_collection_id=collection_id)
        task = asyncio.create_task(
            _attached_files(request, "u1", collection_id, SimpleNamespace(backend=sandbox, fresh=True))
        )
        await asyncio.sleep(0.2)  # the first download is in flight

        stopped_at = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert time.monotonic() - stopped_at < 0.5  # not after the download, not after 30 s
        await asyncio.sleep(1.5)
        assert sandbox.files == []  # the file in flight was not uploaded, the next not started
    finally:
        await Document.get_collection().delete_many({"collection_id": collection_id})


@pytest.mark.no_db
@pytest.mark.asyncio
async def test_direct_answer_fills_missing_exports_and_releases_lease(monkeypatch):
    from unittest.mock import AsyncMock

    from src.services.agents.core import runner

    prefix = "users/u/conversations/c/uploads/d/"
    sandbox = _Sandbox(present=("/artifacts/d/paper.md",))
    lease = SimpleNamespace(backend=sandbox, fresh=False)
    store = _Store({prefix + "pages.jsonl": b"pages", prefix + "geometry.jsonl.gz": b"gzip"})
    release = AsyncMock()
    monkeypatch.setattr("src.services.mcp.conversation_artifacts.storage_service", store)
    monkeypatch.setattr(runner, "documents_in_sandbox", lambda: True)
    monkeypatch.setattr(runner, "sandbox_provider_set", lambda: True)
    monkeypatch.setattr(runner, "acquire_sandbox", AsyncMock(return_value=lease))
    monkeypatch.setattr(runner, "release_sandbox", release)
    monkeypatch.setattr(
        runner, "attached_document_files", AsyncMock(return_value=[("d/paper.md", prefix + "document.md")])
    )
    request = SimpleNamespace(attached_collection_id="c")
    await runner._publish_direct_documents(request, "u", "c")
    await runner._publish_direct_documents(request, "u", "c")
    assert release.await_count == 2
    release.assert_awaited_with(lease)
    assert store.fetched == [prefix + "pages.jsonl", prefix + "geometry.jsonl.gz"]
    assert sandbox.files == [
        ("/artifacts/d/pages.jsonl", b"pages"),
        ("/artifacts/d/geometry.jsonl.gz", b"gzip"),
    ]


@pytest.mark.no_db
@pytest.mark.asyncio
async def test_parser_exports_cannot_displace_another_documents_text(monkeypatch):
    from unittest.mock import AsyncMock

    from src.services.agents.core import runner

    pairs = [("a/a.md", "a/document.md"), ("b/b.md", "b/document.md")]
    store = _Store({key: b"text" for _, key in pairs} | {"a/pages.jsonl": b"data", "a/geometry.jsonl.gz": b"gz"})
    monkeypatch.setattr("src.services.mcp.conversation_artifacts.storage_service", store)
    monkeypatch.setattr("src.services.agents.core.tool_results.RESTORE_MAX_BYTES", 8)
    monkeypatch.setattr(runner, "attached_document_files", AsyncMock(return_value=pairs))
    lease = SimpleNamespace(backend=_Sandbox(), fresh=True)
    paths = await runner._attached_document_files(SimpleNamespace(attached_collection_id="c"), "c", lease)
    assert paths == ["/artifacts/a/a.md", "/artifacts/b/b.md"]
    assert store.fetched == ["a/document.md", "b/document.md"]


@pytest.mark.no_db
@pytest.mark.asyncio
async def test_disconnect_during_direct_sandbox_start_still_releases_lease(monkeypatch):
    import anyio

    from src.services.agents.core import runner

    events = []
    with anyio.CancelScope() as stream:
        async def acquire(*args, **kwargs):
            stream.cancel()
            await anyio.sleep(0)
            events.append("registered")
            return SimpleNamespace(backend=_Sandbox(), fresh=True)

        async def release(lease):
            await anyio.sleep(0)
            events.append("released")

        async def attach(*args):
            await anyio.sleep(0)
            events.append("copied")

        monkeypatch.setattr(runner, "documents_in_sandbox", lambda: True)
        monkeypatch.setattr(runner, "sandbox_provider_set", lambda: True)
        monkeypatch.setattr(runner, "acquire_sandbox", acquire)
        monkeypatch.setattr(runner, "release_sandbox", release)
        monkeypatch.setattr(runner, "_attached_document_files", attach)
        await runner._publish_direct_documents(SimpleNamespace(), "u", "c")
    assert events == ["registered", "released"]
