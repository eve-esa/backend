"""Documents parsed while attached to the composer: the draft's progress, its attach on Send,
and what is left after a removal, a failure or an expiry."""

import io
from datetime import datetime, timedelta, timezone

import pytest
from bson import ObjectId

from src.database.models.collection import Collection
from src.database.models.document import Document
from src.database.models.document_draft import DocumentDraft
from src.services import document_drafts
from src.services.conversation_documents import attached_document_files
from src.services.document_ingest import handle_parse_result
from tests.test_document_ingest import (  # noqa: F401
    MARKDOWN,
    _empty_queue,
    _job,
    _new_conversation,
    _parser_writes_markdown,
    _slots,
    _used,
    sandbox_mode,
    world,
)
from tests.utils.cleaner import cleanup_models
from tests.utils.utils import create_test_user_and_token

PDF = b"%PDF-1.4 a paper"


@pytest.fixture(autouse=True)
async def _no_drafts():
    await DocumentDraft.delete_many({})
    yield
    await DocumentDraft.delete_many({})


async def _draft(async_client, headers, name="paper.pdf", body=PDF, content_type="application/pdf"):
    return await async_client.post(
        "/document-drafts", headers=headers, files={"file": (name, io.BytesIO(body), content_type)}
    )


async def _status(async_client, headers, token):
    return (await async_client.get(f"/document-drafts/{token}", headers=headers)).json()


async def _attach(async_client, headers, token, conversation):
    return await async_client.post(f"/document-drafts/{token}/attach/{conversation}", headers=headers)


async def _clean(async_client, user, headers, conversation):
    await async_client.delete(f"/conversations/{conversation}", headers=headers)
    await cleanup_models([user])


async def test_a_draft_is_parsed_before_send_and_attached_without_a_second_parse(
    async_client, world, sandbox_mode  # noqa: F811
):
    user, headers, conversation = await _new_conversation(async_client)
    try:
        resp = await _draft(async_client, headers)
        assert resp.status_code == 200, resp.text
        token = resp.json()["token"]
        [message] = world.sent
        draft_folder = f"users/{user.id}/conversations/drafts/uploads/{token}/"
        assert (message["document_id"], message["s3_key"]) == (token, draft_folder + "original.pdf")
        assert message["conversation_id"] == "drafts"
        assert await _status(async_client, headers, token) == {"stage": "queued"}
        assert (await _attach(async_client, headers, token, conversation)).status_code == 409

        working = {"version": 1, "document_id": token, "status": "processing"}
        await handle_parse_result(working)
        assert await _status(async_client, headers, token) == {"stage": "inspect"}
        for done in (0, 12, 7):  # 7 arrives late
            await handle_parse_result({**working, "pages_done": done, "pages_total": 75})
        assert await _status(async_client, headers, token) == {"stage": "extract", "done": 12, "total": 75}

        await _parser_writes_markdown(world, message)
        await handle_parse_result({**working, "pages_done": 75, "pages_total": 75})  # late
        assert await _status(async_client, headers, token) == {
            "stage": "ready", "total": 2, "parse_seconds": 4.5,
        }
        # No document, slot or job before Send; the stored original is charged.
        assert await Document.find_by_id(token) is None and await _slots(user) == 0
        assert await _used(user) == len(PDF)

        resp = await _attach(async_client, headers, token, conversation)
        assert resp.status_code == 202, resp.text
        assert resp.json()["documents"] == [
            {"document_id": token, "name": "paper.pdf", "status": "ready"}
        ]
        job = await _job(async_client, headers, resp.json()["job_id"])
        assert job["status"] == "done"
        assert (job["documents"][0]["pages"], job["documents"][0]["parse_seconds"]) == (2, 4.5)

        row = await Document.find_by_id(token)
        folder = f"users/{user.id}/conversations/{conversation}/uploads/{token}/"
        assert (row.status, row.storage_key, row.parser) == ("ready", folder + "original.pdf", "unstructured")
        assert await attached_document_files(row.collection_id) == [
            (f"{token}/paper.md", folder + "document.md")
        ]
        assert {key[: len(folder)] for key in world.storage.objects} == {folder}  # the draft's are gone
        assert len(world.sent) == 1 and await _slots(user) == 1
        stored = sum(len(o["body"]) for o in world.storage.objects.values())
        assert await _used(user) == row.storage_bytes == stored
        assert (await _attach(async_client, headers, token, conversation)).status_code == 404

        resp = await async_client.delete(
            f"/conversations/{conversation}/documents/{token}", headers=headers
        )
        assert resp.status_code == 200, resp.text
        assert world.storage.objects == {} and await _used(user) == 0 and await _slots(user) == 0
    finally:
        await _clean(async_client, user, headers, conversation)


async def test_a_text_draft_is_ready_at_once(async_client, world, sandbox_mode):  # noqa: F811
    user, headers, conversation = await _new_conversation(async_client)
    try:
        token = (await _draft(async_client, headers, "notes.md", MARKDOWN, "text/markdown")).json()["token"]
        assert await _status(async_client, headers, token) == {"stage": "ready"}
        resp = await _attach(async_client, headers, token, conversation)
        assert resp.json()["status"] == "done" and world.sent == []
        assert (await Document.find_by_id(token)).status == "ready"
    finally:
        await _clean(async_client, user, headers, conversation)


async def test_a_failed_parse_says_why_and_cannot_be_attached(async_client, world):  # noqa: F811
    user, headers, conversation = await _new_conversation(async_client)
    try:
        token = (await _draft(async_client, headers)).json()["token"]
        await handle_parse_result(
            {"version": 1, "document_id": token, "status": "failed", "error_code": "encrypted_file"}
        )
        status = await _status(async_client, headers, token)
        assert status["stage"] == "failed" and "unlocked" in status["message"]
        assert (await _attach(async_client, headers, token, conversation)).status_code == 409
    finally:
        await _clean(async_client, user, headers, conversation)


async def test_a_refused_attach_leaves_the_draft_ready(
    async_client, world, sandbox_mode, monkeypatch  # noqa: F811
):
    user, headers, conversation = await _new_conversation(async_client)
    try:
        token = (await _draft(async_client, headers)).json()["token"]
        await _parser_writes_markdown(world, world.sent[0])
        before = set(world.storage.objects)

        async def broken(*_):
            raise RuntimeError("storage is down")

        with monkeypatch.context() as patch:
            patch.setattr(world.storage, "copy_object", broken)
            resp = await _attach(async_client, headers, token, conversation)
        assert resp.status_code == 500
        assert resp.json()["detail"]["code"] == "conversation_document_failed"
        assert await _slots(user) == 0 and await _used(user) == len(PDF)
        assert set(world.storage.objects) == before
        assert await Collection.count_documents({"conversation_id": conversation}) == 0

        assert (await _attach(async_client, headers, token, conversation)).status_code == 202
        assert await _slots(user) == 1
    finally:
        await _clean(async_client, user, headers, conversation)


async def test_removed_and_expired_drafts_give_their_storage_back(async_client, world):  # noqa: F811
    user, headers, conversation = await _new_conversation(async_client)
    try:
        removed, kept, left = [
            (await _draft(async_client, headers, f"{n}.pdf")).json()["token"] for n in "abc"
        ]
        resp = await async_client.delete(f"/document-drafts/{removed}", headers=headers)
        assert resp.json() == {"removed": True}
        resp = await async_client.delete(f"/document-drafts/{removed}", headers=headers)
        assert resp.json() == {"removed": False}
        assert await _used(user) == 2 * len(PDF)
        # The parser had the job already and writes after the removal.
        await _parser_writes_markdown(world, world.sent[0])
        assert (await async_client.get(f"/document-drafts/{removed}", headers=headers)).status_code == 404

        old = datetime.now(timezone.utc) - timedelta(seconds=document_drafts.DRAFT_TTL_S + 60)
        await DocumentDraft.get_collection().update_many(
            {"_id": {"$in": [ObjectId(removed), ObjectId(left)]}}, {"$set": {"seen_at": old}}
        )
        assert await document_drafts.expire_drafts() == 2
        assert list(world.storage.objects) == [
            f"users/{user.id}/conversations/drafts/uploads/{kept}/original.pdf"
        ]
        assert await _used(user) == len(PDF)
    finally:
        await _clean(async_client, user, headers, conversation)


async def test_a_draft_is_private_to_its_user(async_client, world):  # noqa: F811
    user, headers, conversation = await _new_conversation(async_client)
    other, other_token = await create_test_user_and_token()
    theirs = {"Authorization": f"Bearer {other_token}"}
    try:
        token = (await _draft(async_client, headers)).json()["token"]
        assert (await async_client.get(f"/document-drafts/{token}", headers=theirs)).status_code == 404
        resp = await async_client.delete(f"/document-drafts/{token}", headers=theirs)
        assert resp.json() == {"removed": False}
        assert (await _attach(async_client, theirs, token, conversation)).status_code == 404
        assert await _status(async_client, headers, token) == {"stage": "queued"}
    finally:
        await cleanup_models([other])
        await _clean(async_client, user, headers, conversation)


async def test_refused_files_and_the_flag(async_client, world, monkeypatch):  # noqa: F811
    user, headers, conversation = await _new_conversation(async_client)
    try:
        assert (await _draft(async_client, headers, "a.docx")).status_code == 415
        assert (await _draft(async_client, headers, body=b"")).status_code == 422
        monkeypatch.setattr("src.services.document_drafts.MAX_CONVERSATION_DOCUMENTS", 1)
        assert (await _draft(async_client, headers)).status_code == 200
        assert (await _draft(async_client, headers)).status_code == 429
        monkeypatch.setattr("src.config.FEATURE_BACKGROUND_INGEST", False)
        assert (await _draft(async_client, headers)).status_code == 404
    finally:
        await _clean(async_client, user, headers, conversation)
