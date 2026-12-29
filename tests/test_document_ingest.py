"""Background document ingest through eve-esa/document-parser: 202 now, a job on parse-jobs,
the parser's result on parse-results, then chunks with page numbers, or a clean rollback."""

import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from bson import ObjectId

from src.database.models.collection import Collection
from src.database.models.document import Document
from src.database.models.document_ingest_job import DocumentIngestJob
from src.database.models.user import User
from src.services import document_ingest
from src.services.document_ingest import claim_next_job, handle_parse_result, process_job
from tests.utils.cleaner import cleanup_models
from tests.utils.fake_storage import FakeStorage
from tests.utils.utils import create_test_user_and_token

VSM = "src.core.vector_store_manager.VectorStoreManager"
PARSED = (Path(__file__).parent / "fixtures" / "docling_document.json").read_bytes()
# tests/fixtures/docling_document.json: 2 pages, one table.
# ATTACHED-DOCS-RETRIEVAL (2026-11-27): its short text pieces are merged (MIN_CHUNK_WORDS),
# 4 chunks before. Revert: PARSED_CHUNKS = 4 and the chunk cap below back to 2.
PARSED_CHUNKS = 2


class FakeWorld:
    def __init__(self):
        self.points = []  # chunk metadata
        self.fail_times = 0
        self.adds = 0
        self.sent = []  # parse jobs sent to SQS


@pytest.fixture
def world(monkeypatch):
    fake = FakeWorld()
    storage = FakeStorage()

    async def add_document_list(self, document_list, *, user_id, collection_id):
        fake.adds += 1
        # Written before failing: a real upload can die between batches.
        for doc in document_list:
            fake.points.append(doc.metadata)
        if fake.fail_times > 0:
            fake.fail_times -= 1
            raise RuntimeError("provider said something about the user's text")
        return []

    def delete_private_docs(self, *, user_id, collection_id, metadata=None, **_):
        target = (metadata or {}).get("metadata.document_id")
        fake.points = [p for p in fake.points if p.get("document_id") != target]

    async def send_jobs(bodies):
        fake.sent.extend(json.loads(b) for b in bodies)

    monkeypatch.setattr(f"{VSM}.ensure_private_collection", lambda self: None)
    monkeypatch.setattr(f"{VSM}.add_document_list", add_document_list)
    monkeypatch.setattr(f"{VSM}.delete_private_docs", delete_private_docs)
    monkeypatch.setattr("src.services.document_ingest.storage_service", storage)
    monkeypatch.setattr("src.services.document_ingest.parser_queue.send_jobs", send_jobs)
    monkeypatch.setattr("src.config.FEATURE_BACKGROUND_INGEST", True)
    monkeypatch.setattr("src.config.FEATURE_CONVERSATION_DOCUMENTS", True)
    fake.storage = storage
    return fake


@pytest.fixture(autouse=True)
async def _empty_queue():
    await DocumentIngestJob.delete_many({})
    yield
    await DocumentIngestJob.delete_many({})


async def _slots(user) -> int:
    row = await User.get_collection().find_one({"_id": ObjectId(user.id)})
    return int(row.get("private_document_count") or 0)


async def _setup(async_client):
    user, token = await create_test_user_and_token()
    headers = {"Authorization": f"Bearer {token}"}
    created = await async_client.post("/collections", headers=headers, json={"name": "c"})
    return user, headers, created.json()["id"]


async def _upload(async_client, headers, coll, name="a.pdf", body=b"%PDF-1.4 a paper"):
    return await async_client.post(
        f"/collections/{coll}/documents",
        headers=headers,
        files={"files": (name, io.BytesIO(body), "application/pdf")},
        data={"metadata_names": name},
    )


async def _send(world) -> dict:
    """The worker claims the job and hands it to the parser; returns the one job message."""
    await process_job(await claim_next_job())
    [message] = world.sent
    return message


async def _parser_answers(world, message, status="ready", error_code=None):
    """What document-parser does: write document.json next to the original, report on parse-results."""
    folder = message["s3_key"].rsplit("/", 1)[0] + "/"
    result = {"version": 1, "document_id": message["document_id"], "status": status}
    if status == "ready":
        await world.storage.put_object(folder + "document.json", PARSED, "application/json")
        result.update(
            engine="blablador",
            pages=2,
            seconds=12.3,
            outputs={"json": folder + "document.json", "pages": folder + "pages.json"},
        )
    else:
        result.update(error_code=error_code, error="details for the logs")
    await handle_parse_result(result)


async def _job(async_client, headers, job_id) -> dict:
    return (await async_client.get(f"/document-ingest-jobs/{job_id}", headers=headers)).json()


async def _cleanup(user, coll):
    await Document.delete_many({"collection_id": coll})
    await Collection.delete_many({"_id": ObjectId(coll)})
    await cleanup_models([user])


async def test_upload_answers_202_and_nothing_is_embedded_yet(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        resp = await _upload(async_client, headers, coll)

        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["status"] == "queued"
        assert world.adds == 0 and world.sent == []
        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        assert row.status == "queued"
        assert list(world.storage.objects) == [row.storage_key]
        assert row.storage_key == f"users/{user.id}/documents/{row.id}/original.pdf"
        assert await _slots(user) == 1
        assert (await _job(async_client, headers, body["job_id"]))["status"] == "queued"
    finally:
        await _cleanup(user, coll)


async def test_the_worker_sends_one_job_per_document_in_the_contract(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        body = (await _upload(async_client, headers, coll)).json()
        message = await _send(world)

        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        assert message["document_id"] == row.id and message["user_id"] == user.id
        assert message["s3_key"] == row.storage_key
        assert message["content_type"] == "application/pdf"
        assert (await _job(async_client, headers, body["job_id"]))["status"] == "parsing"
        assert world.adds == 0
    finally:
        await _cleanup(user, coll)


async def test_a_ready_result_is_chunked_with_page_numbers_and_embedded(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        body = (await _upload(async_client, headers, coll)).json()
        await _parser_answers(world, await _send(world))

        assert (await _job(async_client, headers, body["job_id"]))["status"] == "done"
        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        assert row.status == "ready" and row.pages == 2 and row.parser == "blablador"
        assert row.chunk_count == len(world.points) == PARSED_CHUNKS
        assert sorted({p["page"] for p in world.points}) == [1, 2]
        assert [p["element_type"] for p in world.points].count("table") == 1  # kept whole
        assert await _slots(user) == 1
        assert await claim_next_job() is None
    finally:
        await _cleanup(user, coll)


async def test_a_failed_result_rolls_everything_back(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        body = (await _upload(async_client, headers, coll)).json()
        await _parser_answers(world, await _send(world), status="failed", error_code="ocr_rate_limited")

        job = await _job(async_client, headers, body["job_id"])
        assert job["status"] == "failed" and job["error_code"] == "document_parser_unavailable"
        assert await Document.count_documents({"collection_id": coll}) == 0
        assert await _slots(user) == 0
        assert world.storage.objects == {} and world.points == []
    finally:
        await _cleanup(user, coll)


async def test_an_unreadable_document_fails_as_unreadable(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        body = (await _upload(async_client, headers, coll)).json()
        await _parser_answers(world, await _send(world), status="failed", error_code="ocr_unreadable")

        assert (await _job(async_client, headers, body["job_id"]))["error_code"] == "document_unreadable"
        assert await _slots(user) == 0
    finally:
        await _cleanup(user, coll)


async def test_a_result_received_twice_is_embedded_once(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        await _upload(async_client, headers, coll)
        message = await _send(world)
        await _parser_answers(world, message)
        await _parser_answers(world, message)

        assert world.adds == 1 and len(world.points) == PARSED_CHUNKS
    finally:
        await _cleanup(user, coll)


async def test_an_embedding_failure_is_retried_without_duplicate_points(async_client, world, caplog):
    caplog.set_level("WARNING", logger=document_ingest.__name__)
    user, headers, coll = await _setup(async_client)
    try:
        await _upload(async_client, headers, coll)
        message = await _send(world)
        world.fail_times = 1
        with pytest.raises(RuntimeError):  # the result stays on the queue for another try
            await _parser_answers(world, message)
        await _parser_answers(world, message)

        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        assert row.status == "ready"
        assert len(world.points) == row.chunk_count == PARSED_CHUNKS
        assert not any("user's text" in r.getMessage() for r in caplog.records)
    finally:
        await _cleanup(user, coll)


async def test_no_result_before_the_deadline_fails_as_parser_unavailable(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        body = (await _upload(async_client, headers, coll)).json()
        await _send(world)
        await DocumentIngestJob.get_collection().update_one(
            {"_id": ObjectId(body["job_id"])},
            {"$set": {"lease_expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)}},
        )
        await process_job(await claim_next_job())

        job = await _job(async_client, headers, body["job_id"])
        assert job["status"] == "failed" and job["error_code"] == "document_parser_unavailable"
        assert await _slots(user) == 0 and world.storage.objects == {}
    finally:
        await _cleanup(user, coll)


async def test_a_dead_workers_job_is_claimed_again_after_its_lease(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        await _upload(async_client, headers, coll)
        job = await claim_next_job()
        assert await claim_next_job() is None  # leased

        await DocumentIngestJob.get_collection().update_one(
            {"_id": ObjectId(job.id)},
            {"$set": {"lease_expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)}},
        )
        again = await claim_next_job()

        assert again.id == job.id and again.attempts == 2
    finally:
        await _cleanup(user, coll)


async def test_a_document_deleted_while_queued_is_never_sent(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        await _upload(async_client, headers, coll)
        await Document.delete_many({"collection_id": coll})

        await process_job(await claim_next_job())

        assert world.sent == [] and world.adds == 0
        assert world.storage.objects == {}
    finally:
        await _cleanup(user, coll)


async def test_conversation_upload_uses_the_task_layout_and_keeps_its_chunk_cap(
    async_client, world, monkeypatch
):
    monkeypatch.setattr("src.routers.document.MAX_CONVERSATION_DOCUMENT_CHUNKS", 1)  # ATTACHED-DOCS-RETRIEVAL: was 2
    user, token = await create_test_user_and_token()
    headers = {"Authorization": f"Bearer {token}"}
    conversation = (
        await async_client.post("/conversations", headers=headers, json={"name": "c"})
    ).json()["id"]
    try:
        resp = await async_client.post(
            f"/conversations/{conversation}/documents",
            headers=headers,
            files={"files": ("paper.pdf", io.BytesIO(b"%PDF-1.4 a paper"), "application/pdf")},
        )
        assert resp.status_code == 202, resp.text
        message = await _send(world)
        document_id = message["document_id"]
        assert message["s3_key"] == (
            f"users/{user.id}/conversations/{conversation}/uploads/{document_id}/original.pdf"
        )
        assert message["conversation_id"] == conversation

        await _parser_answers(world, message)  # 2 chunks over a cap of 1

        job = await _job(async_client, headers, resp.json()["job_id"])
        assert job["error_code"] == "document_too_many_chunks"
        assert world.adds == 0 and await _slots(user) == 0
        # The failed first upload leaves no empty collection for chat to search.
        assert await Collection.count_documents({"conversation_id": conversation}) == 0
    finally:
        await async_client.delete(f"/conversations/{conversation}", headers=headers)
        await cleanup_models([user])


async def test_another_users_job_answers_404(async_client, world):
    user, headers, coll = await _setup(async_client)
    other, other_token = await create_test_user_and_token()
    try:
        body = (await _upload(async_client, headers, coll)).json()
        resp = await async_client.get(
            f"/document-ingest-jobs/{body['job_id']}",
            headers={"Authorization": f"Bearer {other_token}"},
        )
        assert resp.status_code == 404
    finally:
        await _cleanup(user, coll)
        await cleanup_models([other])


async def test_flag_off_keeps_the_synchronous_route(async_client, world, monkeypatch):
    monkeypatch.setattr("src.config.FEATURE_BACKGROUND_INGEST", False)
    user, headers, coll = await _setup(async_client)
    try:
        resp = await _upload(
            async_client, headers, coll, name="a.txt", body=b"EVE reads attached text."
        )
        assert resp.status_code == 200, resp.text
        assert "job_id" not in resp.json()
        assert world.adds == 1 and world.sent == []
        assert await DocumentIngestJob.count_documents({}) == 0
    finally:
        await _cleanup(user, coll)


# --- review of backend#414 -------------------------------------------------------------------


async def _upload_two(async_client, headers, coll):
    return await async_client.post(
        f"/collections/{coll}/documents",
        headers=headers,
        files=[
            ("files", ("a.pdf", io.BytesIO(b"%PDF-1.4 a"), "application/pdf")),
            ("files", ("b.pdf", io.BytesIO(b"%PDF-1.4 b"), "application/pdf")),
        ],
        data={"metadata_names": ["a.pdf", "b.pdf"]},
    )


async def _expire_parse_deadline(job_id):
    await DocumentIngestJob.get_collection().update_one(
        {"_id": ObjectId(job_id)},
        {"$set": {"lease_expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)}},
    )


async def test_a_parse_timeout_keeps_the_files_already_ready(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        body = (await _upload_two(async_client, headers, coll)).json()
        await process_job(await claim_next_job())
        ready, late = world.sent
        await _parser_answers(world, ready)  # the other never answers
        await _expire_parse_deadline(body["job_id"])
        await process_job(await claim_next_job())

        job = await _job(async_client, headers, body["job_id"])
        assert job["status"] == "done"
        outcomes = {d["document_id"]: d for d in job["documents"]}
        assert outcomes[ready["document_id"]] == {
            "document_id": ready["document_id"], "status": "ready", "error_code": None,
            "pages": 2,
            "parse_seconds": 12.3,
        }
        assert outcomes[late["document_id"]]["status"] == "failed"
        assert outcomes[late["document_id"]]["error_code"] == "document_parser_unavailable"
        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        assert row.id == ready["document_id"] and row.status == "ready"
        assert len(world.points) == row.chunk_count == PARSED_CHUNKS
        assert {p["document_id"] for p in world.points} == {ready["document_id"]}
        assert await _slots(user) == 1
    finally:
        await _cleanup(user, coll)


def _outcomes(caplog) -> list:
    """The ``eve.ingest.*`` attributes of each document_ingest.finished line."""
    return [
        {k.removeprefix("eve.ingest."): v for k, v in vars(r).items() if k.startswith("eve.ingest.")}
        for r in caplog.records
        if r.getMessage().startswith("document_ingest.finished")
    ]


async def test_a_failed_job_logs_its_outcome_once(async_client, world, caplog):
    caplog.set_level("INFO", logger=document_ingest.__name__)
    user, headers, coll = await _setup(async_client)
    try:
        body = (await _upload(async_client, headers, coll, name="secret plan.pdf")).json()
        await _parser_answers(world, await _send(world), status="failed", error_code="ocr_unreadable")

        [outcome] = _outcomes(caplog)
        assert outcome.pop("seconds") >= 0
        assert outcome == {
            "job_id": body["job_id"], "status": "failed", "error_code": "document_unreadable",
            "files": 1, "failed_files": 1, "attempts": 1, "embedded": True,
        }
        [line] = [r for r in caplog.records if r.getMessage().startswith("document_ingest.finished")]
        assert "secret plan" not in str(vars(line))
    finally:
        await _cleanup(user, coll)


async def test_a_partly_failed_job_is_done_and_counts_the_failed_file(async_client, world, caplog):
    caplog.set_level("INFO", logger=document_ingest.__name__)
    user, headers, coll = await _setup(async_client)
    try:
        await _upload_two(async_client, headers, coll)
        await process_job(await claim_next_job())
        first, second = world.sent
        await _parser_answers(world, first)
        assert _outcomes(caplog) == []  # still waiting for the other file
        await _parser_answers(world, second, status="failed", error_code="ocr_unreadable")

        [outcome] = _outcomes(caplog)
        assert (outcome["status"], outcome["files"], outcome["failed_files"]) == ("done", 2, 1)
        assert "error_code" not in outcome
    finally:
        await _cleanup(user, coll)

async def test_an_error_after_the_close_keeps_the_job_closed(async_client, world, caplog, monkeypatch):
    caplog.set_level("INFO", logger=document_ingest.__name__)
    user, headers, coll = await _setup(async_client)
    try:
        body = (await _upload(async_client, headers, coll)).json()
        await process_job(await claim_next_job())
        await _expire_parse_deadline(body["job_id"])  # the parser never answers

        async def unreachable(_collection_id):
            raise ConnectionError("primary stepped down")

        with monkeypatch.context() as patched:
            patched.setattr(document_ingest.Collection, "find_by_id_on_primary", unreachable)
            await process_job(await claim_next_job())

        assert (await _job(async_client, headers, body["job_id"]))["status"] == "failed"
        assert await claim_next_job() is None  # not back in the queue
        [outcome] = _outcomes(caplog)
        assert outcome["status"] == "failed"
    finally:
        await _cleanup(user, coll)

async def test_two_deliveries_of_one_result_embed_once(async_client, world):
    import asyncio

    user, headers, coll = await _setup(async_client)
    try:
        await _upload(async_client, headers, coll)
        message = await _send(world)
        await asyncio.gather(_parser_answers(world, message), _parser_answers(world, message))

        assert world.adds == 1
        assert len(world.points) == PARSED_CHUNKS
    finally:
        await _cleanup(user, coll)


async def test_a_document_being_read_reports_its_pages(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        body = (await _upload(async_client, headers, coll)).json()
        message = await _send(world)
        working = {"version": 1, "document_id": message["document_id"], "status": "processing"}
        await handle_parse_result(working)
        [doc] = (await _job(async_client, headers, body["job_id"]))["documents"]
        assert doc["status"] == "processing" and "pages_done" not in doc

        for done in (0, 12, 7):  # 7 arrives late
            await handle_parse_result({**working, "pages_done": done, "pages_total": 75})
        [doc] = (await _job(async_client, headers, body["job_id"]))["documents"]
        assert (doc["status"], doc["pages_done"], doc["pages_total"]) == ("processing", 12, 75)

        await _parser_answers(world, message)
        [doc] = (await _job(async_client, headers, body["job_id"]))["documents"]
        assert doc["status"] == "ready" and "pages_done" not in doc
    finally:
        await _cleanup(user, coll)


async def test_a_ready_document_reports_per_document_outcomes(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        body = (await _upload_two(async_client, headers, coll)).json()
        await process_job(await claim_next_job())
        first, second = world.sent
        await _parser_answers(world, first)
        await _parser_answers(world, second, status="failed", error_code="ocr_unreadable")

        job = await _job(async_client, headers, body["job_id"])
        assert job["status"] == "done"
        assert {d["document_id"]: (d["status"], d["error_code"]) for d in job["documents"]} == {
            first["document_id"]: ("ready", None),
            second["document_id"]: ("failed", "document_unreadable"),
        }
        ready = next(d for d in job["documents"] if d["status"] == "ready")
        assert (ready["pages"], ready["parse_seconds"]) == (2, 12.3)
    finally:
        await _cleanup(user, coll)


async def test_deleting_a_private_document_removes_its_files(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        await _upload(async_client, headers, coll)
        await _parser_answers(world, await _send(world))
        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        assert len(world.storage.objects) == 2  # original.pdf, document.json

        resp = await async_client.delete(f"/collections/{coll}/documents/{row.id}", headers=headers)

        assert resp.status_code == 200, resp.text
        assert world.storage.objects == {}
    finally:
        await _cleanup(user, coll)


async def test_deleting_a_collection_removes_its_documents_files(async_client, world, monkeypatch):
    monkeypatch.setattr(
        "src.routers.collection.vector_store.delete_points_for_collection", lambda *a, **k: None
    )
    user, headers, coll = await _setup(async_client)
    try:
        await _upload_two(async_client, headers, coll)
        await process_job(await claim_next_job())
        for message in world.sent:
            await _parser_answers(world, message)
        assert len(world.storage.objects) == 4

        resp = await async_client.delete(f"/collections/{coll}", headers=headers)

        assert resp.status_code == 200, resp.text
        assert world.storage.objects == {}
    finally:
        await _cleanup(user, coll)


async def test_an_error_in_a_job_does_not_stop_the_claim_loop(monkeypatch, caplog):
    import asyncio

    caplog.set_level("ERROR", logger=document_ingest.__name__)
    claimed = iter(["job-1", "job-2"])

    async def claim():
        try:
            return type("J", (), {"id": next(claimed)})()
        except StopIteration:
            raise asyncio.CancelledError

    calls = []

    async def process(job):
        calls.append(job.id)
        if job.id == "job-1":
            raise RuntimeError("the user's text")

    monkeypatch.setattr(document_ingest, "claim_next_job", claim)
    monkeypatch.setattr(document_ingest, "process_job", process)
    with pytest.raises(asyncio.CancelledError):
        await document_ingest._worker_loop(0)

    assert calls == ["job-1", "job-2"]  # the loop went on after the error
    assert "RuntimeError" in caplog.text and "the user's text" not in caplog.text


async def test_flag_off_drains_the_jobs_already_started(async_client, world, monkeypatch):
    import asyncio

    user, headers, coll = await _setup(async_client)
    try:
        await _upload(async_client, headers, coll)  # flag on: a job is queued
        monkeypatch.setattr("src.config.FEATURE_BACKGROUND_INGEST", False)
        monkeypatch.setattr("src.config.INGEST_POLL_SECONDS", 0.05)

        async def no_results(wait_seconds=10):
            await asyncio.sleep(0.05)
            return []

        monkeypatch.setattr(document_ingest.parser_queue, "receive_results", no_results)
        tasks = document_ingest.start_workers(1)
        assert len(tasks) == 1  # the drain, not the regular loops
        for _ in range(100):
            if world.sent:
                break
            await asyncio.sleep(0.05)
        await document_ingest.stop_workers(tasks)

        assert len(world.sent) == 1  # the queued job still reached the parser
    finally:
        await _cleanup(user, coll)


async def test_flag_off_with_nothing_pending_starts_nothing_that_stays(monkeypatch):
    import asyncio

    monkeypatch.setattr("src.config.FEATURE_BACKGROUND_INGEST", False)
    tasks = document_ingest.start_workers(1)
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)  # returns on its own
    assert all(t.done() for t in tasks)


# --- Storage quota (main #415): originals reserved, parser outputs counted, deletes released ---

ORIGINAL = b"%PDF-1.4 a paper"  # what _upload sends


async def _used(user) -> int:
    row = await User.get_collection().find_one({"_id": ObjectId(user.id)})
    return int(row.get("storage_bytes_used") or 0)


async def test_an_upload_counts_its_originals(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        before = await _used(user)
        assert (await _upload(async_client, headers, coll)).status_code == 202
        assert await _used(user) == before + len(ORIGINAL)
    finally:
        await _cleanup(user, coll)


async def test_an_upload_past_the_cap_is_refused_before_anything_is_stored(
    async_client, world, monkeypatch
):
    monkeypatch.setattr("src.config.FEATURE_STORAGE_QUOTA", True)
    monkeypatch.setattr("src.services.document_ingest.quota_bytes_for", lambda user: 4)
    user, headers, coll = await _setup(async_client)
    try:
        before = await _used(user)
        resp = await _upload(async_client, headers, coll)

        assert resp.status_code == 403, resp.text
        assert resp.json()["detail"]["code"] == "storage_quota_exceeded"
        assert world.storage.objects == {} and world.sent == []
        assert await DocumentIngestJob.count_documents({}) == 0
        assert await Document.count_documents({"collection_id": coll}) == 0
        assert await _slots(user) == 0
        assert await _used(user) == before
    finally:
        await _cleanup(user, coll)


async def test_with_refusals_off_a_big_upload_is_counted_not_refused(async_client, world, monkeypatch):
    monkeypatch.setattr("src.config.FEATURE_STORAGE_QUOTA", False)
    monkeypatch.setattr("src.services.document_ingest.quota_bytes_for", lambda user: 4)
    user, headers, coll = await _setup(async_client)
    try:
        before = await _used(user)
        assert (await _upload(async_client, headers, coll)).status_code == 202
        assert await _used(user) == before + len(ORIGINAL)
    finally:
        await _cleanup(user, coll)


async def test_parser_outputs_are_counted_once_when_ready(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        before = await _used(user)
        await _upload(async_client, headers, coll)
        message = await _send(world)
        await _parser_answers(world, message)
        await _parser_answers(world, message)  # a second delivery counts nothing more
        assert await _used(user) == before + len(ORIGINAL) + len(PARSED)
    finally:
        await _cleanup(user, coll)


async def test_deleting_a_ready_document_gives_all_its_bytes_back(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        before = await _used(user)
        await _upload(async_client, headers, coll)
        await _parser_answers(world, await _send(world))
        [row] = await Document.find_all(filter_dict={"collection_id": coll})

        resp = await async_client.delete(f"/collections/{coll}/documents/{row.id}", headers=headers)

        assert resp.status_code == 200, resp.text
        assert world.storage.objects == {}
        assert await _used(user) == before
    finally:
        await _cleanup(user, coll)


async def test_a_failed_job_gives_its_bytes_back(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        before = await _used(user)
        await _upload(async_client, headers, coll)
        await _parser_answers(world, await _send(world), status="failed", error_code="ocr_unreadable")
        assert world.storage.objects == {}
        assert await _used(user) == before
    finally:
        await _cleanup(user, coll)


async def test_a_document_deleted_while_queued_gives_its_bytes_back(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        before = await _used(user)
        await _upload(async_client, headers, coll)
        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        # The user's delete gives the row's charge back; the job then finds no row.
        resp = await async_client.delete(f"/collections/{coll}/documents/{row.id}", headers=headers)
        assert resp.status_code == 200, resp.text
        await process_job(await claim_next_job())
        assert world.storage.objects == {}
        assert await _used(user) == before
    finally:
        await _cleanup(user, coll)


# backend#414 review: a delete gives back what the document was charged, not what its folder
# holds. Parser files are charged only when a result is taken, so a result the backend then
# fails, a parse timeout or a delete mid-parse left files that were never charged, and giving
# them back pushed storage_bytes_used down, below zero if repeated.

EMPTY_PARSED = b'{"schema_name": "DoclingDocument", "name": "x", "texts": [], "tables": [], "pictures": []}'


async def _parser_writes(world, message, body=EMPTY_PARSED):
    """The parser's files for a ready result: document.json, pages.json and a picture."""
    folder = message["s3_key"].rsplit("/", 1)[0] + "/"
    await world.storage.put_object(folder + "document.json", body, "application/json")
    await world.storage.put_object(folder + "pages.json", b'{"pages": []}', "application/json")
    await world.storage.put_object(folder + "images/p1.png", b"x" * 5000, "image/png")
    await handle_parse_result(
        {
            "version": 1,
            "document_id": message["document_id"],
            "status": "ready",
            "engine": "unstructured",
            "pages": 1,
            "seconds": 1.0,
            "outputs": {"json": folder + "document.json", "pages": folder + "pages.json"},
        }
    )


async def test_a_ready_result_the_backend_fails_gives_back_only_what_was_charged(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        before = await _used(user)
        for _ in range(3):  # repeated, the counter must not drift
            await _upload(async_client, headers, coll)
            await process_job(await claim_next_job())
            await _parser_writes(world, world.sent[-1])  # no chunks: the file fails
            assert await Document.count_documents({"collection_id": coll}) == 0
            assert world.storage.objects == {}
            assert await _used(user) == before
    finally:
        await _cleanup(user, coll)


async def test_a_document_deleted_while_parsing_gives_back_once(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        before = await _used(user)
        await _upload(async_client, headers, coll)
        message = await _send(world)
        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        resp = await async_client.delete(f"/collections/{coll}/documents/{row.id}", headers=headers)
        assert resp.status_code == 200, resp.text
        assert await _used(user) == before

        await _parser_writes(world, message, PARSED)  # the result lands after the delete
        assert await _used(user) == before
    finally:
        await _cleanup(user, coll)


async def test_a_ready_document_is_charged_its_original_and_parser_files(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        before = await _used(user)
        await _upload(async_client, headers, coll)
        await _parser_writes(world, await _send(world), PARSED)
        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        charged = len(ORIGINAL) + len(PARSED) + len(b'{"pages": []}') + 5000
        assert row.storage_bytes == charged
        assert await _used(user) == before + charged

        resp = await async_client.delete(f"/collections/{coll}/documents/{row.id}", headers=headers)
        assert resp.status_code == 200, resp.text
        assert await _used(user) == before
    finally:
        await _cleanup(user, coll)


async def test_an_upload_is_measured_without_reading_it():
    """Uploads go up to 100 MB, ten at a time: their size is read from the spooled file, not by
    loading the body."""
    import io

    from starlette.datastructures import UploadFile

    from src.services.document_ingest import upload_size

    class NoRead(io.BytesIO):
        def read(self, *args):
            raise AssertionError("the body was read to measure it")

    upload = UploadFile(file=NoRead(b"x" * 12345), filename="big.pdf")  # size unknown
    assert upload.size is None
    assert await upload_size(upload) == 12345
    assert upload.file.tell() == 0  # rewound for the store


# A document deleted while its job runs: the parser no longer finds the original and answers
# file_missing (the e2e spec does this on every run). Not a failure: the job ends done, with no
# error code and no warning, and nothing the parser wrote is left behind.


async def test_a_document_deleted_while_parsing_ends_the_job_done_not_file_missing(
    async_client, world, caplog
):
    user, headers, coll = await _setup(async_client)
    try:
        await _upload(async_client, headers, coll)
        message = await _send(world)
        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        resp = await async_client.delete(f"/collections/{coll}/documents/{row.id}", headers=headers)
        assert resp.status_code == 200, resp.text

        with caplog.at_level("INFO", logger="src.services.document_ingest"):
            await _parser_answers(world, message, status="failed", error_code="file_missing")

        [job] = await DocumentIngestJob.find_all(filter_dict={"collection_id": coll})
        assert job.status == "done" and job.error_code is None
        assert job.parse_errors == {}
        assert not [r for r in caplog.records if r.levelname == "WARNING" and "parser_failed" in r.getMessage()]
        assert any("result_for_deleted_document" in r.getMessage() for r in caplog.records)
    finally:
        await _cleanup(user, coll)


async def test_parser_files_written_after_the_delete_are_removed(async_client, world):
    user, headers, coll = await _setup(async_client)
    try:
        await _upload(async_client, headers, coll)
        message = await _send(world)
        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        await async_client.delete(f"/collections/{coll}/documents/{row.id}", headers=headers)

        await _parser_answers(world, message)  # finished and wrote document.json after the delete

        [job] = await DocumentIngestJob.find_all(filter_dict={"collection_id": coll})
        assert job.status == "done"
        assert world.storage.objects == {}
    finally:
        await _cleanup(user, coll)


async def test_the_parse_time_is_kept_on_the_document(async_client, world):
    """Shown as the document's step when the message is read back."""
    user, headers, coll = await _setup(async_client)
    try:
        await _upload(async_client, headers, coll)
        await _parser_answers(world, await _send(world))  # reports seconds=12.3
        [row] = await Document.find_all(filter_dict={"collection_id": coll})
        assert row.parse_seconds == 12.3 and row.pages == 2
    finally:
        await _cleanup(user, coll)


# --- A conversation's documents read in the sandbox (CONVERSATION_DOCUMENTS_MODE) -----------

MARKDOWN = b"# A paper\n\n| A | B |\n|---|---|\n| 1 | 2 |\n"


@pytest.fixture
def sandbox_mode(monkeypatch):
    monkeypatch.setattr("src.config.CONVERSATION_DOCUMENTS_MODE", "sandbox")

    def no_qdrant(self, **_):
        raise AssertionError("read in the sandbox: Qdrant is never called")

    monkeypatch.setattr(f"{VSM}.delete_points_for_collection", no_qdrant)
    monkeypatch.setattr(f"{VSM}.delete_private_docs", no_qdrant)


async def _conversation_upload(async_client, headers, conversation, name, body, content_type):
    return await async_client.post(
        f"/conversations/{conversation}/documents",
        headers=headers,
        files={"files": (name, io.BytesIO(body), content_type)},
    )


async def _parser_writes_markdown(world, message):
    """The parser's ready result in sandbox mode: document.md (and document.json) beside the original."""
    folder = message["s3_key"].rsplit("/", 1)[0] + "/"
    await world.storage.put_object(folder + "document.json", PARSED, "application/json")
    await world.storage.put_object(folder + "document.md", MARKDOWN, "text/markdown")
    await handle_parse_result(
        {
            "version": 1,
            "document_id": message["document_id"],
            "status": "ready",
            "engine": "unstructured",
            "pages": 2,
            "seconds": 4.5,
            "outputs": {"json": folder + "document.json", "markdown": folder + "document.md"},
        }
    )


async def _new_conversation(async_client):
    user, token = await create_test_user_and_token()
    headers = {"Authorization": f"Bearer {token}"}
    conversation = (
        await async_client.post("/conversations", headers=headers, json={"name": "c"})
    ).json()["id"]
    return user, headers, conversation


async def test_a_pdf_read_in_the_sandbox_is_ready_without_chunks_or_points(
    async_client, world, sandbox_mode
):
    from src.services.conversation_documents import (
        attached_document_files,
        list_conversation_documents,
    )

    user, headers, conversation = await _new_conversation(async_client)
    try:
        resp = await _conversation_upload(
            async_client, headers, conversation, "paper.pdf", b"%PDF-1.4 a paper", "application/pdf"
        )
        assert resp.status_code == 202, resp.text
        message = await _send(world)
        await _parser_writes_markdown(world, message)

        job = await _job(async_client, headers, resp.json()["job_id"])
        assert job["status"] == "done"
        assert [d["status"] for d in job["documents"]] == ["ready"]
        assert world.adds == 0 and world.points == []
        [row] = await list_conversation_documents(user.id, conversation)
        assert row.status == "ready" and not row.chunk_count
        assert (row.parser, row.pages, row.parse_seconds) == ("unstructured", 2, 4.5)
        folder = message["s3_key"].rsplit("/", 1)[0]
        assert await attached_document_files(row.collection_id) == [
            (f"{row.id}/paper.md", f"{folder}/document.md")
        ]
    finally:
        resp = await async_client.delete(f"/conversations/{conversation}", headers=headers)
        assert resp.status_code == 200, resp.text  # without touching Qdrant
        await cleanup_models([user])


async def test_an_md_read_in_the_sandbox_skips_the_parser(async_client, world, sandbox_mode, caplog):
    caplog.set_level("INFO", logger=document_ingest.__name__)
    from src.services.conversation_documents import (
        attached_document_files,
        list_conversation_documents,
    )

    user, headers, conversation = await _new_conversation(async_client)
    try:
        resp = await _conversation_upload(
            async_client, headers, conversation, "notes.md", MARKDOWN, "text/markdown"
        )
        assert resp.status_code == 202, resp.text
        # Ready in the upload's own answer: the job is written done, nothing waits for a worker.
        assert resp.json()["status"] == "done"
        assert [d["status"] for d in resp.json()["documents"]] == ["ready"]
        assert await claim_next_job() is None
        [outcome] = _outcomes(caplog)
        assert (outcome["status"], outcome["embedded"]) == ("done", False)

        assert world.sent == []  # its original is the text: nothing to parse
        job = await _job(async_client, headers, resp.json()["job_id"])
        assert job["status"] == "done"
        assert [d["status"] for d in job["documents"]] == ["ready"]
        [row] = await list_conversation_documents(user.id, conversation)
        assert row.status == "ready" and not row.parser and not row.chunk_count
        assert await attached_document_files(row.collection_id) == [
            (f"{row.id}/notes.md", row.storage_key)
        ]
        # Only the original is stored: no document.json, pages.json or a second .md.
        assert [k for k in world.storage.objects if k.startswith(row.storage_key.rsplit("/", 1)[0])] == [
            row.storage_key
        ]
    finally:
        await async_client.delete(f"/conversations/{conversation}", headers=headers)
        await cleanup_models([user])


async def test_one_document_read_in_the_sandbox_is_deleted_without_qdrant(
    async_client, world, sandbox_mode
):
    user, headers, conversation = await _new_conversation(async_client)
    try:
        await _conversation_upload(
            async_client, headers, conversation, "notes.txt", b"plain text", "text/plain"
        )
        [row] = await Document.find_all(filter_dict={"user_id": user.id})

        resp = await async_client.delete(
            f"/conversations/{conversation}/documents/{row.id}", headers=headers
        )

        assert resp.status_code == 200, resp.text
        assert await Document.count_documents({"_id": ObjectId(row.id)}) == 0
        assert await _slots(user) == 0
    finally:
        await async_client.delete(f"/conversations/{conversation}", headers=headers)
        await cleanup_models([user])


async def test_an_md_sent_with_a_pdf_waits_for_the_pdf(async_client, world, sandbox_mode):
    """One job per upload: the MD is ready when the worker takes the job, the job is done with the PDF."""
    user, headers, conversation = await _new_conversation(async_client)
    try:
        resp = await async_client.post(
            f"/conversations/{conversation}/documents",
            headers=headers,
            files=[
                ("files", ("paper.pdf", io.BytesIO(b"%PDF-1.4 a paper"), "application/pdf")),
                ("files", ("notes.md", io.BytesIO(MARKDOWN), "text/markdown")),
            ],
        )
        assert resp.status_code == 202, resp.text
        assert resp.json()["status"] == "queued"

        message = await _send(world)
        assert message["s3_key"].endswith("/original.pdf") and len(world.sent) == 1
        job = await _job(async_client, headers, resp.json()["job_id"])
        assert job["status"] == "parsing"
        assert sorted(d["status"] for d in job["documents"]) == ["queued", "ready"]

        await _parser_writes_markdown(world, message)
        job = await _job(async_client, headers, resp.json()["job_id"])
        assert job["status"] == "done"
        assert [d["status"] for d in job["documents"]] == ["ready", "ready"]
    finally:
        await async_client.delete(f"/conversations/{conversation}", headers=headers)
        await cleanup_models([user])


async def test_in_qdrant_mode_an_md_still_goes_to_the_parser(async_client, world, monkeypatch):
    monkeypatch.setattr("src.config.CONVERSATION_DOCUMENTS_MODE", "qdrant")
    user, headers, conversation = await _new_conversation(async_client)
    try:
        await _conversation_upload(async_client, headers, conversation, "notes.md", MARKDOWN, "text/markdown")
        message = await _send(world)
        assert message["s3_key"].endswith("/original.md")
        [job] = await DocumentIngestJob.find_all(filter_dict={"user_id": user.id})
        assert job.embed is True
    finally:
        await async_client.delete(f"/conversations/{conversation}", headers=headers)
        await cleanup_models([user])


async def test_a_private_collection_is_embedded_in_sandbox_mode_too(async_client, world, monkeypatch):
    """My Collections keeps Qdrant: only a conversation's documents are read in the sandbox."""
    monkeypatch.setattr("src.config.CONVERSATION_DOCUMENTS_MODE", "sandbox")
    user, headers, coll = await _setup(async_client)
    try:
        await _upload(async_client, headers, coll)
        await _parser_answers(world, await _send(world))
        assert world.adds == 1 and len(world.points) == PARSED_CHUNKS
    finally:
        await _cleanup(user, coll)
