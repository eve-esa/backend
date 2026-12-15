"""Local document overviews must remain grounded, bounded and scoped to one upload."""

import asyncio
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from src.services import document_overview as overview

TEXT = (
    "We used a telescope to study stars on the outskirts of a nearby group of galaxies. "
    "Our survey shows that only a small fraction of the stars are found in extended streams."
)


def request(**changes):
    fields = {
        "query": "Tell me what this doc about?\n",
        "attached_collection_id": "owned",
        "document_ids": ["abc"],
        "max_new_tokens": 500,
    }
    return SimpleNamespace(**(fields | changes))


def record(page=1, title="ABSTRACT", text=TEXT):
    return (
        json.dumps(
            {
                "page": page,
                "blocks": [
                    {"kind": "heading", "text": title},
                    {"kind": "text", "text": text},
                    {"kind": "text", "text": "1. INTRODUCTION\nirrelevant body"},
                ],
            }
        ).encode()
        + b"\n"
    )


@patch.object(overview, "documents_in_sandbox", return_value=True)
class OverviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_original_prompt_and_selected_file(self, _enabled):
        body = io.BytesIO(record())
        files = [
            ("wrong/test.md", "other/document.md"),
            ("abc/file.md", "owned/abc/document.md"),
        ]
        with (
            patch.object(
                overview, "attached_document_files", return_value=files
            ) as listing,
            patch.object(
                overview.storage_service, "get_object", return_value={"Body": body}
            ) as get,
        ):
            result = await overview.overview_source(request())
        listing.assert_awaited_once_with("owned")
        get.assert_awaited_once_with("owned/abc/pages.jsonl")
        self.assertEqual(result.text, TEXT)
        self.assertTrue(body.closed)

    async def test_skip_other_tasks(self, _enabled):
        with patch.object(overview, "attached_document_files") as listing:
            for changes in (
                {"query": "give me table 1"},
                {"query": "Summarize the PDF in French"},
                {"query": "Tell me what this doc is about and explain the equations."},
                {"agent": "special"},
                {"custom_model_id": "custom"},
                {"skills": ["slides"]},
                {"artifact_ids": ["chart"]},
                {"document_ids": ["a", "b"]},
                {"attached_collection_id": None},
            ):
                self.assertIsNone(await overview.overview_source(request(**changes)))
            listing.assert_not_called()

    async def test_ambiguous_or_missing_document(self, _enabled):
        files = [("a/test.md", "a/document.md"), ("b/file.md", "b/document.md")]
        with (
            patch.object(overview, "attached_document_files", return_value=files),
            patch.object(overview.storage_service, "get_object") as get,
        ):
            for ids in (None, ["abc"]):
                self.assertIsNone(
                    await overview.overview_source(request(document_ids=ids))
                )
            get.assert_not_called()

    async def test_missing_structured_export(self, _enabled):
        with (
            patch.object(
                overview,
                "attached_document_files",
                return_value=[("abc/x.md", "abc/document.md")],
            ),
            patch.object(
                overview.storage_service, "get_object", side_effect=FileNotFoundError
            ),
        ):
            self.assertIsNone(
                await overview.overview_source(
                    request(query="What is this paper about?")
                )
            )


class SourceTests(unittest.TestCase):
    def test_second_page_and_stop_at_keywords(self):
        source = overview._read_overview(
            io.BytesIO(
                record(title="Title")
                + record(2, "Executive summary", TEXT + "\nKeywords: unrelated")
            )
        )
        self.assertEqual(source, overview.Overview(2, "Executive summary", TEXT))

    def test_no_invented_summary(self):
        for data in (
            record(title="Title"),
            record(text="Short."),
            record(page=2),
            record(text="a" * 1100000),
        ):
            self.assertIsNone(overview._read_overview(io.BytesIO(data)))

    def test_excerpt_escapes_untrusted_markup(self):
        source = overview.Overview(1, "Abstract", "<img src=x> ![name](link)")
        self.assertNotIn("<img", source.answer())
        self.assertNotIn("![", source.answer())


class ModelTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.source = overview.Overview(1, "Abstract", TEXT)
        self.primary = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(content=TEXT))
        )
        self.meta = {"endpoint": {"chain": ["main", "fallback"]}}
        self.resolve = AsyncMock(return_value=(self.primary, self.meta))
        self.fallback = Mock()

    async def run_summary(self):
        return await overview.summarize(
            self.source, request(), "user", self.resolve, self.fallback
        )

    async def test_one_call(self):
        answer, meta, _message = await self.run_summary()
        self.assertIn("Abstract, page 1", answer)
        self.assertEqual(meta["source"], "parser_overview")
        self.primary.ainvoke.assert_awaited_once()
        self.fallback.assert_not_called()

    async def test_configured_fallback(self):
        self.primary.ainvoke.side_effect = TimeoutError()
        secondary = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(content=TEXT))
        )
        self.fallback.return_value = (secondary, {"used_fallback_llm": True})
        _, meta, _message = await self.run_summary()
        self.assertTrue(meta["used_fallback_llm"])
        secondary.ainvoke.assert_awaited_once()

    async def test_no_extra_provider_on_timeout(self):
        self.meta["endpoint"]["chain"] = ["main"]
        self.primary.ainvoke.side_effect = TimeoutError()
        answer, meta, _message = await self.run_summary()
        self.assertIn("Excerpt", answer)
        self.assertEqual(meta, {"source": "parser_excerpt"})
        self.fallback.assert_not_called()

    async def test_total_deadline(self):
        async def delay(*_args, **_kwargs):
            await asyncio.sleep(5)

        self.primary.ainvoke.side_effect = delay
        self.fallback.return_value = (self.primary, self.meta)
        with patch.object(overview, "MODEL_SECONDS", 0.05):
            _, meta, _message = await asyncio.wait_for(self.run_summary(), 1)
        self.assertEqual(meta["source"], "parser_excerpt")

    async def test_cancellation(self):
        self.primary.ainvoke.side_effect = asyncio.CancelledError
        with self.assertRaises(asyncio.CancelledError):
            await self.run_summary()
