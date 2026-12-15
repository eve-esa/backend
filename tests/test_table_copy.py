"""Exact-copy scope, source selection and safe rendering."""

import html
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.services import table_copy


def page(*rows):
    return io.BytesIO(json.dumps({"page": 1, "blocks": rows}).encode())


ROW = {
    "kind": "table_row",
    "header_bbox": [0, 0, 1, 0.25],
    "headers": ["Station", "Peak (C)"],
    "cells": ["Z-2", "24.60"],
    "asset": "images/page.png",
}


class TableTests(unittest.IsolatedAsyncioTestCase):
    def test_numbered_rows_and_literal_references(self):
        rows = [
            dict(ROW, headers=["#", "Dataset"], cells=[str(i), f"Site [{i}]"])
            for i in range(1, 11)
        ]
        blocks = [
            {"kind": "text", "text": "Table I lists the sites."},
            {"kind": "caption", "text": "TABLE I"},
            {"kind": "text", "text": "Sites by region."},
            *rows,
            {"kind": "caption", "text": "TABLE II"},
            ROW,
            {"kind": "caption", "text": "Table 10: Comparison"},
            dict(ROW, cells=["Other", "18"]),
        ]
        answer = table_copy._read_table(page(*blocks), 1)
        self.assertNotIn(r"\[", answer)
        self.assertEqual(
            html.unescape(answer).splitlines()[2:12],
            [f"| {i} | Site [{i}] |" for i in range(1, 11)],
        )
        self.assertNotIn("Z-2", answer)
        self.assertNotIn("Other", answer)
        self.assertIn("Z-2", table_copy._read_table(page(*blocks), 2))
        self.assertIn("Other", table_copy._read_table(page(*blocks), 10))
        self.assertIsNone(table_copy._read_table(page(*blocks), 3))
        self.assertIsNone(table_copy._read_table(page(*blocks)))

    def test_missing_ambiguous_or_partial_numbered_tables(self):
        label = {"kind": "caption", "text": "Table 1"}
        caption = {"kind": "caption", "text": "Table 2"}
        for source in (
            page(ROW),
            page({"kind": "text", "text": "Table 1 shows data."}, ROW),
            page(dict(label, text="Table 1.2"), ROW),
            page(dict(label, text="Table I (continued)"), ROW),
            page(label, caption, ROW),
            page(label, ROW, label, ROW),
            page(label, ROW, dict(ROW, header_bbox=[0, 0.5, 1, 0.6])),
            page(label, ROW, dict(ROW, cells=["short"])),
            page(label, dict(ROW, header_groups=["merged"])),
            page(
                label,
                dict(ROW, headers=["#", "Name"], cells=["1", "A"]),
                dict(ROW, headers=["#", "Name"], cells=["3", "C"]),
            ),
            io.BytesIO(
                page(label, ROW).getvalue()
                + b"\n"
                + json.dumps({"page": 2, "blocks": [ROW]}).encode()
            ),
        ):
            self.assertIsNone(table_copy._read_table(source, 1))

    async def test_numbered_requests_use_only_the_requested_table(self):
        req = SimpleNamespace(attached_collection_id="chat", document_ids=["x"])
        files = [("x/one.md", "folder/x/document.md")]
        with (
            patch.object(table_copy, "documents_in_sandbox", return_value=True),
            patch.object(
                table_copy, "attached_document_files", AsyncMock(return_value=files)
            ),
            patch.object(table_copy, "storage_service") as storage,
        ):
            storage.get_object = AsyncMock()
            for query in (
                "give me table 1",
                "Please show Table I.",
                "Table #1",
                "copy table 1 from the file exactly. every row and value",
            ):
                req.query = query
                storage.get_object.return_value = {
                    "Body": page({"kind": "caption", "text": "TABLE I"}, ROW)
                }
                self.assertIn("Z-2", await table_copy.exact_table_copy(req))
            for query in (
                "give me table 1 and 2",
                "show table I first two rows",
                "give me table 1 in CSV",
                "compare table 1 and table 2",
                "explain table I",
                "give me table IIII",
                "table 0",
            ):
                req.query = query
                self.assertIsNone(await table_copy.exact_table_copy(req))
            self.assertEqual(storage.get_object.await_count, 4)

    def test_exact_text_and_markdown(self):
        data = page(ROW, dict(ROW, cells=["a|b", "**1**"]))
        output = table_copy._read_table(data)
        self.assertTrue(data.closed)
        self.assertIn("| Station | Peak (C) |", output)
        self.assertIn("| Z-2 | 24.60 |", output)
        self.assertIn(r"| a\|b | \*\*1\*\* |", output)
        self.assertIn("OCR", output)

    def test_ambiguous_or_complex_table(self):
        for source in (
            page(),
            page(ROW, dict(ROW, header_bbox=[0, 0.5, 1, 0.6])),
            page(dict(ROW, cells=["short"])),
            page(dict(ROW, header_groups=["merged"])),
            page(dict(ROW, headers=["", "Peak"])),
            page(dict(ROW, cells=["A", "B\nC"])),
            page(dict(ROW, cells=["A", "B" * 33000])),
        ):
            self.assertIsNone(table_copy._read_table(source))

    async def test_only_literal_copy_of_authorized_document(self):
        query = "copy the table from file exactly. every row and value"
        req = SimpleNamespace(
            query=query, attached_collection_id="chat", document_ids=["x"]
        )
        files = [
            ("x/one.md", "folder/x/document.md"),
            ("y/two.md", "folder/y/document.md"),
        ]
        with (
            patch.object(table_copy, "documents_in_sandbox", return_value=True),
            patch.object(
                table_copy, "attached_document_files", AsyncMock(return_value=files)
            ),
            patch.object(table_copy, "storage_service") as storage,
        ):
            storage.get_object = AsyncMock(return_value={"Body": page(ROW)})
            result = await table_copy.exact_table_copy(req)
            self.assertIn("| Z-2 | 24.60 |", result)
            storage.get_object.assert_awaited_once_with("folder/x/pages.jsonl")
            for selected in [None, ["unrelated"], ["x", "y"]]:
                req.document_ids = selected
                self.assertIsNone(await table_copy.exact_table_copy(req))
            req.document_ids = ["x"]
            for other in [
                "What is the maximum?",
                "Copy the table and convert the units",
                "Copy the table in CSV",
            ]:
                req.query = other
                self.assertIsNone(await table_copy.exact_table_copy(req))
            self.assertEqual(storage.get_object.await_count, 1)
            storage.get_object.side_effect = FileNotFoundError
            req.query = "Please copy the table exactly"
            self.assertIsNone(await table_copy.exact_table_copy(req))
            self.assertEqual(storage.get_object.await_count, 2)
