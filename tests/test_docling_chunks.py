"""Chunks from a DoclingDocument: a long table is split by rows, header and caption repeated."""

import pytest

from src.services.docling_chunks import _table_parts, chunks_from_docling

pytestmark = pytest.mark.no_db


def _table_doc(rows: int) -> dict:
    cells = [
        {"text": t, "start_row_offset_idx": 0, "end_row_offset_idx": 1, "start_col_offset_idx": c,
         "end_col_offset_idx": c + 1, "column_header": True}
        for c, t in enumerate(["Site", "Water fraction"])
    ]
    for r in range(1, rows + 1):
        for c, t in enumerate([f"site-{r}", f"0.{r % 100:02d}"]):
            cells.append({"text": t, "start_row_offset_idx": r, "end_row_offset_idx": r + 1,
                          "start_col_offset_idx": c, "end_col_offset_idx": c + 1})
    return {
        "body": {"children": [{"$ref": "#/tables/0"}]},
        "texts": [{"self_ref": "#/texts/0", "label": "caption", "text": "Table 2: water by site",
                   "parent": {"$ref": "#/tables/0"}, "prov": [{"page_no": 4}]}],
        "tables": [{"self_ref": "#/tables/0", "label": "table", "captions": [{"$ref": "#/texts/0"}],
                    "prov": [{"page_no": 4}, {"page_no": 5}],
                    "data": {"num_rows": rows + 1, "num_cols": 2, "table_cells": cells}}],
        "pictures": [],
        "groups": [],
    }


def test_a_2000_row_table_is_split_under_max_chars_with_the_header_in_every_part():
    chunks = chunks_from_docling(_table_doc(2000), max_chars=1500)

    assert len(chunks) > 1
    assert all(c.element_type == "table" and c.pages == [4, 5] for c in chunks)
    assert max(len(c.text) for c in chunks) <= 1500
    for c in chunks:
        lines = c.text.split("\n")
        assert lines[:3] == ["Table 2: water by site", "| Site | Water fraction |", "|---|---|"]
    body = [line for c in chunks for line in c.text.split("\n")[3:]]
    assert len(body) == 2000 and body[0] == "| site-1 | 0.01 |" and body[-1] == "| site-2000 | 0.00 |"


def test_a_small_table_stays_one_chunk():
    [chunk] = chunks_from_docling(_table_doc(3), max_chars=1500)
    assert chunk.element_type == "table" and chunk.text.count("|---|") == 1


def test_a_single_row_longer_than_max_chars_is_never_cut():
    md = "| A |\n|---|\n| " + "x" * 3000 + " |"
    [part] = _table_parts("", md, 1500)
    assert part.endswith("x |")
