"""Literal transcription of a single or explicitly numbered table from a PDF."""

import asyncio
import json
import logging
import re

from botocore.exceptions import BotoCoreError, ClientError
from pymongo.errors import PyMongoError

from src.services.conversation_documents import (
    attached_document_files,
    documents_in_sandbox,
)
from src.services.storage import ObjectNotFoundError, storage_service

logger = logging.getLogger(__name__)
_MAX_BYTES = 4 * 1024 * 1024
_NUMBER = r"(?:[0-9]{1,5}|[ivxlcdm]{1,15})"
_SUFFIX = (
    r"(?: from (?:the |this )?(?:attached |uploaded )?(?:file|document|pdf|scan))?"
    r"(?:[,. ]+exactly|[,. ]+verbatim|[,. ]+as is)?"
    r"(?:[,. ]+(?:include |including )?(?:every row and value|all rows and values|every row|all rows))?"
    r"[.!?]?"
)
_COPY_VERBS = r"copy|transcribe|reproduce|extract"
_COPY = re.compile(
    rf"(?:please )?(?:{_COPY_VERBS}) (?:the |this )?(?:entire |full )?table" + _SUFFIX
)
_NUMBERED_COPY = re.compile(
    rf"(?:please )?(?:(?:{_COPY_VERBS}|give me|show(?: me)?|display|return|provide) )?"
    rf"(?:the |this )?(?:entire |full )?table (?:number |no\.? |# ?)?({_NUMBER})"
    + _SUFFIX
)
_LABEL = re.compile(
    rf"table\s+(?:number\s+|no\.?\s+|#\s*)?({_NUMBER})(?=$|[.:]\s|[.:]$|\s)",
    re.IGNORECASE,
)
_ROMAN = re.compile(r"m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})")
_DIGITS = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
# EVE expands \[...\] into display math and \n into a line break before
# parsing Markdown. Encode these literals without introducing backslashes.
_LITERALS = str.maketrans({c: f"&#{ord(c)};" for c in "\\[]$<>&"})


def _number(value):
    """Match Arabic numbers and canonical Roman numerals without prefix matches."""
    if value.isdecimal():
        return int(value)
    value = value.lower()
    if not _ROMAN.fullmatch(value):
        return None
    total = previous = 0
    for glyph in reversed(value):
        digit = _DIGITS[glyph]
        total += -digit if digit < previous else digit
        previous = digit
    return total


def _caption(block):
    text = block.get("text", "").strip()
    match = _LABEL.match(text)
    if not match:
        return None
    # Ordinary prose often begins with a reference such as "Table I lists ...".
    if block["kind"] != "caption" and text[match.end() :].strip(" .:"):
        return None
    return _number(match[1])


def _numbered_table(pages, number):
    """Select a unique printed caption, never the nth table or a prose reference."""
    found = None
    for page in pages:
        blocks = page["blocks"]
        if found and page["page"] == found["page"] + 1:
            # A repeated header before the next caption may be a continuation.
            for block in blocks:
                if block["kind"] == "caption" or _caption(block) is not None:
                    break
                if block["kind"] == "table_row":
                    if block.get("headers") == found["blocks"][0].get("headers"):
                        return None
                    break
        for i, block in enumerate(blocks):
            if block["kind"] == "table_row" or _caption(block) != number:
                continue
            if found is not None or re.search(
                r"\bcont(?:inued|d)?\b", block["text"], re.IGNORECASE
            ):
                return None
            # A short description may sit between the label and the first row.
            rows = []
            for j, candidate in enumerate(blocks[i + 1 :]):
                if candidate["kind"] == "table_row":
                    rows.append(candidate)
                elif (
                    candidate["kind"] == "caption"
                    or _caption(candidate) is not None
                    or not rows
                    and (
                        j >= 2
                        or candidate["kind"] not in {"text", "heading", "ocr_text"}
                    )
                ):
                    break
            if not rows:
                return None
            if rows[0].get("headers", [])[:1] == ["#"] and any(
                row.get("cells", [])[:1] != [str(index)]
                for index, row in enumerate(rows, start=1)
            ):
                # Never return a visibly incomplete sequence as the whole table.
                return None
            found = {"page": page["page"], "blocks": rows}
    return found


def _read_table(body, number=None):
    try:
        raw = body.read(_MAX_BYTES + 1)
    finally:
        body.close()
    if len(raw) > _MAX_BYTES:
        return None
    rows = []
    table = None
    pages = (json.loads(line) for line in raw.splitlines())
    if number is not None:
        selected = _numbered_table(pages, number)
        if not selected:
            return None
        pages = [selected]
    for page in pages:
        for block in page["blocks"]:
            if block["kind"] != "table_row":
                continue
            if block.get("header_rows") or block.get("header_groups"):
                return None
            headers = block["headers"]
            if not headers or not all(headers) or not block.get("header_bbox"):
                return None
            key = (page["page"], block["header_bbox"], headers, block.get("asset"))
            if not rows:
                table = key
                rows.append(headers)
            if key != table or len(block["cells"]) != len(headers):
                return None
            rows.append(block["cells"])
    if table is None:
        return None

    def render(row):
        # Document text must stay literal, even when it contains Markdown or HTML.
        cells = [
            re.sub(r"([|`*_~])", r"\\\1", cell.translate(_LITERALS)) for cell in row
        ]
        return "| " + " | ".join(cells) + " |"

    if any("\n" in cell or "\r" in cell for row in rows for cell in row):
        return None
    lines = [render(rows[0]), render(["---"] * len(rows[0]))]
    lines.extend(render(row) for row in rows[1:])
    answer = "\n".join(lines)
    if len(answer) > 32000:
        return None
    if table[3]:
        answer += "\n\n*Copied from the scanned table using OCR. Verify against the original.*"
    return answer


async def exact_table_copy(request):
    """Use only the collection resolved by the authenticated conversation route."""
    query = getattr(request, "query", None)
    if not isinstance(query, str):
        return None
    query = " ".join(query.lower().split())
    match = _NUMBERED_COPY.fullmatch(query)
    number = None
    if match:
        number = _number(match[1])
        if not number:
            return None
    elif not _COPY.fullmatch(query):
        return None
    collection = getattr(request, "attached_collection_id", None)
    if not collection or not documents_in_sandbox():
        return None
    if getattr(request, "artifact_ids", None):
        return None
    try:
        async with asyncio.timeout(5):
            files = await attached_document_files(collection)
            selected = getattr(request, "document_ids", None)
            if selected:
                if len(selected) != 1:
                    return None
                files = [f for f in files if f[0].split("/", 1)[0] == str(selected[0])]
            if len(files) != 1 or not files[0][1].endswith("/document.md"):
                return None
            key = files[0][1].rsplit("/", 1)[0] + "/pages.jsonl"
            response = await storage_service.get_object(key)
            return await asyncio.to_thread(_read_table, response["Body"], number)
    except (
        ObjectNotFoundError,
        BotoCoreError,
        ClientError,
        PyMongoError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ) as exc:
        # Older parser uploads may have Markdown only. Let the agent read them.
        logger.info("Table transcription unavailable (%s)", type(exc).__name__)
        return None
