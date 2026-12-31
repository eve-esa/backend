import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from src.routers import sandbox
from src.services import document_crops as crops

NAME = "p0001-01.jpg"
PATH = "uploads/" + "a" * 24 + "/images/" + NAME


class FileAccess(unittest.IsolatedAsyncioTestCase):
    async def test_owner_checked_before_lookup(self):
        with (
            patch.object(sandbox, "_own_conversation", side_effect=HTTPException(403)),
            patch.object(sandbox, "render_saved_crop") as render,
            patch.object(sandbox, "stream_sandbox_output") as read,
            self.assertRaises(HTTPException) as failure,
        ):
            await sandbox.get_conversation_file(
                "chat", PATH, SimpleNamespace(id="user")
            )
        self.assertEqual(failure.exception.status_code, 403)
        render.assert_not_called()
        read.assert_not_called()

    async def test_keep_existing_file(self):
        with (
            patch.object(sandbox, "_own_conversation", new_callable=AsyncMock),
            patch.object(
                sandbox, "stream_sandbox_output", new=AsyncMock(return_value=b"saved")
            ),
            patch.object(sandbox, "render_saved_crop") as render,
        ):
            result = await sandbox.get_conversation_file(
                "chat", PATH, SimpleNamespace(id="user")
            )
        self.assertEqual(result, b"saved")
        render.assert_not_called()


@patch.dict(os.environ, {"HYBRID_CROP_URL": "http://parser/v1/crops"})
class CropRequest(unittest.TestCase):
    def test_only_indexed_regions(self):
        with (
            patch.object(
                crops.storage_service,
                "get_object_sync",
                return_value={"Body": io.BytesIO(b"{}")},
            ) as read,
            patch.object(crops.httpx, "post") as post,
            self.assertRaises(HTTPException) as failure,
        ):
            crops.render_saved_crop("scope/", NAME)
        self.assertEqual(failure.exception.status_code, 404)
        read.assert_called_once_with("scope/run.json")
        post.assert_not_called()

    def test_render_from_report(self):
        index = {NAME: {"page": 1, "bbox": [0, 0, 1, 0.5]}}
        report = json.dumps({"image_index": index, "input_sha256": "a" * 64}).encode()
        with (
            patch.object(
                crops.storage_service,
                "get_object_sync",
                side_effect=[
                    {"Body": io.BytesIO(report)},
                    {"Body": io.BytesIO(b"pdf")},
                ],
            ) as read,
            patch.object(crops.httpx, "post") as post,
        ):
            post.return_value.headers = {"content-type": "image/jpeg"}
            result = crops.render_saved_crop("scope/", NAME)
        self.assertEqual(
            [c.args[0] for c in read.call_args_list],
            ["scope/run.json", "scope/original.pdf"],
        )
        self.assertEqual(post.call_args.kwargs["params"]["y1"], 0.5)
        self.assertEqual(result.media_type, "image/jpeg")
        self.assertIn("no-store", result.headers["cache-control"])


@patch.dict(os.environ, {"HYBRID_CROP_LAMBDA": "parser"})
class LambdaPreview(unittest.IsolatedAsyncioTestCase):
    async def test_lambda_preview_needs_no_parser_server(self):
        with patch.object(crops.boto3, "client") as client, patch.object(crops.httpx, "post") as post:
            invoke = client.return_value.invoke
            invoke.return_value = {"Payload": io.BytesIO(b'{"status":200,"data":"aW1n"}')}
            response = crops.render_saved_crop("scope/", NAME)
            self.assertEqual(b"".join([chunk async for chunk in response.body_iterator]), b"img")
            self.assertEqual(json.loads(invoke.call_args.kwargs["Payload"]), {
                "operation": "preview", "prefix": "scope/", "filename": NAME,
            })
            post.assert_not_called()

    async def test_lambda_unknown_preview(self):
        with patch.object(crops.boto3, "client") as client, self.assertRaises(HTTPException) as err:
            client.return_value.invoke.return_value = {"Payload": io.BytesIO(b'{"status":404}')}
            crops.render_saved_crop("scope/", NAME)
        self.assertEqual(err.exception.status_code, 404)
