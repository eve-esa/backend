"""Resolve a virtual image below an authorized PDF upload."""

import base64
import json
import os
import re
import tempfile
from contextlib import closing

import boto3
import httpx
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from src.services.storage import ObjectNotFoundError, storage_service

CROP_PATH = re.compile(r"uploads/[a-f0-9]{24}/images/(p[0-9]+-[0-9]+\.(png|jpg))")


def render_saved_crop(prefix: str, filename: str) -> StreamingResponse:
    """Only the stored index supplies the page and box. Never write the result to S3."""
    function = os.getenv("HYBRID_CROP_LAMBDA")
    if function:
        try:
            client = boto3.client(
                "lambda", region_name=os.getenv("AWS_REGION") or os.getenv("S3_REGION"),
                config=Config(connect_timeout=5, read_timeout=90, retries={"total_max_attempts": 1}),
            )
            reply = client.invoke(
                FunctionName=function,
                InvocationType="RequestResponse",
                Payload=json.dumps(dict(operation="preview", prefix=prefix, filename=filename)).encode(),
            )
            with closing(reply["Payload"]) as stream:
                data = json.load(stream)
            if data.get("status") in (404, 413):
                raise HTTPException(data["status"], "Preview unavailable")
            if reply.get("FunctionError") or data.get("status") != 200:
                raise HTTPException(502, "Unable to render preview")
            content = base64.b64decode(data["data"], validate=True)
        except (BotoCoreError, ClientError, ValueError, TypeError, KeyError, OSError) as exc:
            raise HTTPException(502, "Unable to render preview") from exc
        return _response(filename, content)
    url = os.getenv("HYBRID_CROP_URL")
    if not url:
        raise HTTPException(404, "Image unavailable")
    try:
        with closing(
            storage_service.get_object_sync(prefix + "run.json")["Body"]
        ) as body:
            report = json.load(body)
        region = report.get("image_index", {}).get(filename)
        if not region:
            raise HTTPException(404, "Unknown image")
        x0, y0, x1, y1 = region["bbox"]
        params = {
            "page": region["page"],
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "sha256": report["input_sha256"],
            "format": filename.rsplit(".", 1)[1],
        }
        with (
            closing(
                storage_service.get_object_sync(prefix + "original.pdf")["Body"]
            ) as source,
            tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as pdf,
        ):
            while chunk := source.read(1024 * 1024):
                pdf.write(chunk)
            pdf.seek(0)
            key = os.getenv("HYBRID_CROP_API_KEY")
            result = httpx.post(
                url,
                params=params,
                files={"file": ("original.pdf", pdf, "application/pdf")},
                headers={"X-API-Key": key} if key else {},
                timeout=90,
                trust_env=False,
            )
            result.raise_for_status()
    except ObjectNotFoundError as exc:
        raise HTTPException(404, "Image unavailable") from exc
    except (httpx.HTTPError, KeyError, ValueError, OSError) as exc:
        raise HTTPException(502, "Unable to render image from the PDF") from exc
    mime = "image/png" if filename.endswith(".png") else "image/jpeg"
    if result.headers.get("content-type") != mime:
        raise HTTPException(502, "Unexpected image response")
    return _response(filename, result.content)


def _response(filename, content):
    mime = "image/png" if filename.endswith(".png") else "image/jpeg"
    return StreamingResponse(
        iter([content]),
        media_type=mime,
        headers={
            "Content-Disposition": f'inline; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-store",
        },
    )
