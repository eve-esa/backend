"""A small PDF the agent opens with ``read_file`` must not end the turn.

deepagents returns a PDF up to 512,000 bytes as a ``file`` block. Mistral
refuses it in a tool message with 422 "Input should be a valid string" and
EVE-Instruct with 501, so the turn ended without an answer. The model now
reads a text notice that says how to extract the content.
"""

import shlex
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage

from src.core.llm_manager import NO_FILE_PARTS, LLMManager, platform_model_profile
from src.services.agents.core.image_notice import (
    file_read_notice,
    install_image_read_notice,
)
from src.services.agents.core.runner import _stamp_window
from src.services.agents.core.sandbox import prepare_workspace_layout

pytestmark = pytest.mark.no_db

PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    from deepagents.middleware.unsupported_content import UnsupportedContentMiddleware

    monkeypatch.setattr(
        UnsupportedContentMiddleware, "_replace", UnsupportedContentMiddleware._replace
    )
    install_image_read_notice()


def _as_the_model_reads(model, kind: str, mime_type: str, path: str) -> ToolMessage:
    from deepagents.middleware.unsupported_content import UnsupportedContentMiddleware

    message = ToolMessage(
        content_blocks=[{"type": kind, "base64": "AAAA", "mime_type": mime_type}],
        name="read_file",
        tool_call_id="call_read",
        additional_kwargs={"read_file_path": path, "read_file_media_type": mime_type},
    )
    return UnsupportedContentMiddleware()._filter_message(message, model=model)


def _platform_model():
    return SimpleNamespace(profile=platform_model_profile("mistral-small-latest"))


def _custom_model():
    return LLMManager().build_custom_client(
        base_url="https://provider.test/v1", model_name="gpt-5", api_key="k"
    )


@pytest.mark.parametrize("model", [_platform_model, _custom_model])
def test_a_pdf_reaches_no_model_as_a_file(model):
    client = model()
    # Every real turn sets the window before the model is called.
    _stamp_window(client, 128_000)

    read = _as_the_model_reads(client, "file", PDF, "/artifacts/a1/report.pdf")

    assert [block["type"] for block in read.content_blocks] == ["text"]
    assert "This is a PDF file (report.pdf, 3 bytes)" in read.text
    assert "extract the content with this command: `pip install" in read.text
    assert "/artifacts/a1/report.pdf`. Answer from that output" in read.text


@pytest.mark.parametrize(
    "name", ["report.pdf", "my report (1).pdf", "it's $HOME.pdf", 'a "b".pdf']
)
def test_the_pdf_command_passes_the_exact_path(name):
    path = f"/workspace/{name}"
    notice = file_read_notice(path, 10, PDF)
    command = notice.split("`")[1]

    words = shlex.split(command)

    assert words[-1] == path
    compile(words[-2], "command", "exec")
    assert not set(words[-2]) & set('"$`\\')


def test_a_path_that_could_break_the_command_gets_none():
    notice = file_read_notice("/workspace/a`id`.pdf", 10, PDF)

    assert "`" not in notice
    assert "extract the content with Python" in notice


def test_another_binary_document_says_how_to_read_it():
    read = _as_the_model_reads(_platform_model(), "file", DOCX, "/workspace/a.docx")

    assert [block["type"] for block in read.content_blocks] == ["text"]
    assert "This is a binary file (a.docx, 3 bytes)" in read.text


@pytest.mark.parametrize(
    "kind, mime_type, name",
    [("audio", "audio/mpeg", "a.mp3"), ("video", "video/mp4", "a.mp4")],
)
def test_audio_and_video_reach_the_model_as_text(kind, mime_type, name):
    read = _as_the_model_reads(_platform_model(), kind, mime_type, f"/workspace/{name}")

    assert [block["type"] for block in read.content_blocks] == ["text"]


def test_setting_the_window_keeps_what_the_model_accepts():
    model = _platform_model()

    _stamp_window(model, 32_000)
    _stamp_window(model, 64_000)

    assert model.profile == {
        "image_inputs": False,
        "image_tool_message": False,
        **NO_FILE_PARTS,
        "max_input_tokens": 64_000,
    }
    read = _as_the_model_reads(model, "image", "image/png", "/workspace/a.png")
    assert [block["type"] for block in read.content_blocks] == ["text"]


@pytest.mark.parametrize(
    "path, error, explained",
    [
        ("/artifacts/a1/big.pdf", "Binary file exceeds maximum preview size of 512000 bytes", True),
        ("/artifacts/a1/big.png", "Binary file exceeds maximum preview size of 512000 bytes", False),
        ("/artifacts/a1/gone.pdf", "File not found", False),
        ("/artifacts/a1/ok.pdf", None, False),
    ],
)
async def test_a_pdf_over_the_preview_size_says_how_to_read_it(path, error, explained):
    def read(file_path, offset=0, limit=2000):
        return SimpleNamespace(error=error)

    async def aread(file_path, offset=0, limit=2000):
        return SimpleNamespace(error=error)

    backend = prepare_workspace_layout(SimpleNamespace(read=read, aread=aread))

    # The agent calls ``aread``; it does not go through ``read``.
    for result in (
        backend.read(path, offset=0, limit=10),
        await backend.aread(path, offset=0, limit=10),
    ):
        if explained:
            assert result.error.startswith(error)
            assert f"{path}`. Answer from that output" in result.error
        else:
            assert result.error == error
