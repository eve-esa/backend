"""AgentCore shell commands end before the data plane client gives up.

A command with no timeout used to run until the client's 300 second read
timeout, and botocore then sent it again: one tool call waited 900 seconds.
These tests use the real ``AgentCoreSandbox`` and the real ``CodeInterpreter``
client with no network: either a stub interpreter, or a ``before-send`` hook
that answers in place of AWS.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
import types
from typing import Any

import pytest
from botocore.awsrequest import AWSResponse
from botocore.exceptions import ClientError, ReadTimeoutError
from urllib3 import HTTPSConnectionPool
from urllib3.exceptions import ReadTimeoutError as Urllib3ReadTimeoutError

from src.services.agents.core import sandbox as sandbox_module
from src.services.agents.core.sandbox import (
    _AGENTCORE_READ_TIMEOUT_S,
    _agentcore_boto3_session,
    _agentcore_client,
    _agentcore_handle,
    _cap_command_timeout,
    sandbox_command_timeout_s,
)

pytestmark = pytest.mark.no_db

SECRET_COMMAND = "echo do-not-log-this-command"
DO_NOT_REPEAT = "Do not run the same command again."


class _Interpreter:
    """Stands in for ``CodeInterpreter``: records each ``invoke``."""

    def __init__(self, exit_code: int = 0, text: str = "ok", delay: float = 0.0):
        self.calls: list[dict[str, Any]] = []
        self.session_id = "sess-1"
        self.identifier = "aws.codeinterpreter.v1"
        self.exit_code = exit_code
        self.text = text
        self.delay = delay
        self.error: BaseException | None = None
        self.stream_error: BaseException | None = None
        self.gate: threading.Event | None = None

    def _events(self):
        if self.stream_error is not None:
            raise self.stream_error
        yield {
            "result": {
                "content": [{"type": "text", "text": self.text}],
                "structuredContent": {"exitCode": self.exit_code},
            }
        }

    def invoke(self, method: str, params: dict[str, Any]):
        self.calls.append({"method": method, "params": params})
        if self.gate is not None:
            self.gate.wait(10)
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return {"stream": self._events()}


def _capped(interpreter: _Interpreter):
    from langchain_agentcore_codeinterpreter import AgentCoreSandbox

    return _cap_command_timeout(AgentCoreSandbox(interpreter=interpreter, cwd="/"))


def _sent(interpreter: _Interpreter) -> str:
    return interpreter.calls[-1]["params"]["command"]


def _ours(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == sandbox_module.__name__]


@pytest.fixture(autouse=True)
def _no_cap_override(monkeypatch):
    monkeypatch.delenv("SANDBOX_COMMAND_TIMEOUT_S", raising=False)


# 1. Default cap ---------------------------------------------------------------


def test_a_command_without_timeout_runs_under_the_default_cap():
    interpreter = _Interpreter()
    backend = _capped(interpreter)

    result = backend.execute("sudo yum install -y qgis")

    assert _sent(interpreter) == "timeout -k 5 240s sh -c 'sudo yum install -y qgis'"
    assert result.exit_code == 0
    assert result.output == "ok"


@pytest.mark.parametrize("timeout", [0, -3])
def test_a_zero_or_negative_timeout_also_gets_the_cap(timeout):
    interpreter = _Interpreter()
    result = _capped(interpreter).execute("ls", timeout=timeout)
    assert _sent(interpreter) == "timeout -k 5 240s sh -c ls"
    assert result.output == "ok"


def test_a_fractional_timeout_below_one_second_is_one_second():
    interpreter = _Interpreter()
    _capped(interpreter).execute("ls", timeout=0.4)
    assert _sent(interpreter) == "timeout -k 5 1s sh -c ls"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", 240),
        ("120", 120),
        ("abc", 240),
        ("0", 240),
        ("-5", 240),
        ("9999", 270),
    ],
)
def test_the_cap_is_read_at_call_time_and_clamped(monkeypatch, raw, expected):
    monkeypatch.setenv("SANDBOX_COMMAND_TIMEOUT_S", raw)
    assert sandbox_command_timeout_s() == expected


def test_a_changed_setting_applies_to_the_next_command(monkeypatch):
    interpreter = _Interpreter()
    backend = _capped(interpreter)
    monkeypatch.setenv("SANDBOX_COMMAND_TIMEOUT_S", "90")
    backend.execute("ls")
    assert _sent(interpreter) == "timeout -k 5 90s sh -c ls"


# 2. Model-given timeout -----------------------------------------------------------


def test_a_model_timeout_above_the_cap_is_cut_and_the_model_is_told():
    interpreter = _Interpreter()
    result = _capped(interpreter).execute("pip install gdal", timeout=1800)
    assert _sent(interpreter) == "timeout -k 5 240s sh -c 'pip install gdal'"
    assert result.exit_code == 0
    assert result.output == (
        "ok\nNote: the requested timeout of 1800 seconds was cut to the "
        "sandbox limit of 240 seconds."
    )


def test_a_model_timeout_below_the_cap_is_kept_without_a_note():
    interpreter = _Interpreter()
    result = _capped(interpreter).execute("ls", timeout=30)
    assert _sent(interpreter) == "timeout -k 5 30s sh -c ls"
    assert result.output == "ok"


# 3. Retries: only a timed out command is sent once ----------------------------------


@pytest.fixture
def _fake_aws(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_MAX_ATTEMPTS", raising=False)
    monkeypatch.delenv("AWS_RETRY_MODE", raising=False)
    # A retry would sleep first. Skip the sleep, keep the count.
    monkeypatch.setattr("botocore.endpoint.time.sleep", lambda _s: None)


class _Raw:
    def __init__(self, body: bytes):
        self._body = body

    def stream(self, **_kwargs):
        yield self._body


def _answer(interpreter, mode: str) -> list[str]:
    """Answer every data plane send with a read timeout or a throttle.

    Returns the list of sent operation paths, one item per send.
    """
    sends: list[str] = []

    def before_send(request, **_kwargs):
        sends.append(request.url)
        if mode == "read_timeout":
            raise ReadTimeoutError(endpoint_url=request.url)
        return AWSResponse(
            request.url,
            429,
            {
                "x-amzn-ErrorType": "ThrottlingException",
                "content-type": "application/json",
            },
            _Raw(b'{"message":"Rate exceeded"}'),
        )

    interpreter.data_plane_client.meta.events.register(
        "before-send.bedrock-agentcore", before_send
    )
    return sends


def _our_interpreter():
    return _agentcore_client("eu-west-1", "aws.codeinterpreter.v1", "sess-1")


def test_the_library_default_client_resends_a_timed_out_command(_fake_aws):
    """Control: without our session botocore sends the command more than once."""
    from bedrock_agentcore.tools.code_interpreter_client import CodeInterpreter

    interpreter = CodeInterpreter(region="eu-west-1")
    interpreter.identifier = "aws.codeinterpreter.v1"
    interpreter.session_id = "sess-1"
    sends = _answer(interpreter, "read_timeout")

    with pytest.raises(ReadTimeoutError):
        interpreter.invoke("executeCommand", {"command": "ls"})
    assert len(sends) > 1


def test_our_client_sends_a_timed_out_command_once_and_keeps_the_read_timeout(
    _fake_aws,
):
    interpreter = _our_interpreter()
    assert interpreter.data_plane_client.meta.config.read_timeout == 300
    sends = _answer(interpreter, "read_timeout")

    with pytest.raises(ReadTimeoutError):
        interpreter.invoke("executeCommand", {"command": "ls"})
    assert len(sends) == 1


def test_a_timed_out_file_read_is_still_retried(_fake_aws):
    interpreter = _our_interpreter()
    sends = _answer(interpreter, "read_timeout")

    with pytest.raises(ReadTimeoutError):
        interpreter.invoke("readFiles", {"paths": ["a.txt"]})
    assert len(sends) > 1


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda i: i.start(), id="start"),
        pytest.param(lambda i: i.get_session(), id="get"),
        pytest.param(lambda i: i.stop(), id="stop"),
        pytest.param(
            lambda i: i.invoke("writeFiles", {"content": []}), id="writeFiles"
        ),
        pytest.param(
            lambda i: i.invoke("executeCommand", {"command": "ls"}),
            id="executeCommand",
        ),
    ],
)
def test_a_throttled_call_is_still_retried(_fake_aws, call):
    interpreter = _our_interpreter()
    sends = _answer(interpreter, "throttle")

    with pytest.raises(ClientError) as raised:
        call(interpreter)
    assert raised.value.response["Error"]["Code"] == "ThrottlingException"
    assert len(sends) > 1


def test_start_builds_its_client_from_our_session(_fake_aws, monkeypatch):
    created: list[dict] = []
    module = types.ModuleType("langchain_agentcore_codeinterpreter")

    class AgentCoreSandbox:
        id = "sess-9"

        @staticmethod
        def create(**kwargs):
            created.append(kwargs)
            return AgentCoreSandbox()

        def close(self):
            return None

    module.AgentCoreSandbox = AgentCoreSandbox
    monkeypatch.setitem(sys.modules, "langchain_agentcore_codeinterpreter", module)
    monkeypatch.setenv("SANDBOX_AGENTCORE_REGION", "eu-west-1")

    sandbox_module._start_agentcore()

    from bedrock_agentcore.tools.code_interpreter_client import CodeInterpreter

    interpreter = CodeInterpreter(
        region="eu-west-1", session=created[0]["boto3_session"]
    )
    interpreter.identifier = "aws.codeinterpreter.v1"
    interpreter.session_id = "sess-9"
    sends = _answer(interpreter, "read_timeout")
    with pytest.raises(ReadTimeoutError):
        interpreter.invoke("executeCommand", {"command": "ls"})
    assert len(sends) == 1


def test_each_session_gets_its_own_botocore_session():
    first, second = _agentcore_boto3_session(), _agentcore_boto3_session()
    assert first._session is not second._session


# 4. Read timeout -------------------------------------------------------------------


def test_a_read_timeout_before_the_reply_comes_back_as_one_clear_tool_error(
    _fake_aws, caplog
):
    from langchain_agentcore_codeinterpreter import AgentCoreSandbox

    interpreter = _our_interpreter()
    sends = _answer(interpreter, "read_timeout")
    backend = _cap_command_timeout(AgentCoreSandbox(interpreter=interpreter, cwd="/"))

    with caplog.at_level(logging.WARNING, logger=sandbox_module.__name__):
        result = backend.execute(SECRET_COMMAND)

    assert len(sends) == 1
    assert result.exit_code == 1
    assert result.output.startswith(
        "Error: the sandbox did not answer within 300 seconds"
    )
    assert "It may still be running." in result.output
    assert "sandbox limit of 240 seconds" in result.output
    assert DO_NOT_REPEAT in result.output
    assert "Read timeout on endpoint URL" not in result.output
    assert _ours(caplog) == [
        "sandbox.command_read_timeout sandbox_id=sess-1 limit_s=240"
    ]


def test_a_read_timeout_while_reading_the_reply_gets_the_same_error(caplog):
    interpreter = _Interpreter()
    pool = HTTPSConnectionPool("bedrock-agentcore.eu-west-1.amazonaws.com", 443)
    interpreter.stream_error = Urllib3ReadTimeoutError(pool, None, "Read timed out.")

    with caplog.at_level(logging.WARNING, logger=sandbox_module.__name__):
        result = _capped(interpreter).execute(SECRET_COMMAND)

    assert result.exit_code == 1
    assert result.output.startswith(
        "Error: the sandbox did not answer within 300 seconds"
    )
    assert DO_NOT_REPEAT in result.output
    assert "Read timed out" not in result.output
    assert _ours(caplog) == [
        "sandbox.command_read_timeout sandbox_id=sess-1 limit_s=240"
    ]


def test_the_library_error_line_does_not_carry_the_command(caplog):
    interpreter = _Interpreter()
    interpreter.error = RuntimeError("boom")

    with caplog.at_level(logging.ERROR):
        _capped(interpreter).execute(SECRET_COMMAND)

    library = [
        r for r in caplog.records
        if r.name == "langchain_agentcore_codeinterpreter.sandbox"
    ]
    assert [r.getMessage() for r in library] == [
        "Error executing command: <command hidden>"
    ]


def test_other_command_errors_keep_the_library_text():
    interpreter = _Interpreter()
    interpreter.error = RuntimeError("boom")
    result = _capped(interpreter).execute("ls")
    assert result.exit_code == 1
    assert result.output == "Error executing command: boom"


# 5. Timeout note -------------------------------------------------------------------


def test_a_command_stopped_at_the_cap_tells_the_model_not_to_repeat_it(
    monkeypatch, caplog
):
    monkeypatch.setenv("SANDBOX_COMMAND_TIMEOUT_S", "1")
    interpreter = _Interpreter(exit_code=124, text="Downloading...", delay=1.05)

    with caplog.at_level(logging.INFO, logger=sandbox_module.__name__):
        result = _capped(interpreter).execute(SECRET_COMMAND)

    assert _sent(interpreter) == (
        "timeout -k 5 1s sh -c 'echo do-not-log-this-command'"
    )
    assert result.exit_code == 124
    lines = result.output.split("\n")
    assert lines[:2] == ["Downloading...", "Command timed out after 1 seconds."]
    assert lines[2].startswith(
        "The command was stopped at the sandbox limit of 1 seconds. "
        + DO_NOT_REPEAT
    )
    assert "in the background with its output written to a file" in lines[2]
    assert len(lines) == 3
    assert _ours(caplog) == [
        "sandbox.command_timeout sandbox_id=sess-1 limit_s=1 exit_code=124"
    ]
    assert all("do-not-log" not in m for m in _ours(caplog))


def test_a_command_stopped_at_its_own_timeout_may_ask_for_a_longer_one():
    interpreter = _Interpreter(exit_code=124, text="", delay=1.05)

    result = _capped(interpreter).execute("sleep 600", timeout=1)

    lines = result.output.split("\n")
    assert lines[0] == "Command timed out after 1 seconds."
    assert lines[1].startswith(
        "The command was stopped at its timeout of 1 seconds "
        "(the sandbox limit is 240 seconds). " + DO_NOT_REPEAT
    )
    assert "a longer timeout, up to 240 seconds" in lines[1]


def test_a_command_killed_after_the_grace_period_gets_the_same_note(monkeypatch):
    monkeypatch.setenv("SANDBOX_COMMAND_TIMEOUT_S", "1")
    interpreter = _Interpreter(exit_code=137, text="partial", delay=1.05)

    result = _capped(interpreter).execute("sleep 600")

    lines = result.output.split("\n")
    assert lines[:2] == ["partial", "Command timed out after 1 seconds."]
    assert DO_NOT_REPEAT in lines[2]


def test_a_fast_exit_124_or_137_is_not_called_a_timeout():
    for code in (124, 137):
        interpreter = _Interpreter(exit_code=code, text="done")
        result = _capped(interpreter).execute("exit 124")
        assert result.output == "done"


def test_a_cut_timeout_that_then_times_out_carries_both_notes(monkeypatch):
    monkeypatch.setenv("SANDBOX_COMMAND_TIMEOUT_S", "1")
    interpreter = _Interpreter(exit_code=124, text="", delay=1.05)

    result = _capped(interpreter).execute("sleep 600", timeout=1800)

    lines = result.output.split("\n")
    assert lines[0] == "Command timed out after 1 seconds."
    assert lines[1].startswith("The command was stopped at the sandbox limit")
    assert lines[2] == (
        "Note: the requested timeout of 1800 seconds was cut to the "
        "sandbox limit of 1 seconds."
    )


# 6. Session expired and Stop --------------------------------------------------------


def test_an_expired_session_keeps_the_library_answer():
    interpreter = _Interpreter()
    interpreter.error = ClientError(
        {"Error": {"Code": "ResourceNotFoundException", "Message": "gone"}},
        "InvokeCodeInterpreter",
    )

    result = _capped(interpreter).execute("ls")

    assert result.exit_code == 1
    assert result.output == (
        "Error: AgentCore session has expired. Start a new session to continue."
    )


async def test_the_async_path_sends_the_capped_command_and_cancels_at_once():
    """Stop returns at once. The remote command is not killed: it ends at the cap."""
    interpreter = _Interpreter()
    interpreter.gate = threading.Event()
    backend = _capped(interpreter)

    task = asyncio.create_task(backend.aexecute("sleep 600"))
    for _ in range(100):
        if interpreter.calls:
            break
        await asyncio.sleep(0.01)
    assert interpreter.calls, "the command never reached the interpreter"

    started = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert time.monotonic() - started < 1
    assert _sent(interpreter) == "timeout -k 5 240s sh -c 'sleep 600'"
    interpreter.gate.set()


# Wiring --------------------------------------------------------------------------------


def test_the_agentcore_handle_caps_the_turn_shell(monkeypatch):
    interpreter = _Interpreter(text="/opt/amazon/genesis1p-tools/var")
    from langchain_agentcore_codeinterpreter import AgentCoreSandbox

    session = _agentcore_handle(
        AgentCoreSandbox(interpreter=interpreter),
        sandbox_id="sess-1",
        region="eu-west-1",
        identifier="aws.codeinterpreter.v1",
        lifetime=3600,
        created_at=None,
        destroy=lambda: None,
    )
    interpreter.calls.clear()

    session.backend.execute("python3 -c 'print(1)'")

    sent = [call["params"]["command"] for call in interpreter.calls]
    assert sent, "the shell sent nothing"
    assert all(command.startswith("timeout -k 5 240s sh -c ") for command in sent)


def test_the_read_timeout_constant_matches_the_library_client(_fake_aws):
    """Guards the 300 s the cap is derived from against a library change."""
    from bedrock_agentcore.tools.code_interpreter_client import CodeInterpreter

    client = CodeInterpreter(region="eu-west-1").data_plane_client
    assert client.meta.config.read_timeout == _AGENTCORE_READ_TIMEOUT_S
