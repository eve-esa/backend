"""AgentCore shell commands end before the data plane client gives up.

A command with no timeout used to run until the client's 300 second read
timeout, and botocore then sent it again twice: one tool call waited 900
seconds. These tests use the real ``AgentCoreSandbox`` and the real
``CodeInterpreter`` client with no network: either a stub interpreter, or a
``before-send`` hook that answers in place of AWS.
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
from botocore.exceptions import ClientError, ReadTimeoutError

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
        self.gate: threading.Event | None = None

    def invoke(self, method: str, params: dict[str, Any]):
        self.calls.append({"method": method, "params": params})
        if self.gate is not None:
            self.gate.wait(10)
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return {
            "stream": [
                {
                    "result": {
                        "content": [{"type": "text", "text": self.text}],
                        "structuredContent": {"exitCode": self.exit_code},
                    }
                }
            ]
        }


def _capped(interpreter: _Interpreter):
    from langchain_agentcore_codeinterpreter import AgentCoreSandbox

    return _cap_command_timeout(AgentCoreSandbox(interpreter=interpreter, cwd="/"))


def _sent(interpreter: _Interpreter) -> str:
    return interpreter.calls[-1]["params"]["command"]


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


def test_a_zero_timeout_also_gets_the_cap():
    interpreter = _Interpreter()
    _capped(interpreter).execute("ls", timeout=0)
    assert _sent(interpreter) == "timeout -k 5 240s sh -c ls"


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


def test_the_cap_stays_below_the_client_read_timeout_with_a_margin():
    assert sandbox_command_timeout_s() < _AGENTCORE_READ_TIMEOUT_S - 5
    assert sandbox_module._COMMAND_TIMEOUT_MAX_S + 5 < _AGENTCORE_READ_TIMEOUT_S


def test_a_changed_setting_applies_to_the_next_command(monkeypatch):
    interpreter = _Interpreter()
    backend = _capped(interpreter)
    monkeypatch.setenv("SANDBOX_COMMAND_TIMEOUT_S", "90")
    backend.execute("ls")
    assert _sent(interpreter) == "timeout -k 5 90s sh -c ls"


# 2. Model-given timeout -----------------------------------------------------------


def test_a_model_timeout_above_the_cap_is_cut_to_the_cap():
    interpreter = _Interpreter()
    _capped(interpreter).execute("pip install gdal", timeout=1800)
    assert _sent(interpreter) == "timeout -k 5 240s sh -c 'pip install gdal'"


def test_a_model_timeout_below_the_cap_is_kept():
    interpreter = _Interpreter()
    _capped(interpreter).execute("ls", timeout=30)
    assert _sent(interpreter) == "timeout -k 5 30s sh -c ls"


# 3. One data plane call -------------------------------------------------------------


@pytest.fixture
def _fake_aws(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_MAX_ATTEMPTS", raising=False)
    monkeypatch.delenv("AWS_RETRY_MODE", raising=False)
    # A retry would sleep first. Skip the sleep, keep the count.
    monkeypatch.setattr("botocore.endpoint.time.sleep", lambda _s: None)


def _read_timeout_on_invoke(interpreter) -> list[int]:
    """Answer every InvokeCodeInterpreter send with a read timeout. Returns the count."""
    sends: list[int] = []

    def before_send(request, **_kwargs):
        sends.append(1)
        raise ReadTimeoutError(endpoint_url=request.url)

    interpreter.data_plane_client.meta.events.register(
        "before-send.bedrock-agentcore.InvokeCodeInterpreter", before_send
    )
    return sends


def test_the_library_default_client_resends_a_timed_out_command(_fake_aws):
    """Control: without our session botocore sends the command more than once."""
    from bedrock_agentcore.tools.code_interpreter_client import CodeInterpreter

    interpreter = CodeInterpreter(region="eu-west-1")
    interpreter.identifier = "aws.codeinterpreter.v1"
    interpreter.session_id = "sess-1"
    sends = _read_timeout_on_invoke(interpreter)

    with pytest.raises(ReadTimeoutError):
        interpreter.invoke("executeCommand", {"command": "ls"})
    assert len(sends) > 1


def test_our_client_sends_a_command_once_and_keeps_the_read_timeout(_fake_aws):
    interpreter = _agentcore_client("eu-west-1", "aws.codeinterpreter.v1", "sess-1")
    config = interpreter.data_plane_client.meta.config
    assert config.read_timeout == _AGENTCORE_READ_TIMEOUT_S
    assert config.retries["total_max_attempts"] == 1
    sends = _read_timeout_on_invoke(interpreter)

    with pytest.raises(ReadTimeoutError):
        interpreter.invoke("executeCommand", {"command": "ls"})
    assert len(sends) == 1


def test_a_read_timeout_comes_back_as_one_clear_tool_error(_fake_aws, caplog):
    from langchain_agentcore_codeinterpreter import AgentCoreSandbox

    interpreter = _agentcore_client("eu-west-1", "aws.codeinterpreter.v1", "sess-1")
    sends = _read_timeout_on_invoke(interpreter)
    backend = _cap_command_timeout(AgentCoreSandbox(interpreter=interpreter, cwd="/"))

    with caplog.at_level(logging.WARNING, logger=sandbox_module.__name__):
        result = backend.execute(SECRET_COMMAND)

    assert len(sends) == 1
    assert result.exit_code == 1
    assert result.output.startswith("Error: the sandbox did not answer within 300 seconds")
    assert "240 seconds" in result.output
    assert "Read timeout on endpoint URL" not in result.output
    ours = [r for r in caplog.records if r.name == sandbox_module.__name__]
    assert [r.getMessage() for r in ours] == ["sandbox.command_read_timeout limit_s=240"]
    assert all("do-not-log-this-command" not in r.getMessage() for r in ours)


def test_start_passes_a_single_attempt_session_to_create(monkeypatch):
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

    session = created[0]["boto3_session"]
    client_config = session._session.get_default_client_config()
    assert client_config.retries == {"total_max_attempts": 1}


def test_each_session_gets_its_own_botocore_session():
    first, second = _agentcore_boto3_session(), _agentcore_boto3_session()
    assert first._session is not second._session


# 4. Timeout note ------------------------------------------------------------------


def test_the_model_reads_the_library_timeout_note(monkeypatch):
    monkeypatch.setenv("SANDBOX_COMMAND_TIMEOUT_S", "1")
    interpreter = _Interpreter(exit_code=124, text="Downloading...", delay=1.05)

    result = _capped(interpreter).execute("sleep 600")

    assert _sent(interpreter) == "timeout -k 5 1s sh -c 'sleep 600'"
    assert result.exit_code == 124
    assert result.output == "Downloading...\nCommand timed out after 1 seconds."


# 5. Session expired and Stop --------------------------------------------------------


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


async def test_stop_during_a_long_command_cancels_the_await_at_once():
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
