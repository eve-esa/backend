"""AgentCore Runtime sandbox provider (``SANDBOX_PROVIDER=agentcore-runtime``).

The fake client stands in for ``bedrock-agentcore``. ``SandboxdClient`` plays
``eve-sandboxd``: it runs ``exec`` in a local bash and sends ``write_batch`` and
``read_batch`` through the image's real ``eve_fileio.py``, so the byte framing
and the file rules (``O_NOFOLLOW``, regular files only) are exercised end to
end on files under ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import pytest
from botocore.exceptions import ClientError

from src.services.agents.core import sandbox as sandbox_module
from src.services.agents.core import sandbox_runtime
from src.services.agents.core.sandbox import SandboxError, SandboxGone
from src.services.agents.core.sandbox_runtime import (
    AgentCoreRuntimeSandbox,
    RuntimeCommandError,
    region_from_arn,
)

pytestmark = pytest.mark.no_db

ARN = "arn:aws:bedrock-agentcore:eu-west-1:123456789012:runtime/eve_sandbox-abc"
FILEIO = Path(__file__).resolve().parents[1] / "infra/sandbox-runtime/sandboxd/eve_fileio.py"
SANDBOXD = FILEIO.with_name("eve_sandboxd.py")


def _client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, "InvokeAgentRuntime")


def _reply(body: Any, content_type: str = "application/json") -> dict[str, Any]:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    return {"response": io.BytesIO(data), "contentType": content_type, "statusCode": 200}


def _exec(output: str = "", exit_code: int = 0, timed_out: bool = False) -> dict[str, Any]:
    return _reply({"output": output, "exit_code": exit_code, "timed_out": timed_out})


class ScriptedClient:
    """Answers calls from a list of replies, an exception, or a callable."""

    def __init__(self, *results: Any) -> None:
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []
        self.stopped: list[str] = []
        self.stop_error: Optional[Exception] = None

    def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(result, Exception):
            raise result
        if callable(result):
            return result(kwargs)
        return result

    def requests(self) -> list[Any]:
        """The JSON bodies sent; ``None`` for a byte upload."""
        out = []
        for call in self.calls:
            out.append(json.loads(call["payload"]) if call["contentType"] == "application/json" else None)
        return out

    def stop_runtime_session(self, **kwargs: Any) -> dict[str, Any]:
        self.stopped.append(kwargs["runtimeSessionId"])
        if self.stop_error is not None:
            raise self.stop_error
        return {}


class SandboxdClient(ScriptedClient):
    """A local eve-sandboxd: bash for exec, the image's eve_fileio.py for files."""

    def __init__(self, token: str = "") -> None:
        super().__init__(None)
        self.token = token

    def _fileio(self, mode: str, data: bytes) -> bytes:
        done = subprocess.run(
            [sys.executable, "-I", str(FILEIO), mode],
            input=data,
            capture_output=True,
            check=True,
            timeout=20,
        )
        return done.stdout

    def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        payload = kwargs["payload"]
        if kwargs["contentType"] == "application/octet-stream":
            head, _, frames = payload.partition(b"\n")
            assert json.loads(head) == {"op": "write_batch"}
            return _reply({"results": json.loads(self._fileio("write", frames))})
        request = json.loads(payload)
        if request["op"] == "exec":
            done = subprocess.run(
                ["bash", "-c", request["command"]], capture_output=True, text=True
            )
            return _exec(done.stdout + done.stderr, done.returncode)
        if request["op"] == "read_batch":
            out = self._fileio("read", json.dumps(request["paths"]).encode())
            return _reply(out, "application/octet-stream")
        if request["op"] == "mark":
            self.token = request["token"]
            return _reply({"token": self.token})
        if request["op"] == "token":
            return _reply({"token": self.token})
        return _reply({"error": "unknown op"})


def _sandbox(client: Any) -> AgentCoreRuntimeSandbox:
    return AgentCoreRuntimeSandbox(
        client=client,
        runtime_arn=ARN,
        session_id="eve-00000000-0000-0000-0000-000000000000",
        sleep=lambda _s: None,
    )


# -- execute -----------------------------------------------------------------


def test_execute_sends_one_exec_op_and_returns_the_result():
    client = ScriptedClient(_exec("out\nerr\n", 3))

    result = _sandbox(client).execute("make build", timeout=40)

    assert (result.output, result.exit_code) == ("out\nerr\n", 3)
    call = client.calls[0]
    assert call["agentRuntimeArn"] == ARN
    assert call["qualifier"] == "DEFAULT"
    assert call["contentType"] == "application/json"
    assert json.loads(call["payload"]) == {"op": "exec", "command": "make build", "timeout": 40}


def test_a_timed_out_command_reads_like_gnu_timeout():
    result = _sandbox(ScriptedClient(_exec("partial", 124, timed_out=True))).execute("sleep 99", timeout=5)

    assert result.exit_code == 124
    assert result.output == "partial\nCommand timed out after 5 seconds."


@pytest.mark.parametrize(
    "reply",
    [_client_error("AccessDeniedException"), _reply({"error": "unknown op"}), _reply(b"not json")],
)
def test_a_refused_call_becomes_an_error_result(reply):
    result = _sandbox(ScriptedClient(reply)).execute("ls")

    assert result.exit_code == 1
    assert result.output.startswith("Error executing command: ")


def test_a_conflict_while_provisioning_is_retried():
    client = ScriptedClient(_client_error("RetryableConflictException"), _exec("ok"))

    assert _sandbox(client).execute("true").output == "ok"
    assert len(client.calls) == 2


def test_a_validation_error_is_not_retried():
    client = ScriptedClient(_client_error("ValidationException"), _exec("never"))

    assert _sandbox(client).execute("true").exit_code == 1
    assert len(client.calls) == 1


# -- files -------------------------------------------------------------------


def test_upload_and_download_round_trip_as_raw_bytes(tmp_path):
    client = SandboxdClient()
    box = _sandbox(client)
    files = [
        (str(tmp_path / "a.txt"), b"hello\n"),
        (str(tmp_path / "deep/dir/b.bin"), bytes(range(256)) * 400),
        (str(tmp_path / "empty"), b""),
    ]

    assert [r.error for r in box.upload_files(files)] == [None, None, None]
    got = box.download_files([path for path, _ in files])

    assert [(r.path, r.content, r.error) for r in got] == [(p, c, None) for p, c in files]
    assert client.requests()[0] is None, "upload is one octet-stream call"
    assert b"base64" not in client.calls[0]["payload"][:200]


def test_files_share_a_call_until_the_byte_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_runtime, "_WRITE_BATCH_BYTES", 1000)
    client = SandboxdClient()
    files = [(str(tmp_path / f"s{i}"), b"x" * 300) for i in range(3)]
    files.append((str(tmp_path / "big"), b"y" * 5000))

    assert all(r.error is None for r in _sandbox(client).upload_files(files))
    assert len(client.calls) == 2
    assert (tmp_path / "big").read_bytes() == b"y" * 5000


def test_upload_overwrites_an_existing_file(tmp_path):
    target = tmp_path / "f"
    target.write_bytes(b"a much longer old content")

    _sandbox(SandboxdClient()).upload_files([(str(target), b"new")])

    assert target.read_bytes() == b"new"


def test_upload_refuses_bad_paths_and_symlinks_and_keeps_the_others(tmp_path):
    secret = tmp_path / "secret"
    secret.write_bytes(b"keep")
    os.symlink(secret, tmp_path / "link")
    files = [
        ("relative.txt", b"x"),
        (str(tmp_path / "link"), b"overwrite?"),
        (str(tmp_path / "ok.txt"), b"fine"),
    ]

    errors = [r.error for r in _sandbox(SandboxdClient()).upload_files(files)]

    assert errors == ["invalid_path", "invalid_path", None]
    assert secret.read_bytes() == b"keep"
    assert (tmp_path / "ok.txt").read_bytes() == b"fine"


def test_download_maps_missing_directory_symlink_and_relative(tmp_path):
    (tmp_path / "dir").mkdir()
    (tmp_path / "real").write_bytes(b"r")
    os.symlink(tmp_path / "real", tmp_path / "link")
    paths = [str(tmp_path / "nope"), str(tmp_path / "dir"), str(tmp_path / "link"), "rel"]

    got = _sandbox(SandboxdClient()).download_files(paths)

    assert [r.error for r in got] == ["file_not_found", "is_directory", "invalid_path", "invalid_path"]


def test_a_fifo_is_refused_instead_of_blocking_the_call(tmp_path):
    # The agent can leave a FIFO where the backend reads or writes a file.
    # Opening one blocks until the other end opens, which would hang the call.
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    box = _sandbox(SandboxdClient())

    uploaded = box.upload_files([(str(fifo), b"data"), (str(tmp_path / "ok"), b"fine")])
    downloaded = box.download_files([str(fifo)])

    assert [r.error for r in uploaded] == ["invalid_path", None]
    assert (tmp_path / "ok").read_bytes() == b"fine"
    assert downloaded[0].error == "invalid_path"


def test_a_file_that_changed_mid_read_is_reported_as_an_error():
    frames = (
        json.dumps({"path": "/workspace/f", "size": 3, "error": None}).encode() + b"\nabc"
        + json.dumps({"path": "/workspace/f", "size": 0, "error": "changed_while_reading"}).encode() + b"\n"
    )
    got = _sandbox(ScriptedClient(_reply(frames, "application/octet-stream"))).download_files(["/workspace/f"])

    assert got[0].error == "changed_while_reading"
    assert got[0].content is None


def test_a_failed_upload_call_fails_only_its_own_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_runtime, "_WRITE_BATCH_BYTES", 10)
    real = SandboxdClient()
    replies = iter([_client_error("ValidationException")])

    def first_fails(kwargs):
        try:
            raise next(replies)
        except StopIteration:
            return real.invoke_agent_runtime(**kwargs)

    files = [(str(tmp_path / "a"), b"1" * 10), (str(tmp_path / "b"), b"2" * 10)]
    errors = [r.error for r in _sandbox(ScriptedClient(first_fails)).upload_files(files)]

    assert errors[0].startswith("upload failed")
    assert errors[1] is None


def test_fetch_and_push_pass_items_to_sandboxd():
    result = {"results": [{"path": "/workspace/x", "size": 3, "sha256": "s", "error": None}]}
    client = ScriptedClient(lambda _kwargs: _reply(result))
    box = _sandbox(client)

    assert box.fetch_urls([{"url": "https://b.s3.eu-west-1.amazonaws.com/k?X", "path": "/workspace/x"}])[0]["size"] == 3
    assert box.push_urls([{"path": "/workspace/x", "url": "https://u", "size": 3}])[0]["sha256"] == "s"
    assert [r["op"] for r in client.requests()] == ["fetch", "push"]


def test_region_comes_from_the_arn():
    assert region_from_arn(ARN) == "eu-west-1"
    assert region_from_arn("not-an-arn") == ""


# -- lifecycle ---------------------------------------------------------------


def _install_client(monkeypatch, client: Any) -> None:
    monkeypatch.setattr(sandbox_runtime, "runtime_client", lambda region: client)
    monkeypatch.setattr(sandbox_runtime.time, "sleep", lambda _s: None)
    monkeypatch.setenv("SANDBOX_RUNTIME_ARN", ARN)


def test_start_requires_the_runtime_arn(monkeypatch):
    monkeypatch.delenv("SANDBOX_RUNTIME_ARN", raising=False)
    with pytest.raises(SandboxError, match="SANDBOX_RUNTIME_ARN"):
        sandbox_module._start_runtime()


def test_start_records_what_attach_needs(monkeypatch):
    monkeypatch.setenv("SANDBOX_RUNTIME_ARN", ARN)
    monkeypatch.delenv("SANDBOX_RUNTIME_REGION", raising=False)
    monkeypatch.setenv("SANDBOX_RUNTIME_MAX_LIFETIME_S", "7200")
    client = SandboxdClient()
    _install_client(monkeypatch, client)

    session = sandbox_module._start_runtime()

    assert session.provider == "agentcore-runtime"
    assert len(session.sandbox_id) >= 33
    assert session.metadata["runtime_arn"] == ARN
    assert session.metadata["region"] == "eu-west-1"
    assert session.metadata["vm_token"] == client.token
    assert len(client.token) == 32
    assert session.metadata["max_lifetime_s"] == "7200"
    assert client.requests()[0] == {"op": "mark", "token": client.token}
    assert not session.can_renew


def test_a_start_that_cannot_boot_stops_the_session(monkeypatch):
    monkeypatch.setenv("SANDBOX_RUNTIME_ARN", ARN)
    client = ScriptedClient(_client_error("AccessDeniedException"))
    _install_client(monkeypatch, client)

    with pytest.raises(SandboxError):
        sandbox_module._start_runtime()
    assert len(client.stopped) == 1


TOKEN = "a" * 32


def _record(vm_token: str = TOKEN) -> dict[str, str]:
    return {
        "provider": "agentcore-runtime",
        "sandbox_id": "eve-11111111-1111-1111-1111-111111111111",
        "runtime_arn": ARN,
        "region": "eu-west-1",
        "qualifier": "DEFAULT",
        "vm_token": vm_token,
        "created_at": "1",
        "max_lifetime_s": "28800",
        "skills_digest": "abc",
    }


def test_attach_reuses_the_same_microvm(monkeypatch):
    client = SandboxdClient(token=TOKEN)
    _install_client(monkeypatch, client)

    session = sandbox_module.attach_session(_record())

    assert session.sandbox_id == _record()["sandbox_id"]
    assert session.skills_digest == "abc"
    assert client.stopped == []


@pytest.mark.parametrize("held", ["", "b" * 32])
def test_attach_treats_a_new_microvm_as_gone_and_stops_it(monkeypatch, held):
    # A stopped session's next call boots a fresh microVM: no token file.
    client = SandboxdClient(token=held)
    _install_client(monkeypatch, client)

    with pytest.raises(SandboxGone, match="replaced"):
        sandbox_module.attach_session(_record())
    assert client.stopped == [_record()["sandbox_id"]]


def test_attach_maps_not_found_to_gone_and_keeps_other_errors(monkeypatch):
    _install_client(monkeypatch, ScriptedClient(_client_error("ResourceNotFoundException")))
    with pytest.raises(SandboxGone):
        sandbox_module.attach_session(_record())

    _install_client(monkeypatch, ScriptedClient(_client_error("AccessDeniedException")))
    with pytest.raises(Exception) as caught:
        sandbox_module.attach_session(_record())
    assert not isinstance(caught.value, SandboxGone)


def test_attach_treats_a_record_from_another_runtime_as_gone(monkeypatch):
    client = SandboxdClient(token=TOKEN)
    _install_client(monkeypatch, client)
    record = {**_record(), "runtime_arn": ARN.replace("eve_sandbox-abc", "eve_sandbox-old")}

    with pytest.raises(SandboxGone, match="another runtime"):
        sandbox_module.attach_session(record)
    assert client.stopped == [record["sandbox_id"]]
    assert client.calls == [], "nothing is sent to the old runtime's container"


def test_kill_counts_a_missing_session_as_stopped(monkeypatch):
    client = ScriptedClient(_exec())
    client.stop_error = _client_error("ResourceNotFoundException")
    _install_client(monkeypatch, client)

    sandbox_module.kill_record(_record())
    assert client.stopped == [_record()["sandbox_id"]]

    client.stop_error = _client_error("AccessDeniedException")
    with pytest.raises(ClientError):
        sandbox_module.kill_record(_record())


def test_a_token_that_was_not_written_raises():
    with pytest.raises(RuntimeCommandError):
        _sandbox(ScriptedClient(lambda _kwargs: _reply({"token": ""}))).mark()


CODE_INTERPRETER_PROMPT = "\n".join(
    [
        "## Sandbox",
        "Your working directory is workspace/.",
        "The sandbox runs Amazon Linux 2023 as a user without root. Do not call apt.",
        "Many Python libraries are preinstalled. Install a missing one with pip.",
        "For geospatial data, pip install rasterio. Do not pip install gdal.",
        "There is no screen.",
    ]
)


def test_the_runtime_prompt_replaces_the_no_root_lines_in_place():
    out = sandbox_runtime.system_prompt(CODE_INTERPRETER_PROMPT)

    assert "Amazon Linux" not in out
    assert "Do not call apt" not in out
    assert "Do not pip install gdal" not in out
    lines = out.splitlines()
    assert lines[:2] == ["## Sandbox", "Your working directory is workspace/."]
    assert lines[2].startswith("The sandbox runs Ubuntu 26.04")
    assert lines[-1] == "There is no screen."
    assert "sudo apt-get install -y <package>" in out
    assert "there is no root" in out
    assert "HTTPS_PROXY" in out


def test_the_runtime_prompt_is_appended_when_the_lines_are_missing():
    out = sandbox_runtime.system_prompt("Be helpful.")

    assert out.startswith("Be helpful.\n\n## Sandbox system\n")
    assert sandbox_runtime.ENVIRONMENT_NOTE.splitlines()[0] in out


@pytest.mark.parametrize("provider", ["agentcore", "opensandbox", ""])
def test_other_providers_keep_the_prompt(monkeypatch, provider):
    monkeypatch.setenv("SANDBOX_PROVIDER", provider)

    assert sandbox_module.provider_system_prompt(CODE_INTERPRETER_PROMPT) == (
        CODE_INTERPRETER_PROMPT
    )


def test_the_runtime_provider_rewrites_the_prompt(monkeypatch):
    monkeypatch.setenv("SANDBOX_PROVIDER", "AgentCore-Runtime")

    out = sandbox_module.provider_system_prompt(CODE_INTERPRETER_PROMPT)

    assert "Amazon Linux" not in out
    assert "apt-get install" in out


def test_the_deep_graph_prompt_still_has_the_lines_the_runtime_replaces():
    from src.services.agents.core.registry import get_agent_graph

    try:
        agent = get_agent_graph("deep")
    except Exception as exc:  # the deep extra is optional
        pytest.skip(f"deep graph not importable: {exc}")
    system = agent.prompts["system"]

    out = sandbox_runtime.system_prompt(system)

    assert "Amazon Linux" not in out
    assert "## Sandbox system" not in out, "a prompt line changed; update _CODE_INTERPRETER_LINES"


# -- eve-sandboxd apt helper (image code, imported without running it) ---------


def _sandboxd_module() -> Any:
    spec = importlib.util.spec_from_file_location("eve_sandboxd_under_test", SANDBOXD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["cowsay", "gdal-bin", "g++", "libstdc++6", "python3.13", "r"])
def test_the_apt_helper_accepts_package_names(name):
    assert _sandboxd_module().PKG.match(name)


@pytest.mark.parametrize(
    "name",
    ["-o", "--reinstall", "foo;id", "foo/bar", "foo=1.0", "foo:arm64", "./x.deb", "Foo", "python3-", "x-"],
)
def test_the_apt_helper_refuses_options_paths_and_removals(name):
    # `apt-get install python3-` removes python3: a trailing hyphen is a removal.
    assert not _sandboxd_module().PKG.match(name)


class _GoneCaller:
    """A socket writer whose reader left after the first line."""

    def __init__(self) -> None:
        self.lines: list[bytes] = []

    def write(self, data: bytes) -> None:
        if self.lines:
            raise BrokenPipeError(32, "Broken pipe")
        self.lines.append(data)


def test_the_apt_helper_lets_apt_finish_when_the_caller_leaves(tmp_path, monkeypatch):
    sandboxd = _sandboxd_module()
    marker = tmp_path / "finished"
    script = (
        "import sys\n"
        "for i in range(5000): print('Setting up package', i, flush=True)\n"
        f"open({str(marker)!r}, 'w').write('ok')\n"
    )
    real_popen = subprocess.Popen
    started: list[Any] = []

    def fake_popen(_argv: Any, **kwargs: Any) -> Any:
        kwargs.pop("env", None)
        proc = real_popen([sys.executable, "-c", script], **kwargs)
        started.append(proc)
        return proc

    monkeypatch.setattr(sandboxd.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sandboxd.socket, "SO_PEERCRED", 17, raising=False)
    handler = object.__new__(sandboxd.AptHandler)
    handler.request = type(
        "Peer", (), {"getsockopt": lambda *_a: struct.pack("3i", 1, sandboxd.UID, sandboxd.UID)}
    )()
    handler.rfile = io.BytesIO(b'["cowsay"]\n')
    handler.wfile = _GoneCaller()

    handler.handle()

    assert started[0].returncode == 0, "apt was cut off by a closed pipe"
    assert marker.read_text() == "ok"


def test_file_io_runs_inside_the_session_jail(monkeypatch):
    # The agent shares eve_fileio's uid and sees every process: on the main
    # network that process could be taken over to reach the metadata service.
    sandboxd = _sandboxd_module()
    argv: list[Any] = []
    monkeypatch.setattr(sandboxd, "jail_pid", lambda: 4242)
    monkeypatch.setattr(sandboxd.subprocess, "Popen", lambda args, **_kw: argv.append(args))

    sandboxd.fileio("read")

    jail = ["nsenter", "-t", "4242", "--user", "--net", "--preserve-credentials", "--"]
    assert argv[0][:4] == ["runuser", "-u", "sandbox", "--"]
    assert argv[0][4:11] == jail
    assert argv[0][11:] == ["/usr/bin/python3", "-I", sandboxd.FILEIO, "read"]


@pytest.mark.parametrize(
    ("ip", "allowed"),
    [
        ("93.184.215.14", True),
        ("2606:2800:21f:cb07:6820:80da:af6b:8b2c", True),
        ("64:ff9b::5db8:d70e", True),  # NAT64 of a public address
        ("169.254.169.254", False),
        ("fd00:ec2::254", False),
        ("10.0.0.1", False),
        ("::ffff:169.254.169.254", False),
        ("64:ff9b::a9fe:a9fe", False),  # NAT64 of the metadata service
        ("::a9fe:a9fe", False),  # IPv4-compatible form of it
        ("64:ff9b::a00:1", False),
    ],
)
def test_the_egress_proxy_refuses_addresses_that_hide_a_private_ipv4(ip, allowed):
    spec = importlib.util.spec_from_file_location("eve_proxy_under_test", FILEIO.with_name("eve_proxy.py"))
    proxy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proxy)

    assert proxy.public(ip) is allowed
