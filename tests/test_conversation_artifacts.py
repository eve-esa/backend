"""A new sandbox is filled from the conversation artifacts prefix."""

import pytest

from src.services.mcp.conversation_artifacts import (
    copy_within_budget,
    restore_artifacts,
    sandbox_paths_present,
)


class _Body:
    def __init__(self, data: bytes):
        self.data = data

    def read(self):
        return self.data

    def close(self):
        return None


class _Store:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects

    def list_key_records(self, prefix, max_keys):
        records = [
            {"key": key, "size": len(body)}
            for key, body in self.objects.items()
            if key.startswith(prefix)
        ]
        return records[:max_keys], False

    async def get_object(self, key):
        self.fetched = getattr(self, "fetched", []) + [key]
        return {"Body": _Body(self.objects[key])}

    async def object_size(self, key):
        return len(self.objects.get(key, b""))


# The session cwd ``pwd`` answers in an AgentCore Code Interpreter.
AGENTCORE_CWD = "/opt/amazon/genesis1p-tools/var"


class _Sandbox:
    """A sandbox whose glob answers the path as written, like OpenSandbox."""

    cwd = ""

    def __init__(self, present: tuple[str, ...] = (), refuse: tuple[str, ...] = ()):
        self.files: list[tuple[str, bytes]] = []
        self.present = list(present)
        self.refuse = set(refuse)

    def upload_files(self, files):
        responses = []
        for path, data in files:
            if path in self.refuse:
                responses.append({"path": path, "error": "permission_denied"})
            else:
                self.files.append((path, data))
                responses.append({})
        return responses

    def glob(self, pattern, path=None):
        from types import SimpleNamespace

        paths = self.present + [p for p, _ in self.files]
        return SimpleNamespace(
            matches=[{"path": f"{self.cwd}{p}", "is_dir": False} for p in paths]
        )


class _AgentCoreSandbox(_Sandbox):
    """AgentCore resolves ``/artifacts`` under the session cwd and globs answer
    absolute paths there (langchain_agentcore_codeinterpreter ``glob`` plus
    deepagents ``_absolutize_glob_path``)."""

    cwd = AGENTCORE_CWD

    async def aglob(self, pattern, path=None):
        return self.glob(pattern, path)


@pytest.mark.no_db
@pytest.mark.asyncio
async def test_restore_uploads_the_conversation_prefix(monkeypatch):
    key = "users/u1/conversations/c1/artifacts/abc/report.txt"
    store = _Store({key: b"report\n"})
    monkeypatch.setattr(
        "src.services.mcp.conversation_artifacts.storage_service", store
    )
    sandbox = _Sandbox()

    await restore_artifacts(sandbox, "u1", "c1")

    assert sandbox.files == [("/artifacts/abc/report.txt", b"report\n")]


@pytest.mark.no_db
@pytest.mark.asyncio
@pytest.mark.parametrize("sandbox_type", [_Sandbox, _AgentCoreSandbox])
async def test_present_paths_are_the_paths_the_model_reads(sandbox_type):
    sandbox = sandbox_type(present=("/artifacts/abc/report.md", "/artifacts/def/b.md"))

    assert await sandbox_paths_present(sandbox) == {
        "/artifacts/abc/report.md",
        "/artifacts/def/b.md",
    }


@pytest.mark.no_db
@pytest.mark.asyncio
async def test_a_refused_upload_is_not_recorded_as_copied(monkeypatch):
    ok = "users/u1/conversations/c1/uploads/d1/document.md"
    refused = "users/u1/conversations/c1/uploads/d2/document.md"
    monkeypatch.setattr(
        "src.services.mcp.conversation_artifacts.storage_service",
        _Store({ok: b"# A", refused: b"# B"}),
    )
    sandbox = _AgentCoreSandbox(refuse=("/artifacts/d2/b.md",))
    copied: list[str] = []

    await copy_within_budget(
        sandbox, [("/artifacts/d1/a.md", ok), ("/artifacts/d2/b.md", refused)], 1000, copied
    )

    assert copied == ["/artifacts/d1/a.md"]
