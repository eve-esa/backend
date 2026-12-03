"""A new sandbox is filled from the conversation artifacts prefix."""

import pytest

from src.services.mcp.conversation_artifacts import restore_artifacts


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


class _Sandbox:
    def __init__(self, present: tuple[str, ...] = ()):
        self.files: list[tuple[str, bytes]] = []
        self.present = list(present)

    def upload_files(self, files):
        self.files.extend(files)
        return [{} for _ in files]

    def glob(self, pattern, path=None):
        from types import SimpleNamespace

        paths = self.present + [p for p, _ in self.files]
        return SimpleNamespace(matches=[{"path": p, "is_dir": False} for p in paths])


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
