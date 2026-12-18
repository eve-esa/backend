"""File reads and writes for eve-sandboxd. Always runs as user sandbox.

eve-sandboxd (root) starts this with runuser, so every open happens with the
sandbox user's rights: it can only touch what the agent itself can touch.

  eve_fileio.py write   stdin:  one frame per file, then EOF
                        stdout: JSON list [{"path", "error", "sha256"}]
  eve_fileio.py read    stdin:  JSON list of paths
                        stdout: one frame per path

A frame is one JSON line {"path", "size", "error"} followed by exactly
"size" raw bytes (0 when "error" is set).
"""
import errno
import hashlib
import json
import os
import stat
import sys

CHUNK = 1 << 20


def _error(exc):
    if isinstance(exc, FileNotFoundError):
        return "file_not_found"
    if isinstance(exc, IsADirectoryError):
        return "is_directory"
    if isinstance(exc, PermissionError):
        return "permission_denied"
    if isinstance(exc, OSError) and exc.errno == errno.ELOOP:
        return "invalid_path"  # last component is a symlink: refused
    if isinstance(exc, OSError) and exc.errno == errno.ENXIO:
        return "invalid_path"  # a FIFO with no reader
    if isinstance(exc, ValueError):
        return "invalid_path"
    return "permission_denied"


def _check(path):
    if not isinstance(path, str) or not os.path.isabs(path) or "\0" in path:
        raise ValueError(path)


def write():
    src = sys.stdin.buffer
    results = []
    while True:
        line = src.readline()
        if not line:
            break
        head = json.loads(line)
        path, size = head.get("path"), int(head.get("size") or 0)
        fh, err, digest = None, None, hashlib.sha256()
        try:
            _check(path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # O_NONBLOCK: a FIFO the agent left at this path would block open() forever.
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                raise ValueError(path)  # fifo, device, socket
            os.set_blocking(fd, True)
            fh = os.fdopen(fd, "wb")
        except Exception as exc:  # keep reading so the next frame stays aligned
            err = _error(exc)
        left = size
        while left:
            chunk = src.read(min(CHUNK, left))
            if not chunk:
                err = err or "short_body"
                break
            left -= len(chunk)
            digest.update(chunk)
            if fh is not None:
                fh.write(chunk)
        if fh is not None:
            fh.close()
        results.append({"path": path, "error": err, "sha256": None if err else digest.hexdigest()})
    sys.stdout.write(json.dumps(results))


def read():
    paths = json.loads(sys.stdin.buffer.read() or b"[]")
    out = sys.stdout.buffer
    for path in paths:
        fd = None
        try:
            _check(path)
            # O_NONBLOCK: a FIFO at this path would block open() until a writer came.
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            info = os.fstat(fd)
            if stat.S_ISDIR(info.st_mode):
                raise IsADirectoryError(path)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(path)  # fifo, device, socket
            os.set_blocking(fd, True)
        except Exception as exc:
            if fd is not None:
                os.close(fd)
            out.write(json.dumps({"path": path, "size": 0, "error": _error(exc)}).encode() + b"\n")
            continue
        size = info.st_size
        out.write(json.dumps({"path": path, "size": size, "error": None}).encode() + b"\n")
        left = size
        with os.fdopen(fd, "rb") as fh:
            while left:
                chunk = fh.read(min(CHUNK, left))
                if not chunk:
                    break
                out.write(chunk)
                left -= len(chunk)
        if left:  # file shrank while reading: pad so the frame stays aligned
            out.write(b"\0" * left)
            out.write(json.dumps({"path": path, "size": 0, "error": "changed_while_reading"}).encode() + b"\n")
    out.flush()


if __name__ == "__main__":
    {"write": write, "read": read}[sys.argv[1]]()
