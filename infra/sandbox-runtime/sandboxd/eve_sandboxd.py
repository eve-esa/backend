"""eve-sandboxd: PID 1 of the sandbox image and the only thing the backend talks to.

The backend calls InvokeAgentRuntime; AgentCore forwards the body to POST /invocations here.
GET /ping answers the runtime's health check.

POST /invocations with JSON:
  {"op": "exec", "command": str, "timeout": int}  -> {"output", "exit_code", "timed_out", "truncated", "ms"}
  {"op": "mark", "token": str}                      -> {"token"}  writes the backend's token
  {"op": "token"}                                   -> {"token"}  "" on a microVM never marked
  {"op": "read_batch", "paths": [str]}              -> application/octet-stream: one frame per path
  {"op": "fetch", "items": [{"url", "path", "max_bytes"?}]}  -> {"results": [{"path", "size", "sha256", "error"}]}
  {"op": "push", "items": [{"path", "url", "size"}]}         -> {"results": [{"path", "size", "sha256", "error"}]}
POST /invocations with Content-Type application/octet-stream:
  one JSON line {"op": "write_batch"}, then one frame per file   -> {"results": [{"path", "error", "sha256"}]}
A frame is one JSON line {"path", "size", "error"} then exactly "size" raw bytes: no base64.
fetch and push move bytes between the sandbox and a presigned S3 URL. The URL stays in this
process: it is never in a command line, a log line or a file the sandbox user can read.
Every exec, read and write runs as user sandbox. Exec runs inside the session jail: a user and
network namespace with only lo. Its traffic leaves through the forwarder (127.0.0.1:3128) and the
egress proxy, which refuses non-public addresses, so the jail cannot reach the metadata service and
the runtime role's keys. Package installs go through the apt helper (root, package names only).
See jail/PLAN.md.
"""
import hashlib
import http.client
import ipaddress
import json
import os
import re
import signal
import socket
import socketserver
import struct
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USER = "sandbox"
UID = 1001
# AgentCore restores microVMs from snapshots taken after this process started,
# so anything held in memory (a random value, the kernel boot_id) repeats across
# microVMs. A file does not: a replaced microVM starts with an empty disk. The
# backend writes its own random token here at start and reads it on attach. Only
# root can write the directory, so the agent cannot fake or remove it.
TOKEN_DIR = "/var/lib/eve-sandbox"
TOKEN_PATH = f"{TOKEN_DIR}/token"
TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")
OUTPUT_CAP = 2 * 1024 * 1024
JAIL_ENV = {
    "PATH": "/opt/eve/jailbin:/opt/venv/bin:/usr/local/bin:/usr/bin:/bin:/usr/games",
    "HOME": "/home/sandbox", "USER": USER, "LOGNAME": USER, "LANG": "C.UTF-8", "SHELL": "/bin/bash",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    **{k: "http://127.0.0.1:3128" for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")},
    "no_proxy": "localhost,127.0.0.1", "NO_PROXY": "localhost,127.0.0.1",
}
# A Debian package name. Not ending in "-": `apt-get install foo-` removes foo.
PKG = re.compile(r"^[a-z0-9](?:[a-z0-9.+-]{0,98}[a-z0-9.+])?$")
_jail_lock = threading.Lock()
_apt_lock = threading.Lock()
_jail_pid = None


def log(msg):
    print(f"sandboxd {msg}", flush=True)


# ---------------------------------------------------------------- jail
def _find_forwarder():
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                args = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")
            except OSError:
                continue
            if len(args) > 1 and args[0].endswith(b"python3") and args[1] == b"/opt/eve/eve_forwarder.py":
                return int(p)
    return None


def jail_pid():
    """PID of the process holding the session jail (the forwarder). Start it when missing."""
    global _jail_pid
    with _jail_lock:
        if _jail_pid and os.path.exists(f"/proc/{_jail_pid}"):
            return _jail_pid
        for mapping in (["--map-current-user", "--keep-caps"], ["--map-root-user"]):
            subprocess.Popen(
                ["runuser", "-u", USER, "--", "unshare", "--user", *mapping, "--net", "/bin/bash", "-c",
                 "ip link set lo up && exec setpriv --inh-caps=-all --ambient-caps=-all /usr/bin/python3 /opt/eve/eve_forwarder.py"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=open("/run/eve/jail.err", "ab"),
                start_new_session=True)
            for _ in range(60):
                pid = _find_forwarder()
                if pid:
                    _jail_pid = pid
                    log(f"jail pid={pid} mapping={mapping[0]}")
                    return pid
                time.sleep(0.05)
        raise RuntimeError("jail did not start")


def run_in_jail(command, timeout):
    pid = jail_pid()
    argv = ["runuser", "-u", USER, "--", "nsenter", "-t", str(pid), "--user", "--net", "--preserve-credentials",
            "--", "/usr/bin/env", "-i", *[f"{k}={v}" for k, v in JAIL_ENV.items()],
            "/bin/bash", "-c", f"cd /workspace 2>/dev/null || cd ~; {command}"]
    start = time.time()
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True)
    chunks, size, truncated = [], 0, False
    done = threading.Event()

    def reader():
        nonlocal size, truncated
        fd = proc.stdout.fileno()
        while True:
            try:
                data = os.read(fd, 65536)
            except OSError:
                break
            if not data:
                break
            if size < OUTPUT_CAP:
                keep = data[: OUTPUT_CAP - size]
                chunks.append(keep)
                size += len(keep)
                truncated = truncated or len(keep) < len(data)
            else:
                truncated = True
        done.set()

    threading.Thread(target=reader, daemon=True).start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    # A background job may keep the pipe open: stop reading shortly after the command ends.
    done.wait(0.5)
    out = b"".join(chunks).decode(errors="replace")
    if truncated:
        out += f"\n[output cut at {OUTPUT_CAP} bytes]"
    return {"output": out, "exit_code": 124 if timed_out else proc.returncode, "timed_out": timed_out,
            "truncated": truncated, "ms": int((time.time() - start) * 1000)}




FILEIO = "/opt/eve/eve_fileio.py"
CHUNK = 1 << 20


def fileio(mode):
    """eve_fileio.py as user sandbox, inside the session jail. Its argv holds only the mode.

    The jail has no PID namespace, so the agent's code sees every process. On
    the main network a process of user sandbox (same uid as the agent) could be
    taken over with ptrace or /proc/<pid>/mem where the kernel allows it, and
    reach the metadata service. In the jail it has no more reach than the agent.
    """
    pid = jail_pid()
    return subprocess.Popen(["runuser", "-u", USER, "--", "nsenter", "-t", str(pid), "--user", "--net",
                             "--preserve-credentials", "--", "/usr/bin/python3", "-I", FILEIO, mode],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def frame(path, size, error=None):
    return json.dumps({"path": path, "size": size, "error": error}).encode() + b"\n"


def read_frames(stream):
    """Yield (head, reader) for each frame; reader(n) reads up to n of the frame's bytes."""
    while True:
        line = stream.readline()
        if not line:
            return
        head = json.loads(line)
        left = [int(head.get("size") or 0)]

        def reader(n, left=left):
            if not left[0]:
                return b""
            data = stream.read(min(n, left[0]))
            left[0] -= len(data)
            return data

        yield head, reader
        while reader(CHUNK):  # drain what the caller did not read
            pass


# S3 endpoints only: bucket.s3.<region>.amazonaws.com, s3.<region>.amazonaws.com,
# bucket.s3.amazonaws.com, s3-accelerate and dualstack forms. Other AWS hosts
# (EC2 public names included) are refused.
_S3_HOST = re.compile(r"^(?:[a-z0-9][a-z0-9.-]{0,62}\.)?s3(?:[.-][a-z0-9-]+){0,3}\.amazonaws\.com$")


def s3_target(url):
    """(host, path?query) of a presigned S3 URL. Anything else is refused.

    The URL comes from the backend (only it can call eve-sandboxd), but this
    process runs as root on the network that reaches the metadata service, so
    the host must be an S3 endpoint and resolve to public addresses only.
    """
    u = urllib.parse.urlsplit(str(url))
    host = (u.hostname or "").lower()
    if u.scheme != "https" or not _S3_HOST.match(host) or u.port not in (None, 443) or u.username or u.password:
        raise ValueError("not an https S3 URL")
    addrs = {info[4][0] for info in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)}
    if not addrs or not all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addrs):
        raise ValueError("S3 host does not resolve to public addresses")
    return host, (u.path or "/") + ("?" + u.query if u.query else "")


def write_batch(body, length):
    """Stream the request frames into eve_fileio write. Nothing is held in memory."""
    proc = fileio("write")
    left = length
    while left:
        chunk = body.read(min(CHUNK, left))
        if not chunk:
            break
        left -= len(chunk)
        proc.stdin.write(chunk)
    proc.stdin.close()
    out = proc.stdout.read()
    proc.wait()
    return {"results": json.loads(out or b"[]")}


def read_batch(paths):
    proc = fileio("read")
    out, _ = proc.communicate(json.dumps([str(p) for p in paths]).encode())
    return out


def fetch(items):
    """GET each URL in this process and stream it into eve_fileio write."""
    results, proc = {}, fileio("write")
    try:
        for i, item in enumerate(items):
            path = str(item.get("path"))
            try:
                host, target = s3_target(item.get("url"))
                conn = http.client.HTTPSConnection(host, timeout=60)
                conn.request("GET", target)
                resp = conn.getresponse()
                if resp.status != 200:
                    resp.read(4096)
                    raise RuntimeError(f"s3_status_{resp.status}")
                size = int(resp.getheader("Content-Length") or -1)
                if size < 0:
                    raise RuntimeError("no_content_length")
                cap = item.get("max_bytes")
                if cap is not None and size > int(cap):
                    raise RuntimeError("too_large")
            except Exception as exc:
                results[i] = {"path": path, "size": None, "sha256": None,
                              "error": str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__}
                continue
            proc.stdin.write(frame(path, size))
            left = size
            while left:
                chunk = resp.read(min(CHUNK, left))
                if not chunk:
                    break  # eve_fileio reports short_body
                left -= len(chunk)
                proc.stdin.write(chunk)
            conn.close()
            results[i] = {"path": path, "size": size}
    finally:
        proc.stdin.close()
        written = json.loads(proc.stdout.read() or b"[]")
        proc.wait()
    done = iter(written)
    out = []
    for i in range(len(items)):
        r = results[i]
        if "error" not in r:
            w = next(done, {"error": "lost"})
            r.update(error=w.get("error"), sha256=w.get("sha256"))
        out.append(r)
    return {"results": out}


def push(items):
    """Read each file through eve_fileio read and PUT it to its URL from this process."""
    proc = fileio("read")
    proc.stdin.write(json.dumps([str(it.get("path")) for it in items]).encode())
    proc.stdin.close()
    out, frames = [], read_frames(proc.stdout)
    for item in items:
        path = str(item.get("path"))
        head, reader = next(frames, ({"error": "lost", "size": 0}, lambda n: b""))
        while head.get("error") == "changed_while_reading" and out and head.get("path") == out[-1]["path"]:
            out[-1].update(error="changed_while_reading", sha256=None)  # S3 got a padded copy: caller retries
            head, reader = next(frames, ({"error": "lost", "size": 0}, lambda n: b""))
        size = int(head.get("size") or 0)
        result = {"path": path, "size": size, "sha256": None, "error": head.get("error")}
        if result["error"] is None and item.get("size") is not None and int(item["size"]) != size:
            result["error"] = "size_changed"  # the URL is signed for the listed size
        if result["error"] is None:
            try:
                host, target = s3_target(item.get("url"))
                digest = hashlib.sha256()
                conn = http.client.HTTPSConnection(host, timeout=60)
                conn.putrequest("PUT", target, skip_accept_encoding=True)
                conn.putheader("Content-Length", str(size))
                conn.endheaders()
                while True:
                    chunk = reader(CHUNK)
                    if not chunk:
                        break
                    digest.update(chunk)
                    conn.send(chunk)
                resp = conn.getresponse()
                body = resp.read(4096)
                conn.close()
                if resp.status != 200:
                    code = re.search(rb"<Code>([A-Za-z]+)</Code>", body)
                    raise RuntimeError(f"s3_status_{resp.status}" + (f"_{code.group(1).decode()}" if code else ""))
                result["sha256"] = digest.hexdigest()
            except Exception as exc:
                result["error"] = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
        out.append(result)
    for _head, _reader in frames:  # drain a trailing changed_while_reading frame
        pass
    proc.wait()
    return {"results": out}


# ----------------------------------------------------------- apt helper
class AptHandler(socketserver.StreamRequestHandler):
    def handle(self):
        pid, uid, gid = struct.unpack("3i", self.request.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        try:
            pkgs = json.loads(self.rfile.readline().decode())
        except Exception:
            pkgs = None
        if uid != UID or not isinstance(pkgs, list) or not pkgs or not all(isinstance(p, str) and PKG.match(p) for p in pkgs):
            self.wfile.write(b"refused: give plain package names\nexit=2\n")
            log(f"apt refused uid={uid}")
            return
        log(f"apt uid={uid} packages={' '.join(pkgs)}")
        env = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "DEBIAN_FRONTEND": "noninteractive", "LANG": "C.UTF-8"}
        script = ('[ -n "$(ls /var/lib/apt/lists | grep -v -e lock -e partial)" ] || apt-get update -qq; '
                  'apt-get install -y -qq --no-install-recommends -- "$@"')
        with _apt_lock:
            proc = subprocess.Popen(["/bin/bash", "-c", script, "eve-apt", *pkgs], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, env=env, cwd="/")
            # The caller can go away mid-install (its command timed out). Keep reading
            # so apt and dpkg finish: a closed pipe would kill dpkg with SIGPIPE and
            # leave it half-configured, and every later install in the session fail.
            caller = True
            for line in proc.stdout:
                if caller:
                    try:
                        self.wfile.write(line)
                    except OSError:
                        caller = False
            code = proc.wait()
            if caller:
                try:
                    self.wfile.write(f"exit={code}\n".encode())
                except OSError:
                    pass


def start_apt_helper():
    path = "/run/eve/apt.sock"
    if os.path.exists(path):
        os.unlink(path)
    server = socketserver.ThreadingUnixStreamServer(path, AptHandler)
    os.chmod(path, 0o666)
    threading.Thread(target=server.serve_forever, daemon=True).start()


# ------------------------------------------------------------------ http
class Handler(BaseHTTPRequestHandler):
    def _reply(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/ping":
            self._reply(200, {"status": "Healthy"})
        else:
            self._reply(404, {})

    def _reply_bytes(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/invocations":
            return self._reply(404, {})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if (self.headers.get("Content-Type") or "").startswith("application/octet-stream"):
                line = self.rfile.readline(65536)
                head = json.loads(line)
                if head.get("op") != "write_batch":
                    return self._reply(400, {"error": "unknown op"})
                t = time.time()
                result = write_batch(self.rfile, length - len(line))
                log(f"write_batch files={len(result['results'])} bytes={length} ms={int((time.time() - t) * 1000)}")
                return self._reply(200, result)
            req = json.loads(self.rfile.read(length))
            op = req.get("op")
            if op == "read_batch":
                return self._reply_bytes(read_batch(req.get("paths") or []))
            if op in ("fetch", "push"):
                t = time.time()
                result = (fetch if op == "fetch" else push)(list(req.get("items") or []))
                log(f"{op} files={len(result['results'])} ms={int((time.time() - t) * 1000)}")  # never the URL
                return self._reply(200, result)
            if op == "exec":
                return self._reply(200, run_in_jail(str(req["command"]), max(1, min(int(req.get("timeout", 240)), 3600))))
            if op == "mark":
                token = str(req.get("token") or "")
                if not TOKEN_RE.match(token):
                    return self._reply(400, {"error": "token must be 32 hex characters"})
                os.makedirs(TOKEN_DIR, mode=0o700, exist_ok=True)
                with open(TOKEN_PATH, "w") as fh:
                    fh.write(token)
                return self._reply(200, {"token": token})
            if op == "token":
                try:
                    with open(TOKEN_PATH) as fh:
                        return self._reply(200, {"token": fh.read().strip()})
                except FileNotFoundError:
                    return self._reply(200, {"token": ""})
            return self._reply(400, {"error": "unknown op"})
        except Exception as exc:
            return self._reply(400, {"error": type(exc).__name__})

    def log_message(self, *_):
        return


def main():
    os.makedirs("/run/eve/proxy", exist_ok=True)
    os.chmod("/run/eve", 0o755)
    os.chown("/run/eve/proxy", int(subprocess.check_output(["id", "-u", "eveproxy"])), 0)
    subprocess.Popen(["runuser", "-u", "eveproxy", "--", "/usr/bin/python3", "/opt/eve/eve_proxy.py"],
                     start_new_session=True)
    start_apt_helper()
    try:
        jail_pid()
    except Exception as exc:
        log(f"jail start failed: {exc}")
    log("ready")
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()


if __name__ == "__main__":
    main()
