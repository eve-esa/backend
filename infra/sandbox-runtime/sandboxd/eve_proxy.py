"""Egress proxy for the session jail. Runs as user eveproxy. Refuses any address that is not public."""
import asyncio
import ipaddress
import os
import re
import socket

SOCK = "/run/eve/proxy/proxy.sock"
LOG = "/run/eve/proxy/proxy.log"


def log(msg):
    with open(LOG, "a") as f:
        f.write(msg + "\n")


async def resolve(host, port):
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips = sorted({i[4][0] for i in infos})
    bad = [ip for ip in ips if not ipaddress.ip_address(ip).is_global]
    return ips, bad


async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except Exception:
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass


async def handle(reader, writer):
    try:
        head = await reader.readuntil(b"\r\n\r\n")
        line, _, rest = head.partition(b"\r\n")
        method, target, version = line.decode().split(" ", 2)
        if method == "CONNECT":
            host, port = target.rsplit(":", 1)
            port, first = int(port), b""
        else:
            m = re.match(r"http://(\[[^\]]+\]|[^/:]+)(?::(\d+))?(/.*)?$", target)
            if not m:
                raise ValueError("bad target")
            host, port, path = m.group(1), int(m.group(2) or 80), m.group(3) or "/"
            first = f"{method} {path} {version}\r\n".encode() + rest
        host = host.strip("[]")
        ips, bad = await resolve(host, port)
        allowed = [ip for ip in ips if ip not in bad]
        allowed.sort(key=lambda ip: ":" in ip)  # IPv4 first
        if not allowed:
            log(f"refused host={host} ips={','.join(ips)}")
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        if bad:
            log(f"skipped non-public ips host={host} bad={','.join(bad)}")
        ur, uw = await asyncio.open_connection(allowed[0], port)
        if method == "CONNECT":
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            await writer.drain()
        else:
            uw.write(first)
            await uw.drain()
        await asyncio.gather(pipe(reader, uw), pipe(ur, writer))
    except Exception as exc:
        log(f"error {type(exc).__name__}")
        try:
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            writer.close()
        except Exception:
            pass


async def main():
    if os.path.exists(SOCK):
        os.unlink(SOCK)
    server = await asyncio.start_unix_server(handle, SOCK)
    os.chmod(SOCK, 0o666)
    log("ready")
    await server.serve_forever()


asyncio.run(main())
