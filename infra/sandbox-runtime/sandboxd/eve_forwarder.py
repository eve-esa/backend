"""Forwarder for the session jail. Lives inside the session jail: 127.0.0.1:3128 to the proxy's unix socket."""
import asyncio

SOCK = "/run/eve/proxy/proxy.sock"


async def pipe(a, b):
    try:
        while data := await a.read(65536):
            b.write(data)
            await b.drain()
    except Exception:
        pass
    finally:
        try:
            b.close()
        except Exception:
            pass


async def handle(r, w):
    try:
        ur, uw = await asyncio.open_unix_connection(SOCK)
    except Exception:
        w.close()
        return
    await asyncio.gather(pipe(r, uw), pipe(ur, w))


async def main():
    server = await asyncio.start_server(handle, "127.0.0.1", 3128)
    await server.serve_forever()


asyncio.run(main())
