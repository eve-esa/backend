"""Check a deployed sandbox runtime: jail, apt, tools, files, cold start, stop.

    AWS_PROFILE=esa-eve-dev python infra/sandbox-runtime/smoke_test.py <runtime-arn>

Starts one session, sends eve-sandboxd a few commands and a file round trip,
prints each result and how long the first call took (that includes booting the
microVM), then stops the session. Uses only boto3, so it runs without the
backend's settings.
"""

import io
import json
import os
import sys
import time
import uuid

import boto3
from botocore.config import Config

# (name, command, expected exit code)
CHECKS = [
    ("user is sandbox, not root", "id -un && test \"$(id -un)\" = sandbox", 0),
    ("os", ". /etc/os-release && echo $PRETTY_NAME && uname -m", 0),
    ("only loopback in the jail", "ip -4 -o addr | awk '{print $2}' | sort -u | tr '\\n' ' ' && test \"$(ip -4 -o addr | wc -l)\" = 1", 0),
    ("role keys out of reach", "curl -s -m 5 -o /dev/null -w '%{http_code}' -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60'; echo; curl -s -m 5 --noproxy '*' http://169.254.169.254/ >/dev/null", 7),
    ("sudo apt-get install", "sudo apt-get install -y cowsay > /tmp/apt.log 2>&1; echo exit=$?; /usr/games/cowsay apt works", 0),
    ("apt option injection refused", "sudo apt-get install -y -o APT::Update::Pre-Invoke::=id cowsay 2>&1 | tail -1; eve-apt-install 'x;id'", 2),
    ("gdal", "gdalinfo --version", 0),
    ("python", "python3 -c 'import rasterio, geopandas, xarray; print(rasterio.__gdal_version__)'", 0),
    ("pip install into the venv", "pip install -q --no-cache-dir tqdm > /tmp/pip.log 2>&1; python3 -c 'import tqdm; print(tqdm.__version__)'", 0),
    ("workspace tools", "ps -eo pid,args | head -3 && find / -maxdepth 1 -printf '%f\\n' | head -3", 0),
    ("internet through the proxy", "curl -s -o /dev/null -w '%{http_code}' https://pypi.org/simple/", 0),
]


class Sandboxd:
    def __init__(self, client, arn: str, session_id: str):
        self.client, self.arn, self.session_id = client, arn, session_id

    def _invoke(self, payload: bytes, content_type: str) -> bytes:
        response = self.client.invoke_agent_runtime(
            agentRuntimeArn=self.arn,
            runtimeSessionId=self.session_id,
            qualifier="DEFAULT",
            contentType=content_type,
            payload=payload,
        )
        return response["response"].read()

    def op(self, **request) -> dict:
        return json.loads(self._invoke(json.dumps(request).encode(), "application/json"))

    def write(self, files: dict) -> list:
        body = io.BytesIO(b'{"op":"write_batch"}\n')
        body.seek(0, 2)
        for path, data in files.items():
            body.write(json.dumps({"path": path, "size": len(data)}).encode() + b"\n" + data)
        return json.loads(self._invoke(body.getvalue(), "application/octet-stream"))["results"]

    def read(self, paths: list) -> dict:
        stream = io.BytesIO(self._invoke(json.dumps({"op": "read_batch", "paths": paths}).encode(), "application/json"))
        out = {}
        while line := stream.readline():
            head = json.loads(line)
            out[head["path"]] = (head.get("error"), stream.read(head["size"]))
        return out


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    arn = sys.argv[1]
    client = boto3.client(
        "bedrock-agentcore",
        region_name=arn.split(":")[3],
        config=Config(read_timeout=300, connect_timeout=120, retries={"total_max_attempts": 5, "mode": "standard"}),
    )
    box = Sandboxd(client, arn, f"eve-smoke-{uuid.uuid4()}")
    failed = 0
    try:
        started = time.monotonic()
        token = box.op(op="token")["token"]
        print(f"cold start + first call: {time.monotonic() - started:.1f}s (token {token!r}, empty until marked)")
        for name, command, want in CHECKS:
            started = time.monotonic()
            reply = box.op(op="exec", command=command, timeout=240)
            ok = reply.get("exit_code") == want
            failed += not ok
            print(f"\n[{'ok' if ok else 'FAIL'}] {name} ({time.monotonic() - started:.1f}s, exit {reply.get('exit_code')}, want {want})")
            print(str(reply.get("output", ""))[-1500:].strip())

        data = os.urandom(3 * 1024 * 1024)
        started = time.monotonic()
        written = box.write({"/workspace/smoke.bin": data, "/etc/smoke": b"x"})
        got = box.read(["/workspace/smoke.bin", "/etc/shadow"])
        ok = (
            [w["error"] for w in written] == [None, "permission_denied"]
            and got["/workspace/smoke.bin"] == (None, data)
            and got["/etc/shadow"][0] == "permission_denied"
        )
        failed += not ok
        print(f"\n[{'ok' if ok else 'FAIL'}] files: 3 MB round trip, /etc and /etc/shadow refused ({time.monotonic() - started:.1f}s)")
    finally:
        client.stop_runtime_session(agentRuntimeArn=arn, runtimeSessionId=box.session_id, qualifier="DEFAULT")
        print(f"\nstopped session {box.session_id}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
