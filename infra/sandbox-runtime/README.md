# Sandbox on AgentCore Runtime

`SANDBOX_PROVIDER=agentcore-runtime` runs the deep agent's code in an AgentCore Runtime session instead of a Code Interpreter session. The runtime boots one microVM per session from the image in this folder. The image already holds GDAL, and a Python environment with the common geospatial packages, and the agent can add Ubuntu packages with `sudo apt-get install`.

The image's PID 1 is `eve-sandboxd`. The backend talks only to it, with `InvokeAgentRuntime`, and ends the session with `StopRuntimeSession`. `eve-sandboxd` runs every command as user `sandbox` in a jail: a user and network namespace whose only way out is an egress proxy that refuses non-public addresses. So the agent's code cannot reach the metadata service and the runtime role's keys. `sudo apt-get install` goes through a root helper that accepts package names only. Files move in batches of raw bytes (`write_batch`, `read_batch`), and large files can go straight between the sandbox and presigned S3 URLs (`fetch`, `push`). Design and measurements: [jail/PLAN.md](jail/PLAN.md).

| File | What it is |
|---|---|
| `Dockerfile` | The sandbox image (Ubuntu 26.04, linux/arm64) |
| `requirements.txt` | Python packages in `/opt/venv` |
| `sandboxd/eve_sandboxd.py` | PID 1: `/ping`, and the `exec`, `write_batch`, `read_batch`, `fetch`, `push`, `mark` and `token` operations on `/invocations`. Starts the jail, the proxy and the apt helper |
| `sandboxd/eve_fileio.py` | File reads and writes, run as user `sandbox` inside the jail, with `O_NOFOLLOW` |
| `sandboxd/eve_proxy.py` | Egress proxy (user `eveproxy`): public addresses only |
| `sandboxd/eve_forwarder.py` | Inside the jail: `127.0.0.1:3128` to the proxy's unix socket |
| `sandboxd/jailbin/` | `sudo`, `apt`, `apt-get` stand-ins and `eve-apt-install` |
| `iam/execution-role-trust.json` | Trust policy of the runtime's execution role |
| `iam/execution-role-policy.json` | Execution role permissions: pull the image, write logs. Nothing else |
| `iam/backend-policy.json` | What the backend's own role needs: `InvokeAgentRuntime` and `StopRuntimeSession` on this runtime |
| `smoke_test.py` | Checks a deployed runtime: jail user, keys out of reach, apt, tools, files, internet, cold start |

## Deploy to dev

Replace `<ACCOUNT_ID>`, `<REGION>` and `<RUNTIME_ARN>` in the commands and in the `iam/*.json` files.

1. Create the image repository.

   ```bash
   aws ecr create-repository --repository-name eve-sandbox-runtime --region <REGION>
   ```

2. Build for arm64 and push. Run from this folder.

   ```bash
   aws ecr get-login-password --region <REGION> \
     | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.<REGION>.amazonaws.com
   docker buildx build --platform linux/arm64 \
     -t <ACCOUNT_ID>.dkr.ecr.<REGION>.amazonaws.com/eve-sandbox-runtime:v1 --push .
   ```

3. Create the execution role.

   ```bash
   aws iam create-role --role-name eve-sandbox-runtime \
     --assume-role-policy-document file://iam/execution-role-trust.json
   aws iam put-role-policy --role-name eve-sandbox-runtime --policy-name sandbox \
     --policy-document file://iam/execution-role-policy.json
   ```

   Code the model writes runs with this role's credentials. Give it nothing beyond the image pull and the logs.

4. Create the runtime. `maxLifetime` must match `SANDBOX_RUNTIME_MAX_LIFETIME_S`.

   ```bash
   aws bedrock-agentcore-control create-agent-runtime --region <REGION> \
     --agent-runtime-name eve_sandbox \
     --agent-runtime-artifact '{"containerConfiguration":{"containerUri":"<ACCOUNT_ID>.dkr.ecr.<REGION>.amazonaws.com/eve-sandbox-runtime:v1"}}' \
     --role-arn arn:aws:iam::<ACCOUNT_ID>:role/eve-sandbox-runtime \
     --network-configuration '{"networkMode":"PUBLIC"}' \
     --protocol-configuration '{"serverProtocol":"HTTP"}' \
     --lifecycle-configuration '{"idleRuntimeSessionTimeout":900,"maxLifetime":28800}'
   ```

   The answer holds `agentRuntimeArn`. Wait until `get-agent-runtime` shows `READY`.

5. Let the backend's role call it: attach `iam/backend-policy.json` to the ECS task role on dev, and to your own SSO role for a local run.

6. Check it.

   ```bash
   AWS_PROFILE=esa-eve-dev python smoke_test.py <RUNTIME_ARN>
   ```

7. Point the backend at it.

   ```bash
   SANDBOX_PROVIDER=agentcore-runtime
   SANDBOX_RUNTIME_ARN=<RUNTIME_ARN>
   ```

A new image version is a new tag, pushed, then `update-agent-runtime` with the new `containerUri`.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `SANDBOX_RUNTIME_ARN` | required | The agent runtime ARN |
| `SANDBOX_RUNTIME_REGION` | the ARN's region | Data plane region |
| `SANDBOX_RUNTIME_QUALIFIER` | `DEFAULT` | Runtime endpoint |
| `SANDBOX_RUNTIME_MAX_LIFETIME_S` | 28800 | The runtime's `maxLifetime`. A session is replaced before it can run out during a turn |
| `SANDBOX_COMMAND_TIMEOUT_S` | 240 | Longest command, maximum 270, as for the Code Interpreter |

## Run a local backend on the runtime

A backend on your laptop can use the runtime with your SSO session (`aws sso login --profile esa-eve-dev`, and `AWS_PROFILE=esa-eve-dev` in `.env`). Set the provider in the process environment, and keep `.env` from overriding it:

```sh
LOAD_DOTENV_OVERRIDE=false MONGO_HOST=localhost REDIS_URL=redis://127.0.0.1:6379/0 \
S3_ENDPOINT_URL=http://127.0.0.1:9000 S3_BUCKET_NAME=eve-x-artifacts-local \
MCP_PROXY_INTERNAL_BASE_URL=http://127.0.0.1:8001 \
SANDBOX_PROVIDER=agentcore-runtime \
SANDBOX_RUNTIME_ARN=<RUNTIME_ARN> \
.venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8001 --reload --timeout-graceful-shutdown 5
```

`--timeout-graceful-shutdown 5` keeps a reload from waiting for an open chat stream. Without it the API stops answering until the running turn ends.

Or put the two `SANDBOX_*` values in `.env`. A backend from a branch without this provider then fails every sandbox turn, so do that only when every backend that reads that `.env` has it.

Conversations that already hold a sandbox from another provider get a new runtime sandbox on their next turn. The workspace comes back from S3.

## Limits

- Each command is a new bash process in the same jail. Files and background processes carry over; shell state does not.
- Only HTTP and HTTPS leave the jail, through the proxy (`HTTPS_PROXY` is set). DNS lookups in the agent's own code, `ssh` and raw sockets fail. `/dev/net/tun` does not exist in the microVM, so a transparent network is not possible.
- A stopped session (idle timeout, `maxLifetime`, health check) comes back on the next call as a new, empty microVM. At start the backend writes a random token through `eve-sandboxd` to `/var/lib/eve-sandbox/token` (only root can write there) and compares it on attach. A missing or different token is a lost sandbox: the backend stops the new microVM and restores the workspace from S3. A value held in memory would not work: microVMs are restored from snapshots, so the kernel `boot_id` and anything `eve-sandboxd` drew at start repeat across microVMs.
- botocore applies `connect_timeout` while it sends a request body, so a short value cuts large uploads. The backend uses 120 s.
- Anything the agent installs at run time is gone with the microVM.
- The execution role's keys are still served at `169.254.169.254` inside the microVM. The jail keeps the agent's code away from them, but a kernel bug that escapes a user namespace would reopen the path. Keep the role limited to pulling the image, and never give it data access.
