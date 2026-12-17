# Plan: keep the runtime role keys away from the agent

Status: implemented. The image (`../Dockerfile`, `../sandboxd/`) and the backend provider follow this design. A prototype and then a spike image were tested in the dev account on 16–17 December 2026; their code was removed once the design moved into `sandboxd/`, and this file keeps their results.

![Sandbox jail design](sandbox_jail.png)

The source of the diagram is `sandbox_jail.py`. It needs the `diagram-generator` skill.

## Problem

The `agentcore-runtime` sandbox runs the agent's commands in an AgentCore Runtime microVM. AWS requires an execution role on every runtime, and inside the microVM the metadata service at `169.254.169.254` hands that role's keys to any process:

- IMDSv2 answers. `iam/security-credentials/` returns `execution_role` with `AccessKeyId`, `SecretAccessKey` and `Token`.
- The agent's code can read them with one `curl`. A prompt injection can tell it to send them out, because the sandbox has internet access.
- Today the role can only pull `eve-sandbox-runtime` from ECR and write to `/aws/bedrock-agentcore/runtimes/*` logs. Anything added to the role later would leak the same way.

Code Interpreter does not have this problem: neither of our interpreters has an execution role, and the credentials path answers 404.

## What the microVM allows

Measured on runtime `eve_sandbox-SxD3Ke5uCb` with image `eve-sandbox-runtime:v2`:

- Commands sent with `InvokeAgentRuntimeCommand` run as root, but with `CapEff 00000000a82425fb`: Docker's default set plus `CAP_SYS_ADMIN`, without `CAP_NET_ADMIN`. `nft` and `iptables` rules are refused.
- `NoNewPrivs: 1` on every process, PID 1 included. `sudo` and other setuid programs cannot raise privileges.
- Those commands arrive from outside the image's process tree (parent PID 0). The image cannot intercept them.
- `unshare --user --map-root-user --net` works for a normal user. The new network namespace has only `lo`.
- From inside that namespace, `nsenter --net=/proc/1/ns/net` and `/proc/1/root` are denied.

A firewall rule or a `sudo` setup alone cannot protect the keys here.

## Goal

The agent runs commands as on a normal Unix machine, as a normal user. It can install Ubuntu packages, Python packages and conda packages. It has no path to the role keys.

## Design

Every part lives in the image. The backend sends only `{command, timeout}`.

1. **`eve-sandboxd`** is the image's PID 1. It replaces `ping_server.py`, answers `/ping`, and takes commands on `/invocations`. It runs each command as user `sandbox` inside the session's jail and returns the output and exit code. File uploads and downloads also go through it. It is the same pattern as E2B's `envd`.
2. **The jail** is one user and network namespace per session, owned by user `sandbox`. Its network has only `lo`, so `169.254.169.254` has no route. `eve-sandboxd` keeps the jail alive for the whole session, so background jobs keep working.
3. **The forwarder** listens on `127.0.0.1:3128` inside the jail and passes traffic to the egress proxy through the unix socket `/run/eve/proxy.sock`. `HTTP_PROXY` and `HTTPS_PROXY` point at it.
4. **The egress proxy** runs on the main network as its own unprivileged user. It resolves each host itself and refuses any address that is not public (`ipaddress.is_global`), so the metadata service, `169.254.170.2`, `10.0.0.0/8` and loopback all get 403. It can later move to a domain allow-list.
5. **The apt helper** runs as root on the main network and listens on `/run/eve/apt.sock`. It accepts only package names matching `^[a-z0-9][a-z0-9.+-]*$` that do not end in `-` (`apt-get install foo-` removes `foo`), then runs a fixed `apt-get install -y -qq --no-install-recommends -- <pkgs>`. Packages come only from Ubuntu's signed archive. This is the PackageKit pattern from desktop Linux.
6. **Command stand-ins** for `apt`, `apt-get` and `sudo` sit first in the jail's `PATH` and send `install <pkgs>` to the apt helper, so `sudo apt-get install -y gdal-bin` works unchanged.
7. **The backend** calls `InvokeAgentRuntime` instead of `InvokeAgentRuntimeCommand`. Its IAM policy drops `InvokeAgentRuntimeCommand`, so nothing runs as root on the main network.

## Prototype results

The prototype was run in throwaway sessions. Each session was stopped afterwards.

| Test from inside the jail | Result |
|---|---|
| Metadata service through the proxy | 403 |
| Metadata service bypassing the proxy (curl, Python socket) | no route |
| `10.0.0.1`, `169.254.170.2` | 403 |
| `127.0.0.1:8080`, `[::1]` | not reachable |
| `nsenter --net=/proc/1/ns/net`, `/proc/1/root` | Permission denied |
| `https://pypi.org/simple/` | 200 |
| `pip install six` into a venv owned by `sandbox` | works |
| `eve-apt-install cowsay`, then `cowsay` | works |
| `eve-apt-install -o APT::Update::Pre-Invoke::=id`, `'foo;id'` | refused (`exit=2`) |
| `apt-get install` without the helper | `are you root?` |
| Write to the token file, `/usr/bin`, `/etc/apt/sources.list` | Permission denied |

In the prototype, the backend-side script `eve_jail.sh` built a new jail for every command. The design moves that job into `eve-sandboxd`.

## Spike results

The spike built the design as an image (`eve-sandbox-runtime:jailtest-2`) on top of image v2. It ran on a separate runtime, `eve_sandbox_jailtest`. Its test script drove it through `InvokeAgentRuntime` only; `InvokeAgentRuntimeCommand` was used just to read logs as root.

| Check | Result |
|---|---|
| First call on a new session (microVM start) | 3.0 s; the first command 2.2 s |
| Warm command, round trip from a laptop in Europe | 0.19 to 0.21 s, the same as `InvokeAgentRuntimeCommand` |
| `id` in the jail | `uid=1001(sandbox)`, `HOME=/home/sandbox`, working directory `/workspace`, network `lo` only |
| Role keys through the proxy | 403 |
| Role keys bypassing the proxy | curl exit 7, Python `Network is unreachable` |
| `nsenter --net=/proc/1/ns/net`, `/proc/1/root`, `/proc/1/environ`, `kill -0 1` | denied |
| `eve-sandboxd` port 8080 from the jail | not reachable |
| `10.0.0.1`, `169.254.170.2`, `fd00::1`, a name resolving to `127.0.0.1` | 403 |
| PyPI, CDSE catalogue, `git ls-remote` over https, `ports.ubuntu.com` | 200 or works |
| `sudo apt-get install -y cowsay jq`, then both commands | works, 9 s |
| `apt-get update` / `apt-get remove` | a note and exit 0 / refused with a message |
| `sudo apt-get install -o APT::Update::Pre-Invoke::=id foo` | the option is dropped, only `foo` reaches the helper |
| `eve-apt-install -o x`, `'foo;id'` | refused |
| `sudo id`, `sudo touch /usr/bin/zz` | `uid=1001(sandbox)`, Permission denied |
| `pip install six` in a new venv, `micromamba create -n t -c conda-forge jq` | works, 7 s and 4.7 s |
| Background job that downloads after its command ended | works (one jail per session) |
| 4 MB of output | cut at 2 MB with a note |
| `sleep 10` with a 3 s timeout | exit 124 after 3 s |
| One 200 s command | completed |
| 10 MB file write, then read back | 4.6 s and 3.3 s, identical bytes (the base64 commands took 1.8 s for 300 KB) |
| Backend write to a symlink pointing at `/etc/passwd`, write to `/etc`, read `/etc/shadow` | refused; uploads and downloads run as `sandbox` with `O_NOFOLLOW` |
| `StopRuntimeSession`, then a new call | the spike saw a new in-memory token, but later runs showed such a value repeats across microVMs (they are restored from snapshots taken after `eve-sandboxd` started). The backend now writes its own token to `/var/lib/eve-sandbox/token` (root-only); a replaced microVM has no such file |

`http://archive.ubuntu.com` answers 403 even from root without the proxy. The Ubuntu server refuses it, not the proxy. arm64 packages come from `ports.ubuntu.com`.

### Second round (17 December 2026)

Run one group at a time. A first attempt ran them in parallel and through a failing network, and gave contradictory results.

| Check | Result |
|---|---|
| Upload through `eve-sandboxd` | 30 MB file (42 MB request) in 31 s works. 70 MB was cut at exactly 60 s. Third round: that cut was the client, not AgentCore (see below). |
| Download through `eve-sandboxd` | 20 MB in 42 s and 60 MB in 204 s work |
| Idle timeout 120 s, a short command every 60 s for 6 minutes | same microVM throughout |
| No calls for 240 s | microVM replaced |
| Only a background process for 240 s | survived in this run, replaced in the first run. AWS's idle stop is approximate; a background job does not reliably keep a session. |
| One 100 s command, idle timeout 120 s | works |
| One 200 s command, idle timeout 120 s | cut at 132 s with `Runtime initialization time exceeded`; the microVM survives. With the idle timeout at 900 s, a 200 s command worked. A single call must end well before the idle timeout. EVE caps commands at 270 s and uses 900 s. |
| Update the runtime with a role that has no permissions | refused: `The execution role requires permissions for ecr:GetAuthorizationToken, ecr:BatchGetImage, and ecr:GetDownloadUrlForLayer` |
| Role with only those ECR permissions, no log rights | sessions start (3.0 s) and work |
| Same role after removing every permission | new sessions still start (2.6 s) and work. The keys are still served, but they can do nothing. |

So the role needs ECR access only when the runtime is created or updated. Whether AWS ever pulls the image again later with the role (for example on a new host) is not known. Keeping ECR pull on this one repository is the safe choice: the image holds no secrets.

### Third round: file transfer (17 December 2026)

Image `jailtest-3`. `eve-sandboxd` gained four file operations, modelled on Code Interpreter's `writeFiles`/`readFiles`:

- `write_batch`: `Content-Type: application/octet-stream`. One JSON line `{"op":"write_batch"}`, then one frame per file. A frame is a JSON line `{"path","size"}` then exactly `size` raw bytes. No base64. `InvokeAgentRuntime` sends `payload` as the raw HTTP body (up to 100,000,000 bytes).
- `read_batch`: JSON `{"op":"read_batch","paths":[...]}`. The reply is `application/octet-stream` frames, with an error per path (`file_not_found`, `is_directory`, `permission_denied`, `invalid_path`).
- `fetch`: `eve-sandboxd` downloads presigned S3 GET URLs itself and writes the files as `sandbox`.
- `push`: `eve-sandboxd` reads files as `sandbox` and uploads them to presigned S3 PUT URLs. It returns size and sha256.

Reads and writes run in `eve_fileio.py` as user `sandbox`, with `O_NOFOLLOW` and regular files only. It runs inside the jail like a command: the jail has no PID namespace, so on the main network a process with the agent's uid could be taken over with `ptrace` or `/proc/<pid>/mem` wherever Yama does not forbid it. The S3 URL stays in `eve-sandboxd`'s memory: it is never in a command line, a log line or a file. Only `https://*.amazonaws.com` URLs are accepted.

| Check | Result |
|---|---|
| `write_batch` from the laptop, 1 / 5 / 10 / 20 / 40 MB | 5.7 s / 15.1 s / 31.5 s / 70.0 s / 202.8 s, all identical on read back. About 0.2–0.3 MB/s: the laptop's upload link that day |
| `read_batch` to the laptop, 1 / 5 / 10 / 20 / 40 MB | 1.0 s / 0.7 s / 2.6 s / 5.1 s / 10.4 s, about 3.8 MB/s |
| 50 files of 4 KB in one call | write 9.1 s, read 0.9 s |
| The "60 s limit" | Not AgentCore. botocore (urllib3) applies `connect_timeout` while it sends the request body. With `connect_timeout=20` writes were cut at exactly 20.0 s; botocore's default is 60 s. With 300 s a 40 MB write took 203 s and worked. The backend must raise `connect_timeout` for uploads |
| `push` to S3, 20 / 100 / 500 MB (in region) | 1.2 s / 1.3 s / 4.9 s, up to 103 MB/s, sha256 matches |
| `fetch` from S3, 20 / 100 / 500 MB | 0.5 s / 1.3 s / 8.2 s, 41–75 MB/s, sha256 matches |
| Link visible to the agent while a 500 MB `fetch` runs | no: 3 scans of `ps` and every `/proc/*/cmdline` found only the scanning `grep` itself; no file under `/run`, `/tmp`, `/workspace`, `/home`, `/var/log` holds a signature |
| Jail reaches `eve-sandboxd` on `127.0.0.1:8080` | no (`curl` exit 7): the jail's `lo` is its own |
| `push` of `/workspace/link -> /etc/shadow`, and of `/workspace/etcdir/shadow` with `etcdir -> /etc` | `invalid_path`, `permission_denied` |
| `push` whose file is 1000 bytes, listed and signed for 999 | `size_changed` (checked before upload) |
| Same, without the listed size | S3 refuses: `403 SignatureDoesNotMatch`. A PUT URL signed with `ContentLength` only takes that exact size, so the backend's quota reservation holds |
| `fetch` of `https://example.com/x`, `http://169.254.169.254/...`, a look-alike host | refused (`ValueError`), nothing written |
| `fetch` with `max_bytes` 1000 of a 20 MB object, `fetch` into `/etc/evil` | `too_large`, `permission_denied`, nothing written |

Conclusion: use both paths. Batch calls through the backend for normal files and for the local stack (the sandbox cannot reach a laptop's MinIO). Presigned S3 `fetch`/`push` for large files on deployed environments, signed with the exact `ContentLength`.

### Same-run comparison from inside AWS (17 December 2026)

Client: a Lambda function in eu-west-1 (arm64, 3008 MB), as the backend would call. Medians of 3 runs, each path in its own session. Every copy read back identical.

| Case | Code Interpreter `writeFiles`/`readFiles` | `eve-sandboxd` `write_batch`/`read_batch` | Runtime today (base64 commands) |
|---|---|---|---|
| 50 files × 4 KB | 0.12 / 0.14 s | 0.14 / 0.13 s | 0.74 / 5.64 s |
| 1 MB | 0.13 / 0.14 s | 0.17 / 0.13 s | 3.02 / 0.17 s |
| 5 MB | 0.46 / 0.38 s | 0.28 / 0.17 s | 12.82 / 0.37 s |
| 10 MB | 0.80 / 0.74 s | 2.48 / 2.60 s | 22.89 / 0.62 s |
| 20 MB | refused: request over 25,165,824 bytes | 5.18 / 5.22 s | not run |
| 40 MB | refused | 10.32 / 10.52 s | not run |

S3 through `eve-sandboxd` (the client only signs): 20 MB 1.07 / 0.33 s, 100 MB 1.10 / 1.19 s, 500 MB 4.82 / 6.55 s.

- Batch calls match Code Interpreter up to 5 MB and replace today's base64 commands (40–80 times faster on writes, 40 times on many small files).
- In each `eve-sandboxd` session the first 10–20 MB moved fast (10 MB in 0.43 s), then transfers settled at about 4 MB/s. Not explained yet: it looks like a per-session bandwidth burst. Code Interpreter did not slow down in the same runs.
- Code Interpreter refuses requests over 24 MiB, so a 20 MB binary file cannot go through `writeFiles` at all.
- Above about 10 MB, S3 `fetch`/`push` is the right path: 100 MB in about 1 s.

## Where the agent still notices

| Difference | Status |
|---|---|
| `apt`, `apt-get`, `sudo` | Stand-ins work. Only install, update and queries are available. |
| `id` | Shows `sandbox`. Fixed with `unshare --map-current-user --keep-caps`. |
| DNS lookups in code (`socket.gethostbyname`, `nslookup`), `ssh`, `git@…`, raw sockets, clients that ignore proxy settings | Fail. `/dev/net/tun` does not exist in the microVM, so tun2socks is not possible. HTTP(S) through `HTTPS_PROXY` is the only network. The prompt note must say so. |
| `pip install --user` inside `/opt/venv` | Fails as in any venv. `/opt/venv` and `/opt/mamba` must be owned by `sandbox` in the real image (set at build time, not with a later `chown`, which would copy 1 GB into a new layer). |

## Steps

1. **Now:** reduce the execution role to ECR pull of `eve-sandbox-runtime` only; sessions do not need the log rights. Add a permissions boundary that denies everything else. Write in `README.md` that the role must never get data access. Optional and stronger: attach even the ECR pull only while the runtime is created or updated.
2. **Spike:** done, see the results above.
3. **Image:** user `sandbox`, `eve-sandboxd`, the proxy under its own user, the apt helper, the stand-ins, and `/opt/venv` and `/opt/mamba` owned by `sandbox`.
4. **Backend:** in `src/services/agents/core/sandbox_runtime.py`, replace `InvokeAgentRuntimeCommand` with `InvokeAgentRuntime` and move uploads and downloads to `eve-sandboxd`: `write_batch`/`read_batch` by default, `fetch`/`push` with presigned S3 URLs above a size threshold on deployed environments. Raise the client's `connect_timeout` for uploads. Keep the token check. Update `ENVIRONMENT_NOTE`. Remove `InvokeAgentRuntimeCommand` from `iam/backend-policy.json`.
5. **Checks on every image:** extend `smoke_test.py` to fail when the keys are reachable from a command, when `nsenter` into the main network works, or when the apt helper accepts an option.
6. **Later, for production:** VPC mode with a domain allow-list for outbound traffic, and a CloudTrail alert on any use of the role beyond the image pull and logs.

## Risks that remain

- **The microVM is the outer wall.** A Linux kernel bug reachable from a user namespace would give root, and root can read the keys. Keep the role minimal anyway (step 1).
- **Root services are the attack surface.** `eve-sandboxd` and the apt helper parse input from the agent. Keep them small, and run the proxy without root.
- **Package installs run maintainer scripts as root.** The packages come from Ubuntu's signed archive, and the agent chooses only their names.
- **Data can still leave.** A prompt injection can still send workspace files to any public host until outbound traffic is limited to an allow-list (step 6).
