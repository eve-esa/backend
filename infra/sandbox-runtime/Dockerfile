# Sandbox image for SANDBOX_PROVIDER=agentcore-runtime.
#
# AgentCore Runtime boots one microVM per session from this image. PID 1 is
# eve-sandboxd (sandboxd/eve_sandboxd.py): the backend sends it commands and
# files with InvokeAgentRuntime. It runs every command as user `sandbox` in a
# jail (own user and network namespace) whose only way out is an egress proxy
# that refuses non-public addresses, so the agent's code cannot reach the
# metadata service and the runtime role's keys. `sudo apt-get install <pkg>`
# goes through a root helper that accepts package names only. Installs at run
# time are lost when the session ends; tools every session needs belong here.
# Design and test results: jail/PLAN.md.
#
# Build for linux/arm64 (the runtime's default CPU). See README.md.

# Builder: compile rasterio and pyogrio against Ubuntu's GDAL, so the image
# holds one GDAL instead of three (their PyPI wheels each bundle their own).
FROM ubuntu:26.04 AS gdal-wheels
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates build-essential python3-dev python3-venv libgdal-dev \
 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/build \
 && /opt/build/bin/pip wheel --no-cache-dir --no-deps \
      --no-binary rasterio,pyogrio -w /wheels rasterio pyogrio

FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games

# procps (ps) and GNU findutils (find -printf) are required by the backend's
# workspace sync. iproute2 brings up the jail's loopback; tini reaps zombies
# under eve-sandboxd. There is no sudo: the jail's `sudo` is a stand-in.
# No compilers or -dev headers: the Python packages come as wheels, and the
# agent can `sudo apt-get install build-essential` when it must build one.
# No ffmpeg or ImageMagick: with their graphics stack (LLVM, Mesa, SDL, X11)
# they were 418 MB, and the agent can apt-get install them when needed.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash coreutils findutils procps ca-certificates curl wget \
      git jq unzip zip bzip2 xz-utils file less tree \
      python3 python3-venv python3-pip \
      gdal-bin proj-bin \
      iproute2 tini \
 && rm -rf /var/lib/apt/lists/*

# The backend runs each command with `sh -c`. Ubuntu's sh is dash, which
# rejects bash syntax (`source`, `[[`) the agent writes. On the Code
# Interpreter sh is bash, so make it bash here too. (dpkg-reconfigure dash no
# does not switch it on current Ubuntu.)
RUN ln -sf bash /usr/bin/sh

# `sandbox` (uid 1001) runs the agent's commands; `eveproxy` runs the egress
# proxy. The agent owns its working trees and the venv, so pip installs work
# without root. Ownership is set in the layer that creates each tree: a later
# `chown -R` would copy it.
RUN useradd -m -u 1001 -s /bin/bash sandbox \
 && useradd -r -s /usr/sbin/nologin eveproxy \
 && mkdir -p /workspace /skills /artifacts /large_tool_results \
 && chown sandbox:sandbox /workspace /skills /artifacts /large_tool_results

# Python for the agent's code. Kept out of the system Python so `pip install`
# works without --break-system-packages.
# rasterio and pyogrio go in first from the builder's wheels, so the
# requirements install keeps them and does not fetch the PyPI wheels that
# bundle a second GDAL. The check fails the build if one slipped in.
COPY requirements.txt /tmp/sandbox-requirements.txt
COPY --from=gdal-wheels /wheels /tmp/gdal-wheels
RUN python3 -m venv /opt/venv \
 && pip install --no-cache-dir /tmp/gdal-wheels/*.whl \
 && pip install --no-cache-dir -r /tmp/sandbox-requirements.txt \
 && ! ls -d /opt/venv/lib/python3*/site-packages/rasterio.libs \
            /opt/venv/lib/python3*/site-packages/pyogrio.libs 2>/dev/null \
 && python3 -c "import rasterio, pyogrio; print('GDAL', rasterio.__gdal_version__, pyogrio.__gdal_version_string__)" \
 && rm -rf /tmp/sandbox-requirements.txt /tmp/gdal-wheels \
 && chown -R sandbox:sandbox /opt/venv

COPY sandboxd/eve_sandboxd.py sandboxd/eve_fileio.py sandboxd/eve_proxy.py sandboxd/eve_forwarder.py /opt/eve/
COPY sandboxd/jailbin/ /opt/eve/jailbin/
RUN chmod 755 /opt/eve/jailbin/*

WORKDIR /
EXPOSE 8080
CMD ["/usr/bin/tini", "-s", "--", "/usr/bin/python3", "/opt/eve/eve_sandboxd.py"]
