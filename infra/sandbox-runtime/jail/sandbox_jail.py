"""EVE sandbox on AgentCore Runtime: in-image command server, jail, egress proxy, apt helper, S3 links."""
import sys
import os
sys.path.insert(0, os.path.expanduser(os.environ.get("DIAGRAM_SKILL_SCRIPTS", "~/.claude/skills/diagram-generator/scripts")))
from eve_svg import Canvas

c = Canvas(title="EVE sandbox on AgentCore Runtime",
           subtitle="Agent code and file transfers run in a jail with no route to the role keys")

# Columns: c1 x230, c2 x420-465, c3 x730, c4 x990. Rows: top y0, A y160, B y260, jail y460.
backend = c.node(230, 0, "EVE backend", role="terminal", w=150, h=62)
c.note(400, -4, "InvokeAgentRuntime: exec,\nwrite_batch, read_batch,\nfetch, push")
s3 = c.node(990, 0, "S3 bucket\npresigned links", role="note", w=210, h=62, pill=True)

c.cluster(200, 95, 730, 500, "Runtime microVM, one per conversation", header=True)
c.cluster(215, 135, 700, 215, "Main network: root, can reach keys")
c.cluster(215, 420, 700, 160)
c.label(232, 563, "Jail: user sandbox, network lo only", anchor="start", size=c.fs - 2, color=c.p["cluster"]["text"])

sandboxd = c.node(230, 160, "eve-sandboxd\nPID 1", w=150, h=62)
apt = c.node(730, 160, "apt helper\nroot", w=170, h=62)
keys = c.node(465, 260, "Role keys\n169.254.169.254", role="danger", w=170, h=62)
proxy = c.node(730, 260, "Egress proxy\npublic IPs only", w=170, h=62)

fileio = c.node(230, 460, "File I/O\neve_fileio", w=150, h=62)
cmd = c.node(420, 460, "Agent command\npython, pip, gdal", w=210, h=62)
fwd = c.node(730, 460, "Forwarder\nHTTPS_PROXY :3128", w=170, h=62)

ubuntu = c.node(990, 160, "Ubuntu archive", role="note", w=210, h=62, pill=True)
internet = c.node(990, 260, "Internet\nPyPI, CDSE", role="note", w=210, h=62, pill=True)


def tag(cx, cy, text):
    size = c.fs - 1
    w = c.text_w(text, size) + 34
    h = size * 1.25 + 18
    c.note(cx - w / 2, cy - h / 2, text)


c.arrow(backend, "bottom", sandboxd, "top")
# Large files: eve-sandboxd itself downloads and uploads through S3 links the agent never sees.
c.polyline([(380, 176), (400, 176), (400, 82), (1095, 82), (1095, 62)], label="fetch / push")
# Files and commands both run as user sandbox inside the jail.
c.arrow(sandboxd, "bottom", fileio, "top", da=-25, db=-25)
tag(280, 300, "files")
c.polyline([(345, 222), (345, 400), (480, 400), (480, 460)])
tag(395, 400, "runs as sandbox")
c.polyline([(605, 460), (605, 400), (712, 400), (712, 206), (730, 206)])
tag(650, 400, "sudo apt-get install")
c.arrow(cmd, "top", keys, "bottom", da=-5, db=-55, kind="error")
tag(530, 365, "no route")
c.arrow(cmd, "right", fwd, "left")
c.arrow(fwd, "top", proxy, "bottom")
tag(815, 385, "unix socket")
c.arrow(proxy, "left", keys, "right", kind="error", label="403")
c.arrow(proxy, "right", internet, "left")
c.arrow(apt, "right", ubuntu, "left", label="names only")

c.note(215, 610, "Red arrows: blocked paths")
out = c.save(sys.argv[1] if len(sys.argv) > 1 else "sandbox_jail.svg", png=True)
print(out)
