"""EVE sandbox on AgentCore Runtime: in-image command server, jail, egress proxy, apt helper."""
import sys
import os
sys.path.insert(0, os.path.expanduser(os.environ.get("DIAGRAM_SKILL_SCRIPTS", "~/.claude/skills/diagram-generator/scripts")))
from eve_svg import Canvas

c = Canvas(title="EVE sandbox on AgentCore Runtime",
           subtitle="Agent code runs in a jail with no route to the role keys")

# Columns: c1 x230, c2 x465, c3 x730, c4 x990. Rows: A y160, B y260, C y450.
backend = c.node(230, 0, "EVE backend", role="terminal", w=150, h=62)
c.note(400, 14, "InvokeAgentRuntime\n{command, timeout}")

c.cluster(200, 95, 730, 495, "Runtime microVM, one per conversation", header=True)
c.cluster(215, 135, 700, 215, "Main network: root, can reach keys")
c.cluster(215, 420, 700, 150)
c.label(232, 551, "Jail: user sandbox, network lo only", anchor="start", size=c.fs - 2, color=c.p["cluster"]["text"])

sandboxd = c.node(230, 160, "eve-sandboxd\nPID 1", w=150, h=62)
apt = c.node(730, 160, "apt helper\nroot", w=170, h=62)
keys = c.node(465, 260, "Role keys\n169.254.169.254", role="danger", w=170, h=62)
proxy = c.node(730, 260, "Egress proxy\npublic IPs only", w=170, h=62)

cmd = c.node(230, 460, "Agent command\npython, pip, curl, gdal", w=360, h=62)
fwd = c.node(730, 460, "Forwarder\n127.0.0.1:3128", w=170, h=62)

ubuntu = c.node(990, 160, "Ubuntu archive", role="note", w=210, h=62, pill=True)
internet = c.node(990, 260, "Internet\nPyPI, conda-forge, CDSE", role="note", w=230, h=62, pill=True)

def tag(cx, cy, text):
    size = c.fs - 1
    w = c.text_w(text, size) + 34
    h = size * 1.25 + 18
    c.note(cx - w / 2, cy - h / 2, text)

c.arrow(backend, "bottom", sandboxd, "top")
c.arrow(sandboxd, "bottom", cmd, "top", db=-105)
tag(305, 291, "runs as sandbox")
c.polyline([(440, 460), (440, 191), (730, 191)], label="eve-apt-install: names only")
c.arrow(cmd, "top", keys, "bottom", da=140, kind="error")
tag(550, 385, "no route")
c.arrow(cmd, "right", fwd, "left", label="HTTPS_PROXY")
c.arrow(fwd, "top", proxy, "bottom")
tag(815, 385, "unix socket")
c.arrow(proxy, "left", keys, "right", kind="error", label="403")
c.arrow(proxy, "right", internet, "left")
c.arrow(apt, "right", ubuntu, "left")

c.note(215, 605, "Red arrows: blocked paths")
out = c.save(sys.argv[1] if len(sys.argv) > 1 else "sandbox_jail.svg", png=True)
print(out)
