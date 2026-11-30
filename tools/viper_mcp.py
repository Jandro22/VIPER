"""viper_mcp - the VIPER control protocol as an MCP server (stdio), for coding agents.

Register it with an MCP client, for example in .mcp.json:
    {"mcpServers": {"viper": {"command": "python", "args": ["tools/viper_mcp.py"]}}}

Tools:
  viper             run one control command (load, step, click, key, inspect, assert, rewind, repro, fuzz ... see `help`)
  viper_screenshot  render the current frame and return it as an image
  viper_restart     start a fresh game process

The game (build/viper_viewer.exe, a development build) starts on the first call and keeps its state between calls.
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.environ.get("VIPER_EXE") or os.path.join(ROOT, "build", "viper_viewer.exe")
PREFIX = "VIPERCTL "
PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

COMMANDS = (
    "load [wvr|bvr|gauntlet|2v2] [seed N] [diff rookie|veteran|ace] [player|spectate] [menu|countdown]; "
    "step N [render every|end|none]; click <widget id from inspect ui>; click-at X Y; key NAME [ticks]; hold NAME ticks; "
    "mouse DX DY [ticks]; wheel V; mb left|right|middle [ticks]; set PATH VALUE; get; window WxH; "
    "inspect ui [texts]|camera|physics|neural|audio|input|animation|match|renderer|performance|timeline|all; "
    "assert [all|ui|state|physics|render]; render-report; screenshot PATH; compare GOLDEN.png [limit]; snapshot; "
    "rewind N; goto TICK; replay-check; repro save PATH; repro run PATH; corpus [DIR]; fuzz N [seed S] [actions A] [out DIR]; help"
)
TOOLS = [
    {
        "name": "viper",
        "description": "Run one VIPER game-control command and get its JSON reply. The game runs headless at a fixed "
                       "1/60 s tick and keeps state between calls. Start with 'describe' to see the screen as text "
                       "(clickable ids, visible text, aircraft in view, layout problems); use viper_screenshot only for "
                       "questions about pixels. Commands: describe [frame]; " + COMMANDS,
        "inputSchema": {"type": "object", "properties": {"command": {"type": "string", "description": "e.g. 'inspect ui'"}},
                        "required": ["command"]},
    },
    {
        "name": "viper_screenshot",
        "description": "Render the current VIPER frame as an image. Only for genuinely visual questions (colour, shading, "
                       "art); 'describe', 'inspect' and 'render-report' answer layout, state and exposure as text.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "viper_restart",
        "description": "Stop the VIPER game process and start a fresh one (optionally with extra arguments such as --size 1280x720).",
        "inputSchema": {"type": "object", "properties": {"args": {"type": "string"}}},
    },
]


class Game:
    def __init__(self, extra=""):
        self.stderr = open(os.path.join(tempfile.gettempdir(), "viper_mcp_game.log"), "w", encoding="utf-8")
        self.proc = subprocess.Popen([EXE, "--ctl"] + extra.split(), cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.stderr, text=True, encoding="utf-8", bufsize=1)
        self.lock = threading.Lock()
        self.ready = self.reply()

    def reply(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                return {"ok": False, "error": f"the game exited (code {self.proc.poll()})"}
            if line.startswith(PREFIX):
                return json.loads(line[len(PREFIX):])

    def send(self, line):
        with self.lock:
            if self.proc.poll() is not None:
                return {"ok": False, "error": "the game is not running; call viper_restart"}
            self.proc.stdin.write(line.strip() + "\n")
            self.proc.stdin.flush()
            return self.reply()

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


game = None


def shrink(path, width=960):
    """A full frame is ~1.3 MB of PNG; an agent needs far less. JPEG at 960 px wide when Pillow is available."""
    try:
        from PIL import Image
        import io
        img = Image.open(path).convert("RGB")
        if img.width > width:
            img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"
    except ImportError:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii"), "image/png"


def ensure_game():
    global game
    if game is None or game.proc.poll() is not None:
        if not os.path.isfile(EXE):
            raise RuntimeError(f"{EXE} not found: build it with .\\build_viewer.ps1")
        game = Game()
    return game


def call_tool(name, args):
    global game
    if name == "viper":
        reply = ensure_game().send(str(args.get("command", "help")))
        return [{"type": "text", "text": json.dumps(reply)}], not reply.get("ok", False)
    if name == "viper_screenshot":
        path = os.path.join(tempfile.gettempdir(), "viper_mcp_frame.png")
        reply = ensure_game().send(f'screenshot "{path}"')
        if not reply.get("ok") or not os.path.isfile(path):
            return [{"type": "text", "text": json.dumps(reply)}], True
        data, mime = shrink(path)
        return [{"type": "image", "data": data, "mimeType": mime},
                {"type": "text", "text": json.dumps({k: reply[k] for k in ("tick", "state", "screen") if k in reply})}], False
    if name == "viper_restart":
        if game is not None:
            game.close()
        game = Game(str(args.get("args", "")))
        return [{"type": "text", "text": json.dumps(game.ready)}], not game.ready.get("ok", False)
    return [{"type": "text", "text": f"unknown tool {name}"}], True


def handle(msg):
    method, mid = msg.get("method"), msg.get("id")
    if method == "initialize":
        asked = msg.get("params", {}).get("protocolVersion")
        result = {"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "viper", "version": "1.0.0"}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = msg.get("params", {})
        try:
            content, is_error = call_tool(params.get("name"), params.get("arguments") or {})
        except Exception as e:                                          # report it to the agent instead of dying
            content, is_error = [{"type": "text", "text": f"error: {e}"}], True
        result = {"content": content, "isError": is_error}
    elif method == "ping":
        result = {}
    elif mid is None:
        return None                                                     # notifications need no answer
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        out = handle(msg)
        if out is not None:
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
    if game is not None:
        game.close()


if __name__ == "__main__":
    main()
