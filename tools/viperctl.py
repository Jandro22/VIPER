"""viperctl - drive a running VIPER development build from the shell, one command per invocation.

  python tools/viperctl.py launch [--visible] [--size 1440x810] [--weights FILE]   start the game in the background
  python tools/viperctl.py load wvr seed 7 player countdown                        any control command (see `help`)
  python tools/viperctl.py step 600
  python tools/viperctl.py inspect camera
  python tools/viperctl.py click main_menu.settings
  python tools/viperctl.py run tests/corpus/menu_walk.viper                        send a script line by line
  python tools/viperctl.py status | stop

`launch` starts build/viper_viewer.exe --ctl behind a small local relay (127.0.0.1, random port, random token kept in
build/viperctl.json), so the game keeps its state between commands.  Replies are printed as indented JSON (--raw for one
line).  The exit code is 1 when a reply says "ok": false.  The game must be a development build (build_viewer.ps1).
"""
import json
import os
import secrets
import socket
import socketserver
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(ROOT, "build", "viperctl.json")
LOG = os.path.join(ROOT, "build", "viperctl-game.log")
PREFIX = "VIPERCTL "


def default_exe():
    return os.environ.get("VIPER_EXE") or os.path.join(ROOT, "build", "viper_viewer.exe")


class Game:
    """The game process and its stdin/stdout protocol."""

    def __init__(self, args):
        self.log = open(LOG, "w", encoding="utf-8")
        self.proc = subprocess.Popen([default_exe(), "--ctl"] + args, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, encoding="utf-8", bufsize=1)
        self.lock = threading.Lock()
        self.ready = self._reply()

    def _reply(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                return {"ok": False, "error": f"the game exited (code {self.proc.poll()}); see {LOG}"}
            if line.startswith(PREFIX):
                return json.loads(line[len(PREFIX):])
            self.log.write(line)
            self.log.flush()

    def send(self, line):
        with self.lock:
            if self.proc.poll() is not None:
                return {"ok": False, "error": f"the game is not running (code {self.proc.poll()})"}
            self.proc.stdin.write(line.strip() + "\n")
            self.proc.stdin.flush()
            return self._reply()

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def serve(args):
    """The background relay: one game, one local socket, one request per connection."""
    game = Game(args)
    token = secrets.token_hex(16)
    done = threading.Event()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                request = json.loads(self.rfile.readline().decode("utf-8"))
            except ValueError:
                return
            if request.get("token") != token:
                self.wfile.write(b'{"ok": false, "error": "bad token"}\n')
                return
            line = request.get("line", "")
            if line in ("stop", "quit"):
                game.close()
                reply = {"ok": True, "stopped": True}
                done.set()
            else:
                reply = game.send(line)
            self.wfile.write((json.dumps(reply) + "\n").encode("utf-8"))

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump({"port": server.server_address[1], "token": token, "pid": os.getpid(), "game_pid": game.proc.pid,
                   "ready": game.ready}, f)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    while not done.is_set() and game.proc.poll() is None:
        done.wait(0.5)
    server.shutdown()
    try:
        os.remove(STATE)
    except OSError:
        pass


def state():
    try:
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def request(line, timeout=3600):
    s = state()
    if not s:
        return {"ok": False, "error": "no game running: python tools/viperctl.py launch"}
    try:
        with socket.create_connection(("127.0.0.1", s["port"]), timeout=timeout) as c:
            c.sendall((json.dumps({"token": s["token"], "line": line}) + "\n").encode("utf-8"))
            data = b""
            while not data.endswith(b"\n"):
                chunk = c.recv(1 << 20)
                if not chunk:
                    break
                data += chunk
        return json.loads(data.decode("utf-8"))
    except (OSError, ValueError) as e:
        return {"ok": False, "error": f"relay not reachable ({e}); remove {STATE} if the game is gone"}


def launch(args):
    if state() and request("help", timeout=5).get("ok"):
        return {"ok": True, "note": "already running", "state": state()}
    if not os.path.isfile(default_exe()):
        return {"ok": False, "error": f"{default_exe()} not found: run .\\build_viewer.ps1"}
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    if os.path.exists(STATE):
        os.remove(STATE)
    flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0          # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "_serve"] + args, cwd=ROOT, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    deadline = time.time() + 60
    while time.time() < deadline:
        s = state()
        if s:
            return s.get("ready", {"ok": True})
        time.sleep(0.2)
    return {"ok": False, "error": f"the game did not report ready within 60 s; see {LOG}"}


def main(argv):
    raw = "--raw" in argv
    argv = [a for a in argv if a != "--raw"]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "_serve":
        serve(argv[1:])
        return 0
    if argv[0] == "launch":
        args = []
        if "--visible" in argv:
            args.append("--visible")
        for flag in ("--size", "--weights"):
            if flag in argv and argv.index(flag) + 1 < len(argv):
                args += [flag, argv[argv.index(flag) + 1]]
        replies = [launch(args)]
    elif argv[0] == "status":
        s = state()
        replies = [{"ok": bool(s), "state": s}]
    elif argv[0] == "stop":
        replies = [request("stop", timeout=30)]
    elif argv[0] == "run":
        replies = []
        with open(argv[1], encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    replies.append(request(line))
    else:
        replies = [request(" ".join(argv))]
    failed = 0
    for r in replies:
        print(json.dumps(r) if raw else json.dumps(r, indent=2))
        failed += not r.get("ok", False)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
