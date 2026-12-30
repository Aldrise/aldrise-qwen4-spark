#!/usr/bin/env python3
"""/health answers 503 when the engine process is gone, and 200 while it is only busy.

A child process that listens on the IPC socket and never accepts stands in for q4_engine.

  make build/q4_http && python3 tests/test_health_engine_down.py [tokenizer_dir]

Tests build/q4_http with a generated tokenizer (no GPU, no checkpoint).  With a tokenizer_dir it
tests server/server_ipc.py too, which needs the serving image's Python (fastapi, uvicorn,
transformers).  Exit 0 = pass.  Each case prints one JSON line.
"""
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BACKLOG = 32  # as q4_engine's batched IPC server
ENGINE = """
import os, select, socket, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
if os.path.exists(sys.argv[1]): os.unlink(sys.argv[1])
s.bind(sys.argv[1]); s.listen(int(sys.argv[2]))
print("ready", flush=True)
sys.stdin.readline()
print(len(select.select([s], [], [], 0)[0]), flush=True)  # 1 = something is waiting in accept
sys.stdin.readline()
"""
ok = True


def start_engine(path):
    p = subprocess.Popen([sys.executable, "-c", ENGINE, path, str(BACKLOG)], text=True,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert p.stdout.readline() == "ready\n"
    return p


def fill_backlog(path):
    held = []
    while True:
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        c.setblocking(False)
        try:
            c.connect(path)
        except BlockingIOError:
            c.close()
            return held
        held.append(c)


def health(port, path="/health"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    t0 = time.time()
    c.request("GET", path)
    r = c.getresponse()
    return r.status, json.loads(r.read()), round((time.time() - t0) * 1000, 1)


def run(name, cmd, tok):
    work = tempfile.mkdtemp(prefix="health-engine-down-")
    sock = os.path.join(work, "engine.sock")
    if tok is None:
        tok = os.path.join(work, "tokenizer.json")
        with open(tok, "w") as f:
            json.dump({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": []}, f)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = open(os.path.join(work, "server.log"), "w")
    front = subprocess.Popen(cmd + ["--ipc-sock", sock, "--tokenizer", tok, "--served-model-name", "m",
                                    "--max-batch", "8", "--host", "127.0.0.1", "--port", str(port)],
                             stdout=log, stderr=subprocess.STDOUT)
    engine = None

    def check(case, want, path="/health", **extra):
        global ok
        status, body, ms = health(port, path)
        good = (status == want and body["status"] == ("ok" if want == 200 else "engine_unavailable")
                and body["ipc_sock"] == sock and body["max_batch"] == 8 and all(extra.values()))
        ok &= good
        print(json.dumps({"frontend": name, "case": case, "status": status, "body": body["status"],
                          "ms": ms, **extra, "pass": good}), flush=True)

    try:
        for _ in range(600):
            try:
                health(port)
                break
            except OSError:
                if front.poll() is not None:
                    raise SystemExit("%s exited, see %s" % (name, log.name))
                time.sleep(0.1)
        else:
            raise SystemExit("%s not ready, see %s" % (name, log.name))
        check("no socket file", 503)
        engine = start_engine(sock)
        for _ in range(2 * BACKLOG):
            health(port)
        engine.stdin.write("\n")
        engine.stdin.flush()
        check("engine up", 200, accept_queue_untouched=engine.stdout.readline() == "0\n")
        held = fill_backlog(sock)
        check("engine busy, accept queue full", 200, queue_full=len(held) >= BACKLOG)
        for c in held:
            c.close()
        engine.kill()
        engine.wait()
        check("engine killed, socket file left", 503, file_left=os.path.exists(sock))
        if name == "q4_http":
            check("engine killed, /v1/health", 503, path="/v1/health")
        engine = start_engine(sock)
        check("engine back", 200)
    finally:
        front.kill()
        if engine:
            engine.kill()


run("q4_http", [os.path.join(ROOT, "build", "q4_http")], None)
if len(sys.argv) > 1:
    run("server_ipc", [sys.executable, "-Bu", os.path.join(ROOT, "server", "server_ipc.py"),
                       "--no-preload-vision"], sys.argv[1])
sys.exit(0 if ok else 1)
