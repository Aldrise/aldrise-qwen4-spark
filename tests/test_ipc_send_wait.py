#!/usr/bin/env python3
"""server_ipc.py: a prompt that does not fit the socket buffer waits while the engine is busy with
another request's prefill, instead of failing after 30 s with "IPC socket aborted"; a client that
leaves during that wait still frees its batch slot at once.

The mock engine accepts and serves one connection at a time, as q4_engine's batched IPC loop does:
the first request (max_tokens 79) makes it "prefill" for BUSY_S seconds without accepting anything,
so a large prompt sent meanwhile blocks in sendall once the socket buffer is full.

  python3 tests/test_ipc_send_wait.py <tokenizer_dir> [busy_s=40] [port=8024]

Needs the serving image's Python (fastapi, uvicorn, transformers) and the model's tokenizer.
Exit 0 = pass.  Each case prints one JSON line.
"""
import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "server", "server_ipc.py")
REQ = struct.Struct("<IffiQIIIfQI")

tok_dir = sys.argv[1]
busy_s = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0
port = int(sys.argv[3]) if len(sys.argv) > 3 else 8024
work = tempfile.mkdtemp(prefix="ipc-send-wait-")
sock_path = os.path.join(work, "engine.sock")
events = []
ev_lock = threading.Lock()


def note(**kw):
    kw["t"] = round(time.time(), 3)
    with ev_lock:
        events.append(kw)


def recv_exact(c, n):
    b = bytearray()
    while len(b) < n:
        ch = c.recv(n - len(b))
        if not ch:
            raise ConnectionError("eof after %d of %d bytes" % (len(b), n))
        b.extend(ch)
    return bytes(b)


def mock_engine(srv):
    while True:
        c, _ = srv.accept()
        try:
            hdr = REQ.unpack(recv_exact(c, REQ.size))
            max_tokens, plen = hdr[0], hdr[7]
            recv_exact(c, 4 * plen)
            note(ev="req", max_tokens=max_tokens, prompt_len=plen)
            if max_tokens == 79:  # another request's long prefill: nothing is accepted meanwhile
                time.sleep(busy_s)
            for i in range(min(max_tokens, 3)):
                c.sendall(struct.pack("<iff", 9000 + i, 5.0, 1.0))
            c.sendall(struct.pack("<iff", -1, 5.0, 1.0) + struct.pack("<38i", *([0] * 38)))
            note(ev="done", max_tokens=max_tokens, prompt_len=plen)
        except Exception as e:
            note(ev="error", err=str(e)[:120])
        finally:
            c.close()


def call(body, abort_s=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    r = {"t0": round(time.time(), 3), "stream": bool(body.get("stream"))}
    if abort_s:
        def _ab():
            time.sleep(abort_s)
            r["t_abort"] = round(time.time(), 3)
            try:
                conn.sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
        threading.Thread(target=_ab, daemon=True).start()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        r["http"] = resp.status
        r["error"] = ('"error"' in raw) or ("IPC socket aborted" in raw)
        r["done"] = (not body.get("stream")) or ("[DONE]" in raw)
        r["tail"] = raw[-200:]
    except Exception as e:
        r["exc"] = repr(e)[:120]
    r["s"] = round(time.time() - r["t0"], 3)
    return r


def health():
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        c.request("GET", "/health")
        return json.loads(c.getresponse().read())
    except Exception:
        return None


def chat(max_tokens, text, stream=False):
    b = {"model": "m", "max_tokens": max_tokens, "temperature": 0, "stream": stream,
         "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": text}]}
    return b


srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(sock_path)
srv.listen(32)  # as q4_engine's batched IPC server
threading.Thread(target=mock_engine, args=(srv,), daemon=True).start()

log = open(os.path.join(work, "server.log"), "w")
env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
proc = subprocess.Popen([sys.executable, "-Bu", SERVER, "--ipc-sock", sock_path, "--tokenizer", tok_dir,
                         "--max-ctx", "1048576", "--served-model-name", "m", "--max-batch", "8",
                         "--host", "127.0.0.1", "--port", str(port), "--no-preload-vision"],
                        stdout=log, stderr=subprocess.STDOUT, env=env)
ok = True
try:
    for _ in range(300):
        if health():
            break
        if proc.poll() is not None:
            raise SystemExit("server exited, see %s" % log.name)
        time.sleep(1)
    else:
        raise SystemExit("server not ready")
    big = "Wort " * 90000  # about 90k tokens: 360 KB of prompt ids, more than the socket buffer

    def case(name, body, expect, abort_s=None, delay=1.0):
        """Start the busy request, then the large one while the mock engine is busy."""
        global ok
        busy = {}
        t = threading.Thread(target=lambda: busy.update(call(chat(79, "kurz"))))
        t.start()
        time.sleep(delay)
        r = call(body, abort_s)
        r["case"] = name
        if abort_s:
            # Slot freed right after the client left, not only when the engine came back.
            freed = None
            for _ in range(int(busy_s * 4)):
                h = health()
                if h and h["active_requests"] <= 1:
                    freed = round(time.time(), 3)
                    break
                time.sleep(0.25)
            r["t_freed"] = freed
            r["s_abort_to_freed"] = freed and round(freed - r["t_abort"], 3)
        t.join()
        r["busy_http"] = busy.get("http")
        passed = expect(r)
        ok = ok and passed
        r["pass"] = passed
        print(json.dumps({k: v for k, v in r.items() if k != "tail"}, ensure_ascii=False), flush=True)
        if not passed:
            print("   tail:", r.get("tail", "").replace("\n", " | "), flush=True)

    case("large prompt, no stream, waits behind a %.0f s prefill" % busy_s, chat(3, big),
         lambda r: r.get("http") == 200 and not r.get("error") and r["s"] > busy_s - 5)
    case("large prompt, stream, waits behind a %.0f s prefill" % busy_s, chat(3, big, stream=True),
         lambda r: r.get("http") == 200 and not r.get("error") and r.get("done"))
    case("large prompt, client leaves after 3 s while waiting", chat(3, big), abort_s=3.0,
         expect=lambda r: r.get("s_abort_to_freed") is not None and r["s_abort_to_freed"] < 5.0)
finally:
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
    with open(os.path.join(work, "mock-events.json"), "w") as f:
        json.dump(events, f, indent=1)
    print("work dir:", work, flush=True)
print("PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
