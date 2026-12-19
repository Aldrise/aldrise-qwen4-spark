#!/usr/bin/env python3
"""q4_engine batched IPC: short requests beside a long prefill.

A prefill reads its whole prompt in one call (about 91 s at 1M tokens). The batched IPC loop used
to accept nothing until that call returned: a short request sent meanwhile waited for the whole
prefill (and for every long prompt that reached the socket before it), and a request that ended
beside the prefill got its end only after it.

Runs against a server_ipc.py over q4_engine with max_batch >= 4, max_ctx above five times
long_tokens, and no KV reclaim that would take the long prompt. With Q4_SHORT_BESIDE_PREFILL=0
the engine behaves as before and all three cases fail.

  ends     R finishes beside L and must get its end at once. R is a chat stream of R_TOKENS
           tokens with logprobs: one token per decode step and no drafts, so beside L at most one
           token per chunk of L's prefill. L has five times long_tokens. L's body goes out ahead
           but for its last byte (the case waits until the server has acknowledged the rest),
           and the last byte goes out at R's first token, so how fast the client reaches the
           server does not decide how far R gets before L starts. R_TOKENS is a quarter of L's
           chunks at a chunk of 8192 tokens, plus 10 (16 to 64; 40 at 1M), so R's last token
           comes early in L's prefill. Setup: R's last four token events come after L was sent
           and each of the last three 0.3 s or more after the one before (R finished at the pace
           of L's chunks), and R's last token comes at least 5 s before L's first token; else
           the case fails as "setup" and says nothing. Then R's end must come within 1 s of its
           last token. When the end waits for the prefill, it comes with L's first token.
  starts   while L reads its prompt, probes go out every GAP_S: stream with 4 tokens, and every
           other one without stream and 1 token (a verdict call, whose first token is its end).
           Each sent before L's first token must get its first token within BOUND_S.
  queued   L1, then L2 (both long), then probes. Probes sent before L2's first token (while L1
           reads its prompt and L2 waits, then while L2 reads) get their first token within
           BOUND_S; L2's first token comes after L1's.

  python3 tests/test_short_beside_long_prefill.py <base_url> [long_tokens=200000] [bound_s=3] [cases=ends,starts,queued]

The long prompts are random token ids (new ones on every run, so no cached prefix helps), sent
to /v1/completions with max_tokens 1: their first token is their end. Exit 0 = pass. One JSON
line per request, then one line per case.
"""
import http.client
import json
import random
import struct
import sys
import threading
import time
import urllib.parse

base = sys.argv[1].rstrip("/")
LONG = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
BOUND_S = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
CASES = sys.argv[4].split(",") if len(sys.argv) > 4 else ["ends", "starts", "queued"]
if not CASES or set(CASES) - {"ends", "starts", "queued"}:
    sys.exit("cases: a comma list of ends, starts, queued")
GAP_S = 1.0
URL = urllib.parse.urlparse(base)
T0 = time.time()
NEVER = 1e9
COMPLETIONS, CHAT = "/v1/completions", "/v1/chat/completions"
RUN = random.SystemRandom().randrange(1 << 30)
L_TOKENS = 5 * LONG
R_TOKENS = max(16, min(64, L_TOKENS // 8192 // 4 + 10))
STEP_S, LEAD_S, HELD_S = 0.3, 5.0, 1.0


def long_body(seed, n):
    rng = random.Random(RUN + seed)
    return {"prompt": [rng.randrange(1000, 150000) for _ in range(n)], "max_tokens": 1,
            "temperature": 0, "stream": True}


def short_body(i, stream, max_tokens):
    return {"prompt": "Request %d. Count on: 1, 2, 3," % i, "max_tokens": max_tokens, "temperature": 0,
            "stream": stream, "ignore_eos": True}


def paced_body(max_tokens):
    return {"messages": [{"role": "user", "content": "Count from 1 to 500, one number per line."}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True, "ignore_eos": True,
            "logprobs": True, "top_logprobs": 1, "chat_template_kwargs": {"enable_thinking": False}}


def carries_tokens(choice):
    """A stream event with generated text or token logprobs (not the closing one)."""
    delta = choice.get("delta") or {}
    return bool(choice.get("text") or delta.get("content") or delta.get("reasoning_content")
                or (choice.get("logprobs") or {}).get("content"))


def unacked(c):
    """Bytes the kernel still holds for c's socket, sent or not, that the peer has not
    acknowledged (Linux); 0 where that cannot be read."""
    try:
        import fcntl
        import termios
        buf = bytearray(4)
        fcntl.ioctl(c.sock.fileno(), termios.TIOCOUTQ, buf)
        return struct.unpack("i", buf)[0]
    except (ImportError, AttributeError, OSError):
        return 0


def send(label, path, body, stream, first_ev=None, gate=None):
    """POST body (dict or bytes); send time, first-token time, end time and the time of every
    stream event that carries tokens, in s since T0. With gate = (primed, go), all but the last
    byte goes out first, primed is set once the server has acknowledged them, and the last byte
    goes out once go is set: the request counts as sent then."""
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    r = {"label": label, "stream": stream}
    events = []
    c = http.client.HTTPConnection(URL.hostname, URL.port, timeout=3600)
    t_send = time.time()
    t_first = None
    try:
        if gate is None:
            c.request("POST", path, data, {"Content-Type": "application/json"})
        else:
            c.putrequest("POST", path)
            c.putheader("Content-Type", "application/json")
            c.putheader("Content-Length", str(len(data)))
            c.endheaders()
            c.send(data[:-1])
            t_drain = time.time()
            while unacked(c) > 0 and time.time() - t_drain < 600:
                time.sleep(0.01)
            gate[0].set()
            gate[1].wait()
            t_send = time.time()
            c.send(data[-1:])
        resp = c.getresponse()
        r["http"] = resp.status
        if not stream or resp.status != 200:
            raw = resp.read()
            if resp.status != 200:
                r["error"] = raw[:300].decode("utf-8", "replace")
            t_first = time.time()
        else:
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                d = line[5:].strip()
                if d == b"[DONE]":
                    break
                j = json.loads(d)
                if j.get("error"):
                    r["error"] = str(j["error"])[:300]
                if j.get("choices") and carries_tokens(j["choices"][0]):
                    events.append(round(time.time() - T0, 3))
                if t_first is None and j.get("choices"):
                    t_first = time.time()
                    if first_ev is not None:
                        first_ev.set()
    except Exception as e:  # noqa: BLE001 - recorded, the case fails
        r["error"] = repr(e)[:300]
    t_end = time.time()
    r.update(sent=round(t_send - T0, 3), first=round(t_first - T0, 3) if t_first else None,
             end=round(t_end - T0, 3), ttft=round(t_first - t_send, 3) if t_first else None,
             total=round(t_end - t_send, 3))
    if first_ev is not None:
        first_ev.set()
    if gate is not None:
        gate[0].set()
    print(json.dumps(r), flush=True)
    r["events"] = events
    return r


def start(label, path, body, stream, first_ev=None, gate=None):
    out = {}
    th = threading.Thread(target=lambda: out.update(send(label, path, body, stream, first_ev, gate)), daemon=True)
    th.start()
    return th, out


def first(r):
    return r.get("first") or NEVER


def probes_while(running, first_after_s=2.0):
    """Probes every GAP_S while running() holds; returns their results."""
    res, ths = [], []
    time.sleep(first_after_s)
    i = 0
    while running():
        stream = i % 2 == 0
        th, out = start("probe-%d" % i, COMPLETIONS, short_body(i, stream, 4 if stream else 1), stream)
        ths.append(th)
        res.append(out)
        i += 1
        time.sleep(GAP_S)
    for th in ths:
        th.join()
    return res


def ok_http(rs):
    return all(r.get("http") == 200 and not r.get("error") for r in rs)


def worst_ttft(ps):
    return max((p.get("ttft") or NEVER) for p in ps) if ps else None


cases = []

if "ends" in CASES:
    # ends: R decodes when L starts, and finishes while L is still read.
    l_body = json.dumps(long_body(1, L_TOKENS)).encode()
    primed, go, r_first = threading.Event(), threading.Event(), threading.Event()
    th_l, l0 = start("L", COMPLETIONS, l_body, True, gate=(primed, go))
    primed.wait(600)
    th_r, r = start("R", CHAT, paced_body(R_TOKENS), True, r_first)
    r_first.wait(60)
    go.set()
    th_r.join()
    th_l.join()
    ev = r.get("events") or []
    l_sent = l0.get("sent", NEVER)
    steps_beside = sum(1 for a, b in zip(ev, ev[1:]) if a >= l_sent and b - a >= STEP_S)
    tail = ev[-4:]
    last_gaps = [round(y - x, 3) for x, y in zip(tail, tail[1:])]
    last = ev[-1] if ev else NEVER
    setup = (len(ev) >= 4 and ev[-4] >= l_sent and min(last_gaps) >= STEP_S
             and last <= first(l0) - LEAD_S)
    held = round(r["end"] - last, 3) if ev else None
    cases.append({"case": "ends", "pass": ok_http([r, l0]) and setup and held < HELD_S, "setup": setup,
                  "r_tokens": R_TOKENS, "r_token_events": len(ev), "r_steps_beside": steps_beside,
                  "r_last_gaps": last_gaps, "l_sent": l0.get("sent"), "r_last_token": last if ev else None,
                  "r_end": r.get("end"), "held_s": held, "l_first": l0.get("first")})

if "starts" in CASES:
    # starts: probes while L reads its prompt.
    th_l, l1 = start("L", COMPLETIONS, long_body(2, LONG), True)
    ps = probes_while(lambda: th_l.is_alive())
    th_l.join()
    ps = [p for p in ps if p.get("sent", NEVER) < first(l1)]
    worst = worst_ttft(ps)
    cases.append({"case": "starts", "pass": bool(ps) and ok_http(ps + [l1]) and worst <= BOUND_S,
                  "probes": len(ps), "worst_ttft": worst, "l_first": l1.get("first")})

if "queued" in CASES:
    # queued: probes while L1 reads and L2 waits, then while L2 reads.
    th_a, a = start("L1", COMPLETIONS, long_body(3, LONG), True)
    time.sleep(0.5)
    th_b, b = start("L2", COMPLETIONS, long_body(4, LONG), True)
    ps = probes_while(lambda: th_b.is_alive())
    th_a.join()
    th_b.join()
    ps = [p for p in ps if p.get("sent", NEVER) < first(b)]
    worst = worst_ttft(ps)
    cases.append({"case": "queued", "pass": bool(ps) and ok_http(ps + [a, b]) and worst <= BOUND_S
                  and first(a) < first(b) < NEVER, "probes": len(ps), "worst_ttft": worst,
                  "l1_first": a.get("first"), "l2_first": b.get("first")})

for c in cases:
    print(json.dumps(c), flush=True)
sys.exit(0 if all(c["pass"] for c in cases) else 1)
