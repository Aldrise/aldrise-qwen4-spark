#!/usr/bin/env python3
"""q4_engine batched IPC: short requests beside a long prefill.

A prefill reads its whole prompt in one call (about 91 s at 1M tokens). The batched IPC loop used
to accept nothing until that call returned: a short request sent meanwhile waited for the whole
prefill (and for every long prompt that reached the socket before it), and a request that ended
beside the prefill got its end only after it.

Runs against a server_ipc.py over q4_engine with max_batch >= 4 and no other load:

  ends     R decodes (chat, stream, 150 tokens with logprobs: one token per decode step and no
           drafts, so beside L its pace is one token per prefill chunk); at R's first token L goes
           out (five times long_tokens, its body built beforehand). R must have decoded beside L
           (two token events at least 0.3 s apart, else the case says nothing), end within 1 s
           of its last token, and end at least 1 s before L's first token.
  starts   while L reads its prompt, probes go out every GAP_S: stream with 4 tokens, and every
           other one without stream and 1 token (a verdict call, whose first token is its end).
           Each sent before L's first token must get its first token within BOUND_S.
  queued   L1, then L2 (both long), then probes. Probes sent before L2's first token (while L1
           reads its prompt and L2 waits, then while L2 reads) get their first token within
           BOUND_S; L2's first token comes after L1's.

  python3 tests/test_short_beside_long_prefill.py <base_url> [long_tokens=200000] [bound_s=3]

The long prompts are random token ids (distinct per prompt, so no cached prefix helps), sent
to /v1/completions with max_tokens 1: their first token is their end. Exit 0 = pass. One JSON
line per request, then one line per case.
"""
import http.client
import json
import random
import sys
import threading
import time
import urllib.parse

base = sys.argv[1].rstrip("/")
LONG = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
BOUND_S = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
GAP_S = 1.0
URL = urllib.parse.urlparse(base)
T0 = time.time()
NEVER = 1e9
COMPLETIONS, CHAT = "/v1/completions", "/v1/chat/completions"


def long_body(seed, n):
    rng = random.Random(seed)
    return {"prompt": [rng.randrange(1000, 150000) for _ in range(n)], "max_tokens": 1,
            "temperature": 0, "stream": True}


def short_body(i, stream, max_tokens):
    return {"prompt": "Request %d. Count on: 1, 2, 3," % i, "max_tokens": max_tokens, "temperature": 0,
            "stream": stream, "ignore_eos": True}


def paced_body(max_tokens):
    return {"messages": [{"role": "user", "content": "Count from 1 to 500, one number per line."}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True, "ignore_eos": True,
            "logprobs": True, "top_logprobs": 1, "chat_template_kwargs": {"enable_thinking": False}}


def send(label, path, body, stream, first_ev=None):
    """POST body (dict or bytes); send time, first-token time, end time and the time of every
    stream event with choices, in s since T0."""
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    r = {"label": label, "stream": stream}
    events = []
    c = http.client.HTTPConnection(URL.hostname, URL.port, timeout=3600)
    t_send = time.time()
    t_first = None
    try:
        c.request("POST", path, data, {"Content-Type": "application/json"})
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
                if j.get("choices"):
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
    print(json.dumps(r), flush=True)
    r["events"] = events
    return r


def start(label, path, body, stream, first_ev=None):
    out = {}
    th = threading.Thread(target=lambda: out.update(send(label, path, body, stream, first_ev)), daemon=True)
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

# ends: R decodes when L starts.
l_body = json.dumps(long_body(1, 5 * LONG)).encode()
r_first = threading.Event()
th_r, r = start("R", CHAT, paced_body(150), True, r_first)
r_first.wait(60)
th_l, l0 = start("L", COMPLETIONS, l_body, True)
th_r.join()
th_l.join()
ev = r.get("events") or []
beside = sum(1 for a, b in zip(ev, ev[1:]) if b - a >= 0.3) >= 2
last = ev[-1] if ev else NEVER
cases.append({"case": "ends", "pass": ok_http([r, l0]) and beside and r["end"] - last < 1.0
              and r["end"] < first(l0) - 1.0, "decoded_beside": beside, "r_last_token": last if ev else None,
              "r_end": r.get("end"), "l_first": l0.get("first")})

# starts: probes while L reads its prompt.
th_l, l1 = start("L", COMPLETIONS, long_body(2, LONG), True)
ps = probes_while(lambda: th_l.is_alive())
th_l.join()
ps = [p for p in ps if p.get("sent", NEVER) < first(l1)]
worst = worst_ttft(ps)
cases.append({"case": "starts", "pass": bool(ps) and ok_http(ps + [l1]) and worst <= BOUND_S,
              "probes": len(ps), "worst_ttft": worst, "l_first": l1.get("first")})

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
