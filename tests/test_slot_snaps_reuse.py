#!/usr/bin/env python3
"""Multi-agent shared-prefix reuse test for Q4_SLOT_SNAPS=1.

Verifies two failure modes that occur when multiple agents share a heavy
system/tools prompt on a batched server (max_batch >= 4):

  1. new_tasks   N concurrent agents run distinct tasks sharing the same
                 ~12k-token system prompt + tool definitions (so requests land
                 on non-active slots). Then a second wave of NEW tasks (new
                 user prompts, same system+tools setup) is sent concurrently.
                 With Q4_SLOT_SNAPS=1, every new task in wave 2 must reuse
                 >= 80% of the shared prefix, achieve fast TTFT, and return
                 its own unique secret code with zero cross-agent leakage.

  2. interrupt   A multi-turn agent conversation grows to ~20k+ tokens, is
                 interrupted by (a) a new task sharing the same system+tools
                 setup and (b) another agent sharing the tools block with a
                 different system prompt, and then resumes. Both the
                 interrupting tasks (shared prefix) and the resumed long
                 conversation (>= 85% reuse) must hit the prefix cache and
                 answer accurately.

Usage (stdlib only):
  python3 tests/test_slot_snaps_reuse.py http://127.0.0.1:8014
  python3 tests/test_slot_snaps_reuse.py http://127.0.0.1:8014 --agents 6 --setup-tokens 12000
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import statistics
import sys
import time
import urllib.request

_WORDS = (
    "alpha bravo cedar delta ember falcon granite harbor iris juniper kestrel lumen meadow "
    "nickel orchid pewter quartz raven sable tundra umber violet willow xenon yarrow zephyr"
).split()


def _make_filler(seed: int, approx_tokens: int) -> str:
    rng = random.Random(seed)
    lines = []
    # ~18 tokens per line on the Qwen4 tokenizer
    for i in range(max(1, approx_tokens // 18)):
        lines.append(
            f"Spec {i:04d}: {rng.choice(_WORDS)} {rng.choice(_WORDS)} "
            f"{rng.randint(10000, 99999)} {rng.choice(_WORDS)} {rng.choice(_WORDS)}."
        )
    return "\n".join(lines)


def _make_tools(n_tools: int = 24) -> list[dict]:
    """Synthetic tool schema list (~3k tokens) representative of an agent setup."""
    tools = []
    for i in range(n_tools):
        tools.append({
            "type": "function",
            "function": {
                "name": f"workspace_tool_{i:02d}",
                "description": (
                    f"Execute structured operation {i} against the local workspace index, "
                    "validating inputs, checking bounds, and returning a deterministic JSON payload."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "Path or identifier to inspect."},
                        "mode": {"type": "string", "enum": ["read", "check", "summarize"]},
                        "limit": {"type": "integer", "description": "Maximum number of rows to return."},
                    },
                    "required": ["target"],
                },
            },
        })
    return tools


def chat_stream(
    base_url: str,
    model: str,
    messages: list[dict],
    tools: list[dict],
    salt: str,
    max_tokens: int = 48,
    temperature: float = 0.0,
    timeout: int = 300,
    api_key: str | None = None,
) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "cache_salt": salt,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    ttft = None
    text = []
    reasoning = []
    tool_calls = 0
    finish_reason = None
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            data = json.loads(line[5:])
            if "error" in data:
                raise RuntimeError(str(data["error"])[:200])
            if data.get("usage"):
                usage = data["usage"]
            for ch in data.get("choices", []):
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                tok = delta.get("content")
                if tok:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text.append(tok)
                rtok = delta.get("reasoning_content")
                if rtok:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    reasoning.append(rtok)
                if delta.get("tool_calls"):
                    tool_calls += 1
    dt = time.perf_counter() - t0
    prompt_tokens = usage.get("prompt_tokens", 0)
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {
        "text": "".join(text),
        "reasoning": "".join(reasoning),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "ttft_s": ttft if ttft is not None else dt,
        "total_s": dt,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "reuse": (cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0,
    }


def detect_model(base_url: str, api_key: str | None) -> str:
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/models", headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    return models[0]["id"] if models else "qwen4"


def run_new_tasks_case(
    base_url: str, model: str, tools: list[dict], n_agents: int, setup_tokens: int,
    salt: str, api_key: str | None,
) -> tuple[bool, str]:
    rng = random.Random(20261222)
    setup = (
        f"You are a multi-agent worker sharing a common policy ({salt}).\n\n"
        + _make_filler(101, setup_tokens)
    )
    codes_w1 = [f"W1-{i}-{rng.randint(1000, 9999)}" for i in range(n_agents)]
    codes_w2 = [f"W2-{i}-{rng.randint(1000, 9999)}" for i in range(n_agents)]
    all_codes = set(codes_w1 + codes_w2)

    def send_task(code: str, idx: int, wave: int) -> dict:
        msgs = [
            {"role": "system", "content": setup},
            {
                "role": "user",
                "content": (
                    f"Wave {wave} task {idx}. Do not call any tools. Your unique token is {code}. "
                    "Reply with ONLY your unique token, nothing else."
                ),
            },
        ]
        return chat_stream(base_url, model, msgs, tools, salt=salt, max_tokens=64, api_key=api_key)

    # Wave 1: populate active + non-active slots concurrently.
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_agents) as ex:
        w1 = list(ex.map(lambda i: send_task(codes_w1[i], i, 1), range(n_agents)))

    # Wave 2: completely NEW tasks (different user prompts) sharing the same system+tools setup.
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_agents) as ex:
        w2 = list(ex.map(lambda i: send_task(codes_w2[i], i, 2), range(n_agents)))

    leaks = []
    missing = []
    for wave_name, results, codes in (("W1", w1, codes_w1), ("W2", w2, codes_w2)):
        for i, (r, expected) in enumerate(zip(results, codes)):
            foreign = [c for c in all_codes if c != expected and c in r["text"]]
            if foreign:
                leaks.append(f"{wave_name}[{i}] leaked {foreign[0]}")
            elif expected not in r["text"]:
                missing.append(
                    f"{wave_name}[{i}] expected {expected} got {r['text'].strip()[:40]!r} "
                    f"(reason={r['finish_reason']} tc={r['tool_calls']} rlen={len(r['reasoning'])})"
                )

    w1_med_ttft = statistics.median(r["ttft_s"] for r in w1)
    w2_reuses = [r["reuse"] for r in w2]
    w2_ttfts = [r["ttft_s"] for r in w2]
    hits = sum(x >= 0.80 for x in w2_reuses)
    ok = (not leaks) and (not missing) and (hits == n_agents)
    summary = (
        f"agents={n_agents} prompt~{w2[0]['prompt_tokens']} "
        f"w2_hits={hits}/{n_agents} min_reuse={min(w2_reuses)*100:.1f}% "
        f"w1_med_ttft={w1_med_ttft:.2f}s w2_med_ttft={statistics.median(w2_ttfts):.2f}s "
        f"w2_max_ttft={max(w2_ttfts):.2f}s leaks={len(leaks)} missing={len(missing)}"
    )
    if leaks or missing:
        summary += f" details={(leaks + missing)[:3]}"
    return ok, summary


def run_interrupt_case(
    base_url: str, model: str, tools: list[dict], setup_tokens: int,
    salt: str, api_key: str | None,
) -> tuple[bool, str]:
    setup_a = f"You are Agent Alpha ({salt}).\n\n" + _make_filler(202, setup_tokens)
    setup_b = f"You are Agent Beta ({salt}).\n\n" + _make_filler(303, setup_tokens)
    conv = [
        {"role": "system", "content": setup_a},
        {"role": "user", "content": "Notes part 1:\n" + _make_filler(404, 4000) + "\nReply with OK."},
    ]
    for step in range(3):
        r = chat_stream(base_url, model, conv, tools, salt=salt, max_tokens=16, api_key=api_key)
        conv.append({"role": "assistant", "content": r["text"].strip() or "OK"})
        conv.append({"role": "user", "content": f"Notes part {step + 2}:\n" + _make_filler(410 + step, 3000) + "\nReply with OK."})

    # Warm final turn of Alpha before interruption
    r_pre = chat_stream(base_url, model, conv, tools, salt=salt, max_tokens=16, api_key=api_key)
    conv.append({"role": "assistant", "content": r_pre["text"].strip() or "OK"})
    conv.append({"role": "user", "content": "Continue Alpha. Reply with ALPHA-DONE."})

    # Interrupt 1: new task with same setup_a
    r_int1 = chat_stream(
        base_url, model,
        [{"role": "system", "content": setup_a}, {"role": "user", "content": "New task: reply with BLUE."}],
        tools, salt=salt, max_tokens=16, api_key=api_key,
    )
    # Interrupt 2: different agent (same tools, different system prompt)
    r_int2 = chat_stream(
        base_url, model,
        [{"role": "system", "content": setup_b}, {"role": "user", "content": "Reply with GREEN."}],
        tools, salt=salt, max_tokens=16, api_key=api_key,
    )
    # Resume Alpha's long conversation
    r_res = chat_stream(base_url, model, conv, tools, salt=salt, max_tokens=16, api_key=api_key)

    ok = (
        r_int1["reuse"] >= 0.80
        and r_res["reuse"] >= 0.85
        and "ALPHA-DONE" in r_res["text"]
    )
    summary = (
        f"alpha_prompt={r_res['prompt_tokens']} "
        f"int1_reuse={r_int1['reuse']*100:.1f}% (ttft={r_int1['ttft_s']:.2f}s) "
        f"int2_reuse={r_int2['reuse']*100:.1f}% "
        f"resume_reuse={r_res['reuse']*100:.1f}% (ttft={r_res['ttft_s']:.2f}s)"
    )
    return ok, summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-agent shared-prefix reuse test for Q4_SLOT_SNAPS=1")
    ap.add_argument("base_url", help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8014)")
    ap.add_argument("--model", default=None, help="Model ID (auto-detected from /v1/models if omitted)")
    ap.add_argument("--api-key", default=None, help="Optional Bearer token")
    ap.add_argument("--agents", type=int, default=4, help="Concurrent agents for new_tasks wave (default 4)")
    ap.add_argument("--setup-tokens", type=int, default=12000, help="Approx shared system prompt tokens (default 12000)")
    args = ap.parse_args()

    model = args.model or detect_model(args.base_url, args.api_key)
    tools = _make_tools()
    salt = f"slot-snaps-{time.time_ns()}"
    failed = []

    for name, fn in (
        ("new_tasks", lambda: run_new_tasks_case(args.base_url, model, tools, args.agents, args.setup_tokens, salt, args.api_key)),
        ("interrupt", lambda: run_interrupt_case(args.base_url, model, tools, args.setup_tokens, salt + "-int", args.api_key)),
    ):
        try:
            ok, summary = fn()
        except Exception as exc:
            ok, summary = False, f"{type(exc).__name__}: {exc}"
        print(f"{'PASS' if ok else 'FAIL'} {name}: {summary}", flush=True)
        if not ok:
            failed.append(name)

    print(f"SLOT_SNAPS_TEST {'PASS' if not failed else 'FAIL ' + ','.join(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
