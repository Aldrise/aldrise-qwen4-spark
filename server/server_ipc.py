#!/usr/bin/env python3
"""
Production OpenAI-Compatible FastAPI/Uvicorn Frontend (`server_ipc.py`) for Track 2 Standalone C++/CUDA `q4_engine`.

Milestone 5 Upgrades:
  - Wires `temperature`, `top_p`, `top_k`, `seed`, `rsm` directly over Unix domain socket to Rank-0 `q4_engine`!
  - Supports `GET /health`, `GET /v1/models`, `GET /metrics` (vLLM-compatible Prometheus counters!),
    `POST /v1/completions` (SSE + non-streaming), and `POST /v1/chat/completions` (SSE + non-streaming).
  - Exposes speculative acceptance (`draft_steps`, `draft_tokens`, `accepted_tokens`, `accepted_per_pos`)
    and prefix cache (`prefix_cache_queries`, `prefix_cache_hits`) in both `/metrics` AND response `usage`!
"""
import argparse
import asyncio
from collections import OrderedDict
import hashlib
import json
import os
import queue
import re
import socket
import struct
import threading
import time
import uuid
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from transformers import AutoTokenizer
import uvicorn

# Matches IpcReqHdr in q4_engine.cu:
# uint32 max_tokens, float temp, float top_p, int32 top_k, uint64 seed, uint32 eos_id, uint32 rsm_mode, uint32 prompt_len, float presence_penalty, uint64 cache_salt, uint32 flags
REQ_HDR_FMT = "<IffiQIIIfQI"
TOK_PKT_FMT = "<iff"        # int32 tok_id (-1 = DONE), float prefill_ms, float step_ms
TOK_PKT_SIZE = struct.calcsize(TOK_PKT_FMT)
# Matches IpcStatsPkt in q4_engine.cu: 6 int32s + 32 accepted_per_pos int32s = 38 int32s (152 bytes)
STATS_PKT_FMT = "<38i"
STATS_PKT_SIZE = struct.calcsize(STATS_PKT_FMT)


def _recv_exact(sock: socket.socket, n: int, cancelled: threading.Event | None = None) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        if cancelled is not None and cancelled.is_set():
            raise ConnectionAbortedError("Client disconnected")
        try:
            chunk = sock.recv(n - len(buf))
        except socket.timeout:
            continue
        if not chunk:
            raise ConnectionError("IPC socket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class EngineMetrics:
    def __init__(self, served_model_name: str, max_batch: int = 1):
        self.model = served_model_name
        self.max_batch = max_batch
        self.lock = threading.Lock()
        self.prompt_tokens = 0
        self.generation_tokens = 0
        self.draft_steps = 0
        self.draft_tokens = 0
        self.accepted_tokens = 0
        self.accepted_per_pos = [0] * 24
        self.prefix_queries = 0
        self.prefix_hits = 0
        self.sam_bypass_steps = 0
        self.completed_requests = 0
        self.batched_requests = 0
        self.peak_concurrency = 0

    def note_concurrency(self, active_now: int):
        with self.lock:
            if active_now > self.peak_concurrency:
                self.peak_concurrency = active_now

    def record(self, prompt_len: int, gen_len: int, st: dict[str, Any], saw_batch: bool = False):
        with self.lock:
            self.prompt_tokens += prompt_len
            self.generation_tokens += gen_len
            self.draft_steps += st.get("draft_steps", 0)
            self.draft_tokens += st.get("draft_tokens", 0)
            self.accepted_tokens += st.get("accepted_tokens", 0)
            self.prefix_queries += st.get("prefix_queries", 0)
            self.prefix_hits += st.get("prefix_hits", 0)
            self.sam_bypass_steps += st.get("sam_bypass_steps", 0)
            self.completed_requests += 1
            if saw_batch:
                self.batched_requests += 1
            per_pos = st.get("accepted_per_pos", [])
            for i in range(min(24, len(per_pos))):
                self.accepted_per_pos[i] += per_pos[i]

    def render_prometheus(self, active_requests: int = 0, waiting_requests: int = 0) -> str:
        with self.lock:
            m = self.model
            lines = [
                "# HELP vllm:prompt_tokens_total Number of prefill tokens processed.",
                "# TYPE vllm:prompt_tokens_total counter",
                f'vllm:prompt_tokens_total{{model_name="{m}"}} {self.prompt_tokens}.0',
                "# HELP vllm:generation_tokens_total Number of generation tokens processed.",
                "# TYPE vllm:generation_tokens_total counter",
                f'vllm:generation_tokens_total{{model_name="{m}"}} {self.generation_tokens}.0',
                "# HELP vllm:prefix_cache_queries_total Number of prefix cache token queries.",
                "# TYPE vllm:prefix_cache_queries_total counter",
                f'vllm:prefix_cache_queries_total{{model_name="{m}"}} {self.prefix_queries}.0',
                "# HELP vllm:prefix_cache_hits_total Number of prefix cache token hits.",
                "# TYPE vllm:prefix_cache_hits_total counter",
                f'vllm:prefix_cache_hits_total{{model_name="{m}"}} {self.prefix_hits}.0',
                "# HELP vllm:spec_decode_num_drafts_total Number of speculative decoding draft steps.",
                "# TYPE vllm:spec_decode_num_drafts_total counter",
                f'vllm:spec_decode_num_drafts_total{{model_name="{m}"}} {self.draft_steps}.0',
                "# HELP vllm:spec_decode_num_draft_tokens_total Number of speculative draft tokens proposed.",
                "# TYPE vllm:spec_decode_num_draft_tokens_total counter",
                f'vllm:spec_decode_num_draft_tokens_total{{model_name="{m}"}} {self.draft_tokens}.0',
                "# HELP vllm:spec_decode_num_accepted_tokens_total Number of speculative draft tokens accepted.",
                "# TYPE vllm:spec_decode_num_accepted_tokens_total counter",
                f'vllm:spec_decode_num_accepted_tokens_total{{model_name="{m}"}} {self.accepted_tokens}.0',
                "# HELP vllm:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft position.",
                "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter",
            ]
            for pos in range(24):
                lines.append(
                    f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{model_name="{m}",position="{pos}"}} {self.accepted_per_pos[pos]}.0'
                )
            lines.extend([
                "# HELP q4_engine:sam_bypass_steps_total Dual-SAM suffix bypass steps.",
                "# TYPE q4_engine:sam_bypass_steps_total counter",
                f'q4_engine:sam_bypass_steps_total{{model_name="{m}"}} {self.sam_bypass_steps}.0',
                "# HELP q4_batch:max_batch Configured maximum continuous batch size.",
                "# TYPE q4_batch:max_batch gauge",
                f'q4_batch:max_batch{{model_name="{m}"}} {self.max_batch}.0',
                "# HELP q4_batch:active_requests Currently active concurrent IPC requests.",
                "# TYPE q4_batch:active_requests gauge",
                f'q4_batch:active_requests{{model_name="{m}"}} {active_requests}.0',
                "# HELP q4_batch:waiting_requests Queued HTTP requests waiting for a free batch slot.",
                "# TYPE q4_batch:waiting_requests gauge",
                f'q4_batch:waiting_requests{{model_name="{m}"}} {waiting_requests}.0',
                "# HELP q4_batch:peak_concurrency Peak observed concurrent IPC requests.",
                "# TYPE q4_batch:peak_concurrency gauge",
                f'q4_batch:peak_concurrency{{model_name="{m}"}} {self.peak_concurrency}.0',
                "# HELP q4_batch:completed_requests_total Completed HTTP requests.",
                "# TYPE q4_batch:completed_requests_total counter",
                f'q4_batch:completed_requests_total{{model_name="{m}"}} {self.completed_requests}.0',
                "# HELP q4_batch:batched_requests_total Requests executed concurrently (B >= 2).",
                "# TYPE q4_batch:batched_requests_total counter",
                f'q4_batch:batched_requests_total{{model_name="{m}"}} {self.batched_requests}.0',
            ])
            return "\n".join(lines) + "\n"


class PriorityBatchSlotPool:
    """Concurrency-`max_batch` 2-tier priority slot pool (up to 64 simultaneous live IPC connections)."""

    def __init__(self, max_batch: int = 1):
        self.max_batch = max(1, min(64, int(max_batch)))
        self._cond = threading.Condition()
        self._active = 0
        self._waiters: list[tuple[int, int, threading.Event]] = []
        self._seq = 0

    def snapshot(self) -> tuple[int, int]:
        with self._cond:
            return self._active, len(self._waiters)

    def acquire(self, priority: int = 0) -> tuple[float, int]:
        t0 = time.perf_counter()
        with self._cond:
            if self._active < self.max_batch and not self._waiters:
                self._active += 1
                return 0.0, self._active
            ev = threading.Event()
            self._seq += 1
            self._waiters.append((priority, self._seq, ev))
            self._waiters.sort(key=lambda x: (x[0], x[1]))
        ev.wait()
        with self._cond:
            cur_active = self._active
        return (time.perf_counter() - t0) * 1000.0, cur_active

    def release(self) -> None:
        with self._cond:
            if self._waiters:
                _, _, nxt = self._waiters.pop(0)
                nxt.set()
            else:
                self._active = max(0, self._active - 1)


def create_app(
    sock_path: str,
    tokenizer_path: str,
    served_model_name: str,
    default_rsm: str = "block",
    max_batch: int = 1,
    max_ctx: int = 1048576,
):
    compat_dir = os.path.join(tokenizer_path, "tokenizer-compat")
    is_qwen4_native = False
    try:
        tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        is_qwen4_native = hasattr(tok, "_encode_chat_segments") and hasattr(tok, "tokenize_segment")
        print(f"[server_ipc_q4] Loaded official tokenizer from {tokenizer_path} (native_qwen4={is_qwen4_native})", flush=True)
    except Exception as exc:
        if os.path.isdir(compat_dir):
            print(f"[server_ipc_q4] WARNING: trust_remote_code=True failed ({exc}); falling back to {compat_dir}", flush=True)
            tok = AutoTokenizer.from_pretrained(compat_dir, trust_remote_code=False)
        else:
            raise
    max_batch = max(1, min(64, int(max_batch)))
    max_ctx = max(512, int(max_ctx))
    # Qwen4 generation_config.json: eos_token_id=[248046 (<|im_end|>), 248044 (<|endoftext|>)], top_k=20, top_p=0.95
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end_id) if isinstance(im_end_id, int) and im_end_id >= 0 else int(tok.eos_token_id if tok.eos_token_id is not None else 248044)
    think_end_id = tok.convert_tokens_to_ids("</think>")
    if not isinstance(think_end_id, int) or think_end_id < 0:
        think_end_id = 248069
    think_start_id = tok.convert_tokens_to_ids("<think>")
    if not isinstance(think_start_id, int) or think_start_id < 0:
        think_start_id = 248068
    tc_start_raw = tok.convert_tokens_to_ids("<tool_call>")
    tool_call_start_id = int(tc_start_raw) if isinstance(tc_start_raw, int) and tc_start_raw >= 0 else 248058
    tc_end_raw = tok.convert_tokens_to_ids("</tool_call>")
    tool_call_end_id = int(tc_end_raw) if isinstance(tc_end_raw, int) and tc_end_raw >= 0 else 248059
    metrics = EngineMetrics(served_model_name, max_batch=max_batch)
    slot_pool = PriorityBatchSlotPool(max_batch=max_batch)
    tok_lock = threading.Lock()
    app = FastAPI(title=f"ALDRISE Engine Q4 v3 (Qwen4-35B-A3B + DFlash2, max_batch={max_batch})")

    # Stage 3B: Thread-safe LRU Prefix-Tokenization Cache (< 0.5 ms warm repeat & multi-turn 1M prompts!)
    _LRU_CAP = 128
    _SEG_LRU_CAP = 2048
    _encode_full_lru: OrderedDict[tuple[int, bytes, bool], list[int]] = OrderedDict()
    _encode_pref_lru: OrderedDict[tuple[int, bytes], list[int]] = OrderedDict()
    _chat_full_lru: OrderedDict[bytes, tuple[list[int], bool]] = OrderedDict()
    _seg_lru: OrderedDict[tuple[bool, int, bytes], list[int]] = OrderedDict()

    def _str_sig(s: str) -> bytes:
        return hashlib.blake2b(s.encode("utf-8"), digest_size=16).digest()

    if is_qwen4_native:
        _orig_tokenize_segment = tok.tokenize_segment

        def _cached_tokenize_segment(text: str, *, allow_special: bool = False) -> list[int]:
            key = (bool(allow_special), len(text), _str_sig(text))
            hit = _seg_lru.get(key)
            if hit is not None:
                _seg_lru.move_to_end(key)
                return list(hit)
            ids = _orig_tokenize_segment(text, allow_special=allow_special)
            _seg_lru[key] = list(ids)
            if len(_seg_lru) > _SEG_LRU_CAP:
                _seg_lru.popitem(last=False)
            return ids

        tok.tokenize_segment = _cached_tokenize_segment

    def _raw_encode(text: str, add_special_tokens: bool) -> list[int]:
        if is_qwen4_native and not add_special_tokens:
            return tok._encode_text_piece(text, allow_special=True)
        return tok.encode(text, add_special_tokens=add_special_tokens)

    def _tok_encode(text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        sig = _str_sig(text)
        fkey = (len(text), sig, bool(add_special_tokens))
        with tok_lock:
            hit = _encode_full_lru.get(fkey)
            if hit is not None:
                _encode_full_lru.move_to_end(fkey)
                return list(hit)
            ids: list[int] | None = None
            # Multi-turn <|im_start|> prefix split cache (special token boundary -> 100% bit-exact!)
            if not add_special_tokens:
                cut = text.rfind("<|im_start|>")
                while cut > 0:
                    pkey = (cut, _str_sig(text[:cut]))
                    phit = _encode_pref_lru.get(pkey)
                    if phit is not None:
                        _encode_pref_lru.move_to_end(pkey)
                        ids = list(phit) + _raw_encode(text[cut:], False)
                        break
                    cut = text.rfind("<|im_start|>", 0, cut)
            if ids is None:
                ids = _raw_encode(text, add_special_tokens)
            _encode_full_lru[fkey] = list(ids)
            if len(_encode_full_lru) > _LRU_CAP:
                _encode_full_lru.popitem(last=False)
            if not add_special_tokens and "<|im_start|>" in text:
                _encode_pref_lru[(len(text), sig)] = list(ids)
                if len(_encode_pref_lru) > _LRU_CAP:
                    _encode_pref_lru.popitem(last=False)
            return ids

    def _tok_decode(ids: list[int], skip_special_tokens: bool = True) -> str:
        with tok_lock:
            return tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def _tok_chat_encode(messages: list[dict[str, Any]], tpl_kwargs: dict[str, Any]) -> tuple[list[int], bool]:
        cache_key = _str_sig(json.dumps({"m": messages, "k": tpl_kwargs}, sort_keys=True, ensure_ascii=False, default=str))
        with tok_lock:
            hit = _chat_full_lru.get(cache_key)
            if hit is not None:
                _chat_full_lru.move_to_end(cache_key)
                return list(hit[0]), hit[1]
            if is_qwen4_native:
                allowed = ("tools", "add_generation_prompt", "enable_thinking", "reasoning_effort", "preserve_thinking")
                kw = {k: v for k, v in tpl_kwargs.items() if k in allowed}
                kw["tokenize"] = True
                raw_ids = tok.apply_chat_template(messages, **kw)
                ids = [int(x) for x in (raw_ids["input_ids"] if isinstance(raw_ids, dict) else raw_ids)]
                ends_think = bool(
                    ids and (
                        ids[-1] == think_start_id
                        or (len(ids) >= 2 and ids[-2] == think_start_id and ids[-1] == 198)
                    )
                )
            else:
                kw = dict(tpl_kwargs)
                kw["tokenize"] = False
                prompt_str = tok.apply_chat_template(messages, **kw)
                ends_think = prompt_str.rstrip().endswith("<think>")
                ids = None
        if ids is None:
            ids = _tok_encode(prompt_str, add_special_tokens=False)
        with tok_lock:
            _chat_full_lru[cache_key] = (list(ids), ends_think)
            if len(_chat_full_lru) > _LRU_CAP:
                _chat_full_lru.popitem(last=False)
        return ids, ends_think

    _TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
    _FUNC_XML_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
    _PARAM_XML_RE = re.compile(
        r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>(?=\s*(?:<parameter=|</function>|$))",
        re.DOTALL,
    )
    _REAL_PARAM_END_LIVE_RE = re.compile(r"</parameter>(?=\s*(?:<parameter=|</function>))")
    _REAL_PARAM_END_EOF_RE  = re.compile(r"</parameter>(?=\s*(?:<parameter=|</function>|$))")

    def _resolve_schema_types(prop_schema: dict[str, Any] | None) -> set[str]:
        if not isinstance(prop_schema, dict):
            return set()
        t = prop_schema.get("type")
        out: set[str] = {t} if isinstance(t, str) and t else ({str(x) for x in t if isinstance(x, str)} if isinstance(t, list) else set())
        for k in ("anyOf", "oneOf", "allOf"):
            for sub in prop_schema.get(k) or ():
                if isinstance(sub, dict):
                    out |= _resolve_schema_types(sub)
        return out

    def _is_string_schema(prop_schema: dict[str, Any] | None) -> bool:
        types = _resolve_schema_types(prop_schema)
        if not types:
            return False
        non_null = types - {"null"}
        return non_null == {"string"}

    def _coerce_param_value(raw_val: str, prop_schema: dict[str, Any] | None) -> Any:
        val_s = raw_val.strip("\r\n")
        types = _resolve_schema_types(prop_schema) - {"null"}
        if "string" in types and len(types) == 1:
            return val_s
        if "integer" in types and "string" not in types:
            try:
                return int(val_s.strip())
            except ValueError:
                if "number" not in types:
                    return val_s
        if "number" in types and "string" not in types:
            try:
                return float(val_s.strip())
            except ValueError:
                return val_s
        if "boolean" in types and "string" not in types:
            low = val_s.strip().lower()
            if low == "true":
                return True
            if low == "false":
                return False
            return val_s
        if ("object" in types or "array" in types) and "string" not in types:
            try:
                return json.loads(val_s)
            except Exception:
                return val_s
        if "string" in types:
            # Union e.g. string | integer: only parse non-string primitive if explicitly valid, never coerce "null"
            st = val_s.strip()
            if "boolean" in types and st.lower() in ("true", "false"):
                return st.lower() == "true"
            if "integer" in types:
                try:
                    return int(st)
                except ValueError:
                    pass
            if "number" in types:
                try:
                    return float(st)
                except ValueError:
                    pass
            if ("object" in types and st.startswith("{") and st.endswith("}")) or ("array" in types and st.startswith("[") and st.endswith("]")):
                try:
                    return json.loads(st)
                except Exception:
                    pass
            return val_s
        # Schema completely omitted/unknown: safely try JSON for objects/arrays/bools, else keep string
        st = val_s.strip()
        if st in ("true", "false", "null") or (st.startswith("{") and st.endswith("}")) or (st.startswith("[") and st.endswith("]")):
            try:
                return json.loads(st)
            except Exception:
                pass
        return val_s

    def _parse_tool_calls(content_raw: str, tools: list[dict[str, Any]] | None) -> tuple[str | None, list[dict[str, Any]]]:
        """Parse Qwen3.6 XML (<function=...><parameter=...>) AND Hermes JSON (<tool_call>{...}</tool_call>) blocks!"""
        matches = list(_TOOL_CALL_RE.finditer(content_raw))
        used_unclosed_fallback = False
        if not matches and "<tool_call>" in content_raw and "</function>" in content_raw:
            matches = list(re.finditer(r"<tool_call>\s*(<function=.*?</function>)", content_raw, re.DOTALL))
            used_unclosed_fallback = bool(matches)
        if not matches:
            return content_raw, []
        schema_by_name: dict[str, dict[str, Any]] = {}
        for t in (tools or []):
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                props = (fn.get("parameters") or {}).get("properties") or {}
                schema_by_name[str(fn["name"])] = props

        tool_calls: list[dict[str, Any]] = []
        for m in matches:
            inner = m.group(1).strip()
            fm = _FUNC_XML_RE.search(inner)
            if fm:
                fname = fm.group(1).strip()
                fbody = fm.group(2)
                props = schema_by_name.get(fname, {})
                args_dict: dict[str, Any] = {}
                for pm in _PARAM_XML_RE.finditer(fbody):
                    pname = pm.group(1).strip()
                    pval = _coerce_param_value(pm.group(2), props.get(pname))
                    args_dict[pname] = pval
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": fname, "arguments": json.dumps(args_dict, ensure_ascii=False)},
                })
                continue
            # Fallback: Hermes JSON {"name": ..., "arguments": ...}
            try:
                obj = json.loads(inner)
                if isinstance(obj, dict) and "name" in obj:
                    raw_args = obj.get("arguments", {})
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                    tool_calls.append({
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": str(obj["name"]), "arguments": args_str},
                    })
            except Exception:
                pass

        if not tool_calls:
            return content_raw, []
        if used_unclosed_fallback:
            cleaned = re.sub(r"<tool_call>\s*<function=.*?</function>", "", content_raw, flags=re.DOTALL).strip()
        else:
            cleaned = _TOOL_CALL_RE.sub("", content_raw).strip()
        return (cleaned if cleaned else None), tool_calls

    _FUNC_OPEN_RE = re.compile(r"<function=([^>\s]+)>")
    _PARAM_OPEN_RE = re.compile(r"<parameter=([^>\s]+)>")
    _STREAM_STR_FALLBACK_NAMES = frozenset({
        "content", "code", "patch", "command", "filePath", "filepath", "file_path",
        "path", "oldString", "newString", "old_str", "new_str", "text", "query", "prompt",
    })

    class _IncrementalToolStreamer:
        """Real-time OpenAI delta.tool_calls SSE streamer for Qwen4 XML (<function=...><parameter=...>) & Hermes JSON."""

        def __init__(self, tools_spec: list[dict[str, Any]] | None, req_id: str, created: int, model_out: str):
            self.schema_by_name: dict[str, dict[str, Any]] = {}
            for t in (tools_spec or []):
                fn = t.get("function") if isinstance(t, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    props = (fn.get("parameters") or {}).get("properties") or {}
                    self.schema_by_name[str(fn["name"])] = props
            self.req_id = req_id
            self.created = created
            self.model_out = model_out
            self.in_block = False
            self.state = "WAIT_FUNC"
            self.buf = ""
            self.raw_block = ""
            self.unparsed_fallbacks: list[str] = []
            self.tc_index = 0
            self.started_calls = 0
            self.completed_calls = 0
            self.block_started_calls = 0
            self.fname = ""
            self.props: dict[str, Any] = {}
            self.param_count = 0
            self.pname = ""
            self.pschema: dict[str, Any] | None = None
            self.pending_key_json = ""

        def _make_tc_start_sse(self, fname: str) -> str:
            call_id = f"call_{uuid.uuid4().hex[:12]}"
            chunk = {
                "id": self.req_id, "object": "chat.completion.chunk", "created": self.created,
                "model": self.model_out,
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": self.tc_index, "id": call_id, "type": "function",
                    "function": {"name": fname, "arguments": ""},
                }]}, "finish_reason": None}],
            }
            return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        def _make_tc_args_sse(self, args_delta: str) -> str:
            chunk = {
                "id": self.req_id, "object": "chat.completion.chunk", "created": self.created,
                "model": self.model_out,
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": self.tc_index,
                    "function": {"arguments": args_delta},
                }]}, "finish_reason": None}],
            }
            return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        def _make_content_fallback_sse(self, text_delta: str) -> str:
            chunk = {
                "id": self.req_id, "object": "chat.completion.chunk", "created": self.created,
                "model": self.model_out,
                "choices": [{"index": 0, "delta": {"content": text_delta}, "finish_reason": None}],
            }
            return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        @staticmethod
        def _find_param_end_or_safe_flush(buf: str, eof: bool) -> tuple[int, int]:
            """
            Returns (confirmed_end_idx, safe_flush_len):
              - If a real closing `</parameter>` (followed by optional whitespace + `<parameter=`, `</function>`, or EOF)
                is confirmed, returns `(idx_of_close_tag, 0)`.
              - Otherwise returns `(-1, safe_chars_to_flush_as_literal_string)` so literal `"</parameter>"` inside
                written code/files is streamed cleanly without prematurely closing the tool argument!
            """
            rx = _REAL_PARAM_END_EOF_RE if eof else _REAL_PARAM_END_LIVE_RE
            m = rx.search(buf)
            if m is not None:
                return m.start(), 0
            if eof:
                return -1, len(buf)
            # Scan any `</parameter>` occurrence whose trailing suffix could still become `\s*(<parameter=|</function>)`
            tag = "</parameter>"
            search_from = 0
            while True:
                k = buf.find(tag, search_from)
                if k == -1:
                    break
                tail_ws_stripped = buf[k + len(tag):].lstrip()
                if (
                    not tail_ws_stripped
                    or "<parameter=".startswith(tail_ws_stripped)
                    or "</function>".startswith(tail_ws_stripped)
                ):
                    # Hold from up to 2 chars before `k` so `\r\n` or `\n` right before a real `</parameter>` can still be stripped
                    return -1, max(0, k - 2)
                # Definitely literal `"</parameter>"` inside user file/code — keep scanning past it!
                search_from = k + len(tag)
            # Also hold up to 14 trailing chars in case a `</parameter>` tag ( plus `\r\n`) is split across chunks
            return -1, max(0, len(buf) - 14)

        def start_block(self) -> None:
            self.in_block = True
            self.state = "WAIT_FUNC"
            self.buf = ""
            self.raw_block = ""
            self.block_started_calls = 0

        def feed_text(self, text: str, eof: bool = False) -> list[str]:
            if text:
                self.buf += text
                self.raw_block += text
            out: list[str] = []
            while True:
                if self.state == "WAIT_FUNC":
                    m = _FUNC_OPEN_RE.search(self.buf)
                    if m:
                        self.fname = m.group(1).strip()
                        self.props = self.schema_by_name.get(self.fname, {})
                        self.buf = self.buf[m.end():]
                        self.param_count = 0
                        self.started_calls += 1
                        self.block_started_calls += 1
                        out.append(self._make_tc_start_sse(self.fname))
                        self.state = "WAIT_PARAM_OR_END"
                        continue
                    if self.buf.lstrip().startswith("{"):
                        self.state = "HERMES_JSON"
                        break
                    break
                if self.state == "WAIT_PARAM_OR_END":
                    m_p = _PARAM_OPEN_RE.search(self.buf)
                    idx_end = self.buf.find("</function>")
                    if idx_end != -1 and (m_p is None or idx_end < m_p.start()):
                        out.append(self._make_tc_args_sse("{}" if self.param_count == 0 else "}"))
                        self.buf = self.buf[idx_end + len("</function>"):]
                        self.completed_calls += 1
                        self.tc_index += 1
                        self.state = "WAIT_FUNC"
                        continue
                    if m_p is not None:
                        if not eof and (len(self.buf) - m_p.end()) < 2:
                            break
                        self.pname = m_p.group(1).strip()
                        self.pschema = self.props.get(self.pname)
                        pos = m_p.end()
                        if self.buf[pos:pos + 2] == "\r\n":
                            pos += 2
                        elif self.buf[pos:pos + 1] == "\n":
                            pos += 1
                        self.buf = self.buf[pos:]
                        key_json = ('{"' if self.param_count == 0 else ', "') + json.dumps(self.pname, ensure_ascii=False)[1:-1] + '": '
                        is_str = _is_string_schema(self.pschema) or (self.pschema is None and self.pname in _STREAM_STR_FALLBACK_NAMES)
                        if is_str:
                            out.append(self._make_tc_args_sse(key_json + '"'))
                            self.state = "STREAM_STR_PARAM"
                            continue
                        self.pending_key_json = key_json
                        self.state = "BUF_TYPED_PARAM"
                        continue
                    break
                if self.state == "STREAM_STR_PARAM":
                    idx_p, safe_n = self._find_param_end_or_safe_flush(self.buf, eof)
                    if idx_p != -1:
                        raw_seg = self.buf[:idx_p]
                        if raw_seg.endswith("\r\n"):
                            raw_seg = raw_seg[:-2]
                        elif raw_seg.endswith("\n"):
                            raw_seg = raw_seg[:-1]
                        esc = json.dumps(raw_seg, ensure_ascii=False)[1:-1]
                        out.append(self._make_tc_args_sse(esc + '"'))
                        self.buf = self.buf[idx_p + len("</parameter>"):]
                        self.param_count += 1
                        self.state = "WAIT_PARAM_OR_END"
                        continue
                    if safe_n > 0:
                        emit_raw = self.buf[:safe_n]
                        self.buf = self.buf[safe_n:]
                        esc = json.dumps(emit_raw, ensure_ascii=False)[1:-1]
                        if esc:
                            out.append(self._make_tc_args_sse(esc))
                    break
                if self.state == "BUF_TYPED_PARAM":
                    rx = _REAL_PARAM_END_EOF_RE if eof else _REAL_PARAM_END_LIVE_RE
                    m_end = rx.search(self.buf)
                    if m_end is not None:
                        idx_p = m_end.start()
                        raw_val = self.buf[:idx_p]
                        val_obj = _coerce_param_value(raw_val, self.pschema)
                        out.append(self._make_tc_args_sse(self.pending_key_json + json.dumps(val_obj, ensure_ascii=False)))
                        self.buf = self.buf[idx_p + len("</parameter>"):]
                        self.param_count += 1
                        self.state = "WAIT_PARAM_OR_END"
                        continue
                    break
                break
            return out

        def end_block(self) -> list[str]:
            out = self.feed_text("", eof=True)
            if self.state == "HERMES_JSON":
                try:
                    obj = json.loads(self.buf.strip())
                    if isinstance(obj, dict) and "name" in obj:
                        raw_args = obj.get("arguments", {})
                        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                        self.started_calls += 1
                        self.completed_calls += 1
                        self.block_started_calls += 1
                        out.append(self._make_tc_start_sse(str(obj["name"])))
                        if args_str:
                            out.append(self._make_tc_args_sse(args_str))
                        self.tc_index += 1
                except Exception:
                    pass
            if self.block_started_calls == 0 and self.raw_block.strip():
                # M2 Fix: emit unparsed <tool_call> block immediately in exact chronological stream order
                out.append(self._make_content_fallback_sse(self.raw_block))
            self.in_block = False
            self.state = "WAIT_FUNC"
            self.buf = ""
            self.raw_block = ""
            return out

        def finish(self) -> tuple[list[str], bool, str]:
            out: list[str] = []
            if self.in_block:
                if self.state == "HERMES_JSON":
                    out.extend(self.end_block())
                else:
                    out.extend(self.feed_text("", eof=True))
                    if self.state == "STREAM_STR_PARAM":
                        # Close open JSON string + object cleanly if truncated by max_tokens
                        out.append(self._make_tc_args_sse('"}'))
                    elif self.state == "WAIT_PARAM_OR_END" and self.block_started_calls > 0 and self.completed_calls < self.started_calls:
                        out.append(self._make_tc_args_sse("{}" if self.param_count == 0 else "}"))
                    elif self.block_started_calls == 0 and self.raw_block.strip():
                        out.append(self._make_content_fallback_sse(self.raw_block))
                    self.in_block = False
            all_clean = self.started_calls > 0 and self.started_calls == self.completed_calls
            return out, all_clean, "".join(self.unparsed_fallbacks)

    def _extract_sampling(req: dict[str, Any]) -> tuple[float, float, int, int, int, float]:
        temp_raw = req.get("temperature", None)
        # Match Qwen3.6 thinking defaults (0.6, top_p=0.95, top_k=20) when omitted/null;
        # still honor explicit temperature=0 for greedy requests!
        temp = 0.6 if temp_raw is None else float(temp_raw)
        top_p_raw = req.get("top_p", None)
        top_k_raw = req.get("top_k", None)
        if temp > 0.0:
            top_p = float(top_p_raw) if top_p_raw is not None else 0.95
            top_k = int(top_k_raw) if top_k_raw is not None else 20
        else:
            top_p = 1.0
            top_k = 0
        seed_raw = req.get("seed", None)
        seed = int(seed_raw) & 0xFFFFFFFFFFFFFFFF if seed_raw is not None else (int(time.time_ns()) & 0xFFFFFFFFFFFFFFFF)
        rsm_str = str(req.get("rsm", default_rsm)).lower()
        rsm_mode = 1 if rsm_str == "standard" else 0
        pp_raw = req.get("presence_penalty", None)
        if pp_raw is not None:
            presence_penalty = float(pp_raw)
        else:
            presence_penalty = 0.0
        return temp, top_p, top_k, seed, rsm_mode, presence_penalty

    def _split_qwen3_reasoning(gen_ids: list[int], prompt_ends_with_think: bool, preserve_tool_tags: bool = False) -> tuple[str | None, str]:
        def _dec_content(ids: list[int]) -> str:
            if not preserve_tool_tags:
                return _tok_decode(ids, skip_special_tokens=True)
            # Keep <tool_call> / </tool_call> tags intact while stripping EOS / <|im_end|>!
            filtered = [t for t in ids if t not in (eos_id, 248044, 248046)]
            return _tok_decode(filtered, skip_special_tokens=False)

        if think_end_id in gen_ids:
            idx = gen_ids.index(think_end_id)
            r_ids = [t for t in gen_ids[:idx] if t != think_start_id]
            c_ids = gen_ids[idx + 1:]
            return _tok_decode(r_ids, skip_special_tokens=True).strip("\n"), _dec_content(c_ids).lstrip("\n")
        if prompt_ends_with_think:
            return _tok_decode(gen_ids, skip_special_tokens=True), ""
        return None, _dec_content(gen_ids)

    def _is_title_gen_request(messages: list[dict[str, Any]], tools: Any) -> bool:
        """Detect OpenChamber/OpenCode background session title-generator prompts cleanly."""
        if tools or not messages or len(messages) > 3:
            return False
        total_chars = sum(len(str(m.get("content", ""))) for m in messages if isinstance(m, dict))
        if total_chars > 4000:
            return False
        sys_txt = " ".join(
            str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "system"
        ).lower()
        if not sys_txt:
            return False
        if "title generator" in sys_txt:
            return True
        if "title" in sys_txt and any(
            k in sys_txt
            for k in (
                "50 characters",
                "concise title",
                "short title",
                "brief title",
                "session title",
                "conversation title",
                "generate a title",
                "generate a brief",
                "generate a short",
                "title for this",
                "title for the",
                "summarize",
                "no quotes",
                "one line",
            )
        ):
            return True
        return False

    def _hash_cache_salt(req: dict[str, Any]) -> int:
        cs = req.get("cache_salt")
        if cs is None:
            return 0
        cs_s = str(cs)
        if not cs_s:
            return 0
        return int.from_bytes(hashlib.blake2b(cs_s.encode("utf-8"), digest_size=8).digest(), "little") | 1

    def _start_ipc_batch_queue(
        prompt_ids: list[int],
        max_tokens: int,
        temp: float,
        top_p: float,
        top_k: int,
        seed: int,
        rsm_mode: int,
        priority: int = 0,
        yield_ms: float = 0.0,
        presence_penalty: float = 0.0,
        req_eos_id: int | None = None,
        cache_salt_u64: int = 0,
        flags: int = 0,
    ):
        q: queue.Queue = queue.Queue()
        cancelled = threading.Event()
        sock_box: list[socket.socket | None] = [None]
        eff_eos = int(req_eos_id) if req_eos_id is not None else eos_id

        def _abort_ipc_sock() -> None:
            cancelled.set()
            s_cur = sock_box[0]
            if s_cur is not None:
                try:
                    s_cur.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass

        def _ipc_reader():
            try:
                if yield_ms > 0.0:
                    time.sleep(yield_ms / 1000.0)
                if cancelled.is_set():
                    q.put((None, None))
                    return
                wait_ms, active_now = slot_pool.acquire(priority=priority)
                metrics.note_concurrency(active_now)
                saw_batch = active_now >= 2
                try:
                    if cancelled.is_set():
                        return
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.settimeout(30.0)
                    s.connect(sock_path)
                    sock_box[0] = s
                    try:
                        hdr = struct.pack(
                            REQ_HDR_FMT,
                            max_tokens,
                            float(temp),
                            float(top_p),
                            int(top_k),
                            int(seed),
                            eff_eos & 0xFFFFFFFF,
                            int(rsm_mode),
                            len(prompt_ids),
                            float(presence_penalty),
                            int(cache_salt_u64) & 0xFFFFFFFFFFFFFFFF,
                            int(flags) & 0xFFFFFFFF,
                        )
                        payload = struct.pack(f"<{len(prompt_ids)}i", *prompt_ids)
                        s.sendall(hdr + payload)
                        s.settimeout(0.05)
                        rx_buf = bytearray()
                        done_pkt = None
                        while done_pkt is None:
                            if cancelled.is_set():
                                raise ConnectionAbortedError("Client disconnected")
                            try:
                                chunk = s.recv(4096)
                            except socket.timeout:
                                continue
                            if not chunk:
                                raise ConnectionError("IPC socket closed unexpectedly")
                            rx_buf.extend(chunk)
                            n_avail = len(rx_buf) // TOK_PKT_SIZE
                            if n_avail == 0:
                                continue
                            if max_batch > 1:
                                cur_act, _ = slot_pool.snapshot()
                                if cur_act >= 2:
                                    saw_batch = True
                                    metrics.note_concurrency(cur_act)
                            burst: list[int] = []
                            consumed = 0
                            for i in range(n_avail):
                                off = i * TOK_PKT_SIZE
                                tid, prefill_ms, step_ms = struct.unpack_from(TOK_PKT_FMT, rx_buf, off)
                                consumed = off + TOK_PKT_SIZE
                                if tid < 0:
                                    done_pkt = (prefill_ms, step_ms)
                                    break
                                burst.append(tid)
                            del rx_buf[:consumed]
                            if burst and not cancelled.is_set():
                                q.put((1, burst))
                        prefill_ms, step_ms = done_pkt
                        while len(rx_buf) < STATS_PKT_SIZE:
                            if cancelled.is_set():
                                raise ConnectionAbortedError("Client disconnected")
                            try:
                                chunk = s.recv(max(4096, STATS_PKT_SIZE - len(rx_buf)))
                            except socket.timeout:
                                continue
                            if not chunk:
                                raise ConnectionError("IPC socket closed before stats")
                            rx_buf.extend(chunk)
                        vals = struct.unpack_from(STATS_PKT_FMT, rx_buf, 0)
                        del rx_buf[:STATS_PKT_SIZE]
                        prompt_lps: list[float] | None = None
                        if flags & 1:
                            while len(rx_buf) < 4:
                                if cancelled.is_set():
                                    raise ConnectionAbortedError("Client disconnected")
                                try:
                                    chunk = s.recv(65536)
                                except socket.timeout:
                                    continue
                                if not chunk:
                                    raise ConnectionError("IPC socket closed before n_lps")
                                rx_buf.extend(chunk)
                            (n_lps,) = struct.unpack_from("<I", rx_buf, 0)
                            need_lp_bytes = 4 + 4 * n_lps
                            while len(rx_buf) < need_lp_bytes:
                                if cancelled.is_set():
                                    raise ConnectionAbortedError("Client disconnected")
                                try:
                                    chunk = s.recv(min(262144, need_lp_bytes - len(rx_buf)))
                                except socket.timeout:
                                    continue
                                if not chunk:
                                    raise ConnectionError("IPC socket closed before prompt_lps")
                                rx_buf.extend(chunk)
                            prompt_lps = list(struct.unpack_from(f"<{n_lps}f", rx_buf, 4)) if n_lps > 0 else []
                        stats = {
                            "prefill_ms": prefill_ms,
                            "decode_ms": step_ms,
                            "wait_ms": wait_ms,
                            "saw_batch": saw_batch,
                            "draft_steps": vals[0],
                            "draft_tokens": vals[1],
                            "accepted_tokens": vals[2],
                            "prefix_queries": vals[3],
                            "prefix_hits": vals[4],
                            "sam_bypass_steps": vals[5],
                            "accepted_per_pos": list(vals[6:30]),
                            "prompt_lps": prompt_lps,
                        }
                    finally:
                        sock_box[0] = None
                        try:
                            s.shutdown(socket.SHUT_RDWR)
                        except Exception:
                            pass
                        s.close()
                        if cancelled.is_set():
                            # Brief 20ms grace so C++ Rank 0 observes socket EOF and exits generate() before next request enters
                            time.sleep(0.02)
                finally:
                    slot_pool.release()
                if not cancelled.is_set():
                    q.put((-1, stats))
            except (ConnectionAbortedError, OSError):
                if not cancelled.is_set():
                    q.put((-2, ConnectionError("IPC socket aborted")))
            except Exception as exc:
                if not cancelled.is_set():
                    q.put((-2, exc))
            finally:
                q.put((None, None))

        t = threading.Thread(target=_ipc_reader, daemon=True)
        t.start()
        return q, _abort_ipc_sock

    def stream_ipc_token_batches(
        prompt_ids: list[int],
        max_tokens: int,
        temp: float,
        top_p: float,
        top_k: int,
        seed: int,
        rsm_mode: int,
        priority: int = 0,
        yield_ms: float = 0.0,
        presence_penalty: float = 0.0,
        req_eos_id: int | None = None,
        cache_salt_u64: int = 0,
        flags: int = 0,
    ):
        q, abort_fn = _start_ipc_batch_queue(
            prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
            priority=priority, yield_ms=yield_ms, presence_penalty=presence_penalty,
            req_eos_id=req_eos_id, cache_salt_u64=cache_salt_u64, flags=flags,
        )
        try:
            while True:
                code, payload = q.get()
                if code is None:
                    break
                if code == -2:
                    raise payload
                yield (code, payload)
                if code < 0:
                    break
        finally:
            abort_fn()

    async def stream_ipc_token_batches_async(
        raw_request: Request,
        prompt_ids: list[int],
        max_tokens: int,
        temp: float,
        top_p: float,
        top_k: int,
        seed: int,
        rsm_mode: int,
        priority: int = 0,
        yield_ms: float = 0.0,
        presence_penalty: float = 0.0,
        req_eos_id: int | None = None,
        cache_salt_u64: int = 0,
        flags: int = 0,
    ):
        q, abort_fn = _start_ipc_batch_queue(
            prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
            priority=priority, yield_ms=yield_ms, presence_penalty=presence_penalty,
            req_eos_id=req_eos_id, cache_salt_u64=cache_salt_u64, flags=flags,
        )
        try:
            while True:
                try:
                    code, payload = q.get_nowait()
                except queue.Empty:
                    if await raw_request.is_disconnected():
                        abort_fn()
                        return
                    await asyncio.sleep(0.0005)
                    continue
                if code is None:
                    break
                if code == -2:
                    raise payload
                if await raw_request.is_disconnected():
                    abort_fn()
                    return
                yield (code, payload)
                if code < 0:
                    break
        finally:
            abort_fn()

    def stream_ipc_tokens(
        prompt_ids: list[int],
        max_tokens: int,
        temp: float,
        top_p: float,
        top_k: int,
        seed: int,
        rsm_mode: int,
        priority: int = 0,
        yield_ms: float = 0.0,
        presence_penalty: float = 0.0,
        req_eos_id: int | None = None,
        cache_salt_u64: int = 0,
        flags: int = 0,
    ):
        for code, payload in stream_ipc_token_batches(
            prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
            priority=priority, yield_ms=yield_ms, presence_penalty=presence_penalty,
            req_eos_id=req_eos_id, cache_salt_u64=cache_salt_u64, flags=flags,
        ):
            if code < 0:
                yield (-1, payload)
                break
            for tid in payload:
                yield (tid, None)

    @app.get("/health")
    def health():
        active_now, waiting_now = slot_pool.snapshot()
        return {
            "status": "ok",
            "model": served_model_name,
            "ipc_sock": sock_path,
            "max_batch": max_batch,
            "active_requests": active_now,
            "waiting_requests": waiting_now,
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics():
        active_now, waiting_now = slot_pool.snapshot()
        return PlainTextResponse(metrics.render_prometheus(active_now, waiting_now), media_type="text/plain; version=0.0.4")

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [{"id": served_model_name, "object": "model", "owned_by": "aldrise-q4-engine"}],
        }

    @app.post("/tokenize")
    @app.post("/v1/tokenize")
    def tokenize_endpoint(req: dict[str, Any] = Body(...)):
        prompt = req.get("prompt") if "prompt" in req else req.get("content", "")
        add_special = bool(req.get("add_special_tokens", req.get("add_special", False)))
        if isinstance(prompt, list):
            prompt = "".join(str(p) for p in prompt if isinstance(p, str))
        ids = [int(x) for x in _tok_encode(str(prompt), add_special_tokens=add_special)]
        return {"tokens": ids, "count": len(ids), "n_tokens": len(ids), "max_model_len": max_ctx}

    def _build_usage(plen: int, glen: int, st: dict[str, Any]) -> dict[str, Any]:
        cached = int(st.get("prefix_hits", 0))
        return {
            "prompt_tokens": plen,
            "completion_tokens": glen,
            "total_tokens": plen + glen,
            "prompt_tokens_details": {"cached_tokens": cached},
            "draft_steps": st.get("draft_steps", 0),
            "draft_tokens": st.get("draft_tokens", 0),
            "accepted_tokens": st.get("accepted_tokens", 0),
            "prefix_cache_hits": cached,
        }

    def _extract_max_tokens(req: dict[str, Any], default_max: int) -> int:
        val = req.get("max_completion_tokens")
        if val is None:
            val = req.get("max_tokens")
        if val is None:
            return default_max
        try:
            iv = int(val)
            return iv if iv > 0 else default_max
        except Exception:
            return default_max

    @app.post("/v1/completions")
    def completions(raw_request: Request, req: dict[str, Any] = Body(...)):
        prompt = req.get("prompt", "")
        max_tokens = _extract_max_tokens(req, 4096)
        temp, top_p, top_k, seed, rsm_mode, presence_penalty = _extract_sampling(req)
        stream = bool(req.get("stream", False))
        ignore_eos = bool(req.get("ignore_eos", False))
        req_eos = 0x7FFFFFFF if ignore_eos else eos_id
        skip_special = False if (ignore_eos and "skip_special_tokens" not in req) else bool(req.get("skip_special_tokens", True))
        cache_salt_u64 = _hash_cache_salt(req)
        want_echo = bool(req.get("echo", False))
        raw_plp = req.get("prompt_logprobs", None)
        want_prompt_lp_field = raw_plp is not None
        if want_prompt_lp_field:
            if isinstance(raw_plp, bool):
                raise HTTPException(status_code=400, detail="prompt_logprobs must be an integer >= 0")
            try:
                plp_k = int(raw_plp)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail="prompt_logprobs must be an integer >= 0")
            if plp_k < 0:
                raise HTTPException(status_code=400, detail="prompt_logprobs must be >= 0")
            if plp_k > 0:
                raise HTTPException(status_code=501, detail="top-N prompt_logprobs > 0 is not supported; use prompt_logprobs=0")
        want_lps = (want_echo and req.get("logprobs") is not None) or want_prompt_lp_field
        flags = 1 if want_lps else 0
        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
            prompt_ids = [int(x) for x in prompt]
            prompt_str_orig = None
        else:
            if isinstance(prompt, list):
                prompt = prompt[0] if prompt else ""
            prompt_str_orig = str(prompt)
            prompt_ids = [int(x) for x in _tok_encode(prompt_str_orig, add_special_tokens=bool(req.get("add_special_tokens", False)))]
        if not prompt_ids:
            prompt_ids = [eos_id]
        if len(prompt_ids) >= max_ctx:
            raise HTTPException(
                status_code=400,
                detail=f"prompt_tokens ({len(prompt_ids)}) exceeds engine max_ctx ({max_ctx}); at least 1 output token slot is required.",
            )
        max_tokens = max(1, min(max_tokens, max_ctx - len(prompt_ids)))

        if not stream:
            gen_ids = []
            stats: dict[str, Any] = {}
            for tid, st in stream_ipc_tokens(
                prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
                presence_penalty=presence_penalty, req_eos_id=req_eos,
                cache_salt_u64=cache_salt_u64, flags=flags,
            ):
                if tid < 0:
                    stats = st or {}
                else:
                    gen_ids.append(tid)
            metrics.record(len(prompt_ids), len(gen_ids), stats, saw_batch=bool(stats.get("saw_batch", False)))
            gen_text = _tok_decode(gen_ids, skip_special_tokens=skip_special)
            if want_echo:
                p_txt = prompt_str_orig if prompt_str_orig is not None else _tok_decode(prompt_ids, skip_special_tokens=False)
                text = p_txt + gen_text
            else:
                text = gen_text
            fin_reason = "stop" if (not ignore_eos and gen_ids and gen_ids[-1] in (eos_id, 248044, 248046)) else "length"
            choice_obj: dict[str, Any] = {"index": 0, "text": text, "finish_reason": fin_reason}
            if want_lps:
                plps = stats.get("prompt_lps") or []
                if want_echo and req.get("logprobs") is not None:
                    tok_lps: list[float | None] = [None] + [
                        float(x) for x in plps[1:len(prompt_ids) + len(gen_ids)]
                    ]
                    choice_obj["logprobs"] = {"token_logprobs": tok_lps}
                if want_prompt_lp_field:
                    choice_obj["prompt_logprobs"] = [None] + [
                        {str(prompt_ids[i]): {"logprob": float(plps[i])}}
                        for i in range(1, min(len(prompt_ids), len(plps)))
                    ]
            return JSONResponse({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": req.get("model", served_model_name),
                "choices": [choice_obj],
                "usage": _build_usage(len(prompt_ids), len(gen_ids), stats),
            })

        async def sse_gen():
            gen_ids = []
            async for code, payload in stream_ipc_token_batches_async(
                raw_request, prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
                presence_penalty=presence_penalty, req_eos_id=req_eos,
                cache_salt_u64=cache_salt_u64,
            ):
                if code < 0:
                    stats = payload or {}
                    metrics.record(len(prompt_ids), len(gen_ids), stats, saw_batch=bool(stats.get("saw_batch", False)))
                    fin_reason = "stop" if (not ignore_eos and gen_ids and gen_ids[-1] in (eos_id, 248044, 248046)) else "length"
                    fin_chunk = {
                        "id": req_id, "object": "text_completion", "created": created,
                        "model": req.get("model", served_model_name),
                        "choices": [{"index": 0, "text": "", "finish_reason": fin_reason}],
                    }
                    yield f"data: {json.dumps(fin_chunk)}\n\n"
                    usage_chunk = {
                        "id": req_id, "object": "text_completion", "created": created,
                        "model": req.get("model", served_model_name), "choices": [],
                        "usage": _build_usage(len(prompt_ids), len(gen_ids), stats),
                    }
                    yield f"data: {json.dumps(usage_chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                    break
                for tid in payload:
                    gen_ids.append(tid)
                    delta = _tok_decode([tid], skip_special_tokens=skip_special)
                    if not delta and ignore_eos:
                        delta = " "
                    chunk = {
                        "id": req_id, "object": "text_completion", "created": created,
                        "model": req.get("model", served_model_name),
                        "choices": [{"index": 0, "text": delta, "token_ids": [tid], "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    def _normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        norm: list[dict[str, Any]] = []
        for m in messages:
            if not isinstance(m, dict):
                norm.append(m)
                continue
            nm = dict(m)
            content = nm.get("content")
            if content is None:
                nm["content"] = ""
            elif isinstance(content, list):
                parts = []
                for p in content:
                    if isinstance(p, dict) and p.get("type") == "text":
                        parts.append(str(p.get("text", "")))
                    elif isinstance(p, str):
                        parts.append(p)
                nm["content"] = "".join(parts)
            # Bridge OpenAI/vLLM "reasoning" field to HuggingFace Qwen3.6 Jinja "reasoning_content"
            if "reasoning_content" not in nm and isinstance(nm.get("reasoning"), str):
                nm["reasoning_content"] = nm["reasoning"]
            # Coerce OpenAI JSON-string tool_call arguments to dicts so Jinja `|items` works cleanly
            tcs = nm.get("tool_calls")
            if isinstance(tcs, list):
                new_tcs = []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        new_tcs.append(tc)
                        continue
                    ntc = dict(tc)
                    fn = ntc.get("function")
                    if isinstance(fn, dict):
                        nfn = dict(fn)
                        args = nfn.get("arguments")
                        if isinstance(args, str):
                            try:
                                parsed = json.loads(args) if args.strip() else {}
                                if isinstance(parsed, dict):
                                    nfn["arguments"] = parsed
                            except Exception:
                                nfn["arguments"] = {}
                        elif args is None:
                            nfn["arguments"] = {}
                        ntc["function"] = nfn
                    new_tcs.append(ntc)
                nm["tool_calls"] = new_tcs
            norm.append(nm)
        return norm

    @app.post("/v1/chat/completions")
    def chat_completions(raw_request: Request, req: dict[str, Any] = Body(...)):
        messages = _normalize_messages_for_template(req.get("messages", []))
        tools = req.get("tools", None)
        tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        extra_tpl = req.get("chat_template_kwargs")
        explicit_think: bool | None = None
        if isinstance(extra_tpl, dict):
            tpl_kwargs.update(extra_tpl)
            if "enable_thinking" in extra_tpl:
                explicit_think = bool(extra_tpl["enable_thinking"])
        re_raw = str(req.get("reasoning_effort", "")).strip().lower()
        if explicit_think is None:
            if "enable_thinking" in req and req["enable_thinking"] is not None:
                explicit_think = bool(req["enable_thinking"])
                tpl_kwargs["enable_thinking"] = explicit_think
            elif isinstance(req.get("thinking"), dict) and req["thinking"].get("type") == "disabled":
                explicit_think = False
                tpl_kwargs["enable_thinking"] = False
            elif re_raw in ("none", "off", "disabled"):
                explicit_think = False
                tpl_kwargs["enable_thinking"] = False
                if is_qwen4_native:
                    tpl_kwargs["reasoning_effort"] = "off"
            elif re_raw in ("xhigh", "high", "low") and is_qwen4_native:
                tpl_kwargs["reasoning_effort"] = re_raw
            elif re_raw == "medium" and is_qwen4_native:
                tpl_kwargs["reasoning_effort"] = "high"

        is_title_gen = _is_title_gen_request(messages, tools)
        if is_title_gen and explicit_think is None:
            tpl_kwargs["enable_thinking"] = False
            if is_qwen4_native:
                tpl_kwargs["reasoning_effort"] = "off"

        # V5.4.5 Fix: Reconcile conflicting enable_thinking + reasoning_effort so Qwen4 native tokenizer never throws HTTP 500!
        if is_qwen4_native:
            if tpl_kwargs.get("enable_thinking") is False:
                tpl_kwargs["reasoning_effort"] = "off"
            elif str(tpl_kwargs.get("reasoning_effort", "")).lower() in ("low", "high", "xhigh"):
                tpl_kwargs["enable_thinking"] = True

        if tools:
            tpl_kwargs["tools"] = tools
        prompt_ids, prompt_ends_with_think = _tok_chat_encode(messages, tpl_kwargs)
        if len(prompt_ids) >= max_ctx:
            raise HTTPException(
                status_code=400,
                detail=f"prompt_tokens ({len(prompt_ids)}) exceeds engine max_ctx ({max_ctx}); at least 1 output token slot is required.",
            )
        max_tokens = _extract_max_tokens(req, 16384)
        if is_title_gen:
            max_tokens = min(max_tokens, 64)
        max_tokens = max(1, min(max_tokens, max_ctx - len(prompt_ids)))
        temp, top_p, top_k, seed, rsm_mode, presence_penalty = _extract_sampling(req)
        stream = bool(req.get("stream", False))
        ignore_eos = bool(req.get("ignore_eos", False))
        req_eos = 0x7FFFFFFF if ignore_eos else eos_id
        cache_salt_u64 = _hash_cache_salt(req)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        req_priority = 1 if is_title_gen else 0
        req_yield_ms = 50.0 if is_title_gen else 0.0
        eff_re = re_raw or str(tpl_kwargs.get("reasoning_effort", "")).strip().lower()
        chat_flags = 2 if eff_re == "low" else 0

        if not stream:
            gen_ids = []
            stats: dict[str, Any] = {}
            for tid, st in stream_ipc_tokens(
                prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
                priority=req_priority, yield_ms=req_yield_ms, presence_penalty=presence_penalty,
                req_eos_id=req_eos, cache_salt_u64=cache_salt_u64, flags=chat_flags,
            ):
                if tid < 0:
                    stats = st or {}
                else:
                    gen_ids.append(tid)
            metrics.record(len(prompt_ids), len(gen_ids), stats, saw_batch=bool(stats.get("saw_batch", False)))
            reasoning, content_raw = _split_qwen3_reasoning(gen_ids, prompt_ends_with_think, preserve_tool_tags=bool(tools))
            content_clean, tool_calls = _parse_tool_calls(content_raw, tools)
            msg: dict[str, Any] = {"role": "assistant", "content": content_clean}
            if reasoning is not None:
                msg["reasoning_content"] = reasoning
            if tool_calls and not ignore_eos:
                msg["tool_calls"] = tool_calls
                finish_reason = "tool_calls"
            else:
                finish_reason = "stop" if (not ignore_eos and gen_ids and gen_ids[-1] in (eos_id, 248044, 248046)) else "length"
            return JSONResponse({
                "id": req_id, "object": "chat.completion", "created": created,
                "model": req.get("model", served_model_name),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": _build_usage(len(prompt_ids), len(gen_ids), stats),
            })

        async def sse_gen():
            gen_ids: list[int] = []
            content_ids: list[int] = []
            in_think = prompt_ends_with_think
            utf8_buf: list[int] = []
            tc_utf8_buf: list[int] = []
            model_out = req.get("model", served_model_name)
            tc_streamer = _IncrementalToolStreamer(tools, req_id, created, model_out) if (tools and not ignore_eos) else None
            stop_set = () if ignore_eos else (eos_id, 248044, 248046)

            def _make_delta_sse(delta_str: str, is_think_phase: bool) -> str:
                delta_obj = {"reasoning_content": delta_str} if is_think_phase else {"content": delta_str}
                chunk = {
                    "id": req_id, "object": "chat.completion.chunk", "created": created,
                    "model": model_out,
                    "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                }
                return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            def _decode_step_utf8(buf: list[int], force: bool = False) -> list[str]:
                if not buf:
                    return []
                if len(buf) == 1 or force:
                    s_out = _tok_decode(buf, skip_special_tokens=True)
                    if not force and s_out.endswith("\ufffd") and len(buf) < 6:
                        return []
                    buf.clear()
                    return [s_out] if s_out else []
                s_out = _tok_decode(buf, skip_special_tokens=True)
                if not s_out.endswith("\ufffd"):
                    buf.clear()
                    return [s_out] if s_out else []
                pending = list(buf)
                buf.clear()
                pieces: list[str] = []
                for tid_i in pending:
                    buf.append(tid_i)
                    ds_i = _tok_decode(buf, skip_special_tokens=True)
                    if ds_i.endswith("\ufffd") and len(buf) < 6:
                        continue
                    buf.clear()
                    if ds_i:
                        pieces.append(ds_i)
                return pieces

            def _flush_utf8_buf(force: bool = False) -> list[str]:
                return [_make_delta_sse(s, in_think) for s in _decode_step_utf8(utf8_buf, force=force)]

            def _flush_tc_utf8_buf(force: bool = False) -> list[str]:
                if tc_streamer is None:
                    return []
                frames: list[str] = []
                for piece in _decode_step_utf8(tc_utf8_buf, force=force):
                    frames.extend(tc_streamer.feed_text(piece))
                return frames

            async for code, payload in stream_ipc_token_batches_async(
                raw_request, prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
                priority=req_priority, yield_ms=req_yield_ms, presence_penalty=presence_penalty,
                req_eos_id=req_eos, cache_salt_u64=cache_salt_u64, flags=chat_flags,
            ):
                if code < 0:
                    for frm in _flush_utf8_buf(force=True):
                        yield frm
                    for frm in _flush_tc_utf8_buf(force=True):
                        yield frm
                    stats = payload or {}
                    metrics.record(len(prompt_ids), len(gen_ids), stats, saw_batch=bool(stats.get("saw_batch", False)))
                    d_ms = float(stats.get("decode_ms", 0.0))
                    p_ms = float(stats.get("prefill_ms", 0.0))
                    w_ms = float(stats.get("wait_ms", 0.0))
                    ds = max(1, int(stats.get("draft_steps", 0)))
                    dec_tps = (len(gen_ids) * 1000.0 / d_ms) if d_ms > 0 else 0.0
                    print(
                        f"[chat_sse] pt={len(prompt_ids)} ct={len(gen_ids)} temp={temp:.2f} top_k={top_k} pp={presence_penalty:.2f} "
                        f"wait={w_ms/1000.0:.2f}s prefill={p_ms/1000.0:.2f}s dec={d_ms/1000.0:.2f}s dec_tok_s={dec_tps:.1f} "
                        f"tok/st={len(gen_ids)/ds:.2f} cache_hits={stats.get('prefix_hits', 0)} sam={stats.get('sam_bypass_steps', 0)} "
                        f"batched={int(bool(stats.get('saw_batch', False)))} title_fast={int(is_title_gen)}",
                        flush=True,
                    )
                    hit_eos_stop = bool(gen_ids and gen_ids[-1] in stop_set)
                    finish_reason = "stop" if hit_eos_stop else "length"
                    if tc_streamer is not None:
                        tc_end_frames, tc_all_clean, tc_fallback = tc_streamer.finish()
                        for frm in tc_end_frames:
                            yield frm
                        if tc_all_clean and hit_eos_stop:
                            finish_reason = "tool_calls"
                        elif tc_streamer.started_calls == 0 and tc_fallback:
                            yield _make_delta_sse(tc_fallback, False)
                    fin_chunk = {
                        "id": req_id, "object": "chat.completion.chunk", "created": created,
                        "model": model_out,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    yield f"data: {json.dumps(fin_chunk)}\n\n"
                    usage_chunk = {
                        "id": req_id, "object": "chat.completion.chunk", "created": created,
                        "model": model_out, "choices": [],
                        "usage": _build_usage(len(prompt_ids), len(gen_ids), stats),
                    }
                    yield f"data: {json.dumps(usage_chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                    break

                burst: list[int] = payload
                # Fast path A: pure interior <tool_call> step -> stream delta.tool_calls[i].function.arguments live!
                if tc_streamer is not None and tc_streamer.in_block and all(
                    t != tool_call_end_id and t not in stop_set for t in burst
                ):
                    gen_ids.extend(burst)
                    content_ids.extend(burst)
                    tc_utf8_buf.extend(burst)
                    for frm in _flush_tc_utf8_buf():
                        yield frm
                    continue

                # Fast path B: pure interior think/content step with no phase/tool control tokens!
                if (tc_streamer is None or not tc_streamer.in_block) and all(
                    t != think_start_id and t != think_end_id and (tc_streamer is None or t != tool_call_start_id)
                    for t in burst
                ):
                    if not gen_ids and len(burst) >= 2:
                        gen_ids.append(burst[0])
                        if not in_think:
                            content_ids.append(burst[0])
                        utf8_buf.append(burst[0])
                        for frm in _flush_utf8_buf():
                            yield frm
                        burst = burst[1:]
                    gen_ids.extend(burst)
                    if not in_think:
                        content_ids.extend(burst)
                    utf8_buf.extend(burst)
                    for frm in _flush_utf8_buf():
                        yield frm
                    continue

                for tid in burst:
                    gen_ids.append(tid)
                    if tc_streamer is not None and tc_streamer.in_block:
                        content_ids.append(tid)
                        if tid == tool_call_end_id:
                            for frm in _flush_tc_utf8_buf(force=True):
                                yield frm
                            for frm in tc_streamer.end_block():
                                yield frm
                            continue
                        if tid in stop_set:
                            for frm in _flush_tc_utf8_buf(force=True):
                                yield frm
                            continue
                        tc_utf8_buf.append(tid)
                        continue
                    if tid == think_start_id:
                        for frm in _flush_utf8_buf(force=True):
                            yield frm
                        in_think = True
                        continue
                    if tid == think_end_id:
                        for frm in _flush_utf8_buf(force=True):
                            yield frm
                        in_think = False
                        continue
                    if not in_think:
                        content_ids.append(tid)
                        if tc_streamer is not None and tid == tool_call_start_id:
                            for frm in _flush_utf8_buf(force=True):
                                yield frm
                            tc_streamer.start_block()
                            continue
                    utf8_buf.append(tid)
                for frm in _flush_utf8_buf():
                    yield frm
                for frm in _flush_tc_utf8_buf():
                    yield frm

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    # =========================================================================
    # Wave A6: Native Anthropic Messages API (/v1/messages & /v1/messages/count_tokens)
    # Zero-proxy support for Claude Code (ANTHROPIC_BASE_URL=http://<spark>:8014 claude)
    # =========================================================================
    def _convert_anthropic_request(req: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any], bool]:
        oai_msgs: list[dict[str, Any]] = []
        sys_raw = req.get("system")
        if isinstance(sys_raw, str) and sys_raw:
            oai_msgs.append({"role": "system", "content": sys_raw})
        elif isinstance(sys_raw, list):
            sys_parts = [
                str(b.get("text", ""))
                for b in sys_raw
                if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
            ]
            sys_joined = "\n\n".join(p for p in sys_parts if p)
            if sys_joined:
                oai_msgs.append({"role": "system", "content": sys_joined})

        raw_msgs = req.get("messages")
        if not isinstance(raw_msgs, list):
            raise HTTPException(status_code=400, detail={"type": "error", "error": {"type": "invalid_request_error", "message": "messages array required"}})

        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "user"))
            content = m.get("content")
            if content is None:
                oai_msgs.append({"role": role, "content": ""})
                continue
            if isinstance(content, str):
                oai_msgs.append({"role": role, "content": content})
                continue
            if not isinstance(content, list):
                oai_msgs.append({"role": role, "content": json.dumps(content, ensure_ascii=False)})
                continue

            if role == "assistant":
                txt_parts: list[str] = []
                think_parts: list[str] = []
                tcs: list[dict[str, Any]] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt == "text":
                        txt_parts.append(str(blk.get("text", "")))
                    elif bt == "thinking":
                        think_parts.append(str(blk.get("thinking", "")))
                    elif bt == "tool_use":
                        inp = blk.get("input", {})
                        if isinstance(inp, str):
                            try:
                                parsed_inp = json.loads(inp) if inp.strip() else {}
                                inp_dict = parsed_inp if isinstance(parsed_inp, dict) else {"value": parsed_inp}
                            except Exception:
                                inp_dict = {}
                        elif isinstance(inp, dict):
                            inp_dict = inp
                        else:
                            inp_dict = {}
                        tcs.append({
                            "id": str(blk.get("id") or f"toolu_{uuid.uuid4().hex[:16]}"),
                            "type": "function",
                            "function": {"name": str(blk.get("name", "")), "arguments": inp_dict},
                        })
                amsg: dict[str, Any] = {"role": "assistant", "content": "".join(txt_parts)}
                if think_parts:
                    amsg["reasoning_content"] = "".join(think_parts)
                if tcs:
                    amsg["tool_calls"] = tcs
                oai_msgs.append(amsg)
            else:
                user_parts: list[str] = []
                emitted_tool = False
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt == "tool_result":
                        trc = blk.get("content")
                        if isinstance(trc, str):
                            tr_txt = trc
                        elif isinstance(trc, list):
                            tr_txt = "\n".join(
                                str(sb.get("text", ""))
                                for sb in trc
                                if isinstance(sb, dict) and sb.get("type") == "text"
                            )
                        elif trc is None:
                            tr_txt = ""
                        else:
                            tr_txt = json.dumps(trc, ensure_ascii=False)
                        if blk.get("is_error") and tr_txt and not tr_txt.startswith("Error:"):
                            tr_txt = f"Error: {tr_txt}"
                        oai_msgs.append({
                            "role": "tool",
                            "tool_call_id": str(blk.get("tool_use_id", "")),
                            "content": tr_txt,
                        })
                        emitted_tool = True
                    elif bt == "text":
                        user_parts.append(str(blk.get("text", "")))
                if user_parts or not emitted_tool:
                    oai_msgs.append({"role": "user", "content": "\n".join(user_parts)})

        oai_tools: list[dict[str, Any]] = []
        raw_tools = req.get("tools")
        if isinstance(raw_tools, list):
            for t in raw_tools:
                if not isinstance(t, dict):
                    continue
                tname = str(t.get("name", "")).strip()
                if not tname:
                    continue
                schema = t.get("input_schema")
                if not isinstance(schema, dict):
                    schema = {"type": "object", "properties": {}}
                oai_tools.append({
                    "type": "function",
                    "function": {
                        "name": tname,
                        "description": str(t.get("description", "")),
                        "parameters": schema,
                    },
                })

        tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        think_cfg = req.get("thinking")
        want_thinking = False
        budget_toks = 0
        if isinstance(think_cfg, dict):
            ttype = str(think_cfg.get("type", "disabled")).lower()
            want_thinking = ttype in ("enabled", "adaptive")
            budget_toks = int(think_cfg.get("budget_tokens") or 0)
        elif "enable_thinking" in req and req["enable_thinking"] is not None:
            want_thinking = bool(req["enable_thinking"])

        is_title_gen = _is_title_gen_request(oai_msgs, oai_tools or None)
        if is_title_gen and not isinstance(think_cfg, dict):
            want_thinking = False

        tpl_kwargs["enable_thinking"] = want_thinking
        if is_qwen4_native:
            if not want_thinking:
                tpl_kwargs["reasoning_effort"] = "off"
            elif 0 < budget_toks <= 2048:
                tpl_kwargs["reasoning_effort"] = "low"
            else:
                tpl_kwargs["reasoning_effort"] = "high"
        if oai_tools:
            tpl_kwargs["tools"] = oai_tools

        return oai_msgs, (oai_tools if oai_tools else None), tpl_kwargs, want_thinking

    @app.post("/v1/messages/count_tokens")
    def anthropic_count_tokens(req: dict[str, Any] = Body(...)):
        oai_msgs, _, tpl_kwargs, _ = _convert_anthropic_request(req)
        prompt_ids, _ = _tok_chat_encode(oai_msgs, tpl_kwargs)
        return JSONResponse({"input_tokens": len(prompt_ids)})

    @app.post("/v1/messages")
    def anthropic_messages(raw_request: Request, req: dict[str, Any] = Body(...)):
        oai_msgs, oai_tools, tpl_kwargs, want_thinking = _convert_anthropic_request(req)
        prompt_ids, prompt_ends_with_think = _tok_chat_encode(oai_msgs, tpl_kwargs)
        if len(prompt_ids) >= max_ctx:
            return JSONResponse(
                status_code=400,
                content={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": f"prompt is too long: {len(prompt_ids)} tokens >= {max_ctx} maximum",
                    },
                },
            )
        is_title_gen = _is_title_gen_request(oai_msgs, oai_tools)
        max_tokens = _extract_max_tokens(req, 16384)
        if is_title_gen:
            max_tokens = min(max_tokens, 64)
        max_tokens = max(1, min(max_tokens, max_ctx - len(prompt_ids)))
        temp, top_p, top_k, seed, rsm_mode, presence_penalty = _extract_sampling(req)
        stream = bool(req.get("stream", False))
        stop_seqs = [str(s) for s in (req.get("stop_sequences") or []) if isinstance(s, str) and s]
        cache_salt_u64 = _hash_cache_salt(req)
        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        model_out = str(req.get("model") or served_model_name)
        req_priority = 1 if is_title_gen else 0
        req_yield_ms = 50.0 if is_title_gen else 0.0
        chat_flags = 2 if str(tpl_kwargs.get("reasoning_effort", "")).lower() == "low" else 0

        if not stream:
            gen_ids: list[int] = []
            stats: dict[str, Any] = {}
            for tid, st in stream_ipc_tokens(
                prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
                priority=req_priority, yield_ms=req_yield_ms, presence_penalty=presence_penalty,
                req_eos_id=eos_id, cache_salt_u64=cache_salt_u64, flags=chat_flags,
            ):
                if tid < 0:
                    stats = st or {}
                else:
                    gen_ids.append(tid)
            metrics.record(len(prompt_ids), len(gen_ids), stats, saw_batch=bool(stats.get("saw_batch", False)))
            reasoning, content_raw = _split_qwen3_reasoning(gen_ids, prompt_ends_with_think, preserve_tool_tags=bool(oai_tools))
            content_clean, tool_calls = _parse_tool_calls(content_raw, oai_tools)

            matched_stop: str | None = None
            if stop_seqs and content_clean:
                best_pos: int | None = None
                for ss in stop_seqs:
                    p = content_clean.find(ss)
                    if p != -1 and (best_pos is None or p < best_pos):
                        best_pos = p
                        matched_stop = ss
                if best_pos is not None:
                    content_clean = content_clean[:best_pos]

            blocks: list[dict[str, Any]] = []
            if want_thinking and reasoning:
                blocks.append({"type": "thinking", "thinking": reasoning, "signature": "aldrise-qwen4-local"})
            if content_clean or (not blocks and not tool_calls):
                blocks.append({"type": "text", "text": content_clean or ""})
            if tool_calls:
                for idx_tc, tc in enumerate(tool_calls):
                    fn = tc.get("function", {})
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            inp_obj = json.loads(raw_args) if raw_args.strip() else {}
                        except Exception:
                            inp_obj = {}
                    elif isinstance(raw_args, dict):
                        inp_obj = raw_args
                    else:
                        inp_obj = {}
                    blocks.append({
                        "type": "tool_use",
                        "id": f"toolu_{uuid.uuid4().hex[:20]}_{idx_tc}",
                        "name": str(fn.get("name", "")),
                        "input": inp_obj if isinstance(inp_obj, dict) else {"value": inp_obj},
                    })

            hit_eos = bool(gen_ids and gen_ids[-1] in (eos_id, 248044, 248046))
            if tool_calls:
                stop_reason = "tool_use"
            elif matched_stop is not None:
                stop_reason = "stop_sequence"
            elif hit_eos:
                stop_reason = "end_turn"
            else:
                stop_reason = "max_tokens"

            cache_hits = min(len(prompt_ids), max(0, int(stats.get("prefix_hits", 0))))
            return JSONResponse({
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model_out,
                "content": blocks,
                "stop_reason": stop_reason,
                "stop_sequence": matched_stop,
                "usage": {
                    "input_tokens": max(0, len(prompt_ids) - cache_hits),
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": cache_hits,
                    "output_tokens": len(gen_ids),
                },
            })

        async def anthropic_sse_gen():
            def _ev(ev_name: str, payload_obj: dict[str, Any]) -> str:
                return f"event: {ev_name}\ndata: {json.dumps(payload_obj, ensure_ascii=False)}\n\n"

            yield _ev("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_out,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": len(prompt_ids),
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "output_tokens": 0,
                    },
                },
            })

            gen_ids: list[int] = []
            in_think = prompt_ends_with_think
            utf8_buf: list[int] = []
            tc_utf8_buf: list[int] = []
            stop_set = (eos_id, 248044, 248046)

            # Block lifecycle state: None | "thinking" | "text" | "tool_use"
            open_blk_kind: str | None = None
            open_blk_idx: int = -1
            next_blk_idx: int = 0
            saw_tool_use = False
            matched_stop: str | None = None
            text_accum = ""

            class _AnthropicToolStreamer(_IncrementalToolStreamer):
                def _make_tc_start_sse(self_tc, fname: str) -> str:
                    nonlocal open_blk_kind, open_blk_idx, next_blk_idx, saw_tool_use
                    frames_s: list[str] = []
                    if open_blk_kind == "thinking":
                        frames_s.append(_ev("content_block_delta", {
                            "type": "content_block_delta", "index": open_blk_idx,
                            "delta": {"type": "signature_delta", "signature": "aldrise-qwen4-local"},
                        }))
                        frames_s.append(_ev("content_block_stop", {"type": "content_block_stop", "index": open_blk_idx}))
                    elif open_blk_kind in ("text", "tool_use"):
                        frames_s.append(_ev("content_block_stop", {"type": "content_block_stop", "index": open_blk_idx}))
                    open_blk_idx = next_blk_idx
                    next_blk_idx += 1
                    open_blk_kind = "tool_use"
                    saw_tool_use = True
                    call_id = f"toolu_{uuid.uuid4().hex[:20]}_{self_tc.tc_index}"
                    frames_s.append(_ev("content_block_start", {
                        "type": "content_block_start",
                        "index": open_blk_idx,
                        "content_block": {"type": "tool_use", "id": call_id, "name": fname, "input": {}},
                    }))
                    return "".join(frames_s)

                def _make_tc_args_sse(self_tc, args_delta: str) -> str:
                    if not args_delta or open_blk_kind != "tool_use":
                        return ""
                    return _ev("content_block_delta", {
                        "type": "content_block_delta",
                        "index": open_blk_idx,
                        "delta": {"type": "input_json_delta", "partial_json": args_delta},
                    })

                def _make_content_fallback_sse(self_tc, text_delta: str) -> str:
                    return "".join(_emit_piece(text_delta, False))

            tc_streamer = _AnthropicToolStreamer(oai_tools, msg_id, int(time.time()), model_out) if oai_tools else None

            def _close_open_block() -> list[str]:
                nonlocal open_blk_kind, open_blk_idx
                if open_blk_kind is None:
                    return []
                out_f: list[str] = []
                if open_blk_kind == "thinking":
                    out_f.append(_ev("content_block_delta", {
                        "type": "content_block_delta", "index": open_blk_idx,
                        "delta": {"type": "signature_delta", "signature": "aldrise-qwen4-local"},
                    }))
                out_f.append(_ev("content_block_stop", {"type": "content_block_stop", "index": open_blk_idx}))
                open_blk_kind = None
                return out_f

            def _emit_piece(piece: str, is_think_phase: bool) -> list[str]:
                nonlocal open_blk_kind, open_blk_idx, next_blk_idx, text_accum, matched_stop
                if not piece:
                    return []
                if is_think_phase and not want_thinking:
                    return []
                target_kind = "thinking" if is_think_phase else "text"
                if not is_think_phase and stop_seqs:
                    text_accum += piece
                    for ss in stop_seqs:
                        p = text_accum.find(ss)
                        if p != -1:
                            matched_stop = ss
                            keep_len = max(0, len(piece) - (len(text_accum) - p))
                            piece = piece[:keep_len]
                            break
                if not piece:
                    return []
                out_f: list[str] = []
                if open_blk_kind != target_kind:
                    out_f.extend(_close_open_block())
                    open_blk_idx = next_blk_idx
                    next_blk_idx += 1
                    open_blk_kind = target_kind
                    blk_init = {"type": "thinking", "thinking": ""} if is_think_phase else {"type": "text", "text": ""}
                    out_f.append(_ev("content_block_start", {
                        "type": "content_block_start", "index": open_blk_idx, "content_block": blk_init,
                    }))
                delta_obj = {"type": "thinking_delta", "thinking": piece} if is_think_phase else {"type": "text_delta", "text": piece}
                out_f.append(_ev("content_block_delta", {
                    "type": "content_block_delta", "index": open_blk_idx, "delta": delta_obj,
                }))
                return out_f

            def _decode_utf8(buf: list[int], force: bool = False) -> list[str]:
                if not buf:
                    return []
                s_out = _tok_decode(buf, skip_special_tokens=True)
                if not force and s_out.endswith("\ufffd") and len(buf) < 6:
                    return []
                buf.clear()
                return [s_out] if s_out else []

            def _flush_utf8(force: bool = False) -> list[str]:
                frames: list[str] = []
                for s in _decode_utf8(utf8_buf, force=force):
                    frames.extend(_emit_piece(s, in_think))
                return frames

            def _flush_tc(force: bool = False) -> list[str]:
                if tc_streamer is None:
                    return []
                frames: list[str] = []
                for s in _decode_utf8(tc_utf8_buf, force=force):
                    for f in tc_streamer.feed_text(s):
                        if f:
                            frames.append(f)
                return frames

            async for code, payload in stream_ipc_token_batches_async(
                raw_request, prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
                priority=req_priority, yield_ms=req_yield_ms, presence_penalty=presence_penalty,
                req_eos_id=eos_id, cache_salt_u64=cache_salt_u64, flags=chat_flags,
            ):
                if code < 0:
                    for frm in _flush_utf8(force=True):
                        yield frm
                    for frm in _flush_tc(force=True):
                        yield frm
                    stats = payload or {}
                    metrics.record(len(prompt_ids), len(gen_ids), stats, saw_batch=bool(stats.get("saw_batch", False)))
                    hit_eos = bool(gen_ids and gen_ids[-1] in stop_set)
                    if tc_streamer is not None:
                        tc_end_frames, tc_all_clean, tc_fb = tc_streamer.finish()
                        for frm in tc_end_frames:
                            if frm:
                                yield frm
                        if tc_streamer.started_calls == 0 and tc_fb:
                            for frm in _emit_piece(tc_fb, False):
                                yield frm
                        if tc_all_clean and hit_eos:
                            saw_tool_use = True
                    if next_blk_idx == 0:
                        yield _ev("content_block_start", {
                            "type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""},
                        })
                        yield _ev("content_block_stop", {"type": "content_block_stop", "index": 0})
                    else:
                        for frm in _close_open_block():
                            yield frm

                    if saw_tool_use:
                        stop_reason = "tool_use"
                    elif matched_stop is not None:
                        stop_reason = "stop_sequence"
                    elif hit_eos:
                        stop_reason = "end_turn"
                    else:
                        stop_reason = "max_tokens"

                    cache_hits = min(len(prompt_ids), max(0, int(stats.get("prefix_hits", 0))))
                    yield _ev("message_delta", {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": matched_stop},
                        "usage": {
                            "output_tokens": len(gen_ids),
                            "cache_read_input_tokens": cache_hits,
                        },
                    })
                    yield _ev("message_stop", {"type": "message_stop"})
                    break

                for tid in payload:
                    if matched_stop is not None:
                        break
                    gen_ids.append(tid)
                    if tc_streamer is not None and tc_streamer.in_block:
                        if tid == tool_call_end_id:
                            for frm in _flush_tc(force=True):
                                yield frm
                            for frm in tc_streamer.end_block():
                                if frm:
                                    yield frm
                            for frm in _close_open_block():
                                yield frm
                            continue
                        if tid in stop_set:
                            for frm in _flush_tc(force=True):
                                yield frm
                            continue
                        tc_utf8_buf.append(tid)
                        continue
                    if tid == think_start_id:
                        for frm in _flush_utf8(force=True):
                            yield frm
                        in_think = True
                        continue
                    if tid == think_end_id:
                        for frm in _flush_utf8(force=True):
                            yield frm
                        in_think = False
                        continue
                    if not in_think and tc_streamer is not None and tid == tool_call_start_id:
                        for frm in _flush_utf8(force=True):
                            yield frm
                        for frm in _close_open_block():
                            yield frm
                        tc_streamer.start_block()
                        continue
                    if tid not in stop_set:
                        utf8_buf.append(tid)
                for frm in _flush_utf8():
                    yield frm
                for frm in _flush_tc():
                    yield frm

        return StreamingResponse(anthropic_sse_gen(), media_type="text/event-stream")

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ipc-sock", default="/tmp/q4_engine.sock")
    ap.add_argument("--tokenizer", default=os.environ.get("ALDRISE_TOKENIZER", "Qwen/Qwen4-35B-A3B"))
    ap.add_argument("--served-model-name", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--default-rsm", default="block", choices=["block", "standard"])
    ap.add_argument("--max-batch", type=int, default=1)
    ap.add_argument("--max-ctx", type=int, default=int(os.environ.get("ALDRISE_MAX_CTX", "1048576")))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8014)
    args = ap.parse_args()
    app = create_app(
        args.ipc_sock, args.tokenizer, args.served_model_name, args.default_rsm,
        max_batch=args.max_batch, max_ctx=args.max_ctx,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
