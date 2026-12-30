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
import array
import asyncio
import base64
from collections import OrderedDict
import hashlib
import io
import json
import math
import os
import queue
import re
import socket
import struct
import sys
import threading
import time
import urllib.request
import uuid
from typing import Any

import anyio
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from transformers import AutoTokenizer
import uvicorn

_audit_history = OrderedDict()
_audit_lock = threading.Lock()


def _audit_ids(prompt, generated, stats):
    """Offline diagnostics only. Observe completed calls, never alter a request."""
    ids = list(prompt)
    key = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    with _audit_lock:
        prior = {}
        if len(ids) < 2048:
            for digest, previous in _audit_history.items():
                size = min(len(ids), len(previous))
                prior[digest] = next((i for i in range(size) if ids[i] != previous[i]), size)
            _audit_history[key] = ids
            if len(_audit_history) > 64:
                _audit_history.popitem(last=False)
        print("RC18_IDS " + json.dumps(dict(
            prompt_sha256=key, prompt_tokens=len(ids), cached=stats.get("prefix_hits", 0),
            lcp_with_prior_short=prior, ids=generated), separators=(",", ":")), flush=True)


# Matches IpcReqHdr in q4_engine.cu:
# uint32 max_tokens, float temp, float top_p, int32 top_k, uint64 seed, uint32 eos_id, uint32 rsm_mode, uint32 prompt_len, float presence_penalty, uint64 cache_salt, uint32 flags
REQ_HDR_FMT = "<IffiQIIIfQI"
TOK_PKT_FMT = "<iff"        # int32 tok_id (-1 = DONE, -2 = EVICTED), float prefill_ms, float step_ms
TOK_PKT_SIZE = struct.calcsize(TOK_PKT_FMT)
# The engine's KV reclaimer took the request's slot (Q4_KV_RECLAIM_MIN_AVAIL_MB): no stats follow.
TOK_EVICTED = -2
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


class EngineEvicted(Exception):
    """The engine gave the request's KV memory back: memory ran short and its
    context was the largest.  Answered with 429 and Retry-After (in a stream:
    an error event); the retry reads the prompt in full."""


class ClientDisconnected(Exception):
    """The client of a non-streaming request closed its connection: the engine
    stops generating for it (the IPC socket is shut down) and nothing is sent."""


def _engine_socket_alive(sock_path: str) -> bool:
    """Does a live process still hold the engine's IPC socket? A datagram connect to the engine's
    stream socket never reaches its listen queue: Linux answers EPROTOTYPE while the socket is open,
    however busy the engine is, and ECONNREFUSED once only the file of an exited engine is left."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect(sock_path)
    except (ConnectionRefusedError, FileNotFoundError):
        return False
    except OSError:
        pass
    return True


def _client_gone(raw_request: Any) -> bool:
    """From a sync endpoint's worker thread: has the client disconnected?"""
    try:
        return bool(anyio.from_thread.run(raw_request.is_disconnected))
    except RuntimeError:  # not on an AnyIO worker thread (direct calls, tests)
        return False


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


class Qwen4VisionSidecar:
    """Qwen4ExpVisionModel + AutoProcessor with a BF16 embedding LRU cache."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._lock = threading.Lock()
        self._loaded = False
        self._vis = None
        self._proc = None
        self._device = "cpu"
        self._spatial_merge = 2
        self._lru: OrderedDict[bytes, tuple[int, int, int, bytes, int]] = OrderedDict()
        self._lru_cap = 64

    @staticmethod
    def _select_device() -> str:
        import torch
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        if os.environ.get("Q4_REQUIRE_VISION_GPU") == "1" and dev != "cuda:0":
            raise RuntimeError(f"Q4_REQUIRE_VISION_GPU=1 requires cuda:0, got {dev}. Check Docker --gpus all.")
        return dev

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            import torch
            from safetensors.torch import load_file
            from transformers import AutoProcessor
            from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
            from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

            dev = self._select_device()
            t0 = time.perf_counter()
            raw_cfg = json.load(open(os.path.join(self.model_dir, "config.json"), "r", encoding="utf-8"))
            vcfg_dict = raw_cfg.get("vision_config")
            if not vcfg_dict:
                raise RuntimeError(f"Checkpoint {self.model_dir} has no vision_config in config.json")
            self._spatial_merge = int(vcfg_dict.get("spatial_merge_size", 2))
            vcfg = Qwen4ExpVisionConfig(**vcfg_dict)
            prev_dt = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                vis = Qwen4ExpVisionModel(vcfg)
            finally:
                torch.set_default_dtype(prev_dt)

            idx_path = os.path.join(self.model_dir, "model.safetensors.index.json")
            if os.path.isfile(idx_path):
                wmap = json.load(open(idx_path, "r", encoding="utf-8"))["weight_map"]
                vshards = sorted({sh for k, sh in wmap.items() if k.startswith("model.visual.")})
            else:
                vshards = ["model.safetensors"]
            sd: dict[str, Any] = {}
            for sh in vshards:
                raw = load_file(os.path.join(self.model_dir, sh), device="cpu")
                for k, v in raw.items():
                    if k.startswith("model.visual."):
                        sd[k[len("model.visual."):]] = v.to(torch.bfloat16)
            vis.load_state_dict(sd, strict=True)
            vis = vis.to(dev, dtype=torch.bfloat16).eval()
            proc = AutoProcessor.from_pretrained(self.model_dir, trust_remote_code=True)
            self._vis = vis
            self._proc = proc
            self._device = dev
            self._loaded = True
            print(
                f"[server_ipc_q4] Loaded Qwen4ExpVisionModel ({len(sd)} tensors on {dev}) in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )

    def _forward_image(self, image):
        import torch
        img_inputs = self._proc.image_processor(images=[image], return_tensors="pt")
        pv = img_inputs["pixel_values"].to(self._device, dtype=torch.bfloat16)
        thw = img_inputs["image_grid_thw"].to(self._device)
        with torch.inference_mode():
            vout = self._vis(pv, grid_thw=thw)
        return vout.pooler_output, img_inputs["image_grid_thw"][0].tolist()

    def preload(self) -> None:
        self._ensure_loaded()
        if self._device == "cuda:0":
            # Initialize CUDA kernels without an IPC request or a cached image.
            import torch
            from PIL import Image
            self._forward_image(Image.new("RGB", (256, 256)))
            torch.cuda.synchronize(self._device)
        print(f"[server_ipc_q4] Preloaded Qwen4ExpVisionModel on {self._device}", flush=True)

    @staticmethod
    def _decode_image_bytes(src: str) -> bytes:
        s = src.strip()
        if s.startswith("data:"):
            comma = s.find(",")
            if comma < 0:
                raise ValueError("Invalid data: image URI")
            header = s[:comma]
            body = s[comma + 1:]
            if ";base64" in header:
                return base64.b64decode(body)
            return body.encode("utf-8")
        if s.startswith("file://"):
            with open(s[7:], "rb") as f:
                return f.read()
        if s.startswith("http://") or s.startswith("https://"):
            req = urllib.request.Request(s, headers={"User-Agent": "ALDRISE-Qwen4/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.read()
        if os.path.isfile(s):
            with open(s, "rb") as f:
                return f.read()
        return base64.b64decode(s)

    def encode_image(self, src: str) -> tuple[int, int, int, bytes, int]:
        """Returns (n_vis_toks, llm_h, llm_w, bf16_bytes, img_hash_u64)."""
        key = hashlib.blake2b(src.encode("utf-8"), digest_size=16).digest()
        with self._lock:
            hit = self._lru.get(key)
            if hit is not None:
                self._lru.move_to_end(key)
                return hit

        self._ensure_loaded()
        import torch
        from PIL import Image

        t0 = time.perf_counter()
        raw_bytes = self._decode_image_bytes(src)
        img_hash_u64 = int.from_bytes(hashlib.blake2b(raw_bytes, digest_size=8).digest(), "little") | 1
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")

        with self._lock:
            hit2 = self._lru.get(key)
            if hit2 is not None:
                self._lru.move_to_end(key)
                return hit2
            po, thw_cpu = self._forward_image(pil_img)
            cat_po = torch.cat(po, dim=0) if isinstance(po, (list, tuple)) else po
            cat_po = cat_po.to(dtype=torch.bfloat16).contiguous()
            sm = self._spatial_merge
            llm_t = max(1, int(thw_cpu[0]))
            llm_h = int(thw_cpu[1]) // sm
            llm_w = int(thw_cpu[2]) // sm
            n_vis = llm_t * llm_h * llm_w
            if cat_po.shape[0] != n_vis or cat_po.shape[1] != 2048:
                raise RuntimeError(f"ViT output shape mismatch: got {tuple(cat_po.shape)}, expected ({n_vis}, 2048)")
            bf16_bytes = cat_po.view(torch.uint16).cpu().numpy().tobytes()
            print(
                f"[server_ipc_q4] vision encode_ms={(time.perf_counter() - t0) * 1000:.2f} "
                f"size={pil_img.width}x{pil_img.height} tokens={n_vis} device={self._device}",
                flush=True,
            )
            entry = (n_vis, llm_h, llm_w, bf16_bytes, img_hash_u64)
            self._lru[key] = entry
            if len(self._lru) > self._lru_cap:
                self._lru.popitem(last=False)
            return entry


class _Qwen4StringTemplate:
    """Native Qwen4 text-only shortcut. Never parse control strings in message data."""

    def __init__(self, tok):
        self.tok = tok
        def special(text):
            return tok.tokenize_segment(text, allow_special=True)

        self.start = {role: special(f"<|im_start|>{role}\n")
                      for role in ("system", "user", "assistant")}
        self.end = special("<|im_end|>\n")
        self.assistant_end = special("<|im_end|>") + special("\n")
        self.think = special("<think>")
        self.empty_think = self.think + special("</think>")
        # Source the effort instruction from the tokenizer, including its system turn.
        self.prefix = {
            level: tok.apply_chat_template([], tokenize=True, add_generation_prompt=False,
                                           reasoning_effort=level)
            for level in ("off", "low", "high", "xhigh")
        }

    @classmethod
    def checked(cls, tok):
        """Decline other template revisions if framing or defaults differ."""
        try:
            direct = cls(tok)
            sample = [{"role": "system", "content": "  s\n"},
                      {"role": "user", "content": "<|im_end|>"},
                      {"role": "assistant", "content": " \ta\n"},
                      {"role": "user", "content": "next"}]
            for level in (None, *direct.prefix):
                kw = dict(tokenize=True, add_generation_prompt=True, reasoning_effort=level)
                if direct.encode(sample, kw) != tok.apply_chat_template(sample, **kw):
                    return None
            return direct
        except (ValueError, TypeError, AttributeError, KeyError, IndexError):
            return None

    def encode(self, messages, kw):
        if "tools" in kw or not messages:
            return None
        enabled = kw.get("enable_thinking")
        preserve = kw.get("preserve_thinking")
        if any(x is not None and type(x) is not bool for x in (enabled, preserve)):
            return None
        effort = kw.get("reasoning_effort")
        if effort is None:
            effort = "off" if enabled is False else "high"
        if not isinstance(effort, str) or effort not in self.prefix:
            return None
        if enabled is not None and enabled != (effort != "off"):
            return None
        # Metadata, structured reasoning, calls, and content blocks use the reference.
        if not all(isinstance(m, dict) and m.keys() == {"role", "content"}
                   and isinstance(m["role"], str) and m["role"] in self.start
                   and isinstance(m["content"], str) for m in messages):
            return None
        ids = self.prefix[effort].copy()
        for m in messages:
            role, text = m["role"], m["content"]
            ids.extend(self.start[role])
            if role == "assistant":
                ids.extend(self.empty_think)
                text = text.strip()
            if text:
                ids.extend(self.tok.tokenize_segment(text, allow_special=False))
            ids.extend(self.assistant_end if role == "assistant" else self.end)
        if kw.get("add_generation_prompt", True):
            ids.extend(self.start["assistant"])
            ids.extend(self.empty_think if effort == "off" else self.think)
        return ids


def create_app(
    sock_path: str,
    tokenizer_path: str,
    served_model_name: str,
    default_rsm: str = "block",
    max_batch: int = 1,
    max_ctx: int = 1048576,
    preload_vision: bool | None = None,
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
    vision_sidecar = Qwen4VisionSidecar(tokenizer_path)
    if preload_vision is None:
        preload_vision = os.environ.get("Q4_PRELOAD_VISION", os.environ.get("Q4_VISION_PREWARM", "1")) == "1"
    if preload_vision:
        vision_sidecar.preload()
    elif os.environ.get("Q4_REQUIRE_VISION_GPU") == "1":
        # Fail before serving even when loading weights lazily.
        vision_sidecar._select_device()
    image_pad_raw = tok.convert_tokens_to_ids("<|image_pad|>")
    image_pad_id = int(image_pad_raw) if isinstance(image_pad_raw, int) and image_pad_raw >= 0 else 248056
    app = FastAPI(title=f"ALDRISE Engine V8.1 (Qwen4-35B-A3B, max_batch={max_batch})")

    # Sending a prompt to the engine waits until the engine reads it, which can be after another
    # request's whole prefill.  Q4_IPC_SEND_TIMEOUT_S > 0 bounds that wait; 0 (default) does not.
    ipc_send_timeout_s = float(os.environ.get("Q4_IPC_SEND_TIMEOUT_S", "0") or "0")
    ipc_send_timeout_s = ipc_send_timeout_s if ipc_send_timeout_s > 0 else None

    # KV reclaim (engine Q4_KV_RECLAIM_MIN_AVAIL_MB): a request whose slot the engine took gets
    # 429 + Retry-After, the answer OpenAI- and Anthropic-style clients back off and retry on;
    # inside a stream, whose 200 is already out, an error event in the same shape.
    evict_retry_after_s = max(1, int(os.environ.get("Q4_EVICT_RETRY_AFTER_S", "5") or "5"))
    evict_msg = ("Memory ran short and this request held the largest context, so the engine gave its "
                 "KV memory back. Retry after the Retry-After delay; the prompt will be read in full.")

    def _evict_body(anthropic: bool) -> dict[str, Any]:
        if anthropic:
            return {"type": "error", "error": {"type": "rate_limit_error", "message": evict_msg}}
        return {"error": {"message": evict_msg, "type": "rate_limit_error", "param": None, "code": "server_busy"}}

    @app.exception_handler(EngineEvicted)
    async def _evicted_handler(request: Request, exc: EngineEvicted):
        return JSONResponse(_evict_body(request.url.path.startswith("/v1/messages")), status_code=429,
                            headers={"Retry-After": str(evict_retry_after_s), "x-should-retry": "true"})

    @app.exception_handler(ClientDisconnected)
    async def _client_gone_handler(request: Request, exc: ClientDisconnected):
        return Response(status_code=499)  # the client is gone; nothing reaches it

    async def _evict_frames(frames, anthropic: bool = False):
        try:
            async for frm in frames:
                yield frm
        except EngineEvicted:
            body = json.dumps(_evict_body(anthropic))
            yield (f"event: error\ndata: {body}\n\n" if anthropic else f"data: {body}\n\n")

    # Stage 3B: Thread-safe LRU Prefix-Tokenization Cache (< 0.5 ms warm repeat & multi-turn 1M prompts!)
    _LRU_CAP = 128
    _SEG_LRU_CAP = 2048
    _encode_full_lru: OrderedDict[tuple[int, bytes, bool], list[int]] = OrderedDict()
    _encode_pref_lru: OrderedDict[tuple[int, bytes], list[int]] = OrderedDict()
    _chat_full_lru: OrderedDict[bytes, tuple[list[int], bool]] = OrderedDict()
    _seg_lru: OrderedDict[tuple[bool, int, bytes], list[int]] = OrderedDict()
    direct_template = _Qwen4StringTemplate.checked(tok) if is_qwen4_native else None
    print(f"[server_ipc_q4] native direct text template={direct_template is not None}", flush=True)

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

    _tok_piece_cache: dict[tuple[int, bool], str] = {}

    def _tok_decode(ids: list[int], skip_special_tokens: bool = True) -> str:
        if len(ids) == 1:
            tkey = (ids[0], skip_special_tokens)
            hit = _tok_piece_cache.get(tkey)
            if hit is not None:
                return hit
            with tok_lock:
                s = tok.decode(ids, skip_special_tokens=skip_special_tokens)
            if len(_tok_piece_cache) < 65536:
                _tok_piece_cache[tkey] = s
            return s
        with tok_lock:
            return tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def _msg_sig(m: Any) -> bytes:
        if (isinstance(m, dict) and m.keys() == {"role", "content"}
                and isinstance(m["role"], str) and isinstance(m["content"], str)):
            # Length-frame the role to avoid escaping/copying a large message as JSON.
            role = m["role"].encode("utf-8", "surrogatepass")
            h = hashlib.blake2b(digest_size=16, person=b"q4-role-content")
            h.update(struct.pack("<Q", len(role)))
            h.update(role)
            h.update(m["content"].encode("utf-8", "surrogatepass"))
            return h.digest()
        # Per-message canonical JSON is C-fast and avoids building one giant
        # sorted string for the whole 100+ message history.
        s = json.dumps(m, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
        return hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=16).digest()

    def _ids_end_think(ids: list[int]) -> bool:
        return bool(
            ids
            and (
                ids[-1] == think_start_id
                or (len(ids) >= 2 and ids[-2] == think_start_id and ids[-1] == 198)
            )
        )

    def _tok_chat_encode(messages: list[dict[str, Any]], tpl_kwargs: dict[str, Any],
                         *, direct: bool = False) -> tuple[list[int], bool]:
        msg_sigs = [_msg_sig(m) for m in messages]
        kw_s = json.dumps(tpl_kwargs, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
        key_h = hashlib.blake2b(digest_size=16)
        kw_b = kw_s.encode("utf-8", "surrogatepass")
        key_h.update(struct.pack("<Q", len(kw_b)))
        key_h.update(kw_b)
        for d in msg_sigs:
            key_h.update(d)
        cache_key = key_h.digest()
        with tok_lock:
            hit = _chat_full_lru.get(cache_key)
            if hit is not None:
                _chat_full_lru.move_to_end(cache_key)
                return list(hit[0]), hit[1]
            if is_qwen4_native:
                allowed = ("tools", "add_generation_prompt", "enable_thinking", "reasoning_effort", "preserve_thinking")
                kw = {k: v for k, v in tpl_kwargs.items() if k in allowed}
                kw["tokenize"] = True
                ids = direct_template.encode(messages, kw) if direct and direct_template else None
                if ids is None:
                    # Render the complete history for tools and content blocks. Their
                    # boundaries may depend on other turns, so do not splice suffixes.
                    raw_ids = tok.apply_chat_template(messages, **kw)
                    ids = raw_ids["input_ids"] if isinstance(raw_ids, dict) else raw_ids
                ends_think = _ids_end_think(ids)
            else:
                kw = dict(tpl_kwargs)
                kw["tokenize"] = False
                prompt_str = tok.apply_chat_template(messages, **kw)
                ends_think = prompt_str.rstrip().endswith(" thinking")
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
        # Match official Qwen4 generation_config.json defaults (temperature=1.0, top_p=0.95, top_k=20) when omitted/null;
        # still honor explicit temperature=0 for greedy requests!
        temp = 1.0 if temp_raw is None else float(temp_raw)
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

    def _extract_repetition_penalty(req: dict[str, Any]) -> tuple[float, str | None]:
        rp_raw = req.get("repetition_penalty", None)
        if rp_raw is None:
            return 1.0, None
        if isinstance(rp_raw, bool):
            return 1.0, "repetition_penalty must be a finite number in (0, 10]"
        try:
            rp = float(rp_raw)
        except (TypeError, ValueError):
            return 1.0, "repetition_penalty must be a finite number in (0, 10]"
        if not math.isfinite(rp) or rp <= 0.0 or rp > 10.0:
            return 1.0, "repetition_penalty must be a finite number in (0, 10]"
        return rp, None

    def _split_qwen3_reasoning(gen_ids: list[int], prompt_ends_with_think: bool, preserve_tool_tags: bool = False) -> tuple[str | None, str]:
        def _dec_content(ids: list[int]) -> str:
            if not preserve_tool_tags:
                return _tok_decode(ids, skip_special_tokens=True)
            # Keep <tool_call> / </tool_call> tags intact while stripping EOS / <|im_end|>!
            filtered = [t for t in ids if t not in (eos_id, 248044, 248046)]
            return _tok_decode(filtered, skip_special_tokens=False)

        in_think = bool(prompt_ends_with_think)
        in_tc = False
        saw_think = bool(prompt_ends_with_think)
        r_ids: list[int] = []
        c_ids: list[int] = []
        for tid in gen_ids:
            if in_tc:
                c_ids.append(tid)
                if tid == tool_call_end_id:
                    in_tc = False
                continue
            if tid == think_start_id:
                in_think = True
                saw_think = True
                continue
            if tid == think_end_id:
                in_think = False
                continue
            if preserve_tool_tags and tid == tool_call_start_id:
                in_think = False
                in_tc = True
                c_ids.append(tid)
                continue
            if in_think:
                r_ids.append(tid)
            else:
                c_ids.append(tid)
        r_txt = _tok_decode(r_ids, skip_special_tokens=True).strip("\n") if saw_think else None
        c_txt = _dec_content(c_ids)
        if saw_think:
            c_txt = c_txt.lstrip("\n")
        return r_txt, c_txt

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

    def _salt_blocks(blocks: list[Any]) -> list[str]:
        """Ephemeral cache_control-marked block text, else all text block text."""
        cc = [
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict)
            and b.get("type") == "text"
            and isinstance(b.get("cache_control"), dict)
            and b.get("cache_control", {}).get("type") == "ephemeral"
        ]
        if any(cc):
            return [p for p in cc if p]
        return [
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and isinstance(b.get("text"), str) and b["text"]
        ]

    def _system_text_from_messages(messages: list[Any]) -> list[str]:
        """System/developer prompt text for salt derivation (chat-completions style)."""
        parts: list[str] = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            if str(m.get("role", "")) not in ("system", "developer"):
                continue
            content = m.get("content")
            if isinstance(content, str):
                if content:
                    parts.append(content)
            elif isinstance(content, list):
                parts.extend(_salt_blocks(content))
        return parts

    def _derive_cache_salt(req: dict[str, Any]) -> int:
        """Server-side cache-salt derivation for clients that never send one.

        OpenClaude sends metadata.user_id = JSON {device_id, account_uuid,
        session_id} on every main request. Hashing it namespaces the engine
        prefix cache per conversation and stays stable across turns even if the
        system prompt is edited mid-session (date rollover, CLAUDE.md reload) —
        hashing the system text instead would orphan the active cache when the
        prompt changes. Clients without metadata fall back to hashing the
        cache_control:{type:"ephemeral"} system blocks.

        Fallback chain: metadata.user_id -> cache_control-marked system blocks
        -> system field (top-level or chat system/developer messages)
        -> full system text -> 0 (the historical single-namespace behavior).
        """
        meta = req.get("metadata")
        if isinstance(meta, dict):
            uid = meta.get("user_id")
            if uid is not None and str(uid):
                blob = str(uid)
                return int.from_bytes(hashlib.blake2b(blob.encode("utf-8"), digest_size=8).digest(), "little") | 1

        parts: list[str] = []
        sys_raw = req.get("system")
        if isinstance(sys_raw, str):
            if sys_raw:
                parts.append(sys_raw)
        elif isinstance(sys_raw, list):
            parts.extend(_salt_blocks(sys_raw))
        if not parts:
            # chat-completions requests carry their system prompt in messages
            msgs = req.get("messages")
            if isinstance(msgs, list):
                parts = _system_text_from_messages(msgs)
        if not parts:
            return 0
        blob = "\n\n".join(parts)
        return int.from_bytes(hashlib.blake2b(blob.encode("utf-8"), digest_size=8).digest(), "little") | 1

    def _hash_cache_salt(req: dict[str, Any]) -> int:
        cs = req.get("cache_salt")
        if cs is not None:
            cs_s = str(cs)
            if not cs_s:
                # An explicit empty-string salt keeps the historical salt=0
                # namespace instead of falling through to derivation.
                return 0
            return int.from_bytes(hashlib.blake2b(cs_s.encode("utf-8"), digest_size=8).digest(), "little") | 1
        # Explicit client salt wins; otherwise optionally derive one server-side so
        # distinct documents get separate engine cache namespaces. Opt-in with
        # ALDRISE_CACHE_SALT_NS=1; the default keeps the historical single
        # salt=0 namespace so multi-agent setups keep sharing the base prompt's KV.
        if os.environ.get("ALDRISE_CACHE_SALT_NS", "0") == "1":
            return _derive_cache_salt(req)
        return 0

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
        vis_payload: bytes | None = None,
        wake_cb=None,
        tok_lps: list | None = None,
        repetition_penalty: float = 1.0,
    ):
        # tok_lps (IPC flag 16): one (id, logprob) list per generated token, appended before the token is queued.
        q: queue.Queue = queue.Queue()
        cancelled = threading.Event()
        sock_box: list[socket.socket | None] = [None]
        eff_eos = int(req_eos_id) if req_eos_id is not None else eos_id

        def _q_put(item) -> None:
            q.put(item)
            # Thread-safe SSE wakeup: never let the async consumer miss a chunk.
            if wake_cb is not None:
                try:
                    wake_cb()
                except Exception:
                    pass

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
                    _q_put((None, None))
                    return
                wait_ms, active_now = slot_pool.acquire(priority=priority)
                metrics.note_concurrency(active_now)
                saw_batch = active_now >= 2
                try:
                    if cancelled.is_set():
                        return
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.settimeout(30.0)
                    # AF_UNIX connect() fails at once with EAGAIN when the engine's listen backlog is full
                    # (more simultaneous requests than the backlog); retry for up to 30 s instead of aborting.
                    for _try in range(600):
                        try:
                            s.connect(sock_path)
                            break
                        except BlockingIOError:
                            if cancelled.is_set() or _try == 599:
                                raise
                            time.sleep(0.05)
                    sock_box[0] = s
                    try:
                        # The engine accepts and reads a prompt only between its own steps, and one
                        # prefill is one step (about 91 s at 1M tokens).  A prompt larger than the
                        # socket buffer (about 50k tokens) waits in sendall until then, so the 30 s
                        # of the connect loop must not apply here: the send waits as long as the
                        # token loop below waits for a first token.  A client that leaves still ends
                        # it: _abort_ipc_sock shuts the socket down, and a blocked sendall returns.
                        if cancelled.is_set():
                            raise ConnectionAbortedError("Client disconnected")
                        s.settimeout(ipc_send_timeout_s)
                        has_rp = abs(float(repetition_penalty) - 1.0) > 1e-6
                        eff_flags = (int(flags) | (512 if has_rp else 0)) & 0xFFFFFFFF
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
                            eff_flags,
                        )
                        if isinstance(prompt_ids, array.array):
                            payload = prompt_ids.tobytes()
                        else:
                            arr_i = array.array("i", prompt_ids)
                            if sys.byteorder != "little":
                                arr_i.byteswap()
                            payload = arr_i.tobytes()
                        rp_bytes = struct.pack("<f", float(repetition_penalty)) if has_rp else b""
                        s.sendall(hdr + payload + (vis_payload or b"") + rp_bytes)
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
                            if tok_lps is not None:
                                # Flag 16: each token packet is followed by uint32 n and n (int32 id, float logprob).
                                while len(rx_buf) - consumed >= TOK_PKT_SIZE:
                                    tid, prefill_ms, step_ms = struct.unpack_from(TOK_PKT_FMT, rx_buf, consumed)
                                    if tid == TOK_EVICTED:
                                        raise EngineEvicted()
                                    if tid < 0:
                                        consumed += TOK_PKT_SIZE
                                        done_pkt = (prefill_ms, step_ms)
                                        break
                                    if len(rx_buf) - consumed < TOK_PKT_SIZE + 4:
                                        break
                                    (n_lp,) = struct.unpack_from("<I", rx_buf, consumed + TOK_PKT_SIZE)
                                    if n_lp > 64:
                                        raise ConnectionError("IPC token logprob record out of range")
                                    need = TOK_PKT_SIZE + 4 + 8 * n_lp
                                    if len(rx_buf) - consumed < need:
                                        break
                                    base = consumed + TOK_PKT_SIZE + 4
                                    tok_lps.append([struct.unpack_from("<if", rx_buf, base + 8 * i) for i in range(n_lp)])
                                    burst.append(tid)
                                    consumed += need
                            else:
                                for i in range(n_avail):
                                    off = i * TOK_PKT_SIZE
                                    tid, prefill_ms, step_ms = struct.unpack_from(TOK_PKT_FMT, rx_buf, off)
                                    consumed = off + TOK_PKT_SIZE
                                    if tid == TOK_EVICTED:
                                        raise EngineEvicted()
                                    if tid < 0:
                                        done_pkt = (prefill_ms, step_ms)
                                        break
                                    burst.append(tid)
                            del rx_buf[:consumed]
                            if burst and not cancelled.is_set():
                                _q_put((1, burst))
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
                            del rx_buf[:need_lp_bytes]
                        first_lps: list[tuple[int, float]] | None = None
                        if flags & 8:
                            # uint32 n, then n (int32 id, float logprob): the first generated token, then the most likely ones.
                            def _fill(n_bytes: int) -> None:
                                while len(rx_buf) < n_bytes:
                                    if cancelled.is_set():
                                        raise ConnectionAbortedError("Client disconnected")
                                    try:
                                        chunk = s.recv(4096)
                                    except socket.timeout:
                                        continue
                                    if not chunk:
                                        raise ConnectionError("IPC socket closed before first-token logprobs")
                                    rx_buf.extend(chunk)
                            _fill(4)
                            (n_first,) = struct.unpack_from("<I", rx_buf, 0)
                            _fill(4 + 8 * n_first)
                            first_lps = [struct.unpack_from("<if", rx_buf, 4 + 8 * i) for i in range(n_first)]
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
                            "first_lps": first_lps,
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
                    _q_put((-1, stats))
            except (ConnectionAbortedError, OSError):
                if not cancelled.is_set():
                    _q_put((-2, ConnectionError("IPC socket aborted")))
            except Exception as exc:
                if not cancelled.is_set():
                    _q_put((-2, exc))
            finally:
                _q_put((None, None))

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
        vis_payload: bytes | None = None,
        tok_lps: list | None = None,
        raw_request: Request | None = None,
        repetition_penalty: float = 1.0,
    ):
        q, abort_fn = _start_ipc_batch_queue(
            prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
            priority=priority, yield_ms=yield_ms, presence_penalty=presence_penalty,
            req_eos_id=req_eos_id, cache_salt_u64=cache_salt_u64, flags=flags,
            vis_payload=vis_payload, tok_lps=tok_lps if (flags & 24) == 24 else None,
            repetition_penalty=repetition_penalty,
        )
        next_check = time.monotonic()
        try:
            while True:
                if raw_request is None:
                    code, payload = q.get()
                else:
                    # A non-streaming client that hangs up must stop the engine as a
                    # streaming one does: asked every 50 ms, whether tokens arrive or not
                    # (while decoding they arrive faster than that, so an empty queue is no clock).
                    now = time.monotonic()
                    if now >= next_check:
                        next_check = now + 0.05
                        if _client_gone(raw_request):
                            raise ClientDisconnected()
                    try:
                        code, payload = q.get(timeout=0.05)
                    except queue.Empty:
                        continue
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
        vis_payload: bytes | None = None,
        tok_lps: list | None = None,
        repetition_penalty: float = 1.0,
    ):
        loop = asyncio.get_running_loop()
        wake_ev = asyncio.Event()

        def _wake() -> None:
            # Called from the IPC reader thread; hop back onto the event loop.
            try:
                loop.call_soon_threadsafe(wake_ev.set)
            except RuntimeError:
                pass

        q, abort_fn = _start_ipc_batch_queue(
            prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
            priority=priority, yield_ms=yield_ms, presence_penalty=presence_penalty,
            req_eos_id=req_eos_id, cache_salt_u64=cache_salt_u64, flags=flags,
            vis_payload=vis_payload, wake_cb=_wake, tok_lps=tok_lps if (flags & 24) == 24 else None,
            repetition_penalty=repetition_penalty,
        )
        try:
            while True:
                try:
                    code, payload = q.get_nowait()
                except queue.Empty:
                    # Event-driven wakeup: check disconnect, clear the flag, then
                    # re-check the queue (race-free double check) before sleeping.
                    if await raw_request.is_disconnected():
                        abort_fn()
                        return
                    wake_ev.clear()
                    if not q.empty():
                        continue
                    try:
                        await asyncio.wait_for(wake_ev.wait(), timeout=0.05)
                    except asyncio.TimeoutError:
                        pass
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
        vis_payload: bytes | None = None,
        tok_lps: list | None = None,
        raw_request: Request | None = None,
        repetition_penalty: float = 1.0,
    ):
        for code, payload in stream_ipc_token_batches(
            prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
            priority=priority, yield_ms=yield_ms, presence_penalty=presence_penalty,
            req_eos_id=req_eos_id, cache_salt_u64=cache_salt_u64, flags=flags,
            vis_payload=vis_payload, tok_lps=tok_lps, raw_request=raw_request,
            repetition_penalty=repetition_penalty,
        ):
            if code < 0:
                yield (-1, payload)
                break
            for tid in payload:
                yield (tid, None)

    @app.get("/health")
    def health():
        alive = _engine_socket_alive(sock_path)
        active_now, waiting_now = slot_pool.snapshot()
        return JSONResponse({
            "status": "ok" if alive else "engine_unavailable",
            "model": served_model_name,
            "ipc_sock": sock_path,
            "max_batch": max_batch,
            "active_requests": active_now,
            "waiting_requests": waiting_now,
        }, status_code=200 if alive else 503)

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics():
        active_now, waiting_now = slot_pool.snapshot()
        return PlainTextResponse(metrics.render_prometheus(active_now, waiting_now), media_type="text/plain; version=0.0.4")

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [{
                "id": served_model_name,
                "object": "model",
                "owned_by": "aldrise-q4-engine",
                "max_model_len": max_ctx,
                "modalities": ["text", "image"],
                "input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "capabilities": {
                    "vision": True,
                    "image": True,
                    "tools": True,
                    "tool_call": True,
                    "reasoning": True,
                },
                "architecture": {
                    "modality": "text+image->text",
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["text"],
                },
            }],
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

    def _explicit_zero_max_tokens(req: dict[str, Any]) -> bool:
        for key in ("max_tokens", "max_completion_tokens"):
            if key in req and req.get(key) is not None:
                try:
                    return int(req[key]) == 0
                except (TypeError, ValueError):
                    return False
        return False

    class _IdTextStream:
        """Incremental UTF-8-safe text from an append-only token-id stream.

        Re-decodes the accumulated ids and emits only the stable prefix, holding
        back trailing U+FFFD produced by an incomplete multi-byte sequence until
        the following tokens complete it (shared by all streaming endpoints).
        """
        def __init__(self, skip_special: bool = True):
            self.ids: list[int] = []
            self.skip_special = skip_special
            self.emitted = ""

        def push(self, ids: list[int], force: bool = False) -> str:
            if ids:
                self.ids.extend(ids)
            full = _tok_decode(self.ids, skip_special_tokens=self.skip_special)
            stable = full if force else full.rstrip("\ufffd")
            delta = stable[len(self.emitted):] if stable.startswith(self.emitted) else stable
            self.emitted = stable
            return delta

        def flush(self) -> str:
            return self.push([], force=True)

    class _StopFilter:
        """Exact non-streaming-parity stop holdback (handles overlapping stop sequences)."""
        def __init__(self, stops: list[str]):
            self.stops = [s for s in stops if isinstance(s, str) and s]
            self.buf = ""
            self.matched: str | None = None

        def _holdback_cut(self, best_pos: int, best_idx: int) -> tuple[int, bool]:
            buf = self.buf
            buf_len = len(buf)
            cut = buf_len if best_pos == -1 else best_pos
            deferred = False
            for idx, ss in enumerate(self.stops):
                hi = min(len(ss) - 1, buf_len)
                for k in range(hi, 0, -1):
                    start_pos = buf_len - k
                    if best_pos != -1 and (start_pos > best_pos or (start_pos == best_pos and idx >= best_idx)):
                        continue
                    if buf.endswith(ss[:k]):
                        deferred = True
                        if start_pos < cut:
                            cut = start_pos
                        break
            return cut, deferred

        def feed(self, text: str) -> tuple[str, str | None]:
            if self.matched is not None:
                return "", self.matched
            if not self.stops:
                return text, None
            self.buf += text
            best_pos = -1
            best_idx = -1
            best_stop: str | None = None
            for idx, ss in enumerate(self.stops):
                p = self.buf.find(ss)
                if p != -1 and (best_pos == -1 or p < best_pos):
                    best_pos, best_idx, best_stop = p, idx, ss
            cut, deferred = self._holdback_cut(best_pos, best_idx)
            if best_stop is not None and not deferred:
                out = self.buf[:best_pos]
                self.buf = ""
                self.matched = best_stop
                return out, best_stop
            out = self.buf[:cut]
            self.buf = self.buf[cut:]
            return out, None

        def flush_with_match(self) -> tuple[str, str | None]:
            if self.matched is not None:
                self.buf = ""
                return "", self.matched
            if not self.buf:
                return "", None
            best_pos = -1
            best_stop: str | None = None
            for ss in self.stops:
                p = self.buf.find(ss)
                if p != -1 and (best_pos == -1 or p < best_pos):
                    best_pos, best_stop = p, ss
            if best_stop is not None:
                out = self.buf[:best_pos]
                self.buf = ""
                self.matched = best_stop
                return out, best_stop
            out, self.buf = self.buf, ""
            return out, None

        def flush(self) -> str:
            out, _ = self.flush_with_match()
            return out

    def _apply_stops(text: str, stops: list[str]) -> tuple[str, str | None]:
        if not stops:
            return text, None
        best_pos: int | None = None
        best_stop: str | None = None
        for ss in stops:
            p = text.find(ss)
            if p != -1 and (best_pos is None or p < best_pos):
                best_pos, best_stop = p, ss
        if best_pos is None:
            return text, None
        return text[:best_pos], best_stop

    @app.post("/v1/completions")
    def completions(raw_request: Request, req: dict[str, Any] = Body(...)):
        prompt = req.get("prompt", "")
        if _explicit_zero_max_tokens(req):
            # Prompt-only scoring is not carried over the generation IPC protocol.
            # Reject before dispatch instead of silently coercing 0 -> 4096.
            raise HTTPException(status_code=400,
                                detail="max_tokens=0 prompt-only scoring is not supported by the generation IPC; use prompt_logprobs without echo or send max_tokens>=1")
        max_tokens = _extract_max_tokens(req, 4096)
        temp, top_p, top_k, seed, rsm_mode, presence_penalty = _extract_sampling(req)
        repetition_penalty, rp_err = _extract_repetition_penalty(req)
        if rp_err:
            return JSONResponse({"error": {"message": rp_err, "type": "invalid_request_error"}}, status_code=400)
        stream = bool(req.get("stream", False))
        ignore_eos = bool(req.get("ignore_eos", False))
        raw_stop = req.get("stop")
        if isinstance(raw_stop, str):
            stop_seqs = [raw_stop] if raw_stop else []
        elif isinstance(raw_stop, list):
            stop_seqs = [str(x) for x in raw_stop if isinstance(x, str) and x]
        else:
            stop_seqs = []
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
                detail=(f"prompt_tokens ({len(prompt_ids)}) is {len(prompt_ids) - max_ctx + 1} over the limit: "
                        f"engine max_ctx ({max_ctx}) allows at most {max_ctx - 1} prompt tokens so 1 output token fits."),
            )
        max_tokens = max(1, min(max_tokens, max_ctx - len(prompt_ids)))

        if not stream:
            gen_ids = []
            stats: dict[str, Any] = {}
            for tid, st in stream_ipc_tokens(
                prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
                presence_penalty=presence_penalty, req_eos_id=req_eos,
                cache_salt_u64=cache_salt_u64, flags=flags, raw_request=raw_request,
                repetition_penalty=repetition_penalty,
            ):
                if tid < 0:
                    stats = st or {}
                else:
                    gen_ids.append(tid)
            metrics.record(len(prompt_ids), len(gen_ids), stats, saw_batch=bool(stats.get("saw_batch", False)))
            if os.environ.get("Q4_RC18_IDS") == "1":
                _audit_ids(prompt_ids, gen_ids, stats)
            gen_text = _tok_decode(gen_ids, skip_special_tokens=skip_special)
            gen_text, matched_stop = _apply_stops(gen_text, stop_seqs)
            if want_echo:
                p_txt = prompt_str_orig if prompt_str_orig is not None else _tok_decode(prompt_ids, skip_special_tokens=False)
                text = p_txt + gen_text
            else:
                text = gen_text
            fin_reason = "stop" if (matched_stop is not None or (not ignore_eos and gen_ids and gen_ids[-1] in (eos_id, 248044, 248046))) else "length"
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
            id_stream = _IdTextStream(skip_special=skip_special)
            stop_filter = _StopFilter(stop_seqs)
            stop_hit: str | None = None
            async for code, payload in stream_ipc_token_batches_async(
                raw_request, prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
                presence_penalty=presence_penalty, req_eos_id=req_eos,
                cache_salt_u64=cache_salt_u64, repetition_penalty=repetition_penalty,
            ):
                if code < 0:
                    stats = payload or {}
                    tail = id_stream.flush()
                    emit_tail, mtail = stop_filter.feed(tail)
                    if mtail is not None:
                        stop_hit = mtail
                    flushed_tail, mflush = stop_filter.flush_with_match()
                    if mflush is not None and stop_hit is None:
                        stop_hit = mflush
                    emit_tail += flushed_tail
                    if emit_tail:
                        chunk = {
                            "id": req_id, "object": "text_completion", "created": created,
                            "model": req.get("model", served_model_name),
                            "choices": [{"index": 0, "text": emit_tail, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    metrics.record(len(prompt_ids), len(gen_ids), stats, saw_batch=bool(stats.get("saw_batch", False)))
                    fin_reason = "stop" if (stop_hit is not None or (not ignore_eos and gen_ids and gen_ids[-1] in (eos_id, 248044, 248046))) else "length"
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
                    if stop_hit is not None:
                        continue
                    text_delta = id_stream.push([tid])
                    if not text_delta:
                        continue
                    emit, matched = stop_filter.feed(text_delta)
                    if matched is not None:
                        stop_hit = matched
                    if not emit:
                        continue
                    chunk = {
                        "id": req_id, "object": "text_completion", "created": created,
                        "model": req.get("model", served_model_name),
                        "choices": [{"index": 0, "text": emit, "token_ids": [tid], "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    if matched is not None:
                        break

        return StreamingResponse(
            _evict_frames(sse_gen()),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    def _extract_image_src_from_part(p: dict[str, Any]) -> str | None:
        pt = p.get("type")
        if pt == "image_url":
            iu = p.get("image_url")
            if isinstance(iu, dict) and iu.get("url"):
                return str(iu["url"])
            if isinstance(iu, str) and iu:
                return iu
        elif pt == "image":
            if isinstance(p.get("image"), str) and p["image"]:
                return str(p["image"])
            src = p.get("source")
            if isinstance(src, dict):
                st = src.get("type")
                if st == "base64" and src.get("data"):
                    mt = src.get("media_type") or "image/png"
                    return f"data:{mt};base64,{src['data']}"
                if st == "url" and src.get("url"):
                    return str(src["url"])
        return None

    def _normalize_messages_for_template(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
        norm: list[dict[str, Any]] = []
        image_sources: list[str] = []
        # GitHub Issue #6: clamp pre-poisoned multi-turn histories. An assistant turn
        # rendered *before* the latest user message whose reasoning_content ends mid-
        # sentence (no . ! ? \n) is a stump (e.g. "Actually, let me"); append a short
        # closure note so the model cannot echo it into a cross-turn reply/tool loop.
        last_user_idx = -1
        for _i, _m in enumerate(messages):
            if isinstance(_m, dict) and _m.get("role") == "user":
                last_user_idx = _i
        for msg_idx, m in enumerate(messages):
            if not isinstance(m, dict):
                norm.append(m)
                continue
            nm = dict(m)
            content = nm.get("content")
            if content is None:
                nm["content"] = ""
            elif isinstance(content, list):
                has_img = any(isinstance(p, dict) and _extract_image_src_from_part(p) is not None for p in content)
                if not has_img:
                    parts = []
                    for p in content:
                        if isinstance(p, dict) and p.get("type") == "text":
                            parts.append(str(p.get("text", "")))
                        elif isinstance(p, str):
                            parts.append(p)
                    nm["content"] = "".join(parts)
                else:
                    mm_parts: list[dict[str, Any]] = []
                    for p in content:
                        if isinstance(p, dict):
                            img_src = _extract_image_src_from_part(p)
                            if img_src is not None:
                                image_sources.append(img_src)
                                mm_parts.append({"type": "image"})
                            elif p.get("type") == "text":
                                mm_parts.append({"type": "text", "text": str(p.get("text", ""))})
                        elif isinstance(p, str):
                            mm_parts.append({"type": "text", "text": p})
                    if nm.get("role") == "tool":
                        # Qwen4 chat template renders tool role content as string; promote image attachments cleanly
                        txt_only = "".join(x.get("text", "") for x in mm_parts if x.get("type") == "text")
                        img_only = [x for x in mm_parts if x.get("type") == "image"]
                        nm["content"] = txt_only
                        norm.append(nm)
                        if img_only:
                            norm.append({"role": "user", "content": img_only})
                        continue
                    nm["content"] = mm_parts
            # Bridge OpenAI/vLLM "reasoning" field to HuggingFace Qwen3.6 Jinja "reasoning_content"
            if "reasoning_content" not in nm and isinstance(nm.get("reasoning"), str):
                nm["reasoning_content"] = nm["reasoning"]
            # Issue #6: only historical assistant turns (< latest user) are sanitized.
            if nm.get("role") == "assistant" and msg_idx < last_user_idx:
                rc = nm.get("reasoning_content")
                if isinstance(rc, str):
                    tail = rc.rstrip()
                    if tail and tail[-1] not in ".?!\n":
                        nm["reasoning_content"] = tail + " (thinking concluded.)"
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
        return norm, image_sources

    def _tok_chat_encode_with_vision(
        messages: list[dict[str, Any]],
        tpl_kwargs: dict[str, Any],
        image_sources: list[str],
        *,
        direct: bool = False,
    ) -> tuple[list[int], bool, bytes | None]:
        if not image_sources:
            pids, ends_think = _tok_chat_encode(messages, tpl_kwargs, direct=direct)
            return pids, ends_think, None

        encoded_imgs = [vision_sidecar.encode_image(src) for src in image_sources]
        ids_stub, ends_think = _tok_chat_encode(messages, tpl_kwargs)
        n_stubs = sum(1 for t in ids_stub if t == image_pad_id)
        if n_stubs != len(encoded_imgs):
            raise HTTPException(
                status_code=400,
                detail=f"Multimodal placeholder count mismatch: template emitted {n_stubs} image stubs for {len(encoded_imgs)} images.",
            )

        exp_ids: list[int] = []
        pos3 = array.array("i")
        span_blobs: list[bytes] = []
        cur_pos = 0
        img_idx = 0

        for tok_id in ids_stub:
            if tok_id == image_pad_id:
                n_vis, llm_h, llm_w, bf16_bytes, img_hash_u64 = encoded_imgs[img_idx]
                img_idx += 1
                start_seq = len(exp_ids)
                exp_ids.extend([image_pad_id] * n_vis)
                for h_i in range(llm_h):
                    ph = cur_pos + h_i
                    for w_i in range(llm_w):
                        pos3.append(cur_pos)
                        pos3.append(ph)
                        pos3.append(cur_pos + w_i)
                cur_pos += max(llm_h, llm_w)
                span_blobs.append(struct.pack("<IIQ", start_seq, n_vis, img_hash_u64) + bf16_bytes)
            else:
                exp_ids.append(tok_id)
                pos3.append(cur_pos)
                pos3.append(cur_pos)
                pos3.append(cur_pos)
                cur_pos += 1

        if sys.byteorder != "little":
            pos3.byteswap()
        mrope_delta = cur_pos - len(exp_ids)
        vis_hdr = struct.pack("<iI", mrope_delta, len(span_blobs))
        vis_payload = vis_hdr + b"".join(span_blobs) + pos3.tobytes()
        return exp_ids, ends_think, vis_payload

    def _chat_controls(req, messages):
        raw = req.get("stop")
        stops = [] if raw is None else [raw] if isinstance(raw, str) else raw
        if not isinstance(stops, list) or len(stops) > 4 or any(
                not isinstance(v, str) or not 0 < len(v) <= 512 for v in stops):
            raise HTTPException(400, "Expected up to four nonempty stop strings (max 512 characters)")
        fmt = req.get("response_format")
        if fmt is None or fmt == {"type": "text"}:
            return stops, None
        if not isinstance(fmt, dict) or fmt.get("type") not in ("json_object", "json_schema"):
            raise HTTPException(400, "Unknown response_format")
        if stops or req.get("tools") or req.get("stream"):
            raise HTTPException(400, "Validated JSON requires non-streaming chat without tools or stop strings")
        schema = {"type": "object"}
        if fmt["type"] == "json_schema":
            spec = fmt.get("json_schema")
            schema = spec.get("schema") if isinstance(spec, dict) else None
            if not isinstance(schema, dict) or schema.get("type") != "object":
                raise HTTPException(400, "Expected an object schema")
        # Explicitly bound supported JSON Schema keywords. Never resolve external resources.
        def check(node, depth=0):
            if depth > 8 or not isinstance(node, dict) or node.get("type") not in (
                    "object", "array", "string", "integer", "number", "boolean", "null"):
                raise HTTPException(400, "Unsupported schema node or depth")
            allowed = {"type", "description", "title", "enum"}
            if node["type"] == "object":
                allowed.update(("properties", "required", "additionalProperties"))
                props = node.get("properties", {})
                required = node.get("required", [])
                if (not isinstance(props, dict) or not isinstance(required, list) or
                        any(not isinstance(k, str) or k not in props for k in required) or
                        not isinstance(node.get("additionalProperties", True), bool)):
                    raise HTTPException(400, "Invalid object schema")
                for child in props.values():
                    check(child, depth + 1)
            elif node["type"] == "array":
                allowed.add("items")
                check(node.get("items"), depth + 1)
            if set(node) - allowed:
                raise HTTPException(400, "Unsupported schema keyword")
        encoded = json.dumps(schema, ensure_ascii=False)
        if len(encoded) > 8192:
            raise HTTPException(400, "Schema too large")
        check(schema)
        try:
            from jsonschema import Draft202012Validator as Validator
            from jsonschema.exceptions import SchemaError
        except ImportError:
            raise HTTPException(501, "JSON validation dependency unavailable")
        try:
            Validator.check_schema(schema)
        except SchemaError:
            raise HTTPException(400, "Invalid response schema")
        if not messages or messages[-1].get("role") != "user" or not isinstance(messages[-1].get("content"), str):
            raise HTTPException(400, "Validated JSON requires a final text user message")
        messages[-1] = dict(messages[-1], content=messages[-1]["content"] +
            "\nReturn only a JSON object that satisfies this JSON Schema, without markdown or commentary:\n" + encoded)
        return stops, Validator(schema)

    def _validated_json(text, validator):
        def unique(pairs):
            obj = dict(pairs)
            if len(obj) != len(pairs):
                raise ValueError("duplicate key")
            return obj
        try:
            text = (text or "").strip()
            if text.startswith(("```json\n", "```\n")) and text.endswith("```"):
                text = text.split("\n", 1)[1][:-3].strip()
            obj = json.loads(text, object_pairs_hook=unique)
            encoded = json.dumps(obj, allow_nan=False, ensure_ascii=True)
            if validator.is_valid(obj):
                return encoded
        except (ValueError, RecursionError):
            pass
        raise HTTPException(422, "Generated output failed JSON validation")

    def _chat_logprobs(req):
        # The engine scores every generated token (IPC flags 8 and 16) on the row it samples from.
        # Returns how many alternatives to list, or None when logprobs are off.
        lp, top = req.get("logprobs"), req.get("top_logprobs")
        if lp is not None and not isinstance(lp, bool):
            raise HTTPException(400, "logprobs must be a boolean")
        if top is not None and (isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= 20):
            raise HTTPException(400, "top_logprobs must be an integer from 0 to 20")
        if not lp:
            if top:
                raise HTTPException(400, "top_logprobs requires logprobs=true")
            return None
        return top or 0

    def _first_token_logprobs(stats, top_n):
        lps = stats.get("first_lps")
        if not lps:
            raise HTTPException(501, "logprobs are not available in this engine configuration (TP=1 with the BF16 lm_head only)")
        def item(tid, lp):
            text = _tok_decode([tid], skip_special_tokens=False)
            # A non-finite value is null, as q4_http writes it (NaN is not JSON).
            lp = lp if lp - lp == 0.0 else None
            return {"token": text, "logprob": lp, "bytes": list(text.encode("utf-8"))}
        return [dict(item(*lps[0]), top_logprobs=[item(*e) for e in lps[1:1 + top_n]])]

    def _token_logprob(tid, rec, top_n):
        # One flag-16 record: entry 0 must be the token that was emitted.
        if not rec:
            raise HTTPException(501, "logprobs are not available in this engine configuration (TP=1 with the BF16 lm_head only)")
        if rec[0][0] != tid:
            raise HTTPException(500, "engine logprobs do not belong to the emitted token")
        return _first_token_logprobs({"first_lps": rec}, top_n)[0]

    def _with_token_logprobs(source, tok_lps, top_n, lp_out):
        # Same protocol as stream_ipc_tokens; lp_out gets one entry per token before the token goes on.
        for tid, st in source:
            if tid >= 0:
                lp_out.append(_token_logprob(tid, tok_lps[len(lp_out)] if len(tok_lps) > len(lp_out) else None, top_n))
            yield tid, st

    async def _with_token_logprobs_async(source, tok_lps, top_n, lp_out):
        # Same protocol as stream_ipc_token_batches_async.
        async for code, payload in source:
            if code >= 0:
                for tid in payload:
                    lp_out.append(_token_logprob(tid, tok_lps[len(lp_out)] if len(tok_lps) > len(lp_out) else None, top_n))
            yield code, payload

    async def _chat_logprob_frames(source, lp_out):
        # Each chunk with a choice carries the entries of the tokens received since the previous one;
        # in order they add up to the list of a non-streamed answer. A failure after the response has
        # started ends the stream with an error chunk.
        sent = 0
        try:
            async for raw in source:
                if sent < len(lp_out) and raw.startswith("data: {"):
                    data = json.loads(raw[5:])
                    if data.get("choices"):
                        data["choices"][0]["logprobs"] = {"content": lp_out[sent:]}
                        sent = len(lp_out)
                        raw = f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                yield raw
        except EngineEvicted:
            raise  # _evict_frames answers it in the shape a client retries on
        except Exception as exc:
            msg = str(exc.detail) if isinstance(exc, HTTPException) else str(exc)
            yield f"data: {json.dumps({'error': {'message': msg, 'type': 'server_error'}})}\n\n"
            yield "data: [DONE]\n\n"

    async def _chat_stop_frames(source, stops):
        # Only visible text participates. Preserve native usage and close on disconnect.
        pending = ""
        matched = False
        last = None
        def frame(chunk):
            return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        try:
            async for raw in source:
                if raw.strip() == "data: [DONE]":
                    yield raw
                    continue
                data = json.loads(raw[5:])
                if not data.get("choices"):
                    yield raw
                    continue
                choice = data["choices"][0]
                text = choice.get("delta", {}).get("content")
                if isinstance(text, str):
                    if matched:
                        continue
                    pending += text
                    last = data
                    clean, hit = _apply_stops(pending, stops)
                    # An earlier partial match can supersede a complete later one.
                    hold = max((n for s in stops for n in range(1, min(len(s), len(pending)+1))
                                if pending.endswith(s[:n])), default=0)
                    cut = len(pending) - hold
                    if hit is not None and len(clean) <= cut:
                        matched = True
                        pending = ""
                    else:
                        clean, pending = pending[:cut], pending[cut:]
                    if clean:
                        choice["delta"]["content"] = clean
                        yield frame(data)
                    continue
                if pending:
                    tail, hit = _apply_stops(pending, stops)
                    matched = hit is not None
                    pending = ""
                    if tail:
                        last["choices"][0]["delta"]["content"] = tail
                        yield frame(last)
                if choice.get("finish_reason") is not None and matched:
                    choice["finish_reason"] = "stop"
                    yield frame(data)
                elif not matched:
                    yield raw
        finally:
            await source.aclose()

    @app.post("/v1/chat/completions")
    def chat_completions(raw_request: Request, req: dict[str, Any] = Body(...)):
        messages, image_sources = _normalize_messages_for_template(req.get("messages", []))
        stops, validator = _chat_controls(req, messages)
        logprobs_top = _chat_logprobs(req)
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
        # Check raw content before the normalizer can flatten text blocks to strings.
        direct = tools is None and all(isinstance(m, dict) and isinstance(m.get("content"), str)
                                   for m in req.get("messages", []))
        prompt_ids, prompt_ends_with_think, vis_payload = _tok_chat_encode_with_vision(
            messages, tpl_kwargs, image_sources, direct=direct)
        if len(prompt_ids) >= max_ctx:
            raise HTTPException(
                status_code=400,
                detail=(f"prompt_tokens ({len(prompt_ids)}) is {len(prompt_ids) - max_ctx + 1} over the limit: "
                        f"engine max_ctx ({max_ctx}) allows at most {max_ctx - 1} prompt tokens so 1 output token fits."),
            )
        max_tokens = _extract_max_tokens(req, 16384)
        if is_title_gen:
            max_tokens = min(max_tokens, 64)
        max_tokens = max(1, min(max_tokens, max_ctx - len(prompt_ids)))
        temp, top_p, top_k, seed, rsm_mode, presence_penalty = _extract_sampling(req)
        repetition_penalty, rp_err = _extract_repetition_penalty(req)
        if rp_err:
            return JSONResponse({"error": {"message": rp_err, "type": "invalid_request_error"}}, status_code=400)
        stream = bool(req.get("stream", False))
        ignore_eos = bool(req.get("ignore_eos", False))
        req_eos = 0x7FFFFFFF if ignore_eos else eos_id
        cache_salt_u64 = _hash_cache_salt(req)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        # Explicit utility scheduling must not change the prompt or requested output length.
        title_fast = len(prompt_ids) <= 2048 and (is_title_gen or req.get("title_fast") in (1, "1"))
        req_priority = 1 if title_fast else 0
        req_yield_ms = 50.0 if title_fast else 0.0
        eff_re = re_raw or str(tpl_kwargs.get("reasoning_effort", "")).strip().lower()
        chat_flags = (2 if (eff_re == "low" or 64 <= max_tokens <= 384) else 0) | (4 if title_fast else 0) | (256 if vis_payload else 0)
        lp_out: list[dict[str, Any]] = []
        tok_lps: list | None = None
        if logprobs_top is not None:
            # Stop strings are cut from the text after generation; the token list would run past them.
            if stops:
                raise HTTPException(400, "logprobs are not supported with stop")
            chat_flags |= 8 | 16
            tok_lps = []

        if not stream:
            gen_ids = []
            stats: dict[str, Any] = {}
            token_source = stream_ipc_tokens(
                prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
                priority=req_priority, yield_ms=req_yield_ms, presence_penalty=presence_penalty,
                req_eos_id=req_eos, cache_salt_u64=cache_salt_u64, flags=chat_flags,
                vis_payload=vis_payload, tok_lps=tok_lps, raw_request=raw_request,
                repetition_penalty=repetition_penalty,
            )
            if logprobs_top is not None:
                token_source = _with_token_logprobs(token_source, tok_lps, logprobs_top, lp_out)
            for tid, st in token_source:
                if tid < 0:
                    stats = st or {}
                else:
                    gen_ids.append(tid)
            metrics.record(len(prompt_ids), len(gen_ids), stats, saw_batch=bool(stats.get("saw_batch", False)))
            if os.environ.get("Q4_RC18_IDS") == "1":
                _audit_ids(prompt_ids, gen_ids, stats)
            reasoning, content_raw = _split_qwen3_reasoning(gen_ids, prompt_ends_with_think, preserve_tool_tags=bool(tools))
            content_clean, tool_calls = _parse_tool_calls(content_raw, tools)
            matched = None
            if stops and content_clean:
                content_clean, matched = _apply_stops(content_clean, stops)
            if validator is not None:
                if tool_calls or not gen_ids or gen_ids[-1] not in (eos_id, 248044, 248046):
                    raise HTTPException(422, "Incomplete JSON generation")
                content_clean = _validated_json(content_clean, validator)
            msg: dict[str, Any] = {"role": "assistant", "content": content_clean}
            if reasoning is not None:
                msg["reasoning_content"] = reasoning
            if matched is not None:
                finish_reason = "stop"
            elif tool_calls and not ignore_eos:
                msg["tool_calls"] = tool_calls
                finish_reason = "tool_calls"
            else:
                finish_reason = "stop" if (not ignore_eos and gen_ids and gen_ids[-1] in (eos_id, 248044, 248046)) else "length"
            choice: dict[str, Any] = {"index": 0, "message": msg, "finish_reason": finish_reason}
            if logprobs_top is not None:
                choice["logprobs"] = {"content": lp_out}
            return JSONResponse({
                "id": req_id, "object": "chat.completion", "created": created,
                "model": req.get("model", served_model_name),
                "choices": [choice],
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

            token_source = stream_ipc_token_batches_async(
                raw_request, prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
                priority=req_priority, yield_ms=req_yield_ms, presence_penalty=presence_penalty,
                req_eos_id=req_eos, cache_salt_u64=cache_salt_u64, flags=chat_flags,
                vis_payload=vis_payload, tok_lps=tok_lps, repetition_penalty=repetition_penalty,
            )
            if logprobs_top is not None:
                token_source = _with_token_logprobs_async(token_source, tok_lps, logprobs_top, lp_out)
            async for code, payload in token_source:
                if code < 0:
                    for frm in _flush_utf8_buf(force=True):
                        yield frm
                    for frm in _flush_tc_utf8_buf(force=True):
                        yield frm
                    stats = payload or {}
                    metrics.record(len(prompt_ids), len(gen_ids), stats, saw_batch=bool(stats.get("saw_batch", False)))
                    if os.environ.get("Q4_RC18_IDS") == "1":
                        _audit_ids(prompt_ids, gen_ids, stats)
                    d_ms = float(stats.get("decode_ms", 0.0))
                    p_ms = float(stats.get("prefill_ms", 0.0))
                    w_ms = float(stats.get("wait_ms", 0.0))
                    ds = max(1, int(stats.get("draft_steps", 0)))
                    dec_tps = (len(gen_ids) * 1000.0 / d_ms) if d_ms > 0 else 0.0
                    print(
                        f"[chat_sse] pt={len(prompt_ids)} ct={len(gen_ids)} temp={temp:.2f} top_k={top_k} pp={presence_penalty:.2f} "
                        f"wait={w_ms/1000.0:.2f}s prefill={p_ms/1000.0:.2f}s dec={d_ms/1000.0:.2f}s dec_tok_s={dec_tps:.1f} "
                        f"tok/st={len(gen_ids)/ds:.2f} cache_hits={stats.get('prefix_hits', 0)} sam={stats.get('sam_bypass_steps', 0)} "
                        f"batched={int(bool(stats.get('saw_batch', False)))} title_fast={int(title_fast)}",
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
                    if tc_streamer is not None and tid == tool_call_start_id:
                        for frm in _flush_utf8_buf(force=True):
                            yield frm
                        in_think = False
                        content_ids.append(tid)
                        tc_streamer.start_block()
                        continue
                    if not in_think:
                        content_ids.append(tid)
                    utf8_buf.append(tid)
                for frm in _flush_utf8_buf():
                    yield frm
                for frm in _flush_tc_utf8_buf():
                    yield frm

        frames = sse_gen()
        if logprobs_top is not None:
            frames = _chat_logprob_frames(frames, lp_out)
        return StreamingResponse(
            _evict_frames(_chat_stop_frames(frames, stops) if stops else frames),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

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
                user_parts: list[Any] = []
                has_user_img = False
                emitted_tool = False
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt == "tool_result":
                        trc = blk.get("content")
                        tr_imgs: list[dict[str, Any]] = []
                        if isinstance(trc, str):
                            tr_txt = trc
                        elif isinstance(trc, list):
                            t_lines = []
                            for sb in trc:
                                if not isinstance(sb, dict):
                                    continue
                                if sb.get("type") == "text":
                                    t_lines.append(str(sb.get("text", "")))
                                elif _extract_image_src_from_part(sb) is not None:
                                    tr_imgs.append(sb)
                            tr_txt = "\n".join(t_lines)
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
                        if tr_imgs:
                            oai_msgs.append({"role": "user", "content": tr_imgs})
                        emitted_tool = True
                    elif bt == "text":
                        user_parts.append({"type": "text", "text": str(blk.get("text", ""))})
                    elif _extract_image_src_from_part(blk) is not None:
                        has_user_img = True
                        user_parts.append(blk)
                if user_parts or not emitted_tool:
                    if has_user_img:
                        oai_msgs.append({"role": "user", "content": user_parts})
                    else:
                        oai_msgs.append({"role": "user", "content": "\n".join(p.get("text", "") for p in user_parts)})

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
        raw_oai_msgs, _, tpl_kwargs, _ = _convert_anthropic_request(req)
        oai_msgs, image_sources = _normalize_messages_for_template(raw_oai_msgs)
        prompt_ids, _, _ = _tok_chat_encode_with_vision(oai_msgs, tpl_kwargs, image_sources)
        return JSONResponse({"input_tokens": len(prompt_ids)})

    @app.post("/v1/messages")
    def anthropic_messages(raw_request: Request, req: dict[str, Any] = Body(...)):
        raw_oai_msgs, oai_tools, tpl_kwargs, want_thinking = _convert_anthropic_request(req)
        oai_msgs, image_sources = _normalize_messages_for_template(raw_oai_msgs)
        prompt_ids, prompt_ends_with_think, vis_payload = _tok_chat_encode_with_vision(oai_msgs, tpl_kwargs, image_sources)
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
        repetition_penalty, rp_err = _extract_repetition_penalty(req)
        if rp_err:
            return JSONResponse({"error": {"message": rp_err, "type": "invalid_request_error"}}, status_code=400)
        stream = bool(req.get("stream", False))
        stop_seqs = [str(s) for s in (req.get("stop_sequences") or []) if isinstance(s, str) and s]
        cache_salt_u64 = _hash_cache_salt(req)
        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        model_out = str(req.get("model") or served_model_name)
        # Explicit utility scheduling must not change the prompt or requested output length.
        title_fast = len(prompt_ids) <= 2048 and (is_title_gen or req.get("title_fast") in (1, "1"))
        req_priority = 1 if title_fast else 0
        req_yield_ms = 50.0 if title_fast else 0.0
        chat_flags = (2 if (str(tpl_kwargs.get("reasoning_effort", "")).lower() == "low" or 64 <= max_tokens <= 384) else 0) | (4 if title_fast else 0) | (256 if vis_payload else 0)

        if not stream:
            gen_ids: list[int] = []
            stats: dict[str, Any] = {}
            for tid, st in stream_ipc_tokens(
                prompt_ids, max_tokens, temp, top_p, top_k, seed, rsm_mode,
                priority=req_priority, yield_ms=req_yield_ms, presence_penalty=presence_penalty,
                req_eos_id=eos_id, cache_salt_u64=cache_salt_u64, flags=chat_flags,
                vis_payload=vis_payload, raw_request=raw_request, repetition_penalty=repetition_penalty,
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
            stop_filter = _StopFilter(stop_seqs)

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

            def _emit_piece(piece: str, is_think_phase: bool, apply_stop: bool = True) -> list[str]:
                nonlocal open_blk_kind, open_blk_idx, next_blk_idx, text_accum, matched_stop
                if not piece:
                    return []
                if is_think_phase and not want_thinking:
                    return []
                target_kind = "thinking" if is_think_phase else "text"
                if apply_stop and not is_think_phase and stop_filter.stops:
                    piece, m = stop_filter.feed(piece)
                    if m is not None:
                        matched_stop = m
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
                vis_payload=vis_payload, repetition_penalty=repetition_penalty,
            ):
                if code < 0:
                    for frm in _flush_utf8(force=True):
                        yield frm
                    stop_tail = stop_filter.flush()
                    if stop_tail:
                        for frm in _emit_piece(stop_tail, False, apply_stop=False):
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
                    if tc_streamer is not None and tid == tool_call_start_id:
                        for frm in _flush_utf8(force=True):
                            yield frm
                        in_think = False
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

        return StreamingResponse(
            _evict_frames(anthropic_sse_gen(), anthropic=True),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    # Test/debug hooks (used by tests/test_server_ipc_fast.py) without touching the live server.
    app.state.tok = tok
    app.state.is_qwen4_native = is_qwen4_native
    app.state.tok_chat_encode = _tok_chat_encode
    app.state.tok_chat_encode_with_vision = _tok_chat_encode_with_vision
    app.state.normalize_messages_for_template = _normalize_messages_for_template

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ipc-sock", default="/tmp/q4_engine.sock")
    ap.add_argument("--tokenizer", default=os.environ.get("ALDRISE_TOKENIZER", "Qwen/Qwen4-35B-A3B"))
    ap.add_argument("--served-model-name", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--default-rsm", default="block", choices=["block", "standard"])
    ap.add_argument("--max-batch", type=int, default=1)
    ap.add_argument("--max-ctx", type=int, default=int(os.environ.get("ALDRISE_MAX_CTX", "1048576")))
    ap.add_argument("--preload-vision", action=argparse.BooleanOptionalAction, default=None,
                    help="Load vision before HTTP readiness (Q4_PRELOAD_VISION, default 1)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8014)
    args = ap.parse_args()
    app = create_app(
        args.ipc_sock, args.tokenizer, args.served_model_name, args.default_rsm,
        max_batch=args.max_batch, max_ctx=args.max_ctx, preload_vision=args.preload_vision,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
