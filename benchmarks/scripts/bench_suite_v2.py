"""Strata Inkling-2-Mini Multi-Worker Optimization & Benchmark Harness v2.

Extends bench_suite.py with:
  - --http-mode {urllib,keepalive,sse} (default: urllib)
  - --stagger-ms <float> (default: 0.0)
  - --reasoning-effort {none,minimal,low,medium,high,tiered} (default: none)
  - Extra telemetry: avg_completion_tokens, empty_replies, runaway_thinking_count
  - --suites heldout_v2: 40 completely unseen execution/schema-validated tasks

Preserves all original bench_suite.py defaults and behavior when new flags are omitted.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import http.client
import json
import os
import queue
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

STRATA_PY = r"${STRATA_ROOT}\Runtime\components\control\0.1.72\python\python.exe"
STRATA_CTL = r"${STRATA_ROOT}\Runtime\components\control\0.1.72"
INKLING_EXE = r"${STRATA_ROOT}\Runtime\components\shapes\inkling2\engine\0.1.72-windows-x86_64-cuda-cuda13\strata-inkling.exe"
TOKENIZER_DIR = r"${STRATA_ROOT}\Models\packs\inkling-2-mini-sq-15\tokenizer"
DFLASH2_PATH = r"${STRATA_ROOT}\Models\inkling-2-mini\dflash2.safetensors"


# ==============================================================================
# GPU Telemetry Sampler
# ==============================================================================

class GpuSampler:
    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.samples: list[dict] = []
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start()

    def _run(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.free,utilization.gpu,clocks.current.sm,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=3).strip()
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 6:
                    self.samples.append({
                        "t": time.time(),
                        "vram_used_mib": float(parts[0]),
                        "vram_free_mib": float(parts[1]),
                        "gpu_util_pct": float(parts[2]),
                        "sm_mhz": float(parts[3]),
                        "power_w": float(parts[4]),
                        "temp_c": float(parts[5]),
                    })
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> dict:
        self._stop.set()
        self._t.join(timeout=2)
        if not self.samples:
            return {}
        vram = [s["vram_used_mib"] for s in self.samples]
        free = [s["vram_free_mib"] for s in self.samples]
        util = [s["gpu_util_pct"] for s in self.samples]
        sm = [s["sm_mhz"] for s in self.samples]
        pwr = [s["power_w"] for s in self.samples]
        tmp = [s["temp_c"] for s in self.samples]
        return {
            "n_samples": len(self.samples),
            "vram_peak_mib": round(max(vram), 1),
            "vram_med_mib": round(statistics.median(vram), 1),
            "vram_min_free_mib": round(min(free), 1),
            "gpu_util_med_pct": round(statistics.median(util), 1),
            "gpu_util_max_pct": round(max(util), 1),
            "sm_med_mhz": round(statistics.median(sm), 1),
            "sm_min_mhz": round(min(sm), 1),
            "power_max_w": round(max(pwr), 1),
            "power_med_w": round(statistics.median(pwr), 1),
            "temp_max_c": round(max(tmp), 1),
        }


# ==============================================================================
# Isolated Strata HTTP Server Management
# ==============================================================================

def find_free_port(start: int = 18820, end: int = 18990) -> int:
    for p in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("No free port in 18820..18990")


def parse_engine_log(log_text: str) -> dict:
    info: dict = {}
    m = re.search(r"trunk=([\d.]+)\s*GB.*experts=(\d+)\s+GPU0\s+\+\s+(\d+)\s+GPU-1\s+/\s+(\d+)\s+host", log_text)
    if m:
        info["trunk_gb"] = float(m.group(1))
        info["vram_experts"] = int(m.group(2))
        info["gpu1_experts"] = int(m.group(3))
        info["ram_experts"] = int(m.group(4))
        info["total_experts"] = info["vram_experts"] + info["gpu1_experts"] + info["ram_experts"]
        info["vram_resident_pct"] = round(100.0 * info["vram_experts"] / max(info["total_experts"], 1), 2)
    else:
        m2 = re.search(r"trunk=([\d.]+)\s*GB.*experts=(\d+)\s+VRAM\s+/\s+(\d+)\s+host", log_text)
        if m2:
            info["trunk_gb"] = float(m2.group(1))
            info["vram_experts"] = int(m2.group(2))
            info["gpu1_experts"] = 0
            info["ram_experts"] = int(m2.group(3))
            info["total_experts"] = info["vram_experts"] + info["ram_experts"]
            info["vram_resident_pct"] = round(100.0 * info["vram_experts"] / max(info["total_experts"], 1), 2)
    m = re.search(r"Auto-sizing max_ctx \d+ -> (\d+)", log_text)
    if m:
        info["effective_ctx"] = int(m.group(1))
    m = re.search(r"context (\d+) tokens", log_text)
    if m and "effective_ctx" not in info:
        info["effective_ctx"] = int(m.group(1))
    m = re.search(r"memory:\s+(\d+)\s+MiB free after load,\s+runner\+KV took\s+(\d+)\s+MiB.*DSpark took\s+(\d+)\s+MiB,\s+(\d+)\s+MiB free now", log_text)
    if m:
        info["free_after_load_mib"] = int(m.group(1))
        info["runner_kv_mib"] = int(m.group(2))
        info["drafter_mib"] = int(m.group(3))
        info["free_after_init_mib"] = int(m.group(4))
    m = re.search(r"Auto Host KV Offload.*?global KV = (\d+) VRAM \+ (\d+) mapped host tokens \(([\d.]+) MiB host RAM, max_ctx=(\d+)\)", log_text)
    if m:
        info["vram_global_kv_tok"] = int(m.group(1))
        info["host_global_kv_tok"] = int(m.group(2))
        info["host_kv_ram_mib"] = float(m.group(3))
        info["max_ctx_actual"] = int(m.group(4))
    m = re.search(r"INFO\s+engine=([^\n]+)", log_text)
    if m:
        kv = dict(p.split("=", 1) for p in m.group(1).split() if "=" in p)
        info["engine_info"] = kv
    m = re.search(r"\[InkDFlash2\]\s+DFlash 2 drafter on:[^\n]+", log_text)
    if m:
        info["dflash2_line"] = m.group(0)
    m = re.search(r"\[InkCUDA\]\s+STRATA_INK_TAIL_SKIP is ON[^\n]+", log_text)
    if m:
        info["tail_skip_line"] = m.group(0)
    return info


class StrataServer:
    def __init__(
        self,
        model_path: str,
        parallel: int = 8,
        max_context: int = 16384,
        kv: str = "fp8",
        kv_offload: str = "auto",
        draft: str = "off",
        turbo: str = "none",  # none | turbo | turbo-max
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        log_path: str | None = None,
        tag: str = "run",
        exe_path: str | None = None,
    ):
        self.model_path = model_path
        self.parallel = parallel
        self.max_context = max_context
        self.kv = kv
        self.kv_offload = kv_offload
        self.draft = draft
        self.turbo = turbo
        self.extra_args = extra_args or []
        self.extra_env = extra_env or {}
        self.tag = tag
        self.exe_path = exe_path or INKLING_EXE
        self.port = find_free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.log_path = log_path or os.path.join(tempfile.gettempdir(), f"strata_{tag}_{self.port}.log")
        self.cfg_path = os.path.join(tempfile.gettempdir(), f"strata_cfg_{tag}_{self.port}.json")
        self.proc: subprocess.Popen | None = None
        self.log_fh = None

    def start(self, timeout_s: float = 240.0) -> dict:
        args = [
            "--native", self.model_path,
            "--max-context", str(self.max_context),
            "--parallel", str(self.parallel),
            "--kv", self.kv,
            "--kv-offload", self.kv_offload,
        ]
        if self.turbo == "turbo":
            args.append("--turbo")
        elif self.turbo == "turbo-max":
            args.append("--turbo-max")
        args.extend(self.extra_args)

        lib_dirs = []
        if self.exe_path != INKLING_EXE:
            cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin"
            if os.path.isdir(cuda_bin):
                lib_dirs.append(cuda_bin)
        cfg = {
            "exe": self.exe_path,
            "args": args,
            "cwd": STRATA_CTL,
            "tokenizer": TOKENIZER_DIR,
            "model_name": f"inkling-2-mini-{self.tag}",
            "arch": "inkling2_loop",
            "log": self.log_path + ".engine.log",
            "lib_dirs": lib_dirs,
            "port": self.port,
            "host": "127.0.0.1",
            "parallel": self.parallel,
            "drafting": "off" if self.draft == "off" else self.draft,
            "gpu": 0,
            "gpus_asked": True,
            "vision": False,
        }
        Path(self.cfg_path).write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        env = dict(os.environ)
        env["STRATA_INKLING_EFFORT"] = "none"
        env["STRATA_PAR_COUNTERS"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if self.draft != "off" and os.path.isfile(DFLASH2_PATH):
            env.setdefault("STRATA_INK_DFLASH2", DFLASH2_PATH)
        env.update(self.extra_env)

        self.log_fh = open(self.log_path, "w", encoding="utf-8", errors="replace")
        cmd = [
            STRATA_PY, "-m", "serve.server",
            "--engine", "strata",
            "--config", self.cfg_path,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--no-api-key",
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=STRATA_CTL,
            env=env,
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )

        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            if self.proc.poll() is not None:
                self.log_fh.flush()
                tail = Path(self.log_path).read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"Strata server exited early ({self.proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=2) as r:
                    if r.status == 200:
                        body = json.loads(r.read().decode("utf-8", "replace"))
                        if body.get("status") in ("ok", "ready", "healthy") or body.get("ok"):
                            break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            self.stop()
            raise RuntimeError(f"Strata server timed out waiting for /health after {timeout_s}s")

        combined = ""
        for p in (self.log_path, self.log_path + ".engine.log"):
            if os.path.isfile(p):
                combined += Path(p).read_text(encoding="utf-8", errors="replace") + "\n"
        info = parse_engine_log(combined)
        info["startup_s"] = round(time.perf_counter() - t0, 2)
        info["port"] = self.port
        return info

    def stop(self):
        if self.proc is not None:
            pid = self.proc.pid
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            try:
                self.proc.wait(timeout=10)
            except Exception:
                pass
            self.proc = None
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:
                pass
            self.log_fh = None
        try:
            os.remove(self.cfg_path)
        except OSError:
            pass
        time.sleep(1.0)


# ==============================================================================
# HTTP Client Helper (urllib | keepalive | sse) & Reasoning Effort Policy
# ==============================================================================

_THREAD_LOCAL = threading.local()


def _get_http_conn(host: str, port: int, timeout: float, force_new: bool = False) -> http.client.HTTPConnection:
    conns = getattr(_THREAD_LOCAL, "conns", None)
    if conns is None:
        conns = {}
        _THREAD_LOCAL.conns = conns
    key = (host, port)
    conn = conns.get(key)
    if force_new and conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        conn = None
    if conn is None:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conns[key] = conn
    else:
        conn.timeout = timeout
    return conn


def _reset_http_conn(host: str, port: int):
    conns = getattr(_THREAD_LOCAL, "conns", None)
    if not conns:
        return
    conn = conns.pop((host, port), None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


def resolve_effort_and_max_tokens(
    reasoning_effort: str,
    max_tokens: int,
    domain: str = "",
    is_control: bool = False,
) -> tuple[dict, int]:
    """Resolve chat_template_kwargs and safe max_tokens floor."""
    if reasoning_effort == "none":
        return {"enable_thinking": False, "reasoning_effort": "none"}, max_tokens

    if is_control:
        return {"enable_thinking": False, "reasoning_effort": "none"}, max_tokens

    if reasoning_effort == "tiered":
        if domain in ("coding", "anim3d", "roblox", "saturated"):
            eff = "medium"
        else:
            eff = "none"
    else:
        eff = reasoning_effort

    thinking = eff != "none"
    kwargs = {"enable_thinking": thinking, "reasoning_effort": eff}
    if thinking:
        safe_mt = max(max_tokens, 1024)
    else:
        safe_mt = max(max_tokens, 512)
    return kwargs, safe_mt


def call_chat(
    base: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float = 0.0,
    timeout: float = 300.0,
    http_mode: str = "urllib",
    reasoning_effort: str = "none",
    domain: str = "",
    is_control: bool = False,
) -> dict:
    ctk, eff_max_tokens = resolve_effort_and_max_tokens(
        reasoning_effort, max_tokens, domain=domain, is_control=is_control
    )
    stream = http_mode == "sse"
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": eff_max_tokens,
        "stream": stream,
        "temperature": temperature,
        "chat_template_kwargs": ctk,
    }
    payload = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if http_mode == "keepalive":
        headers["Connection"] = "keep-alive"

    t0 = time.perf_counter()
    o: dict = {}
    text = ""
    finish = ""
    usage: dict = {}
    timings: dict = {}

    if http_mode == "urllib":
        req = urllib.request.Request(base + "/v1/chat/completions", data=payload, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                o = json.loads(r.read().decode("utf-8", "replace"))
        except Exception as e:
            return {"err": str(e), "latency_s": time.perf_counter() - t0, "max_tokens_used": eff_max_tokens}
    else:
        parsed = urllib.parse.urlparse(base)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = (parsed.path.rstrip("/") or "") + "/v1/chat/completions"

        last_err: Exception | None = None
        for attempt in range(2):
            conn = _get_http_conn(host, port, timeout, force_new=(attempt > 0))
            try:
                conn.request("POST", path, body=payload, headers=headers)
                resp = conn.getresponse()
                if resp.status != 200:
                    err_body = resp.read().decode("utf-8", "replace")[:400]
                    _reset_http_conn(host, port)
                    return {
                        "err": f"HTTP {resp.status}: {err_body}",
                        "latency_s": time.perf_counter() - t0,
                        "max_tokens_used": eff_max_tokens,
                    }
                if not stream:
                    raw_bytes = resp.read()
                    if resp.will_close:
                        _reset_http_conn(host, port)
                    o = json.loads(raw_bytes.decode("utf-8", "replace"))
                else:
                    content_parts: list[str] = []
                    while True:
                        raw_line = resp.readline()
                        if not raw_line:
                            break
                        line = raw_line.decode("utf-8", "replace").strip()
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if "error" in chunk:
                            _reset_http_conn(host, port)
                            return {
                                "err": f"SSE error: {chunk['error']}",
                                "latency_s": time.perf_counter() - t0,
                                "max_tokens_used": eff_max_tokens,
                            }
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        if chunk.get("timings"):
                            timings = chunk["timings"]
                        choices = chunk.get("choices") or []
                        if choices:
                            ch0 = choices[0]
                            delta = ch0.get("delta") or {}
                            if delta.get("content"):
                                content_parts.append(delta["content"])
                            if ch0.get("finish_reason"):
                                finish = ch0["finish_reason"]
                    if resp.will_close:
                        _reset_http_conn(host, port)
                    text = "".join(content_parts)
                last_err = None
                break
            except (http.client.HTTPException, OSError, TimeoutError) as e:
                _reset_http_conn(host, port)
                last_err = e
                if attempt == 0:
                    continue
        if last_err is not None:
            return {"err": str(last_err), "latency_s": time.perf_counter() - t0, "max_tokens_used": eff_max_tokens}

    lat = time.perf_counter() - t0
    if not stream:
        usage = o.get("usage") or {}
        timings = o.get("timings") or {}
        msg = (o.get("choices") or [{}])[0].get("message") or {}
        text = msg.get("content") or ""
        finish = (o.get("choices") or [{}])[0].get("finish_reason") or ""
    comp_tok = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    prompt_tok = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    cached_tok = int(
        timings.get("cache_n")
        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or 0
    )
    return {
        "latency_s": lat,
        "prompt_tokens": prompt_tok,
        "cached_tokens": cached_tok,
        "predicted_n": comp_tok,
        "prompt_ms": float(timings.get("prompt_ms") or 0.0),
        "predicted_ms": float(timings.get("predicted_ms") or 0.0),
        "draft_n": int(timings.get("draft_n") or 0),
        "draft_accepted": int(timings.get("draft_n_accepted") or 0),
        "finish_reason": finish,
        "max_tokens_used": eff_max_tokens,
        "text": text,
    }


# ==============================================================================
# Suite A: Exact Bonsai Apples-to-Apples (`final_ab` + `holdout_struct`)
# ==============================================================================

BONSAI_FINAL_AB = [
    ('Return JSON with keys n, sq for n={i}. Only JSON.', 48, 'json'),
    ('Write a Python function p{i}(x) returning x+{j}. Only code.', 64, 'code'),
    ('Return CSV rows for n={i} to {j} with columns n,n2. Only CSV.', 80, 'csv'),
    ('Write a JSON array of {d} zeros. Only JSON.', 32, 'json'),
    ('Write a Python list comprehension producing squares to {j}. Only code.', 48, 'code_any'),
    ('Return a JSON object mapping "a" to {i} and "b" to {j}. Only JSON.', 32, 'json'),
    ('Write a CSV with 6 rows counting from {i}. Only CSV.', 64, 'csv'),
    ('Write a Python function that sums 1..{j}. Only code.', 48, 'code'),
    ('Write a short paragraph about topic {i}.', 160, 'text'),
    ('Describe in two sentences item {i}.', 96, 'text'),
    ('Write a brief note explaining concept {i}.', 160, 'text'),
    ('Summarise idea {i} in one paragraph.', 160, 'text'),
    ('Write a short description of place {i}.', 160, 'text'),
    ('Explain term {i} briefly.', 128, 'text'),
    ('Write a paragraph about event {i}.', 160, 'text'),
    ('Describe scenario {i} in a few sentences.', 128, 'text'),
    ('Return JSON with key "k{i}" set to {j}. Only JSON.', 32, 'json'),
    ('Write Python one-liner computing {j} factorial. Only code.', 48, 'code_any'),
    ('Return CSV of 5 rows starting {i}. Only CSV.', 64, 'csv'),
    ('Write a Python function incrementing by {d}. Only code.', 48, 'code'),
    ('Write a sentence about {i}.', 96, 'text'),
    ('Explain {i} in a sentence.', 96, 'text'),
    ('Write a short line describing {i}.', 64, 'text'),
    ('Describe {i} briefly.', 96, 'text'),
]

BONSAI_HOLDOUT_STRUCT = [
    'Return a JSON object with keys "alpha", "beta", "gamma" for values {i}, {j}, "x{i}". Only JSON.',
    'Return a CSV with header id,name and 8 rows for batch {i}. Only CSV.',
    'Write a Python function named f{i} that returns {j}. Only code.',
    'Write a JSON list of 6 numbers starting at {i} stepping by {d}. Only JSON.',
    'Return YAML with keys a, b, c set to {i}, {j}, {d}. Only YAML.',
    'Write a Python dict mapping "k{n}" to {i}+n for n in 0..5. Only code.',
    'Write a CSV of 10 rows with columns x,y where y=2x, offset {i}. Only CSV.',
    'Write a Python function g{i} returning a list [0..{j}] inclusive. Only code.',
    'Return JSON with a "rows" array of 5 objects each having "i" and "v" set to {i}. Only JSON.',
    'Write a Python class K{i} whose method value returns {j}. Only code.',
    'Return a JSON array of 8 strings "p{i}-n" for n 0..7. Only JSON.',
    'Write a CSV with 12 rows, columns a,b, where a=n and b=n*{d}. Only CSV.',
]


def strip_code_fences(s: str) -> str:
    s = s.strip()
    m = re.search(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", s, re.S)
    if m:
        return m.group(1).strip()
    s = re.sub(r"^```[a-zA-Z0-9_+-]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def validate_bonsai_kind(kind: str, text: str) -> bool:
    s = text.strip()
    if not s or "[No answer:" in s:
        return False
    if kind == "json":
        s2 = strip_code_fences(s)
        try:
            json.loads(s2)
            return True
        except Exception:
            m = re.search(r"[\[{].*[\]}]", s2, re.S)
            if m:
                try:
                    json.loads(m.group(0))
                    return True
                except Exception:
                    return False
            return False
    if kind == "code":
        return ("def " in s) or ("class " in s)
    if kind == "code_any":
        return len(strip_code_fences(s)) >= 5
    if kind == "csv":
        lines = [l for l in strip_code_fences(s).splitlines() if l.strip() and "," in l]
        return len(lines) >= 3
    return len(s) > 0


# ==============================================================================
# Suite B: DeepSeek V4.1 Flash Multi-Worker Production Suite
# ==============================================================================

SHARED_WORKER_SYSTEM_PROMPT = """You are a specialized local execution worker dispatched by DeepSeek V4.1 Flash (the lead orchestrator) inside a high-throughput multi-agent software & creative engineering pipeline.

## Global Operating Contract
1. Return ONLY the requested deliverable (code, shader, module, or structured specification) with zero filler prose, zero apologies, and zero meta-commentary.
2. Follow exact symbol names, function signatures, module return patterns, and parameter types specified in the task brief.
3. Prefer deterministic, allocation-conscious, self-contained implementations with no external unlisted dependencies.
4. For Python general coding tasks: write clean Python 3.11+ code using only the standard library; handle edge cases (empty inputs, single elements, boundary conditions, negative values, duplicates) cleanly; do not include `if __name__ == "__main__"` test harnesses unless asked.
5. For Blender Python (`bpy`) 3D animation tasks:
   - Always `import bpy` and `math` / `mathutils` as needed.
   - Use modern Blender 4.x API conventions (`obj.keyframe_insert(data_path=..., frame=...)`, `action.fcurves`, `kf.interpolation = 'BEZIER'` or `'LINEAR'`, `mathutils.Vector`, `mathutils.Quaternion`, `mathutils.Euler`).
   - Avoid deprecated `bpy.context.scene.objects.link`; use `bpy.context.collection.objects.link(obj)` or `bpy.data.collections`.
   - Ensure functions are pure, modular, syntactically valid Python, and accept explicit parameters (`obj`, `start_frame`, `end_frame`, etc.) so they can be composed into multi-shot procedural animation graphs.
6. For Three.js / WebGL / GLSL programmatic 3D tasks:
   - Use clean ES module syntax (`import * as THREE from 'three'`) and standard Three.js types (`THREE.BufferGeometry`, `THREE.Quaternion`, `THREE.CatmullRomCurve3`, `THREE.ShaderMaterial`, `THREE.InstancedMesh`).
   - Keep math numerically stable (normalize vectors/quaternions, clamp `t` in `[0, 1]`, guard division by zero).
7. For Roblox Luau development tasks:
   - Start module scripts with `--!strict` when typed Luau is requested.
   - Use idiomatic Roblox APIs (`game:GetService("RunService")`, `TweenService`, `CollectionService`, `ReplicatedStorage`, `DataStoreService`, `Players`, `Workspace`, `CFrame.lookAt`, `Vector3`, `task.wait`, `task.spawn`, `task.defer`).
   - Never use deprecated `wait()`, `spawn()`, or `delay()`; always use the `task` library.
   - Never leak Python (`def `, `elif `, `None`, `import `) or JavaScript (`const `, `let `, `=>`, `===`) syntax into Luau.
   - Properly close every `function`, `if ... then`, `for ... do`, `while ... do` block with matching `end`, and return the module table at the end of ModuleScripts.
   - Wrap `DataStoreService` calls in `pcall` with retry/backoff safety and validate client arguments on server `RemoteEvent.OnServerEvent` handlers.

## Repository Architecture Reference (Shared Context Across All Workers)
- `packages/anim3d/core/keyframes.py`: Procedural keyframe curve builders, spring dampers, camera rigs, easing evaluators, and armature pose samplers for Blender 4.2+ headless batch renders.
- `packages/anim3d/web/procedural.js`: Three.js instanced particle/ribbon/camera orbit generators and GLSL vertex displacement shaders for live browser previews.
- `packages/roblox/src/ServerScriptService/`: Authoritative server gameplay services (combat hit validation, DataStore persistence with retry/session-lock, CollectionService hazard/zone tagging, RemoteEvent rate-limited dispatch).
- `packages/roblox/src/ReplicatedStorage/Shared/`: Strict Luau shared math utilities (CFrame orbit/lookAt, spring physics, tween choreography, state machines, inventory tables).
- `packages/core/python/`: High-reliability utility primitives shared by orchestrator tooling (bounded LRU caches, DAG topological schedulers, interval coalescers, token-bucket rate limiters, ring buffers, JSON flatteners, SemVer comparators, binary range search, RLE codecs, sliding-window telemetry).

## Quality & Determinism Checklist
- Verify every bracket, parenthesis, and block delimiter is balanced before finishing.
- Verify exact function/class/module names match the prompt verbatim.
- Verify boundary behavior on empty/zero/max inputs.
- Keep output concise and directly executable.""" + "\n" + (
    "# Pipeline Conventions Reference Block\n"
    + "\n".join(
        f"- Rule {k:02d}: Maintain deterministic math, explicit types, zero side-effect globals, "
        f"clean error handling, and strict API conformance for worker module slot_{k:02d}."
        for k in range(1, 36)
    )
)


def make_worker_tasks() -> list[dict]:
    """32 unseen tasks (10 unit-tested Python, 11 3D animation, 11 Roblox Luau)."""
    tasks = []

    py_specs = [
        (
            "py_lru",
            "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key)` (returns -1 if missing), and `put(self, key, value)` using `collections.OrderedDict`. Only Python code.",
            """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1 and c.get(3) == 30 and c.get(1) == 10
c.put(1, 15)
assert c.get(1) == 15
""",
        ),
        (
            "py_topo",
            "Write a Python function `topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` returning a valid topological order (each `(u, v)` means `u` before `v`). Raise `ValueError` on a cycle. Only Python code.",
            """
order = topo_sort(['a','b','c','d'], [('a','b'),('a','c'),('b','d'),('c','d')])
assert set(order) == {'a','b','c','d'} and len(order) == 4
assert order.index('a') < order.index('b') < order.index('d')
assert order.index('a') < order.index('c') < order.index('d')
try:
    topo_sort(['x','y'], [('x','y'),('y','x')])
    assert False, 'expected cycle error'
except ValueError:
    pass
""",
        ),
        (
            "py_intervals",
            "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges overlapping or touching `[start, end]` intervals and returns them sorted. Only Python code.",
            """
assert merge_intervals([]) == []
res = [tuple(x) for x in merge_intervals([(5, 7), (1, 3), (3, 4), (2, 6), (9, 10)])]
assert res == [(1, 7), (9, 10)]
""",
        ),
        (
            "py_rle",
            "Write Python functions `rle_encode(s: str) -> list[tuple[str, int]]` and `rle_decode(items: list[tuple[str, int]]) -> str` for run-length encoding. Only Python code.",
            """
assert rle_encode('') == []
assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]
assert rle_decode(rle_encode('aaabbcdddd')) == 'aaabbcdddd'
""",
        ),
        (
            "py_ring",
            "Write a Python class `RingBuffer` with `__init__(self, capacity: int)`, `push(self, item)` (overwriting oldest when full), and `items(self) -> list` returning elements oldest-to-newest. Only Python code.",
            """
rb = RingBuffer(3)
assert rb.items() == []
for x in [1, 2, 3, 4, 5]:
    rb.push(x)
assert rb.items() == [3, 4, 5]
""",
        ),
        (
            "py_flatten",
            "Write a Python function `flatten_dict(d: dict, sep: str = '.') -> dict` that recursively flattens nested dicts into dotted keys (leave lists and primitives as values; empty nested dict maps to `{}` or omitted cleanly). Only Python code.",
            """
out = flatten_dict({'a': {'b': 1, 'c': {'d': 2}}, 'e': [1, 2]})
assert out == {'a.b': 1, 'a.c.d': 2, 'e': [1, 2]}
""",
        ),
        (
            "py_bsearch",
            "Write a Python function `search_range(nums: list[int], target: int) -> tuple[int, int]` returning `(first_idx, last_idx)` of `target` in sorted `nums`, or `(-1, -1)` if absent, in O(log n) time. Only Python code.",
            """
assert tuple(search_range([1,2,2,2,3,4], 2)) == (1, 3)
assert tuple(search_range([1,2,3], 5)) == (-1, -1)
assert tuple(search_range([], 1)) == (-1, -1)
""",
        ),
        (
            "py_semver",
            "Write a Python function `compare_semver(a: str, b: str) -> int` comparing `MAJOR.MINOR.PATCH` version strings, returning `-1` if `a < b`, `0` if equal, `1` if `a > b`. Only Python code.",
            """
assert compare_semver('1.2.10', '1.2.2') == 1
assert compare_semver('0.1.72', '0.1.72') == 0
assert compare_semver('1.9.9', '2.0.0') == -1
""",
        ),
        (
            "py_sliding",
            "Write a Python function `sliding_max(nums: list[int], k: int) -> list[int]` returning the maximum of each contiguous window of size `k` in O(n) using `collections.deque`. Return `[]` if `not nums` or `k <= 0`. Only Python code.",
            """
assert sliding_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]
assert sliding_max([4], 1) == [4]
assert sliding_max([], 3) == []
""",
        ),
        (
            "py_bucket",
            "Write a Python class `TokenBucket` with `__init__(self, rate: float, capacity: float)` and `allow(self, now: float, cost: float = 1.0) -> bool` using explicit timestamp `now` (starts full at `capacity` on first call). Only Python code.",
            """
tb = TokenBucket(rate=2.0, capacity=4.0)
assert tb.allow(0.0, 3.0) is True
assert tb.allow(0.0, 2.0) is False
assert tb.allow(1.0, 2.0) is True
""",
        ),
    ]
    for tid, prompt, test_code in py_specs:
        tasks.append({"id": tid, "domain": "coding", "prompt": prompt, "max_tokens": 512, "test_code": test_code})

    anim_specs = [
        ("anim_bpy_orbit", "Write a Blender Python (`bpy`) function `animate_camera_orbit(cam, target, radius, start_frame, end_frame, revolutions=1.0)` that keyframes `cam.location` and `cam.rotation_euler` orbiting `target` with smooth tracking. Only Python code.", "bpy", ["def animate_camera_orbit", "keyframe_insert"]),
        ("anim_bpy_bounce", "Write a Blender Python (`bpy`) function `animate_elastic_bounce(obj, height, bounces, start_frame, end_frame)` that inserts damped parabolic Z-location keyframes with Bezier handle easing. Only Python code.", "bpy", ["def animate_elastic_bounce", "keyframe_insert"]),
        ("anim_bpy_pendulum", "Write a Blender Python (`bpy`) function `animate_damped_pendulum(obj, max_angle_deg, period_frames, damping, start_frame, end_frame)` keyframing `rotation_euler` X-axis oscillation. Only Python code.", "bpy", ["def animate_damped_pendulum", "keyframe_insert"]),
        ("anim_bpy_spiral", "Write a Blender Python (`bpy`) function `create_spiral_curve_path(name, turns, radius, height, steps=64)` creating a Blender NURBS/POLY curve object and linking it to the active collection. Only Python code.", "bpy", ["def create_spiral_curve_path", "curves"]),
        ("anim_bpy_armature", "Write a Blender Python (`bpy`) function `animate_walk_swing(armature_obj, left_bone, right_bone, stride_rad, cycle_frames, cycles=3)` that keyframes opposing pose bone rotations on `pose.bones`. Only Python code.", "bpy", ["def animate_walk_swing", "pose.bones"]),
        ("anim_bpy_fcurve", "Write a Blender Python (`bpy`) function `set_fcurve_easing(obj, data_path, interpolation='BEZIER', easing='EASE_IN_OUT')` that updates all matching F-Curve keyframe points on `obj.animation_data.action`. Only Python code.", "bpy", ["def set_fcurve_easing", "fcurves"]),
        ("anim_bpy_wavegrid", "Write a Blender Python (`bpy`) function `animate_wave_grid(objs, amplitude, wavelength, speed, start_frame, end_frame, step=2)` that keyframes a travelling sine wave across a list of objects' Z positions. Only Python code.", "bpy", ["def animate_wave_grid", "keyframe_insert"]),
        ("anim_py_slerp", "Write a pure Python function `quat_slerp(q0, q1, t)` taking 4-tuples `(w, x, y, z)` and float `t` in `[0, 1]`, handling shortest-path hemisphere flip and near-parallel nlerp fallback, returning normalized `(w, x, y, z)`. Only Python code.", "py_exec_3d", """
q = quat_slerp((1,0,0,0), (0,0,0,1), 0.5)
assert len(q) == 4 and abs(sum(c*c for c in q) - 1.0) < 1e-4
assert abs(q[0] - 0.70710678) < 1e-3 and abs(q[3] - 0.70710678) < 1e-3
"""),
        ("anim_py_catmull", "Write a pure Python function `catmull_rom_3d(p0, p1, p2, p3, t)` evaluating a uniform Catmull-Rom spline at `t` in `[0, 1]` for 3D tuples `(x, y, z)`. Only Python code.", "py_exec_3d", """
p = catmull_rom_3d((0,0,0), (1,0,0), (2,0,0), (3,0,0), 0.5)
assert len(p) == 3 and abs(p[0] - 1.5) < 1e-4 and abs(p[1]) < 1e-4
"""),
        ("anim_three_ribbon", "Write a Three.js ES module function `createAnimatedRibbon(points, width, segments)` returning a `THREE.Mesh` with `THREE.BufferGeometry` along a `THREE.CatmullRomCurve3` and an `update(elapsed)` method. Only JavaScript code.", "js", ["createAnimatedRibbon", "CatmullRomCurve3", "BufferGeometry"]),
        ("anim_glsl_wave", "Write a GLSL vertex shader for Three.js that displaces vertices along `normal` using a sum of two time-animated travelling sine waves (`uniform float uTime; uniform float uAmp;`) and outputs `vElevation` and `gl_Position`. Only GLSL code.", "glsl", ["uTime", "gl_Position", "sin("]),
    ]
    for tid, prompt, kind, check in anim_specs:
        tasks.append({"id": tid, "domain": "anim3d", "prompt": prompt, "max_tokens": 512, "anim_kind": kind, "anim_check": check})

    rblx_specs = [
        ("rblx_tween", "Write a `--!strict` Roblox Luau ModuleScript `DoorTween` using `TweenService` to smoothly open and close a `BasePart` door by rotating its `CFrame` 90 degrees around Y, cancelling any active tween before starting a new one. Only Luau code.", ["TweenService", "CFrame", "return"]),
        ("rblx_remote", "Write a `--!strict` Roblox Luau Server Script handling a `ReplicatedStorage` `RemoteEvent` named `DashRequest` with per-player cooldown rate limiting (`os.clock()`) and direction vector magnitude validation. Only Luau code.", ["RemoteEvent", "OnServerEvent", "os.clock"]),
        ("rblx_datastore", "Write a `--!strict` Roblox Luau ModuleScript `ProfileStore` wrapping `DataStoreService:GetDataStore('PlayerData')` with `Load(userId)` and `Save(userId, data)` using `pcall` and exponential `task.wait` retries. Only Luau code.", ["DataStoreService", "pcall", "task.wait", "return"]),
        ("rblx_heartbeat", "Write a `--!strict` Roblox Luau ModuleScript `HoverController` using `RunService.Heartbeat` to bob and gently spin a tagged `Model` around its initial `CFrame` with a `Stop()` cleanup method disconnecting the `RBXScriptConnection`. Only Luau code.", ["RunService", "Heartbeat", "Disconnect", "return"]),
        ("rblx_collection", "Write a `--!strict` Roblox Luau Server Script using `CollectionService` on tag `'LavaHazard'` to connect existing and newly added tagged parts (`GetInstanceAddedSignal`) that damage `Humanoid` touchers with debounce. Only Luau code.", ["CollectionService", "GetInstanceAddedSignal", "Humanoid"]),
        ("rblx_orbit_cf", "Write a `--!strict` Roblox Luau function module `OrbitMath` with `computeOrbitCFrame(center: Vector3, radius: number, angleRad: number, heightOffset: number): CFrame` returning a `CFrame.lookAt` facing `center`. Only Luau code.", ["CFrame.lookAt", "Vector3", "return"]),
        ("rblx_spring", "Write a `--!strict` Roblox Luau ModuleScript `Spring3D` implementing a critically damped `Vector3` spring with `new(stiffness, damping)`, `setTarget(v)`, and `step(dt): Vector3`. Only Luau code.", ["Vector3", "step", "return"]),
        ("rblx_inventory", "Write a `--!strict` Roblox Luau ModuleScript `Inventory` managing stacked items per player with `AddItem(id, qty)`, `RemoveItem(id, qty): boolean`, and `GetCount(id): number` guarding against non-positive quantities. Only Luau code.", ["AddItem", "RemoveItem", "return"]),
        ("rblx_zone", "Write a `--!strict` Roblox Luau ModuleScript `SafeZoneChecker` using `Workspace:GetPartBoundsInBox` with `OverlapParams` to return all `Player` instances currently inside a zone part. Only Luau code.", ["GetPartBoundsInBox", "OverlapParams", "return"]),
        ("rblx_fsm", "Write a `--!strict` Roblox Luau ModuleScript `StateMachine` with `new(initialState, transitions)` supporting `CanTransition(nextState): boolean`, `Transition(nextState): boolean`, and `OnChanged` callback registration. Only Luau code.", ["Transition", "CanTransition", "return"]),
        ("rblx_cooldown", "Write a `--!strict` Roblox Luau ModuleScript `CooldownTracker` tracking named ability cooldowns using `os.clock()` with `Trigger(key, duration)`, `IsReady(key): boolean`, and `Remaining(key): number`. Only Luau code.", ["os.clock", "IsReady", "return"]),
    ]
    for tid, prompt, must_have in rblx_specs:
        tasks.append({"id": tid, "domain": "roblox", "prompt": prompt, "max_tokens": 512, "rblx_check": must_have})

    return tasks


def validate_worker_task(task: dict, text: str) -> tuple[bool, str]:
    if not text or not text.strip() or "[No answer:" in text:
        return False, "empty_or_no_answer"
    code = strip_code_fences(text)
    dom = task["domain"]
    if dom == "coding":
        try:
            ast.parse(code)
        except SyntaxError as e:
            return False, f"syntax_error:{e.msg}"
        ns: dict = {}
        try:
            exec(compile(code, "<gen>", "exec"), ns)
            exec(compile(task["test_code"], "<test>", "exec"), ns)
            return True, "pass_exec"
        except Exception as e:
            return False, f"test_fail:{type(e).__name__}:{e}"

    if dom == "anim3d":
        ak = task["anim_kind"]
        if ak == "bpy":
            try:
                ast.parse(code)
            except SyntaxError as e:
                return False, f"bpy_syntax:{e.msg}"
            for tok in task["anim_check"]:
                if tok not in code:
                    return False, f"missing:{tok}"
            return True, "pass_bpy_ast"
        if ak == "py_exec_3d":
            try:
                ast.parse(code)
                ns = {}
                exec(compile(code, "<gen3d>", "exec"), ns)
                exec(compile(task["anim_check"], "<test3d>", "exec"), ns)
                return True, "pass_3d_exec"
            except Exception as e:
                return False, f"3d_exec_fail:{type(e).__name__}:{e}"
        if ak == "js":
            if code.count("{") < 2 or code.count("{") != code.count("}"):
                return False, "js_unbalanced_braces"
            for tok in task["anim_check"]:
                if tok not in code:
                    return False, f"missing:{tok}"
            return True, "pass_js"
        if ak == "glsl":
            if "void main" not in code or code.count("{") != code.count("}"):
                return False, "glsl_invalid"
            for tok in task["anim_check"]:
                if tok not in code:
                    return False, f"missing:{tok}"
            return True, "pass_glsl"

    if dom == "roblox":
        if re.search(r"^\s*(def |import |from |class |const |let )", code, re.M):
            return False, "non_luau_syntax"
        for tok in task["rblx_check"]:
            if tok not in code:
                return False, f"missing:{tok}"
        stripped = re.sub(r"--\[\[.*?\]\]", "", code, flags=re.S)
        stripped = re.sub(r"--[^\n]*", "", stripped)
        stripped = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', stripped)
        openers = len(re.findall(r"\b(?:function|if|for|while)\b", stripped))
        ends = len(re.findall(r"\bend\b", stripped))
        if ends < 1 or abs(openers - ends) > 3:
            return False, f"luau_balance:open={openers},end={ends}"
        return True, "pass_luau"

    if dom == "json":
        try:
            obj = json.loads(code)
        except Exception:
            m = re.search(r"[\[{].*[\]}]", code, re.S)
            if not m:
                return False, "json_parse_fail"
            try:
                obj = json.loads(m.group(0))
            except Exception:
                return False, "json_parse_fail"
        ns = {"obj": obj}
        try:
            exec(compile(task["test_code"], "<test_json>", "exec"), ns)
            return True, "pass_json_schema"
        except Exception as e:
            return False, f"json_schema_fail:{type(e).__name__}:{e}"

    return False, "unknown_domain"


# ==============================================================================
# Suite C: Held-out V2 (40 completely unseen execution/schema-validated tasks)
# ==============================================================================

def make_heldout_v2_tasks() -> list[dict]:
    """40 completely unseen tasks: 14 Python, 10 3D math, 10 Roblox Luau, 6 strict JSON."""
    tasks = []

    # --- 14 Unseen Python Algorithm / Data-Structure / Parsing Tasks ---
    py_specs = [
        (
            "ho_py_dijkstra",
            "Write a Python function `dijkstra(n: int, edges: list[tuple[int, int, float]], src: int) -> list[float]` for a directed weighted graph on vertices `0..n-1` with non-negative edge weights `(u, v, w)`, returning list `dist` of length `n` with `float('inf')` for unreachable nodes. Only Python code.",
            """
d = dijkstra(5, [(0, 1, 2.0), (0, 2, 5.0), (1, 2, 1.0), (1, 3, 4.0), (2, 3, 1.5)], 0)
assert len(d) == 5
assert abs(d[0] - 0.0) < 1e-6 and abs(d[1] - 2.0) < 1e-6
assert abs(d[2] - 3.0) < 1e-6 and abs(d[3] - 4.5) < 1e-6
assert d[4] == float('inf')
""",
        ),
        (
            "ho_py_trie",
            "Write a Python class `Trie` with `insert(self, word: str) -> None`, `search(self, word: str) -> bool`, and `starts_with(self, prefix: str) -> bool`. Only Python code.",
            """
t = Trie()
t.insert('apple'); t.insert('app')
assert t.search('apple') is True and t.search('app') is True
assert t.search('ap') is False and t.starts_with('ap') is True
assert t.starts_with('bat') is False
""",
        ),
        (
            "ho_py_cron",
            "Write a Python function `parse_cron_field(expr: str, min_val: int, max_val: int) -> list[int]` supporting `*`, `*/step`, `N`, `A-B`, `A-B/step`, and comma-separated combinations, returning sorted unique ints in `[min_val, max_val]` and raising `ValueError` on invalid syntax or out-of-range values. Only Python code.",
            """
assert parse_cron_field('*/15', 0, 59) == [0, 15, 30, 45]
assert parse_cron_field('1,3-5,10-14/2', 0, 20) == [1, 3, 4, 5, 10, 12, 14]
try:
    parse_cron_field('99', 0, 59)
    assert False
except ValueError:
    pass
""",
        ),
        (
            "ho_py_jsonpath",
            "Write a Python function `get_json_path(data, path: str, default=None)` navigating nested dicts and lists using dot/bracket paths like `'users[1].tags[0]'`, returning `default` if any key or index is missing or out of bounds. Only Python code.",
            """
doc = {'users': [{'name': 'a', 'tags': ['x']}, {'name': 'b', 'tags': ['y', 'z']}]}
assert get_json_path(doc, 'users[1].tags[0]') == 'y'
assert get_json_path(doc, 'users[1].name') == 'b'
assert get_json_path(doc, 'users[5].tags[0]', 'NA') == 'NA'
assert get_json_path(doc, 'users[0].missing', None) is None
""",
        ),
        (
            "ho_py_lcs",
            "Write a Python function `lcs_length(a: str, b: str) -> int` returning the length of the longest common subsequence of strings `a` and `b`. Only Python code.",
            """
assert lcs_length('', 'abc') == 0
assert lcs_length('abcde', 'ace') == 3
assert lcs_length('aggtab', 'gxtxayb') == 4
""",
        ),
        (
            "ho_py_sliding_log",
            "Write a Python class `SlidingWindowLimiter` with `__init__(self, max_requests: int, window_s: float)` and `allow(self, now: float) -> bool` that evicts timestamps `<= now - window_s` and allows/records `now` if active count `< max_requests`. Only Python code.",
            """
lim = SlidingWindowLimiter(2, 5.0)
assert lim.allow(1.0) is True
assert lim.allow(2.0) is True
assert lim.allow(3.0) is False
assert lim.allow(6.0) is True
""",
        ),
        (
            "ho_py_mat_rot",
            "Write a Python function `rotate_matrix_90(mat: list[list[int]]) -> list[list[int]]` returning a new N x N matrix rotated 90 degrees clockwise (handle `[]` cleanly). Only Python code.",
            """
assert rotate_matrix_90([]) == []
assert rotate_matrix_90([[1, 2], [3, 4]]) == [[3, 1], [4, 2]]
assert rotate_matrix_90([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]
""",
        ),
        (
            "ho_py_expr",
            "Write a Python function `eval_expr(expr: str) -> float` parsing and evaluating arithmetic expressions with `+`, `-`, `*`, `/`, unary `-`, numbers, whitespace, and parentheses `()` without using `eval` or `exec`. Only Python code.",
            """
assert abs(eval_expr('2 + 3 * 4') - 14.0) < 1e-6
assert abs(eval_expr('(2 + 3) * -4 / 2') - (-10.0)) < 1e-6
assert abs(eval_expr(' 10 - (2 + 3 * (4 - 1)) ') - (-1.0)) < 1e-6
""",
        ),
        (
            "ho_py_bipartite",
            "Write a Python function `is_bipartite(n: int, edges: list[tuple[int, int]]) -> bool` checking whether an undirected graph on vertices `0..n-1` is bipartite (2-colorable), handling disconnected components and self-loops. Only Python code.",
            """
assert is_bipartite(4, [(0, 1), (1, 2), (2, 3), (3, 0)]) is True
assert is_bipartite(3, [(0, 1), (1, 2), (2, 0)]) is False
assert is_bipartite(4, [(0, 1), (2, 2)]) is False
""",
        ),
        (
            "ho_py_emitter",
            "Write a Python class `EventEmitter` with `on(self, event: str, fn)`, `off(self, event: str, fn)`, and `emit(self, event: str, *args, **kwargs) -> int` calling registered callbacks in registration order and returning the number of callbacks invoked. Only Python code.",
            """
em = EventEmitter()
seen = []
def f1(x): seen.append(('f1', x))
def f2(x): seen.append(('f2', x))
em.on('tick', f1); em.on('tick', f2)
assert em.emit('tick', 7) == 2
assert seen == [('f1', 7), ('f2', 7)]
em.off('tick', f1)
assert em.emit('tick', 9) == 1
assert seen == [('f1', 7), ('f2', 7), ('f2', 9)]
""",
        ),
        (
            "ho_py_bitset",
            "Write a Python class `BitSet` with `__init__(self, size: int)`, `set(self, idx: int)`, `clear(self, idx: int)`, `test(self, idx: int) -> bool`, and `count(self) -> int` using integer bit operations, raising `IndexError` if `idx < 0` or `idx >= size`. Only Python code.",
            """
bs = BitSet(100)
assert bs.count() == 0 and bs.test(65) is False
bs.set(0); bs.set(65); bs.set(65)
assert bs.test(0) is True and bs.test(65) is True and bs.count() == 2
bs.clear(65)
assert bs.test(65) is False and bs.count() == 1
try:
    bs.test(100)
    assert False
except IndexError:
    pass
""",
        ),
        (
            "ho_py_csv",
            "Write a Python function `parse_csv_line(line: str) -> list[str]` parsing a single CSV line with comma delimiters, double-quoted fields containing commas, and escaped `\"\"` inside quotes (no `csv` module import needed or standard library OK). Only Python code.",
            """
assert parse_csv_line('a,b,c') == ['a', 'b', 'c']
assert parse_csv_line('1,"hello, world","a""b",') == ['1', 'hello, world', 'a"b', '']
""",
        ),
        (
            "ho_py_dsu",
            "Write a Python class `UnionFind` with `__init__(self, n: int)`, `find(self, x: int) -> int`, `union(self, a: int, b: int) -> bool` (returns True if merged, False if already connected), and `connected(self, a: int, b: int) -> bool` using path compression and union by rank/size. Only Python code.",
            """
uf = UnionFind(5)
assert uf.union(0, 1) is True
assert uf.union(1, 2) is True
assert uf.union(0, 2) is False
assert uf.connected(0, 2) is True and uf.connected(0, 4) is False
""",
        ),
        (
            "ho_py_minheap",
            "Write a Python class `MinHeap` with `push(self, item)`, `pop(self)`, `peek(self)`, and `__len__(self) -> int`, raising `IndexError` on `pop`/`peek` when empty. Only Python code.",
            """
h = MinHeap()
assert len(h) == 0
for v in [5, 1, 3, 2, 4]:
    h.push(v)
assert len(h) == 5 and h.peek() == 1
assert [h.pop() for _ in range(5)] == [1, 2, 3, 4, 5]
try:
    h.pop()
    assert False
except IndexError:
    pass
""",
        ),
    ]
    for tid, prompt, test_code in py_specs:
        tasks.append({"id": tid, "domain": "coding", "prompt": prompt, "max_tokens": 512, "test_code": test_code})

    # --- 10 Unseen 3D Math / Animation Tasks (Unit-tested in Python) ---
    anim_specs = [
        (
            "ho_3d_bezier",
            "Write a pure Python function `cubic_bezier_and_tangent(p0, p1, p2, p3, t)` for 3D tuples `(x, y, z)` and float `t` in `[0, 1]`, returning `(pos, tangent)` where `pos` is `B(t)` and `tangent` is the exact derivative `B'(t)` (both 3-tuples). Only Python code.",
            """
pos, tan = cubic_bezier_and_tangent((0,0,0), (0,1,0), (1,1,0), (1,0,0), 0.5)
assert len(pos) == 3 and len(tan) == 3
assert abs(pos[0] - 0.5) < 1e-5 and abs(pos[1] - 0.75) < 1e-5
assert abs(tan[0] - 1.5) < 1e-5 and abs(tan[1]) < 1e-5
""",
        ),
        (
            "ho_3d_hermite",
            "Write a pure Python function `cubic_hermite_3d(p0, m0, p1, m1, t)` evaluating cubic Hermite interpolation `(2t^3 - 3t^2 + 1)p0 + (t^3 - 2t^2 + t)m0 + (-2t^3 + 3t^2)p1 + (t^3 - t^2)m1` for 3D tuples `(x, y, z)`. Only Python code.",
            """
p = cubic_hermite_3d((0,0,0), (0,2,0), (2,0,0), (0,-2,0), 0.5)
assert abs(p[0] - 1.0) < 1e-5 and abs(p[1] - 0.5) < 1e-5 and abs(p[2]) < 1e-5
""",
        ),
        (
            "ho_3d_qmul",
            "Write a pure Python function `quat_mul_norm(a, b)` multiplying two `(w, x, y, z)` quaternions `a * b` and normalizing the resulting `(w, x, y, z)` tuple. Only Python code.",
            """
import math
s = math.sqrt(0.5)
qx = (s, s, 0.0, 0.0)
qy = (s, 0.0, s, 0.0)
q = quat_mul_norm(qx, qy)
assert len(q) == 4 and abs(sum(c*c for c in q) - 1.0) < 1e-5
assert abs(q[0] - 0.5) < 1e-4 and abs(q[1] - 0.5) < 1e-4 and abs(q[2] - 0.5) < 1e-4 and abs(q[3] - 0.5) < 1e-4
""",
        ),
        (
            "ho_3d_qmat",
            "Write a pure Python function `quat_to_mat3(q)` converting a `(w, x, y, z)` quaternion (normalizing first) into a 3x3 row-major rotation matrix `list[list[float]]`. Only Python code.",
            """
import math
s = math.sqrt(0.5)
m = quat_to_mat3((s, 0.0, 0.0, s))  # +90 deg around Z: (1,0,0) -> (0,1,0)
v = [sum(m[r][c] * [1.0, 0.0, 0.0][c] for c in range(3)) for r in range(3)]
assert abs(v[0]) < 1e-5 and abs(v[1] - 1.0) < 1e-5 and abs(v[2]) < 1e-5
""",
        ),
        (
            "ho_3d_lookat",
            "Write a pure Python function `look_at_matrix(eye, target, up)` returning a 4x4 row-major right-handed view matrix `list[list[float]]` for 3-tuples `eye`, `target`, `up` (camera looks down -Z in view space). Only Python code.",
            """
m = look_at_matrix((0, 0, 5), (0, 0, 0), (0, 1, 0))
assert len(m) == 4 and all(len(r) == 4 for r in m)
p = [sum(m[r][c] * [0.0, 0.0, 0.0, 1.0][c] for c in range(4)) for r in range(4)]
assert abs(p[0]) < 1e-5 and abs(p[1]) < 1e-5 and abs(p[2] - (-5.0)) < 1e-5
""",
        ),
        (
            "ho_3d_raysphere",
            "Write a pure Python function `ray_sphere_intersect(origin, direction, center, radius) -> float | None` that normalizes `direction` and returns the smallest non-negative hit distance `t >= 0.0` along the unit ray, or `None` if no intersection. Only Python code.",
            """
t1 = ray_sphere_intersect((0, 0, -5), (0, 0, 2), (0, 0, 0), 1.0)
assert t1 is not None and abs(t1 - 4.0) < 1e-5
t2 = ray_sphere_intersect((0, 0, 0), (0, 0, 1), (0, 0, 0), 2.0)
assert t2 is not None and abs(t2 - 2.0) < 1e-5
assert ray_sphere_intersect((0, 5, -5), (0, 0, 1), (0, 0, 0), 1.0) is None
""",
        ),
        (
            "ho_3d_aabbsweep",
            "Write a pure Python function `aabb_sweep(min_a, max_a, vel_a, min_b, max_b) -> float | None` computing the earliest collision time `t` in `[0.0, 1.0]` of 3D AABB A moving by displacement `vel_a` over `t in [0, 1]` against static AABB B (return `0.0` if initially overlapping, `None` if no collision in `[0, 1]`). Only Python code.",
            """
t = aabb_sweep((0,0,0), (1,1,1), (4,0,0), (3,0,0), (4,1,1))
assert t is not None and abs(t - 0.5) < 1e-5
assert aabb_sweep((0,0,0), (2,2,2), (0,0,0), (1,1,1), (3,3,3)) == 0.0
assert aabb_sweep((0,0,0), (1,1,1), (0,4,0), (3,0,0), (4,1,1)) is None
""",
        ),
        (
            "ho_3d_ik2",
            "Write a pure Python function `solve_two_bone_ik(root, target, l1, l2, pole)` for 3-tuples `root`, `target`, `pole` and segment lengths `l1`, `l2`, returning `(mid, end)` 3-tuples where `dist(root, mid) == l1` and `dist(mid, end) == l2`, bending toward `pole`. Only Python code.",
            """
import math
mid, end = solve_two_bone_ik((0,0,0), (2,0,0), 1.5, 1.5, (0,1,0))
d1 = math.dist((0,0,0), mid); d2 = math.dist(mid, end)
assert abs(d1 - 1.5) < 1e-4 and abs(d2 - 1.5) < 1e-4
assert math.dist(end, (2,0,0)) < 1e-4 and mid[1] > 0.0
""",
        ),
        (
            "ho_3d_rodrigues",
            "Write a pure Python function `rodrigues_rotate(v, axis, angle_rad)` rotating 3D tuple `v` around normalized `axis` by `angle_rad` radians using Rodrigues' formula and returning `(x, y, z)`. Only Python code.",
            """
import math
out = rodrigues_rotate((1, 0, 0), (0, 0, 2), math.pi / 2.0)
assert abs(out[0]) < 1e-5 and abs(out[1] - 1.0) < 1e-5 and abs(out[2]) < 1e-5
""",
        ),
        (
            "ho_3d_persp",
            "Write a pure Python function `perspective_matrix(fov_y_rad: float, aspect: float, near: float, far: float) -> list[list[float]]` returning a 4x4 row-major OpenGL perspective projection matrix (`[-1, 1]` clip Z, row 3 = `[0, 0, -1, 0]`). Only Python code.",
            """
import math
m = perspective_matrix(math.pi / 2.0, 2.0, 1.0, 11.0)
assert len(m) == 4 and all(len(r) == 4 for r in m)
assert abs(m[1][1] - 1.0) < 1e-5 and abs(m[0][0] - 0.5) < 1e-5
assert abs(m[3][2] - (-1.0)) < 1e-5 and abs(m[2][2] - (-1.2)) < 1e-5
""",
        ),
    ]
    for tid, prompt, test_code in anim_specs:
        tasks.append({"id": tid, "domain": "anim3d", "prompt": prompt, "max_tokens": 512, "anim_kind": "py_exec_3d", "anim_check": test_code})

    # --- 10 Unseen Roblox Luau Tasks ---
    rblx_specs = [
        ("ho_rblx_elevator", "Write a `--!strict` Roblox Luau ModuleScript `ElevatorController` using `TweenService` to smoothly move a `BasePart` platform to target `CFrame` floors via `MoveTo(targetCFrame: CFrame, duration: number)`, cancelling any active tween first. Only Luau code.", ["TweenService", "CFrame", "return"]),
        ("ho_rblx_checkpoint", "Write a `--!strict` Roblox Luau Server Script using `CollectionService` on tag `'Checkpoint'` (`GetInstanceAddedSignal`) that updates a player's `leaderstats` `Stage` `IntValue` on `Touched` with per-player debounce. Only Luau code.", ["CollectionService", "GetInstanceAddedSignal", "leaderstats"]),
        ("ho_rblx_leaderboard", "Write a `--!strict` Roblox Luau ModuleScript `LeaderboardService` wrapping `DataStoreService:GetOrderedDataStore('GlobalWins')` with `AddScore(userId, score)` and `GetTop(count)` using `pcall` and `task.wait` retries. Only Luau code.", ["GetOrderedDataStore", "pcall", "task.wait", "return"]),
        ("ho_rblx_purchase", "Write a `--!strict` Roblox Luau Server Script handling a `ReplicatedStorage` `RemoteEvent` named `BuyItemRequest` with per-player `os.clock()` rate limiting and strict `typeof(itemId) == 'string'` item whitelist validation. Only Luau code.", ["RemoteEvent", "OnServerEvent", "os.clock"]),
        ("ho_rblx_rayproj", "Write a `--!strict` Roblox Luau ModuleScript `ProjectileCast` using `Workspace:Raycast` with `RaycastParams` (`Enum.RaycastFilterType.Exclude`) to step a projectile along velocity + gravity and return hit `Instance?` and `Vector3`. Only Luau code.", ["RaycastParams", "Raycast", "return"]),
        ("ho_rblx_quest", "Write a `--!strict` Roblox Luau ModuleScript `QuestTracker` tracking per-player objective progress with `StartQuest(userId, questId, goal)`, `AddProgress(userId, questId, amount): boolean`, and `IsComplete(userId, questId): boolean`. Only Luau code.", ["StartQuest", "AddProgress", "return"]),
        ("ho_rblx_prompt", "Write a `--!strict` Roblox Luau Server Script handling `ProximityPrompt.Triggered` on tagged `'LootChest'` prompts with per-player `os.clock()` cooldown and distance magnitude check (`<= 16` studs). Only Luau code.", ["ProximityPrompt", "Triggered", "os.clock"]),
        ("ho_rblx_patrol", "Write a `--!strict` Roblox Luau ModuleScript `PatrolAgent` moving an NPC `Model` (`Humanoid:MoveTo`) along an array of `Vector3` waypoints using `task.spawn` and `MoveToFinished:Wait()`, with a `Stop()` cleanup method. Only Luau code.", ["Humanoid", "MoveTo", "task.spawn", "return"]),
        ("ho_rblx_janitor", "Write a `--!strict` Roblox Luau ModuleScript `Janitor` cleanup class supporting `Add(item)`, `Cleanup()`, and `Destroy()`, handling `RBXScriptConnection` (`Disconnect`), `Instance` (`Destroy`), and functions. Only Luau code.", ["Disconnect", "Destroy", "return"]),
        ("ho_rblx_spatialgrid", "Write a `--!strict` Roblox Luau ModuleScript `SpatialGrid` partitioning `Vector3` entries into cell coordinates via `math.floor` with `Insert(id, pos)`, `Remove(id)`, and `QueryRadius(center, radius)`. Only Luau code.", ["math.floor", "Vector3", "return"]),
    ]
    for tid, prompt, must_have in rblx_specs:
        tasks.append({"id": tid, "domain": "roblox", "prompt": prompt, "max_tokens": 512, "rblx_check": must_have})

    # --- 6 Unseen Strict Structured JSON / Schema Tasks ---
    json_specs = [
        (
            "ho_json_invoice",
            'Return ONLY valid JSON for an object with keys "invoice_id" ("INV-2026-042"), "currency" ("USD"), "items" (an array of exactly 3 objects each having "sku" string, "qty" positive int, "unit_price" positive number), and "total" equal to the exact sum of qty * unit_price across items. Only JSON.',
            """
assert isinstance(obj, dict)
assert obj.get("invoice_id") == "INV-2026-042" and obj.get("currency") == "USD"
items = obj.get("items")
assert isinstance(items, list) and len(items) == 3
tot = 0.0
for it in items:
    assert isinstance(it.get("sku"), str) and it["sku"]
    assert isinstance(it.get("qty"), int) and it["qty"] > 0
    assert isinstance(it.get("unit_price"), (int, float)) and it["unit_price"] > 0
    tot += it["qty"] * it["unit_price"]
assert abs(float(obj.get("total")) - tot) < 1e-4
""",
        ),
        (
            "ho_json_dag",
            'Return ONLY valid JSON for an object with key "stages", an array of 4 objects for IDs "lint", "test", "build", "deploy" in order, each having "id" (string), "depends_on" (array of strings forming a chain lint -> test -> build -> deploy), and "timeout_s" (positive int). Only JSON.',
            """
assert isinstance(obj, dict)
stages = obj.get("stages")
assert isinstance(stages, list) and len(stages) == 4
expected_ids = ["lint", "test", "build", "deploy"]
expected_deps = [[], ["lint"], ["test"], ["build"]]
for s, eid, edep in zip(stages, expected_ids, expected_deps):
    assert s.get("id") == eid
    assert s.get("depends_on") == edep
    assert isinstance(s.get("timeout_s"), int) and s["timeout_s"] > 0
""",
        ),
        (
            "ho_json_config",
            'Return ONLY valid JSON for an object with "host": "127.0.0.1", "port": 8081, "slots": 36, "kv_cache": {"format": "k8v4", "offload": true}, and "limits": {"max_context": 32768, "reserve_mib": 256}. Only JSON.',
            """
assert obj == {
    "host": "127.0.0.1",
    "port": 8081,
    "slots": 36,
    "kv_cache": {"format": "k8v4", "offload": True},
    "limits": {"max_context": 32768, "reserve_mib": 256},
}
""",
        ),
        (
            "ho_json_matrix",
            'Return ONLY valid JSON for an array of 4 objects {"row": r, "squares": [r*r, r*r+1, r*r+2]} for r from 1 to 4. Only JSON.',
            """
assert isinstance(obj, list) and len(obj) == 4
for r, item in enumerate(obj, start=1):
    assert item == {"row": r, "squares": [r*r, r*r + 1, r*r + 2]}
""",
        ),
        (
            "ho_json_rbac",
            'Return ONLY valid JSON for an object {"roles": [...]} with 3 role objects named "admin", "editor", "viewer", each with "name" (string) and "permissions" (non-empty array of strings), where admin has strictly more permissions than editor and editor has strictly more than viewer. Only JSON.',
            """
roles = obj.get("roles")
assert isinstance(roles, list) and len(roles) == 3
by_name = {r["name"]: r["permissions"] for r in roles}
assert set(by_name.keys()) == {"admin", "editor", "viewer"}
for perms in by_name.values():
    assert isinstance(perms, list) and len(perms) >= 1 and all(isinstance(p, str) for p in perms)
assert len(by_name["admin"]) > len(by_name["editor"]) > len(by_name["viewer"])
""",
        ),
        (
            "ho_json_events",
            'Return ONLY valid JSON for an object with "version": 2 and "events" array of 5 objects with "ts" equal to 100, 200, 300, 400, 500 in ascending order, each also having "kind" in ["start", "tick", "stop"] and "ok" boolean. Only JSON.',
            """
assert obj.get("version") == 2
ev = obj.get("events")
assert isinstance(ev, list) and len(ev) == 5
for i, item in enumerate(ev):
    assert item.get("ts") == (i + 1) * 100
    assert item.get("kind") in ("start", "tick", "stop")
    assert isinstance(item.get("ok"), bool)
""",
        ),
    ]
    for tid, prompt, test_code in json_specs:
        tasks.append({"id": tid, "domain": "json", "prompt": prompt, "max_tokens": 512, "test_code": test_code})

    return tasks


# ==============================================================================
# Runners
# ==============================================================================

def run_pool(
    base: str,
    model: str,
    jobs: list[dict],
    workers: int,
    http_mode: str = "urllib",
    stagger_ms: float = 0.0,
    reasoning_effort: str = "none",
) -> tuple[list[dict], float]:
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)
    results: list[dict] = []
    lock = threading.Lock()

    def worker(wid: int):
        first = True
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            if first and stagger_ms > 0.0 and wid > 0:
                time.sleep((wid * stagger_ms) / 1000.0)
            first = False
            r = call_chat(
                base,
                model,
                j["messages"],
                j["max_tokens"],
                http_mode=http_mode,
                reasoning_effort=reasoning_effort,
                domain=j.get("domain") or j.get("kind") or "",
                is_control=bool(j.get("is_control")),
            )
            r["job"] = j
            with lock:
                results.append(r)

    ths = [threading.Thread(target=worker, args=(wid,)) for wid in range(workers)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.perf_counter() - t0
    return results, wall


def summarize_results(results: list[dict], wall_s: float, validator=None) -> dict:
    ok = [r for r in results if "err" not in r]
    errs = [r["err"] for r in results if "err" in r]
    tok = sum(r["predicted_n"] for r in ok)
    prompt_tok = sum(r["prompt_tokens"] for r in ok)
    cached_tok = sum(r["cached_tokens"] for r in ok)
    lats = sorted(r["latency_s"] for r in ok)
    pms = [r["prompt_ms"] for r in ok if r["prompt_ms"] > 0]
    draft_n = sum(r["draft_n"] for r in ok)
    draft_acc = sum(r["draft_accepted"] for r in ok)

    empty_replies = 0
    runaway_thinking_count = 0
    for r in ok:
        txt_empty = not (r.get("text") or "").strip()
        if txt_empty:
            empty_replies += 1
        max_tok_used = r.get("max_tokens_used") or r["job"]["max_tokens"]
        if r.get("finish_reason") == "length" or (txt_empty and r["predicted_n"] >= 0.9 * max_tok_used):
            runaway_thinking_count += 1

    valid_cnt = 0
    fail_reasons: dict[str, int] = {}
    domain_stats: dict[str, dict] = {}
    for r in ok:
        j = r["job"]
        dom = j.get("domain") or j.get("kind") or "all"
        ds = domain_stats.setdefault(dom, {"total": 0, "valid": 0})
        ds["total"] += 1
        if validator is not None:
            v, reason = validator(j, r["text"])
            if v:
                valid_cnt += 1
                ds["valid"] += 1
            else:
                fail_reasons[reason] = fail_reasons.get(reason, 0) + 1
        else:
            valid_cnt += 1
            ds["valid"] += 1
    return {
        "tasks": len(results),
        "ok": len(ok),
        "errors": len(errs),
        "error_samples": errs[:3],
        "reliability": round(len(ok) / max(len(results), 1), 4),
        "validated": valid_cnt,
        "valid_rate": round(valid_cnt / max(len(results), 1), 4),
        "wall_s": round(wall_s, 3),
        "tasks_per_min": round(len(ok) / max(wall_s, 1e-6) * 60.0, 2),
        "validated_tasks_per_min": round(valid_cnt / max(wall_s, 1e-6) * 60.0, 2),
        "tokens": tok,
        "avg_completion_tokens": round(tok / max(len(ok), 1), 2),
        "empty_replies": empty_replies,
        "runaway_thinking_count": runaway_thinking_count,
        "aggregate_tok_s": round(tok / max(wall_s, 1e-6), 2),
        "prompt_tokens_total": prompt_tok,
        "cached_tokens_total": cached_tok,
        "cache_reuse_pct": round(100.0 * cached_tok / max(prompt_tok, 1), 2),
        "p50_latency_s": round(lats[len(lats) // 2], 3) if lats else 0.0,
        "p95_latency_s": round(lats[int(0.95 * (len(lats) - 1))], 3) if lats else 0.0,
        "max_latency_s": round(max(lats), 3) if lats else 0.0,
        "med_prompt_ms": round(statistics.median(pms), 1) if pms else 0.0,
        "draft_acceptance": round(draft_acc / max(draft_n, 1), 4) if draft_n else 0.0,
        "domain_stats": domain_stats,
        "fail_reasons": fail_reasons,
    }


def run_suite_bonsai_ab(
    base: str,
    model: str,
    workers: int,
    http_mode: str = "urllib",
    stagger_ms: float = 0.0,
    reasoning_effort: str = "none",
) -> dict:
    call_chat(
        base, model, [{"role": "user", "content": "Reply ok."}], 8,
        http_mode=http_mode, reasoning_effort="none", is_control=True,
    )
    ab_jobs = []
    for i, (tmpl, mt, kind) in enumerate(BONSAI_FINAL_AB):
        p = tmpl.format(i=i * 3 + 1, j=i * 3 + 7, d=2 + i % 4)
        ab_jobs.append({"id": f"ab_{i}", "kind": kind, "messages": [{"role": "user", "content": p}], "max_tokens": mt})
    ab_res, ab_wall = run_pool(base, model, ab_jobs, workers, http_mode=http_mode, stagger_ms=stagger_ms, reasoning_effort=reasoning_effort)
    ab_sum = summarize_results(ab_res, ab_wall, lambda j, txt: (validate_bonsai_kind(j["kind"], txt), "bad_fmt"))

    hs_jobs = []
    for i in range(24):
        tmpl = BONSAI_HOLDOUT_STRUCT[i % len(BONSAI_HOLDOUT_STRUCT)]
        kind = "json" if "JSON" in tmpl else "csv" if "CSV" in tmpl else "code" if "Python" in tmpl else "text"
        p = tmpl.format(i=i + 3, j=i + 11, d=2 + (i % 3), n=i)
        hs_jobs.append({"id": f"hs_{i}", "kind": kind, "messages": [{"role": "user", "content": p}], "max_tokens": 128})
    hs_res, hs_wall = run_pool(base, model, hs_jobs, workers, http_mode=http_mode, stagger_ms=stagger_ms, reasoning_effort=reasoning_effort)
    hs_sum = summarize_results(hs_res, hs_wall, lambda j, txt: (validate_bonsai_kind(j["kind"], txt), "bad_fmt"))
    return {"final_ab": ab_sum, "holdout_struct": hs_sum}


LEAN_WORKER_SYSTEM_PROMPT = (
    "You are an expert code worker for Python 3.11+, Blender Python (bpy), Three.js/GLSL, and Roblox Luau (--!strict). "
    "Return ONLY clean, syntactically valid, self-contained code matching exact requested names and signatures. Zero prose."
)


def run_suite_worker_fleet(
    base: str,
    model: str,
    workers: int,
    lean: bool = False,
    http_mode: str = "urllib",
    stagger_ms: float = 0.0,
    reasoning_effort: str = "none",
) -> dict:
    tasks = make_worker_tasks()
    sys_prompt = LEAN_WORKER_SYSTEM_PROMPT if lean else SHARED_WORKER_SYSTEM_PROMPT
    prime = call_chat(
        base, model,
        [{"role": "system", "content": sys_prompt},
         {"role": "user", "content": "Reply READY."}],
        8,
        http_mode=http_mode,
        reasoning_effort="none",
        is_control=True,
    )
    jobs = []
    for t in tasks:
        jobs.append({
            **t,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": t["prompt"]},
            ],
        })
    res, wall = run_pool(base, model, jobs, workers, http_mode=http_mode, stagger_ms=stagger_ms, reasoning_effort=reasoning_effort)
    summary = summarize_results(res, wall, validate_worker_task)
    summary["prime_prompt_ms"] = round(prime.get("prompt_ms", 0.0), 1)
    summary["prime_prompt_tokens"] = prime.get("prompt_tokens", 0)
    return summary


def run_suite_heldout_v2(
    base: str,
    model: str,
    workers: int,
    http_mode: str = "urllib",
    stagger_ms: float = 0.0,
    reasoning_effort: str = "none",
) -> dict:
    tasks = make_heldout_v2_tasks()
    sys_code = LEAN_WORKER_SYSTEM_PROMPT
    sys_json = "Return ONLY a valid raw JSON value matching the exact schema and values requested. Zero prose or markdown."
    jobs = []
    for t in tasks:
        sp = sys_json if t["domain"] == "json" else sys_code
        jobs.append({
            **t,
            "messages": [
                {"role": "system", "content": sp},
                {"role": "user", "content": t["prompt"]},
            ],
        })
    res, wall = run_pool(base, model, jobs, workers, http_mode=http_mode, stagger_ms=stagger_ms, reasoning_effort=reasoning_effort)
    return summarize_results(res, wall, validate_worker_task)


def run_suite_saturated(
    base: str,
    model: str,
    workers: int,
    gen_tokens: int = 256,
    http_mode: str = "urllib",
    stagger_ms: float = 0.0,
    reasoning_effort: str = "none",
) -> dict:
    topics = [
        "Write a comprehensive Python module implementing an A* grid pathfinder with diagonal movement, obstacle weighting, and path smoothing.",
        "Write a comprehensive Roblox Luau ModuleScript for a server-authoritative projectile weapon system with lag compensation and raycast piercing.",
        "Write a comprehensive Blender Python (`bpy`) procedural animation rig for a multi-legged spider robot walking over uneven terrain.",
        "Write a comprehensive Three.js procedural galaxy generator with spiral arms, custom vertex colors, and animated starfield shaders.",
        "Write a comprehensive Python async worker pool with priority queues, backpressure, circuit breaking, and structured metrics.",
        "Write a comprehensive Roblox Luau inventory and crafting server service with DataStore session locking and atomic trades.",
        "Write a comprehensive Python B-tree key-value store supporting insert, delete, range scans, and node splitting/merging.",
        "Write a comprehensive Blender Python (`bpy`) procedural city generator with animated traffic splines and instanced streetlights.",
    ]
    jobs = []
    for i in range(workers):
        p = f"[Worker {i+1}] " + topics[i % len(topics)] + f" Include variant #{i+1} configuration constants."
        jobs.append({
            "id": f"sat_{i}",
            "domain": "saturated",
            "messages": [{"role": "user", "content": p}],
            "max_tokens": gen_tokens,
        })
    res, wall = run_pool(base, model, jobs, workers, http_mode=http_mode, stagger_ms=stagger_ms, reasoning_effort=reasoning_effort)
    return summarize_results(res, wall)


def run_suite_context_stress(
    base: str,
    model: str,
    workers: int,
    target_ctx_tokens: int = 8192,
    http_mode: str = "urllib",
    stagger_ms: float = 0.0,
    reasoning_effort: str = "none",
) -> dict:
    filler_line = "def module_helper_fn_{k}(x: int, y: int) -> int:\n    return (x * 31 + y * 17 + {k}) % 9973\n"
    n_lines = max(50, (target_ctx_tokens - 512) // 24)
    base_doc = "\n".join(filler_line.format(k=k) for k in range(n_lines))
    jobs = []
    for i in range(workers):
        needle = f"KEY_{i:02d}_{713 + i * 19}"
        doc = base_doc + f"\n# WORKER_{i}_SECRET_CODE = '{needle}'\n"
        jobs.append({
            "id": f"ctx_{i}",
            "domain": "context",
            "needle": needle,
            "messages": [
                {"role": "system", "content": "Answer with the exact secret code string only."},
                {"role": "user", "content": doc + f"\nWhat is WORKER_{i}_SECRET_CODE? Return only the string."},
            ],
            "max_tokens": 32,
        })
    res, wall = run_pool(base, model, jobs, workers, http_mode=http_mode, stagger_ms=stagger_ms, reasoning_effort=reasoning_effort)
    return summarize_results(res, wall, lambda j, txt: (j["needle"] in txt, "needle_miss"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0, help="Concurrent client threads (0 => match parallel)")
    ap.add_argument("--max-context", type=int, default=16384)
    ap.add_argument("--kv", default="fp8")
    ap.add_argument("--kv-offload", default="auto")
    ap.add_argument("--draft", default="off")
    ap.add_argument("--turbo", default="none", choices=["none", "turbo", "turbo-max"])
    ap.add_argument("--suites", default="bonsai_ab,worker_fleet,saturated")
    ap.add_argument("--ctx-stress-tokens", type=int, default=8192)
    ap.add_argument("--http-mode", default="urllib", choices=["urllib", "keepalive", "sse"])
    ap.add_argument("--stagger-ms", type=float, default=0.0)
    ap.add_argument(
        "--reasoning-effort",
        default="none",
        choices=["none", "minimal", "low", "medium", "high", "tiered"],
    )
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE extra env var")
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--exe", default="", help="Optional custom strata-inkling.exe path")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    workers = args.workers or args.parallel
    extra_env = {}
    for item in args.env:
        k, v = item.split("=", 1)
        extra_env[k] = v

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = str(out_path.parent.parent / "logs" / f"{args.tag}.log")
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    srv = StrataServer(
        model_path=args.model,
        parallel=args.parallel,
        max_context=args.max_context,
        kv=args.kv,
        kv_offload=args.kv_offload,
        draft=args.draft,
        turbo=args.turbo,
        extra_args=args.extra_arg,
        extra_env=extra_env,
        log_path=log_path,
        tag=args.tag,
        exe_path=args.exe or None,
    )
    sampler = GpuSampler(0.25)
    result = {
        "tag": args.tag,
        "model": args.model,
        "model_size_gb": round(os.path.getsize(args.model) / 1e9, 3),
        "parallel": args.parallel,
        "workers": workers,
        "max_context": args.max_context,
        "kv": args.kv,
        "kv_offload": args.kv_offload,
        "draft": args.draft,
        "turbo": args.turbo,
        "http_mode": args.http_mode,
        "stagger_ms": args.stagger_ms,
        "reasoning_effort": args.reasoning_effort,
        "extra_env": extra_env,
        "extra_args": args.extra_arg,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    try:
        sampler.start()
        info = srv.start(timeout_s=240.0)
        result["server_info"] = info
        model_id = f"inkling-2-mini-{args.tag}"
        suites = [s.strip() for s in args.suites.split(",") if s.strip()]
        result["suites"] = {}
        for s in suites:
            if s == "bonsai_ab":
                result["suites"]["bonsai_ab"] = run_suite_bonsai_ab(
                    srv.base, model_id, workers,
                    http_mode=args.http_mode, stagger_ms=args.stagger_ms, reasoning_effort=args.reasoning_effort,
                )
            elif s == "worker_fleet":
                result["suites"]["worker_fleet"] = run_suite_worker_fleet(
                    srv.base, model_id, workers, lean=False,
                    http_mode=args.http_mode, stagger_ms=args.stagger_ms, reasoning_effort=args.reasoning_effort,
                )
            elif s == "worker_fleet_lean":
                result["suites"]["worker_fleet_lean"] = run_suite_worker_fleet(
                    srv.base, model_id, workers, lean=True,
                    http_mode=args.http_mode, stagger_ms=args.stagger_ms, reasoning_effort=args.reasoning_effort,
                )
            elif s == "heldout_v2":
                result["suites"]["heldout_v2"] = run_suite_heldout_v2(
                    srv.base, model_id, workers,
                    http_mode=args.http_mode, stagger_ms=args.stagger_ms, reasoning_effort=args.reasoning_effort,
                )
            elif s == "saturated":
                result["suites"]["saturated"] = run_suite_saturated(
                    srv.base, model_id, workers,
                    http_mode=args.http_mode, stagger_ms=args.stagger_ms, reasoning_effort=args.reasoning_effort,
                )
            elif s == "context_stress":
                result["suites"]["context_stress"] = run_suite_context_stress(
                    srv.base, model_id, workers, args.ctx_stress_tokens,
                    http_mode=args.http_mode, stagger_ms=args.stagger_ms, reasoning_effort=args.reasoning_effort,
                )
            else:
                raise ValueError(f"Unknown suite: {s}")
        result["status"] = "ok"
    except Exception as e:
        result["status"] = "failed"
        result["error"] = str(e)
    finally:
        result["gpu"] = sampler.stop()
        srv.stop()

    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "tag": result["tag"],
        "status": result["status"],
        "vram_experts": result.get("server_info", {}).get("vram_experts"),
        "ram_experts": result.get("server_info", {}).get("ram_experts"),
        "free_after_init_mib": result.get("server_info", {}).get("free_after_init_mib"),
        "vram_peak_mib": result.get("gpu", {}).get("vram_peak_mib"),
        "bonsai_ab_tpm": result.get("suites", {}).get("bonsai_ab", {}).get("final_ab", {}).get("tasks_per_min"),
        "bonsai_ab_tps": result.get("suites", {}).get("bonsai_ab", {}).get("final_ab", {}).get("aggregate_tok_s"),
        "worker_vtpm": result.get("suites", {}).get("worker_fleet", {}).get("validated_tasks_per_min"),
        "worker_valid": result.get("suites", {}).get("worker_fleet", {}).get("valid_rate"),
        "worker_tps": result.get("suites", {}).get("worker_fleet", {}).get("aggregate_tok_s"),
        "worker_cache_pct": result.get("suites", {}).get("worker_fleet", {}).get("cache_reuse_pct"),
        "wfl_vtpm": result.get("suites", {}).get("worker_fleet_lean", {}).get("validated_tasks_per_min"),
        "wfl_valid": result.get("suites", {}).get("worker_fleet_lean", {}).get("valid_rate"),
        "heldout_v2_vtpm": result.get("suites", {}).get("heldout_v2", {}).get("validated_tasks_per_min"),
        "heldout_v2_valid": result.get("suites", {}).get("heldout_v2", {}).get("valid_rate"),
        "sat_tps": result.get("suites", {}).get("saturated", {}).get("aggregate_tok_s"),
        "error": result.get("error"),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
