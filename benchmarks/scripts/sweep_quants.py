"""Phase 2: Fast --bench screening sweep across all candidate Inkling-2-Mini quants,
parallel slot counts (1..64), KV formats (fp8 vs k8v4), KV offload (auto vs on),
turbo/tail-skip, and custom tail-skip rules."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

EXE = r"${STRATA_ROOT}\Runtime\components\shapes\inkling2\engine\0.1.72-windows-x86_64-cuda-cuda13\strata-inkling.exe"
OUT = Path(r"${STRATA_ROOT}\benchmarks\inkling2-fleet-campaign\raw\phase2_micro_sweep.json")

MODELS = {
    "sq10": r"${STRATA_ROOT}\Models\models\inkling-2-mini\Inkling-2-Mini-SQ-10.strata",
    "ora26": r"${STRATA_ROOT}\Models\inkling-2-mini-bench\Inkling-2-Mini-Ora-2.6bpw.gguf",
    "ora24": r"${STRATA_ROOT}\Models\inkling-2-mini-bench\Inkling-2-Mini-Ora-2.4bpw.gguf",
    "iq2s": r"${STRATA_ROOT}\Models\inkling-2-mini-bench\Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf",
}


def run_one(name: str, model_key: str, flags: list[str], extra_env: dict[str, str] | None = None,
            prompt_len: int = 512, gen: int = 64, timeout: int = 120) -> dict:
    model = MODELS[model_key]
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    cmd = [EXE, "--bench", "--native", model, "--prompt-len", str(prompt_len), "--gen", str(gen)] + flags
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=timeout)
        out = p.stdout + "\n" + p.stderr
        rc = p.returncode
    except subprocess.TimeoutExpired:
        print(f"{name:24s} | TIMEOUT", flush=True)
        return {"name": name, "model": model_key, "flags": flags, "env": extra_env or {}, "status": "timeout"}
    dt = time.perf_counter() - t0
    exp = re.search(r"experts=(\d+) GPU0 \+ \d+ GPU-1 / (\d+) host", out)
    if not exp:
        exp = re.search(r"(\d+)/(\d+) experts.*VRAM", out)
    mem = re.search(r"memory:\s+(\d+) MiB free after load, runner\+KV took (\d+) MiB.*DSpark took (\d+) MiB, (\d+) MiB free", out)
    ben = re.search(r"prefill=([\d.]+) ppts \(([\d.]+)s\).*decode=([\d.]+) tps agg \(([\d.]+) tps/slot, ([\d.]+)s\)", out)
    tr = re.search(r"trunk=([\d.]+) GB", out)
    kv_line = re.search(r"\[kv\]\s+([^\n]+)", out)
    kv_off = re.search(r"Host KV Offload[^\n]+", out)
    row = {
        "name": name,
        "model": model_key,
        "size_gb": round(os.path.getsize(model) / 1e9, 3),
        "flags": flags,
        "env": extra_env or {},
        "rc": rc,
        "wall_s": round(dt, 2),
        "trunk_gb": float(tr.group(1)) if tr else None,
        "vram_experts": int(exp.group(1)) if exp else None,
        "ram_experts": int(exp.group(2)) if exp else None,
        "free_after_load_mib": int(mem.group(1)) if mem else None,
        "runner_kv_mib": int(mem.group(2)) if mem else None,
        "drafter_mib": int(mem.group(3)) if mem else None,
        "free_now_mib": int(mem.group(4)) if mem else None,
        "prefill_ppts": float(ben.group(1)) if ben else None,
        "decode_agg_tps": float(ben.group(3)) if ben else None,
        "decode_slot_tps": float(ben.group(4)) if ben else None,
        "kv_note": kv_line.group(1).strip() if kv_line else None,
        "kv_offload_note": kv_off.group(0).strip() if kv_off else None,
        "status": "ok" if ben else "fail",
    }
    if not ben:
        row["err_tail"] = "\n".join(out.strip().splitlines()[-5:])
    e_s = f"{row['vram_experts']}/{row['ram_experts']}h" if exp else "native"
    b_s = f"pp={row['prefill_ppts']:7.1f} dec={row['decode_agg_tps']:7.1f} ({row['decode_slot_tps']:5.1f}/s)" if ben else f"FAIL({rc})"
    m_s = f"rk={row['runner_kv_mib']} df={row['drafter_mib']} free={row['free_now_mib']}" if mem else "n/a"
    print(f"{name:24s} | exp={e_s:10s} | {m_s:26s} | {b_s}", flush=True)
    return row


def main():
    cases = [
        # 1. Native SQ-10.strata (10.47 GB native Strata CUDA kernels!)
        ("sq10_p1_nodraft",     "sq10", ["--parallel","1","--kv","fp8","--draft","off"], {}),
        ("sq10_p8_fp8",         "sq10", ["--parallel","8","--kv","fp8","--draft","off"], {}),
        ("sq10_p16_k8v4",       "sq10", ["--parallel","16","--kv","k8v4","--draft","off","--vram-experts-gb","10"], {}),
        ("sq10_p24_k8v4",       "sq10", ["--parallel","24","--kv","k8v4","--draft","off","--vram-experts-gb","10"], {}),
        ("sq10_p32_k8v4",       "sq10", ["--parallel","32","--kv","k8v4","--draft","off","--vram-experts-gb","10"], {}),
        ("sq10_p32_k8v4_offl",  "sq10", ["--parallel","32","--kv","k8v4","--kv-offload","on","--draft","off","--vram-experts-gb","10"], {}),
        ("sq10_p48_k8v4_offl",  "sq10", ["--parallel","48","--kv","k8v4","--kv-offload","on","--draft","off","--vram-experts-gb","10"], {}),
        ("sq10_p64_k8v4_offl",  "sq10", ["--parallel","64","--kv","k8v4","--kv-offload","on","--draft","off","--vram-experts-gb","10"], {}),
        ("sq10_p32_turbo",      "sq10", ["--parallel","32","--kv","k8v4","--draft","off","--vram-experts-gb","10","--turbo"], {}),
        ("sq10_p32_turbomax",   "sq10", ["--parallel","32","--kv","k8v4","--draft","off","--vram-experts-gb","10","--turbo-max"], {}),

        # 2. Ora-2.6bpw (8.45 GB, 97.9% accuracy retention!)
        ("ora26_p1_nodraft",    "ora26", ["--parallel","1","--kv","fp8","--draft","off"], {}),
        ("ora26_p8_k8v4",       "ora26", ["--parallel","8","--kv","k8v4","--draft","off"], {}),
        ("ora26_p16_k8v4",      "ora26", ["--parallel","16","--kv","k8v4","--draft","off"], {}),
        ("ora26_p32_k8v4",      "ora26", ["--parallel","32","--kv","k8v4","--draft","off"], {}),
        ("ora26_p48_k8v4",      "ora26", ["--parallel","48","--kv","k8v4","--draft","off"], {}),
        ("ora26_p64_k8v4",      "ora26", ["--parallel","64","--kv","k8v4","--draft","off"], {}),
        ("ora26_p32_turbomax",  "ora26", ["--parallel","32","--kv","k8v4","--draft","off","--turbo-max"], {}),

        # 3. Ora-2.4bpw (7.76 GB, 96.3% accuracy retention!)
        ("ora24_p16_k8v4",      "ora24", ["--parallel","16","--kv","k8v4","--draft","off"], {}),
        ("ora24_p32_k8v4",      "ora24", ["--parallel","32","--kv","k8v4","--draft","off"], {}),
        ("ora24_p64_k8v4",      "ora24", ["--parallel","64","--kv","k8v4","--draft","off"], {}),
        ("ora24_p64_turbomax",  "ora24", ["--parallel","64","--kv","k8v4","--draft","off","--turbo-max"], {}),

        # 4. GSQ-RCO-IQ2_S (8.98 GB, 2.75 bpw)
        ("iq2s_p16_k8v4",       "iq2s", ["--parallel","16","--kv","k8v4","--draft","off"], {}),
        ("iq2s_p32_k8v4",       "iq2s", ["--parallel","32","--kv","k8v4","--draft","off"], {}),
        ("iq2s_p64_k8v4",       "iq2s", ["--parallel","64","--kv","k8v4","--draft","off"], {}),
    ]

    results = []
    for name, mk, flags, env in cases:
        r = run_one(name, mk, flags, env)
        results.append(r)
        OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
