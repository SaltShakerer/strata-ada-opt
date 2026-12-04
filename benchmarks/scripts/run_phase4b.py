"""Phase 4B: Quantization Quality x Concurrency Sweep (Ora-2.6bpw, Ora-2.4bpw p32/p64,
GSQ-RCO-IQ3_S p16/p32), SQ-10 p38 ceiling + coalescing test, and Long-Context Stress (8K/16K)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

BENCH = os.environ.get("STRATA_BENCH_SUITE", "./benchmarks/scripts/bench_suite.py")
RAW = Path(os.environ.get("STRATA_RAW_DIR", "./benchmarks/raw"))

SQ10 = r"${STRATA_ROOT}\Models\models\inkling-2-mini\Inkling-2-Mini-SQ-10.strata"
ORA26 = r"${STRATA_ROOT}\Models\inkling-2-mini-bench\Inkling-2-Mini-Ora-2.6bpw.gguf"
ORA24 = r"${STRATA_ROOT}\Models\inkling-2-mini-bench\Inkling-2-Mini-Ora-2.4bpw.gguf"
IQ3S = r"${STRATA_ROOT}\Models\inkling-2-mini\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"

RUNS = [
    # 1. Ora-2.6bpw (8.45 GB, 97.9% accuracy retention) at 16 slots & 32 slots
    ("p4b_ora26_p16", ORA26, 16, 16, 16384, "k8v4", "auto", "off", "none",
     "bonsai_ab,worker_fleet_lean,saturated", [], [], 8192),
    ("p4b_ora26_p32", ORA26, 32, 32, 32768, "k8v4", "on", "off", "none",
     "bonsai_ab,worker_fleet_lean,saturated", ["--vram-experts-gb", "10"], [], 8192),

    # 2. GSQ-RCO-IQ3_S (10.64 GB, 3.50 bpw highest quality) at 8 (shared prefix!) & 16 slots
    ("p4b_iq3s_p8_shared", IQ3S, 8, 8, 32768, "k8v4", "auto", "off", "none",
     "bonsai_ab,worker_fleet,worker_fleet_lean,saturated", ["--vram-experts-gb", "12"], ["STRATA_INKLING_SHARED_PREFIX=1"], 8192),
    ("p4b_iq3s_p16", IQ3S, 16, 16, 16384, "k8v4", "auto", "off", "none",
     "bonsai_ab,worker_fleet_lean,saturated", ["--vram-experts-gb", "12"], [], 8192),

    # 3. Ora-2.4bpw (7.76 GB, 96.3% accuracy retention) at 32 slots (all VRAM KV!) & 64 SLOTS MAX CONCURRENCY!
    ("p4b_ora24_p32", ORA24, 32, 32, 32768, "k8v4", "auto", "off", "none",
     "bonsai_ab,worker_fleet_lean,saturated", [], [], 8192),
    ("p4b_ora24_p64", ORA24, 64, 64, 16384, "k8v4", "auto", "off", "none",
     "bonsai_ab,worker_fleet_lean,saturated", [], [], 8192),

    # 4. Unconventional: SQ-10 p38 exact ceiling + HTTP prefill coalescing test
    ("p4b_sq10_p38_exact", SQ10, 38, 38, 32768, "k8v4", "on", "off", "none",
     "bonsai_ab,worker_fleet_lean,saturated", ["--vram-experts-gb", "10", "--vram-reserve-mib", "256"], [], 8192),

    # 5. Long-context capacity & reliability stress tests (8K & 16K concurrent needle retrieval)
    ("p4b_ctx_sq10_p8_16k", SQ10, 8, 8, 32768, "k8v4", "auto", "off", "none",
     "context_stress", ["--vram-experts-gb", "10"], ["STRATA_INKLING_SHARED_PREFIX=1"], 16384),
    ("p4b_ctx_sq10_p36_8k", SQ10, 36, 16, 32768, "k8v4", "on", "off", "none",
     "context_stress", ["--vram-experts-gb", "10", "--vram-reserve-mib", "256"], [], 8192),
    ("p4b_ctx_ora24_p64_8k", ORA24, 64, 16, 16384, "k8v4", "auto", "off", "none",
     "context_stress", [], [], 8192),
]

summary = []
for (tag, model, par, wrk, ctx, kv, kvo, draft, turbo, suites, extra_args, extra_env, cs_tok) in RUNS:
    out_file = RAW / f"{tag}.json"
    cmd = [
        sys.executable, BENCH,
        "--model", model, "--tag", tag,
        "--parallel", str(par), "--workers", str(wrk),
        "--max-context", str(ctx), "--kv", kv, "--kv-offload", kvo,
        "--draft", draft, "--turbo", turbo, "--suites", suites,
        "--ctx-stress-tokens", str(cs_tok),
        "--out", str(out_file),
    ]
    for a in extra_args:
        cmd.append(f"--extra-arg={a}")
    for e in extra_env:
        cmd.extend(["--env", e])
    print(f"\n>>> RUNNING {tag} (p={par}, w={wrk}, ctx={ctx}, kv={kv}, kvo={kvo}) <<<", flush=True)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, text=True)
    dt = time.perf_counter() - t0
    if out_file.is_file():
        d = json.loads(out_file.read_text(encoding="utf-8"))
        row = {
            "tag": tag, "wall_s": round(dt, 1), "status": d.get("status"),
            "vram_exp": d.get("server_info", {}).get("vram_experts"),
            "ram_exp": d.get("server_info", {}).get("ram_experts"),
            "eff_ctx": d.get("server_info", {}).get("effective_ctx"),
            "vram_peak": d.get("gpu", {}).get("vram_peak_mib"),
            "ab_tpm": d.get("suites", {}).get("bonsai_ab", {}).get("final_ab", {}).get("tasks_per_min"),
            "ab_tps": d.get("suites", {}).get("bonsai_ab", {}).get("final_ab", {}).get("aggregate_tok_s"),
            "hs_vtpm": d.get("suites", {}).get("bonsai_ab", {}).get("holdout_struct", {}).get("validated_tasks_per_min"),
            "wf_vtpm": d.get("suites", {}).get("worker_fleet", {}).get("validated_tasks_per_min"),
            "wf_cache": d.get("suites", {}).get("worker_fleet", {}).get("cache_reuse_pct"),
            "wf_tps": d.get("suites", {}).get("worker_fleet", {}).get("aggregate_tok_s"),
            "wfl_vtpm": d.get("suites", {}).get("worker_fleet_lean", {}).get("validated_tasks_per_min"),
            "wfl_valid": d.get("suites", {}).get("worker_fleet_lean", {}).get("valid_rate"),
            "wfl_tps": d.get("suites", {}).get("worker_fleet_lean", {}).get("aggregate_tok_s"),
            "sat_tps": d.get("suites", {}).get("saturated", {}).get("aggregate_tok_s"),
            "ctx_valid": d.get("suites", {}).get("context_stress", {}).get("valid_rate"),
            "ctx_wall": d.get("suites", {}).get("context_stress", {}).get("wall_s"),
            "ctx_prompt_ms": d.get("suites", {}).get("context_stress", {}).get("med_prompt_ms"),
        }
        summary.append(row)
        print(f"DONE {tag}: exp={row['vram_exp']}/{row['ram_exp']}h vram={row['vram_peak']} ab_tpm={row['ab_tpm']} hs_vtpm={row['hs_vtpm']} wfl_vtpm={row['wfl_vtpm']}({row['wfl_valid']}) wfl_tps={row['wfl_tps']} sat_tps={row['sat_tps']} ctx={row['ctx_valid']}@{row['ctx_wall']}s", flush=True)
    else:
        print(f"FAILED {tag} (rc={p.returncode})", flush=True)
    (RAW / "phase4b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
