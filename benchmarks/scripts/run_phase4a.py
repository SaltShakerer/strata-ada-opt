"""Phase 4A: Full End-to-End HTTP Fleet & Quality Validation Campaign (Part A)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

BENCH = os.environ.get("STRATA_BENCH_SUITE", "./benchmarks/scripts/bench_suite.py")
RAW = Path(os.environ.get("STRATA_RAW_DIR", "./benchmarks/raw"))
SQ10 = r"${STRATA_ROOT}\Models\models\inkling-2-mini\Inkling-2-Mini-SQ-10.strata"

RUNS = [
    # 1. Single-slot baseline (reference only)
    ("p4_sq10_p1_base", SQ10, 1, 1, 32768, "fp8", "auto", "dflash2", "none",
     "bonsai_ab,worker_fleet_lean,saturated", ["--vram-experts-gb", "10"], []),
    # 2. 8-slot Shared-Prefix Fleet (exact, shared_prefix=1 + chunk=1024 + STRATA_INKLING_SHARED_PREFIX=1)
    ("p4_sq10_p8_shared", SQ10, 8, 8, 32768, "k8v4", "auto", "off", "none",
     "bonsai_ab,worker_fleet,worker_fleet_lean,saturated", ["--vram-experts-gb", "10"], ["STRATA_INKLING_SHARED_PREFIX=1"]),
    # 3. 8-slot Shared-Prefix + custom loop-aware tail-skip r4
    ("p4_sq10_p8_shared_r4", SQ10, 8, 8, 32768, "k8v4", "auto", "off", "none",
     "bonsai_ab,worker_fleet,worker_fleet_lean,saturated", ["--vram-experts-gb", "10"],
     ["STRATA_INKLING_SHARED_PREFIX=1", "STRATA_INK_TAIL_SKIP=thr=0.15,rank=4,visits=6-41,cap=0,renorm=1"]),
    # 4. 16-slot In-VRAM KV Fleet (exact)
    ("p4_sq10_p16_vramkv", SQ10, 16, 16, 16384, "k8v4", "off", "off", "none",
     "bonsai_ab,worker_fleet_lean,saturated", ["--vram-experts-gb", "10"], []),
    # 5. 32-slot High-Concurrency Exact Fleet
    ("p4_sq10_p32_exact", SQ10, 32, 32, 32768, "k8v4", "on", "off", "none",
     "bonsai_ab,worker_fleet_lean,saturated", ["--vram-experts-gb", "10"], []),
    # 6. 36-slot Max 100%-VRAM Exact Fleet
    ("p4_sq10_p36_exact", SQ10, 36, 36, 32768, "k8v4", "on", "off", "none",
     "bonsai_ab,worker_fleet_lean,saturated", ["--vram-experts-gb", "10", "--vram-reserve-mib", "256"], []),
    # 7. 36-slot Built-in --turbo
    ("p4_sq10_p36_turbo", SQ10, 36, 36, 32768, "k8v4", "on", "off", "turbo",
     "bonsai_ab,worker_fleet_lean,saturated", ["--vram-experts-gb", "10", "--vram-reserve-mib", "256"], []),
    # 8. 36-slot Built-in --turbo-max
    ("p4_sq10_p36_turbomax", SQ10, 36, 36, 32768, "k8v4", "on", "off", "turbo-max",
     "bonsai_ab,worker_fleet_lean,saturated", ["--vram-experts-gb", "10", "--vram-reserve-mib", "256"], []),
]

summary = []
for (tag, model, par, wrk, ctx, kv, kvo, draft, turbo, suites, extra_args, extra_env) in RUNS:
    out_file = RAW / f"{tag}.json"
    cmd = [
        sys.executable, BENCH,
        "--model", model, "--tag", tag,
        "--parallel", str(par), "--workers", str(wrk),
        "--max-context", str(ctx), "--kv", kv, "--kv-offload", kvo,
        "--draft", draft, "--turbo", turbo, "--suites", suites,
        "--out", str(out_file),
    ]
    for a in extra_args:
        cmd.append(f"--extra-arg={a}")
    for e in extra_env:
        cmd.extend(["--env", e])
    print(f"\n>>> RUNNING {tag} (p={par}, ctx={ctx}, kv={kv}, kvo={kvo}, turbo={turbo}) <<<", flush=True)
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
        }
        summary.append(row)
        print(f"DONE {tag}: ab_tpm={row['ab_tpm']} hs_vtpm={row['hs_vtpm']} wf_cache={row['wf_cache']}% wf_vtpm={row['wf_vtpm']} wfl_vtpm={row['wfl_vtpm']}({row['wfl_valid']}) wfl_tps={row['wfl_tps']} sat_tps={row['sat_tps']} vram={row['vram_peak']}", flush=True)
    else:
        print(f"FAILED {tag} (rc={p.returncode})", flush=True)
    (RAW / "phase4a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
