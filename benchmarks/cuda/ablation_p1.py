import subprocess, os, re, sys, time

EXE = r"${STRATA_ROOT}\benchmarks\strata-build\strata-inkling.exe"
SQ10 = r"${STRATA_ROOT}\Models\models\inkling-2-mini\Inkling-2-Mini-SQ-10.strata"

BASE_ENV = dict(os.environ)
BASE_ENV["PATH"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;" + BASE_ENV.get("PATH", "")

P36_FLAGS = ["--parallel", "36", "--kv", "k8v4", "--kv-offload", "on", "--draft", "off", "--vram-experts-gb", "10", "--vram-reserve-mib", "256"]

CASES = [
    ("0_baseline_p36",      P36_FLAGS, {"STRATA_ADA_DIAG": "1"}),
    ("1_embed_slab",        P36_FLAGS, {"STRATA_ADA_HOST_EMBED": "1", "STRATA_ADA_SLAB": "1"}),
    ("2_plus_hybrid_kv",    P36_FLAGS, {"STRATA_ADA_HOST_EMBED": "1", "STRATA_ADA_SLAB": "1", "STRATA_ADA_KV_VRAM_CTX": "auto"}),
    ("3_plus_q8_tc",        P36_FLAGS, {"STRATA_ADA_HOST_EMBED": "1", "STRATA_ADA_SLAB": "1", "STRATA_ADA_KV_VRAM_CTX": "auto", "STRATA_ADA_Q8_TC": "1"}),
    ("4_plus_mx8_v2",       P36_FLAGS, {"STRATA_ADA_HOST_EMBED": "1", "STRATA_ADA_SLAB": "1", "STRATA_ADA_KV_VRAM_CTX": "auto", "STRATA_ADA_Q8_TC": "1", "STRATA_ADA_MX8_V2": "1"}),
    ("5_plus_splitk2",      P36_FLAGS, {"STRATA_ADA_HOST_EMBED": "1", "STRATA_ADA_SLAB": "1", "STRATA_ADA_KV_VRAM_CTX": "auto", "STRATA_ADA_Q8_TC": "1", "STRATA_ADA_MX8_V2": "1", "STRATA_ADA_ATTN_SPLITK": "2"}),
    ("6_plus_splitk4",      P36_FLAGS, {"STRATA_ADA_HOST_EMBED": "1", "STRATA_ADA_SLAB": "1", "STRATA_ADA_KV_VRAM_CTX": "auto", "STRATA_ADA_Q8_TC": "1", "STRATA_ADA_MX8_V2": "1", "STRATA_ADA_ATTN_SPLITK": "4"}),
    ("7_sk_dp4a4_p36",      P36_FLAGS, {"STRATA_ADA_HOST_EMBED": "1", "STRATA_ADA_SLAB": "1", "STRATA_ADA_KV_VRAM_CTX": "auto", "STRATA_ADA_Q8_TC": "1", "STRATA_ADA_MX8_V2": "1", "STRATA_ADA_SK_TC_MIN": "999", "STRATA_ADA_SK_DP4A_M": "4"}),
    ("8_sk_dp4a8_p36",      P36_FLAGS, {"STRATA_ADA_HOST_EMBED": "1", "STRATA_ADA_SLAB": "1", "STRATA_ADA_KV_VRAM_CTX": "auto", "STRATA_ADA_Q8_TC": "1", "STRATA_ADA_MX8_V2": "1", "STRATA_ADA_SK_TC_MIN": "999", "STRATA_ADA_SK_DP4A_M": "8"}),
    ("9_fp8_trunk_kv_auto", P36_FLAGS, {"STRATA_ADA_HOST_EMBED": "1", "STRATA_ADA_SLAB": "1", "STRATA_ADA_KV_VRAM_CTX": "auto", "STRATA_ADA_Q8_TC": "1", "STRATA_ADA_MX8_V2": "1", "STRATA_ADA_FP8_TRUNK": "1", "STRATA_ADA_KV_KEEP_MIB": "256"}),
]

for name, flags, extra in CASES:
    env = dict(BASE_ENV)
    env.update(extra)
    cmd = [EXE, "--bench", "--native", SQ10, "--prompt-len", "512", "--gen", "64"] + flags
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=90)
    dt = time.time() - t0
    out = p.stdout + "\n" + p.stderr
    ben = re.search(r"prefill=([\d.]+) ppts.*decode=([\d.]+) tps agg \(([\d.]+) tps/slot", out)
    mem = re.search(r"memory:\s+(\d+) MiB free after load, runner\+KV took (\d+) MiB.*DSpark took (\d+) MiB, (\d+) MiB free", out)
    kv  = re.search(r"Host KV Offload ON.*?8 global visits = (.*)", out)
    exp = re.search(r"experts=(\d+) VRAM / (\d+) host", out)
    fp8 = re.search(r"fp8_cache=(\d+) lt_ok=(\d+) pool=([\d.]+)", out)
    b_s = f"pp={ben.group(1):>7s} dec={ben.group(2):>6s} ({ben.group(3):>5s}/s)" if ben else f"FAIL(rc={p.returncode})"
    m_s = f"fl={mem.group(1)} rk={mem.group(2)} fr={mem.group(4)}" if mem else "n/a"
    e_s = f"exp={exp.group(1)}/{int(exp.group(1))+int(exp.group(2))}" if exp else ""
    f_s = f"fp8={fp8.group(1)}/{fp8.group(2)}" if fp8 else ""
    k_s = kv.group(1)[:65] if kv else ""
    print(f"{name:22s} | {b_s:32s} | {m_s:21s} | {e_s:13s} {f_s:8s} | {k_s}")
    if name == "0_baseline_p36":
        for l in out.splitlines():
            if "[InkAda DIAG]" in l:
                print("  ", l)
    if not ben:
        for l in out.splitlines()[-8:]:
            print("   ERR:", l[:140])
