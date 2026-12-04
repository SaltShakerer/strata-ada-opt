import json, os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "benchmarks", "raw")
P4 = os.path.join(ROOT, "benchmarks", "v2_logs", "phase4")

EXPECTED = [
    ("p4_sq10_p36_exact.json",  "saturated",         "aggregate_tok_s",          439.8, 0.2),
    ("p4_sq10_p36_exact.json",  "worker_fleet_lean", "validated_tasks_per_min",   56.1, 0.2),
    ("p6_ada_sq10_p36.json",    "saturated",         "aggregate_tok_s",          682.3, 0.2),
    ("p6_ada_sq10_p36.json",    "worker_fleet",      "validated_tasks_per_min",   19.8, 0.2),
    ("oc_ctrl_sq10_p36.json",   "saturated",         "aggregate_tok_s",          723.1, 0.2),
    ("oc_ctrl_sq10_p36.json",   "worker_fleet",      "validated_tasks_per_min",   20.2, 0.2),
    ("oc_ctrl_sq10_p36.json",   "heldout_v2",        "valid_rate",               0.750, 0.005),
    ("v2_p1_sq10_p36.json",     "worker_fleet",      "cache_reuse_pct",           81.7, 0.2),
    ("v2_p1_sq10_p36.json",     "worker_fleet",      "validated_tasks_per_min",   34.0, 0.2),
    ("v2_p2_sq10_p36.json",     "worker_fleet_lean", "valid_rate",               0.844, 0.005),
    ("v2_p2_sq10_p36.json",     "worker_fleet_lean", "validated_tasks_per_min",   89.8, 0.2),
    ("v2_p3_p36_loc0.json",     "worker_fleet",      "validated_tasks_per_min",   40.7, 0.2),
    ("v2_p3_p48_loc64.json",    "heldout_v2",        "valid_rate",               0.800, 0.005),
    ("v2_p3_p48_loc64.json",    "saturated",         "aggregate_tok_s",          771.7, 0.2),
    ("v2_p4_p48_07f.json",      "worker_fleet",      "validated_tasks_per_min",   49.5, 0.2),
    ("v2_p4_p48_07f.json",      "worker_fleet",      "aggregate_tok_s",          390.7, 0.2),
    ("v2_p4_p52_07e.json",      "saturated",         "aggregate_tok_s",          821.4, 0.2),
    ("v2_p4_p52_07e.json",      "worker_fleet",      "validated_tasks_per_min",   44.0, 0.2),
    ("v2_p4_p52_07e.json",      "heldout_v2",        "valid_rate",               0.775, 0.005),
    ("v2_p4_p64_07f.json",      "saturated",         "aggregate_tok_s",          847.8, 0.2),
    ("v2_p4_p64_07f.json",      "heldout_v2",        "valid_rate",               0.650, 0.005),
]

ok = 0
fail = 0
for fn, suite, metric, exp, tol in EXPECTED:
    fp = os.path.join(RAW, fn)
    d = json.load(open(fp, encoding="utf-8"))
    actual = d["suites"][suite][metric]
    if abs(actual - exp) <= tol:
        ok += 1
    else:
        fail += 1
        print(f"MISMATCH {fn} {suite}.{metric}: got {actual}, expected {exp} +/- {tol}")

# Also verify Phase 4 SWA sweep files exist and parse cleanly
for fn in ["phase4_sweep_results.json", "step1_cum_kld.json", "step2_micro_results.json"]:
    fp = os.path.join(P4, fn)
    assert os.path.isfile(fp), f"Missing {fp}"
    json.load(open(fp, encoding="utf-8"))
    ok += 1

print(f"VERIFICATION COMPLETE: {ok} checks passed, {fail} failed.")
sys.exit(1 if fail else 0)
